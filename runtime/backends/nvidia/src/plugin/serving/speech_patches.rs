// =============================================================================
// File: speech_patches.rs
// Description: ABI 87 group 51 `SpeechPatches` on a served model (ADR-0071): a seated speech model's facts, a reference's
//              latents, a call of seats' prompts (ABI 88) and a round of rows, its keys and values promised from the pool
//              by the shared speech rule and its stream state a record of `P` taken at its acquire.
// Example: let prompts = served.prefill_speech(&rows)?; let answers = served.step_speech_rows(&steps, &mut destinations)?;
// =============================================================================

//! **The pool is the shared rule's** (`tenta_pool_runtime::speech_seats::speech_promise`): a prompt is promised its
//! positions and one quantum of patches before it runs, and before each row the seat is topped up to the position its walk
//! writes; a promise the pool cannot make is that word's ordinary `BUSY` (`MEMORY`, the blocks' bytes it lacks), a
//! prompt's with nothing written, a row's alone with the others run. Every rule is admitted before any work, and a row
//! that names a seat which does not speak that patch is its own `INVALID`.

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::serving::{ServedModel, StepEngine, engine_failed, index};
use tenta_device::plugin::repr::{
    SPEECH_STOP_NO_NUMBER, SpeechPatchesInfoRepr, SpeechPrefill, SpeechPrefillAnswerRepr,
    SpeechPrefillRow, SpeechPrefillRowInput, SpeechStepAnswerRepr, SpeechStepInput,
    admit_speech_prefill, admit_speech_prefill_rows, admit_speech_rows,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::speech_seats::speech_promise;

/// **What a seat's speech request stands at**: its prompt's positions, the patches it spoke (each held as a position, the
/// last walked into the LMs as the first work of the seat's next step call, so its keys and values hold `prompt + spoken`
/// positions once that call begins), its request's most patches and the patch it speaks next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpeechSeat {
    pub(crate) prompt: usize,
    pub(crate) spoken: usize,
    pub(crate) max_patches: usize,
    pub(crate) next: u32,
}

impl<E: StepEngine> ServedModel<E> {
    /// **`get_speech_patches`**: what the resident speech model is.
    pub(crate) fn speech_patches_info(&self) -> NvidiaResult<SpeechPatchesInfoRepr> {
        self.engine.speech_patches().ok_or_else(|| {
            NvidiaRefusal::NotComputed(
                "the model speaks no patches: group 51 runs a sealed voxcpm2 model".to_owned(),
            )
        })
    }

    /// **`encode_reference`**: a reference's samples to latent patches, frame-major, written into `latents`; the patches
    /// written (the ABI's answer, never the floats).
    pub(crate) fn encode_reference(
        &self,
        samples: &[f32],
        latents: &mut [f32],
    ) -> NvidiaResult<u64> {
        let info = self.speech_patches_info()?;
        let patches = info
            .admit_reference(samples.len(), latents.len())
            .map_err(|_| {
                NvidiaRefusal::InvalidCall("a reference of no whole patch, or a short destination")
            })?;
        let encoded = self
            .engine
            .encode_reference(samples)
            .map_err(engine_failed("engine-encode-reference"))?;
        let into = usize::try_from(patches)
            .ok()
            .and_then(|patches| patches.checked_mul(info.patch_floats()))
            .filter(|floats| *floats == encoded.len())
            .and_then(|floats| latents.get_mut(..floats))
            .ok_or(NvidiaRefusal::InvalidCall(
                "a reference's latents of another length",
            ))?;
        into.copy_from_slice(&encoded);
        Ok(patches)
    }

    /// **Promises `seat` the positions its next word writes** (`speech_promise`), where its promise holds fewer: a
    /// shortfall is the pool's `BUSY` with the bytes of the blocks it lacks, nothing kept promised past what stood.
    fn promise_speech(&mut self, slot: u32, seat: usize, positions: usize) -> NvidiaResult<()> {
        let block = self.seats.block();
        if self.seats.promised_blocks(seat) * block >= positions {
            return Ok(());
        }
        let answer = self.reserve_seat(slot, positions as u64)?;
        if answer.granted != 0 {
            return Ok(());
        }
        let short = answer
            .blocks_wanted
            .saturating_sub(answer.blocks_available)
            .max(1);
        Err(NvidiaRefusal::PoolBlocksShort {
            bytes_short: short.saturating_mul(self.seats.block_bytes()),
        })
    }

    /// **`prefill_speech`** (ABI 88): the rows' prompts in one pass, each row answered with its own status. The call's
    /// shape is admitted whole first (`admit_speech_prefill_rows`); each row's seat is then admitted and promised in row
    /// order ([`Self::seat_speech_prompt`]): a row the pool cannot promise now answers `BUSY` and so does every row after
    /// it, untried; a row's own refusal (`INVALID`, a seat that holds positions among them) is the row's. The promised
    /// rows run as one engine pass (each row its own seat's, so a seat's state is bit for bit its row's alone, check
    /// 71). A device failure after the rows began is the call's `PARTIAL`, and the host releases every seat the call
    /// named.
    pub(crate) fn prefill_speech(
        &mut self,
        rows: &[SpeechPrefillRow],
    ) -> NvidiaResult<Vec<SpeechPrefillAnswerRepr>> {
        let info = self.speech_patches_info()?;
        let inputs: Vec<SpeechPrefillRowInput<'_>> =
            rows.iter().map(SpeechPrefillRow::input).collect();
        admit_speech_prefill_rows(&info, &inputs).map_err(|_| {
            NvidiaRefusal::InvalidCall("a call of prompts this model's facts refuse")
        })?;
        let answer = |status: Status| SpeechPrefillAnswerRepr {
            status: status.0,
            reserved: 0,
        };
        let mut answers = Vec::with_capacity(rows.len());
        let mut seated: Vec<(usize, bool, &SpeechPrefillRow)> = Vec::with_capacity(rows.len());
        let mut busy = false;
        for row in rows {
            if busy {
                answers.push(answer(Status::BUSY));
                continue;
            }
            match self.seat_speech_prompt(row.slot, &row.prompt) {
                Ok((seat, took)) => {
                    seated.push((seat, took, row));
                    answers.push(answer(Status::OK));
                }
                Err(refusal) => {
                    let status = refusal.status();
                    crate::plugin::reason::note(&refusal);
                    if status == Status::BUSY {
                        busy = true;
                    } else if status != Status::INVALID {
                        return Err(NvidiaRefusal::PrefillRowsPartial(format!(
                            "prefill_speech: the device failed after the rows began ({refusal})"
                        )));
                    }
                    answers.push(answer(status));
                }
            }
        }
        if seated.is_empty() {
            return Ok(answers);
        }
        let pass: Vec<(usize, &SpeechPrefill)> = seated
            .iter()
            .map(|(seat, _, row)| (*seat, &row.prompt))
            .collect();
        if let Err(error) = self.engine.prefill_speech(&pass) {
            // nothing of any prompt stands: every promised seat's blocks, promise and the records this call took go back
            for &(seat, took, row) in &seated {
                let _ = self.seats.release(seat);
                let _ = self.reserve_seat(row.slot, 0);
                if took {
                    let _ = self.engine.release_slot(seat);
                }
            }
            let refusal = engine_failed("engine-prefill-speech")(error);
            return Err(NvidiaRefusal::PrefillRowsPartial(format!(
                "prefill_speech: the device failed after the rows began ({refusal})"
            )));
        }
        for &(seat, _, row) in &seated {
            self.seats.set_held(seat, row.prompt.positions.len());
        }
        Ok(answers)
    }

    /// **One row of `prefill_speech` seated**: seat `slot` admitted for its prompt, its record taken, its prompt and one
    /// quantum of patches promised and its blocks mapped, nothing run; the seat and whether this call took its record. The
    /// seat holds no position (one that does is `INVALID`, never `BUSY`); its record (zeroed at the pass) is the one its
    /// acquire took, or one taken here for a seat lent again without an acquire, given back again where the row is
    /// refused, so a row the pool answers `BUSY` holds no record it did not hold before.
    fn seat_speech_prompt(
        &mut self,
        slot: u32,
        prefill: &SpeechPrefill,
    ) -> NvidiaResult<(usize, bool)> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        let info = self.speech_patches_info()?;
        admit_speech_prefill(&info, &prefill.input())
            .map_err(|_| NvidiaRefusal::InvalidCall("a speech prompt this model's facts refuse"))?;
        if self.seats.held(seat) != 0 || self.engine.speech_seat(seat).is_some() {
            return Err(NvidiaRefusal::InvalidCall(
                "a speech seat that already holds positions",
            ));
        }
        // a seat lent again without its acquire (the executor keeps its anchor across requests, its retire on the host's
        // side) takes its record here, as an acquire does; a pool short of the page's room is the ordinary shortage
        let took = self.engine.state_pages_missing(&[seat]) > 0;
        if took && let Err(error) = self.engine.acquire_state(seat) {
            let map = self.engine.next_state_page_map_bytes();
            return Err(
                if error.0.starts_with(crate::engine::NO_STATE_PAGE_ROOM) && map > 0 {
                    NvidiaRefusal::RecordsShort {
                        bytes: self.bytes_still_short(map),
                        need: "state",
                    }
                } else {
                    engine_failed("engine-acquire-state")(error)
                },
            );
        }
        let positions = prefill.positions.len();
        let mut mapped = self.promise_speech(
            slot,
            seat,
            speech_promise(positions, 0, prefill.max_patches as usize),
        );
        if mapped.is_ok() {
            mapped = self.prepare(seat, positions, true);
            if mapped.is_err() {
                // nothing of the prompt stands: its blocks and its promise go back
                let _ = self.seats.release(seat);
                let _ = self.reserve_seat(slot, 0);
            }
        }
        if let Err(refusal) = mapped {
            if took {
                let _ = self.engine.release_slot(seat);
            }
            return Err(refusal);
        }
        Ok((seat, took))
    }

    /// **`step_speech_rows`**: each admitted row's samples written into its destination and answered with its stop flag;
    /// a row naming a seat that does not speak that patch is its own `INVALID`, a row the pool cannot top up its own
    /// `BUSY`, both before any work. A device error after the rows began is the call's (`PARTIAL`).
    pub(crate) fn step_speech_rows(
        &mut self,
        rows: &[SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> NvidiaResult<Vec<SpeechStepAnswerRepr>> {
        let info = self.speech_patches_info()?;
        let lengths: Vec<usize> = destinations.iter().map(|row| row.len()).collect();
        admit_speech_rows(&info, rows, &lengths)
            .map_err(|_| NvidiaRefusal::InvalidCall("a call of rows this model's facts refuse"))?;
        let refused = |status: Status| SpeechStepAnswerRepr {
            samples: 0,
            stop: 0,
            status: status.0,
        };
        let mut answers = vec![refused(Status::INVALID); rows.len()];
        let mut chosen: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
        for (at, row) in rows.iter().enumerate() {
            let Ok(seat) = index(row.slot).and_then(|seat| self.seats.admit(seat).map(|()| seat))
            else {
                continue;
            };
            let Some(standing) = self.engine.speech_seat(seat) else {
                continue;
            };
            if standing.next != row.patch || self.not_pending(seat).is_err() {
                continue;
            }
            let held = standing.prompt + standing.spoken;
            let topped = self
                .promise_speech(
                    row.slot,
                    seat,
                    speech_promise(standing.prompt, standing.spoken, standing.max_patches),
                )
                .and_then(|()| self.prepare(seat, held + 1, false));
            if let Err(refusal) = topped {
                crate::plugin::reason::note(&refusal);
                answers[at] = refused(refusal.status());
                continue;
            }
            chosen.push((at, seat));
        }
        if chosen.is_empty() {
            return Ok(answers);
        }
        let calls: Vec<(usize, u32, &[f32])> = chosen
            .iter()
            .map(|&(at, seat)| (seat, rows[at].patch, rows[at].noise))
            .collect();
        let patches = self.engine.step_speech(&calls).map_err(|error| {
            eprintln!(
                "tenta-backend-nvidia engine-step-speech refused: {}",
                error.0
            );
            NvidiaRefusal::PrefillRowsPartial(
                "step_speech_rows: the device failed after the rows began".to_owned(),
            )
        })?;
        for ((at, seat), patch) in chosen.into_iter().zip(patches) {
            match patch {
                Ok((_, SPEECH_STOP_NO_NUMBER)) => {
                    // its deciding stop logits or a sample were not finite: nothing written, its seat ended
                    eprintln!(
                        "tenta-backend-nvidia speech row of seat {seat} held no number (patch {})",
                        rows[at].patch
                    );
                    answers[at] = SpeechStepAnswerRepr::NO_NUMBER;
                }
                Ok((samples, stop)) => {
                    let stop = stop != 0;
                    let written = destinations
                        .get_mut(at)
                        .and_then(|destination| destination.get_mut(..samples.len()))
                        .ok_or(NvidiaRefusal::InvalidCall(
                            "a destination shorter than its patch",
                        ))?;
                    written.copy_from_slice(&samples);
                    answers[at] = SpeechStepAnswerRepr {
                        samples: samples.len() as u64,
                        stop: u32::from(stop),
                        status: Status::OK.0,
                    };
                    // a seat that goes on holds its patch's position: one more (its walk the first work of its next call)
                    if !stop {
                        let held = self.seats.held(seat);
                        self.seats.set_held(seat, held + 1);
                    }
                }
                Err(error) => {
                    eprintln!(
                        "tenta-backend-nvidia speech row of seat {seat} refused: {}",
                        error.0
                    );
                    answers[at] = refused(Status::INVALID);
                }
            }
        }
        Ok(answers)
    }
}
