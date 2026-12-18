// =============================================================================
// File: repr_speech.rs
// Description: Group 51 `SpeechPatches` (ABI 87, the packed prompt of ABI 88): what a seated speech model is, its
//              prompt rows, its step rows and their answers, each admitted by one rule on both sides of the boundary.
// =============================================================================

//! The representations of group 51 (ADR-0013 amendment of 2026-12-17 on speech patches, ADR-0071). Re-exported by
//! [`crate::plugin::repr`]; every admission here is the one both hosting modes and every backend call.

use super::SliceRepr;
use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::GroupFunction;

/// The most rows one `step_speech_rows` or `prefill_speech` call carries (ABI 87, ABI 88): the pass ceiling for patches.
pub const SPEECH_STEP_MAX_ROWS: usize = 32;
/// The most positions a model may admit to one prompt (`max_positions`'s own bound).
pub const SPEECH_MAX_POSITIONS: u32 = 65_536;
/// The most flow steps a model may admit to one schedule (`max_steps`'s own bound).
pub const SPEECH_MAX_FLOW_STEPS: u32 = 64;
/// The most patches a model may admit to one request (`max_patches`'s own bound).
pub const SPEECH_MAX_PATCHES: u32 = 65_536;
/// The most samples one patch may hold, out or in (`patch_samples`' and `reference_patch_samples`' bound).
pub const SPEECH_MAX_PATCH_SAMPLES: u32 = 262_144;
/// The most latent numbers one patch may hold (`patch_frames x latent_width`).
pub const SPEECH_MAX_PATCH_FLOATS: u32 = 65_536;
/// The largest text vocabulary a model may answer.
pub const SPEECH_MAX_TEXT_VOCAB: u32 = 1 << 24;

/// `stop` of an `OK` [`SpeechStepAnswerRepr`]: the row held no number (its stop logits or its samples were not finite,
/// `tenta_tts::voxcpm2::flow::holds_no_number`), so it wrote no samples and its seat steps no more; the host ends the
/// request with an error and names the row on stderr (ABI 89, ADR-0013 amendment of 2026-12-18 on a speech row with no
/// number).
pub const SPEECH_STOP_NO_NUMBER: u32 = 2;

/// `kind` of a [`SpeechPositionRepr`]: a text id, `value < text_vocab`.
pub const SPEECH_POSITION_TEXT: u32 = 0;
/// `kind` of a [`SpeechPositionRepr`]: an audio position, `value` the index of a patch of the prompt's latents.
pub const SPEECH_POSITION_AUDIO: u32 = 1;

fn malformed(function: GroupFunction) -> PluginRefusal {
    PluginRefusal::MalformedBuffer { function }
}

/// **What a loaded speech model is (ABI 87, group 51, `get_speech_patches`; `max_prompt_positions` since ABI 88).**
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      out_sample_rate          (Hz of the samples a step writes)
/// 12      4      patch_samples            (samples one patch writes)
/// 16      4      patch_frames
/// 20      4      latent_width             (a patch's latents are patch_frames x latent_width numbers)
/// 24      4      reference_sample_rate    (Hz of encode_reference's input)
/// 28      4      reference_patch_samples  (input samples one latent patch reads)
/// 32      4      max_patches
/// 36      4      max_positions            (a seat's window: its prompt and its patches)
/// 40      4      max_steps                (the most flow steps a schedule may have)
/// 44      4      default_steps
/// 48      4      default_cfg              (f32)
/// 52      4      default_min_patches
/// 56      4      text_vocab
/// 60      4      audio_start
/// 64      4      audio_end
/// 68      4      ref_start
/// 72      4      ref_end
/// 76      4      max_prompt_positions     (the most positions one prefill_speech call takes, all rows together)
/// 80      8      stream_state_bytes       (a seat's state beside its keys and values)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SpeechPatchesInfoRepr {
    pub struct_size: usize,
    pub out_sample_rate: u32,
    pub patch_samples: u32,
    pub patch_frames: u32,
    pub latent_width: u32,
    pub reference_sample_rate: u32,
    pub reference_patch_samples: u32,
    pub max_patches: u32,
    pub max_positions: u32,
    pub max_steps: u32,
    pub default_steps: u32,
    pub default_cfg: f32,
    pub default_min_patches: u32,
    pub text_vocab: u32,
    pub audio_start: u32,
    pub audio_end: u32,
    pub ref_start: u32,
    pub ref_end: u32,
    pub max_prompt_positions: u32,
    pub stream_state_bytes: u64,
}

impl SpeechPatchesInfoRepr {
    /// What the host writes before the call, so an answer with a field the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        out_sample_rate: u32::MAX,
        patch_samples: u32::MAX,
        patch_frames: u32::MAX,
        latent_width: u32::MAX,
        reference_sample_rate: u32::MAX,
        reference_patch_samples: u32::MAX,
        max_patches: u32::MAX,
        max_positions: u32::MAX,
        max_steps: u32::MAX,
        default_steps: u32::MAX,
        default_cfg: f32::NAN,
        default_min_patches: u32::MAX,
        text_vocab: u32::MAX,
        audio_start: u32::MAX,
        audio_end: u32::MAX,
        ref_start: u32::MAX,
        ref_end: u32::MAX,
        max_prompt_positions: u32::MAX,
        stream_state_bytes: u64::MAX,
    };

    /// The latent numbers one patch holds: `patch_frames x latent_width`.
    #[must_use]
    pub const fn patch_floats(&self) -> usize {
        (self.patch_frames as usize).saturating_mul(self.latent_width as usize)
    }

    /// **The answer's own admission, on both sides of the boundary**: its size and every field written and inside its
    /// bound (rates of 8 to 192 kHz, a patch of at most [`SPEECH_MAX_PATCH_SAMPLES`] samples and
    /// [`SPEECH_MAX_PATCH_FLOATS`] latents, a window of `max_positions` positions with `max_patches` and a prompt call's `max_prompt_positions` below it, the default steps within
    /// `max_steps`, a finite non-negative CFG, the default
    /// least patches below `max_patches`, the four markers inside the vocabulary and a stream state that is not
    /// [`Self::UNWRITTEN`]'s).
    pub fn admit(&self) -> PluginResult<()> {
        let function = GroupFunction::GetSpeechPatches;
        crate::plugin::version::admit_struct_size(
            "SpeechPatchesInfoRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed(function))?;
        let rates = 8_000..=192_000;
        let floats = u64::from(self.patch_frames) * u64::from(self.latent_width);
        let sound = rates.contains(&self.out_sample_rate)
            && rates.contains(&self.reference_sample_rate)
            && (1..=SPEECH_MAX_PATCH_SAMPLES).contains(&self.patch_samples)
            && (1..=SPEECH_MAX_PATCH_SAMPLES).contains(&self.reference_patch_samples)
            && self.patch_frames >= 1
            && self.latent_width >= 1
            && floats <= u64::from(SPEECH_MAX_PATCH_FLOATS)
            && (1..=SPEECH_MAX_PATCHES).contains(&self.max_patches)
            && (1..=SPEECH_MAX_POSITIONS).contains(&self.max_positions)
            && self.max_patches < self.max_positions
            && (1..self.max_positions).contains(&self.max_prompt_positions)
            && (1..=SPEECH_MAX_FLOW_STEPS).contains(&self.max_steps)
            && (1..=self.max_steps).contains(&self.default_steps)
            && self.default_cfg.is_finite()
            && self.default_cfg >= 0.0
            && self.default_min_patches < self.max_patches
            && (1..=SPEECH_MAX_TEXT_VOCAB).contains(&self.text_vocab)
            && [
                self.audio_start,
                self.audio_end,
                self.ref_start,
                self.ref_end,
            ]
            .iter()
            .all(|marker| *marker < self.text_vocab)
            && self.stream_state_bytes != u64::MAX;
        if sound {
            Ok(())
        } else {
            Err(malformed(function))
        }
    }

    /// **An `encode_reference` call held to the model** (ABI 87), on both sides before any work: a reference of at
    /// least one whole `reference_patch_samples` patch and at most `max_patches`, and a destination of at least its
    /// patches' latents. Answers the patch count the call must answer.
    pub fn admit_reference(&self, samples: usize, latents: usize) -> PluginResult<u64> {
        let function = GroupFunction::EncodeReference;
        let per_patch = self.reference_patch_samples as usize;
        if per_patch == 0 || samples == 0 || !samples.is_multiple_of(per_patch) {
            return Err(malformed(function));
        }
        let patches = samples / per_patch;
        let need = patches.checked_mul(self.patch_floats());
        if patches > self.max_patches as usize || need.is_none_or(|need| latents < need) {
            return Err(malformed(function));
        }
        Ok(patches as u64)
    }
}

/// **One prompt position (ABI 87)**: `kind` [`SPEECH_POSITION_TEXT`] with a text id, or [`SPEECH_POSITION_AUDIO`] with
/// the index of a patch of the prompt's latents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SpeechPositionRepr {
    pub kind: u32,
    pub value: u32,
}

/// **One flow step (ABI 87)**: the device sets `x -= dt v` at time `t`, with `v` zero where `guided` is 0 and the
/// CFG-Zero* mix of the pass pair where it is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SpeechFlowStepRepr {
    pub t: f32,
    pub dt: f32,
    pub guided: u32,
    /// Zero.
    pub reserved: u32,
}

/// **A seat's prompt (ABI 87; one row's of `prefill_speech` since ABI 88).**
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       16     positions: SliceRepr<SpeechPositionRepr>  (1 to max_positions)
/// 24      16     latents: SliceRepr<f32>                   (the audio positions' patches, patch_floats each)
/// 40      16     flow: SliceRepr<SpeechFlowStepRepr>       (1 to max_steps)
/// 56      4      cfg (f32, finite)
/// 60      4      min_patches
/// 64      4      max_patches                               (min_patches <= max_patches <= the model's)
/// 68      4      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SpeechPrefillRepr {
    pub struct_size: usize,
    pub positions: SliceRepr<SpeechPositionRepr>,
    pub latents: SliceRepr<f32>,
    pub flow: SliceRepr<SpeechFlowStepRepr>,
    pub cfg: f32,
    pub min_patches: u32,
    pub max_patches: u32,
    /// Zero.
    pub reserved: u32,
}

impl SpeechPrefillRepr {
    /// **What can be admitted without following a pointer**, on both sides: the size, a zero reserved word, one to
    /// `max_prompt_positions` positions (ABI 88) and one to `max_steps` flow steps behind non-null pointers, whole latent patches, a
    /// finite CFG and `min_patches <= max_patches`, `max_patches` from one to the model's. The entries themselves are
    /// admitted by [`admit_speech_prefill`].
    pub fn admit(&self, info: &SpeechPatchesInfoRepr) -> PluginResult<()> {
        let function = GroupFunction::PrefillSpeech;
        crate::plugin::version::admit_struct_size(
            "SpeechPrefillRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed(function))?;
        let floats = info.patch_floats();
        let sound = self.reserved == 0
            && (1..=info.max_prompt_positions as usize).contains(&self.positions.len)
            && !self.positions.ptr.is_null()
            && (1..=info.max_steps as usize).contains(&self.flow.len)
            && !self.flow.ptr.is_null()
            && floats != 0
            && self.latents.len.is_multiple_of(floats)
            && self.latents.len / floats <= info.max_prompt_positions as usize
            && (self.latents.len == 0 || !self.latents.ptr.is_null())
            && self.cfg.is_finite()
            && self.min_patches <= self.max_patches
            && (1..=info.max_patches).contains(&self.max_patches);
        if sound {
            Ok(())
        } else {
            Err(malformed(function))
        }
    }
}

/// **A seat's prompt, borrowed**: the host's spelling of a [`SpeechPrefillRepr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechPrefillInput<'a> {
    pub positions: &'a [SpeechPositionRepr],
    pub latents: &'a [f32],
    pub flow: &'a [SpeechFlowStepRepr],
    pub cfg: f32,
    pub min_patches: u32,
    pub max_patches: u32,
}

impl SpeechPrefillInput<'_> {
    /// The representation of this prompt, pointing into the storage it borrows.
    #[must_use]
    pub fn repr(&self) -> SpeechPrefillRepr {
        SpeechPrefillRepr {
            struct_size: std::mem::size_of::<SpeechPrefillRepr>(),
            positions: SliceRepr::of(self.positions),
            latents: SliceRepr::of(self.latents),
            flow: SliceRepr::of(self.flow),
            cfg: self.cfg,
            min_patches: self.min_patches,
            max_patches: self.max_patches,
            reserved: 0,
        }
    }

    /// The patches of the prompt's latents.
    #[must_use]
    pub fn latent_patches(&self, info: &SpeechPatchesInfoRepr) -> usize {
        self.latents
            .len()
            .checked_div(info.patch_floats())
            .unwrap_or(0)
    }
}

/// **A seat's prompt, owned**: what a backend reads out of a [`SpeechPrefillRepr`] (`ffi::read_speech_prefill`) and the
/// worker bridge decodes.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechPrefill {
    pub positions: Vec<SpeechPositionRepr>,
    pub latents: Vec<f32>,
    pub flow: Vec<SpeechFlowStepRepr>,
    pub cfg: f32,
    pub min_patches: u32,
    pub max_patches: u32,
}

impl SpeechPrefill {
    /// The borrowed spelling of this prompt.
    #[must_use]
    pub fn input(&self) -> SpeechPrefillInput<'_> {
        SpeechPrefillInput {
            positions: &self.positions,
            latents: &self.latents,
            flow: &self.flow,
            cfg: self.cfg,
            min_patches: self.min_patches,
            max_patches: self.max_patches,
        }
    }
}

/// **A prompt held to the model, whole** (ABI 87), on both sides before any effect: the representation's rule
/// ([`SpeechPrefillRepr::admit`]), then every position (a text id inside the vocabulary, an audio position naming a
/// patch of the latents, no other kind) and every flow step (finite `t` and `dt`, `guided` zero or one, a zero reserved
/// word); a latent that is not finite is refused by name ([`PluginRefusal::NonFiniteSpeechLatents`]).
pub fn admit_speech_prefill(
    info: &SpeechPatchesInfoRepr,
    prefill: &SpeechPrefillInput<'_>,
) -> PluginResult<()> {
    let function = GroupFunction::PrefillSpeech;
    prefill.repr().admit(info)?;
    if !prefill.latents.iter().all(|latent| latent.is_finite()) {
        return Err(PluginRefusal::NonFiniteSpeechLatents);
    }
    let patches = prefill.latent_patches(info);
    let positions = prefill
        .positions
        .iter()
        .all(|position| match position.kind {
            SPEECH_POSITION_TEXT => position.value < info.text_vocab,
            SPEECH_POSITION_AUDIO => (position.value as usize) < patches,
            _ => false,
        });
    let flow = prefill.flow.iter().all(|step| {
        step.t.is_finite() && step.dt.is_finite() && step.guided <= 1 && step.reserved == 0
    });
    if positions && flow {
        Ok(())
    } else {
        Err(malformed(function))
    }
}

/// **One row of `prefill_speech` (ABI 88)**: the seat `slot`'s prompt.
///
/// ```text
/// offset  width  field
/// 0       4      slot
/// 4       4      reserved (zero)
/// 8       72     prompt: SpeechPrefillRepr
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SpeechPrefillRowRepr {
    pub slot: u32,
    /// Zero.
    pub reserved: u32,
    pub prompt: SpeechPrefillRepr,
}

/// **One prompt row, borrowed**: the host's spelling of a [`SpeechPrefillRowRepr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechPrefillRowInput<'a> {
    pub slot: u32,
    pub prompt: SpeechPrefillInput<'a>,
}

impl SpeechPrefillRowInput<'_> {
    /// The representation of this row, pointing into the storage its prompt borrows.
    #[must_use]
    pub fn repr(&self) -> SpeechPrefillRowRepr {
        SpeechPrefillRowRepr {
            slot: self.slot,
            reserved: 0,
            prompt: self.prompt.repr(),
        }
    }
}

/// **One prompt row, owned**: what a backend reads out of a [`SpeechPrefillRowRepr`] (`ffi::read_speech_prefill_rows`)
/// and the worker bridge decodes.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechPrefillRow {
    pub slot: u32,
    pub prompt: SpeechPrefill,
}

impl SpeechPrefillRow {
    /// The borrowed spelling of this row.
    #[must_use]
    pub fn input(&self) -> SpeechPrefillRowInput<'_> {
        SpeechPrefillRowInput {
            slot: self.slot,
            prompt: self.prompt.input(),
        }
    }
}

/// **A `prefill_speech` call held to the model, whole** (ABI 88), on both sides before any effect: one to
/// [`SPEECH_STEP_MAX_ROWS`] rows, each row's prompt admitted ([`admit_speech_prefill`]), no slot named twice, and the
/// rows' positions together at most `max_prompt_positions`.
pub fn admit_speech_prefill_rows(
    info: &SpeechPatchesInfoRepr,
    rows: &[SpeechPrefillRowInput<'_>],
) -> PluginResult<()> {
    let function = GroupFunction::PrefillSpeech;
    if !(1..=SPEECH_STEP_MAX_ROWS).contains(&rows.len()) {
        return Err(malformed(function));
    }
    let mut positions = 0_usize;
    for (index, row) in rows.iter().enumerate() {
        admit_speech_prefill(info, &row.prompt)?;
        positions = positions.saturating_add(row.prompt.positions.len());
        if rows
            .get(..index)
            .is_none_or(|earlier| earlier.iter().any(|seen| seen.slot == row.slot))
        {
            return Err(malformed(function));
        }
    }
    if positions > info.max_prompt_positions as usize {
        return Err(malformed(function));
    }
    Ok(())
}

/// **One row's answer of `prefill_speech` (ABI 88).**
///
/// ```text
/// offset  width  field
/// 0       4      status   (OK, BUSY where the pool cannot promise the seat now, or the row's own refusal)
/// 4       4      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SpeechPrefillAnswerRepr {
    pub status: u32,
    /// Zero.
    pub reserved: u32,
}

impl SpeechPrefillAnswerRepr {
    /// What the host writes before the call, so a row the backend never answered is refused.
    pub const UNWRITTEN: Self = Self {
        status: u32::MAX,
        reserved: 0,
    };

    /// **A call's answers held to their rules**: one a row, each written with a zero reserved word, and from the first
    /// `BUSY` row on every row `BUSY` (the seats are promised in row order, and a row behind one the pool could not
    /// promise is not tried).
    pub fn admit_all(answers: &[Self], rows: usize) -> PluginResult<()> {
        let busy = crate::plugin::status::Status::BUSY.0;
        let first_busy = answers
            .iter()
            .position(|answer| answer.status == busy)
            .unwrap_or(answers.len());
        let sound = answers.len() == rows
            && answers
                .iter()
                .all(|answer| answer.status != u32::MAX && answer.reserved == 0)
            && answers
                .get(first_busy..)
                .is_some_and(|rest| rest.iter().all(|answer| answer.status == busy));
        if sound {
            Ok(())
        } else {
            Err(malformed(GroupFunction::PrefillSpeech))
        }
    }
}

/// **One row of `step_speech_rows` (ABI 87)**: the seat `slot`'s next patch `patch` from `noise`, `patch_frames x
/// latent_width` numbers in `(channel, frame)` order.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SpeechStepRowRepr {
    pub slot: u32,
    pub patch: u32,
    pub noise: SliceRepr<f32>,
}

/// **One row, borrowed**: the host's spelling of a [`SpeechStepRowRepr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechStepInput<'a> {
    pub slot: u32,
    pub patch: u32,
    pub noise: &'a [f32],
}

impl SpeechStepInput<'_> {
    /// The representation of this row, pointing into the noise it borrows.
    #[must_use]
    pub fn repr(&self) -> SpeechStepRowRepr {
        SpeechStepRowRepr {
            slot: self.slot,
            patch: self.patch,
            noise: SliceRepr::of(self.noise),
        }
    }
}

/// **One row, owned**: what a backend reads out of a [`SpeechStepRowRepr`] (`ffi::read_speech_rows`) and the worker
/// bridge decodes.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechStepRow {
    pub slot: u32,
    pub patch: u32,
    pub noise: Vec<f32>,
}

impl SpeechStepRow {
    /// The borrowed spelling of this row.
    #[must_use]
    pub fn input(&self) -> SpeechStepInput<'_> {
        SpeechStepInput {
            slot: self.slot,
            patch: self.patch,
            noise: &self.noise,
        }
    }
}

/// **A `step_speech_rows` call's shape held to the model** (ABI 87), on both sides before any effect: one to
/// [`SPEECH_STEP_MAX_ROWS`] rows, a destination a row of at least `patch_samples` numbers, each row's noise exactly a
/// patch's latents, and no slot named twice.
pub fn admit_speech_rows(
    info: &SpeechPatchesInfoRepr,
    rows: &[SpeechStepInput<'_>],
    destinations: &[usize],
) -> PluginResult<()> {
    let function = GroupFunction::StepSpeechRows;
    let floats = info.patch_floats();
    let sound = (1..=SPEECH_STEP_MAX_ROWS).contains(&rows.len())
        && destinations.len() == rows.len()
        && destinations
            .iter()
            .all(|length| *length >= info.patch_samples as usize)
        && rows.iter().enumerate().all(|(index, row)| {
            row.noise.len() == floats
                && rows
                    .get(..index)
                    .is_some_and(|earlier| earlier.iter().all(|seen| seen.slot != row.slot))
        });
    if sound {
        Ok(())
    } else {
        Err(malformed(function))
    }
}

/// **One row's answer of `step_speech_rows` (ABI 87).**
///
/// ```text
/// offset  width  field
/// 0       8      samples  (written into the row's destination: patch_samples on OK, zero otherwise)
/// 8       4      stop     (1 where the seat steps no more, 2 where the row held no number, else 0)
/// 12      4      status   (OK, or the row's own refusal)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SpeechStepAnswerRepr {
    pub samples: u64,
    pub stop: u32,
    pub status: u32,
}

impl SpeechStepAnswerRepr {
    /// What the host writes before the call, so a row the backend never answered is refused.
    pub const UNWRITTEN: Self = Self {
        samples: u64::MAX,
        stop: u32::MAX,
        status: u32::MAX,
    };

    /// The answer of a row that held no number ([`SPEECH_STOP_NO_NUMBER`]): `OK`, no samples, its seat ended.
    pub const NO_NUMBER: Self = Self {
        samples: 0,
        stop: SPEECH_STOP_NO_NUMBER,
        status: 0,
    };

    /// Whether the row held no number ([`Self::NO_NUMBER`]).
    #[must_use]
    pub const fn holds_no_number(&self) -> bool {
        self.status == crate::plugin::status::Status::OK.0 && self.stop == SPEECH_STOP_NO_NUMBER
    }

    /// **A row's answer held to its rules**: an `OK` row wrote exactly `patch_samples` samples into a destination that
    /// holds them and a stop flag of zero or one, or is [`Self::NO_NUMBER`] (no samples); any other row wrote nothing,
    /// stops nothing and carries a status that is not [`Self::UNWRITTEN`]'s.
    pub fn admit(&self, info: &SpeechPatchesInfoRepr, destination_len: usize) -> PluginResult<()> {
        let ok = self.status == crate::plugin::status::Status::OK.0;
        let sound = self.status != u32::MAX
            && if self.holds_no_number() {
                self.samples == 0
            } else if ok {
                self.samples == u64::from(info.patch_samples)
                    && self.samples <= destination_len as u64
                    && self.stop <= 1
            } else {
                self.samples == 0 && self.stop == 0
            };
        if sound {
            Ok(())
        } else {
            Err(malformed(GroupFunction::StepSpeechRows))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_with_no_number_is_admitted_only_with_no_samples() {
        let info = SpeechPatchesInfoRepr {
            patch_samples: 4,
            ..SpeechPatchesInfoRepr::UNWRITTEN
        };
        assert!(SpeechStepAnswerRepr::NO_NUMBER.holds_no_number());
        assert!(SpeechStepAnswerRepr::NO_NUMBER.admit(&info, 4).is_ok());
        let wrote = SpeechStepAnswerRepr {
            samples: 4,
            ..SpeechStepAnswerRepr::NO_NUMBER
        };
        assert!(
            wrote.admit(&info, 4).is_err(),
            "a row with no number writes no samples"
        );
        let refused = SpeechStepAnswerRepr {
            status: crate::plugin::status::Status::INVALID.0,
            ..SpeechStepAnswerRepr::NO_NUMBER
        };
        assert!(!refused.holds_no_number());
        assert!(
            refused.admit(&info, 4).is_err(),
            "a refused row stops nothing"
        );
        let past = SpeechStepAnswerRepr {
            samples: 4,
            stop: SPEECH_STOP_NO_NUMBER + 1,
            status: 0,
        };
        assert!(past.admit(&info, 4).is_err());
    }

    /// **A latent that is not finite is refused by name, before any effect**, alone and as a row of a packed call; the
    /// same prompt with finite latents is admitted (the review of the GB10 VoxCPM2 prompt series, its High 3).
    #[test]
    fn a_prompt_whose_latents_are_not_finite_is_refused_by_name() {
        let info = SpeechPatchesInfoRepr {
            out_sample_rate: 48_000,
            patch_samples: 4,
            patch_frames: 1,
            latent_width: 2,
            reference_sample_rate: 16_000,
            reference_patch_samples: 4,
            max_patches: 64,
            max_positions: 256,
            max_prompt_positions: 128,
            max_steps: 10,
            default_steps: 2,
            default_cfg: 2.0,
            default_min_patches: 1,
            text_vocab: 100,
            audio_start: 101,
            audio_end: 102,
            ref_start: 103,
            ref_end: 104,
            ..SpeechPatchesInfoRepr::UNWRITTEN
        };
        let positions = [
            SpeechPositionRepr {
                kind: SPEECH_POSITION_AUDIO,
                value: 0,
            },
            SpeechPositionRepr {
                kind: SPEECH_POSITION_TEXT,
                value: 7,
            },
        ];
        let flow = [SpeechFlowStepRepr {
            t: 1.0,
            dt: 0.5,
            guided: 1,
            reserved: 0,
        }];
        let prompt = |latents: &[f32]| -> PluginResult<()> {
            let input = SpeechPrefillInput {
                positions: &positions,
                latents,
                flow: &flow,
                cfg: 2.0,
                min_patches: 1,
                max_patches: 8,
            };
            admit_speech_prefill(&info, &input)?;
            admit_speech_prefill_rows(
                &info,
                &[SpeechPrefillRowInput {
                    slot: 0,
                    prompt: input,
                }],
            )
        };
        assert!(prompt(&[0.5, -0.25]).is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let refusal = prompt(&[0.5, bad]).expect_err("a latent that is not finite");
            assert!(matches!(refusal, PluginRefusal::NonFiniteSpeechLatents));
            assert!(refusal.to_string().contains("not finite"), "{refusal}");
        }
    }
}
