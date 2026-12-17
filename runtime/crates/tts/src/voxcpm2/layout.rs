// =============================================================================
// File: layout.rs
// Description: VoxCPM2's prompt as positions: text ids and latent patches in upstream's four modes (zero-shot, a reference voice, a continuation, both), the one layout every backend's prefill takes (ADR-0071).
// Example: let prompt = SpeechPrompt::build(&ids, &Voice::None, SpecialTokens::VOXCPM2, 256);
// =============================================================================

/// **One position of a prompt**: a text id, or an audio position whose input is a patch of the prompt's latents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    Text(u32),
    /// The index of the patch in [`SpeechPrompt::latents`].
    Audio(u32),
}

/// The tokens that frame a request's audio (`SpeechPatchesInfoRepr`'s four ids).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    pub audio_start: u32,
    pub ref_start: u32,
    pub ref_end: u32,
}

impl SpecialTokens {
    /// VoxCPM2's own (upstream's `audio_start_token`, `ref_audio_start_token`, `ref_audio_end_token`).
    pub const VOXCPM2: Self = Self {
        audio_start: 101,
        ref_start: 103,
        ref_end: 104,
    };
}

/// **The voice a request speaks in**, as encoded latents (`patch_width` floats a patch).
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Voice {
    /// Zero-shot: the model's own voice.
    #[default]
    None,
    /// A reference voice, isolated between `ref_start` and `ref_end` (upstream's reference mode).
    Reference(Vec<f32>),
    /// A continuation of a prompt audio whose transcript leads the text (upstream's continuation mode).
    Continuation(Vec<f32>),
    /// Both: a reference, then the continuation of a prompt audio.
    Both {
        reference: Vec<f32>,
        prompt: Vec<f32>,
    },
}

/// **A prompt laid out for `prefill_speech`**: the positions, the latents their audio positions name, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechPrompt {
    pub positions: Vec<Position>,
    pub latents: Vec<f32>,
}

impl SpeechPrompt {
    /// **The layout of upstream's `_generate`**: `text_ids` is the tokenized text (a continuation's transcript and the
    /// target text tokenized as one string), closed here by `audio_start`; a reference comes first between its two
    /// tokens, a continuation's patches last. `patch_width` is the floats of one patch (`patch_frames x latent_width`).
    ///
    /// # Panics
    /// A voice whose latents are not whole patches.
    #[must_use]
    pub fn build(
        text_ids: &[u32],
        voice: &Voice,
        special: SpecialTokens,
        patch_width: usize,
    ) -> Self {
        let mut prompt = Self {
            positions: Vec::new(),
            latents: Vec::new(),
        };
        let (reference, continuation) = match voice {
            Voice::None => (None, None),
            Voice::Reference(reference) => (Some(reference), None),
            Voice::Continuation(prompt) => (None, Some(prompt)),
            Voice::Both { reference, prompt } => (Some(reference), Some(prompt)),
        };
        if let Some(reference) = reference {
            prompt.positions.push(Position::Text(special.ref_start));
            prompt.push_patches(reference, patch_width);
            prompt.positions.push(Position::Text(special.ref_end));
        }
        prompt
            .positions
            .extend(text_ids.iter().map(|&id| Position::Text(id)));
        prompt.positions.push(Position::Text(special.audio_start));
        if let Some(continuation) = continuation {
            prompt.push_patches(continuation, patch_width);
        }
        prompt
    }

    fn push_patches(&mut self, latents: &[f32], patch_width: usize) {
        assert!(
            patch_width > 0 && latents.len().is_multiple_of(patch_width),
            "latents of {} floats are not whole patches of {patch_width}",
            latents.len()
        );
        let first = self.latents.len() / patch_width;
        let count = latents.len() / patch_width;
        self.positions
            .extend((first..first + count).map(|patch| Position::Audio(patch as u32)));
        self.latents.extend_from_slice(latents);
    }

    /// **The patch the request's first patch follows**: the last position's patch, zeros at a text position (upstream's
    /// `prefix_feat_cond = feat[:, -1]`).
    #[must_use]
    pub fn previous_patch(&self, patch_width: usize) -> Vec<f32> {
        match self.positions.last() {
            Some(Position::Audio(patch)) => self
                .latents
                .chunks_exact(patch_width)
                .nth(*patch as usize)
                .map_or_else(|| vec![0.0; patch_width], <[f32]>::to_vec),
            _ => vec![0.0; patch_width],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 4;

    #[test]
    fn zero_shot_is_the_text_and_audio_start() {
        let prompt = SpeechPrompt::build(&[5, 6], &Voice::None, SpecialTokens::VOXCPM2, W);
        assert_eq!(
            prompt.positions,
            [Position::Text(5), Position::Text(6), Position::Text(101)]
        );
        assert!(prompt.latents.is_empty());
        assert_eq!(prompt.previous_patch(W), [0.0; W]);
    }

    #[test]
    fn a_reference_leads_between_its_tokens() {
        let voice = Voice::Reference(vec![1.0; 2 * W]);
        let prompt = SpeechPrompt::build(&[5], &voice, SpecialTokens::VOXCPM2, W);
        assert_eq!(
            prompt.positions,
            [
                Position::Text(103),
                Position::Audio(0),
                Position::Audio(1),
                Position::Text(104),
                Position::Text(5),
                Position::Text(101)
            ]
        );
        assert_eq!(prompt.previous_patch(W), [0.0; W]);
    }

    #[test]
    fn a_continuation_trails_and_its_last_patch_leads_the_flow() {
        let mut latents = vec![0.0; W];
        latents.extend([1.0, 2.0, 3.0, 4.0]);
        let voice = Voice::Both {
            reference: vec![9.0; W],
            prompt: latents,
        };
        let prompt = SpeechPrompt::build(&[5], &voice, SpecialTokens::VOXCPM2, W);
        assert_eq!(prompt.positions.len(), 3 + 2 + 2);
        assert_eq!(
            &prompt.positions[5..],
            [Position::Audio(1), Position::Audio(2)]
        );
        assert_eq!(prompt.previous_patch(W), [1.0, 2.0, 3.0, 4.0]);
    }
}
