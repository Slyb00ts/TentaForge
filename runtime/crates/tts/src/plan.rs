// =============================================================================
// File: plan.rs
// Description: The host steps between the duration predictor and the flow: log durations to frames per token, and the frame to token index that expands the prior.
// Example: let widths = tenta_tts::plan::widths(&log_durations, 1.0, 256);
// =============================================================================

/// The most frames one id lasts in a Piper voice: 64 frames is 0.74 s at the 22 050 Hz voices' hop of 256, far past
/// any phoneme at the longest length scale a voice admits. The voice block carries it (ADR-0013 amendment of
/// 2026-11-01).
pub const MAX_FRAMES_PER_ID: u32 = 64;

/// Frames each token lasts, in f32 and on the integer count before the length regulator
/// (ADR-0013 amendment of 2026-11-01): `min(ceil(exp(log_duration) * length_scale), max_frames)`,
/// never negative.
#[must_use]
pub fn widths(log_durations: &[f32], length_scale: f32, max_frames: usize) -> Vec<usize> {
    log_durations
        .iter()
        .map(|w| ((w.exp() * length_scale).ceil().max(0.0) as usize).min(max_frames))
        .collect()
}

/// For each output frame, the token it belongs to. At least one frame is produced.
#[must_use]
pub fn frame_tokens(widths: &[usize]) -> Vec<u32> {
    let frames = widths.iter().sum::<usize>().max(1);
    let mut index = Vec::with_capacity(frames);
    for (token, width) in widths.iter().enumerate() {
        index.extend(std::iter::repeat_n(token as u32, *width));
    }
    index.truncate(frames);
    while index.len() < frames {
        index.push(0);
    }
    index
}
