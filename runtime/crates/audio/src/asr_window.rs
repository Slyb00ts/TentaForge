// =============================================================================
// File: asr_window.rs
// Description: The window and row arithmetic of Qwen3-ASR's audio encoder: the padding the reference applies to the samples, the valid mel frames, the rows an encoder window leaves, and where a long clip is cut into windows.
// Example: let rows = tenta_audio::asr_window::rows_for_frames(3_000); // 390
// =============================================================================

//! **The reference's arithmetic, in one place.** The Hugging Face `Qwen3ASRFeatureExtractor` zero-pads the waveform to
//! at least [`MIN_SAMPLES`] and to 30 s, takes the log-mel over all of it (the clamp's maximum is over the whole padded
//! spectrogram), and keeps `ceil(real samples / 160)` frames as valid. The audio tower cuts the frames into conv chunks of
//! [`CHUNK_FRAMES`] frames of [`ROWS_PER_CHUNK`] rows each (the last chunk shorter), and attends inside blocks of
//! [`ATTENTION_CHUNKS`] chunks. A window the host hands the backend is one or more whole attention blocks, so every
//! window is independent of every other and the rows of a long clip are those of one pass over it.

use crate::mel::{HOP, WINDOW_FRAMES, WINDOW_SAMPLES};

/// Frames of one convolution chunk (`2 * n_window`).
pub const CHUNK_FRAMES: usize = 100;
/// Rows one full chunk leaves: three stride-2 steps, 100, 50, 25, 13.
pub const ROWS_PER_CHUNK: usize = 13;
/// Chunks one attention block spans (`n_window_infer / CHUNK_FRAMES`).
pub const ATTENTION_CHUNKS: usize = 8;
/// Frames of one attention block.
pub const ATTENTION_FRAMES: usize = CHUNK_FRAMES * ATTENTION_CHUNKS;
/// The fewest samples the extractor takes: shorter audio is zero-padded to this.
pub const MIN_SAMPLES: usize = 8_000;
/// Frames of the windows a clip longer than one encoder window is cut into: three attention blocks.
pub const CUT_FRAMES: usize = 3 * ATTENTION_FRAMES;

/// **The samples the log-mel is taken over**: zero-padded to [`MIN_SAMPLES`], then to 30 s; longer audio keeps its length.
#[must_use]
pub fn padded_samples(samples: &[f32]) -> Vec<f32> {
    let mut padded = samples.to_vec();
    padded.resize(padded.len().max(MIN_SAMPLES).max(WINDOW_SAMPLES), 0.0);
    padded
}

/// **The mel frames that carry audio** for `samples` real samples: `ceil(n / 160)` of the padded audio up to 30 s, and
/// `n / 160` past it (the reference drops the last, partial frame of a clip longer than its padding).
#[must_use]
pub fn valid_frames(samples: usize) -> usize {
    let samples = samples.max(MIN_SAMPLES);
    if samples <= WINDOW_SAMPLES {
        samples.div_ceil(HOP)
    } else {
        samples / HOP
    }
}

/// One stride-2, kernel-3, padding-1 convolution's output length.
const fn halve(length: usize) -> usize {
    if length == 0 { 0 } else { (length - 1) / 2 + 1 }
}

/// **Rows an encoder window of `frames` frames leaves**: 13 for every full chunk, and the three halvings of the rest.
#[must_use]
pub const fn rows_for_frames(frames: usize) -> usize {
    ROWS_PER_CHUNK * (frames / CHUNK_FRAMES) + halve(halve(halve(frames % CHUNK_FRAMES)))
}

/// **The windows a clip of `valid` frames is encoded in**, `(first frame, frames)` each: one window up to 30 s (what the
/// reference does), else cuts of [`CUT_FRAMES`] frames and a shorter last one, every cut on an attention-block boundary.
#[must_use]
pub fn windows(valid: usize) -> Vec<(usize, usize)> {
    if valid <= WINDOW_FRAMES {
        return vec![(0, valid)];
    }
    (0..valid)
        .step_by(CUT_FRAMES)
        .map(|first| (first, CUT_FRAMES.min(valid - first)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_follow_the_reference_length_formula() {
        // `_get_feat_extract_output_lengths` of the reference, written out independently.
        let reference = |n: usize| {
            let leave = n % 100;
            let feat = if leave == 0 { 0 } else { (leave - 1) / 2 + 1 };
            let tail = if feat == 0 {
                0
            } else {
                ((feat - 1) / 2 + 1 - 1) / 2 + 1
            };
            tail + (n / 100) * 13
        };
        for n in 0..=6_000 {
            assert_eq!(rows_for_frames(n), reference(n), "{n}");
        }
        assert_eq!(rows_for_frames(3_000), 390);
        assert_eq!(rows_for_frames(100), 13);
        assert_eq!(rows_for_frames(1), 1);
        assert_eq!(rows_for_frames(99), 13);
        assert_eq!(rows_for_frames(51), 7);
    }

    #[test]
    fn valid_frames_follow_the_attention_mask() {
        assert_eq!(valid_frames(0), 50);
        assert_eq!(valid_frames(8_000), 50);
        assert_eq!(valid_frames(8_001), 51);
        assert_eq!(valid_frames(246_490), 1_541);
        assert_eq!(valid_frames(480_000), 3_000);
        assert_eq!(valid_frames(480_160), 3_001);
        assert_eq!(valid_frames(480_159), 3_000);
    }

    #[test]
    fn padding_reaches_the_minimum_and_thirty_seconds_and_never_truncates() {
        assert_eq!(padded_samples(&[1.0; 10]).len(), 480_000);
        assert_eq!(
            padded_samples(&[1.0; 10])
                .iter()
                .filter(|v| **v != 0.0)
                .count(),
            10
        );
        assert_eq!(padded_samples(&vec![0.5; 500_000]).len(), 500_000);
    }

    #[test]
    fn long_clips_are_cut_on_attention_block_boundaries_and_lose_no_row() {
        assert_eq!(windows(3_000), vec![(0, 3_000)]);
        assert_eq!(windows(3_001), vec![(0, 2_400), (2_400, 601)]);
        for valid in [3_001_usize, 4_800, 4_801, 7_777, 12_000] {
            let cuts = windows(valid);
            assert_eq!(cuts.iter().map(|c| c.1).sum::<usize>(), valid);
            assert!(
                cuts.iter()
                    .all(|c| c.0 % ATTENTION_FRAMES == 0 && (1..=3_000).contains(&c.1))
            );
            // rows of the cuts equal rows of one pass over the whole clip
            assert_eq!(
                cuts.iter().map(|c| rows_for_frames(c.1)).sum::<usize>(),
                rows_for_frames(valid),
                "{valid}"
            );
        }
    }
}
