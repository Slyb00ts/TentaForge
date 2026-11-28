// =============================================================================
// File: segments.rs
// Description: How the tokens of one decoded window become timed segments, and how far the window cursor moves before the next window.
// Example: let split = segments::split(&tokens, &layout, time_offset, window_seconds);
// =============================================================================

use crate::TokenLayout;
use crate::tokens::TIME_PRECISION;

/// Mel frames a timestamp step stands for: 3000 frames cover 1500 positions, so one position is two frames.
pub const FRAMES_PER_POSITION: usize = 2;
/// Mel frames in a 30 s window.
pub const WINDOW_FRAMES: usize = 3_000;

/// One timed piece of text.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedSegment {
    /// Seconds from the start of the audio.
    pub start: f64,
    /// Seconds from the start of the audio.
    pub end: f64,
    /// The tokens, timestamps included.
    pub tokens: Vec<u32>,
}

/// The segments of a window and where the next window starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// The segments, in order.
    pub segments: Vec<TimedSegment>,
    /// Mel frames to advance the window cursor by.
    pub advance_frames: usize,
}

/// **Cuts a decoded window into segments** exactly as the reference's `transcribe` does.
///
/// A segment ends where two timestamps stand side by side (`<|a|><|b|>`: the first closes a segment, the second opens
/// the next). When the tokens end on a lone timestamp the window held no speech after it and the cursor moves a whole
/// window; otherwise the unfinished last segment is dropped and the cursor moves to the last timestamp. With no pair
/// at all the window is one segment lasting to its last timestamp (or the whole window when there is none), and the
/// cursor moves a whole window. `window_frames` is the frames the window really covered (`min(3000, content left)`),
/// `window_seconds` the same in seconds.
#[must_use]
pub fn split(
    tokens: &[u32],
    layout: &TokenLayout,
    time_offset: f64,
    window_frames: usize,
    window_seconds: f64,
) -> Split {
    let begin = layout.timestamp_begin;
    let is_timestamp: Vec<bool> = tokens.iter().map(|t| *t >= begin).collect();
    let single_ending = is_timestamp.len() >= 2
        && is_timestamp.get(is_timestamp.len() - 2) == Some(&false)
        && is_timestamp.last() == Some(&true);
    let mut cuts: Vec<usize> = (1..tokens.len())
        .filter(|i| is_timestamp.get(i - 1) == Some(&true) && is_timestamp.get(*i) == Some(&true))
        .collect();
    if cuts.is_empty() {
        let last = tokens.iter().copied().rfind(|t| *t >= begin);
        let duration = match last {
            Some(token) if token != begin => f64::from(token - begin) * TIME_PRECISION,
            _ => window_seconds,
        };
        return Split {
            segments: vec![TimedSegment {
                start: time_offset,
                end: time_offset + duration,
                tokens: tokens.to_vec(),
            }],
            advance_frames: window_frames,
        };
    }
    if single_ending {
        cuts.push(tokens.len());
    }
    let mut segments = Vec::with_capacity(cuts.len());
    let mut from = 0;
    for cut in &cuts {
        let piece = tokens.get(from..*cut).unwrap_or_default();
        let first = piece
            .first()
            .copied()
            .unwrap_or(begin)
            .saturating_sub(begin);
        let last = piece.last().copied().unwrap_or(begin).saturating_sub(begin);
        segments.push(TimedSegment {
            start: time_offset + f64::from(first) * TIME_PRECISION,
            end: time_offset + f64::from(last) * TIME_PRECISION,
            tokens: piece.to_vec(),
        });
        from = *cut;
    }
    let advance_frames = if single_ending {
        window_frames
    } else {
        let last = tokens
            .get(from.saturating_sub(1))
            .copied()
            .unwrap_or(begin)
            .saturating_sub(begin);
        last as usize * FRAMES_PER_POSITION
    };
    Split {
        segments,
        advance_frames,
    }
}
