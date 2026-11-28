// =============================================================================
// File: decision.rs
// Description: Language detection, greedy choice with its log-probability, the no-speech probability, and the temperature-fallback and skip rules.
// Example: let (token, logprob) = decision::greedy(&filtered_logits);
// =============================================================================

use crate::TokenLayout;
use crate::filters::{log_sum_exp, log_sum_exp_scaled};

/// The temperatures tried in turn when a decoding is judged bad.
pub const TEMPERATURES: [f32; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];

/// **The thresholds of the fallback and skip rules**, the reference's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FallbackThresholds {
    /// A compression ratio above this means the text repeats itself.
    pub compression_ratio: f32,
    /// A sure decoding that ended on its own may repeat itself up to this ratio (see [`needs_fallback`]).
    pub finished_compression_ratio: f32,
    /// The bytes its text must still compress to for that: a loop of a short phrase compresses to almost nothing.
    pub finished_compressed_bytes: usize,
    /// The attempts after which the ladder stops while every attempt so far failed only by low log-probability (see
    /// [`FallbackThresholds::stops_after`]).
    pub unsure_attempts: usize,
    /// An average log-probability below this means the decoding is unsure.
    pub log_probability: f32,
    /// A no-speech probability above this means the window may be silent.
    pub no_speech: f32,
}

impl FallbackThresholds {
    /// **Whether the ladder stops after `attempts` attempts, none of which passed.** It does when every one of them
    /// ended by its own choice with a compression ratio within the reference's bound, so the only failure is a low average
    /// log-probability, and `unsure_attempts` have been made: an unsure window costs at most that many decodings, and
    /// rescues at hotter temperatures are given up. The reference climbs all six temperatures. A window that fails by
    /// repetition, or was cut at the length limit, keeps the whole ladder.
    #[must_use]
    pub const fn stops_after(&self, attempts: usize, only_unsure: bool) -> bool {
        only_unsure && attempts >= self.unsure_attempts
    }
}

impl Default for FallbackThresholds {
    fn default() -> Self {
        Self {
            compression_ratio: 2.4,
            finished_compression_ratio: 4.8,
            finished_compressed_bytes: 64,
            unsure_attempts: 3,
            log_probability: -1.0,
            no_speech: 0.6,
        }
    }
}

/// **The language of a window**: the softmax of the logits row at `<|startoftranscript|>` over the language tokens
/// alone, and its argmax. `None` for an English-only vocabulary or a row shorter than the vocabulary.
#[must_use]
pub fn detect_language(logits: &[f32], layout: &TokenLayout) -> Option<(u32, Vec<f32>)> {
    if !layout.is_multilingual() {
        return None;
    }
    let range = layout.language_tokens();
    let row = logits.get(range.start as usize..range.end as usize)?;
    let normaliser = log_sum_exp(row);
    let probabilities: Vec<f32> = row.iter().map(|v| (v - normaliser).exp()).collect();
    let (best, _) =
        probabilities
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(at, high), (i, p)| {
                if *p > high { (i, *p) } else { (at, high) }
            });
    Some((range.start + best as u32, probabilities))
}

/// **The probability the window holds no speech**: the softmax of the *unfiltered* logits row at the start token,
/// taken at the no-speech token. `None` when the vocabulary has no such token to read or the row is short.
#[must_use]
pub fn no_speech_probability(logits_at_start: &[f32], layout: &TokenLayout) -> Option<f32> {
    if !layout.is_multilingual() {
        return None;
    }
    let value = *logits_at_start.get(layout.no_speech as usize)?;
    Some((value - log_sum_exp(logits_at_start)).exp())
}

/// **The greedy choice**: the first index of the largest value of the filtered row, and its log-probability
/// under the log-softmax of that row. `None` for an empty row or one with no finite value.
#[must_use]
pub fn greedy(filtered: &[f32]) -> Option<(u32, f32)> {
    greedy_known(filtered, None)
}

/// [`greedy`] given the row's log-sum-exp when the caller already has it for exactly this row (the value
/// [`crate::filters::Filters::apply`] answers); the bits are the same as computing it here.
#[must_use]
pub fn greedy_known(filtered: &[f32], normaliser: Option<f32>) -> Option<(u32, f32)> {
    let value = filtered.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let best = filtered.iter().position(|v| *v == value)?;
    if value == f32::NEG_INFINITY {
        return None;
    }
    let logprob = value - normaliser.unwrap_or_else(|| log_sum_exp(filtered));
    Some((best as u32, logprob))
}

/// **A choice at a temperature above zero**: the index `uniform` (in `[0, 1)`) selects from the softmax of
/// `filtered / temperature`, and the log-probability of that index under the **unscaled** log-softmax, which is what
/// the reference accumulates. The draw comes from the project's seeded sampler, so the function is deterministic.
/// `known` is the row's log-sum-exp when the caller has it for exactly this row, as for [`greedy_known`].
#[must_use]
pub fn sample(
    filtered: &[f32],
    temperature: f32,
    uniform: f32,
    known: Option<f32>,
) -> Option<(u32, f32)> {
    if temperature <= 0.0 {
        return greedy_known(filtered, known);
    }
    let normaliser = log_sum_exp_scaled(filtered, temperature);
    if normaliser == f32::NEG_INFINITY {
        return None;
    }
    let mut cumulative = 0.0_f32;
    let mut chosen = None;
    for (i, v) in filtered.iter().enumerate() {
        if *v == f32::NEG_INFINITY {
            continue;
        }
        let p = (v / temperature - normaliser).exp();
        if p > 0.0 {
            chosen = Some(i);
            cumulative += p;
            if uniform < cumulative {
                break;
            }
        }
    }
    let at = chosen?;
    let logprob = filtered.get(at).copied()? - known.unwrap_or_else(|| log_sum_exp(filtered));
    Some((at as u32, logprob))
}

/// **The average log-probability of a decoding**: the sum over its tokens divided by their count plus one (the end
/// of text is counted), as the reference computes it.
#[must_use]
pub fn average_log_probability(sum: f32, tokens: usize) -> f32 {
    sum / (tokens + 1) as f32
}

/// **Whether a decoding is retried at the next temperature.** Too unsure (an average log-probability below its
/// threshold), or too repetitive; but a window that is probably silent and unsure is not retried (the reference
/// treats it as silence).
///
/// **Repetition** is the compression ratio of the decoded text. The reference retries above `compression_ratio`
/// whatever else holds, so a sentence said twice in a window (a ratio of 2.5) or three times (3.75) climbs the whole
/// ladder to temperature 1 and costs six decodings for the answer the first one gave. Here a decoding that was sure of
/// itself (its average log-probability at or above the threshold), ended with the end of text by its own choice rather
/// than at the length limit, and whose text still compresses to at least `finished_compressed_bytes` (it holds a
/// sentence's worth of content, not a short phrase said over and over) is retried only above
/// `finished_compression_ratio`. A loop of a short phrase, or one running to the limit, still compresses past the
/// bounds or into too few bytes. Whisper.cpp measures repetition differently, by the entropy of the tokens of a
/// decoding longer than 32 tokens, which repeated speech with many distinct words does not fall under. A second
/// departure, in the ladder rather than in this rule: [`FallbackThresholds::stops_after`].
#[must_use]
pub fn needs_fallback(
    thresholds: &FallbackThresholds,
    compression_ratio: f32,
    compressed_bytes: usize,
    average_log_probability: f32,
    no_speech: Option<f32>,
    finished: bool,
) -> bool {
    let sure = average_log_probability >= thresholds.log_probability;
    let allowed = if sure && finished && compressed_bytes >= thresholds.finished_compressed_bytes {
        thresholds.finished_compression_ratio
    } else {
        thresholds.compression_ratio
    };
    let mut retry = compression_ratio > allowed || !sure;
    if no_speech.is_some_and(|p| p > thresholds.no_speech) && !sure {
        retry = false;
    }
    retry
}

/// **Whether the window is skipped as silence**: a no-speech probability above its threshold, unless the decoding was
/// confident anyway (an average log-probability above the threshold).
#[must_use]
pub fn skip_as_silence(
    thresholds: &FallbackThresholds,
    average_log_probability: f32,
    no_speech: Option<f32>,
) -> bool {
    no_speech.is_some_and(|p| p > thresholds.no_speech)
        && average_log_probability <= thresholds.log_probability
}
