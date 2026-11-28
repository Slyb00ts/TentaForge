// =============================================================================
// File: filters.rs
// Description: The logit filters applied before a token is chosen: blank suppression at the start, the fixed suppress list, and the timestamp rules (pairs, monotonic times, the initial limit, and the timestamp-versus-text mass rule).
// Example: Filters::new(&layout, &suppress, &blank, true, Some(50)).apply(&mut logits, &sampled);
// =============================================================================

use crate::TokenLayout;

/// **The logit filters of one decoding**, in the reference's order: `SuppressBlank` (at the first sampled position
/// only), `SuppressTokens`, then `ApplyTimestampRules` when timestamps are on.
#[derive(Clone, Debug)]
pub struct Filters<'a> {
    layout: &'a TokenLayout,
    suppress: &'a [u32],
    blank: &'a [u32],
    timestamps: bool,
    max_initial_timestamp_index: Option<usize>,
}

impl<'a> Filters<'a> {
    /// `suppress` is the always-suppressed list (see [`always_suppressed`] and the reference's non-speech symbol
    /// tokens, which the host derives from its tokenizer); `blank` is the token of a single space and the end of text,
    /// suppressed at the first position; `max_initial_timestamp_index` is `round(max_initial_timestamp / 0.02)`, 50 by
    /// default.
    #[must_use]
    pub const fn new(
        layout: &'a TokenLayout,
        suppress: &'a [u32],
        blank: &'a [u32],
        timestamps: bool,
        max_initial_timestamp_index: Option<usize>,
    ) -> Self {
        Self {
            layout,
            suppress,
            blank,
            timestamps,
            max_initial_timestamp_index,
        }
    }

    /// **Filters `logits` in place** for the position after `sampled` (the tokens chosen so far in this window,
    /// not the prompt). `logits` is the whole vocabulary row.
    ///
    /// Answers the log-sum-exp of the filtered row when the timestamp rules had it and left the row as they
    /// measured it, so a greedy choice need not compute it again ([`crate::decision::greedy_known`]); `None`
    /// otherwise.
    pub fn apply(&self, logits: &mut [f32], sampled: &[u32]) -> Option<f32> {
        if sampled.is_empty() {
            mask(logits, self.blank);
        }
        mask(logits, self.suppress);
        if self.timestamps {
            self.timestamp_rules(logits, sampled)
        } else {
            None
        }
    }

    fn timestamp_rules(&self, logits: &mut [f32], sampled: &[u32]) -> Option<f32> {
        let layout = self.layout;
        let begin = layout.timestamp_begin as usize;
        mask(logits, &[layout.no_timestamps]);
        let is_timestamp = |token: &u32| *token >= layout.timestamp_begin;
        let last_was_timestamp = sampled.last().is_some_and(is_timestamp);
        let penultimate_was_timestamp =
            sampled.len() < 2 || sampled.get(sampled.len() - 2).is_some_and(is_timestamp);
        if last_was_timestamp {
            if penultimate_was_timestamp {
                // Has to be a non-timestamp.
                fill(logits, begin..logits.len());
            } else {
                // Cannot be a normal text token.
                fill(logits, 0..layout.eot as usize);
            }
        }
        if let Some(last) = sampled.iter().copied().rfind(is_timestamp) {
            // Timestamps shouldn't decrease, and a segment has a nonzero length.
            let floor = if last_was_timestamp && !penultimate_was_timestamp {
                last
            } else {
                last + 1
            };
            fill(logits, begin..(floor as usize).min(logits.len()));
        }
        if sampled.is_empty() {
            // The first token is a timestamp, no later than the initial limit.
            fill(logits, 0..begin);
            if let Some(index) = self.max_initial_timestamp_index {
                fill(logits, (begin + index + 1).min(logits.len())..logits.len());
            }
        }
        // If the mass over timestamps beats every text token, sample a timestamp.
        let normaliser = log_sum_exp(logits);
        let timestamps = logits.get(begin..).map_or(f32::NEG_INFINITY, log_sum_exp) - normaliser;
        let best_text = logits.get(..begin).map_or(f32::NEG_INFINITY, |text| {
            text.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        }) - normaliser;
        if timestamps > best_text {
            fill(logits, 0..begin);
            None
        } else {
            // the row is as `normaliser` measured it
            Some(normaliser)
        }
    }
}

/// The ids a decoding always suppresses besides the symbol tokens: the tasks, the starts, and the no-speech token.
#[must_use]
pub fn always_suppressed(layout: &TokenLayout) -> Vec<u32> {
    let mut out = vec![
        layout.transcribe,
        layout.translate,
        layout.sot,
        layout.sot_prev,
        layout.sot_lm,
    ];
    if layout.is_multilingual() {
        out.push(layout.no_speech);
    }
    out
}

/// **The non-speech symbol tokens** the reference suppresses beside [`always_suppressed`]
/// (`openai/whisper` `tokenizer.py`, `non_speech_tokens`): the first tokens of `" -"` and `" '"`, every listed symbol
/// that is one token alone or after a space, and the first token of each musical symbol (which
/// takes more than one). `vocabulary` is the model's byte vocabulary in token-id order; a symbol is
/// one token when an entry is exactly its bytes, and the first token of a longer one is the longest
/// entry its bytes start with (for every musical symbol of the GPT-2 and the multilingual vocabularies
/// that is BPE's first token too, checked against the reference tokenizer). Sorted, without duplicates.
#[must_use]
pub fn non_speech_tokens(vocabulary: &[Vec<u8>]) -> Vec<u32> {
    let id_of = |bytes: &[u8]| -> Option<u32> {
        vocabulary
            .iter()
            .position(|entry| entry.as_slice() == bytes)
            .and_then(|index| u32::try_from(index).ok())
    };
    let first_of = |bytes: &[u8]| -> Option<u32> {
        (1..=bytes.len())
            .rev()
            .find_map(|end| id_of(bytes.get(..end)?))
    };
    let mut symbols: Vec<String> = "\"#()*+/:;<=>@[\\]^_`{|}~「」『』"
        .chars()
        .map(String::from)
        .collect();
    symbols.extend(
        "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪"
            .split(' ')
            .map(str::to_owned),
    );
    let miscellaneous: Vec<String> = "♩♪♫♬♭♮♯".chars().map(String::from).collect();
    // the reference adds the first token of `" -"` and of `" '"` whatever they encode to
    let mut out: Vec<u32> = [first_of(b" -"), first_of(b" '")]
        .into_iter()
        .flatten()
        .collect();
    for symbol in symbols.iter().chain(miscellaneous.iter()) {
        let spaced = format!(" {symbol}");
        for text in [symbol.as_str(), spaced.as_str()] {
            if let Some(id) = id_of(text.as_bytes()) {
                out.push(id);
            } else if miscellaneous.contains(symbol)
                && let Some(id) = first_of(text.as_bytes())
            {
                out.push(id);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn mask(logits: &mut [f32], tokens: &[u32]) {
    for token in tokens {
        if let Some(slot) = logits.get_mut(*token as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
}

fn fill(logits: &mut [f32], range: core::ops::Range<usize>) {
    if let Some(slots) = logits.get_mut(range) {
        slots.fill(f32::NEG_INFINITY);
    }
}

/// `log(sum(exp(x)))`, stable.
#[must_use]
pub fn log_sum_exp(values: &[f32]) -> f32 {
    log_sum_exp_scaled(values, 1.0)
}

/// `log(sum(exp(x / divisor)))`, stable, without building the scaled row. A masked value adds exactly zero, so it costs
/// no `exp`.
#[must_use]
pub fn log_sum_exp_scaled(values: &[f32], divisor: f32) -> f32 {
    let highest = values
        .iter()
        .map(|v| v / divisor)
        .fold(f32::NEG_INFINITY, f32::max);
    if highest == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    let total: f64 = values
        .iter()
        .map(|v| v / divisor)
        .filter(|v| *v != f32::NEG_INFINITY)
        .map(|v| f64::from(v - highest).exp())
        .sum();
    highest + total.ln() as f32
}

/// **`log_softmax` of a row**, as the reference takes it after the filters.
#[must_use]
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let normaliser = log_sum_exp(logits);
    logits.iter().map(|v| v - normaliser).collect()
}
