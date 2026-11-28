// =============================================================================
// File: tests.rs
// Description: Table tests of the Whisper decision rules, each expectation worked out from the reference implementation's source on synthetic logits rows.
// Example: cargo test -p tenta-whisper
// =============================================================================

use crate::TokenLayout;
use crate::decision::{
    FallbackThresholds, average_log_probability, detect_language, greedy, needs_fallback,
    no_speech_probability, sample, skip_as_silence,
};
use crate::filters::{Filters, always_suppressed, log_softmax};
use crate::segments::{TimedSegment, split};
use crate::tokens::{DECODER_CONTEXT, LANGUAGES, LayoutError, Task};

fn multilingual() -> TokenLayout {
    TokenLayout::from_vocab_size(51_865).expect("a vocabulary")
}

fn row(layout: &TokenLayout, set: &[(usize, f32)]) -> Vec<f32> {
    let mut out = vec![0.0_f32; layout.n_vocab];
    for (at, value) in set {
        out[*at] = *value;
    }
    out
}

/// **The normaliser `apply` hands back is the one a greedy choice would compute again, bit for bit**, on a row the
/// timestamp rules left as they measured it, and `apply` answers nothing for a row it filled afterwards.
///
/// **Mutation.** Answer the normaliser also after the `fill(logits, 0..begin)` of the timestamp branch (the row then
/// changed under it): the filled case fails; answer `Some(0.0)`: the equal-bits case fails.
#[test]
fn a_known_normaliser_gives_the_same_greedy_choice_bit_for_bit() {
    use crate::decision::{greedy, greedy_known};
    let layout = multilingual();
    let suppress = always_suppressed(&layout);
    let blank = [220_u32, layout.eot];
    let filters = Filters::new(&layout, &suppress, &blank, true, Some(50));
    let begin = layout.timestamp_begin as usize;
    let mut text = vec![-4.0_f32; layout.n_vocab];
    for (i, v) in text.iter_mut().enumerate().take(begin) {
        *v = -3.0 - (i % 97) as f32 * 0.013;
    }
    text[1234] = 12.0;
    // text wins over the timestamps' mass: the row is left as measured
    let mut kept = text.clone();
    let known = filters.apply(&mut kept, &[1234]);
    let known = known.expect("the normaliser of an unfilled row");
    assert_eq!(
        greedy_known(&kept, Some(known)).map(|(t, p)| (t, p.to_bits())),
        greedy(&kept).map(|(t, p)| (t, p.to_bits()))
    );
    // timestamps win: the row is filled after the measurement and no normaliser is answered
    let mut filled = vec![-9.0_f32; layout.n_vocab];
    for v in filled.iter_mut().skip(begin) {
        *v = 1.0;
    }
    assert_eq!(filters.apply(&mut filled, &[1234]), None);
    // the first position (all text filled out) answers none either
    let mut first = text;
    assert_eq!(filters.apply(&mut first, &[]), None);
}

/// **Each vocabulary size has the ids whisper.cpp and the reference tokenizer derive for it.**
///
/// **Mutation.** Count the end of text among the languages, or forget the extra language of large-v3: an id moves.
#[test]
fn the_special_tokens_of_each_vocabulary_size() {
    let english = TokenLayout::from_vocab_size(51_864).expect("english-only");
    assert_eq!(
        (
            english.eot,
            english.sot,
            english.translate,
            english.transcribe,
            english.sot_lm,
            english.sot_prev
        ),
        (50_256, 50_257, 50_357, 50_358, 50_359, 50_360)
    );
    assert_eq!(
        (
            english.no_speech,
            english.no_timestamps,
            english.timestamp_begin
        ),
        (50_361, 50_362, 50_363)
    );
    assert!(!english.is_multilingual());
    let multi = multilingual();
    assert_eq!(
        (multi.eot, multi.sot, multi.translate, multi.transcribe),
        (50_257, 50_258, 50_358, 50_359)
    );
    assert_eq!(
        (multi.sot_lm, multi.sot_prev, multi.no_speech),
        (50_360, 50_361, 50_362)
    );
    assert_eq!(
        (multi.no_timestamps, multi.timestamp_begin),
        (50_363, 50_364)
    );
    let v3 = TokenLayout::from_vocab_size(51_866).expect("large-v3");
    assert_eq!(
        (v3.languages, v3.translate, v3.transcribe, v3.no_speech),
        (100, 50_359, 50_360, 50_363)
    );
    assert_eq!((v3.no_timestamps, v3.timestamp_begin), (50_364, 50_365));
    assert_eq!(
        v3.n_vocab as u32 - v3.timestamp_begin,
        1_501,
        "<|0.00|> to <|30.00|>"
    );
    assert_eq!(multi.n_vocab as u32 - multi.timestamp_begin, 1_501);
    assert_eq!(
        TokenLayout::from_vocab_size(51_000),
        Err(LayoutError::VocabularySize(51_000))
    );
}

/// **The language table is the reference's order: 99 codes, `yue` only for large-v3, each code's token is `sot + 1 + index`.**
#[test]
fn the_language_table_and_its_tokens() {
    assert_eq!(LANGUAGES.len(), 100);
    let multi = multilingual();
    assert_eq!(
        (
            multi.language_token("en"),
            multi.language_token("zh"),
            multi.language_token("pl")
        ),
        (Some(50_259), Some(50_260), Some(50_269))
    );
    assert_eq!(multi.language_token("su"), Some(50_357));
    assert_eq!(multi.language_token("yue"), None);
    let v3 = TokenLayout::from_vocab_size(51_866).expect("large-v3");
    assert_eq!(v3.language_token("yue"), Some(50_358));
    for (index, code) in LANGUAGES.iter().take(99).enumerate() {
        let token = multi.language_token(code).expect("a token");
        assert_eq!(token, 50_259 + index as u32);
        assert_eq!(multi.language_code(token), Some(*code));
    }
    assert_eq!(multi.language_code(multi.translate), None);
    assert_eq!(multi.language_code(multi.sot), None);
    assert_eq!(
        TokenLayout::from_vocab_size(51_864)
            .expect("english")
            .language_token("en"),
        None
    );
}

/// **The window prompt is `sot [lang task] [notimestamps]`, and the previous text is `sot_prev` plus its last 223 tokens.**
#[test]
fn the_prompt_a_window_starts_with() {
    let multi = multilingual();
    assert_eq!(
        multi.start_sequence(Some("pl"), Task::Transcribe, false),
        Ok(vec![50_258, 50_269, 50_359, 50_363])
    );
    assert_eq!(
        multi.start_sequence(Some("pl"), Task::Translate, true),
        Ok(vec![50_258, 50_269, 50_358])
    );
    assert_eq!(
        multi.start_sequence(None, Task::Transcribe, true),
        Err(LayoutError::Language)
    );
    assert_eq!(
        multi.start_sequence(Some("xx"), Task::Transcribe, true),
        Err(LayoutError::Language)
    );
    let english = TokenLayout::from_vocab_size(51_864).expect("english");
    assert_eq!(
        english.start_sequence(None, Task::Transcribe, false),
        Ok(vec![50_257, 50_362])
    );
    assert_eq!(
        english.start_sequence(Some("en"), Task::Transcribe, true),
        Ok(vec![50_257])
    );
    assert_eq!(
        english.start_sequence(Some("pl"), Task::Transcribe, true),
        Err(LayoutError::EnglishOnly)
    );
    assert_eq!(
        english.start_sequence(None, Task::Translate, true),
        Err(LayoutError::EnglishOnly)
    );
    let previous: Vec<u32> = (0..300).collect();
    let prompt = multi.with_previous_text(&previous, &[50_258]);
    assert_eq!(DECODER_CONTEXT / 2 - 1, 223);
    assert_eq!(prompt.len(), 1 + 223 + 1);
    assert_eq!(
        (prompt[0], prompt[1], prompt[223], prompt[224]),
        (50_361, 77, 299, 50_258)
    );
    assert_eq!(
        multi.with_previous_text(&[], &[50_258]),
        vec![50_361, 50_258]
    );
}

/// **Timestamps come in pairs and never go backwards; the first one is early; text is not allowed where a timestamp
/// must be.** Each case is a row of zeros, the filters, and the tokens that stay finite.
///
/// **Mutation.** Mask `[begin, last)` instead of `[begin, last + 1)` after a text token, drop the pair rule, or apply
/// the initial limit at the wrong position: a case below changes.
#[test]
fn the_timestamp_rules_on_synthetic_rows() {
    let layout = multilingual();
    let suppress = always_suppressed(&layout);
    let blank = [220_u32, layout.eot];
    let filters = Filters::new(&layout, &suppress, &blank, true, Some(50));
    let begin = layout.timestamp_begin as usize;
    let ts = |n: usize| (begin + n) as u32;
    let finite = |logits: &[f32], token: usize| logits[token] > f32::NEG_INFINITY;

    // The first position: only timestamps up to 1.00 s (index 50), nothing else.
    let mut logits = row(&layout, &[]);
    filters.apply(&mut logits, &[]);
    assert!(finite(&logits, begin) && finite(&logits, begin + 50));
    assert!(!finite(&logits, begin + 51) && !finite(&logits, layout.n_vocab - 1));
    assert!(
        !finite(&logits, 100) && !finite(&logits, layout.eot as usize) && !finite(&logits, 220)
    );

    // After one timestamp (a lone one counts as a pair's second): text only.
    let mut logits = row(&layout, &[]);
    filters.apply(&mut logits, &[ts(10)]);
    assert!(!finite(&logits, begin) && !finite(&logits, begin + 500));
    assert!(finite(&logits, 100) && finite(&logits, layout.eot as usize));
    assert!(
        !finite(&logits, layout.no_timestamps as usize),
        "never <|notimestamps|> with timestamps on"
    );

    // Text then a timestamp: a timestamp, not before it, or the end of text.
    let mut logits = row(&layout, &[(layout.eot as usize, 20.0)]);
    filters.apply(&mut logits, &[100, ts(10)]);
    assert!(!finite(&logits, 100) && !finite(&logits, layout.eot as usize - 1));
    assert!(finite(&logits, layout.eot as usize));
    assert!(
        !finite(&logits, begin + 9) && finite(&logits, begin + 10) && finite(&logits, begin + 11)
    );

    // A timestamp then text: the next one is strictly later.
    let mut logits = row(&layout, &[(100, 20.0)]);
    filters.apply(&mut logits, &[ts(10), 100]);
    assert!(!finite(&logits, begin + 10) && finite(&logits, begin + 11));
    assert!(finite(&logits, 100));

    // Timestamp mass beats the best text token: only timestamps survive. ln(1501) = 7.31 under the best text logit 3, over 9.
    let mut logits = row(&layout, &[(100, 3.0)]);
    filters.apply(&mut logits, &[ts(0), 100]);
    assert!(!finite(&logits, 100) && finite(&logits, begin + 1));
    let mut logits = row(&layout, &[(100, 9.0)]);
    filters.apply(&mut logits, &[ts(0), 100]);
    assert!(finite(&logits, 100) && finite(&logits, begin + 1));

    // Timestamps off: only the fixed lists apply.
    let plain = Filters::new(&layout, &suppress, &blank, false, None);
    let mut logits = row(&layout, &[]);
    plain.apply(&mut logits, &[]);
    assert!(
        !finite(&logits, 220)
            && !finite(&logits, layout.eot as usize)
            && !finite(&logits, layout.transcribe as usize)
    );
    assert!(!finite(&logits, layout.sot as usize) && !finite(&logits, layout.no_speech as usize));
    assert!(finite(&logits, begin) && finite(&logits, 100));
    let mut logits = row(&layout, &[]);
    plain.apply(&mut logits, &[100]);
    assert!(
        finite(&logits, 220) && finite(&logits, layout.eot as usize),
        "the blank rule is for the first position only"
    );
}

/// **Language detection reads only the language tokens; the no-speech probability reads the unfiltered start row.**
#[test]
fn language_and_silence_come_from_the_first_row() {
    let layout = multilingual();
    let pl = layout.language_token("pl").expect("pl") as usize;
    let en = layout.language_token("en").expect("en") as usize;
    // A huge non-language logit does not matter; Polish beats English by 1.0.
    let logits = row(&layout, &[(pl, 5.0), (en, 4.0), (100, 50.0)]);
    let (token, probabilities) = detect_language(&logits, &layout).expect("a multilingual row");
    assert_eq!(token as usize, pl);
    assert_eq!(probabilities.len(), 99);
    assert!((probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    let expected = 5.0_f32.exp() / (5.0_f32.exp() + 4.0_f32.exp() + 97.0);
    assert!((probabilities[10] - expected).abs() < 1e-6);
    let english = TokenLayout::from_vocab_size(51_864).expect("english");
    assert!(detect_language(&vec![0.0; 51_864], &english).is_none());
    // No speech: softmax over the whole row, at the no-speech token.
    let logits = row(&layout, &[(layout.no_speech as usize, 10.0)]);
    let p = no_speech_probability(&logits, &layout).expect("a probability");
    let expected = 10.0_f32.exp() / (10.0_f32.exp() + 51_864.0);
    assert!((p - expected).abs() < 1e-5, "{p} {expected}");
    assert!(no_speech_probability(&vec![0.0; 51_864], &english).is_none());
}

/// **Greedy takes the first maximum and reports its log-probability under the row's log-softmax; a sample draws from
/// the scaled row but reports the unscaled log-probability; an all-masked row has no choice.**
#[test]
fn choosing_a_token() {
    let (token, logprob) = greedy(&[1.0, 3.0, 3.0, f32::NEG_INFINITY]).expect("a choice");
    assert_eq!(token, 1);
    let expected = 3.0 - (1.0_f32.exp() + 2.0 * 3.0_f32.exp()).ln();
    assert!((logprob - expected).abs() < 1e-6);
    assert_eq!(greedy(&[f32::NEG_INFINITY; 4]), None);
    assert_eq!(greedy(&[]), None);
    let row = [0.0_f32, 1.0, 2.0, f32::NEG_INFINITY];
    assert_eq!(sample(&row, 0.0, 0.9, None), greedy(&row));
    let softmax = log_softmax(&row);
    let low = sample(&row, 1.0, 0.0, None).expect("a sample");
    assert_eq!(low.0, 0);
    assert!((low.1 - softmax[0]).abs() < 1e-6);
    let high = sample(&row, 1.0, 0.999_999, None).expect("a sample");
    assert_eq!(high.0, 2, "a masked token is never drawn");
    let scaled = sample(&row, 0.5, 0.05, None).expect("a sample");
    assert!(scaled.0 <= 2);
    assert!(
        (scaled.1 - softmax[scaled.0 as usize]).abs() < 1e-6,
        "the unscaled log-probability"
    );
    assert!((average_log_probability(-4.0, 3) + 1.0).abs() < 1e-6);
}

/// **A sample is bit for bit the plain definition**: the scaled row's log-sum-exp, a cumulative draw over its softmax, and the
/// unscaled log-softmax of the chosen index, on rows with masked values, with and without the caller's known normaliser.
///
/// **Mutation.** Take the draw's cumulative over the unscaled row, or the log-probability from the scaled normaliser: a
/// row changes.
#[test]
fn a_sample_equals_the_plain_definition_bit_for_bit() {
    let plain = |row: &[f32], temperature: f32, uniform: f32| {
        let scaled: Vec<f32> = row.iter().map(|v| v / temperature).collect();
        let normaliser = crate::filters::log_sum_exp(&scaled);
        let mut cumulative = 0.0_f32;
        let mut chosen = None;
        for (i, v) in scaled.iter().enumerate() {
            let p = (v - normaliser).exp();
            if p > 0.0 {
                chosen = Some(i);
                cumulative += p;
                if uniform < cumulative {
                    break;
                }
            }
        }
        let at = chosen?;
        Some((at as u32, log_softmax(row)[at]))
    };
    let mut seed = 99_u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 40) as f32 / 16_777_216.0
    };
    for round in 0..40 {
        let mut row: Vec<f32> = (0..2_000).map(|_| (next() - 0.5) * 30.0).collect();
        for slot in row.iter_mut().step_by(7 + round % 5) {
            *slot = f32::NEG_INFINITY;
        }
        let known = crate::filters::log_sum_exp(&row);
        for temperature in [0.2_f32, 0.6, 1.0] {
            let uniform = next();
            let expected = plain(&row, temperature, uniform);
            let bits = |pick: Option<(u32, f32)>| pick.map(|(token, p)| (token, p.to_bits()));
            assert_eq!(
                bits(sample(&row, temperature, uniform, None)),
                bits(expected)
            );
            assert_eq!(
                bits(sample(&row, temperature, uniform, Some(known))),
                bits(expected)
            );
        }
    }
}

/// **The fallback and skip rules, case by case from `transcribe.py`.**
///
/// **Mutation.** Compare `>=` for `<=`, drop the silence exception, or skip a confident window: a row changes.
#[test]
fn fallback_and_skip_rules() {
    let t = FallbackThresholds::default();
    assert_eq!(
        (t.compression_ratio, t.log_probability, t.no_speech),
        (2.4, -1.0, 0.6)
    );
    // (compression, average logprob, no-speech) -> (retry, skip)
    let cases = [
        (2.5, -0.5, None, true, false),
        (2.0, -1.5, None, true, false),
        (2.0, -0.5, None, false, false),
        (2.4, -1.0, None, false, false),
        (2.5, -1.5, Some(0.7), false, true),
        (2.5, -0.5, Some(0.7), true, false),
        (2.0, -1.5, Some(0.5), true, false),
        (2.0, -1.0, Some(0.7), false, true),
        (2.0, -0.9, Some(0.7), false, false),
    ];
    for (ratio, average, silence, retry, skip) in cases {
        assert_eq!(
            needs_fallback(&t, ratio, 0, average, silence, false),
            retry,
            "retry {ratio} {average} {silence:?}"
        );
        assert_eq!(
            skip_as_silence(&t, average, silence),
            skip,
            "skip {ratio} {average} {silence:?}"
        );
    }
    // (compression, compressed bytes, average logprob, finished) -> retry: a sure decoding that ended by itself and
    // still holds 64 bytes of content may repeat up to 4.8
    for (ratio, bytes, average, finished, retry) in [
        (3.0, 100, -0.5, true, false),
        (4.8, 100, -0.5, true, false),
        (4.9, 100, -0.5, true, true),
        (3.0, 100, -0.5, false, true),
        (3.0, 100, -1.5, true, true),
        (3.9, 22, -0.5, true, true),
        (2.4, 22, -0.5, true, false),
    ] {
        assert_eq!(
            needs_fallback(&t, ratio, bytes, average, None, finished),
            retry,
            "retry {ratio} {bytes} {average} finished={finished}"
        );
    }
    assert_eq!(
        crate::decision::TEMPERATURES,
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    );
}

fn segment(start: f64, end: f64, tokens: &[u32]) -> TimedSegment {
    TimedSegment {
        start,
        end,
        tokens: tokens.to_vec(),
    }
}

/// **A decoded window becomes segments and a seek exactly as `transcribe.py` cuts it.**
///
/// The four endings: a lone final timestamp (the window held nothing after it), an unfinished last segment (drop it and
/// seek to the last timestamp), no pair at all with a timestamp, and no timestamp.
#[test]
fn a_window_becomes_segments_and_a_seek() {
    let layout = multilingual();
    let b = layout.timestamp_begin;
    let t = |n: u32| b + n;
    // Lone final timestamp: [T0 x y T50] [T50 z T120]; the window advances whole.
    let got = split(
        &[t(0), 100, 101, t(50), t(50), 102, t(120)],
        &layout,
        30.0,
        3_000,
        30.0,
    );
    assert_eq!(
        got.segments,
        vec![
            segment(30.0, 31.0, &[t(0), 100, 101, t(50)]),
            segment(31.0, 32.4, &[t(50), 102, t(120)])
        ]
    );
    assert_eq!(got.advance_frames, 3_000);
    // Unfinished last segment: seek to the last timestamp (50 positions = 100 frames); [T50 101 102] is dropped.
    let got = split(
        &[t(0), 100, t(50), t(50), 101, 102],
        &layout,
        0.0,
        3_000,
        30.0,
    );
    assert_eq!(got.segments, vec![segment(0.0, 1.0, &[t(0), 100, t(50)])]);
    assert_eq!(got.advance_frames, 100);
    // No pair, a timestamp: one segment to the last timestamp, a whole window.
    let got = split(&[t(0), 100, 101, t(75)], &layout, 60.0, 1_800, 18.0);
    assert_eq!(
        got.segments,
        vec![segment(60.0, 61.5, &[t(0), 100, 101, t(75)])]
    );
    assert_eq!(got.advance_frames, 1_800);
    // No pair, no timestamp: the whole window's duration.
    let got = split(&[100, 101], &layout, 0.0, 1_800, 18.0);
    assert_eq!(got.segments, vec![segment(0.0, 18.0, &[100, 101])]);
    assert_eq!(got.advance_frames, 1_800);
    // A final timestamp of zero is no duration: the whole window.
    let got = split(&[100, t(0)], &layout, 0.0, 3_000, 30.0);
    assert_eq!(got.segments[0].end, 30.0);
    // Three segments, the middle one of a single token between pairs.
    let got = split(
        &[t(0), 100, t(10), t(10), 101, t(20), t(20), 102, t(30)],
        &layout,
        0.0,
        3_000,
        30.0,
    );
    assert_eq!(got.segments.len(), 3);
    assert_eq!((got.segments[1].start, got.segments[1].end), (0.2, 0.4));
    assert_eq!(got.advance_frames, 3_000);
    assert_eq!(split(&[], &layout, 0.0, 3_000, 30.0).segments.len(), 1);
}

// ---- the window loop over a scripted backend ------------------------------------------------------------------

use crate::decision::FallbackThresholds as Limits;
use crate::transcribe::{SpeechBackend, TextCodec, TranscribeOptions, transcribe};
use std::cell::Cell;
use std::collections::VecDeque;
use tenta_audio::mel::Spectrogram;

/// A backend that plays back a script: each decoding attempt emits its scripted tokens one at a time (then the end of
/// text), a feed of the start token alone answers a language, and every call is logged.
struct Scripted {
    layout: TokenLayout,
    scripts: VecDeque<Vec<u32>>,
    emit: VecDeque<u32>,
    fed: Vec<Vec<u32>>,
    encoded: Vec<Vec<f32>>,
    resets: usize,
    language: usize,
    no_speech_logit: f32,
    fresh: bool,
    /// The logit of each scripted token, per decoding attempt in turn (30 once they run out).
    peaks: VecDeque<f32>,
    peak: f32,
}

impl Scripted {
    fn new(layout: TokenLayout, scripts: Vec<Vec<u32>>) -> Self {
        Self {
            layout,
            scripts: scripts.into(),
            emit: VecDeque::new(),
            fed: Vec::new(),
            encoded: Vec::new(),
            resets: 0,
            language: 0,
            no_speech_logit: 0.0,
            fresh: true,
            peaks: VecDeque::new(),
            peak: 30.0,
        }
    }

    /// The feeds that were prompts (they carry the start token and more than a detection step does).
    fn prompts(&self) -> Vec<Vec<u32>> {
        self.fed
            .iter()
            .filter(|f| f.contains(&self.layout.sot) && f.len() > 1)
            .cloned()
            .collect()
    }

    fn next_row(&mut self) -> Vec<f32> {
        let token = self.emit.pop_front().unwrap_or(self.layout.eot) as usize;
        row(&self.layout, &[(token, self.peak)])
    }
}

impl SpeechBackend for Scripted {
    type Error = ();

    fn encode(&mut self, mel: &[f32]) -> Result<(), ()> {
        self.encoded.push(mel.to_vec());
        Ok(())
    }

    fn reset_decoder(&mut self) -> Result<(), ()> {
        self.resets += 1;
        self.fresh = true;
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> Result<Vec<Vec<f32>>, ()> {
        self.fed.push(tokens.to_vec());
        if self.fresh && self.layout.is_multilingual() && tokens == [self.layout.sot] {
            self.fresh = false;
            let language = self.layout.language_tokens().start as usize + self.language;
            return Ok(vec![row(&self.layout, &[(language, 30.0)])]);
        }
        if self.fresh {
            self.fresh = false;
            self.emit = self.scripts.pop_front().unwrap_or_default().into();
            self.peak = self.peaks.pop_front().unwrap_or(30.0);
            let first = self.next_row();
            let at_sot = row(
                &self.layout,
                &[(self.layout.no_speech as usize, self.no_speech_logit)],
            );
            return Ok(rows
                .iter()
                .map(|i| {
                    if *i + 1 == tokens.len() {
                        first.clone()
                    } else {
                        at_sot.clone()
                    }
                })
                .collect());
        }
        Ok(vec![self.next_row()])
    }
}

/// Text as `<token>` for each token, and a compressor that can be told to report a repetitive text once.
struct Codec {
    repetitive_first: Cell<bool>,
    always_repetitive: bool,
    /// The text compresses to its length divided by this (1: not at all).
    divisor: usize,
}

impl TextCodec for Codec {
    fn decode(&self, tokens: &[u32]) -> String {
        tokens.iter().map(|t| format!("<{t}>")).collect()
    }

    fn compressed_len(&self, bytes: &[u8]) -> usize {
        if self.repetitive_first.replace(false) || self.always_repetitive {
            1
        } else {
            (bytes.len() / self.divisor).max(1)
        }
    }
}

fn spectrogram(frames: usize) -> Spectrogram {
    let values = (0..80)
        .flat_map(|_| (0..frames).map(|t| t as f32))
        .collect();
    Spectrogram {
        bins: 80,
        frames,
        values,
    }
}

fn codec() -> Codec {
    Codec {
        repetitive_first: Cell::new(false),
        always_repetitive: false,
        divisor: 1,
    }
}

fn options(layout: &TokenLayout, language: Option<&str>) -> TranscribeOptions {
    let mut options = TranscribeOptions::defaults(layout, vec![220, layout.eot]);
    options.language = language.map(str::to_owned);
    options
}

/// **A window decodes to segments with the reference's timing, from the prompt `sot lang task`.**
#[test]
fn one_window_greedy() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    let mut backend = Scripted::new(
        layout,
        vec![vec![t(0), 100, 101, t(50), t(50), 102, t(120)]],
    );
    let got = transcribe(
        &mut backend,
        &codec(),
        &layout,
        &spectrogram(3_300),
        500,
        &options(&layout, Some("pl")),
        &mut || 0.0,
    )
    .expect("a transcript");
    assert_eq!(
        backend.prompts()[0],
        vec![50_258, 50_269, 50_359],
        "the prompt"
    );
    assert_eq!(backend.encoded.len(), 1);
    assert_eq!(&backend.encoded[0][..3], &[0.0, 1.0, 2.0]);
    assert_eq!(backend.encoded[0][499], 499.0);
    // the frames past the clip are the padded audio's own log-mel (here the ramp goes on), not zeros
    assert_eq!(
        backend.encoded[0][500], 500.0,
        "frames past the audio are the padded audio's"
    );
    assert_eq!(backend.encoded[0][2_999], 2_999.0);
    assert_eq!(got.text(), "<100><101><102>");
    let times: Vec<(f64, f64)> = got.segments.iter().map(|s| (s.start, s.end)).collect();
    assert_eq!(times, vec![(0.0, 1.0), (1.0, 2.4)]);
    assert_eq!(got.language.as_deref(), Some("pl"));
    assert!((got.duration - 5.0).abs() < 1e-9);
    assert!(got.segments[0].average_log_probability > -0.01 && got.segments[0].temperature == 0.0);
}

/// **With no language given a multilingual model detects it on the first window, once, before the prompt.**
#[test]
fn language_is_detected_on_the_first_window() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    let mut backend = Scripted::new(layout, vec![vec![t(0), 100, t(40)]]);
    backend.language = 10;
    let got = transcribe(
        &mut backend,
        &codec(),
        &layout,
        &spectrogram(1_700),
        500,
        &options(&layout, None),
        &mut || 0.0,
    )
    .expect("a transcript");
    assert_eq!(backend.fed[0], vec![50_258], "the detection step");
    assert_eq!(backend.prompts()[0], vec![50_258, 50_269, 50_359]);
    assert_eq!(got.language.as_deref(), Some("pl"));
    let english = TokenLayout::from_vocab_size(51_864).expect("english");
    let mut backend = Scripted::new(
        english,
        vec![vec![
            english.timestamp_begin,
            100,
            english.timestamp_begin + 40,
        ]],
    );
    let got = transcribe(
        &mut backend,
        &codec(),
        &english,
        &spectrogram(1_700),
        500,
        &options(&english, None),
        &mut || 0.0,
    )
    .expect("a transcript");
    assert_eq!(
        backend.fed[0],
        vec![50_257],
        "an English-only model detects nothing and starts at once"
    );
    assert_eq!(backend.resets, 1);
    assert_eq!(got.language, None);
}

/// **A repetitive decoding is retried at the next temperature, and the answer carries the temperature that passed.**
#[test]
fn a_repetitive_decoding_falls_back_to_the_next_temperature() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    let mut backend = Scripted::new(layout, vec![vec![t(0), 100, t(50)], vec![t(0), 101, t(50)]]);
    let text = codec();
    text.repetitive_first.set(true);
    let mut options = options(&layout, Some("pl"));
    options.temperatures = vec![0.0, 0.2];
    let got = transcribe(
        &mut backend,
        &text,
        &layout,
        &spectrogram(1_700),
        500,
        &options,
        &mut || 0.0,
    )
    .expect("a transcript");
    assert_eq!(got.text(), "<101>");
    assert_eq!(got.segments[0].temperature, 0.2);
    assert_eq!(backend.resets, 2, "one reset a decoding");
}

/// **When every temperature fails its checks the attempt with the highest average log-probability is kept, not the
/// hottest one, and a tie keeps the coolest.**
///
/// **Mutation.** Keep the last attempt: the middle case fails; keep the lowest score: the middle case fails; keep the
/// latest on a tie: the tie case fails.
#[test]
fn an_exhausted_fallback_keeps_the_best_attempt_not_the_last() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    let scripts = || {
        vec![
            vec![t(0), 100, t(50)],
            vec![t(0), 101, t(50)],
            vec![t(0), 102, t(50)],
        ]
    };
    let run = |peaks: [f32; 3]| {
        let mut backend = Scripted::new(layout, scripts());
        backend.peaks = peaks.into();
        let text = Codec {
            repetitive_first: Cell::new(false),
            always_repetitive: true,
            divisor: 1,
        };
        let mut options = options(&layout, Some("pl"));
        options.temperatures = vec![0.0, 0.2, 0.4];
        let got = transcribe(
            &mut backend,
            &text,
            &layout,
            &spectrogram(1_700),
            500,
            &options,
            &mut || 0.0,
        )
        .expect("a transcript");
        assert_eq!(backend.resets, 3, "every temperature was tried");
        got
    };
    let middle = run([12.0, 30.0, 12.0]);
    assert_eq!(middle.text(), "<101>");
    assert_eq!(middle.segments[0].temperature, 0.2);
    let tie = run([30.0, 30.0, 30.0]);
    assert_eq!(tie.text(), "<100>");
    assert_eq!(tie.segments[0].temperature, 0.0);
}

/// **A window whose temperatures were all exhausted does not prompt the next one with its text.**
///
/// **Mutation.** Drop `attempt.exhausted` from the prompt reset: the next window's prompts carry `<|startofprev|>`.
#[test]
fn an_exhausted_window_is_not_carried_as_previous_text() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    let attempt = || vec![t(0), 100, t(50)];
    let mut backend = Scripted::new(layout, vec![attempt(), attempt(), attempt(), attempt()]);
    let text = Codec {
        repetitive_first: Cell::new(false),
        always_repetitive: true,
        divisor: 1,
    };
    let mut options = options(&layout, Some("pl"));
    options.temperatures = vec![0.0, 0.2];
    transcribe(
        &mut backend,
        &text,
        &layout,
        &spectrogram(3_200),
        3_100,
        &options,
        &mut || 0.0,
    )
    .expect("a transcript");
    let prompts = backend.prompts();
    assert_eq!(prompts.len(), 4, "two windows of two attempts");
    assert!(prompts.iter().all(|p| !p.contains(&layout.sot_prev)));
}

/// **Sampling at a temperature above zero is a function of the request alone**: the draws are the same stream for
/// every request, and a transcription gives the same tokens alone and after (or beside) other requests' draws.
///
/// **Mutation.** Seed the draw from a counter or the clock: the stream and the repeated transcript differ.
#[test]
fn sampling_is_seeded_per_request_and_independent_of_other_requests() {
    let mut first = crate::transcribe::request_draw();
    let stream: Vec<f32> = (0..3).map(|_| first()).collect();
    let mut second = crate::transcribe::request_draw();
    assert_eq!(stream, (0..3).map(|_| second()).collect::<Vec<_>>());
    assert!(stream.iter().all(|v| (0.0..1.0).contains(v)));
    assert_eq!(
        stream,
        [
            885_683.0 / 16_777_216.0,
            5_555_276.0 / 16_777_216.0,
            11_027_955.0 / 16_777_216.0
        ]
    );
    let layout = multilingual();
    let sampled = |others: usize| {
        let mut backend = Scripted::new(layout, vec![vec![], vec![]]);
        backend.peak = 1.0;
        let mut options = options(&layout, Some("pl"));
        options.temperatures = vec![0.8];
        options.timestamps = false;
        let mut other = crate::transcribe::request_draw();
        for _ in 0..others {
            other();
        }
        transcribe(
            &mut backend,
            &codec(),
            &layout,
            &spectrogram(1_700),
            500,
            &options,
            &mut crate::transcribe::request_draw(),
        )
        .expect("a transcript")
        .segments
        .iter()
        .flat_map(|s| s.tokens.clone())
        .collect::<Vec<u32>>()
    };
    assert_eq!(sampled(0), sampled(17));
}

/// **A sure decoding that ended by itself may repeat up to ratio 4.8; one cut at the length limit, or an unsure one, is retried.**
///
/// **Mutation.** Set `finished` at the limit too, or never: the limit case or the accepted case fails; ignore the average
/// log-probability in `needs_fallback`: the unsure case fails.
#[test]
fn a_finished_sure_repetition_is_accepted_and_others_are_retried() {
    let layout = multilingual();
    let run = |tokens: usize, peak: f32| {
        let mut backend = Scripted::new(layout, vec![vec![100; tokens], vec![101; tokens]]);
        backend.peaks = vec![peak].into();
        let text = Codec {
            repetitive_first: Cell::new(false),
            always_repetitive: false,
            divisor: 3,
        };
        let mut options = options(&layout, Some("pl"));
        options.temperatures = vec![0.0, 0.2];
        options.timestamps = false;
        transcribe(
            &mut backend,
            &text,
            &layout,
            &spectrogram(1_700),
            500,
            &options,
            &mut || 0.0,
        )
        .expect("a transcript");
        backend.resets
    };
    assert_eq!(run(60, 30.0), 1, "finished and sure: one decoding");
    assert_eq!(run(224, 30.0), 2, "cut at the length limit: retried");
    assert_eq!(run(60, 2.0), 2, "unsure: retried");
}

/// **A window that fails only by low log-probability stops climbing after three attempts; one that repeats itself, or was cut
/// at the length limit, climbs all six.**
///
/// **Mutation.** Ignore `only_unsure` in `stops_after`: the repeated and the cut cases stop at three; make the cap six: the
/// unsure case runs six decodings.
#[test]
fn an_unsure_window_stops_climbing_at_three_attempts() {
    let layout = multilingual();
    let t = FallbackThresholds::default();
    assert!(t.stops_after(3, true) && !t.stops_after(2, true) && !t.stops_after(3, false));
    let run = |tokens: usize, peak: f32, divisor: usize| {
        let mut backend = Scripted::new(layout, vec![vec![100; tokens]; 6]);
        backend.peaks = vec![peak; 6].into();
        let text = Codec {
            repetitive_first: Cell::new(false),
            always_repetitive: false,
            divisor,
        };
        let mut options = options(&layout, Some("pl"));
        options.timestamps = false;
        // six attempts the script can answer: sampling would draw tokens it does not hold
        options.temperatures = vec![0.0; 6];
        transcribe(
            &mut backend,
            &text,
            &layout,
            &spectrogram(1_700),
            500,
            &options,
            &mut || 0.0,
        )
        .expect("a transcript");
        backend.resets
    };
    assert_eq!(run(60, 2.0, 1), 3, "unsure, finished, not repetitive");
    assert_eq!(run(224, 2.0, 1), 6, "cut at the length limit");
    assert_eq!(run(60, 2.0, 3), 6, "unsure and repetitive");
}

/// **The cap counts only a ladder whose every failure was low log-probability, and what it returns is the best attempt, with no
/// previous text carried on.**
///
/// **Mutation.** Turn `only_unsure &=` into `|=`: the first case stops early; keep the last attempt: the middle-peak case
/// fails; drop `exhausted` from the prompt reset: the second window's prompts carry `<|startofprev|>`.
#[test]
fn the_cap_needs_every_failure_unsure_and_keeps_the_best_attempt() {
    let layout = multilingual();
    let run = |tokens: Vec<usize>, peaks: Vec<f32>, windows: usize| {
        let scripts: Vec<Vec<u32>> = (0..windows)
            .flat_map(|_| tokens.iter().map(|n| vec![100; *n]).collect::<Vec<_>>())
            .collect();
        let mut backend = Scripted::new(layout, scripts);
        backend.peaks = peaks.repeat(windows).into();
        let text = codec();
        let mut options = options(&layout, Some("pl"));
        options.timestamps = false;
        options.temperatures = vec![0.0; tokens.len()];
        let got = transcribe(
            &mut backend,
            &text,
            &layout,
            &spectrogram(3_200),
            if windows == 2 { 3_100 } else { 500 },
            &options,
            &mut || 0.0,
        )
        .expect("a transcript");
        (backend.resets, got.segments.len(), backend.prompts())
    };
    // attempt 1 is cut at the length limit, 2 and 3 are only unsure: the ladder is not capped
    let (resets, ..) = run(vec![224, 60, 60, 60, 60, 60], vec![2.0; 6], 1);
    assert_eq!(resets, 6);
    // unsure, unsure, unsure: stops at three and keeps the most confident (the middle) attempt
    let (resets, segments, _) = run(vec![60, 61, 62, 63], vec![2.0, 4.0, 2.0, 2.0], 1);
    assert_eq!((resets, segments), (3, 1));
    // two windows: nothing of an unsure window is carried into the next prompt
    let (_, _, prompts) = run(vec![60, 60, 60], vec![2.0; 3], 2);
    assert!(!prompts.is_empty() && prompts.iter().all(|p| !p.contains(&layout.sot_prev)));
}

/// **The greedy choice ignores `NaN` and masked values and keeps the first of equal maxima.**
#[test]
fn greedy_skips_nan_and_masked_values() {
    let nan = f32::NAN;
    let low = f32::NEG_INFINITY;
    assert_eq!(greedy(&[nan, 3.0, nan, 3.0]).map(|p| p.0), Some(1));
    assert_eq!(greedy(&[nan, low]), None);
    assert_eq!(greedy(&[nan, nan]), None);
    assert_eq!(greedy(&[low, 1.0, low]).map(|p| p.0), Some(1));
}

/// **A window that is probably silent and unsure is skipped; one that is silent but confident is kept.**
#[test]
fn a_silent_unsure_window_is_skipped() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    for (log_probability, kept) in [(0.5_f32, false), (-5.0, true)] {
        let mut backend = Scripted::new(layout, vec![vec![t(0), 100, t(50)]]);
        backend.no_speech_logit = 14.0;
        let mut options = options(&layout, Some("pl"));
        options.thresholds = Limits {
            log_probability,
            ..Limits::default()
        };
        let got = transcribe(
            &mut backend,
            &codec(),
            &layout,
            &spectrogram(1_700),
            500,
            &options,
            &mut || 0.0,
        )
        .expect("a transcript");
        assert_eq!(!got.segments.is_empty(), kept, "{log_probability}");
    }
}

/// **A long recording is read window by window: the cursor moves to the last timestamp or a whole window, each window
/// is prompted with the text before it, and the last window's mel is zero past the audio.**
///
/// **Mutation.** Advance by the window instead of the last timestamp after an unfinished segment, prompt without
/// `<|startofprev|>`, or keep the previous text after a fallback above 0.5: a prompt or an encode offset changes.
#[test]
fn a_long_recording_is_read_window_by_window() {
    let layout = multilingual();
    let t = |n: u32| layout.timestamp_begin + n;
    let scripts = vec![
        vec![t(0), 100, t(400), t(400), 101],
        vec![t(0), 102, t(50)],
        vec![t(0), 103, t(20)],
    ];
    let mut backend = Scripted::new(layout, scripts);
    let got = transcribe(
        &mut backend,
        &codec(),
        &layout,
        &spectrogram(7_500),
        4_500,
        &options(&layout, Some("pl")),
        &mut || 0.0,
    )
    .expect("a transcript");
    let firsts: Vec<f32> = backend.encoded.iter().map(|window| window[0]).collect();
    assert_eq!(
        firsts,
        vec![0.0, 800.0, 3_800.0],
        "the cursor: the last timestamp (400 positions = 800 frames), then a whole window"
    );
    assert_eq!(backend.encoded[2][699], 3_800.0 + 699.0);
    // the last window reads on into the padded audio's frames, up to the spectrogram's end
    assert_eq!(backend.encoded[2][700], 3_800.0 + 700.0);
    assert_eq!(
        backend.encoded[2][2_999], 6_799.0,
        "the spectrogram's last frame is 7,499"
    );
    let start = [50_258, 50_269, 50_359];
    let prompts = backend.prompts();
    assert_eq!(prompts[0], start.to_vec());
    let after_first = [vec![50_361, t(0), 100, t(400)], start.to_vec()].concat();
    assert_eq!(
        prompts[1], after_first,
        "the first window's text, then the start"
    );
    let after_second = [
        vec![50_361, t(0), 100, t(400), t(0), 102, t(50)],
        start.to_vec(),
    ]
    .concat();
    assert_eq!(prompts[2], after_second);
    assert_eq!(got.text(), "<100><102><103>");
    let starts: Vec<f64> = got.segments.iter().map(|s| s.start).collect();
    assert_eq!(starts, vec![0.0, 8.0, 38.0]);
    assert_eq!(
        got.segments.iter().map(|s| s.id).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    // Without conditioning on the previous text every window starts clean.
    let mut backend = Scripted::new(
        layout,
        vec![
            vec![t(0), 100, t(400), t(400), 101],
            vec![t(0), 102, t(50)],
            vec![t(0), 103, t(20)],
        ],
    );
    let mut plain = options(&layout, Some("pl"));
    plain.condition_on_previous_text = false;
    transcribe(
        &mut backend,
        &codec(),
        &layout,
        &spectrogram(7_500),
        4_500,
        &plain,
        &mut || 0.0,
    )
    .expect("a transcript");
    assert!(
        backend
            .prompts()
            .iter()
            .all(|prompt| prompt == &start.to_vec())
    );
    assert_eq!(backend.prompts().len(), 3);
}

use crate::format::{TranscriptionFormat, language_name, render};
use crate::transcribe::{Transcribed, Transcript};

fn answer() -> Transcript {
    let piece = |id, start, end, text: &str| Transcribed {
        id,
        start,
        end,
        text: text.to_owned(),
        tokens: vec![1, 2],
        average_log_probability: -0.25,
        no_speech_probability: 0.5,
        compression_ratio: 1.5,
        temperature: 0.0,
    };
    Transcript {
        language: Some("pl".to_owned()),
        segments: vec![
            piece(0, 0.0, 1.5, " Dzień \"dobry\""),
            piece(1, 3661.0204, 3_662.0, " koniec\n"),
        ],
        duration: 3_700.5,
    }
}

/// **Each response format renders the reference's shape: quotes and control characters escaped, subtitle clocks to the
/// millisecond with `,` or `.`, a WEBVTT header, and the language as its name.**
///
/// **Mutation.** Truncate instead of rounding a millisecond, use `.` in SRT, or drop the escape of a quote: a line changes.
#[test]
fn the_response_formats() {
    let transcript = answer();
    assert_eq!(
        render(&transcript, TranscriptionFormat::Text, Task::Transcribe),
        "Dzień \"dobry\" koniec\n"
    );
    assert_eq!(
        render(&transcript, TranscriptionFormat::Json, Task::Transcribe),
        "{\"text\":\"Dzień \\\"dobry\\\" koniec\"}"
    );
    assert_eq!(
        render(&transcript, TranscriptionFormat::Srt, Task::Transcribe),
        "1\n00:00:00,000 --> 00:00:01,500\nDzień \"dobry\"\n\n2\n01:01:01,020 --> 01:01:02,000\nkoniec\n\n"
    );
    assert_eq!(
        render(&transcript, TranscriptionFormat::Vtt, Task::Transcribe),
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nDzień \"dobry\"\n\n01:01:01.020 --> 01:01:02.000\nkoniec\n\n"
    );
    let verbose = render(
        &transcript,
        TranscriptionFormat::VerboseJson,
        Task::Translate,
    );
    assert!(
        verbose.starts_with(
            "{\"task\":\"translate\",\"language\":\"polish\",\"duration\":3700.5,\"text\":"
        ),
        "{verbose}"
    );
    assert!(verbose.contains("\"segments\":[{\"id\":0,\"start\":0,\"end\":1.5,\"text\":\" Dzień \\\"dobry\\\"\",\"tokens\":[1,2],\"temperature\":0,\"avg_logprob\":-0.25,\"compression_ratio\":1.5,\"no_speech_prob\":0.5}"), "{verbose}");
    assert!(verbose.contains("\"text\":\" koniec\\n\""), "{verbose}");
    assert!(verbose.ends_with("}]}"));
    assert_eq!(
        TranscriptionFormat::named("verbose_json"),
        Some(TranscriptionFormat::VerboseJson)
    );
    assert_eq!(TranscriptionFormat::named("xml"), None);
    assert_eq!(
        TranscriptionFormat::Vtt.content_type(),
        "text/vtt; charset=utf-8"
    );
    assert_eq!(
        (
            language_name("pl"),
            language_name("yue"),
            language_name("xx")
        ),
        ("polish", "cantonese", "xx")
    );
    let empty = Transcript {
        language: None,
        segments: Vec::new(),
        duration: 0.0,
    };
    assert_eq!(
        render(&empty, TranscriptionFormat::Json, Task::Transcribe),
        "{\"text\":\"\"}"
    );
    assert_eq!(
        render(&empty, TranscriptionFormat::Vtt, Task::Transcribe),
        "WEBVTT\n\n"
    );
    assert_eq!(
        render(&empty, TranscriptionFormat::Srt, Task::Transcribe),
        ""
    );
}

/// **The non-speech list is the reference's rule over a vocabulary**: single-token symbols alone or
/// after a space, `" -"` and `" '"`, and the first (longest-prefix) token of a musical symbol that
/// takes more than one; nothing else.
#[test]
fn the_non_speech_symbols_are_the_references_rule() {
    let mut vocabulary: Vec<Vec<u8>> = (0..40).map(|i| format!("w{i}").into_bytes()).collect();
    let mut place = |id: usize, bytes: &[u8]| vocabulary[id] = bytes.to_vec();
    place(3, b"\"");
    place(4, b" -");
    place(5, b" '");
    place(6, b" ((");
    place(7, b"<<<");
    place(8, "\u{266a}".as_bytes()); // a whole ♪
    place(9, &"\u{266b}".as_bytes()[..2]); // the first two bytes of ♫
    place(10, b"-"); // not a listed symbol on its own
    place(11, b" hello");
    let found = crate::filters::non_speech_tokens(&vocabulary);
    assert_eq!(found, vec![3, 4, 5, 6, 7, 8, 9]);
}

/// **The pre-split is the reference pattern's**: pieces of openai/whisper's tiktoken pattern
/// (`regex.findall` over `evidence/TF-P02-118/prompt-reference-20261027.json`'s strings).
#[test]
fn the_prompt_pre_split_is_the_reference_patterns() {
    let cases: [(&str, &[&str]); 6] = [
        (
            "Dzień dobry 🎉🇵🇱 — ok?",
            &["Dzień", " dobry", " 🎉🇵🇱", " —", " ok", "?"],
        ),
        (
            "I'm sure it's fine, we'll see; they've, he'd, you're",
            &[
                "I", "'m", " sure", " it", "'s", " fine", ",", " we", "'ll", " see", ";", " they",
                "'ve", ",", " he", "'d", ",", " you", "'re",
            ],
        ),
        (
            "  leading and   inner   spaces  ",
            &[
                " ", " leading", " and", "  ", " inner", "  ", " spaces", "  ",
            ],
        ),
        (
            "line one\nline two\n\n  indented",
            &["line", " one", "\n", "line", " two", "\n\n ", " indented"],
        ),
        ("é combining", &["e", "́", " combining"]),
        (
            "1234567890 3.14159 1,000,000",
            &[
                "1234567890",
                " 3",
                ".",
                "14159",
                " 1",
                ",",
                "000",
                ",",
                "000",
            ],
        ),
    ];
    for (text, pieces) in cases {
        assert_eq!(crate::prompt::pre_split(text), pieces, "{text:?}");
    }
}

/// **The merge is tiktoken's**: the lowest-rank adjacent pair first, leftmost on a tie, until no
/// pair is a token; a special token's spelling is refused by name.
#[test]
fn the_prompt_merge_is_rank_order_and_specials_are_refused() {
    let layout = TokenLayout::from_vocab_size(51_865).expect("layout");
    let mut vocabulary: Vec<Vec<u8>> = (0_u8..=255).map(|b| vec![b]).collect();
    // ranks: "bc" (256) before "ab" (257); in " abc" the pair " a" (258) then beats "abc" (259)
    vocabulary.push(b"bc".to_vec()); // 256
    vocabulary.push(b"ab".to_vec()); // 257
    vocabulary.push(b" a".to_vec()); // 258
    vocabulary.push(b"abc".to_vec()); // 259
    let encoder = crate::prompt::WhisperPromptEncoder::new(&vocabulary, &layout);
    assert_eq!(
        encoder.encode("abc"),
        Ok(vec![259]),
        "a whole piece that is a token"
    );
    // "bc" first (256), then "a" + "bc" is "abc" (259)
    assert_eq!(
        encoder.encode("xabcx"),
        Ok(vec![u32::from(b'x'), 259, u32::from(b'x')])
    );
    assert_eq!(encoder.encode(" abc"), Ok(vec![258, 256]));
    assert_eq!(encoder.initial_prompt("  abc \n"), Ok(vec![258, 256]));
    // Python's `strip()` takes U+001C..U+001F too; `<|nocaptions|>` is text to the reference
    assert_eq!(
        encoder.initial_prompt("\u{1c}abc\u{1f}"),
        Ok(vec![258, 256])
    );
    assert!(encoder.encode("<|nocaptions|>").is_ok());
    // an English-only layout still refuses the languages' spellings, as the reference's gpt2 does
    let english = TokenLayout::from_vocab_size(51_864).expect("layout");
    assert!(matches!(
        crate::prompt::WhisperPromptEncoder::new(&vocabulary, &english).encode("<|en|>"),
        Err(crate::prompt::PromptError::SpecialToken(_))
    ));
    for special in [
        "<|endoftext|>",
        "a <|pl|> b",
        "<|29.98|>",
        "<|notimestamps|>",
    ] {
        assert!(matches!(
            encoder.encode(special),
            Err(crate::prompt::PromptError::SpecialToken(_))
        ));
    }
    let short: Vec<Vec<u8>> = vec![b"a".to_vec()];
    assert_eq!(
        crate::prompt::WhisperPromptEncoder::new(&short, &layout).encode("ab"),
        Err(crate::prompt::PromptError::UnencodableByte(b'b'))
    );
}
