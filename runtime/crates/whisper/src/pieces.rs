// =============================================================================
// File: pieces.rs
// Description: A long recording as independent pieces (ADR-0060 amendment of 2026-11-30): where the samples are cut, the language every piece is read in, and how the pieces' transcripts become one.
// Example: let pieces = tenta_whisper::pieces::cut(&samples);
// =============================================================================

//! **A recording longer than one window is cut into pieces of at most 30 s at quiet frames, and every piece is
//! transcribed as a file of its own** by [`crate::transcribe::transcribe`], unchanged. Nothing about a piece depends on
//! another piece: no previous text, no seek from another piece's last timestamp. So a recording of one piece answers
//! what the window loop answers for it, and the pieces of a longer one may be decoded as rows of one step, in any
//! order, on any number of seats, with one text.
//!
//! This file is the part of that definition that needs no backend beyond one detection step: the cut ([`cut`]), the
//! language of a recording that names none ([`language_of`]) and the join ([`join`]).

use core::ops::Range;

use crate::decision::detect_language;
use crate::tokens::TokenLayout;
use crate::transcribe::{SpeechBackend, TranscribeError, Transcript};

/// The samples of one frame: the log-mel's hop, 10 ms at 16 kHz.
pub const FRAME_SAMPLES: usize = 160;
/// The seconds of one frame, as the window loop counts them.
const FRAME_SECONDS: f64 = 160.0 / 16_000.0;
/// The most frames a piece holds: one window, 30 s.
pub const PIECE_FRAMES: usize = 3_000;
/// The first frame after a piece's start a cut may fall on: 20 s. A cut is searched over the last 10 s of a window.
pub const SEARCH_FROM_FRAMES: usize = 2_000;
/// The frames whose energy a candidate cut is judged by: 0.2 s centred on it, ten frames before and ten from it on.
pub const ENERGY_FRAMES: usize = 20;

/// **How a recording longer than one window is transcribed** (`--speech-windows`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Windows {
    /// Cut into independent pieces ([`cut`]), each a file of its own: the default.
    #[default]
    Independent,
    /// One window loop over the whole recording, every window prompted with the text before it and placed by the last
    /// timestamp: the definition before the amendment, bit for bit.
    Sequential,
}

impl Windows {
    /// The word an operator writes.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "independent" => Some(Self::Independent),
            "sequential" => Some(Self::Sequential),
            _ => None,
        }
    }

    /// The word [`Self::parse`] reads.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Sequential => "sequential",
        }
    }
}

/// The energy of every whole frame of `samples`: the sum of its 160 squares, in order, in binary64.
fn frame_energies(samples: &[f32]) -> Vec<f64> {
    samples
        .as_chunks::<FRAME_SAMPLES>()
        .0
        .iter()
        .map(|frame| {
            frame.iter().fold(0.0_f64, |sum, sample| {
                sum + f64::from(*sample) * f64::from(*sample)
            })
        })
        .collect()
}

/// **The pieces of `samples` (16 kHz mono), as sample ranges that follow one another and cover the recording.**
///
/// From a piece's start `s` (a frame): when at most [`PIECE_FRAMES`] of samples are left, the rest is the last piece.
/// Otherwise the piece ends at the quietest frame `f` with `s + SEARCH_FROM_FRAMES <= f <= s + PIECE_FRAMES`, the
/// **latest** such frame on a tie, where a frame's quietness is the energy of the [`ENERGY_FRAMES`] frames centred on
/// it (frames `f - 10 .. f + 10`, each the sum of its samples' squares in order, the frames added in order; a frame past
/// the recording's last whole frame counts nothing). The cut is a function of the samples alone: no model, no library
/// function, the same frame on every machine that holds the same samples.
///
/// A recording of at most 30 s is one piece, the whole of it. Every piece but the last holds 20 to 30 s; the last holds
/// what is left, which may be less than a frame.
#[must_use]
pub fn cut(samples: &[f32]) -> Vec<Range<usize>> {
    let energies = frame_energies(samples);
    let energy_at = |frame: usize| energies.get(frame).copied().unwrap_or(0.0);
    let mut pieces = Vec::new();
    let mut start = 0_usize;
    while samples.len() - start * FRAME_SAMPLES > PIECE_FRAMES * FRAME_SAMPLES {
        let mut best = (start + SEARCH_FROM_FRAMES, f64::INFINITY);
        for frame in start + SEARCH_FROM_FRAMES..=start + PIECE_FRAMES {
            let energy = (frame - ENERGY_FRAMES / 2..frame + ENERGY_FRAMES / 2)
                .fold(0.0_f64, |sum, at| sum + energy_at(at));
            if energy <= best.1 {
                best = (frame, energy);
            }
        }
        pieces.push(start * FRAME_SAMPLES..best.0 * FRAME_SAMPLES);
        start = best.0;
    }
    pieces.push(start * FRAME_SAMPLES..samples.len());
    pieces
}

/// **The language of a recording that names none, detected once on its first piece** (`mel` is that piece's first
/// window): the encoder on the window, then one decoder step over `<|startoftranscript|>` and the largest language
/// token, which is what the window loop does on a file's first window. Every piece is then read in that language.
/// `None` for a vocabulary with no languages.
///
/// # Errors
///
/// The backend's refusal, or a step that answered no row.
pub fn language_of<B: SpeechBackend>(
    backend: &mut B,
    layout: &TokenLayout,
    mel: &[f32],
) -> Result<Option<String>, TranscribeError<B::Error>> {
    if !layout.is_multilingual() {
        return Ok(None);
    }
    backend.encode(mel).map_err(TranscribeError::Backend)?;
    backend.reset_decoder().map_err(TranscribeError::Backend)?;
    let rows = backend
        .feed(&[layout.sot], &[0])
        .map_err(TranscribeError::Backend)?;
    let row = rows.first().ok_or(TranscribeError::BadRow)?;
    Ok(detect_language(row, layout)
        .and_then(|(token, _)| layout.language_code(token))
        .map(str::to_owned))
}

/// **The transcript of a recording out of its pieces' transcripts**, `(the piece's first sample, its transcript)` in
/// the order of [`cut`]: every segment's start and end moved by the piece's start (its first sample over the sample
/// rate), the segments one after another in piece order with their positions counted anew, the language the first
/// piece's, the duration that of `samples` whole frames. A segment's tokens are left as the piece decoded them: its
/// timestamp tokens count from the piece's start.
#[must_use]
pub fn join(pieces: Vec<(usize, Transcript)>, samples: usize) -> Transcript {
    let language = pieces
        .first()
        .and_then(|(_, transcript)| transcript.language.clone());
    let mut segments = Vec::new();
    for (first_sample, transcript) in pieces {
        let offset = first_sample as f64 / 16_000.0;
        for mut segment in transcript.segments {
            segment.id = segments.len();
            segment.start += offset;
            segment.end += offset;
            segments.push(segment);
        }
    }
    Transcript {
        language,
        segments,
        duration: (samples / FRAME_SAMPLES) as f64 * FRAME_SECONDS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::Transcribed;

    /// Samples of a steady loudness: a fixed pattern of magnitude `level`, the same energy in every frame.
    fn steady(samples: usize, level: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| if i % 2 == 0 { level } else { -level })
            .collect()
    }

    fn silence(samples: &mut [f32], frames: Range<usize>) {
        for sample in &mut samples[frames.start * FRAME_SAMPLES..frames.end * FRAME_SAMPLES] {
            *sample = 0.0;
        }
    }

    /// **A recording of at most 30 s is one piece, the whole of it**, down to a recording shorter than a frame; one
    /// sample more is two pieces.
    ///
    /// **Mutation.** Cut while `>=` a window is left: the recording of exactly 30 s becomes two pieces.
    #[test]
    fn a_recording_of_at_most_thirty_seconds_is_one_piece() {
        for length in [0, 1, 159, 160, 16_000, PIECE_FRAMES * FRAME_SAMPLES] {
            assert_eq!(
                cut(&steady(length, 0.25)),
                vec![0..length],
                "{length} samples"
            );
        }
        assert_eq!(
            cut(&steady(PIECE_FRAMES * FRAME_SAMPLES + 1, 0.25)).len(),
            2
        );
    }

    /// **The cut is the quietest frame between 20 and 30 s after the piece's start, and the latest of equals.** A
    /// pause of 0.4 s is planted at 24.9 s (frames 2490 to 2529): every frame from 2500 to 2520 has 0.2 s of silence
    /// around it, and the cut is 2520. A longer pause before the 20 s mark and a softer passage inside the span are not
    /// chosen.
    ///
    /// **Mutation.** Keep the first of equals (`<` for `<=`): the cut is 2500. Judge a frame by the 0.2 s after it
    /// instead of around it: the cut is 2510. Cut at the end of the window: the cut is 3000.
    #[test]
    fn the_cut_is_the_quietest_frame_of_the_last_ten_seconds_and_the_latest_of_equals() {
        let mut samples = steady(40 * 16_000, 0.25);
        silence(&mut samples, 1000..1100);
        silence(&mut samples, 2490..2530);
        for sample in &mut samples[2700 * FRAME_SAMPLES..2760 * FRAME_SAMPLES] {
            *sample *= 0.01;
        }
        let pieces = cut(&samples);
        assert_eq!(
            pieces,
            vec![0..2520 * FRAME_SAMPLES, 2520 * FRAME_SAMPLES..samples.len()]
        );
    }

    /// **Where every frame is as loud as the next the cut is the latest frame, the end of the window**, and the pieces
    /// follow one another over the whole recording: 70 s of steady sound are 30 s, 30 s and 10 s.
    #[test]
    fn steady_sound_is_cut_at_the_end_of_each_window() {
        let samples = steady(70 * 16_000, 0.25);
        let second = 30 * 16_000;
        assert_eq!(
            cut(&samples),
            vec![0..second, second..2 * second, 2 * second..samples.len()]
        );
    }

    /// **Every piece but the last holds 20 to 30 s, the pieces are whole frames that follow one another, and the last
    /// ends with the recording**, over a recording whose loudness wanders; a last piece shorter than a frame is still a
    /// piece (30 s and 100 samples: the frames past the last whole one count nothing, so the cut is the window's end).
    ///
    /// **Mutation.** Search from the piece's start instead of 20 s after it: a piece is shorter than 20 s.
    #[test]
    fn the_pieces_cover_the_recording_in_spans_of_twenty_to_thirty_seconds() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut level = 0.2_f32;
        let samples: Vec<f32> = (0..200 * 16_000 + 77)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if i % 4_000 == 0 {
                    level = (state >> 40) as f32 / (1_u64 << 24) as f32;
                }
                ((state >> 11) as f32 / (1_u64 << 53) as f32 - 0.5) * level
            })
            .collect();
        let pieces = cut(&samples);
        assert!(pieces.len() >= 7 && pieces.len() <= 10, "{}", pieces.len());
        let mut at = 0;
        for (index, piece) in pieces.iter().enumerate() {
            assert_eq!(piece.start, at);
            assert_eq!(piece.start % FRAME_SAMPLES, 0);
            if index + 1 < pieces.len() {
                let frames = (piece.end - piece.start) / FRAME_SAMPLES;
                assert_eq!(piece.end % FRAME_SAMPLES, 0);
                assert!(
                    (SEARCH_FROM_FRAMES..=PIECE_FRAMES).contains(&frames),
                    "{frames}"
                );
            }
            at = piece.end;
        }
        assert_eq!(at, samples.len());
        let short = PIECE_FRAMES * FRAME_SAMPLES + 100;
        assert_eq!(
            cut(&steady(short, 0.25)),
            vec![
                0..PIECE_FRAMES * FRAME_SAMPLES,
                PIECE_FRAMES * FRAME_SAMPLES..short
            ]
        );
    }

    fn segment(id: usize, start: f64, end: f64, text: &str) -> Transcribed {
        Transcribed {
            id,
            start,
            end,
            text: text.to_owned(),
            tokens: vec![7, 8],
            average_log_probability: -0.1,
            no_speech_probability: 0.0,
            compression_ratio: 1.0,
            temperature: 0.0,
        }
    }

    /// **The join moves a piece's segments by the piece's start, counts their positions anew and keeps the first
    /// piece's language**; a piece with no segment adds none, and the duration is the recording's whole frames.
    ///
    /// **Mutation.** Leave the offset out: the second piece's segment starts at 0.5 s. Keep the pieces' own ids: two
    /// segments are numbered 0.
    #[test]
    fn the_join_offsets_the_segments_and_counts_them_anew() {
        let piece = |language: &str, segments: Vec<Transcribed>| Transcript {
            language: Some(language.to_owned()),
            segments,
            duration: 1.0,
        };
        let joined = join(
            vec![
                (
                    0,
                    piece(
                        "pl",
                        vec![segment(0, 0.0, 2.0, "a"), segment(1, 2.0, 4.5, "b")],
                    ),
                ),
                (24 * 16_000, piece("en", Vec::new())),
                (
                    48 * 16_000 + 160,
                    piece("en", vec![segment(0, 0.5, 3.0, "c")]),
                ),
            ],
            70 * 16_000 + 159,
        );
        assert_eq!(joined.language.as_deref(), Some("pl"));
        assert_eq!(joined.duration, 70.0);
        let seen: Vec<(usize, f64, f64, &str)> = joined
            .segments
            .iter()
            .map(|s| (s.id, s.start, s.end, s.text.as_str()))
            .collect();
        assert_eq!(
            seen,
            vec![
                (0, 0.0, 2.0, "a"),
                (1, 2.0, 4.5, "b"),
                (2, 48.51, 51.01, "c")
            ]
        );
        assert_eq!(joined.segments[2].tokens, vec![7, 8]);
        assert!(join(Vec::new(), 0).segments.is_empty());
    }

    /// A backend that records its words and answers a row whose largest language token is `language`.
    struct Detecting {
        language: u32,
        vocabulary: usize,
        words: Vec<String>,
    }

    impl SpeechBackend for Detecting {
        type Error = ();

        fn encode(&mut self, mel: &[f32]) -> Result<(), ()> {
            self.words.push(format!("encode {}", mel.len()));
            Ok(())
        }

        fn reset_decoder(&mut self) -> Result<(), ()> {
            self.words.push("reset".to_owned());
            Ok(())
        }

        fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> Result<Vec<Vec<f32>>, ()> {
            self.words.push(format!("feed {tokens:?} {rows:?}"));
            let mut row = vec![0.0_f32; self.vocabulary];
            row[self.language as usize] = 9.0;
            Ok(vec![row])
        }
    }

    /// **The language of a recording is detected as the window loop detects a file's**: the encoder on the first
    /// piece's window, the decoder emptied, one step over the start token, the largest language token. A vocabulary
    /// with no languages asks the backend nothing.
    ///
    /// **Mutation.** Skip the encode: the words are not the three. Answer the first language whatever the row: `pl`
    /// is read as `en`.
    #[test]
    fn the_language_is_one_detection_step_on_the_first_piece() {
        let layout = TokenLayout::from_vocab_size(51_865).expect("a vocabulary");
        let polish = layout.language_token("pl").expect("polish");
        let mut backend = Detecting {
            language: polish,
            vocabulary: layout.n_vocab,
            words: Vec::new(),
        };
        let language = language_of(&mut backend, &layout, &[0.0; 16]).expect("a detection");
        assert_eq!(language.as_deref(), Some("pl"));
        assert_eq!(
            backend.words,
            vec![
                "encode 16".to_owned(),
                "reset".to_owned(),
                format!("feed [{}] [0]", layout.sot)
            ]
        );
        let english = TokenLayout::from_vocab_size(51_864).expect("a vocabulary");
        backend.words.clear();
        assert!(matches!(
            language_of(&mut backend, &english, &[0.0; 16]),
            Ok(None)
        ));
        assert!(backend.words.is_empty());
    }

    /// The operator's two words, and nothing else.
    #[test]
    fn the_windows_word_is_independent_or_sequential() {
        assert_eq!(Windows::parse("independent"), Some(Windows::Independent));
        assert_eq!(Windows::parse("sequential"), Some(Windows::Sequential));
        assert_eq!(Windows::parse("Sequential"), None);
        assert_eq!(Windows::parse(""), None);
        assert_eq!(Windows::default(), Windows::Independent);
        for windows in [Windows::Independent, Windows::Sequential] {
            assert_eq!(Windows::parse(windows.as_str()), Some(windows));
        }
    }
}
