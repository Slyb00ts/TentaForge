// =============================================================================
// File: format.rs
// Description: The response bodies of the transcription route: json, text, verbose_json, srt and vtt, rendered from a Transcript with a hand-written JSON writer and integer millisecond arithmetic.
// Example: let body = format::render(&transcript, TranscriptionFormat::Srt, Task::Transcribe);
// =============================================================================

use crate::tokens::{LANGUAGE_NAMES, LANGUAGES, Task};
use crate::transcribe::Transcript;

/// The `response_format` values of the route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscriptionFormat {
    /// `{"text": ...}`.
    Json,
    /// The text alone.
    Text,
    /// Text, language, duration and every segment.
    VerboseJson,
    /// SubRip subtitles.
    Srt,
    /// WebVTT subtitles.
    Vtt,
}

impl TranscriptionFormat {
    /// The format a request names, or `None` for a name the route does not take.
    #[must_use]
    pub fn named(word: &str) -> Option<Self> {
        Some(match word {
            "json" => Self::Json,
            "text" => Self::Text,
            "verbose_json" => Self::VerboseJson,
            "srt" => Self::Srt,
            "vtt" => Self::Vtt,
            _ => return None,
        })
    }

    /// The `Content-Type` of the body.
    #[must_use]
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Json | Self::VerboseJson => "application/json",
            Self::Text | Self::Srt => "text/plain; charset=utf-8",
            Self::Vtt => "text/vtt; charset=utf-8",
        }
    }
}

/// The name of a language code (`pl` is `polish`), or the code when it has none.
#[must_use]
pub fn language_name(code: &str) -> &str {
    LANGUAGES
        .iter()
        .position(|known| *known == code)
        .and_then(|index| LANGUAGE_NAMES.get(index).copied())
        .unwrap_or(code)
}

/// A JSON string literal: quotes, backslashes and control characters escaped, everything else as it is.
fn json_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A finite number as JSON writes it; a non-finite one is `0`.
fn json_number(out: &mut String, value: f64) {
    if value.is_finite() {
        out.push_str(&format!("{value}"));
    } else {
        out.push('0');
    }
}

/// `HH:MM:SS` then `separator` then milliseconds, from seconds rounded to the nearest millisecond.
fn clock(seconds: f64, separator: char) -> String {
    let millis = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        millis / 3_600_000,
        millis / 60_000 % 60,
        millis / 1000 % 60,
        millis % 1000
    )
}

/// **The body of the answer** in `format`. A segment's text has the leading space the tokenizer gives it trimmed
/// in the subtitle formats; `text` is the segments' text as the reference joins it, trimmed once at its ends.
#[must_use]
pub fn render(transcript: &Transcript, format: TranscriptionFormat, task: Task) -> String {
    let text = transcript.text();
    let text = text.trim();
    match format {
        TranscriptionFormat::Text => format!("{text}\n"),
        TranscriptionFormat::Json => {
            let mut out = String::from("{\"text\":");
            json_string(&mut out, text);
            out.push('}');
            out
        }
        TranscriptionFormat::VerboseJson => {
            let mut out = String::from("{\"task\":");
            json_string(
                &mut out,
                if task == Task::Translate {
                    "translate"
                } else {
                    "transcribe"
                },
            );
            out.push_str(",\"language\":");
            json_string(
                &mut out,
                transcript.language.as_deref().map_or("", language_name),
            );
            out.push_str(",\"duration\":");
            json_number(&mut out, transcript.duration);
            out.push_str(",\"text\":");
            json_string(&mut out, text);
            out.push_str(",\"segments\":[");
            for (index, segment) in transcript.segments.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{{\"id\":{},\"start\":", segment.id));
                json_number(&mut out, segment.start);
                out.push_str(",\"end\":");
                json_number(&mut out, segment.end);
                out.push_str(",\"text\":");
                json_string(&mut out, &segment.text);
                out.push_str(",\"tokens\":[");
                let tokens: Vec<String> = segment.tokens.iter().map(u32::to_string).collect();
                out.push_str(&tokens.join(","));
                out.push_str("],\"temperature\":");
                json_number(&mut out, f64::from(segment.temperature));
                out.push_str(",\"avg_logprob\":");
                json_number(&mut out, f64::from(segment.average_log_probability));
                out.push_str(",\"compression_ratio\":");
                json_number(&mut out, f64::from(segment.compression_ratio));
                out.push_str(",\"no_speech_prob\":");
                json_number(&mut out, f64::from(segment.no_speech_probability));
                out.push('}');
            }
            out.push_str("]}");
            out
        }
        TranscriptionFormat::Srt => transcript
            .segments
            .iter()
            .enumerate()
            .map(|(index, segment)| {
                format!(
                    "{}\n{} --> {}\n{}\n\n",
                    index + 1,
                    clock(segment.start, ','),
                    clock(segment.end, ','),
                    segment.text.trim()
                )
            })
            .collect(),
        TranscriptionFormat::Vtt => {
            let cues: String = transcript
                .segments
                .iter()
                .map(|segment| {
                    format!(
                        "{} --> {}\n{}\n\n",
                        clock(segment.start, '.'),
                        clock(segment.end, '.'),
                        segment.text.trim()
                    )
                })
                .collect();
            format!("WEBVTT\n\n{cues}")
        }
    }
}
