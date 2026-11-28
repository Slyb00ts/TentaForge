// =============================================================================
// File: multipart.rs
// Description: A bounded, borrowed `multipart/form-data` reader (RFC 7578) for the task routes (S4d step 4): the boundary from the media type, then at most eight parts read in place from a received body, with no allocation.
// Example: let form = DetectionForm::read(body, boundary)?; let file = &body[form.file.clone()];
// =============================================================================

//! **One grammar, read in place.** A task route receives its whole body into a funded buffer
//! first (S4d E4), then this module walks it: the body starts with the first delimiter (no
//! preamble), each part has at most eight header lines of at most 1 KiB, its content runs to the
//! next `CRLF--boundary`, and the close delimiter ends the body (an epilogue after it is ignored,
//! as RFC 2046 allows). Delimiters are found by a block scan for their first two bytes, verified
//! only where they occur (a Knuth–Morris–Pratt scan with a stack table for a needle whose pair
//! recurs past eight bytes), so a hostile body costs one pass, never `n · m`.
//!
//! **Fields, strictly.** [`DetectionForm::read`] admits exactly the fields of
//! `/v1/vision/detect`: `model` and `file` once each, `score_threshold` and `iou_threshold` at
//! most once each. An unknown field, a repeated one, a field past its bound or a threshold that is
//! not a plain decimal (digits with at most one `.`) is refused by name. Nothing is copied: the result is ranges of the body.

use crate::error::{ServingRefusal, ServingResult};
use std::ops::Range;

/// The longest boundary RFC 2046 §5.1.1 allows.
const MAX_BOUNDARY: usize = 70;
/// The most parts a form may have.
const MAX_PARTS: usize = 8;
/// The most header lines of one part.
const MAX_PART_HEADERS: usize = 8;
/// The longest header line of a part.
const MAX_HEADER_LINE: usize = 1024;
/// The longest model name, as a tensor frame's (ADR-0047 §1).
const MAX_MODEL_NAME: usize = 256;
/// The longest threshold text.
const MAX_THRESHOLD_TEXT: usize = 32;

fn refused(at: &'static str) -> ServingRefusal {
    ServingRefusal::Multipart { at }
}

/// The boundary of a `multipart/form-data` media type: its `boundary` parameter, quoted or not,
/// 1 to 70 characters. `None` for any other media type or a missing or malformed boundary.
#[must_use]
pub fn form_boundary(content_type: &str) -> Option<&str> {
    let mut parameters = content_type.split(';');
    let media = parameters.next()?.trim();
    if !media.eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    let boundary = parameters.find_map(|parameter| {
        let (name, value) = parameter.split_once('=')?;
        name.trim()
            .eq_ignore_ascii_case("boundary")
            .then(|| value.trim())
    })?;
    let boundary = boundary
        .strip_prefix('"')
        .and_then(|b| b.strip_suffix('"'))
        .unwrap_or(boundary);
    // RFC 2046's bchars: no CR, LF or quote, not ending in a space.
    let legal = !boundary.is_empty()
        && boundary.len() <= MAX_BOUNDARY
        && !boundary.ends_with(' ')
        && boundary.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        && !boundary.contains('"');
    legal.then_some(boundary)
}

/// How many candidate starts the delimiter scan tests per block: one fixed width the compiler
/// turns into vector compares (one AVX2 register, two SSE2 ones), with no early exit inside a
/// block.
const SCAN_BLOCK: usize = 32;

/// The longest needle the pair filter of [`find`] takes when its first two bytes recur inside it:
/// past this, a near-miss could be re-verified from many overlapping candidates.
const PAIR_FILTER_OVERLAP: usize = 8;

/// The first position of `needle` in `haystack` at or after `from` (a needle is at most `CRLF--`
/// and a 70-byte boundary).
///
/// **Measured** (`evidence/TF-P02-080/http-overhead-20261013`): the byte-at-a-time
/// Knuth–Morris–Pratt scan read about 1.3 GB/s, 2.5 ms of a 3.2 MB photograph's request. A
/// candidate start must hold the needle's first two bytes; blocks of [`SCAN_BLOCK`] starts are
/// tested at once and only a block with a candidate is verified, start by start.
///
/// **Still one pass on a hostile body.** Each candidate is verified with at most `needle.len()`
/// compares. When the needle's first two bytes appear nowhere else in it — every delimiter here:
/// it starts with `CRLF` and a boundary has no CR or LF (RFC 2046 bchars) — a candidate's partial
/// match, with the byte that ends it, reaches at most two bytes into the next candidate, so all
/// verification together compares at most the body's length plus two bytes per candidate. A
/// needle whose pair
/// recurs is verified this way only up to [`PAIR_FILTER_OVERLAP`] bytes (`CRLF CRLF`, at most that
/// many compares per byte); a longer one takes [`find_kmp`]. No production boundary reaches that
/// fallback ([`form_boundary`] admits no CR or LF); it keeps the bound for any caller.
fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let m = needle.len();
    let (Some(&first), Some(&second)) = (needle.first(), needle.get(1)) else {
        return find_kmp(haystack, needle, from);
    };
    if !pair_filter_admits(needle) {
        return find_kmp(haystack, needle, from);
    }
    let hay = haystack.get(from..)?;
    // The candidate starts are `0..starts`; start `s` reads `hay[s]` and `hay[s + 1]`, and
    // `starts + 1 <= hay.len()` because the needle has at least two bytes.
    let starts = hay.len().checked_sub(m)? + 1;
    let at = |s: usize| hay.get(s..).is_some_and(|rest| rest.starts_with(needle));
    let (firsts, _) = hay.get(..starts)?.as_chunks::<SCAN_BLOCK>();
    let (seconds, _) = hay.get(1..=starts)?.as_chunks::<SCAN_BLOCK>();
    for (block, (a, b)) in firsts.iter().zip(seconds).enumerate() {
        let candidate = a
            .iter()
            .zip(b)
            .fold(false, |hit, (x, y)| hit | ((*x == first) & (*y == second)));
        if candidate {
            // Only the starts whose pair matched are verified (critic, LOW 1: verifying all 32
            // made a body of near misses about three times slower than the old scan).
            let base = block * SCAN_BLOCK;
            let paired = a
                .iter()
                .zip(b)
                .enumerate()
                .filter(|(_, (x, y))| **x == first && **y == second);
            for (k, _) in paired {
                if at(base + k) {
                    return Some(from + base + k);
                }
            }
        }
    }
    (firsts.len() * SCAN_BLOCK..starts)
        .find(|&s| at(s))
        .map(|s| from + s)
}

/// Whether [`find`]'s pair filter scans `needle` in one pass: two to the longest delimiter's bytes,
/// and its first two bytes appear nowhere else in it unless it is at most
/// [`PAIR_FILTER_OVERLAP`] bytes long.
fn pair_filter_admits(needle: &[u8]) -> bool {
    let (Some(first), Some(second)) = (needle.first(), needle.get(1)) else {
        return false;
    };
    let recurs = needle
        .windows(2)
        .skip(1)
        .any(|pair| pair == [*first, *second]);
    needle.len() <= MAX_BOUNDARY + 4 && (!recurs || needle.len() <= PAIR_FILTER_OVERLAP)
}

/// [`find`] by Knuth–Morris–Pratt with a stack table: one pass for any needle up to the longest
/// delimiter, at about a byte a step.
fn find_kmp(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let mut table = [0_usize; MAX_BOUNDARY + 4];
    let m = needle.len();
    if m == 0 || m > table.len() {
        return None;
    }
    let mut k = 0;
    for i in 1..m {
        while k > 0 && needle.get(i) != needle.get(k) {
            k = *table.get(k - 1)?;
        }
        if needle.get(i) == needle.get(k) {
            k += 1;
        }
        *table.get_mut(i)? = k;
    }
    let mut matched = 0;
    for (index, byte) in haystack.iter().enumerate().skip(from) {
        while matched > 0 && Some(byte) != needle.get(matched) {
            matched = *table.get(matched - 1)?;
        }
        if Some(byte) == needle.get(matched) {
            matched += 1;
        }
        if matched == m {
            return Some(index + 1 - m);
        }
    }
    None
}

/// One part's `Content-Disposition` name and filename, and its `Content-Type`.
#[derive(Clone, Copy, Debug, Default)]
struct PartHeaders<'a> {
    name: Option<&'a str>,
    content_type: Option<&'a str>,
}

/// A quoted or bare parameter value of a `Content-Disposition` header.
fn parameter<'a>(header: &'a str, wanted: &str) -> Option<&'a str> {
    header.split(';').skip(1).find_map(|parameter| {
        let (name, value) = parameter.split_once('=')?;
        if !name.trim().eq_ignore_ascii_case(wanted) {
            return None;
        }
        let value = value.trim();
        Some(
            value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .unwrap_or(value),
        )
    })
}

fn part_headers(block: &[u8]) -> ServingResult<PartHeaders<'_>> {
    let text = std::str::from_utf8(block).map_err(|_| refused("a part header is not UTF-8"))?;
    let mut headers = PartHeaders::default();
    let mut disposition = false;
    for (count, line) in text.split("\r\n").enumerate() {
        if count >= MAX_PART_HEADERS || line.len() > MAX_HEADER_LINE {
            return Err(refused("a part's headers exceed their bound"));
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| refused("a part header without a colon"))?;
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-disposition") {
            if disposition {
                return Err(refused("a part with two dispositions"));
            }
            disposition = true;
            let kind = value.split(';').next().unwrap_or_default().trim();
            if !kind.eq_ignore_ascii_case("form-data") {
                return Err(refused("a part that is not form-data"));
            }
            headers.name = parameter(value, "name");
        } else if name.eq_ignore_ascii_case("content-type") {
            headers.content_type = Some(value);
        }
    }
    if headers.name.is_none() {
        return Err(refused("a part without a field name"));
    }
    Ok(headers)
}

/// **The fields of one `/v1/vision/detect` form**, as ranges of the body it was read from.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectionForm<'a> {
    /// The `model` field: the served model's name.
    pub model: &'a str,
    /// The `file` field's content: the image file.
    pub file: Range<usize>,
    /// The `file` part's declared `Content-Type`, if any.
    pub file_type: Option<&'a str>,
    /// The `score_threshold` field, if any.
    pub score_threshold: Option<f64>,
    /// The `iou_threshold` field, if any.
    pub iou_threshold: Option<f64>,
}

/// **A threshold is a plain decimal** (critic review of `a9a65652`, finding 7): ASCII digits with
/// at most one `.`, at least one digit, nothing else — no sign, exponent, `inf`/`NaN` spelling or
/// surrounding space. `0.5`, `.5`, `1.` and `1` are decimals; `1e-1`, `+.5`, `infinity`, ` 0.5`
/// and `.` are not. Such a text is always finite; the profile then checks `[0, 1]`.
fn threshold(text: &[u8]) -> ServingResult<f64> {
    if text.len() > MAX_THRESHOLD_TEXT {
        return Err(refused("a threshold field exceeds its bound"));
    }
    let digits = text.iter().filter(|b| b.is_ascii_digit()).count();
    let dots = text.iter().filter(|b| **b == b'.').count();
    if digits == 0 || dots > 1 || digits + dots != text.len() {
        return Err(refused("a threshold field is not a decimal"));
    }
    std::str::from_utf8(text)
        .ok()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| refused("a threshold field is not a decimal"))
}

/// One part of a form: its field name, the range of its content in the body, its declared `Content-Type`.
struct Part<'a> {
    name: &'a str,
    content: Range<usize>,
    content_type: Option<&'a str>,
}

/// **Walks the parts of a form in place, in order**, calling `visit` on each. The grammar is the one the module
/// states: the body starts with the first delimiter, each part has bounded headers and runs to the next delimiter,
/// the close delimiter ends the body, and more than `max_parts` parts is refused.
fn walk<'a>(
    body: &'a [u8],
    boundary: &str,
    max_parts: usize,
    mut visit: impl FnMut(Part<'a>) -> ServingResult<()>,
) -> ServingResult<()> {
    let mut dash = [0_u8; MAX_BOUNDARY + 4];
    let delimiter = {
        let bytes = boundary.as_bytes();
        let length = bytes.len() + 4;
        let slot = dash
            .get_mut(..length)
            .ok_or_else(|| refused("the boundary"))?;
        slot.get_mut(..4)
            .ok_or_else(|| refused("the boundary"))?
            .copy_from_slice(b"\r\n--");
        slot.get_mut(4..)
            .ok_or_else(|| refused("the boundary"))?
            .copy_from_slice(bytes);
        dash.get(..length).ok_or_else(|| refused("the boundary"))?
    };
    // The first delimiter has no leading CRLF.
    let first = delimiter.get(2..).ok_or_else(|| refused("the boundary"))?;
    if !body.starts_with(first) {
        return Err(refused("the body does not start with its boundary"));
    }
    let mut at = first.len();
    let mut parts = 0;
    loop {
        // After a delimiter: `--` closes the form, CRLF starts a part.
        match body.get(at..at + 2) {
            Some(b"--") => return Ok(()),
            Some(b"\r\n") => at += 2,
            _ => return Err(refused("a delimiter is not followed by CRLF or --")),
        }
        parts += 1;
        if parts > max_parts {
            return Err(refused("more than eight parts"));
        }
        let headers_end = find(body, b"\r\n\r\n", at)
            .filter(|end| end - at <= MAX_PART_HEADERS * (MAX_HEADER_LINE + 2))
            .ok_or_else(|| refused("a part's headers do not end"))?;
        let headers = part_headers(body.get(at..headers_end).unwrap_or_default())?;
        let content_start = headers_end + 4;
        let content_end = find(body, delimiter, content_start)
            .ok_or_else(|| refused("a part is not closed by its boundary"))?;
        at = content_end + delimiter.len();
        visit(Part {
            name: headers.name.unwrap_or_default(),
            content: content_start..content_end,
            content_type: headers.content_type,
        })?;
    }
}

impl<'a> DetectionForm<'a> {
    /// Reads `body` as a form delimited by `boundary`, in place.
    ///
    /// # Errors
    /// [`ServingRefusal::Multipart`] naming the rule broken: a body that does not start with the
    /// delimiter or has no close delimiter, a part's headers, more than eight parts, an unknown,
    /// repeated or missing field, a model name that is empty, not UTF-8 or past 256 bytes, or a
    /// threshold that is not a plain decimal.
    pub fn read(body: &'a [u8], boundary: &str) -> ServingResult<Self> {
        Self::read_fields(body, boundary, false).map(|(form, _)| form)
    }

    /// Reads `body` as the form of `/v1/vision/ocr`: the detection form beside the `recognition_model` field,
    /// which this route requires once and `/v1/vision/detect` refuses as an unknown field.
    ///
    /// # Errors
    /// As [`Self::read`], and the recognition field missing, repeated, empty, not UTF-8 or past 256 bytes.
    pub fn read_ocr(body: &'a [u8], boundary: &str) -> ServingResult<(Self, &'a str)> {
        let (form, recognition) = Self::read_fields(body, boundary, true)?;
        let recognition =
            recognition.ok_or_else(|| refused("the recognition_model field is missing"))?;
        Ok((form, recognition))
    }

    fn read_fields(
        body: &'a [u8],
        boundary: &str,
        ocr: bool,
    ) -> ServingResult<(Self, Option<&'a str>)> {
        let (mut model, mut file, mut score, mut iou) = (None, None, None, None);
        let mut recognition = None;
        walk(body, boundary, MAX_PARTS, |part| {
            let content = body.get(part.content.clone()).unwrap_or_default();
            let duplicate = || refused("a field is repeated");
            match part.name {
                "model" => {
                    if model.is_some() {
                        return Err(duplicate());
                    }
                    model = Some(model_name(content)?);
                }
                "file" => {
                    if file.is_some() {
                        return Err(duplicate());
                    }
                    file = Some((part.content, part.content_type));
                }
                "score_threshold" => {
                    if score.is_some() {
                        return Err(duplicate());
                    }
                    score = Some(threshold(content)?);
                }
                "iou_threshold" => {
                    if iou.is_some() {
                        return Err(duplicate());
                    }
                    iou = Some(threshold(content)?);
                }
                "recognition_model" if ocr => {
                    if recognition.is_some() {
                        return Err(duplicate());
                    }
                    recognition = Some(model_name(content)?);
                }
                _ => return Err(refused("an unknown field")),
            }
            Ok(())
        })?;
        let model = model.ok_or_else(|| refused("the model field is missing"))?;
        let (file, file_type) = file.ok_or_else(|| refused("the file field is missing"))?;
        Ok((
            Self {
                model,
                file,
                file_type,
                score_threshold: score,
                iou_threshold: iou,
            },
            recognition,
        ))
    }
}

/// A model name: UTF-8, not empty, at most 256 bytes.
fn model_name(content: &[u8]) -> ServingResult<&str> {
    let name = std::str::from_utf8(content).map_err(|_| refused("the model field is not UTF-8"))?;
    if name.is_empty() || name.len() > MAX_MODEL_NAME {
        return Err(refused("the model field is empty or past 256 bytes"));
    }
    Ok(name)
}

/// The most parts a speech form may have: the six fields and two granularities.
const MAX_SPEECH_PARTS: usize = 8;
/// The longest `prompt` field, in bytes.
const MAX_SPEECH_PROMPT: usize = 4096;
/// The longest `language` or `response_format` field.
const MAX_SPEECH_WORD: usize = 16;

/// **The fields of one `/v1/audio/transcriptions` form**, as ranges and slices of the body it was read from.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechForm<'a> {
    /// The `model` field: the served model's name.
    pub model: &'a str,
    /// The `file` field's content: the audio file.
    pub file: Range<usize>,
    /// The `file` part's declared `Content-Type`, if any.
    pub file_type: Option<&'a str>,
    /// The `language` field, if any: letters only, at most 16.
    pub language: Option<&'a str>,
    /// The `prompt` field, if any.
    pub prompt: Option<&'a str>,
    /// The `temperature` field, if any: a plain decimal.
    pub temperature: Option<f64>,
    /// The `response_format` field, if any: lower-case letters and underscore.
    pub response_format: Option<&'a str>,
    /// Whether `timestamp_granularities[]` named `segment`.
    pub segment_timestamps: bool,
}

/// A short word field: ASCII letters (and `_` when `underscore`), 1 to 16 bytes.
fn word(content: &[u8], underscore: bool) -> ServingResult<&str> {
    let text = std::str::from_utf8(content).map_err(|_| refused("a word field is not UTF-8"))?;
    let legal = !text.is_empty()
        && text.len() <= MAX_SPEECH_WORD
        && text
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || (underscore && b == b'_'));
    legal
        .then_some(text)
        .ok_or_else(|| refused("a word field is empty, too long or not letters"))
}

impl<'a> SpeechForm<'a> {
    /// Reads `body` as a form delimited by `boundary`, in place.
    ///
    /// # Errors
    /// [`ServingRefusal::Multipart`] naming the rule broken: the grammar's, an unknown or repeated field, a missing
    /// `model` or `file`, a word field that is not letters, a prompt past 4 KiB or not UTF-8, a temperature that is
    /// not a plain decimal, or a granularity other than `segment` (word timestamps are not served).
    pub fn read(body: &'a [u8], boundary: &str) -> ServingResult<Self> {
        let (mut model, mut file, mut language, mut prompt) = (None, None, None, None);
        let (mut temperature, mut format, mut segment) = (None, None, false);
        walk(body, boundary, MAX_SPEECH_PARTS, |part| {
            let content = body.get(part.content.clone()).unwrap_or_default();
            let duplicate = || refused("a field is repeated");
            match part.name {
                "model" => {
                    if model.is_some() {
                        return Err(duplicate());
                    }
                    model = Some(model_name(content)?);
                }
                "file" => {
                    if file.is_some() {
                        return Err(duplicate());
                    }
                    file = Some((part.content, part.content_type));
                }
                "language" => {
                    if language.is_some() {
                        return Err(duplicate());
                    }
                    language = Some(word(content, false)?);
                }
                "prompt" => {
                    if prompt.is_some() {
                        return Err(duplicate());
                    }
                    if content.len() > MAX_SPEECH_PROMPT {
                        return Err(refused("the prompt field exceeds its bound"));
                    }
                    prompt = Some(
                        std::str::from_utf8(content)
                            .map_err(|_| refused("the prompt field is not UTF-8"))?,
                    );
                }
                "temperature" => {
                    if temperature.is_some() {
                        return Err(duplicate());
                    }
                    temperature = Some(threshold(content)?);
                }
                "response_format" => {
                    if format.is_some() {
                        return Err(duplicate());
                    }
                    format = Some(word(content, true)?);
                }
                "timestamp_granularities[]" => {
                    if content != b"segment" {
                        return Err(refused("a timestamp granularity other than segment"));
                    }
                    if segment {
                        return Err(duplicate());
                    }
                    segment = true;
                }
                _ => return Err(refused("an unknown field")),
            }
            Ok(())
        })?;
        let model = model.ok_or_else(|| refused("the model field is missing"))?;
        let (file, file_type) = file.ok_or_else(|| refused("the file field is missing"))?;
        Ok(Self {
            model,
            file,
            file_type,
            language,
            prompt,
            temperature,
            response_format: format,
            segment_timestamps: segment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, content_type, content) in parts {
            body.extend_from_slice(b"--XyZ\r\n");
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"").as_bytes(),
            );
            if *name == "file" {
                body.extend_from_slice(b"; filename=\"face.jpg\"");
            }
            body.extend_from_slice(b"\r\n");
            if let Some(content_type) = content_type {
                body.extend_from_slice(format!("Content-Type: {content_type}\r\n").as_bytes());
            }
            body.extend_from_slice(b"\r\n");
            body.extend_from_slice(content);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--XyZ--\r\n");
        body
    }

    #[test]
    fn a_boundary_is_read_from_the_media_type() {
        assert_eq!(
            form_boundary("multipart/form-data; boundary=XyZ"),
            Some("XyZ")
        );
        assert_eq!(
            form_boundary("Multipart/Form-Data; charset=utf-8; boundary=\"a b\""),
            Some("a b")
        );
        assert_eq!(form_boundary("multipart/mixed; boundary=XyZ"), None);
        assert_eq!(form_boundary("multipart/form-data"), None);
        assert_eq!(form_boundary("multipart/form-data; boundary="), None);
        let long = format!("multipart/form-data; boundary={}", "b".repeat(71));
        assert_eq!(form_boundary(&long), None);
    }

    #[test]
    fn the_fields_are_read_in_place() {
        // The file holds the delimiter's prefix without its boundary, and CRLF.
        let image: &[u8] = b"\xff\xd8\xff\r\n--Xy\r\n-\r\n";
        let body = form(&[
            ("model", None, b"face"),
            ("file", Some("image/jpeg"), image),
            ("score_threshold", None, b"0.75"),
        ]);
        let read = DetectionForm::read(&body, "XyZ").expect("a form");
        assert_eq!(read.model, "face");
        assert_eq!(&body[read.file.clone()], image);
        assert_eq!(read.file_type, Some("image/jpeg"));
        assert_eq!(
            (read.score_threshold, read.iou_threshold),
            (Some(0.75), None)
        );
    }

    #[test]
    fn a_threshold_is_a_plain_decimal() {
        for (text, value) in [
            (&b"0.5"[..], 0.5),
            (b".5", 0.5),
            (b"1.", 1.0),
            (b"1", 1.0),
            (b"0", 0.0),
            (b"0.250", 0.25),
        ] {
            assert_eq!(threshold(text).ok(), Some(value), "{text:?}");
        }
    }

    #[test]
    fn a_broken_form_is_refused_by_rule() {
        let at = |body: &[u8]| match DetectionForm::read(body, "XyZ") {
            Err(ServingRefusal::Multipart { at }) => at,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            at(b"preamble\r\n--XyZ--"),
            "the body does not start with its boundary"
        );
        assert_eq!(
            at(&form(&[("model", None, b"m")])),
            "the file field is missing"
        );
        assert_eq!(
            at(&form(&[("file", None, b"x")])),
            "the model field is missing"
        );
        assert_eq!(
            at(&form(&[("model", None, b"a"), ("model", None, b"b")])),
            "a field is repeated"
        );
        assert_eq!(
            at(&form(&[("model", None, b"a"), ("prompt", None, b"b")])),
            "an unknown field"
        );
        for text in [
            &b"NaN"[..],
            b"half",
            b"1e-1",
            b"+.5",
            b"-0",
            b"infinity",
            b"inf",
            b" 0.5",
            b"0.5 ",
            b".",
            b"1.2.3",
            b"",
        ] {
            assert_eq!(
                at(&form(&[("iou_threshold", None, text)])),
                "a threshold field is not a decimal",
                "{:?}",
                String::from_utf8_lossy(text)
            );
        }
        let mut open = form(&[("model", None, b"a"), ("file", None, b"x")]);
        open.truncate(open.len() - 9);
        assert_eq!(at(&open), "a part is not closed by its boundary");
        let mut torn = form(&[("model", None, b"a"), ("file", None, b"x")]);
        torn.truncate(torn.len() - 4);
        assert_eq!(at(&torn), "a delimiter is not followed by CRLF or --");
    }

    /// The first match by definition, for the scans to agree with.
    fn naive(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
        if needle.is_empty() || needle.len() > MAX_BOUNDARY + 4 {
            return None;
        }
        (from..haystack.len()).find(|&s| {
            haystack
                .get(s..)
                .is_some_and(|rest| rest.starts_with(needle))
        })
    }

    #[test]
    fn the_block_scan_finds_the_first_match_wherever_it_stands() {
        // A deterministic generator (xorshift64): bytes from a small alphabet so `CR LF -` and
        // boundary bytes occur often, matches placed on, before and after block edges, and every
        // `from` near them.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alphabet = b"\r\n-XyZ\xFF";
        let needles: [&[u8]; 5] = [b"\r\n\r\n", b"\r\n--XyZ", b"\r\n--X", b"\r\n", b"Zy"];
        let mut compared = 0_u32;
        for length in [0_usize, 1, 2, 5, 31, 32, 33, 63, 64, 65, 66, 97, 200] {
            for _ in 0..40 {
                let mut hay: Vec<u8> = (0..length)
                    .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                    .collect();
                for needle in needles {
                    if length >= needle.len() && next() % 2 == 0 {
                        let at = (next() as usize) % (length - needle.len() + 1);
                        hay[at..at + needle.len()].copy_from_slice(needle);
                    }
                    for from in [
                        0,
                        1,
                        2,
                        30,
                        31,
                        32,
                        33,
                        length.saturating_sub(1),
                        length,
                        length + 1,
                    ] {
                        let expected = naive(&hay, needle, from);
                        assert_eq!(
                            find(&hay, needle, from),
                            expected,
                            "{hay:?} {needle:?} {from}"
                        );
                        assert_eq!(find_kmp(&hay, needle, from), expected);
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 20_000);
    }

    #[test]
    fn every_block_edge_is_searched() {
        // The needle at each start of a 200-byte zero body, alone: the scan's block and tail
        // splits must not lose a start, nor report one before `from`.
        let needle = b"\r\n--XyZ";
        for at in 0..=200 - needle.len() {
            let mut hay = vec![0_u8; 200];
            hay[at..at + needle.len()].copy_from_slice(needle);
            assert_eq!(find(&hay, needle, 0), Some(at));
            assert_eq!(find(&hay, needle, at), Some(at));
            assert_eq!(find(&hay, needle, at + 1), None);
            // A pair without its rest is not a match.
            hay[at + needle.len() - 1] = b'z';
            assert_eq!(find(&hay, needle, 0), None);
        }
    }

    #[test]
    fn the_pair_filter_takes_only_needles_it_scans_in_one_pass() {
        // Every delimiter this reader searches for: `CR LF CR LF` (its pair recurs, four bytes)
        // and `CR LF -- boundary` up to the longest boundary.
        let longest: Vec<u8> = b"\r\n--"
            .iter()
            .copied()
            .chain([b'b'; MAX_BOUNDARY])
            .collect();
        for needle in [&b"\r\n\r\n"[..], b"\r\n--XyZ", &longest, b"ab"] {
            assert!(pair_filter_admits(needle), "{needle:?}");
        }
        // A pair that recurs in a needle past eight bytes, a needle too short for a pair, and one
        // past the longest delimiter go to Knuth–Morris–Pratt.
        let recurring: Vec<u8> = b"\r\n-".iter().copied().cycle().take(9).collect();
        let too_long: Vec<u8> = longest.iter().copied().chain(*b"b").collect();
        for needle in [&recurring[..], b"\r\n\r\n\r\n\r\n\r", b"\r", b"", &too_long] {
            assert!(!pair_filter_admits(needle), "{needle:?}");
        }
        // The eight-byte edge, and a pair that recurs only as its own last byte's start.
        assert!(pair_filter_admits(b"\r\n-\r\n---"));
        assert!(!pair_filter_admits(b"\r\n-\r\n----"));
        assert!(pair_filter_admits(b"\r\n--------\r"));
        // Both scans agree on such a needle, near misses and all.
        let mut hay: Vec<u8> = Vec::new();
        for _ in 0..1_000 {
            hay.extend_from_slice(&recurring[..8]);
        }
        hay.extend_from_slice(&recurring);
        assert_eq!(find(&hay, &recurring, 0), naive(&hay, &recurring, 0));
    }

    #[test]
    fn the_delimiter_scan_is_linear_on_near_misses() {
        // `\r\n--XyZ` almost everywhere: each near miss costs the KMP table, not a rescan.
        let mut body = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n".to_vec();
        for _ in 0..200_000 {
            body.extend_from_slice(b"\r\n--Xy");
        }
        body.extend_from_slice(
            b"\r\n--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n--XyZ--",
        );
        let started = std::time::Instant::now();
        let read = DetectionForm::read(&body, "XyZ").expect("a form");
        assert_eq!(read.file.len(), 6 * 200_000);
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }

    /// **A speech form is read in place: the file is a range, the optional fields are slices, and the granularity is `segment` only.**
    #[test]
    fn a_speech_form_is_read_in_place() {
        let audio: &[u8] = b"RIFF\r\n--Xy\r\n-\r\n";
        let body = form(&[
            ("model", None, b"whisper-base"),
            ("file", Some("audio/wav"), audio),
            ("language", None, b"pl"),
            ("prompt", None, "Dzień dobry".as_bytes()),
            ("temperature", None, b"0.2"),
            ("response_format", None, b"verbose_json"),
            ("timestamp_granularities[]", None, b"segment"),
        ]);
        let read = SpeechForm::read(&body, "XyZ").expect("a form");
        assert_eq!(read.model, "whisper-base");
        assert_eq!(&body[read.file.clone()], audio);
        assert_eq!(read.file_type, Some("audio/wav"));
        assert_eq!(
            (
                read.language,
                read.prompt,
                read.temperature,
                read.response_format
            ),
            (
                Some("pl"),
                Some("Dzień dobry"),
                Some(0.2),
                Some("verbose_json")
            )
        );
        assert!(read.segment_timestamps);
        let minimal = form(&[("model", None, b"m"), ("file", None, b"x")]);
        let bare = SpeechForm::read(&minimal, "XyZ").expect("a form");
        assert_eq!(
            (
                bare.language,
                bare.prompt,
                bare.temperature,
                bare.response_format,
                bare.segment_timestamps
            ),
            (None, None, None, None, false)
        );
    }

    /// **A speech form is refused by rule: missing or repeated fields, a word field that is not letters, a prompt over
    /// its bound, a temperature that is not a decimal, word timestamps, an unknown field.**
    ///
    /// **Mutation.** Admit `word` granularity, drop the prompt bound, or let a language carry digits: a row fails.
    #[test]
    fn a_broken_speech_form_is_refused_by_rule() {
        let at = |body: &[u8]| match SpeechForm::read(body, "XyZ") {
            Err(ServingRefusal::Multipart { at }) => at,
            other => panic!("{other:?}"),
        };
        let with = |name: &str, value: &[u8]| {
            form(&[
                ("model", None, b"m"),
                ("file", None, b"x"),
                (name, None, value),
            ])
        };
        assert_eq!(
            at(&form(&[("file", None, b"x")])),
            "the model field is missing"
        );
        assert_eq!(
            at(&form(&[("model", None, b"m")])),
            "the file field is missing"
        );
        assert_eq!(
            at(&with("language", b"p1")),
            "a word field is empty, too long or not letters"
        );
        assert_eq!(
            at(&with("language", b"")),
            "a word field is empty, too long or not letters"
        );
        assert_eq!(
            at(&with("response_format", b"verbose json")),
            "a word field is empty, too long or not letters"
        );
        assert_eq!(
            at(&with("response_format", &[b'a'; 17])),
            "a word field is empty, too long or not letters"
        );
        assert_eq!(
            at(&with("prompt", &vec![b'a'; 4097])),
            "the prompt field exceeds its bound"
        );
        assert_eq!(
            at(&with("prompt", &[0xff, 0xfe])),
            "the prompt field is not UTF-8"
        );
        assert_eq!(
            at(&with("temperature", b"hot")),
            "a threshold field is not a decimal"
        );
        assert_eq!(
            at(&with("timestamp_granularities[]", b"word")),
            "a timestamp granularity other than segment"
        );
        assert_eq!(at(&with("score_threshold", b"0.5")), "an unknown field");
        let twice = form(&[
            ("model", None, b"m"),
            ("file", None, b"x"),
            ("language", None, b"pl"),
            ("language", None, b"en"),
        ]);
        assert_eq!(at(&twice), "a field is repeated");
        let thrice = form(&[
            ("model", None, b"m"),
            ("file", None, b"x"),
            ("timestamp_granularities[]", None, b"segment"),
            ("timestamp_granularities[]", None, b"segment"),
        ]);
        assert_eq!(at(&thrice), "a field is repeated");
    }
}
