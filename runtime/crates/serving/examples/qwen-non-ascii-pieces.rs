// =============================================================================
// File: qwen-non-ascii-pieces.rs
// Description: Step 21 over the real qwen38-27b vocabulary: the 816 tokens that used to fail a
//              request, the text they spell when they are held instead, and no device.
// Example: cargo run -p tenta-serving --example qwen-non-ascii-pieces
// =============================================================================

//! **The defect this probe was written for, and the run that closes it.**
//!
//! `evidence/TF-P02-CORRECTNESS/` finding C-1: the serving path decided a token's representability
//! one token at a time. A byte-level BPE token whose bytes are a partial UTF-8 sequence of two or
//! more bytes — `e2 80`, the prefix of an em dash — was neither valid UTF-8 nor a single byte, so
//! it was refused and the whole request failed. **816 of qwen38-27b's 248 320 tokens are in that
//! class**, and they are the byte-prefixes of most of Unicode above ASCII.
//!
//! This example reads the real vocabulary and prints three things:
//!
//! 1. how many tokens are in each class, so the 816 and the 128 can be checked rather than quoted;
//! 2. what the six tokens the correctness critic named spell, and what step 21 now does with them;
//! 3. a whole non-ASCII string driven through `tenta_request_runtime::StreamingDetokenizer` token
//!    by token, with the delivered bytes compared to the input bytes.
//!
//! **Corrected 2026-08-21**, in shape and not in strictness: the first fix held the bytes in
//! `tenta_serving::CommittedByteStream`, a second copy of the UTF-8 boundary rule that existed only
//! because `TokenPiece` could not carry a multi-byte fragment. `TokenPiece::Bytes` removed the
//! reason, the buffer is deleted, and every case below is now taken against the buffer the flow
//! itself drives. Same vocabulary, same tokens, same comparison.
//!
//! It runs on the **CPU only**: admission opens the file and the tokenizer, and nothing here
//! dispatches anything. No number it prints is a measurement and none of it enters
//! `tenta-serving`'s entry, so nothing here is a gate cell under `ADR-0004`. The proof that the
//! same bytes come out of the *entry* is `qwen_byte_fragments_reach_the_client_as_text_through_the_entry`
//! in this crate's tests.

use std::path::Path;
use tenta_request_runtime::{StreamingDetokenizer, TokenPiece};
use tenta_serving::model::AdmittedModel;
use tenta_serving::{PromptEncoder, PromptText};

fn qwen_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}

/// The strings the round trip is taken over. Each one is a Unicode block whose lead bytes are in
/// the refused class.
const CASES: &[(&str, &str)] = &[
    ("punctuation", "Ala \u{2014} \u{201e}kot\u{201d} \u{2026}"),
    ("cjk", "\u{4e2d}\u{6587}\u{6d4b}\u{8bd5}"),
    ("hangul", "\u{d55c}\u{ad6d}\u{c5b4}"),
    ("cyrillic", "\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}"),
    ("emoji", "\u{1f642} \u{1f1f5}\u{1f1f1} \u{1fae0}"),
    (
        "mixed",
        "Ala \u{2014} \u{4e2d}\u{6587} \u{1f642} \u{3b1}\u{3b2}",
    ),
];

/// The byte strings `runtime/crates/serving/src/tests.rs` writes into `BYTE_LEVEL_VOCABULARY`.
///
/// The unit tests cannot open a 19 GB model file, so they spell a small vocabulary by hand. This
/// list is the binding that stops that vocabulary from drifting into fiction: every entry has to be
/// a byte string the real file really contains, and the identifier printed beside it is the one the
/// test's comment names.
const FIXTURE_BYTES: &[&[u8]] = &[
    &[0xE2, 0x80],
    &[0x94],
    &[0x9C],
    &[0x9D],
    &[0xA6],
    &[0x20, 0xF0, 0x9F],
    &[0x99, 0x82],
    &[0xE4, 0xB8],
    &[0xAD],
    &[0xFF],
];

fn main() {
    let path = Path::new(qwen_file());
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    if !AdmittedModel::admit(&mut original, path) {
        println!(
            "qwen_pieces admission refused: {}",
            original.refusal().map_or_else(
                || "the original admission did not complete".to_owned(),
                |cause| cause.to_string(),
            )
        );
        std::process::exit(1);
    }
    let model = original.model().expect("the actual admitted model");
    let vocabulary = match model.vocabulary_size() {
        Ok(vocabulary) => vocabulary,
        Err(cause) => {
            println!("qwen_pieces tokenizer refused: {cause}");
            std::process::exit(1);
        }
    };
    println!(
        "qwen_pieces file={} vocabulary={}",
        path.display(),
        vocabulary
    );

    let mut failures = classify(model, vocabulary);
    failures += named_tokens(model);
    failures += fixture_binding(model, vocabulary);
    failures += round_trips(model);

    if failures > 0 {
        println!("qwen_pieces failures={failures}");
        std::process::exit(1);
    }
    println!("qwen_pieces failures=0");
}

/// How the whole vocabulary divides, and what step 21 does with each part.
///
/// The 816 tokens the old rule refused are not one class but two, and the difference matters:
///
/// - a **lead** token spells a valid UTF-8 *prefix* — `e2 80`, `f0 9f`, `20 f0 9f` — and is held
///   the moment it arrives, whatever came before it;
/// - a **continuation** token begins with a byte in `80..=bf`, which can only ever follow a lead
///   byte — `9982` finishes an emoji, `82ac` finishes a euro sign. Standing alone it is genuinely
///   impossible and refusing it is right; after the lead token that precedes it in any real
///   sequence it completes a character.
///
/// So the number to check is not "how many are accepted alone" but "how many are refused **in the
/// sequence the model actually produces**", and that number has to be zero. The lead byte a
/// continuation token needs is derived from the token's own first byte: `80..=bf` continues a
/// sequence whose lead this function supplies.
fn classify(model: &AdmittedModel, vocabulary: u32) -> usize {
    let mut lead = 0usize;
    let mut continuation = 0usize;
    let mut raw = 0usize;
    let mut unreadable = 0usize;
    let mut refused_in_context = 0usize;
    for token in 0..vocabulary {
        let Ok(bytes) = model.token_bytes(token) else {
            unreadable += 1;
            continue;
        };
        if std::str::from_utf8(&bytes).is_ok() {
            continue;
        }
        if bytes.len() == 1 {
            raw += 1;
            continue;
        }
        // Held standing alone exactly when nothing in the token is already impossible: the bytes
        // are text followed by the beginning of one more character.
        let is_prefix = std::str::from_utf8(&bytes)
            .err()
            .is_some_and(|error| error.error_len().is_none());
        let Ok(mut stream) = StreamingDetokenizer::new(Vec::new()) else {
            unreadable += 1;
            continue;
        };
        if is_prefix {
            lead += 1;
        } else {
            continuation += 1;
            // Everything before this token in any real sequence, which is what the flow would have
            // pushed already. A four-byte sequence needs `f0` and as many continuation bytes as the
            // token is short of four; a three-byte one needs `e0`.
            for byte in preceding_lead(&bytes) {
                if stream.push(token, &TokenPiece::Byte(byte)).is_err() {
                    refused_in_context += 1;
                }
            }
        }
        if stream
            .push(token, &TokenPiece::Bytes(bytes.clone()))
            .is_err()
        {
            refused_in_context += 1;
        }
    }
    println!(
        "qwen_pieces partial_utf8_tokens={} lead_tokens={lead} continuation_tokens={continuation} \
         single_raw_byte_tokens={raw} unreadable_tokens={unreadable}",
        lead + continuation
    );
    println!("qwen_pieces partial_tokens_refused_in_sequence={refused_in_context}");
    usize::from(refused_in_context > 0)
}

/// The bytes any real sequence puts in front of a token that begins with a continuation byte.
///
/// A UTF-8 character is a lead byte plus one to three continuation bytes, so a token carrying `n`
/// continuation bytes is the tail of a character whose lead is `0xC0 | mask` for that length. The
/// answer is the lead byte plus however many continuation bytes are missing between it and the
/// token.
fn preceding_lead(bytes: &[u8]) -> Vec<u8> {
    let tail = bytes
        .iter()
        .take_while(|byte| (0x80..=0xBF).contains(*byte))
        .count();
    // A lead byte that admits the whole `80..=bf` range in every following position, so the
    // synthetic context never turns a legal tail into an overlong or out-of-range encoding: `e0`
    // and `f0` do restrict their first continuation, `e1` and `f1` do not.
    match tail {
        0 => Vec::new(),
        1 => vec![0xC2],
        2 => vec![0xE1],
        _ => vec![0xF1],
    }
}

/// The six tokens `evidence/TF-P02-CORRECTNESS/the-tokenizer-both-ways.md` names, with what each
/// one spells and what step 21 answers for it now.
fn named_tokens(model: &AdmittedModel) -> usize {
    let mut failures = 0usize;
    for token in [373u32, 9008, 54362, 1233, 10838, 169171] {
        let bytes = match model.token_bytes(token) {
            Ok(bytes) => bytes,
            Err(refusal) => {
                println!("qwen_pieces token={token} token_bytes refused: {refusal}");
                failures += 1;
                continue;
            }
        };
        let mut stream = match StreamingDetokenizer::new(Vec::new()) {
            Ok(stream) => stream,
            Err(refusal) => {
                println!("qwen_pieces token={token} detokenizer refused: {refusal}");
                failures += 1;
                continue;
            }
        };
        match stream.push(token, &TokenPiece::Bytes(bytes.clone())) {
            Ok(text) => println!(
                "qwen_pieces token={token} hex={} released_hex={} held_hex={}",
                hex(&bytes),
                hex(text.as_bytes()),
                hex(stream.unfinished_bytes())
            ),
            Err(refusal) => {
                println!(
                    "qwen_pieces token={token} hex={} REFUSED {refusal}",
                    hex(&bytes)
                );
                failures += 1;
            }
        }
    }
    failures
}

/// The binding between the hand-written test vocabulary and the real file.
fn fixture_binding(model: &AdmittedModel, vocabulary: u32) -> usize {
    let mut found: Vec<Option<u32>> = vec![None; FIXTURE_BYTES.len()];
    for token in 0..vocabulary {
        let Ok(bytes) = model.token_bytes(token) else {
            continue;
        };
        for (index, wanted) in FIXTURE_BYTES.iter().enumerate() {
            if found[index].is_none() && bytes.as_slice() == *wanted {
                found[index] = Some(token);
            }
        }
    }
    let mut failures = 0usize;
    for (wanted, token) in FIXTURE_BYTES.iter().zip(found.iter()) {
        match token {
            Some(token) => println!("qwen_pieces fixture_hex={} token={token}", hex(wanted)),
            None => {
                println!(
                    "qwen_pieces fixture_hex={} MISSING from this vocabulary",
                    hex(wanted)
                );
                failures += 1;
            }
        }
    }
    failures
}

/// Encode a non-ASCII string, then drive the tokens back through step 21 and compare **bytes**.
///
/// Not offered as a proof of the tokenizer — a round trip holds for a tokenizer that is wrong in
/// both directions, and `evidence/TF-P02-033/differential-correctness.md` is where the encoding is
/// proved against an external reference. What it proves is the half this card fixed: that the
/// bytes step 5 produced tokens for are the bytes step 21 delivers, with nothing refused, nothing
/// dropped and no U+FFFD invented.
fn round_trips(model: &AdmittedModel) -> usize {
    let mut failures = 0usize;
    for (name, text) in CASES {
        let tokens = match model
            .encoder_without_framing()
            .and_then(|encoder| encoder.encode(&PromptText::markup(text)))
        {
            Ok(tokens) => tokens,
            Err(refusal) => {
                println!("qwen_pieces case={name} encode refused: {refusal}");
                failures += 1;
                continue;
            }
        };
        let mut stream = match StreamingDetokenizer::new(Vec::new()) {
            Ok(stream) => stream,
            Err(refusal) => {
                println!("qwen_pieces case={name} detokenizer refused: {refusal}");
                failures += 1;
                continue;
            }
        };
        let mut delivered: Vec<u8> = Vec::new();
        let mut held_steps = 0usize;
        let mut refusal = None;
        for token in &tokens {
            let bytes = match model.token_bytes(*token) {
                Ok(bytes) => bytes,
                Err(what) => {
                    refusal = Some(what.to_string());
                    break;
                }
            };
            match stream.push(*token, &TokenPiece::Bytes(bytes)) {
                Ok(released) => {
                    if released.is_empty() {
                        held_steps += 1;
                    }
                    delivered.extend_from_slice(released.as_bytes());
                }
                Err(what) => {
                    refusal = Some(what.to_string());
                    break;
                }
            }
        }
        if let Some(what) = refusal {
            println!("qwen_pieces case={name} REFUSED {what}");
            failures += 1;
            continue;
        }
        let matched = delivered == text.as_bytes() && stream.unfinished_bytes().is_empty();
        if !matched {
            failures += 1;
        }
        println!(
            "qwen_pieces case={name} tokens={} steps_that_released_nothing={held_steps} \
             input_hex={} delivered_hex={} held_hex={} bytes_match={matched}",
            tokens.len(),
            hex(text.as_bytes()),
            hex(&delivered),
            hex(stream.unfinished_bytes()),
        );
    }
    failures
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join("")
}
