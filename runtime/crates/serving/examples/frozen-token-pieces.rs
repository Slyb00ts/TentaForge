// =============================================================================
// File: frozen-token-pieces.rs
// Description: Whether the serving path can carry each frozen answer as text, and what framing each
//              frozen file declares — both read off the files themselves, with no device.
// Example: cargo run -p tenta-serving --example frozen-token-pieces
// =============================================================================

//! **What this probe is for, and what it deliberately is not.**
//!
//! `TF-P02-024` round four put `tenta run` through `ServingEntry::serve`, and that changed what
//! happens to a committed token: step 21 detokenizes it through `AdmittedModel::token_bytes` and
//! `tenta_request_runtime::StreamingDetokenizer`, where the old path printed an identifier and
//! stopped. That is a way the three frozen answers could stop coming out, so it is checked here
//! rather than discovered on the one machine that has a GPU.
//!
//! **Corrected again 2026-08-21**, in shape and not in strictness. The first fix held the bytes in
//! `tenta_serving::CommittedByteStream`, a buffer this crate grew because `TokenPiece` could carry
//! one string or one byte and a two-byte fragment is neither. `TokenPiece::Bytes` removed that
//! reason and the buffer is deleted, so this probe drives the same tokens through the buffer that
//! was always there: the flow's own `StreamingDetokenizer`. Same tokens, same comparison, same
//! bytes.
//!
//! **Corrected 2026-08-21, and the correction is the point of this file now.** An earlier version
//! of this probe asserted that a token whose bytes are neither text nor one raw byte is *refused*,
//! and called that refusal correct. It is not. Over a byte-level vocabulary a token carrying two or
//! three bytes of a character is the ordinary case — 816 of qwen38-27b's 248 320 tokens — and
//! refusing them meant that model could not emit non-ASCII text through the entry at all
//! (`evidence/TF-P02-CORRECTNESS/` finding C-1). The bytes are now **held** until the character
//! completes. What survives from the old reasoning is the half that was right: no replacement
//! character is invented, and bytes that can never be text still refuse, carrying everything the
//! stream was holding.
//!
//! It runs on the **CPU only**: admission opens the file and the tokenizer, and nothing here
//! dispatches anything. No number it prints is a measurement and none of it enters `tenta-serving`'s
//! entry, so nothing here is a gate cell under `ADR-0004`.
//!
//! The second half is chapter 40's framing key having a real consumer. `AddedTokens::AsModelDeclares`
//! refuses on a file that declares no end-of-sequence framing, and this prints which of the three
//! files does that — the measurement `evidence/TF-P02-024/routed-out.md` §11 recorded and this round
//! closed with `ConfigKey::PromptFramingOrdinal`.

use std::path::Path;
use tenta_request_runtime::{StreamingDetokenizer, TokenPiece};
use tenta_serving::model::{AdmittedModel, PromptFraming};
use tenta_serving::{PromptEncoder, PromptText};

/// The three frozen files, with the answer each of them is frozen to.
///
/// The tokens are `TF-P02-024`'s `## Verification` block, character for character: the first is the
/// token the prompt selects and the rest are the continuation.
const FROZEN: &[(&str, &[u32])] = &[
    ("bench/bielik-11b-Q4_K_M.gguf", &[283, 263, 263, 263, 263]),
    (
        "bench/bielik-7b-Q4_K_M.gguf",
        &[28708, 294, 424, 28717, 296],
    ),
    ("bench/qwen38-27b-Q4_K_M.gguf", &[29, 220, 361, 64, 29]),
];

fn main() {
    let mut failures = 0usize;
    let mut originals: [_; FROZEN.len()] =
        std::array::from_fn(|_| tenta_serving::model::ModelAdmissionBody::prepare());
    for ((path, tokens), original) in FROZEN.iter().zip(&mut originals) {
        let path = tenta_test_models::path(path);
        match report(original, Path::new(path), tokens) {
            Ok(()) => {}
            Err(message) => {
                println!("frozen_pieces file={path} refused={message}");
                failures += 1;
            }
        }
    }
    if failures > 0 {
        println!("frozen_pieces failures={failures}");
        std::process::exit(1);
    }
    println!("frozen_pieces failures=0");
}

fn report(
    original: &mut tenta_serving::model::ModelAdmissionBody,
    path: &Path,
    tokens: &[u32],
) -> Result<(), String> {
    if !AdmittedModel::admit(original, path) {
        return Err(original.refusal().map_or_else(
            || "the original admission did not complete".to_owned(),
            |cause| cause.to_string(),
        ));
    }
    let model = original.model().ok_or("the original model is absent")?;
    println!(
        "frozen_pieces file={} family={:?} vocabulary={} end_of_sequence={}",
        path.display(),
        model.recognised().family,
        model.vocabulary_size().map_err(|cause| cause.to_string())?,
        model.end_of_sequence()
    );

    // Which framings this file's own tokenizer accepts. A file that declares no end-of-sequence
    // framing refuses `as-model-declares`, and that refusal is the contract rather than a bug.
    for framing in PromptFraming::ALL {
        let answer = model
            .encoder_with(*framing)
            .and_then(|encoder| encoder.encode(&PromptText::markup("Ala ma kota")));
        match answer {
            Ok(encoded) => println!(
                "frozen_pieces file={} framing={} accepted=true tokens={}",
                path.display(),
                framing.as_str(),
                encoded.len()
            ),
            Err(refusal) => println!(
                "frozen_pieces file={} framing={} accepted=false refusal={refusal}",
                path.display(),
                framing.as_str()
            ),
        }
    }

    // And the half this round's change depends on: the frozen answer has to come out of step 21 as
    // the bytes its tokens spell, or the serving path cannot deliver that answer as text at all.
    // The tokens are pushed into **one** stream, in order, because that is what the flow does — a
    // per-token stream would hide exactly the case this file was wrong about.
    let mut stream = StreamingDetokenizer::new(Vec::new())
        .map_err(|refusal| format!("a detokenizer with no stop strings: {refusal}"))?;
    let mut delivered: Vec<u8> = Vec::new();
    let mut spelled: Vec<u8> = Vec::new();
    for token in tokens {
        let bytes = model
            .token_bytes(*token)
            .map_err(|refusal| format!("token {token}: {refusal}"))?;
        spelled.extend_from_slice(&bytes);
        let released = stream
            .push(*token, &TokenPiece::Bytes(bytes.clone()))
            .map_err(|refusal| format!("token {token}: {refusal}"))?;
        delivered.extend_from_slice(released.as_bytes());
        let visible = model
            .spells_nothing_visible(*token)
            .map_err(|refusal| format!("token {token}: {refusal}"))?;
        println!(
            "frozen_pieces file={} token={token} bytes={} hex={} released_hex={} held_hex={} \
             spells_nothing_visible={visible}",
            path.display(),
            bytes.len(),
            hex(&bytes),
            hex(released.as_bytes()),
            hex(stream.unfinished_bytes()),
        );
    }
    // What the tokens spell and what the client is handed are the same bytes, with nothing held
    // over. Compared as bytes: a `String` comparison would pass on a decoder that substituted
    // U+FFFD for something it lost.
    if delivered != spelled || !stream.unfinished_bytes().is_empty() {
        return Err(format!(
            "the answer's bytes did not survive step 21: spelled={} delivered={} held={}",
            hex(&spelled),
            hex(&delivered),
            hex(stream.unfinished_bytes())
        ));
    }
    println!(
        "frozen_pieces file={} answer_hex={} bytes_match=true",
        path.display(),
        hex(&delivered)
    );
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join("")
}
