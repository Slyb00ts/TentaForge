// =============================================================================
// File: real-vocabulary-conformance.rs
// Description: Runs the constraint engine over a frozen model's real vocabulary, and checks the
//              content/marker rule against the tokenizer's own decoder for every token id.
// Example: cargo run --release -p tenta-structured-output --example real-vocabulary-conformance -- <test models>/bench/bielik-7b-Q4_K_M.gguf bielik-7b
// =============================================================================

//! Three things this cannot be asked of a unit test, because `tenta_tokenizer::Tokenizer` is only
//! constructible from one of the frozen model files:
//!
//! 1. **The content rule against the model's own decoder.** For every id in the vocabulary, the
//!    piece is decoded twice — verbatim, and as the text a reader of the answer sees. The bytes
//!    differ exactly when the token is a marker, and `content_role` must say `Marker` exactly then.
//!    A disagreement here would mean this crate and the tokenizer had separate opinions about which
//!    tokens are text, which is the two-places-that-must-agree shape.
//! 2. **A constrained walk over a real vocabulary.** A JSON document is encoded by the real
//!    tokenizer and then walked through a JSON-mode constraint: every token the tokenizer produced
//!    must be in the mask the engine had already computed, and the recognizer must be accepting at
//!    the end.
//! 3. **A real marker, refused.** A control token that is not the end-of-sequence token is looked
//!    up in the file, and the engine is asked to admit it.

use std::io;
use tenta_model_formats::{FrozenModelProfile, GgufLimits};
use tenta_request_runtime::TokenId;
use tenta_structured_output::constraint::{GenerationState, TokenConstraint};
use tenta_structured_output::engine::ConstraintSpec;
use tenta_structured_output::vocabulary::{TokenContentRole, TokenVocabulary, content_role};
use tenta_structured_output::{ConstraintRefusal, GrammarLimits};
use tenta_tokenizer::{DecodeOptions, EncodeOptions, TokenKind, Tokenizer, VocabularyLimits};

const DOCUMENT: &str = "{\"name\":\"Ala\",\"count\":12,\"ok\":true}";

fn main() -> std::process::ExitCode {
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<tenta_tokenizer::TokenizerOpenInput>,
    > = None;
    let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let [model, profile] = arguments.as_slice() else {
            eprintln!("usage: real-vocabulary-conformance <model.gguf> <profile>");
            eprintln!("profiles: bielik-11b, bielik-7b, qwen38-27b");
            std::process::exit(2);
        };
        let profile = match profile.as_str() {
            "bielik-11b" => FrozenModelProfile::BielikQ4Km,
            "bielik-7b" => FrozenModelProfile::Bielik7BQ4Km,
            "qwen38-27b" => FrozenModelProfile::Qwen3827BQ4Km,
            other => return Err(format!("unknown profile {other}").into()),
        };
        original = Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(
            tenta_tokenizer::TokenizerConstruction::prepare(
                tenta_tokenizer::TokenizerOpenInput::prepare(model.into(), GgufLimits::default()),
                profile,
                tenta_tokenizer::TokenizerConstructionPurpose::Tokenizer {
                    vocabulary_limits: VocabularyLimits::default(),
                },
            ),
        ));
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
            original.as_mut()
        else {
            return Err("the original tokenizer body is absent".into());
        };
        if !Tokenizer::open_frozen(body) {
            return Err("the original tokenizer did not complete".into());
        }
        if !matches!(
            original,
            Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(
                _
            ))
        ) {
            return Err("the original tokenizer transition is absent".into());
        }
        match original.take() {
            Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) => {
                original = Some(body.into_ready())
            }
            reply => {
                original = reply;
                return Err("the original construction transition is absent".into());
            }
        }
        let Some(tenta_tokenizer::TokenizerConstructionOutcome::TokenizerReady(ready)) =
            original.as_ref()
        else {
            return Err("the original tokenizer did not become ready".into());
        };
        let tokenizer = ready
            .tokenizer()
            .ok_or("the original ready tokenizer is absent")?;
        let limits = GrammarLimits::strict();
        let size = TokenVocabulary::size(tokenizer, &limits)?;
        println!("# model {model}");
        println!("# algorithm {:?}", tokenizer.algorithm());
        println!("vocabulary {}", size.get());
        println!(
            "end_of_sequence {}",
            TokenVocabulary::end_of_sequence(tokenizer).get()
        );

        classification_sweep(tokenizer, size.get())?;
        constrained_walk(tokenizer, &limits)?;
        a_real_marker_is_refused(tokenizer, &limits)?;
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(cause) => {
            if let Some(tenta_tokenizer::TokenizerConstructionOutcome::Interrupted(body)) =
                &original
            {
                if let Some(raw) = body.source_refusal() {
                    eprintln!("{raw}");
                } else if let Some(raw) = body.refusal() {
                    eprintln!("{raw}");
                } else {
                    eprintln!("{cause}");
                }
            } else {
                eprintln!("{cause}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}

fn classification_sweep(
    tokenizer: &Tokenizer,
    tokens: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut per_kind = [0u64; 6];
    let mut markers = 0u64;
    let mut disagreements = 0u64;
    for token in 0..tokens {
        let kind = tokenizer.vocabulary().kind(token)?;
        per_kind[kind_index(kind)] += 1;
        let verbatim = tokenizer.decode(&[token], DecodeOptions::verbatim())?;
        let as_reader = tokenizer.decode(&[token], DecodeOptions::as_reader_text(false))?;
        let rendering_dependent = verbatim != as_reader;
        let classified_marker = match content_role(kind) {
            TokenContentRole::Marker(_) => true,
            TokenContentRole::Content => false,
        };
        if classified_marker {
            markers += 1;
        }
        if rendering_dependent != classified_marker {
            disagreements += 1;
            if disagreements <= 8 {
                println!(
                    "DISAGREEMENT token {token} kind {kind:?} verbatim {verbatim:?} as_reader {as_reader:?}"
                );
            }
            continue;
        }
        // And what the constraint engine is handed for a content token is what the model decodes it
        // to, byte for byte — there is no second spelling of a piece on this path.
        match TokenVocabulary::token_bytes(tokenizer, TokenId::new(token)) {
            Ok(bytes) => {
                if classified_marker || bytes != verbatim {
                    disagreements += 1;
                    println!("PIECE-MISMATCH token {token} kind {kind:?}");
                }
            }
            Err(ConstraintRefusal::TokenSpellsNoContent { .. }) => {
                if !classified_marker {
                    disagreements += 1;
                    println!("REFUSED-CONTENT token {token} kind {kind:?}");
                }
            }
            Err(other) => {
                disagreements += 1;
                println!("UNREADABLE token {token} kind {kind:?}: {other}");
            }
        }
    }
    println!(
        "kinds normal {} unknown {} control {} user_defined {} unused {} byte {}",
        per_kind[0], per_kind[1], per_kind[2], per_kind[3], per_kind[4], per_kind[5]
    );
    // The two kinds that are content without being ordinary text. What they spell decides nothing —
    // they are content because their bytes do not move when the rendering does — but a reader of the
    // evidence should be able to see what a constraint may therefore admit.
    for (kind, label) in [
        (TokenKind::UserDefined, "user_defined"),
        (TokenKind::Unused, "unused"),
    ] {
        let mut shown = 0;
        for token in 0..tokens {
            if tokenizer.vocabulary().kind(token)? != kind {
                continue;
            }
            let spelling = tokenizer.vocabulary().token_spelling(token)?;
            println!(
                "{label}_example {token} {}",
                String::from_utf8_lossy(spelling)
            );
            shown += 1;
            if shown == 4 {
                break;
            }
        }
    }
    println!("markers {markers}");
    println!("classification_disagreements {disagreements}");
    Ok(())
}

const fn kind_index(kind: TokenKind) -> usize {
    match kind {
        TokenKind::Normal => 0,
        TokenKind::Unknown => 1,
        TokenKind::Control => 2,
        TokenKind::UserDefined => 3,
        TokenKind::Unused => 4,
        TokenKind::Byte => 5,
    }
}

/// A JSON document the real tokenizer produced, walked through a JSON-mode constraint.
fn constrained_walk(
    tokenizer: &Tokenizer,
    limits: &GrammarLimits,
) -> Result<(), Box<dyn std::error::Error>> {
    let tokens = tokenizer.encode(DOCUMENT.as_bytes(), EncodeOptions::without_framing())?;
    let mut constraint = ConstraintSpec::JsonMode.compile(Box::new(tokenizer.clone()), *limits)?;
    let size = TokenVocabulary::size(tokenizer, limits)?;
    let mut state = GenerationState::start(size);
    let mut allowed_at_start = 0u32;
    for (step, token) in tokens.iter().enumerate() {
        let mask = constraint.allowed_tokens(&state)?;
        if step == 0 {
            allowed_at_start = mask.allowed_count();
            if mask.is_allowed(TokenVocabulary::end_of_sequence(tokenizer))? {
                println!("END-ALLOWED-ON-EMPTY-DOCUMENT");
            }
        }
        let id = TokenId::new(*token);
        if !mask.is_allowed(id)? {
            println!("NOT-IN-MASK step {step} token {token}");
            return Err("the engine masked out a token of a valid JSON document".into());
        }
        constraint.update(id)?;
        state.commit(id, limits)?;
    }
    let accepting = constraint.is_accepting();
    let final_mask = constraint.allowed_tokens(&state)?;
    let end_allowed = final_mask.is_allowed(TokenVocabulary::end_of_sequence(tokenizer))?;
    // Two decodings, because the two answer different questions. Verbatim is the byte stream the
    // constraint was a statement about — every byte the tokens spell, including the leading space a
    // SentencePiece model writes into the first piece. Reader text is what a client is shown, and it
    // may drop that one leading space; that is the only difference between the two here, and it is a
    // property of the first piece rather than of any token's spelling.
    let verbatim = tokenizer.decode(&tokens, DecodeOptions::verbatim())?;
    let as_reader = tokenizer.decode(&tokens, DecodeOptions::as_reader_text(true))?;
    println!("document_tokens {}", tokens.len());
    println!("allowed_at_start {allowed_at_start}");
    println!("accepting_at_end {accepting}");
    println!("end_allowed_at_end {end_allowed}");
    println!(
        "verbatim_is_the_document {}",
        verbatim == DOCUMENT.as_bytes()
    );
    println!(
        "reader_text_is_the_document {}",
        as_reader == DOCUMENT.as_bytes()
    );
    println!("verbatim {}", String::from_utf8_lossy(&verbatim));
    Ok(())
}

/// A control token out of the file itself, offered to a constraint.
fn a_real_marker_is_refused(
    tokenizer: &Tokenizer,
    limits: &GrammarLimits,
) -> Result<(), Box<dyn std::error::Error>> {
    let end = TokenVocabulary::end_of_sequence(tokenizer).get();
    let mut marker = None;
    for token in 0..tokenizer.token_count() {
        if token == end {
            continue;
        }
        if matches!(tokenizer.vocabulary().kind(token)?, TokenKind::Control) {
            marker = Some(token);
            break;
        }
    }
    let Some(marker) = marker else {
        return Err(
            io::Error::other("the model declares no control token but the end token").into(),
        );
    };
    let spelling = tokenizer.vocabulary().token_spelling(marker)?.to_vec();
    println!(
        "marker {marker} spelled {}",
        String::from_utf8_lossy(&spelling)
    );
    match TokenVocabulary::token_bytes(tokenizer, TokenId::new(marker)) {
        Err(ConstraintRefusal::TokenSpellsNoContent { what, .. }) => {
            println!("marker_token_bytes refused: {what}");
        }
        other => {
            println!("MARKER-NOT-REFUSED {other:?}");
            return Err("a control token was offered as content".into());
        }
    }

    // A regex that would happily accept the marker's spelling as text, to show the mask leaves the
    // token out because of what it is rather than because of what it spells.
    let mut constraint = ConstraintSpec::Regex {
        pattern: ".*".to_owned(),
    }
    .compile(Box::new(tokenizer.clone()), *limits)?;
    let size = TokenVocabulary::size(tokenizer, limits)?;
    let state = GenerationState::start(size);
    let mask = constraint.allowed_tokens(&state)?;
    println!(
        "marker_in_dot_star_mask {}",
        mask.is_allowed(TokenId::new(marker))?
    );
    let refusal = constraint
        .update(TokenId::new(marker))
        .expect_err("a marker must not be committable");
    println!("marker_commit_refused {refusal}");
    // And the tokenizer still decodes it, which is the point: it is a token the model emits, it is
    // just not one a constrained region may produce.
    let decoded = tokenizer.decode(&[marker], DecodeOptions::verbatim())?;
    println!("marker_decodes_to {}", String::from_utf8_lossy(&decoded));
    Ok(())
}
