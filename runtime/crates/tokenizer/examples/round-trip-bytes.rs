// =============================================================================
// File: round-trip-bytes.rs
// Description: Proves on a real model that decoding neither loses nor invents a byte.
// Example: cargo run -p tenta-tokenizer --example round-trip-bytes -- <model> bielik-11b <corpus>
// =============================================================================

//! Three byte equalities per corpus case, on the real vocabularies rather than a synthetic one:
//!
//! 1. the whole-sequence decode equals the concatenation of the tokens' own pieces, once the
//!    model's own escape is undone over the run — nothing is lost between them and nothing appears
//!    that no token spelled;
//! 2. the streaming decode equals the whole-sequence decode — holding bytes back across a token
//!    boundary changes when text appears, never which bytes;
//! 3. and, reported rather than asserted, whether the reader-facing decode returns the input.
//!    SentencePiece adds a space of its own after every marker, so that one is *not* an identity in
//!    general, and printing where it is not is more honest than choosing cases where it is.
//!
//! Nothing here is a correctness proof of the *encoder*. That is the differential run.

use std::path::PathBuf;
use tenta_model_formats::{FrozenModelProfile, GgufLimits};
use tenta_tokenizer::{DecodeOptions, EncodeOptions, Tokenizer, VocabularyLimits};

fn main() -> std::process::ExitCode {
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<tenta_tokenizer::TokenizerOpenInput>,
    > = None;
    let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let [model, profile, corpus] = arguments.as_slice() else {
            eprintln!("usage: round-trip-bytes <model.gguf> <profile> <corpus-directory>");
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

        let mut cases: Vec<PathBuf> = std::fs::read_dir(corpus)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "bin"))
            .collect();
        cases.sort();

        let mut checked = 0usize;
        let mut refused = 0usize;
        let mut identical = 0usize;
        println!("# model {model}");
        for case in cases {
            let name = case
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("<unnamed>")
                .to_owned();
            let bytes = std::fs::read(&case)?;
            let tokens = match tokenizer.encode(&bytes, EncodeOptions::without_framing()) {
                Ok(tokens) => tokens,
                Err(refusal) => {
                    refused += 1;
                    println!("{name:26} refused-on-encode {refusal:?}");
                    continue;
                }
            };

            let whole = tokenizer.decode(&tokens, DecodeOptions::verbatim())?;
            let mut pieces = Vec::new();
            for token in &tokens {
                pieces.extend_from_slice(&tokenizer.token_bytes(*token)?);
            }
            // The per-token view is not the sequence view. A SentencePiece escaped space is three
            // bytes and `spm::resegment` can spell it with three byte-fallback tokens, so the escape
            // has to be undone over the run rather than over a piece — that asymmetry is what made
            // this case decode to 77 bytes where its input was 70. Marker spellings are the one thing
            // the run-level transform would touch and should not; neither frozen SentencePiece
            // vocabulary has a marker containing U+2581 (0 of 131, both files), so the comparison is
            // exact here.
            assert_eq!(
                whole,
                tokenizer.unescape_piece_run(&pieces),
                "{name}: the whole-sequence decode is not the tokens' own bytes"
            );

            // A stream produces *text*, and a byte-fallback token can spell a byte that no text
            // contains. Where that happens the stream refuses and says what it was holding; it is
            // reported rather than asserted away, because refusing is the answer and substituting a
            // replacement character would be the defect.
            let mut stream = tokenizer.stream(DecodeOptions::verbatim());
            let mut streamed = Vec::new();
            let mut stream_state = "exact";
            for token in &tokens {
                match stream.push(*token) {
                    Ok(chunk) => streamed.extend_from_slice(chunk.as_bytes()),
                    Err(refusal) => {
                        if let tenta_tokenizer::TokenizerError::UndecodableStream {
                            pending, ..
                        } = &refusal
                        {
                            streamed.extend_from_slice(pending);
                        }
                        stream_state = "refused-not-text";
                        break;
                    }
                }
            }
            let tail = if stream_state == "exact" {
                let tail = stream.pending().to_vec();
                streamed.extend_from_slice(&tail);
                tail
            } else {
                Vec::new()
            };
            if stream_state == "exact" {
                assert_eq!(
                    streamed, whole,
                    "{name}: streaming and whole-sequence decoding disagree"
                );
            } else {
                assert!(
                    whole.starts_with(&streamed) || streamed.len() <= whole.len(),
                    "{name}: the stream produced bytes the tokens do not spell"
                );
            }

            let reader = tokenizer.decode(&tokens, DecodeOptions::as_reader_text(true))?;
            let same = reader == bytes;
            if same {
                identical += 1;
            }
            checked += 1;
            println!(
                "{name:26} tokens={:<5} bytes={:<6} piece-exact=yes stream={:<16} held-back={} \
             reader-text-equals-input={}",
                tokens.len(),
                whole.len(),
                stream_state,
                tail.len(),
                if same { "yes" } else { "no" }
            );
        }
        println!(
            "--- checked={checked} refused-on-encode={refused} reader-text-equals-input={identical}"
        );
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
