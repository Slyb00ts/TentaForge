// =============================================================================
// File: tokenize-corpus.rs
// Description: Encodes every case of a frozen corpus and prints ids, for differential comparison.
// Example: cargo run -p tenta-tokenizer --example tokenize-corpus -- <model> bielik-11b <corpus-dir>
// =============================================================================

//! Prints one line per corpus case: the case name, then either `ok` and the token ids, or `refused`
//! and the refusal. The output is deliberately trivial to diff against another tokenizer's, because
//! the proof this crate needs is *the same id sequence*, and a proof that needs interpretation is
//! not one.

use std::path::PathBuf;
use tenta_model_formats::{FrozenModelProfile, GgufLimits};
use tenta_tokenizer::{EncodeOptions, Tokenizer, VocabularyLimits};

fn main() -> std::process::ExitCode {
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<tenta_tokenizer::TokenizerOpenInput>,
    > = None;
    let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let [model, profile, corpus] = arguments.as_slice() else {
            eprintln!("usage: tokenize-corpus <model.gguf> <profile> <corpus-directory>");
            eprintln!("profiles: bielik-11b, bielik-7b, qwen38-27b");
            std::process::exit(2);
        };
        let profile = match profile.as_str() {
            "bielik-11b" => FrozenModelProfile::BielikQ4Km,
            "bielik-7b" => FrozenModelProfile::Bielik7BQ4Km,
            "qwen38-27b" => FrozenModelProfile::Qwen3827BQ4Km,
            "olmoe-1b-7b" => FrozenModelProfile::Olmoe1b7bQ4Km,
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
        println!("# model {model}");
        println!("# algorithm {:?}", tokenizer.algorithm());
        println!(
            "# tokenizer.ggml.model {} tokenizer.ggml.pre {}",
            tokenizer.contract().model,
            tokenizer.contract().pre_tokenizer
        );
        println!("# vocabulary {}", tokenizer.token_count());
        println!(
            "# declared add_bos {:?} add_eos {:?}",
            tokenizer.declared_add_beginning(),
            tokenizer.declared_add_end()
        );

        let mut cases: Vec<PathBuf> = std::fs::read_dir(corpus)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "bin"))
            .collect();
        cases.sort();

        for case in cases {
            let name = case
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("<unnamed>")
                .to_owned();
            let bytes = std::fs::read(&case)?;
            // The reference tool adds no framing for these models, so this side adds none either; the
            // framing decision has its own tests rather than being folded into the id comparison.
            match tokenizer.encode(&bytes, EncodeOptions::without_framing()) {
                Ok(tokens) => {
                    let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
                    println!("{name} ok [{}]", ids.join(", "));
                }
                Err(refusal) => println!("{name} refused {refusal:?}"),
            }
        }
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
