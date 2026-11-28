// =============================================================================
// File: frozen-token-list.rs
// Description: Encodes every line of an evaluation set's text list and prints ids in the frozen token list's own format, so the two are compared with diff.
// Example: cargo run -p tenta-tokenizer --example frozen-token-list -- <model.gguf> jina-v5-small evidence/TF-P02-079/eval-set-v1-texts.tsv
// =============================================================================

//! The text list is `<label>\t<text>` per line, with `\\`, `\n` and `\t` escaped. Each text is
//! encoded with markers parsed and no framing added — what the serving encoder does for an encoder
//! request — and printed as `<label> <ids>`, with the `select` lines as `select <word> <id>`. A
//! frozen token list taken from another tokenizer diffs against this output line for line.

use tenta_model_formats::{FrozenModelProfile, GgufLimits};
use tenta_tokenizer::{EncodeOptions, Tokenizer, VocabularyLimits};

fn unescape(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut characters = text.chars();
    while let Some(character) = characters.next() {
        if character != '\\' {
            output.push(character);
            continue;
        }
        match characters.next() {
            Some('n') => output.push('\n'),
            Some('t') => output.push('\t'),
            Some(other) => output.push(other),
            None => output.push('\\'),
        }
    }
    output
}

fn main() -> std::process::ExitCode {
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<tenta_tokenizer::TokenizerOpenInput>,
    > = None;
    let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let [model, profile, texts] = arguments.as_slice() else {
            eprintln!("usage: frozen-token-list <model.gguf> <profile> <texts.tsv>");
            eprintln!("profiles: jina-v5-small, qwen3-reranker-06b");
            std::process::exit(2);
        };
        let profile = match profile.as_str() {
            "jina-v5-small" => FrozenModelProfile::JinaV5SmallQ5Km,
            "qwen3-reranker-06b" => FrozenModelProfile::Qwen3Reranker06BQ5Km,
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
        for line in std::fs::read_to_string(texts)?.lines() {
            let (label, text) = line
                .split_once('\t')
                .ok_or_else(|| format!("a line without a tab: {line}"))?;
            let tokens =
                tokenizer.encode(unescape(text).as_bytes(), EncodeOptions::without_framing())?;
            let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
            if let Some(word) = label.strip_prefix("select ") {
                println!("select {word} {}", ids.join(","));
            } else {
                println!("{label} {}", ids.join(","));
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
