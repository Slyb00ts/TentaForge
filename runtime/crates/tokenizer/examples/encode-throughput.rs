// =============================================================================
// File: encode-throughput.rs
// Description: Encoding throughput under the ADR-0003 collection and reduction rules.
// Example: cargo run --release -p tenta-tokenizer --example encode-throughput -- <model> bielik-11b
// =============================================================================

//! `ADR-0004` puts step five on the measured path, so tokenization time lands in time-to-first-token
//! and cannot be measured separately and added on. This is the number, taken under the rules
//! `ADR-0003` writes down for one: a declared warm-up whose result is thrown away before it is run,
//! ten counted trials, **none discarded after the fact**, the arithmetic mean, the sample deviation
//! with `n - 1`, the 95% Student interval at nine degrees of freedom, and the coefficient of
//! variation. A run whose trials do not all produce the same token sequence is not a result.
//!
//! It is a CPU measurement of one crate. It is not a gate number and is not comparable with `bench`.

use std::time::Instant;
use tenta_model_formats::{FrozenModelProfile, GgufLimits};
use tenta_tokenizer::{EncodeOptions, Tokenizer, VocabularyLimits};

/// Trials that count, per `ADR-0003`.
const TRIALS: usize = 10;
/// Trials run first and thrown away, declared before the run rather than chosen after it.
const WARM_UPS: usize = 1;
/// Student's `t` at 95% for `TRIALS - 1` degrees of freedom.
const STUDENT_T: f64 = 2.262;

fn main() -> std::process::ExitCode {
    let mut original: Option<
        tenta_tokenizer::TokenizerConstructionOutcome<tenta_tokenizer::TokenizerOpenInput>,
    > = None;
    let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
        let arguments: Vec<String> = std::env::args().skip(1).collect();
        let [model, profile, corpus] = arguments.as_slice() else {
            eprintln!("usage: encode-throughput <model.gguf> <profile> <corpus-directory>");
            std::process::exit(2);
        };
        let profile = match profile.as_str() {
            "bielik-11b" => FrozenModelProfile::BielikQ4Km,
            "bielik-7b" => FrozenModelProfile::Bielik7BQ4Km,
            "qwen38-27b" => FrozenModelProfile::Qwen3827BQ4Km,
            "qwen38-27b-mxfp4" => FrozenModelProfile::Qwen3827BMxfp4,
            other => return Err(format!("unknown profile {other}").into()),
        };

        let load = Instant::now();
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
        let load = load.elapsed();

        // The workload is the corpus's own text, repeated to a size where one trial is milliseconds
        // rather than microseconds. Only cases this model can encode are included: the invalid-UTF-8
        // case is a refusal for the byte-level algorithm and a refusal has no throughput.
        let mut cases: Vec<std::path::PathBuf> = std::fs::read_dir(corpus)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "bin"))
            .collect();
        cases.sort();
        let mut unit = Vec::new();
        for case in &cases {
            let bytes = std::fs::read(case)?;
            if tokenizer
                .encode(&bytes, EncodeOptions::without_framing())
                .is_ok()
            {
                unit.extend_from_slice(&bytes);
                unit.push(b'\n');
            }
        }
        let repeats = (1_048_576 / unit.len().max(1)).max(1);
        let mut workload = Vec::with_capacity(unit.len() * repeats);
        for _ in 0..repeats {
            workload.extend_from_slice(&unit);
        }
        let characters = String::from_utf8_lossy(&workload).chars().count();

        for _ in 0..WARM_UPS {
            tokenizer.encode(&workload, EncodeOptions::without_framing())?;
        }

        let mut durations = Vec::with_capacity(TRIALS);
        let mut answer: Option<Vec<u32>> = None;
        for trial in 0..TRIALS {
            let started = Instant::now();
            let tokens = tokenizer.encode(&workload, EncodeOptions::without_framing())?;
            durations.push(started.elapsed().as_secs_f64());
            match &answer {
                None => answer = Some(tokens),
                Some(first) => {
                    if *first != tokens {
                        return Err(format!(
                            "trial {trial} produced a different token sequence; \
                         a cell whose trials disagree is not a result"
                        )
                        .into());
                    }
                }
            }
        }
        let tokens = answer.map(|tokens| tokens.len()).unwrap_or(0);

        let mean = durations.iter().sum::<f64>() / TRIALS as f64;
        let variance = durations
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / (TRIALS as f64 - 1.0);
        let deviation = variance.sqrt();
        let interval = STUDENT_T * deviation / (TRIALS as f64).sqrt();
        let coefficient = deviation / mean;

        println!("model {model}");
        println!("algorithm {:?}", tokenizer.algorithm());
        println!("load_seconds {:.3}", load.as_secs_f64());
        println!(
            "workload_bytes {} characters {characters} tokens {tokens}",
            workload.len()
        );
        println!("trials {TRIALS} warm_ups {WARM_UPS} discarded 0");
        let per_trial: Vec<String> = durations
            .iter()
            .map(|value| format!("{:.4}", value * 1000.0))
            .collect();
        println!("trial_milliseconds [{}]", per_trial.join(", "));
        println!(
            "mean_milliseconds {:.4} sd_milliseconds {:.4} ci95_milliseconds {:.4} cv_percent {:.3}",
            mean * 1000.0,
            deviation * 1000.0,
            interval * 1000.0,
            coefficient * 100.0
        );
        println!(
            "megabytes_per_second {:.2} characters_per_second {:.3e} tokens_per_second {:.3e}",
            workload.len() as f64 / mean / 1_048_576.0,
            characters as f64 / mean,
            tokens as f64 / mean
        );
        println!(
            "cv_within_three_percent {}",
            if coefficient <= 0.03 { "yes" } else { "no" }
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
