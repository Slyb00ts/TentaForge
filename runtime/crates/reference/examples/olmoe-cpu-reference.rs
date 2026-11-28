// =============================================================================
// File: olmoe-cpu-reference.rs
// Description: Runs the OLMoE CPU oracle (`f32`, ADR-0066) over frozen prompts and the continuations two engines answered, teacher-forced, and prints at every step the oracle's argmax, its top-2 logit gap and how far below the top the path's own token is.
// Example: cargo run --release -p tenta-reference --example olmoe-cpu-reference -- --model <test models>/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf --paths paths.txt --workers 16 --source-commit "$(git rev-parse HEAD)"
// =============================================================================

//! The path list is one line per continuation: `path <key> <name> <prompt ids> <continuation ids>`,
//! ids comma-separated. The paths of one key must name the same prompt. Tokens are an input here:
//! the oracle is the forward pass, and which engine produced a continuation is only its name.
//!
//! For each key the prompt is fed once; each path continues a clone of that session, its whole
//! continuation in one call, so the logits at step `i` are the oracle's answer to the prompt and the
//! path's first `i` tokens. One line per step:
//!
//! `step <key> <name> <i> token=<path id> argmax=<oracle id> gap=<top1 - top2> below=<top1 - logit(token)>`
//!
//! `below` is zero exactly where the path's token is the oracle's own pick. The first line is a
//! header naming the model file, its length and SHA-256, the source commit (`--source-commit`,
//! verbatim) and the worker count, so a frozen output names its own input and producer.

use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::num::NonZeroUsize;
use std::time::Instant;

use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::olmoe::OlmoeModel;

struct Arguments {
    model: String,
    paths: String,
    workers: NonZeroUsize,
    source_commit: String,
}

fn parse() -> Result<Arguments, String> {
    let (mut model, mut paths, mut workers, mut source_commit) = (None, None, None, None);
    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| format!("`{flag}` needs a value"))?;
        match flag.as_str() {
            "--model" => model = Some(value),
            "--paths" => paths = Some(value),
            "--workers" => {
                workers = Some(
                    value
                        .parse::<NonZeroUsize>()
                        .map_err(|error| format!("--workers: {error}"))?,
                );
            }
            "--source-commit" => source_commit = Some(value),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(Arguments {
        model: model.ok_or("`--model` is required")?,
        paths: paths.ok_or("`--paths` is required")?,
        workers: workers.ok_or("`--workers` is required")?,
        source_commit: source_commit.ok_or("`--source-commit` is required")?,
    })
}

/// The SHA-256 of the whole file, read in bounded chunks.
fn file_sha256(path: &str) -> io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0_u8; 1 << 20];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hasher.update(chunk.get(..read).unwrap_or_default());
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn ids(field: &str) -> io::Result<Vec<u32>> {
    field
        .split(',')
        .map(|part| part.parse::<u32>().map_err(io::Error::other))
        .collect()
}

/// `(argmax, top1 - top2, top1 - logits[token])`; the lowest index wins a tie, as every engine picks.
fn judge(logits: &[f32], token: u32) -> (usize, f32, f32) {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    let second = logits
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != best)
        .map(|(_, value)| *value)
        .fold(f32::NEG_INFINITY, f32::max);
    let own = logits
        .get(token as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    (best, logits[best] - second, logits[best] - own)
}

/// One key's prompt and its named continuations, in file order.
struct Key {
    key: String,
    prompt: Vec<u32>,
    paths: Vec<(String, Vec<u32>)>,
}

fn main() -> io::Result<()> {
    let arguments = parse().map_err(io::Error::other)?;
    let text = std::fs::read_to_string(&arguments.paths)?;
    let mut keys: Vec<Key> = Vec::new();
    for line in text.lines().filter(|line| !line.is_empty()) {
        let fields: Vec<&str> = line.split(' ').collect();
        let ["path", key, name, prompt, continuation] = fields.as_slice() else {
            return Err(io::Error::other(format!("unreadable line `{line}`")));
        };
        let (prompt, continuation) = (ids(prompt)?, ids(continuation)?);
        match keys.iter_mut().find(|known| known.key == *key) {
            Some(known) if known.prompt != prompt => {
                return Err(io::Error::other(format!(
                    "{key}: two paths name two prompts"
                )));
            }
            Some(known) => known.paths.push(((*name).to_owned(), continuation)),
            None => keys.push(Key {
                key: (*key).to_owned(),
                prompt,
                paths: vec![((*name).to_owned(), continuation)],
            }),
        }
    }
    let model_sha256 = file_sha256(&arguments.model)?;
    let file_len = std::fs::metadata(&arguments.model)?.len();
    let started = Instant::now();
    let reference = ReferenceGguf::open(&arguments.model).map_err(io::Error::other)?;
    let model = OlmoeModel::load(&reference, arguments.workers).map_err(io::Error::other)?;
    println!(
        "olmoe_reference model={} file_len={file_len} model_sha256={model_sha256} source_commit={} \
         workers={} load_s={:.1}",
        arguments.model,
        arguments.source_commit,
        arguments.workers,
        started.elapsed().as_secs_f64()
    );
    for key in &keys {
        let began = Instant::now();
        let mut session = model.session();
        let first = session
            .feed(&model, &key.prompt)
            .map_err(io::Error::other)?;
        for (name, continuation) in &key.paths {
            let Some(last) = continuation.len().checked_sub(1) else {
                continue;
            };
            // step 0 answers the prompt; step i the prompt and the path's first i tokens
            let mut answers = vec![first.clone()];
            if last > 0 {
                let rows: Vec<usize> = (0..last).collect();
                let mut fork = session.clone();
                answers.extend(
                    fork.feed_rows(&model, &continuation[..last], &rows)
                        .map_err(io::Error::other)?,
                );
            }
            for (step, (logits, token)) in answers.iter().zip(continuation).enumerate() {
                let (argmax, gap, below) = judge(logits, *token);
                println!(
                    "step {} {name} {step} token={token} argmax={argmax} gap={gap:.4} below={below:.4}",
                    key.key
                );
            }
        }
        println!(
            "done {} prompt={} seconds={:.1}",
            key.key,
            key.prompt.len(),
            began.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
