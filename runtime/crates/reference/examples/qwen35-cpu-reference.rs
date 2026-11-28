// =============================================================================
// File: qwen35-cpu-reference.rs
// Description: Runs a whole Qwen3.5 hybrid (0.8B, 4B) on the CPU, all activations in f64, over the
//              synthetic prompt `tenta run --prompt N` sends, and prints the greedy tokens with each
//              step's margin — or, teacher-forced along a record, each step's top two and the
//              record's own logit, which is how the second-engine rule's near ties are decided.
// Example: cargo run --release -p tenta-reference --example qwen35-cpu-reference -- --model <test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf --prompt 512 --predict 4 --source-commit "$(git rev-parse HEAD)"
// =============================================================================

//! The first line names exactly what produced the output: the model file, its length and SHA-256,
//! the source commit (`--source-commit`, recorded verbatim) and the shape read from the file.
//!
//! - `--prompt N`: the prompt is `1 + (i mod 4096)` for `i < N`, the synthetic prompt of
//!   `tenta run --prompt N` and of the Metal `dense-first-token` example; `--tokens a,b,…` names
//!   one instead.
//! - `--predict K`: greedy continuations after the first token.
//! - `--follow a,b,…`: teacher forcing along a record, its first token included — step `j` is
//!   compared with the record's token `j` (this reference's top two and the record token's logit)
//!   and the next step is fed the record's token `j` rather than this reference's own choice
//!   (PLAYBOOK-MODEL §7).
//! - `--show a,b,…`: every step also prints these tokens' logits.

use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::time::Instant;

use tenta_quant::{BlockDecodeBudget, NumericRegistry, RegisteredSemanticRef, standard_alias};
use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::qwen35::{Qwen35Model, Qwen35Numeric, Qwen35Shape};

struct Arguments {
    model: String,
    tokens: Vec<u32>,
    predict: usize,
    follow: Vec<u32>,
    /// Tokens whose logits every step prints beside its top two.
    show: Vec<u32>,
    source_commit: String,
}

fn ids(field: &str) -> io::Result<Vec<u32>> {
    field
        .split(',')
        .map(|part| part.trim().parse::<u32>().map_err(io::Error::other))
        .collect()
}

fn parse() -> io::Result<Arguments> {
    let mut arguments = Arguments {
        model: String::new(),
        tokens: Vec::new(),
        predict: 4,
        follow: Vec::new(),
        show: Vec::new(),
        source_commit: String::new(),
    };
    let mut rest = std::env::args().skip(1);
    while let Some(flag) = rest.next() {
        let value = rest
            .next()
            .ok_or_else(|| io::Error::other(format!("`{flag}` needs a value")))?;
        match flag.as_str() {
            "--model" => arguments.model = value,
            "--prompt" => {
                let count: u32 = value.parse().map_err(io::Error::other)?;
                arguments.tokens = (0..count).map(|index| 1 + index % 4_096).collect();
            }
            "--tokens" => arguments.tokens = ids(&value)?,
            "--predict" => arguments.predict = value.parse().map_err(io::Error::other)?,
            "--follow" => arguments.follow = ids(&value)?,
            "--show" => arguments.show = ids(&value)?,
            "--source-commit" => arguments.source_commit = value,
            // A diagnostic (TF-P02-095): MXFP4 inputs rounded to half precision first, as the
            // AMD engine hands them to its products.
            "--half-quantized-inputs" => {
                tenta_reference::mxfp4::set_half_precision_inputs(value == "on")
            }
            other => return Err(io::Error::other(format!("unknown argument `{other}`"))),
        }
    }
    if arguments.model.is_empty() || arguments.tokens.is_empty() {
        return Err(io::Error::other(
            "usage: qwen35-cpu-reference --model <gguf> (--prompt N | --tokens a,b,…) \
             [--predict K] [--follow a,b,…] [--source-commit <hash>]",
        ));
    }
    Ok(arguments)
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

/// The two largest logits of a row, with their tokens.
fn top_two(row: &[f32]) -> ((usize, f32), (usize, f32)) {
    let mut best = ((0, f32::NEG_INFINITY), (0, f32::NEG_INFINITY));
    for (token, logit) in row.iter().copied().enumerate() {
        if logit > best.0.1 {
            best.1 = best.0;
            best.0 = (token, logit);
        } else if logit > best.1.1 {
            best.1 = (token, logit);
        }
    }
    best
}

fn main() -> io::Result<()> {
    let arguments = parse()?;
    let started = Instant::now();
    let model_sha256 = file_sha256(&arguments.model)?;
    let file = ReferenceGguf::open(&arguments.model).map_err(io::Error::other)?;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let (q4_k, q5_k, q6_k, q8_0) = (
        reference("gguf-q4-k").map_err(io::Error::other)?,
        reference("gguf-q5-k").map_err(io::Error::other)?,
        reference("gguf-q6-k").map_err(io::Error::other)?,
        reference("gguf-q8-0").map_err(io::Error::other)?,
    );
    let shape = Qwen35Shape::read(&file).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(shape.load_budget(file.file_len()));
    let numeric = Qwen35Numeric {
        registry: &registry,
        q4_k: &q4_k,
        q5_k: &q5_k,
        q6_k: &q6_k,
        q8_0: &q8_0,
    };
    let model = Qwen35Model::load(&file, &numeric, &mut budget).map_err(io::Error::other)?;
    println!(
        "qwen35_reference model={} file_len={} model_sha256={model_sha256} source_commit={} \
         layers={} hidden={} heads={}/{} head_dim={} rotary={} recurrence={}x{}/{} state={} \
         conv={} interval={} vocabulary={} tied_head={} load_s={:.1} (activations f64)",
        arguments.model,
        file.file_len(),
        arguments.source_commit,
        shape.layers,
        shape.hidden,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.rotary_dim,
        shape.key_heads,
        shape.value_heads,
        shape.key_heads,
        shape.state,
        shape.conv_kernel,
        shape.full_attention_interval,
        shape.vocabulary,
        !shape.separate_head,
        started.elapsed().as_secs_f64()
    );
    let mut session = model.session();
    let prompt_started = Instant::now();
    let mut row = session
        .feed(&model, &arguments.tokens)
        .map_err(io::Error::other)?;
    let prompt_seconds = prompt_started.elapsed().as_secs_f64();
    let mut produced = Vec::new();
    for step in 0..=arguments.predict {
        let ((top, top_logit), (second, second_logit)) = top_two(&row);
        produced.push(top);
        if !arguments.show.is_empty() {
            let shown: Vec<String> = arguments
                .show
                .iter()
                .map(|id| {
                    format!(
                        "{id}:{:.6}",
                        row.get(*id as usize).copied().unwrap_or(f32::NAN)
                    )
                })
                .collect();
            println!("qwen35_reference step={step} shown={}", shown.join(","));
        }
        match arguments.follow.get(step) {
            Some(record) => {
                let record_logit = row.get(*record as usize).copied().unwrap_or(f32::NAN);
                println!(
                    "qwen35_reference step={step} position={} top={top} logit={top_logit:.6} \
                     runner_up={second} logit={second_logit:.6} record={record} \
                     record_logit={record_logit:.6} gap_to_top={:.6} agrees={}",
                    session.position(),
                    top_logit - record_logit,
                    top == *record as usize
                );
            }
            None => println!(
                "qwen35_reference step={step} position={} top={top} logit={top_logit:.6} \
                 runner_up={second} logit={second_logit:.6} margin={:.6}",
                session.position(),
                top_logit - second_logit
            ),
        }
        if step == arguments.predict {
            break;
        }
        // Teacher forcing feeds the record's token; the free run feeds its own.
        let fed = arguments
            .follow
            .get(step)
            .copied()
            .unwrap_or(u32::try_from(top).map_err(io::Error::other)?);
        row = session.feed(&model, &[fed]).map_err(io::Error::other)?;
    }
    let (first, rest) = produced
        .split_first()
        .ok_or_else(|| io::Error::other("no token"))?;
    println!(
        "qwen35_reference next_token={first} produced={rest:?} prompt_tokens={} prompt_s={prompt_seconds:.1} \
         total_s={:.1}",
        arguments.tokens.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
