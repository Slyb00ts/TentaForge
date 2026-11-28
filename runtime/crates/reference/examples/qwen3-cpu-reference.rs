// =============================================================================
// File: qwen3-cpu-reference.rs
// Description: Runs a whole Qwen3 model on the CPU over a frozen token list and prints, per input, the last position's final hidden state (as f32 bits) or its yes/no logits, with no device involved.
// Example: cargo run --release -p tenta-reference --example qwen3-cpu-reference -- --model <test models>/bench/Qwen3-Reranker-0.6B-q5_k_m.gguf --tokens evidence/TF-P02-079/eval-set-v1-tokens.txt --kind rerank --source-commit "$(git rev-parse HEAD)"
// =============================================================================

//! The token list is the evaluation set's frozen tokenization (`eval-set-v1-tokens.txt`): one line
//! per input, `embed <index> <ids>` or `rerank <case> <document> <ids>`, and two `select` lines that
//! name the `yes` and `no` ids. Tokens are an input here, not something this program derives: the
//! reference is the forward pass, and the tokenizer is checked against the same list separately.
//!
//! The first line is a header naming exactly what produced the output: the model file, its length
//! and SHA-256, the source commit the program was built from (`--source-commit`, recorded
//! verbatim) and the shape read from the model. A frozen output therefore identifies its own
//! input and producer without a document beside it.
//!
//! Then one line per input of the asked kind:
//!
//! - `embed <index> tokens=<n> hidden=<1024 f32 bit patterns, hex, comma-separated>`
//! - `rerank <case> <document> tokens=<n> yes=<logit> no=<logit> margin=<yes-no> score=<σ(margin)>
//!   argmax=<id>`

use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::time::Instant;

use tenta_quant::{BlockDecodeBudget, NumericRegistry, RegisteredSemanticRef, standard_alias};
use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::qwen3::{Qwen3Model, Qwen3Numeric, yes_no_score};

struct Arguments {
    model: String,
    tokens: String,
    kind: String,
    source_commit: String,
}

fn parse() -> Result<Arguments, String> {
    let mut model = None;
    let mut tokens = None;
    let mut kind = None;
    let mut source_commit = None;
    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| format!("`{flag}` needs a value"))?;
        match flag.as_str() {
            "--model" => model = Some(value),
            "--tokens" => tokens = Some(value),
            "--kind" => kind = Some(value),
            "--source-commit" => source_commit = Some(value),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    let kind = kind.ok_or("`--kind` is required")?;
    if kind != "embed" && kind != "rerank" {
        return Err(format!("`--kind` is `embed` or `rerank`, not `{kind}`"));
    }
    Ok(Arguments {
        model: model.ok_or("`--model` is required")?,
        tokens: tokens.ok_or("`--tokens` is required")?,
        kind,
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

fn main() -> io::Result<()> {
    let arguments = parse().map_err(io::Error::other)?;
    let text = std::fs::read_to_string(&arguments.tokens)?;
    let mut select = (None, None);
    let mut inputs: Vec<(String, Vec<u32>)> = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        match fields.as_slice() {
            ["select", "yes", id] => select.0 = Some(id.parse::<u32>().map_err(io::Error::other)?),
            ["select", "no", id] => select.1 = Some(id.parse::<u32>().map_err(io::Error::other)?),
            ["embed", index, list] if arguments.kind == "embed" => {
                inputs.push((format!("embed {index}"), ids(list)?));
            }
            ["rerank", case, document, list] if arguments.kind == "rerank" => {
                inputs.push((format!("rerank {case} {document}"), ids(list)?));
            }
            ["embed", ..] | ["rerank", ..] => {}
            _ => return Err(io::Error::other(format!("unreadable line `{line}`"))),
        }
    }
    if inputs.is_empty() {
        return Err(io::Error::other(
            "the token list holds no input of this kind",
        ));
    }

    let model_sha256 = file_sha256(&arguments.model)?;
    let started = Instant::now();
    let model = ReferenceGguf::open(&arguments.model).map_err(io::Error::other)?;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q5_k = reference("gguf-q5-k").map_err(io::Error::other)?;
    let q6_k = reference("gguf-q6-k").map_err(io::Error::other)?;
    let shape = tenta_reference::qwen3::Qwen3Shape::read(&model).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(shape.load_budget().map_err(io::Error::other)?);
    let numeric = Qwen3Numeric {
        registry: &registry,
        q5_k: &q5_k,
        q6_k: &q6_k,
    };
    let loaded = Qwen3Model::load(&model, &numeric, &mut budget).map_err(io::Error::other)?;
    println!(
        "qwen3_reference model={} file_len={} model_sha256={model_sha256} source_commit={} \
         layers={} hidden={} heads={}/{} head_dim={} vocabulary={} rope_base={} epsilon={} \
         tied_head={} load_s={:.1}",
        arguments.model,
        model.file_len(),
        arguments.source_commit,
        shape.layers,
        shape.hidden,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.vocabulary,
        shape.rope_base,
        shape.epsilon,
        !shape.separate_head,
        started.elapsed().as_secs_f64()
    );

    for (label, tokens) in &inputs {
        let hidden = loaded.final_hidden(tokens).map_err(io::Error::other)?;
        if arguments.kind == "embed" {
            let words: Vec<String> = hidden
                .iter()
                .map(|value| format!("{:08x}", value.to_bits()))
                .collect();
            println!("{label} tokens={} hidden={}", tokens.len(), words.join(","));
        } else {
            let (Some(yes), Some(no)) = select else {
                return Err(io::Error::other("the token list names no yes/no ids"));
            };
            let logits = loaded
                .logits_at(&hidden, &[yes, no])
                .map_err(io::Error::other)?;
            let (argmax, _) = loaded.argmax(&hidden).map_err(io::Error::other)?;
            println!(
                "{label} tokens={} yes={:.6} no={:.6} margin={:.6} score={:.9} argmax={argmax}",
                tokens.len(),
                logits[0],
                logits[1],
                logits[0] - logits[1],
                yes_no_score(logits[0], logits[1]),
            );
        }
    }
    println!(
        "qwen3_reference done elapsed_s={:.1}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
