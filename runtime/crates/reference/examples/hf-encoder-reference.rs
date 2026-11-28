// =============================================================================
// File: hf-encoder-reference.rs
// Description: Runs a Hugging Face encoder or reranker directory (Qwen3, the Llama-family encoders or EmbeddingGemma 2, the last also from an MLX repository or a GGUF file) on the CPU over a frozen token list and prints, per input, its pooled vector or sentence embedding, yes/no logits, score row or listwise projector scores, with no device involved.
// Example: cargo run --release -p tenta-reference --example hf-encoder-reference -- --model <test models>/hf-embed/jinaai__jina-reranker-v3 --family qwen3 --kind listwise --tokens tokens.txt --source-commit "$(git rev-parse HEAD)"
// =============================================================================

//! The token list comes from `evidence/TF-P02-079/scripts/hf_tokens.py` (the model's own
//! `tokenizer.json` through an offline oracle). One line per input:
//!
//! - `embed <index> <ids>` → `embed <index> tokens=<n> pooled=<f32 bits, hex>`: the last position's
//!   (`--kind last`) or the mean of every position's (`--kind mean`) hidden state after the final
//!   norm, **not** normalized — the evaluation normalizes and truncates;
//! - with `--family embeddinggemma2 --kind mean` (TF-P02-089), `embed <index> <ids>` → `embed <index>
//!   tokens=<n> embedding=<f32 bits, hex>`: the model's own sentence embedding — every position
//!   projected to 768, the mean, L2-normalized — which a Matryoshka size truncates and normalizes
//!   again;
//! - `pair <case> <document> <ids>` with `--kind yes-no` → `rerank <case> <document> tokens=<n>
//!   yes= no= margin= score=`, or with `--kind score` → `rerank <case> <document> tokens=<n>
//!   score=<the score row over the mean-pooled vector>`;
//! - `listwise <case> <ids> <positions>` with `--kind listwise` → one `listwise <case> marker <m>
//!   hidden=<hex>` line per marker (documents, then the query), then `listwise <case> scores=<the
//!   cosine of each projected document against the projected query>`.
//!
//! `--weights q8_0` rounds every weight matrix through Q8_0 before running (the projector and the
//! score row stay as stored: they are host heads); the default runs the weights as stored.
//! `--weights q8_0-keep:<roles>` keeps the named roles as stored. For EmbeddingGemma 2, `q8_0`
//! rounds every matrix, its 512 → 768 projection included (`embedding_projection`), as a converter
//! writing every matrix as Q8_0 would; the roles are `tenta_reference::embeddinggemma2::Q8_0_ROLES`.
//!
//! EmbeddingGemma 2 (TF-P02-089) reads three sources: `--model <directory>` (the official
//! safetensors, or an `mlx-community` repository whose affine weights are dequantized exactly) or
//! `--gguf <file>` (a `gemma-embedding2` GGUF: F32, F16, BF16 and Q8_0 decoded exactly). With
//! `--ranges`, each input is followed by one `range <index> layer <l> <name>=<max |x|> …` line per
//! layer and one `range <index> global …` line, and the run ends with the same lines maximized over
//! every input (`range all …`): the largest magnitude each half-precision operand reaches.
//!
//! The header names the directory, every safetensors file's (or the GGUF file's) SHA-256, the
//! source commit and the shape, so a frozen output identifies its own input.

use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::path::Path;
use std::time::Instant;

use tenta_reference::embeddinggemma2::{EmbeddingGemma2, ForwardRanges, LayerRanges, Q8_0_ROLES};
use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::llama::{LlamaEncoder, Pooling};
use tenta_reference::qwen3::{Projector, Qwen3Model, cosine, yes_no_score};
use tenta_reference::safetensors::ReferenceSafetensors;

fn value(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|at| arguments.get(at + 1))
        .cloned()
}

fn file_sha256(path: &Path) -> io::Result<String> {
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

fn ids(list: &str) -> Result<Vec<u32>, String> {
    list.split(',')
        .map(|id| id.parse::<u32>().map_err(|error| error.to_string()))
        .collect()
}

fn hex(values: &[f32]) -> String {
    values
        .iter()
        .map(|value| format!("{:08x}", value.to_bits()))
        .collect::<Vec<_>>()
        .join(",")
}

/// One `range` line: a label and every figure.
fn range_line(label: &str, figures: &[(&str, f64)]) -> String {
    let fields: Vec<String> = figures
        .iter()
        .map(|(name, value)| format!("{name}={value:.6e}"))
        .collect();
    format!("range {label} {}", fields.join(" "))
}

fn print_ranges(label: &str, ranges: &ForwardRanges) {
    for (layer, figures) in ranges.layers.iter().enumerate() {
        println!(
            "{}",
            range_line(&format!("{label} layer {layer}"), &figures.named())
        );
    }
    println!(
        "{}",
        range_line(
            &format!("{label} global"),
            &[
                ("embedding", ranges.embedding),
                ("scaled_embedding", ranges.scaled_embedding),
                ("final_normed", ranges.final_normed),
            ]
        )
    );
}

/// `into`, raised to `from`'s figures wherever they are larger.
fn widen_ranges(into: &mut ForwardRanges, from: &ForwardRanges) {
    into.embedding = into.embedding.max(from.embedding);
    into.scaled_embedding = into.scaled_embedding.max(from.scaled_embedding);
    into.final_normed = into.final_normed.max(from.final_normed);
    if into.layers.len() < from.layers.len() {
        into.layers
            .resize(from.layers.len(), LayerRanges::default());
    }
    for (into, from) in into.layers.iter_mut().zip(&from.layers) {
        let larger = |left: f64, right: f64| left.max(right);
        *into = LayerRanges {
            residual: larger(into.residual, from.residual),
            attention_input: larger(into.attention_input, from.attention_input),
            query: larger(into.query, from.query),
            key: larger(into.key, from.key),
            value: larger(into.value, from.value),
            score: larger(into.score, from.score),
            attended: larger(into.attended, from.attended),
            feed_forward_input: larger(into.feed_forward_input, from.feed_forward_input),
            gate: larger(into.gate, from.gate),
            up: larger(into.up, from.up),
            intermediate: larger(into.intermediate, from.intermediate),
            per_layer_gate_input: larger(into.per_layer_gate_input, from.per_layer_gate_input),
            per_layer_input: larger(into.per_layer_input, from.per_layer_input),
            per_layer_gated: larger(into.per_layer_gated, from.per_layer_gated),
        };
    }
}

enum Model {
    Qwen3(Qwen3Model, Option<Projector>),
    Llama(LlamaEncoder),
    EmbeddingGemma2(EmbeddingGemma2),
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let gguf = value(&arguments, "--gguf");
    let family =
        value(&arguments, "--family").ok_or("`--family` is qwen3, llama or embeddinggemma2")?;
    let kind = value(&arguments, "--kind").ok_or("`--kind` is required")?;
    let tokens = value(&arguments, "--tokens").ok_or("`--tokens` is required")?;
    let source_commit =
        value(&arguments, "--source-commit").ok_or("`--source-commit` is required")?;
    let with_ranges = arguments.iter().any(|argument| argument == "--ranges");
    let started = Instant::now();
    let weights = value(&arguments, "--weights").unwrap_or_else(|| "as-stored".to_owned());
    let (directory, hashes, mut model) = if let Some(file) = gguf {
        if family != "embeddinggemma2" {
            return Err("`--gguf` reads EmbeddingGemma 2 only".into());
        }
        let path = Path::new(&file);
        let hash = format!(
            "{}:{}",
            path.file_name().unwrap_or_default().to_string_lossy(),
            file_sha256(path)?
        );
        let model = EmbeddingGemma2::from_gguf(&ReferenceGguf::open(path)?)?;
        (file, vec![hash], Model::EmbeddingGemma2(model))
    } else {
        let directory = value(&arguments, "--model").ok_or("`--model` or `--gguf` is required")?;
        let mut files: Vec<_> = std::fs::read_dir(&directory)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "safetensors")
            })
            .collect();
        files.sort();
        let mut hashes = Vec::new();
        for file in &files {
            hashes.push(format!(
                "{}:{}",
                file.file_name().unwrap_or_default().to_string_lossy(),
                file_sha256(file)?
            ));
        }
        let mut source = ReferenceSafetensors::open(Path::new(&directory))?;
        let projector_file = Path::new(&directory).join("projector.safetensors");
        if kind == "listwise" && projector_file.exists() && !source.has("projector.0.weight") {
            source = source.with_file(&projector_file)?;
        }
        let model = match family.as_str() {
            "qwen3" => {
                let projector = if kind == "listwise" {
                    Some(Projector::from_safetensors(&source)?)
                } else {
                    None
                };
                Model::Qwen3(Qwen3Model::from_safetensors(&source)?, projector)
            }
            "llama" => Model::Llama(LlamaEncoder::from_safetensors(&source)?),
            "embeddinggemma2" => {
                Model::EmbeddingGemma2(EmbeddingGemma2::from_safetensors(&source)?)
            }
            other => return Err(format!("unknown family `{other}`").into()),
        };
        (directory, hashes, model)
    };
    // `q8_0` rounds every matrix; `q8_0-keep:embedding,down` keeps the named roles as stored.
    let kept: Vec<&str> = weights
        .strip_prefix("q8_0-keep:")
        .map(|roles| roles.split(',').collect())
        .unwrap_or_default();
    match (weights.as_str(), &mut model) {
        ("as-stored", _) => {}
        (rounded, Model::Qwen3(model, _)) if rounded.starts_with("q8_0") => {
            model.round_weights_q8_0_keeping(&kept)?;
        }
        (rounded, Model::Llama(model)) if rounded.starts_with("q8_0") => {
            model.round_weights_q8_0_keeping(&kept)?;
        }
        (rounded, Model::EmbeddingGemma2(model)) if rounded.starts_with("q8_0") => {
            if let Some(role) = kept.iter().find(|role| !Q8_0_ROLES.contains(role)) {
                return Err(format!("`{role}` is not one of {Q8_0_ROLES:?}").into());
            }
            model.round_weights_q8_0_keeping(&kept)?;
        }
        (other, _) => {
            return Err(format!(
                "`--weights` is as-stored, q8_0 or q8_0-keep:<roles>, not `{other}`"
            )
            .into());
        }
    }
    let shape = match &model {
        Model::Qwen3(model, _) => format!("{:?}", model.shape()),
        Model::Llama(model) => format!("{:?}", model.shape()),
        Model::EmbeddingGemma2(model) => format!("{:?}", model.shape()),
    };
    println!(
        "hf_encoder_reference model={directory} files={} source_commit={source_commit} kind={kind} weights={weights} shape={shape} load_s={:.1}",
        hashes.join(";"),
        started.elapsed().as_secs_f64()
    );
    let (mut yes, mut no) = (None, None);
    let mut every_range: Option<ForwardRanges> = None;
    for line in std::fs::read_to_string(&tokens)?.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        match (fields.as_slice(), &model) {
            (["select", "yes", id], _) => yes = Some(id.parse::<u32>()?),
            (["select", "no", id], _) => no = Some(id.parse::<u32>()?),
            (["embed", index, list], Model::EmbeddingGemma2(model)) if kind == "mean" => {
                let input = ids(list)?;
                let started = Instant::now();
                let (embedding, ranges) = if with_ranges {
                    let (embedding, ranges) = model.embed_with_ranges(&input)?;
                    (embedding, Some(ranges))
                } else {
                    (model.embed(&input)?, None)
                };
                println!(
                    "embed {index} tokens={} seconds={:.1} embedding={}",
                    input.len(),
                    started.elapsed().as_secs_f64(),
                    hex(&embedding)
                );
                if let Some(ranges) = ranges {
                    print_ranges(index, &ranges);
                    widen_ranges(
                        every_range.get_or_insert_with(ForwardRanges::default),
                        &ranges,
                    );
                }
            }
            (["embed", index, list], _) => {
                let input = ids(list)?;
                let pooled = match (&model, kind.as_str()) {
                    (Model::Qwen3(model, _), "last") => model.final_hidden(&input)?,
                    (Model::Llama(model), "last") => model.pool(&input, Pooling::Last)?,
                    (Model::Llama(model), "mean") => model.pool(&input, Pooling::Mean)?,
                    _ => return Err(format!("`--kind {kind}` does not read embed lines").into()),
                };
                println!(
                    "embed {index} tokens={} pooled={}",
                    input.len(),
                    hex(&pooled)
                );
            }
            (["pair", case, document, list], Model::Qwen3(model, _)) if kind == "yes-no" => {
                let input = ids(list)?;
                let (yes, no) = (yes.ok_or("no `select yes`")?, no.ok_or("no `select no`")?);
                let hidden = model.final_hidden(&input)?;
                let logits = model.logits_at(&hidden, &[yes, no])?;
                let margin = f64::from(logits[0]) - f64::from(logits[1]);
                println!(
                    "rerank {case} {document} tokens={} yes={:.6} no={:.6} margin={margin:.6} score={:.9}",
                    input.len(),
                    logits[0],
                    logits[1],
                    yes_no_score(logits[0], logits[1])
                );
            }
            (["pair", case, document, list], Model::Llama(model)) if kind == "score" => {
                let input = ids(list)?;
                println!(
                    "rerank {case} {document} tokens={} score={:.6}",
                    input.len(),
                    model.score(&input)?
                );
            }
            (["listwise", case, list, positions], Model::Qwen3(model, Some(projector))) => {
                let input = ids(list)?;
                let positions: Vec<usize> = positions
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()?;
                let hidden = model.hidden_at(&input, &positions)?;
                for (marker, row) in hidden.iter().enumerate() {
                    println!("listwise {case} marker {marker} hidden={}", hex(row));
                }
                let projected: Vec<Vec<f32>> = hidden
                    .iter()
                    .map(|row| projector.project(row))
                    .collect::<Result<_, _>>()?;
                let (query, documents) = projected.split_last().ok_or("no query marker")?;
                let scores: Vec<String> = documents
                    .iter()
                    .map(|document| format!("{:.9}", cosine(query, document)))
                    .collect();
                println!(
                    "listwise {case} tokens={} scores={}",
                    input.len(),
                    scores.join(",")
                );
            }
            _ => return Err(format!("unreadable line for this kind: {line:.80}").into()),
        }
    }
    if let Some(ranges) = every_range {
        print_ranges("all", &ranges);
    }
    println!(
        "hf_encoder_reference done elapsed_s={:.1}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
