// =============================================================================
// File: bielik-cpu-reference.rs
// Description: Runs a whole Bielik on the CPU in f32 — embeddings, every layer, the head — and puts the greedy token beside the frozen record, with no device involved at any point.
// Example: cargo run --release -p tenta-reference --example bielik-cpu-reference -- --model <test models>/bench/bielik-7b-Q4_K_M.gguf --prompt 512 --frozen 28708 --expect-layers 40 --expect-tensors 363 --expect-file-len 4501556256
// =============================================================================

use std::io;
use std::time::Instant;

use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, K_QUANT_ELEMENTS, NumericRegistry, Q6_K_BLOCK_BYTES,
    RegisteredSemanticRef, standard_alias,
};
use tenta_reference::bielik::{BielikShape, rank_logits, whole_model_logits};
use tenta_reference::gguf::ReferenceGguf;

/// The synthetic prompt of the frozen record: position `index` carries token `1 + index mod 4096`.
/// It is restated here rather than imported because importing it from the tool under test would
/// make the reference agree with it by construction.
fn synthetic_prompt(count: usize) -> Vec<usize> {
    (0..count).map(|index| 1 + index % 4_096).collect()
}

struct Arguments {
    model: String,
    prompt: Vec<usize>,
    prompt_description: String,
    frozen: usize,
    expect_layers: usize,
    expect_tensors: usize,
    expect_file_len: u64,
    top: usize,
}

fn parse() -> Result<Arguments, String> {
    let mut model = None;
    let mut prompt = None;
    let mut prompt_description = String::new();
    let mut frozen = None;
    let mut expect_layers = None;
    let mut expect_tensors = None;
    let mut expect_file_len = None;
    let mut top = 8usize;

    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("`{flag}` needs a value"))
        };
        match flag.as_str() {
            "--model" => model = Some(value()?),
            "--prompt" => {
                let raw = value()?;
                if let Ok(count) = raw.parse::<usize>() {
                    prompt_description = format!("synthetic:1+index_mod_4096:{count}");
                    prompt = Some(synthetic_prompt(count));
                } else {
                    let ids = raw
                        .split(',')
                        .map(|part| part.trim().parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|error| format!("`--prompt` is not a token list: {error}"))?;
                    prompt_description = format!("explicit:{}", ids.len());
                    prompt = Some(ids);
                }
            }
            "--frozen" => {
                frozen = Some(
                    value()?
                        .parse::<usize>()
                        .map_err(|error| format!("`--frozen`: {error}"))?,
                );
            }
            "--expect-layers" => {
                expect_layers = Some(
                    value()?
                        .parse::<usize>()
                        .map_err(|error| format!("`--expect-layers`: {error}"))?,
                );
            }
            "--expect-tensors" => {
                expect_tensors = Some(
                    value()?
                        .parse::<usize>()
                        .map_err(|error| format!("`--expect-tensors`: {error}"))?,
                );
            }
            "--expect-file-len" => {
                expect_file_len = Some(
                    value()?
                        .parse::<u64>()
                        .map_err(|error| format!("`--expect-file-len`: {error}"))?,
                );
            }
            "--top" => {
                top = value()?
                    .parse::<usize>()
                    .map_err(|error| format!("`--top`: {error}"))?;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let prompt = prompt.ok_or("`--prompt` is required")?;
    if prompt.is_empty() {
        // Refused rather than defaulted: a run with no positions has no last position, and the
        // number it would print is not a property of the model.
        return Err("`--prompt` names no tokens".to_owned());
    }
    if top == 0 {
        return Err("`--top` must name at least one rank".to_owned());
    }

    Ok(Arguments {
        model: model.ok_or("`--model` is required")?,
        prompt,
        prompt_description,
        frozen: frozen.ok_or("`--frozen` is required")?,
        expect_layers: expect_layers.ok_or("`--expect-layers` is required")?,
        expect_tensors: expect_tensors.ok_or("`--expect-tensors` is required")?,
        expect_file_len: expect_file_len.ok_or("`--expect-file-len` is required")?,
        top,
    })
}

fn main() -> io::Result<()> {
    let arguments = parse().map_err(io::Error::other)?;
    let started = Instant::now();

    let model = ReferenceGguf::open(&arguments.model).map_err(io::Error::other)?;
    // Identity is checked before a single weight is read: a reference that ran against a different
    // file would produce a number that means nothing, and a mismatch is a refusal, not a warning.
    if model.file_len() != arguments.expect_file_len {
        return Err(io::Error::other(format!(
            "file length {} is not the expected {}",
            model.file_len(),
            arguments.expect_file_len
        )));
    }
    if model.tensor_count() != arguments.expect_tensors {
        return Err(io::Error::other(format!(
            "tensor count {} is not the expected {}",
            model.tensor_count(),
            arguments.expect_tensors
        )));
    }
    println!(
        "bielik_cpu model={} file_len={} tensor_count={} data_offset={}",
        arguments.model,
        model.file_len(),
        model.tensor_count(),
        model.data_offset()
    );

    let shape = BielikShape::read(&model).map_err(io::Error::other)?;
    if shape.layers != arguments.expect_layers {
        return Err(io::Error::other(format!(
            "the file declares {} layers, not the expected {}",
            shape.layers, arguments.expect_layers
        )));
    }
    println!(
        "bielik_cpu shape layers={} hidden={} heads={} kv_heads={} head_dim={} feed_forward={} vocabulary={} rope_base={} epsilon={:e}",
        shape.layers,
        shape.hidden,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        shape.feed_forward,
        shape.vocabulary,
        shape.rope_base,
        shape.epsilon
    );
    println!(
        "bielik_cpu prompt rule={} tokens={} first={} last={}",
        arguments.prompt_description,
        arguments.prompt.len(),
        arguments
            .prompt
            .first()
            .copied()
            .ok_or_else(|| io::Error::other("empty prompt"))?,
        arguments
            .prompt
            .last()
            .copied()
            .ok_or_else(|| io::Error::other("empty prompt"))?
    );

    let observer = |layer: usize, norm: f32| {
        println!(
            "bielik_cpu layer={layer} hidden_norm={norm:.6} elapsed_s={:.1}",
            started.elapsed().as_secs_f64()
        );
    };
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let q6 = reference("gguf-q6-k").map_err(io::Error::other)?;
    let mut budget = whole_model_budget(&shape, arguments.prompt.len())?;
    let logits = whole_model_logits(
        &model,
        &shape,
        &arguments.prompt,
        &observer,
        (&registry, &q4, &q6),
        &mut budget,
    )
    .map_err(io::Error::other)?;

    let ranking = rank_logits(&logits).map_err(io::Error::other)?;
    let relative = ranking.gap / ranking.top_logit.abs();
    println!(
        "bielik_cpu logits elements={} top={} logit={:.6} runner_up={} logit={:.6} gap={:.6} relative={relative:.3e}",
        logits.len(),
        ranking.top_token,
        ranking.top_logit,
        ranking.runner_up_token,
        ranking.runner_up_logit,
        ranking.gap
    );

    let mut ordered: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    // `rank_logits` above already refused a row holding anything that is not a number, and
    // `total_cmp` is a total order on `f32`, so this sort needs no fallback comparison.
    ordered.sort_by(|left, right| right.1.total_cmp(&left.1));
    for (rank, (token, logit)) in ordered.iter().take(arguments.top).enumerate() {
        println!(
            "bielik_cpu rank={} token={token} logit={logit:.6}",
            rank + 1
        );
    }
    println!(
        "bielik_cpu frozen_token={} frozen_logit={:.6} frozen_rank={}",
        arguments.frozen,
        logits
            .get(arguments.frozen)
            .copied()
            .ok_or_else(|| io::Error::other("the frozen token is outside the vocabulary"))?,
        ordered
            .iter()
            .position(|(token, _)| *token == arguments.frozen)
            .map(|index| index + 1)
            .ok_or_else(|| io::Error::other("the frozen token has no rank"))?
    );
    println!(
        "bielik_cpu verdict={} elapsed_s={:.1}",
        if ranking.top_token == arguments.frozen {
            "reference_argmax_equals_frozen_token"
        } else {
            "reference_argmax_differs_from_frozen_token"
        },
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn whole_model_budget(shape: &BielikShape, tokens: usize) -> io::Result<BlockDecodeBudget> {
    let overflow = || io::Error::other("whole-model decode geometry overflow");
    let product = |left: usize, right: usize| left.checked_mul(right).ok_or_else(overflow);
    let hidden_square = product(shape.hidden, shape.hidden)?;
    let hidden_kv = product(shape.hidden, shape.kv_row())?;
    let hidden_ffn = product(shape.hidden, shape.feed_forward)?;
    let layer_elements = product(hidden_square, 2)?
        .checked_add(product(hidden_kv, 2)?)
        .and_then(|value| value.checked_add(hidden_ffn.checked_mul(3)?))
        .ok_or_else(overflow)?;
    let all_layers = product(layer_elements, shape.layers)?;
    let embedding_elements = product(shape.hidden, tokens)?;
    let head_elements = product(shape.hidden, shape.vocabulary)?;
    let elements = all_layers
        .checked_add(embedding_elements)
        .and_then(|value| value.checked_add(head_elements))
        .ok_or_else(overflow)?;
    if !shape.hidden.is_multiple_of(K_QUANT_ELEMENTS)
        || !shape.feed_forward.is_multiple_of(K_QUANT_ELEMENTS)
    {
        return Err(io::Error::other("whole-model K row is not a whole block"));
    }
    let blocks = u64::try_from(elements / K_QUANT_ELEMENTS).map_err(io::Error::other)?;
    // Every admitted K block is at most Q6_K bytes; actual reads retain their own profile charge.
    let input_bytes = blocks
        .checked_mul(Q6_K_BLOCK_BYTES as u64)
        .ok_or_else(overflow)?;
    let output_elements = blocks
        .checked_mul(K_QUANT_ELEMENTS as u64)
        .ok_or_else(overflow)?;
    Ok(BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes,
        output_elements,
    }))
}
