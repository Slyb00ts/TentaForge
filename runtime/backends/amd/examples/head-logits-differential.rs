// =============================================================================
// File: head-logits-differential.rs
// Description: Reads the output head's whole logit vector back from the device and checks it against the exact CPU reference, then shows a non-identity transform committing a different token than the device's own argmax.
// Example: cargo run --release -p tenta-backend-amd --features amd --example head-logits-differential
// =============================================================================

//! The device computes one number per token of the vocabulary and then scans that row itself, so
//! until now the host only ever saw the index the scan named. Chapter 21's ordered output
//! transforms run on the host and need the row, and an index is not a row: temperature, top-p,
//! min-p and every penalty are inert over one, and a constraint that suppresses the winner has no
//! runner-up to fall back to.
//!
//! This probe takes the row across the bus and holds it to the exact CPU reference, point by point,
//! against tolerances written down before it was ever run
//! (`evidence/TF-P02-029/tolerances-declared-before-the-run.md`). It then does the thing an index
//! cannot: suppresses the winner and commits the runner-up.

use std::io;
use std::time::Instant;
use tenta_backend_amd::kernels::chunk::{
    DeviceArgmaxAdmission, HEAD_TOKENS, HIDDEN, HostOutputTransforms, KV_ELEMENTS, LayerPlan,
    NativePrefillEngine, ProgramShape,
};
use tenta_backend_amd::kernels::resident::{Kind, row_major};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
};
use tenta_reference::{q6_k_row_dot, rms_norm};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/bielik-11b-Q4_K_M.gguf")
}
const LAYERS: usize = 50;
const FEED_FORWARD: usize = 14_336;
/// The query-head count of the file this example opens. It is the model's, not the engine's: see
/// `NativePrefillEngine::query_heads`.
const QUERY_HEADS: usize = 32;
const EPSILON: f32 = 1.0e-5;
/// The prompt `prefill-logits` is taken over, and the token it selects.
const DIFFERENTIAL_PROMPT: &[usize] = &[
    1, 32_000, 2_188, 13, 28_741, 32_001, 259, 13, 32_000, 13_892, 13,
];
const FROZEN_TOKEN: usize = 13;

// ---- tolerances, declared before the run -------------------------------------------------------
// The derivation of each of these is in evidence/TF-P02-029/tolerances-declared-before-the-run.md.
// They are constants here so that the run cannot be given a different number than the one written
// down, and so that changing one is a diff rather than a decision taken at a terminal.

/// Point 1: the final RMS normalization, `f32` on both sides, relative to the row's own scale.
const NORM_RELATIVE_TOLERANCE: f32 = 1.0e-5;
/// Point 2, tolerance A: the head projection, `Q6_K` weights and `f16` activations over 4096
/// columns. 2.5x the bound `q6-gemm-f16` already holds this kernel to against the same reference.
const LOGIT_ABSOLUTE_TOLERANCE: f32 = 5.0e-2;
/// Point 2, tolerance B: the same cosine the `q6-gemm-f16` precedent uses; scale-invariant, so it
/// carries over unchanged.
const LOGIT_COSINE_TOLERANCE: f64 = 0.999_99;

fn read_bounded(payload: &TensorPayload<'_>, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut position = 0usize;
    while position < length {
        let chunk = (length - position).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(
                offset + position as u64,
                &mut bytes[position..position + chunk],
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
        position += chunk;
    }
    Ok(bytes)
}

fn dequantize_row(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    bytes: &[u8],
    columns: usize,
) -> io::Result<Vec<f32>> {
    if !columns.is_multiple_of(K_QUANT_ELEMENTS) {
        return Err(io::Error::other("Q4_K row is not a whole block"));
    }
    let expected = (columns / K_QUANT_ELEMENTS)
        .checked_mul(144)
        .ok_or_else(|| io::Error::other("Q4_K row size overflow"))?;
    if bytes.len() != expected {
        return Err(io::Error::other(
            "Q4_K row byte length differs from its geometry",
        ));
    }
    registry
        .require_standard_block_storage(storage, "gguf-q4-k")
        .map_err(io::Error::other)?;
    let mut values = Vec::with_capacity(columns);
    for block in bytes.as_chunks::<144>().0 {
        let mut bits = [0_u32; K_QUANT_ELEMENTS];
        values.extend(
            decode_block(
                registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut bits,
                budget,
            )
            .map_err(io::Error::other)?
            .bits()
            .iter()
            .copied()
            .map(f32::from_bits),
        );
    }
    Ok(values)
}

fn norm(model: &FrozenGguf, name: &str) -> io::Result<Vec<f32>> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let bytes = read_bounded(&tensor, 0, HIDDEN * 4)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

/// The largest element of a row and the index that holds it, with ties going to the lower index —
/// which is what the device's scan does too.
fn argmax(values: &[f32]) -> io::Result<(usize, f32)> {
    let mut best = f32::NEG_INFINITY;
    let mut index = usize::MAX;
    for (position, value) in values.iter().enumerate() {
        if *value > best {
            best = *value;
            index = position;
        }
    }
    if index == usize::MAX {
        return Err(io::Error::other(
            "the row holds no value that compares greater than negative infinity",
        ));
    }
    Ok((index, best))
}

/// `ADR-0003`'s summary of a cell: mean, sample deviation with `n - 1`, the 95% Student interval
/// and the coefficient of variation. Ten counted trials, `t(0.975, 9) = 2.262`.
fn summarize(name: &str, trials: &[f64]) {
    let count = trials.len();
    let mean = trials.iter().sum::<f64>() / count as f64;
    let variance = trials
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1) as f64;
    let deviation = variance.sqrt();
    let interval = 2.262 * deviation / (count as f64).sqrt();
    println!(
        "head_logits timing={name} trials={count} mean_ms={mean:.3} sd_ms={deviation:.3} ci95_ms=±{interval:.3} cv={:.2}% note=diagnostic_not_a_gate_number",
        if mean > 0.0 {
            100.0 * deviation / mean
        } else {
            f64::INFINITY
        },
    );
}

/// The two largest elements of a row.
fn top_two(values: &[f32]) -> io::Result<((usize, f32), (usize, f32))> {
    let (first, best) = argmax(values)?;
    let mut second = f32::NEG_INFINITY;
    let mut second_index = usize::MAX;
    for (position, value) in values.iter().enumerate() {
        if position != first && *value > second {
            second = *value;
            second_index = position;
        }
    }
    if second_index == usize::MAX {
        return Err(io::Error::other("the row holds only one comparable value"));
    }
    Ok(((first, best), (second_index, second)))
}

fn main() -> io::Result<()> {
    let model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::BielikQ4Km,
            GgufLimits::default(),
        );
        FrozenGguf::open(&mut original, None).map_err(|_| {
            if let Some(cause) = original.refusal() {
                eprintln!("{cause}");
            }
            io::Error::other("GGUF read interrupted; original refusal reported")
        })?;
        match original.into_ready() {
            tenta_model_formats::FrozenOutcome::Ready(model) => model,
            tenta_model_formats::FrozenOutcome::Interrupted(original) => {
                if let Some(cause) = original.refusal() {
                    eprintln!("{cause}");
                }
                return Err(io::Error::other(
                    "GGUF read interrupted; original refusal reported",
                ));
            }
        }
    };
    let embedding = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let row_bytes = HIDDEN / 256 * 144;

    let mut arena = 0u64;
    let mut plans: Vec<LayerPlan> = Vec::with_capacity(LAYERS);
    let mut pending: Vec<(u64, Vec<u8>)> = Vec::new();
    for layer in 0..LAYERS {
        let shapes: [(&str, usize, usize); 7] = [
            ("attn_q.weight", HIDDEN, HIDDEN),
            ("attn_k.weight", KV_ELEMENTS, HIDDEN),
            ("attn_v.weight", KV_ELEMENTS, HIDDEN),
            ("attn_output.weight", HIDDEN, HIDDEN),
            ("ffn_gate.weight", FEED_FORWARD, HIDDEN),
            ("ffn_up.weight", FEED_FORWARD, HIDDEN),
            ("ffn_down.weight", HIDDEN, FEED_FORWARD),
        ];
        let mut resident = Vec::with_capacity(7);
        for (suffix, rows, columns) in shapes {
            let name = format!("blk.{layer}.{suffix}");
            let tensor = model
                .tensor(&name)
                .map_err(|error| io::Error::other(error.to_string()))?;
            let q6 = tensor.descriptor().quantization == QuantizationType::Q6K;
            let stride = columns / 256 * if q6 { 210 } else { 144 };
            let bytes = read_bounded(&tensor, 0, rows * stride)?;
            let offset = arena;
            arena += bytes.len() as u64;
            resident.push(row_major(
                offset,
                rows,
                columns,
                if q6 { Kind::Q6 } else { Kind::Q4 },
            ));
            pending.push((offset, bytes));
        }
        plans.push(LayerPlan {
            query: resident[0],
            key: resident[1],
            value: resident[2],
            output: resident[3],
            gate: resident[4],
            up: resident[5],
            down: resident[6],
            attention_norm: norm(&model, &format!("blk.{layer}.attn_norm.weight"))?,
            feed_forward_norm: norm(&model, &format!("blk.{layer}.ffn_norm.weight"))?,
        });
    }

    let head_tensor = model
        .tensor("output.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    if head_tensor.descriptor().quantization != QuantizationType::Q6K {
        return Err(io::Error::other(
            "this probe's reference is the Q6_K row dot product and the head is not Q6_K",
        ));
    }
    let vocabulary = usize::try_from(head_tensor.descriptor().dimensions[1])
        .map_err(|_| io::Error::other("vocabulary exceeds usize"))?;
    let head_stride = HIDDEN / 256 * 210;
    let head_bytes = read_bounded(&head_tensor, 0, vocabulary * head_stride)?;
    let head = row_major(arena, vocabulary, HIDDEN, Kind::Q6);
    arena += head_bytes.len() as u64;
    // The decode check at the end gathers its embedding on the device, so the table has to be
    // resident as well as readable from the host.
    let embedding_offset = arena;
    let embedding_bytes = read_bounded(&embedding, 0, vocabulary * row_bytes)?;
    arena += embedding_bytes.len() as u64;
    let output_norm = norm(&model, "output_norm.weight")?;
    println!(
        "head_logits model={model_file} layers={LAYERS} vocabulary={vocabulary} resident_weight_bytes={arena}",
        model_file = model_file()
    );

    let mut engine = NativePrefillEngine::new(
        arena,
        LAYERS,
        model.rms_norm_epsilon(),
        FEED_FORWARD,
        ProgramShape {
            query_heads: QUERY_HEADS,
            hidden: HIDDEN,
            kv_elements: KV_ELEMENTS,
        },
    )?;
    for (offset, bytes) in &pending {
        engine.load_weights(*offset, bytes)?;
    }
    drop(pending);
    engine.load_weights(head.offset, &head_bytes)?;
    engine.load_weights(embedding_offset, &embedding_bytes)?;
    engine.load_norm_weights(&plans)?;
    // The rotary table is a resident plane the attention kernels read, and it is not built by
    // loading a chunk. Without this call every position rotates by coefficients of zero, the
    // attention is a different function and the head answers a different token — which is exactly
    // what this probe measured on its first run, and what `prefill-logits` does today.
    engine.build_rotary_table(model.rope_frequency_base())?;

    // The chunk is padded to the head's tile with repeats of the prompt's last token. Attention is
    // causal, so no padded position can reach a position inside the prompt.
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4 = reference("gguf-q4-k").map_err(io::Error::other)?;
    let blocks = (HEAD_TOKENS)
        .checked_mul(HIDDEN / 256)
        .ok_or_else(|| io::Error::other("reference block count overflow"))?;
    let blocks = u64::try_from(blocks).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks
            .checked_mul(144)
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?,
        output_elements: blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("reference element count overflow"))?,
    });
    let mut chunk = Vec::with_capacity(HEAD_TOKENS * HIDDEN);
    for index in 0..HEAD_TOKENS {
        let token = DIFFERENTIAL_PROMPT[index.min(DIFFERENTIAL_PROMPT.len() - 1)];
        let bytes = read_bounded(&embedding, (token * row_bytes) as u64, row_bytes)?;
        chunk.extend(dequantize_row(&registry, &q4, &mut budget, &bytes, HIDDEN)?);
    }
    engine.load_chunk(&chunk)?;
    engine.run_with(&plans, 0)?;

    let position = DIFFERENTIAL_PROMPT.len() - 1;
    let hidden = engine.read_hidden()?;
    let hidden_row = &hidden[position * HIDDEN..(position + 1) * HIDDEN];

    // ---- the read itself -----------------------------------------------------------------------
    let device_logits = engine.run_output_head_logits_with(&output_norm, head, position)?;
    if device_logits.len() != vocabulary {
        return Err(io::Error::other(
            "the head returned a row that is not the vocabulary's width",
        ));
    }
    let reread = engine.run_output_head_logits_with(&output_norm, head, position)?;
    if reread != device_logits {
        return Err(io::Error::other(
            "two reads of the same row disagree, so the row is not stable",
        ));
    }

    // What the row costs, by `ADR-0003`: one declared warm-up, which is the call above, then ten
    // counted trials of each variant, nothing discarded afterwards. Both numbers are **diagnostic**
    // under `ADR-0004` — this probe is not `tenta-serving`'s entry and no figure from it is a gate
    // result. The difference between the two is what handing the host a distribution costs.
    let admission = DeviceArgmaxAdmission::for_pipeline(HostOutputTransforms::Identity)
        .ok_or_else(|| io::Error::other("the identity pipeline admits the device's selection"))?;
    // A trial is twenty calls, not one: the argmax variant is short enough that a single call is
    // dominated by scheduling noise. `ADR-0003` says to raise the length of a trial when a cell is
    // noisy and never the bound on its coefficient of variation.
    const CALLS_PER_TRIAL: usize = 20;
    let mut argmax_trials = Vec::with_capacity(10);
    let mut logits_trials = Vec::with_capacity(10);
    for _ in 0..CALLS_PER_TRIAL {
        engine.run_output_head_with(&output_norm, head, position, admission)?;
    }
    for _ in 0..10 {
        let started = Instant::now();
        for _ in 0..CALLS_PER_TRIAL {
            engine.run_output_head_with(&output_norm, head, position, admission)?;
        }
        argmax_trials.push(started.elapsed().as_secs_f64() * 1.0e3 / CALLS_PER_TRIAL as f64);
        let started = Instant::now();
        for _ in 0..CALLS_PER_TRIAL {
            engine.run_output_head_logits_with(&output_norm, head, position)?;
        }
        logits_trials.push(started.elapsed().as_secs_f64() * 1.0e3 / CALLS_PER_TRIAL as f64);
    }
    println!("head_logits read_elements={vocabulary}");
    summarize("head_and_device_argmax", &argmax_trials);
    summarize("head_and_whole_row", &logits_trials);

    // ---- point 1: the final RMS normalization --------------------------------------------------
    let reference_normed = rms_norm(hidden_row, &output_norm, EPSILON).map_err(io::Error::other)?;
    let device_normed = engine.read_normed()?;
    let device_normed_row = &device_normed[position * HIDDEN..(position + 1) * HIDDEN];
    let mut norm_error = 0.0f32;
    let mut norm_scale = 0.0f32;
    for (observed, expected) in device_normed_row.iter().zip(&reference_normed) {
        norm_error = norm_error.max((observed - expected).abs());
        norm_scale = norm_scale.max(expected.abs());
    }
    let norm_tolerance = NORM_RELATIVE_TOLERANCE * norm_scale.max(1.0);
    println!(
        "head_logits point=final_rms elements={HIDDEN} max_error={norm_error:.9} reference_scale={norm_scale:.6} tolerance={norm_tolerance:.9} headroom={:.3}x",
        f64::from(norm_tolerance) / f64::from(norm_error.max(f32::MIN_POSITIVE)),
    );
    // Negated method rather than the opposite operator: an error that is not a number has to fail
    // this, and every comparison with one answers false.
    if !norm_error.le(&norm_tolerance) {
        return Err(io::Error::other(
            "the head's final normalization disagrees with the exact CPU reference",
        ));
    }

    // ---- point 2: the head projection ----------------------------------------------------------
    let q6 = reference("gguf-q6-k").map_err(io::Error::other)?;
    let head_blocks = vocabulary
        .checked_mul(HIDDEN / 256)
        .ok_or_else(|| io::Error::other("head block count overflow"))?;
    let head_blocks = u64::try_from(head_blocks).map_err(io::Error::other)?;
    let mut head_budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: head_blocks,
        input_bytes: head_blocks
            .checked_mul(210)
            .ok_or_else(|| io::Error::other("head byte count overflow"))?,
        output_elements: head_blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("head element count overflow"))?,
    });
    let reference_started = Instant::now();
    let mut reference_logits = Vec::with_capacity(vocabulary);
    for row in 0..vocabulary {
        reference_logits.push(
            q6_k_row_dot(
                &registry,
                &q6,
                &mut head_budget,
                &head_bytes[row * head_stride..(row + 1) * head_stride],
                &reference_normed,
            )
            .map_err(io::Error::other)?,
        );
    }
    let reference_elapsed = reference_started.elapsed();
    let mut logit_error = 0.0f32;
    let mut logit_scale = 0.0f32;
    let mut dot = 0.0f64;
    let mut square_device = 0.0f64;
    let mut square_reference = 0.0f64;
    for (observed, expected) in device_logits.iter().zip(&reference_logits) {
        logit_error = logit_error.max((observed - expected).abs());
        logit_scale = logit_scale.max(expected.abs());
        dot += f64::from(*observed) * f64::from(*expected);
        square_device += f64::from(*observed) * f64::from(*observed);
        square_reference += f64::from(*expected) * f64::from(*expected);
    }
    let cosine = dot / (square_device.sqrt() * square_reference.sqrt());
    let ((reference_best, reference_best_logit), (reference_second, reference_second_logit)) =
        top_two(&reference_logits)?;
    let reference_gap = reference_best_logit - reference_second_logit;
    println!(
        "head_logits point=head_projection elements={vocabulary} max_error={logit_error:.6} reference_scale={logit_scale:.6} tolerance={LOGIT_ABSOLUTE_TOLERANCE:.6} headroom={:.3}x cosine={cosine:.9} cosine_tolerance={LOGIT_COSINE_TOLERANCE} reference_cpu_ms={:.1}",
        f64::from(LOGIT_ABSOLUTE_TOLERANCE) / f64::from(logit_error.max(f32::MIN_POSITIVE)),
        reference_elapsed.as_secs_f64() * 1.0e3,
    );
    println!(
        "head_logits point=separation reference_top={reference_best} logit={reference_best_logit:.6} reference_runner_up={reference_second} logit={reference_second_logit:.6} gap={reference_gap:.6} half_gap={:.6} max_error={logit_error:.6}",
        reference_gap / 2.0,
    );
    if !logit_error.le(&LOGIT_ABSOLUTE_TOLERANCE) {
        return Err(io::Error::other(
            "the head's logits disagree with the exact CPU reference beyond the declared tolerance",
        ));
    }
    if !cosine.is_finite() || cosine < LOGIT_COSINE_TOLERANCE {
        return Err(io::Error::other(
            "the head's logits are not the same shape as the exact CPU reference",
        ));
    }
    // Tolerance C: the error must be too small to have moved the token.
    if !logit_error.lt(&(reference_gap / 2.0)) {
        return Err(io::Error::other(
            "the observed error is large enough to move the selected token, so the agreement below proves nothing",
        ));
    }

    // ---- point 3: the selection ----------------------------------------------------------------
    let (device_row_best, _) = argmax(&device_logits)?;
    let device_scan = engine.run_output_head_with(&output_norm, head, position, admission)?;
    println!(
        "head_logits point=selection device_scan={device_scan} host_argmax_of_device_row={device_row_best} reference_argmax={reference_best} frozen={FROZEN_TOKEN}"
    );
    if device_scan != device_row_best
        || device_row_best != reference_best
        || reference_best != FROZEN_TOKEN
    {
        return Err(io::Error::other(
            "the device's scan, the row it scanned and the exact CPU reference do not name one token",
        ));
    }

    // ---- point 4: the batch read against the single-row read -----------------------------------
    let batch_started = Instant::now();
    let batch = engine.run_output_head_batch_logits_with(&output_norm, head)?;
    let batch_elapsed = batch_started.elapsed();
    if batch.len() != HEAD_TOKENS {
        return Err(io::Error::other(
            "the batched head returned a different number of rows than it was given",
        ));
    }
    let batch_row = &batch[position];
    let mut batch_difference = 0.0f32;
    for (observed, expected) in batch_row.iter().zip(&device_logits) {
        batch_difference = batch_difference.max((observed - expected).abs());
    }
    println!(
        "head_logits point=batch_read rows={} elements_per_row={vocabulary} difference_from_single_row={batch_difference:.9} ms={:.3} note=diagnostic_not_a_gate_number",
        batch.len(),
        batch_elapsed.as_secs_f64() * 1.0e3,
    );
    if batch_row != &device_logits {
        return Err(io::Error::other(
            "the batched read of a row is not the row the single-row read returned, so one of them is at the wrong offset",
        ));
    }

    // ---- the case an index cannot answer -------------------------------------------------------
    // Chapter 21's masking-and-suppression stage, at its simplest: a constraint that forbids the
    // winner. Over a real row the answer is the runner-up. Over a one-hot fabricated around the
    // device's index it is a refusal, because the runner-up is not in it — which is exactly what
    // `TF-P02-024` refused to build.
    let mut suppressed = device_logits.clone();
    suppressed[device_scan] = f32::NEG_INFINITY;
    let (after_suppression, after_logit) = argmax(&suppressed)?;
    let ((_, device_best_logit), (device_second, device_second_logit)) = top_two(&device_logits)?;
    println!(
        "head_logits point=non_identity_pipeline transform=suppress_winner device_argmax={device_scan} logit={device_best_logit:.6} committed={after_suppression} logit={after_logit:.6} runner_up_of_device_row={device_second} logit={device_second_logit:.6} differs={}",
        after_suppression != device_scan,
    );
    if after_suppression == device_scan {
        return Err(io::Error::other(
            "suppressing the winner did not move the committed token, so the non-identity case is untested",
        ));
    }
    if after_suppression != device_second {
        return Err(io::Error::other(
            "suppressing the winner did not commit the runner-up of the row that was read",
        ));
    }

    // A second, less contrived non-identity pipeline: the repetition penalty llama.cpp applies —
    // positive logits divided by the factor, negative ones multiplied. Whether it moves the token
    // is a property of this prompt and this row, so it is reported rather than asserted.
    let penalty = 1.5f32;
    let mut penalized = device_logits.clone();
    for token in DIFFERENTIAL_PROMPT {
        let value = penalized[*token];
        penalized[*token] = if value > 0.0 {
            value / penalty
        } else {
            value * penalty
        };
    }
    let (after_penalty, penalty_logit) = argmax(&penalized)?;
    println!(
        "head_logits point=non_identity_pipeline transform=repetition_penalty factor={penalty} committed={after_penalty} logit={penalty_logit:.6} differs={}",
        after_penalty != device_scan,
    );

    // ---- the decode path's read ----------------------------------------------------------------
    // `decode_step_logits` is the third public read and it has to be shown running on the device,
    // not merely compiling. The prefill above wrote positions 0..127 of the cache, so this step
    // continues at the position after the prompt with the token the head just named. Both variants
    // are run over the same token and the same position, which writes the same key and value twice
    // and is therefore idempotent; the row and the index must name one token.
    //
    // This is a *placement* check, not a correctness proof: it says the row the host reads is the
    // row the device scanned. The correctness of the head's arithmetic is points 1 and 2, against
    // the CPU reference. A decode step has no exact CPU reference in this tree and this probe does
    // not pretend otherwise.
    let next_position =
        u32::try_from(position + 1).map_err(|_| io::Error::other("position exceeds u32"))?;
    let token = u32::try_from(device_scan).map_err(|_| io::Error::other("token exceeds u32"))?;
    let (decode_row, _) = engine.decode_step_logits_with(
        &plans,
        head,
        embedding_offset,
        row_bytes,
        &output_norm,
        token,
        next_position,
    )?;
    let (decode_token, _) = engine.decode_step_with(
        &plans,
        head,
        embedding_offset,
        row_bytes,
        &output_norm,
        token,
        next_position,
        admission,
    )?;
    let (decode_row_best, decode_row_best_logit) = argmax(&decode_row)?;
    println!(
        "head_logits point=decode_read elements={} device_scan={decode_token} host_argmax_of_device_row={decode_row_best} logit={decode_row_best_logit:.6}",
        decode_row.len(),
    );
    if decode_row.len() != vocabulary || decode_row_best != decode_token {
        return Err(io::Error::other(
            "the decode row read back and the decode scan do not name one token",
        ));
    }

    println!(
        "head_logits verdict=host_reads_the_row_and_it_matches_the_exact_cpu_reference device_argmax_survives_only_under_admission"
    );
    Ok(())
}
