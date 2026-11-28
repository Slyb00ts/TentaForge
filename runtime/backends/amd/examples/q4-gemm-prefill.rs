// =============================================================================
// File: q4-gemm-prefill.rs
// Description: Checks the gfx1201 Q4_K INT8 WMMA matrix product against exact CPU references on the frozen Bielik weights, then measures its prefill rate.
// Example: cargo run -p tenta-backend-amd --features amd --example q4-gemm-prefill
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::gemm::{
    GEMM_ROWS_PER_WORKGROUP, GEMM_TOKENS_PER_TILE, NativeQ4GemmRunner,
    reference_quantize_prefill_activation,
};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, NumericRegistry, RegisteredSemanticRef, standard_alias,
};
use tenta_reference::q4_k_row_dot;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/bielik-11b-Q4_K_M.gguf")
}
const COLUMNS: usize = 4_096;
const ROW_BYTES: usize = COLUMNS / 256 * 144;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

/// Exact CPU product using the same quantized activations the device consumes, so a
/// mismatch here is a kernel defect rather than activation quantization error.
fn reference_from_quantized(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    weight_row: &[u8],
    encoded_token: &[u8],
) -> io::Result<f32> {
    let mut dequantized = Vec::with_capacity(COLUMNS);
    for block in encoded_token.as_chunks::<48>().0 {
        let scale = f32::from_le_bytes(block[0..4].try_into().expect("scale"));
        for value in &block[16..48] {
            dequantized.push(f32::from(*value as i8) * scale);
        }
    }
    q4_k_row_dot(registry, storage, budget, weight_row, &dequantized).map_err(io::Error::other)
}

/// Reads a whole tensor through the bounded payload window.
fn read_full_tensor(payload: TensorPayload<'_>) -> io::Result<Vec<u8>> {
    let length = usize::try_from(payload.descriptor().byte_len)
        .map_err(|_| io::Error::other("tensor byte length exceeds usize"))?;
    let mut bytes = vec![0; length];
    let mut offset = 0usize;
    while offset < length {
        let chunk = (length - offset).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(offset as u64, &mut bytes[offset..offset + chunk])
            .map_err(|error| io::Error::other(error.to_string()))?;
        offset += chunk;
    }
    Ok(bytes)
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
    let tensor = model
        .tensor("blk.0.attn_q.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    if tensor.descriptor().quantization != QuantizationType::Q4K {
        return Err(io::Error::other("frozen query projection is not Q4_K"));
    }
    let rows = 4_096usize;
    let mut weights = vec![0; rows * ROW_BYTES];
    tensor
        .read_into(0, &mut weights)
        .map_err(|error| io::Error::other(error.to_string()))?;

    let tokens = 128usize;
    let mut activation_values = Vec::with_capacity(tokens * COLUMNS);
    let mut encoded = Vec::with_capacity(tokens * COLUMNS / 32 * 48);
    for token in 0..tokens {
        let row: Vec<f32> = (0..COLUMNS)
            .map(|index| pseudo_random(0x1234_5678 + token as u64, index))
            .collect();
        encoded.extend(reference_quantize_prefill_activation(&row)?);
        activation_values.push(row);
    }

    let mut runner = NativeQ4GemmRunner::new()?;
    runner.load_weights(&weights)?;
    let native = runner.run(&encoded, rows, COLUMNS, tokens)?;

    // A 9.4 MB tensor repeated fits entirely in this board's 64 MB last-level cache, so the
    // rate below is a cache-resident rate. The feed-forward gate is measured after it as the
    // device-memory rate, because 33 MB across eight token groups streams 264 MB per launch.
    // Rate across shapes: more token tiles means more resident waves.
    for shape_tokens in [128usize, 256, 512, 1024] {
        let mut wide = Vec::with_capacity(shape_tokens * COLUMNS / 32 * 48);
        for token in 0..shape_tokens {
            let row: Vec<f32> = (0..COLUMNS)
                .map(|index| pseudo_random(0x1234_5678 + token as u64, index))
                .collect();
            wide.extend(reference_quantize_prefill_activation(&row)?);
        }
        let dispatches = 512u32;
        let elapsed = runner.benchmark(&wide, rows, COLUMNS, shape_tokens, dispatches)?;
        let operations = 2.0 * (rows * COLUMNS * shape_tokens) as f64 * f64::from(dispatches);
        println!(
            "q4_gemm_rate rows={rows} tokens={shape_tokens} workgroups={} wall_ms={:.4} tops={:.2}",
            rows / GEMM_ROWS_PER_WORKGROUP * (shape_tokens / GEMM_TOKENS_PER_TILE),
            elapsed.as_secs_f64() * 1.0e3,
            operations / elapsed.as_secs_f64() / 1.0e12,
        );
    }
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(&registry, "gguf-q4-k").map_err(io::Error::other)?)
            .map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)?;
    let blocks = rows
        .checked_mul(tokens)
        .and_then(|value| value.checked_mul(COLUMNS / 256))
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| io::Error::other("reference decode count overflow"))?;
    let blocks = u64::try_from(blocks).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks
            .checked_mul(144)
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?,
        output_elements: blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("reference output count overflow"))?,
    });
    let mut maximum_quantized_error = 0.0f32;
    let mut maximum_float_error = 0.0f32;
    let mut dot = 0.0f64;
    let mut left = 0.0f64;
    let mut right = 0.0f64;
    for token in 0..tokens {
        let encoded_token = &encoded[token * COLUMNS / 32 * 48..(token + 1) * COLUMNS / 32 * 48];
        for row in 0..rows {
            let weight_row = &weights[row * ROW_BYTES..(row + 1) * ROW_BYTES];
            let observed = native[token * rows + row];
            let quantized_reference = reference_from_quantized(
                &registry,
                &storage,
                &mut budget,
                weight_row,
                encoded_token,
            )?;
            let float_reference = q4_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                weight_row,
                &activation_values[token],
            )
            .map_err(io::Error::other)?;
            maximum_quantized_error =
                maximum_quantized_error.max((observed - quantized_reference).abs());
            maximum_float_error = maximum_float_error.max((observed - float_reference).abs());
            dot += f64::from(observed) * f64::from(float_reference);
            left += f64::from(observed) * f64::from(observed);
            right += f64::from(float_reference) * f64::from(float_reference);
        }
    }
    let cosine = dot / (left.sqrt() * right.sqrt());
    println!(
        "q4_gemm rows={rows} columns={COLUMNS} tokens={tokens} max_error_vs_quantized={maximum_quantized_error} max_error_vs_float={maximum_float_error} cosine_similarity={cosine}"
    );
    if maximum_quantized_error > 1.0e-2 {
        return Err(io::Error::other(
            "Q4_K matrix product disagrees with the identical-quantization CPU reference",
        ));
    }

    // Device-memory rate on the frozen feed-forward gate.
    let gate = model
        .tensor("blk.0.ffn_gate.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let gate_rows = 14_336usize;
    let gate_weights = read_full_tensor(gate)?;
    runner.load_weights(&gate_weights)?;
    for shape_tokens in [128usize, 512] {
        let mut wide = Vec::with_capacity(shape_tokens * COLUMNS / 32 * 48);
        for token in 0..shape_tokens {
            let row: Vec<f32> = (0..COLUMNS)
                .map(|index| pseudo_random(0x1234_5678 + token as u64, index))
                .collect();
            wide.extend(reference_quantize_prefill_activation(&row)?);
        }
        let dispatches = 128u32;
        let elapsed = runner.benchmark(&wide, gate_rows, COLUMNS, shape_tokens, dispatches)?;
        let operations = 2.0 * (gate_rows * COLUMNS * shape_tokens) as f64 * f64::from(dispatches);
        let weight_bytes =
            (gate_rows * ROW_BYTES * (shape_tokens / 64)) as f64 * f64::from(dispatches);
        println!(
            "q4_gemm_stream rows={gate_rows} tokens={shape_tokens} wall_ms={:.3} tops={:.2} weight_gigabytes_per_second={:.1}",
            elapsed.as_secs_f64() * 1.0e3,
            operations / elapsed.as_secs_f64() / 1.0e12,
            weight_bytes / elapsed.as_secs_f64() / 1.0e9,
        );
    }
    Ok(())
}
