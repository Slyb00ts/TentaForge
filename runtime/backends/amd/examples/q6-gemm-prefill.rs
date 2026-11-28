// =============================================================================
// File: q6-gemm-prefill.rs
// Description: Checks the gfx1201 Q6_K INT8 WMMA matrix product against an exact CPU reference on the frozen Bielik feed-forward projection, then measures its prefill rate.
// Example: cargo run -p tenta-backend-amd --features amd --example q6-gemm-prefill
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::gemm::{
    GEMM_ROWS_PER_WORKGROUP, GEMM_TOKENS_PER_TILE, MatrixWeightFormat, NativeQ4GemmRunner,
    Q6_BLOCK_BYTES, reference_quantize_prefill_activation,
};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, NumericRegistry, RegisteredSemanticRef, standard_alias,
};
use tenta_reference::q6_k_row_dot;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/bielik-11b-Q4_K_M.gguf")
}
/// `blk.0.ffn_down.weight` contracts the feed-forward width back to the model width.
const COLUMNS: usize = 14_336;
const ROW_BYTES: usize = COLUMNS / 256 * Q6_BLOCK_BYTES;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

/// Exact CPU product over the same quantized activations the device consumes, so a mismatch
/// is a kernel defect rather than activation quantization error.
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
    q6_k_row_dot(registry, storage, budget, weight_row, &dequantized).map_err(io::Error::other)
}

/// Reads a byte range through the bounded payload window, which admits a limited span per call.
fn read_bounded(payload: &TensorPayload<'_>, length: usize) -> io::Result<Vec<u8>> {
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
        .tensor("blk.0.ffn_down.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    if tensor.descriptor().quantization != QuantizationType::Q6K {
        return Err(io::Error::other(
            "frozen feed-forward contraction is not Q6_K",
        ));
    }
    let rows = 256usize;
    let weights = read_bounded(&tensor, rows * ROW_BYTES)?;

    let tokens = GEMM_TOKENS_PER_TILE;
    let mut encoded = Vec::with_capacity(tokens * COLUMNS / 32 * 48);
    for token in 0..tokens {
        let row: Vec<f32> = (0..COLUMNS)
            .map(|index| pseudo_random(0x0f1e_2d3c + token as u64, index))
            .collect();
        encoded.extend(reference_quantize_prefill_activation(&row)?);
    }

    let mut runner = NativeQ4GemmRunner::for_format(MatrixWeightFormat::Q6K)?;
    runner.load_weights(&weights)?;
    let native = runner.run(&encoded, rows, COLUMNS, tokens)?;

    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(&registry, "gguf-q6-k").map_err(io::Error::other)?)
            .map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)?;
    let blocks = rows
        .checked_mul(tokens)
        .and_then(|value| value.checked_mul(COLUMNS / 256))
        .and_then(|value| value.checked_mul(1))
        .ok_or_else(|| io::Error::other("reference decode count overflow"))?;
    let blocks = u64::try_from(blocks).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks
            .checked_mul(210)
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?,
        output_elements: blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("reference output count overflow"))?,
    });
    let mut maximum_error = 0.0f32;
    let mut dot_native = 0.0f64;
    let mut dot_reference = 0.0f64;
    let mut square_native = 0.0f64;
    let mut square_reference = 0.0f64;
    for token in 0..tokens {
        let encoded_token = &encoded[token * COLUMNS / 32 * 48..(token + 1) * COLUMNS / 32 * 48];
        for row in 0..rows {
            let expected = reference_from_quantized(
                &registry,
                &storage,
                &mut budget,
                &weights[row * ROW_BYTES..(row + 1) * ROW_BYTES],
                encoded_token,
            )?;
            let observed = native[token * rows + row];
            maximum_error = maximum_error.max((observed - expected).abs());
            dot_native += f64::from(observed) * f64::from(expected);
            square_native += f64::from(observed) * f64::from(observed);
            square_reference += f64::from(expected) * f64::from(expected);
            dot_reference += f64::from(expected);
        }
    }
    let cosine = dot_native / (square_native.sqrt() * square_reference.sqrt());
    println!(
        "q6_gemm rows={rows} columns={COLUMNS} tokens={tokens} max_error_vs_quantized={maximum_error} cosine_similarity={cosine} reference_sum={dot_reference}"
    );
    if maximum_error > 1.0e-2 || !cosine.is_finite() || cosine < 0.999_99 {
        return Err(io::Error::other(
            "Q6_K matrix product disagrees with the identical-quantization CPU reference",
        ));
    }

    // Rate over a resident tile: the whole 4,096-row contraction is 11.5 MB of Q6_K weights.
    let rate_rows = 4_096usize;
    let wide_weights = read_bounded(&tensor, rate_rows * ROW_BYTES)?;
    runner.load_weights(&wide_weights)?;
    for shape_tokens in [128usize, 256, 512] {
        let mut wide = Vec::with_capacity(shape_tokens * COLUMNS / 32 * 48);
        for token in 0..shape_tokens {
            let row: Vec<f32> = (0..COLUMNS)
                .map(|index| pseudo_random(0x0f1e_2d3c + token as u64, index))
                .collect();
            wide.extend(reference_quantize_prefill_activation(&row)?);
        }
        let dispatches = 128u32;
        let elapsed = runner.benchmark(&wide, rate_rows, COLUMNS, shape_tokens, dispatches)?;
        let operations = 2.0 * (rate_rows * COLUMNS * shape_tokens) as f64 * f64::from(dispatches);
        println!(
            "q6_gemm_rate rows={rate_rows} tokens={shape_tokens} workgroups={} wall_ms={:.3} tops={:.2}",
            rate_rows / GEMM_ROWS_PER_WORKGROUP * (shape_tokens / GEMM_TOKENS_PER_TILE),
            elapsed.as_secs_f64() * 1.0e3,
            operations / elapsed.as_secs_f64() / 1.0e12,
        );
    }
    Ok(())
}
