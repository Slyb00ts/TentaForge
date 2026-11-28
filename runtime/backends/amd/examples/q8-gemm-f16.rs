// =============================================================================
// File: q8-gemm-f16.rs
// Description: Checks the gfx1201 Q8_0 half-precision matrix product against an exact CPU reference on the frozen Qwen 3.8 weights, then measures its rate.
// Example: cargo run -p tenta-backend-amd --features amd --example q8-gemm-f16
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::gemm::{
    MatrixWeightFormat, NativeQ4GemmRunner, half_bits, half_value, reference_half_activation_tile,
};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_reference::q8_0_row_dot;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}
/// A projection of the first full-attention block, which is where `Q8_0` first appears.
const TENSOR: &str = "blk.0.attn_qkv.weight";
const COLUMNS: usize = 5_120;
const ROWS: usize = 10_240;
/// The reference is exact and quadratic in rows, so it checks a slice; the rate uses the whole
/// projection, because eight workgroups would measure occupancy rather than the kernel.
const CHECKED_ROWS: usize = 1_024;
const BLOCK_BYTES: usize = 34;
const ROW_BYTES: usize = COLUMNS / 32 * BLOCK_BYTES;
const FORMAT: MatrixWeightFormat = MatrixWeightFormat::Q8_0Half;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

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

/// Splits the stored blocks into logical row-major planes for the runner to pack. The byte is
/// stored biased by 128 so that a single mask places it in the mantissa of a half whose exponent
/// seed reads back as `1152 + q`, which is exact for every value a signed byte can hold.
fn split_planes(stored: &[u8], rows: usize, columns: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks = columns / 32;
    let mut bytes = vec![0u8; rows * columns];
    let mut scales = vec![0u8; rows * blocks * 2];
    for row in 0..rows {
        for block in 0..blocks {
            let source = row * blocks * BLOCK_BYTES + block * BLOCK_BYTES;
            scales[(row * blocks + block) * 2..(row * blocks + block) * 2 + 2]
                .copy_from_slice(&stored[source..source + 2]);
            for element in 0..32 {
                bytes[row * columns + block * 32 + element] = stored[source + 2 + element] ^ 0x80;
            }
        }
    }
    (bytes, scales)
}

fn main() -> io::Result<()> {
    let model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::Qwen3827BQ4Km,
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
        .tensor(TENSOR)
        .map_err(|error| io::Error::other(error.to_string()))?;
    if tensor.descriptor().quantization != QuantizationType::Q8_0 {
        return Err(io::Error::other("the frozen projection is not Q8_0"));
    }
    let stored = read_bounded(&tensor, ROWS * ROW_BYTES)?;
    let (bytes, scales) = split_planes(&stored, ROWS, COLUMNS);

    let tokens = FORMAT.tokens_per_tile();
    let raw: Vec<Vec<f32>> = (0..tokens)
        .map(|token| {
            (0..COLUMNS)
                .map(|index| pseudo_random(0x51a8_3c00 + token as u64, index))
                .collect()
        })
        .collect();
    let encoded = reference_half_activation_tile(&raw, COLUMNS)?;
    let rounded: Vec<Vec<f32>> = raw
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| half_value(half_bits(*value)))
                .collect()
        })
        .collect();

    let mut runner = NativeQ4GemmRunner::for_format(FORMAT)?;
    runner.load_weight_planes(&bytes, &scales)?;
    let native = runner.run(&encoded, ROWS, COLUMNS, tokens)?;

    let registry =
        tenta_quant::NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let id = tenta_quant::standard_alias(&registry, "gguf-q8-0").map_err(io::Error::other)?;
    let storage =
        tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).map_err(io::Error::other)?)
            .map_err(io::Error::other)?;
    registry
        .require_standard_block_storage(&storage, "gguf-q8-0")
        .map_err(io::Error::other)?;
    let show = std::env::var_os("TF_SHOW").is_some();
    let compared_rows = tokens
        .checked_mul(CHECKED_ROWS)
        .and_then(|rows| rows.checked_add(if show { 6 } else { 0 }))
        .ok_or_else(|| io::Error::other("Q8 comparison rows overflow"))?;
    let blocks = u64::try_from(compared_rows)
        .map_err(io::Error::other)?
        .checked_mul((COLUMNS / 32) as u64)
        .ok_or_else(|| io::Error::other("Q8 comparison blocks overflow"))?;
    let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
        blocks,
        input_bytes: blocks
            .checked_mul(34)
            .ok_or_else(|| io::Error::other("Q8 input work overflow"))?,
        output_elements: blocks
            .checked_mul(32)
            .ok_or_else(|| io::Error::other("Q8 output work overflow"))?,
    });
    let mut maximum = 0.0f32;
    let mut dot = 0.0f64;
    let mut square_native = 0.0f64;
    let mut square_reference = 0.0f64;
    for (token, activation) in rounded.iter().enumerate() {
        for row in 0..CHECKED_ROWS {
            let expected = q8_0_row_dot(
                &registry,
                &storage,
                &mut budget,
                &stored[row * ROW_BYTES..(row + 1) * ROW_BYTES],
                activation,
            )
            .map_err(io::Error::other)?;
            let observed = native[token * ROWS + row];
            if !observed.is_finite() || !expected.is_finite() {
                return Err(io::Error::other(format!(
                    "Q8_0 comparison produced a non-finite value at token {token}, row {row}: native={observed}, reference={expected}"
                )));
            }
            maximum = maximum.max((observed - expected).abs());
            dot += f64::from(observed) * f64::from(expected);
            square_native += f64::from(observed) * f64::from(observed);
            square_reference += f64::from(expected) * f64::from(expected);
        }
    }
    if show {
        for row in 0..6 {
            let expected = q8_0_row_dot(
                &registry,
                &storage,
                &mut budget,
                &stored[row * ROW_BYTES..(row + 1) * ROW_BYTES],
                &rounded[0],
            )
            .map_err(io::Error::other)?;
            println!("  row={row} native={} reference={expected}", native[row]);
        }
    }
    let cosine = dot / (square_native.sqrt() * square_reference.sqrt());
    println!(
        "q8_gemm_f16 rows={ROWS} columns={COLUMNS} tokens={tokens} max_error_vs_exact={maximum} cosine_similarity={cosine}"
    );
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if !maximum.lt(&5.0e-2) || !cosine.is_finite() || cosine < 0.999_99 {
        return Err(io::Error::other(
            "the Q8_0 matrix product disagrees with the exact CPU reference",
        ));
    }

    for shape_tokens in [tokens, tokens * 2, tokens * 4] {
        let wide: Vec<Vec<f32>> = (0..shape_tokens)
            .map(|token| {
                (0..COLUMNS)
                    .map(|index| pseudo_random(0x51a8_3c00 + token as u64, index))
                    .collect()
            })
            .collect();
        let wide_encoded = reference_half_activation_tile(&wide, COLUMNS)?;
        let dispatches = 512u32;
        let elapsed = runner.benchmark(&wide_encoded, ROWS, COLUMNS, shape_tokens, dispatches)?;
        let operations =
            2.0 * ROWS as f64 * COLUMNS as f64 * shape_tokens as f64 * f64::from(dispatches);
        // the weight stream is what a single-token step is bound by, so report it too
        let weight_bytes = (ROWS * COLUMNS) as f64 * 1.0625 * f64::from(dispatches);
        println!(
            "q8_gemm_f16_rate rows={ROWS} tokens={shape_tokens} wall_ms={:.3} tops={:.2} weight_gbs={:.1}",
            elapsed.as_secs_f64() * 1.0e3,
            operations / elapsed.as_secs_f64() / 1.0e12,
            weight_bytes / elapsed.as_secs_f64() / 1.0e9,
        );
    }
    Ok(())
}
