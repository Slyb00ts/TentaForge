// =============================================================================
// File: q5-gemm-f16.rs
// Description: Checks the gfx1201 Q5_K half-precision matrix products (wide, 32- and 16-token tiles) against the registry's own Q5_K decode on a real Q5_K tensor, then measures their rate.
// Example: cargo run --release -p tenta-backend-amd --features amd --example q5-gemm-f16
// =============================================================================

//! **The first new GPU format of TF-P02-079.** `Q5_K` is decoded on the CPU by the one
//! `NumericRegistry` every reference in this tree uses (`gguf-q5-k`), and that decode is the exact
//! answer here: every weight is reconstructed in `f32`, every activation is rounded to half
//! precision exactly as the device reads it, and the products are summed in `f64`. The device folds
//! the scale and the minimum into a half-precision operand, so the comparison is a tolerance — the
//! same `max |error| < 2e-2` and `cosine ≥ 0.99999` the `Q4_K` and `Q6_K` products are held to.
//!
//! The tensor is the feed-forward gate of the first block of Jina embeddings v5 (`Q5_K`, 1024 columns,
//! 3072 rows), read through the frozen-profile road. `TF_GEMM_TILE=32` or `16` checks a narrow tile.

use std::io;
use tenta_backend_amd::kernels::gemm::{
    MatrixWeightFormat, NativeQ4GemmRunner, half_bits, half_value,
};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, standard_alias,
};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/jina-v5-small-retrieval-Q5_K_M.gguf")
}
const TENSOR: &str = "blk.0.ffn_gate.weight";
const COLUMNS: usize = 1_024;
const ROWS: usize = 3_072;
const BLOCK_BYTES: usize = 176;
const ROW_BYTES: usize = COLUMNS / 256 * BLOCK_BYTES;

fn format_from_environment() -> MatrixWeightFormat {
    match std::env::var("TF_GEMM_TILE").as_deref() {
        Ok("32") => MatrixWeightFormat::Q5KHalfT32,
        Ok("16") => MatrixWeightFormat::Q5KHalfT16,
        _ => MatrixWeightFormat::Q5KHalf,
    }
}

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

/// The lane-major activation tile the half-precision products read; the layout is the `Q4_K`
/// product's, which this program body shares. See `examples/q4-gemm-f16.rs`.
fn encode_activations(tokens: &[Vec<f32>], columns: usize) -> Vec<u8> {
    let superblocks = columns / 256;
    let mut bytes = vec![0u8; tokens.len() * columns * 2];
    for (token, values) in tokens.iter().enumerate() {
        let group = token / 16;
        let within = token % 16;
        for superblock in 0..superblocks {
            for sub in 0..8 {
                for step in 0..2 {
                    let tile = ((group * superblocks + superblock) * 8 + sub) * 2 + step;
                    for slot in 0..16 {
                        let lane = slot / 8 * 16 + within;
                        let column = superblock * 256 + sub * 32 + step * 16 + slot;
                        const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
                        let offset = tile * 512 + lane * 16 + ORDER[slot % 8] * 2;
                        bytes[offset..offset + 2]
                            .copy_from_slice(&half_bits(values[column]).to_le_bytes());
                    }
                }
            }
        }
    }
    bytes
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

/// Every weight of the tensor, decoded by the registry's `gguf-q5-k`.
fn decode_rows(weights: &[u8]) -> io::Result<Vec<f32>> {
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(&registry, "gguf-q5-k").map_err(io::Error::other)?)
            .map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)?;
    registry
        .require_standard_block_storage(&storage, "gguf-q5-k")
        .map_err(io::Error::other)?;
    let blocks = (weights.len() / BLOCK_BYTES) as u64;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks * BLOCK_BYTES as u64,
        output_elements: blocks * 256,
    });
    let mut values = Vec::with_capacity(weights.len() / BLOCK_BYTES * 256);
    for block in weights.as_chunks::<BLOCK_BYTES>().0 {
        let mut bits = [0_u32; 256];
        decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut bits,
            &mut budget,
        )
        .map_err(io::Error::other)?;
        values.extend(bits.iter().map(|word| f32::from_bits(*word)));
    }
    Ok(values)
}

fn main() -> io::Result<()> {
    let model = {
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            model_file().into(),
            FrozenModelProfile::JinaV5SmallQ5Km,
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
            tenta_model_formats::FrozenOutcome::Interrupted(_) => {
                return Err(io::Error::other("GGUF read interrupted"));
            }
        }
    };
    let tensor = model
        .tensor(TENSOR)
        .map_err(|error| io::Error::other(error.to_string()))?;
    if tensor.descriptor().quantization != QuantizationType::Q5K {
        return Err(io::Error::other(format!("{TENSOR} is not Q5_K")));
    }
    let weights = read_bounded(&tensor, ROWS * ROW_BYTES)?;
    let decoded = decode_rows(&weights)?;

    let format = format_from_environment();
    let tokens = format.tokens_per_tile();
    let raw: Vec<Vec<f32>> = (0..tokens)
        .map(|token| {
            (0..COLUMNS)
                .map(|index| pseudo_random(0x5eed_0005 + token as u64, index))
                .collect()
        })
        .collect();
    let encoded = encode_activations(&raw, COLUMNS);

    let mut runner = NativeQ4GemmRunner::for_format(format)?;
    runner.load_weights(&weights)?;
    let native = runner.run(&encoded, ROWS, COLUMNS, tokens)?;

    let mut maximum = 0.0f64;
    let mut dot = 0.0f64;
    let mut square_native = 0.0f64;
    let mut square_reference = 0.0f64;
    for (token, activation) in raw.iter().enumerate() {
        for row in 0..ROWS {
            let expected: f64 = decoded[row * COLUMNS..(row + 1) * COLUMNS]
                .iter()
                .zip(activation)
                .map(|(weight, value)| {
                    f64::from(*weight) * f64::from(half_value(half_bits(*value)))
                })
                .sum();
            let observed = f64::from(native[token * ROWS + row]);
            maximum = maximum.max((observed - expected).abs());
            dot += observed * expected;
            square_native += observed * observed;
            square_reference += expected * expected;
        }
    }
    let cosine = dot / (square_native.sqrt() * square_reference.sqrt());
    println!(
        "q5_gemm_f16 format={format:?} tensor={TENSOR} rows={ROWS} columns={COLUMNS} tokens={tokens} \
         max_error_vs_exact={maximum:.6} cosine_similarity={cosine:.9}"
    );
    if !maximum.lt(&2.0e-2) || !cosine.is_finite() || cosine < 0.999_99 {
        return Err(io::Error::other(
            "the Q5_K product disagrees with the registry's exact decode",
        ));
    }

    let dispatches = 512u32;
    let elapsed = runner.benchmark(&encoded, ROWS, COLUMNS, tokens, dispatches)?;
    println!(
        "q5_gemm_f16_rate rows={ROWS} tokens={tokens} wall_ms={:.3} weight_gb_s={:.1}",
        elapsed.as_secs_f64() * 1.0e3,
        (ROWS * ROW_BYTES) as f64 * f64::from(dispatches) / elapsed.as_secs_f64() / 1.0e9
    );
    Ok(())
}
