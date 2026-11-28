// =============================================================================
// File: q6-gemm-f16.rs
// Description: Checks the gfx1201 Q6_K half-precision matrix product against an exact CPU reference on the frozen Bielik feed-forward contraction, then measures its prefill rate against the integer kernel.
// Example: cargo run -p tenta-backend-amd --features amd --example q6-gemm-f16
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::gemm::{
    MatrixWeightFormat, NativeQ4GemmRunner, half_bits, half_value,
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
const ROW_BYTES: usize = COLUMNS / 256 * 210;
/// Which width of the product this run checks. The wide tile by default; `TF_GEMM_TILE=32` and `=16`
/// take the two narrower ones, which are the shapes a batched decode step of a few requests runs on
/// and therefore the shapes that have to answer the same.
fn format_from_environment() -> MatrixWeightFormat {
    match std::env::var("TF_GEMM_TILE").as_deref() {
        Ok("32") => MatrixWeightFormat::Q6KHalfT32,
        Ok("16") => MatrixWeightFormat::Q6KHalfT16,
        _ => MatrixWeightFormat::Q6KHalf,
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

// `half_bits` and `half_value` are not written here. They were, twice — once in this file and
// once in its sibling — and both copies carried the two defects the shared one was repaired for:
// a rounding carry merged into the exponent field with `|` instead of being added, and a saturated
// exponent decoded as a large finite number instead of an infinity or a NaN. Both copies sat on
// *both* sides of this example's own comparison, so the expected value was wrong in exactly the way
// the written value was and the two agreed. One conversion, in the crate this example links.

/// Packs activations into the lane-major tile the half-precision kernel reads. One 512-byte
/// tile holds the sixteen tokens of a group for one 16-element contraction step, ordered so that
/// lane `l` finds its sixteen bytes at `16 * l`.
///
/// Within a lane the eight values are stored as `0, 2, 1, 3, 4, 6, 5, 7`. That is the order a
/// single mask over a packed-nibble word produces, and matching it here removes a byte shuffle
/// from every weight word of both matrix kernels.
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
    let rows = 1_024usize;
    let weights = read_bounded(&tensor, rows * ROW_BYTES)?;

    let tokens = format_from_environment().tokens_per_tile();
    let raw: Vec<Vec<f32>> = (0..tokens)
        .map(|token| {
            (0..COLUMNS)
                .map(|index| pseudo_random(0x1234_5678 + token as u64, index))
                .collect()
        })
        .collect();
    let encoded = encode_activations(&raw, COLUMNS);
    let rounded: Vec<Vec<f32>> = raw
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| half_value(half_bits(*value)))
                .collect()
        })
        .collect();

    let mut runner = NativeQ4GemmRunner::for_format(format_from_environment())?;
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
    let mut maximum = 0.0f32;
    let mut dot = 0.0f64;
    let mut square_native = 0.0f64;
    let mut square_reference = 0.0f64;
    for (token, activation) in rounded.iter().enumerate() {
        for row in 0..rows {
            let expected = q6_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                &weights[row * ROW_BYTES..(row + 1) * ROW_BYTES],
                activation,
            )
            .map_err(io::Error::other)?;
            let observed = native[token * rows + row];
            maximum = maximum.max((observed - expected).abs());
            dot += f64::from(observed) * f64::from(expected);
            square_native += f64::from(observed) * f64::from(observed);
            square_reference += f64::from(expected) * f64::from(expected);
        }
    }
    let cosine = dot / (square_native.sqrt() * square_reference.sqrt());
    println!(
        "q6_gemm_f16 rows={rows} columns={COLUMNS} tokens={tokens} max_error_vs_exact={maximum} cosine_similarity={cosine}"
    );
    // A structural probe deliberately breaks the numerics to isolate one cost, so it reports the
    // rate without the correctness gate. Never set this when recording a result.
    let probing = std::env::var_os("TF_STRUCTURAL_PROBE").is_some();
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if !probing && (!maximum.lt(&2.0e-2) || !cosine.is_finite() || cosine < 0.999_99) {
        return Err(io::Error::other(
            "Q6_K half-precision matrix product disagrees with the exact CPU reference",
        ));
    }

    // The rate needs enough row blocks to fill the board, so it runs over the whole contraction
    // rather than the slice the exact CPU check can afford.
    let rate_rows = 4_096usize;
    let wide_weights = read_bounded(&tensor, rate_rows * ROW_BYTES)?;
    runner.load_weights(&wide_weights)?;
    for shape_tokens in [64usize, 128, 256] {
        let wide_raw: Vec<Vec<f32>> = (0..shape_tokens)
            .map(|token| {
                (0..COLUMNS)
                    .map(|index| pseudo_random(0x1234_5678 + token as u64, index))
                    .collect()
            })
            .collect();
        let wide = encode_activations(&wide_raw, COLUMNS);
        let dispatches = 128u32;
        let elapsed = runner.benchmark(&wide, rate_rows, COLUMNS, shape_tokens, dispatches)?;
        let operations = 2.0 * (rate_rows * COLUMNS * shape_tokens) as f64 * f64::from(dispatches);
        println!(
            "q6_gemm_f16_rate rows={rate_rows} tokens={shape_tokens} wall_ms={:.3} tops={:.2}",
            elapsed.as_secs_f64() * 1.0e3,
            operations / elapsed.as_secs_f64() / 1.0e12,
        );
    }
    Ok(())
}
