// =============================================================================
// File: inspect-bielik-payload.rs
// Description: Admits the exact Bielik file and decodes bounded Q4_K and Q6_K payload blocks.
// Example: cargo run -p tenta-model-runtime --example inspect-bielik-payload -- model.gguf
// =============================================================================

use std::env;
use std::io;
use tenta_model_formats::{FrozenGguf, FrozenModelProfile, GgufLimits, QuantizationType};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block,
    standard_alias,
};

fn main() -> io::Result<()> {
    let path = env::args().nth(1).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected the Bielik model path",
        )
    })?;
    let model = {
        let path = std::path::Path::new(&path).to_path_buf();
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

    let q4 = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    if q4.descriptor().quantization != QuantizationType::Q4K {
        return Err(io::Error::other("token embedding is not Q4_K"));
    }
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference = |name| -> Result<RegisteredSemanticRef, tenta_quant::NumericError> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(&registry, name)?)?)
    };
    let q4_storage = reference("gguf-q4-k").map_err(io::Error::other)?;
    let q6_storage = reference("gguf-q6-k").map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: 2,
        input_bytes: (Q4_K_BLOCK_BYTES + Q6_K_BLOCK_BYTES) as u64,
        output_elements: (2 * K_QUANT_ELEMENTS) as u64,
    });
    let mut q4_bytes = vec![0; Q4_K_BLOCK_BYTES];
    q4.read_into(0, &mut q4_bytes)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut q4_bits = [0_u32; K_QUANT_ELEMENTS];
    let q4_values: Vec<f32> = decode_block(
        &registry,
        &q4_storage,
        BlockInput {
            bytes: &q4_bytes,
            offset: 0,
            order: ScalarByteOrder::Little,
        },
        &mut q4_bits,
        &mut budget,
    )
    .map_err(io::Error::other)?
    .bits()
    .iter()
    .copied()
    .map(f32::from_bits)
    .collect();

    let q6 = model
        .tensor("output.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    if q6.descriptor().quantization != QuantizationType::Q6K {
        return Err(io::Error::other("output projection is not Q6_K"));
    }
    let mut q6_bytes = vec![0; Q6_K_BLOCK_BYTES];
    q6.read_into(0, &mut q6_bytes)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut q6_bits = [0_u32; K_QUANT_ELEMENTS];
    let q6_values: Vec<f32> = decode_block(
        &registry,
        &q6_storage,
        BlockInput {
            bytes: &q6_bytes,
            offset: 0,
            order: ScalarByteOrder::Little,
        },
        &mut q6_bits,
        &mut budget,
    )
    .map_err(io::Error::other)?
    .bits()
    .iter()
    .copied()
    .map(f32::from_bits)
    .collect();

    if q4_values
        .iter()
        .chain(&q6_values)
        .any(|value| !value.is_finite())
    {
        return Err(io::Error::other(
            "decoded block contains a non-finite value",
        ));
    }
    println!("profile={:?}", model.profile());
    println!("file_sha256={}", hex_digest(model.sha256()));
    print_range("q4_k", &q4_values);
    print_range("q6_k", &q6_values);
    println!("payload_read=bounded_same_descriptor");
    println!("validation=pass");
    Ok(())
}

fn print_range(name: &str, values: &[f32]) {
    let minimum = values.iter().copied().fold(f32::INFINITY, f32::min);
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    println!("{name}_elements={}", values.len());
    println!("{name}_min={minimum}");
    println!("{name}_max={maximum}");
}

fn hex_digest(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for byte in digest {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}
