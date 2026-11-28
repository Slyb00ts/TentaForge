// =============================================================================
// File: mlx_registry.rs
// Description: Holds the registry's `mlx-affine` decode to the reference's own MLX dequantization over random codes, scales and biases at every bits value, group and scale dtype, bit for bit.
// Example: cargo test -p tenta-reference --test mlx_registry
// =============================================================================

//! **Two readings of one format** (ADR-0002, ADR-0012 amendment of 2026-10-07). The registry
//! widens a scale and a bias to binary32 itself and sums `scale · q + bias` in exact integers,
//! rounded once by the shared lattice packer; the reference widens with its own `widen` and sums
//! in `f64` with a two-sum correction. Nothing is shared between the two but the bytes.
use tenta_quant::{
    AffineGroups, AffineInstance, BlockDecodeBudget, BlockDecodeLimits, NumericRegistry,
    RegisteredSemanticRef, decode_affine_groups, standard_alias,
};
use tenta_reference::mlx::{AFFINE_BITS, AFFINE_GROUPS, Affine, dequantize};
use tenta_reference::safetensors::{StoredType, widen};

/// SplitMix64: a fixed, seedable stream, so a failure names its inputs.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// One parameter's bits in `dtype`: one time in eight any bit pattern at all (NaN, infinities and
/// subnormals included); otherwise a random sign and mantissa at a biased exponent drawn from
/// `centre ± spread`, clamped into the format, so scales and biases meet at every alignment.
fn parameter(stream: &mut Stream, dtype: StoredType, centre: i64, spread: i64) -> u32 {
    let (exponent_bits, mantissa_bits) = match dtype {
        StoredType::F32 => (8, 23),
        StoredType::Bf16 => (8, 7),
        _ => (5, 10),
    };
    let width = 1 + exponent_bits + mantissa_bits;
    if stream.below(8) == 0 {
        return (stream.next() & ((1 << width) - 1)) as u32;
    }
    let top = (1_i64 << exponent_bits) - 2;
    let exponent = (centre + stream.below(2 * spread as u64 + 1) as i64 - spread).clamp(0, top);
    let mantissa = stream.next() & ((1 << mantissa_bits) - 1);
    let sign = stream.below(2);
    ((sign << (width - 1)) | ((exponent as u64) << mantissa_bits) | mantissa) as u32
}

fn bytes(dtype: StoredType, values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| match dtype {
            StoredType::F32 => value.to_le_bytes().to_vec(),
            _ => (*value as u16).to_le_bytes().to_vec(),
        })
        .collect()
}

/// **Every bits value, group and scale dtype, over random inputs: the registry's decode is the
/// reference's dequantization, bit for bit**, a NaN against a NaN (the registry's is the
/// canonical `0x7fc0_0000`).
///
/// Mutation caught: any rounding other than one rounding of the exact sum, a code read from the
/// wrong bits of the stream, a parameter widened wrongly, or a group's scale taken for its
/// neighbour's.
#[test]
fn mlx_affine_decodes_as_the_reference_dequantizes() {
    let registry = NumericRegistry::with_standard_formats().expect("registry");
    let reference = |name: &str| {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, name).expect("an alias"))
                .expect("an entry"),
        )
        .expect("a reference")
    };
    let family = reference("mlx-affine");
    let mut stream = Stream(0x6d6c_782d_6166_6669);
    let (rows, columns) = (4_usize, 512_usize);
    let mut compared = 0_usize;
    for (dtype, name, centre) in [
        (StoredType::F16, "fp16", 10_i64),
        (StoredType::Bf16, "bf16", 120),
        (StoredType::F32, "fp32", 120),
    ] {
        let parameter_scalar = reference(name);
        for bits in AFFINE_BITS {
            for group in AFFINE_GROUPS {
                let affine = Affine::new(bits, group).expect("an MLX setting");
                for round in 0..24 {
                    let words: Vec<u32> = (0..rows * affine.words_per_row(columns))
                        .map(|_| stream.next() as u32)
                        .collect();
                    let groups = rows * columns / group;
                    // Narrow spreads keep scale and bias close (cancellation and midpoints);
                    // wide ones reach the far alignment and the format's ends.
                    let spread = [2, 8, 40, 200][round % 4];
                    let scales: Vec<u32> = (0..groups)
                        .map(|_| parameter(&mut stream, dtype, centre, spread))
                        .collect();
                    let biases: Vec<u32> = (0..groups)
                        .map(|_| parameter(&mut stream, dtype, centre + i64::from(bits), spread))
                        .collect();
                    let (scale_bytes, bias_bytes) = (bytes(dtype, &scales), bytes(dtype, &biases));
                    let expected = dequantize(
                        &words,
                        &widen(dtype, &scale_bytes),
                        &widen(dtype, &bias_bytes),
                        affine,
                        rows,
                        columns,
                    )
                    .expect("the reference");
                    let codes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let mut decoded = vec![0_u32; rows * columns];
                    decode_affine_groups(
                        &registry,
                        &family,
                        AffineInstance {
                            bits: bits as u8,
                            group: group as u64,
                            parameter: &parameter_scalar,
                        },
                        AffineGroups {
                            codes: &codes,
                            scales: &scale_bytes,
                            biases: &bias_bytes,
                        },
                        &mut decoded,
                        &mut BlockDecodeBudget::new(BlockDecodeLimits {
                            blocks: u64::MAX,
                            input_bytes: u64::MAX,
                            output_elements: u64::MAX,
                        }),
                    )
                    .expect("the registry");
                    for (index, (ours, theirs)) in decoded.iter().zip(&expected).enumerate() {
                        let agrees = if theirs.is_nan() {
                            *ours == 0x7fc0_0000
                        } else {
                            *ours == theirs.to_bits()
                        };
                        assert!(
                            agrees,
                            "{name} {bits} bits group {group} round {round} value {index}: \
                             registry {ours:#010x}, reference {:#010x}",
                            theirs.to_bits()
                        );
                    }
                    compared += decoded.len();
                }
            }
        }
    }
    assert_eq!(compared, 3 * 6 * 3 * 24 * 2048);
}
