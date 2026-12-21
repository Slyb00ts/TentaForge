// =============================================================================
// File: lib.rs
// Description: Independent CPU reference operations used by differential conformance tests.
// Example: FillU32Case::new(256, 7, 1)?.evaluate()
// =============================================================================
#![forbid(unsafe_code)]

use std::fmt;

pub mod bielik;
pub mod dspine;
pub mod embeddinggemma2;
pub mod gguf;
pub mod llama;
pub mod mlx;
pub mod muse_glimmer;
pub mod mxfp4;
pub mod nemochonk;
pub mod olmoe;
pub mod onnx;
pub mod q8;
pub mod qwen;
pub mod qwen3;
pub mod qwen35;
pub mod qwen4_exp;
pub mod qwen4_exp_gguf;
pub mod qwen4_exp_stream;
pub mod safetensors;
pub mod vits;
pub mod w4a8;

use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS,
};

use tenta_quant::{
    BlockDecodeBudget, BlockInput, NumericError, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block,
};

pub const MAX_REFERENCE_ELEMENTS: usize = 1_048_576;
pub const BIELIK_QUERY_HEADS: usize = 32;
pub const BIELIK_KV_HEADS: usize = 8;
pub const BIELIK_HEAD_ELEMENTS: usize = 128;
pub const BIELIK_MAX_CONTEXT: usize = 16_384;

pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, ReferenceError> {
    validate_pair(input, weight)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(ReferenceError::InvalidEpsilon);
    }
    validate_finite(input)?;
    validate_finite(weight)?;

    let squared_sum = input.iter().fold(0.0f32, |sum, value| sum + value * value);
    if !squared_sum.is_finite() {
        return Err(ReferenceError::NonFiniteOutput);
    }
    let inverse_rms = (squared_sum / input.len() as f32 + epsilon).sqrt().recip();
    let output = input
        .iter()
        .zip(weight)
        .map(|(value, scale)| value * inverse_rms * scale)
        .collect();
    validate_output(output)
}

pub fn residual_add(left: &[f32], right: &[f32]) -> Result<Vec<f32>, ReferenceError> {
    validate_pair(left, right)?;
    validate_finite(left)?;
    validate_finite(right)?;
    let output = left
        .iter()
        .zip(right)
        .map(|(left, right)| left + right)
        .collect();
    validate_output(output)
}

pub fn gated_silu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, ReferenceError> {
    validate_pair(gate, up)?;
    validate_finite(gate)?;
    validate_finite(up)?;
    let output = gate
        .iter()
        .zip(up)
        .map(|(gate, up)| (gate / (1.0 + (-gate).exp())) * up)
        .collect();
    validate_output(output)
}

pub fn rotary_interleaved(
    input: &[f32],
    position: u32,
    frequency_base: f32,
) -> Result<Vec<f32>, ReferenceError> {
    validate_elements(input)?;
    if !input.len().is_multiple_of(2) {
        return Err(ReferenceError::OddRotaryDimension(input.len()));
    }
    if !frequency_base.is_finite() || frequency_base <= 0.0 {
        return Err(ReferenceError::InvalidFrequencyBase);
    }
    validate_finite(input)?;

    let dimension = input.len() as f32;
    let mut output = Vec::with_capacity(input.len());
    for (pair_index, pair) in input.as_chunks::<2>().0.iter().enumerate() {
        let frequency = frequency_base.powf(-((2 * pair_index) as f32) / dimension);
        let angle = position as f32 * frequency;
        let (sin, cos) = angle.sin_cos();
        output.push(pair[0] * cos - pair[1] * sin);
        output.push(pair[0] * sin + pair[1] * cos);
    }
    validate_output(output)
}

pub fn q4_k_row_dot(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    blocks: &[u8],
    input: &[f32],
) -> Result<f32, ReferenceError> {
    quantized_row_dot(
        registry,
        storage,
        ("gguf-q4-k", Q4_K_BLOCK_BYTES),
        blocks,
        input,
        |block, output| {
            decode_block(
                registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                output,
                budget,
            )?;
            Ok(())
        },
    )
}

/// A `Q5_K` row: the published layout (`d`, `dmin`, twelve packed bytes of scales and minima,
/// 32 bytes of fifth bits, 128 of low nibbles), 176 bytes a block of 256.
pub fn q5_k_row_dot(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    blocks: &[u8],
    input: &[f32],
) -> Result<f32, ReferenceError> {
    quantized_row_dot(
        registry,
        storage,
        ("gguf-q5-k", gguf::Q5_K_BLOCK_BYTES),
        blocks,
        input,
        |block, output| {
            decode_block(
                registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                output,
                budget,
            )?;
            Ok(())
        },
    )
}

pub fn q6_k_row_dot(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    blocks: &[u8],
    input: &[f32],
) -> Result<f32, ReferenceError> {
    quantized_row_dot(
        registry,
        storage,
        ("gguf-q6-k", Q6_K_BLOCK_BYTES),
        blocks,
        input,
        |block, output| {
            decode_block(
                registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                output,
                budget,
            )?;
            Ok(())
        },
    )
}

/// A `Q8_0` row. The block covers thirty-two elements rather than the two hundred and fifty-six a
/// k-quant covers, so the row length this accepts is a different multiple.
pub fn q8_0_row_dot(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    blocks: &[u8],
    input: &[f32],
) -> Result<f32, ReferenceError> {
    validate_elements(input)?;
    validate_finite(input)?;
    if !input.len().is_multiple_of(Q8_0_ELEMENTS) {
        return Err(ReferenceError::InvalidQuantizedRowElements(input.len()));
    }
    let expected_bytes = (input.len() / Q8_0_ELEMENTS)
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or(ReferenceError::SizeOverflow)?;
    if blocks.len() != expected_bytes {
        return Err(ReferenceError::InvalidQuantizedRowBytes {
            expected: expected_bytes,
            actual: blocks.len(),
        });
    }
    registry.require_standard_block_storage(storage, "gguf-q8-0")?;
    let mut sum = 0.0f32;
    for (block, values) in blocks
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(input.as_chunks::<Q8_0_ELEMENTS>().0.iter())
    {
        let mut output = [0_u32; Q8_0_ELEMENTS];
        let decoded = decode_block(
            registry,
            storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            budget,
        )?;
        for (weight, value) in decoded.bits().iter().zip(values) {
            let weight = f32::from_bits(*weight);
            sum += weight * value;
        }
        if !sum.is_finite() {
            return Err(ReferenceError::NonFiniteOutput);
        }
    }
    Ok(sum)
}

pub fn grouped_query_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    context: usize,
) -> Result<Vec<f32>, ReferenceError> {
    let query_elements = BIELIK_QUERY_HEADS * BIELIK_HEAD_ELEMENTS;
    let kv_elements = context
        .checked_mul(BIELIK_KV_HEADS * BIELIK_HEAD_ELEMENTS)
        .ok_or(ReferenceError::SizeOverflow)?;
    if query.len() != query_elements
        || keys.len() != kv_elements
        || values.len() != kv_elements
        || context == 0
        || context > BIELIK_MAX_CONTEXT
    {
        return Err(ReferenceError::InvalidAttentionShape);
    }
    validate_finite(query)?;
    validate_finite(keys)?;
    validate_finite(values)?;
    let mut output = vec![0.0f32; query_elements];
    let mut scores = vec![0.0f32; context];
    let scale = (BIELIK_HEAD_ELEMENTS as f32).sqrt().recip();
    for query_head in 0..BIELIK_QUERY_HEADS {
        let kv_head = query_head / (BIELIK_QUERY_HEADS / BIELIK_KV_HEADS);
        let query_offset = query_head * BIELIK_HEAD_ELEMENTS;
        for (position, score) in scores.iter_mut().enumerate() {
            let key_offset = (position * BIELIK_KV_HEADS + kv_head) * BIELIK_HEAD_ELEMENTS;
            *score = query[query_offset..query_offset + BIELIK_HEAD_ELEMENTS]
                .iter()
                .zip(&keys[key_offset..key_offset + BIELIK_HEAD_ELEMENTS])
                .fold(0.0f32, |sum, (query, key)| sum + query * key)
                * scale;
        }
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denominator = scores
            .iter_mut()
            .map(|score| {
                *score = (*score - maximum).exp();
                *score
            })
            .sum::<f32>();
        for element in 0..BIELIK_HEAD_ELEMENTS {
            let weighted = scores
                .iter()
                .enumerate()
                .fold(0.0f32, |sum, (position, score)| {
                    let value_offset =
                        (position * BIELIK_KV_HEADS + kv_head) * BIELIK_HEAD_ELEMENTS;
                    sum + score * values[value_offset + element]
                });
            output[query_offset + element] = weighted / denominator;
        }
    }
    validate_output(output)
}

pub(crate) fn quantized_row_dot(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    profile: (&str, usize),
    blocks: &[u8],
    input: &[f32],
    mut decode: impl FnMut(&[u8], &mut [u32; K_QUANT_ELEMENTS]) -> Result<(), ReferenceError>,
) -> Result<f32, ReferenceError> {
    validate_elements(input)?;
    validate_finite(input)?;
    if !input.len().is_multiple_of(K_QUANT_ELEMENTS) {
        return Err(ReferenceError::InvalidQuantizedRowElements(input.len()));
    }
    let expected_bytes = (input.len() / K_QUANT_ELEMENTS)
        .checked_mul(profile.1)
        .ok_or(ReferenceError::SizeOverflow)?;
    if blocks.len() != expected_bytes {
        return Err(ReferenceError::InvalidQuantizedRowBytes {
            expected: expected_bytes,
            actual: blocks.len(),
        });
    }
    registry.require_standard_block_storage(storage, profile.0)?;
    let mut sum = 0.0f32;
    for (block, values) in blocks
        .chunks_exact(profile.1)
        .zip(input.as_chunks::<K_QUANT_ELEMENTS>().0.iter())
    {
        let mut weights = [0_u32; K_QUANT_ELEMENTS];
        decode(block, &mut weights)?;
        for (weight, value) in weights.iter().zip(values) {
            sum += f32::from_bits(*weight) * value;
        }
        if !sum.is_finite() {
            return Err(ReferenceError::NonFiniteOutput);
        }
    }
    Ok(sum)
}

fn validate_pair(left: &[f32], right: &[f32]) -> Result<(), ReferenceError> {
    validate_elements(left)?;
    if left.len() != right.len() {
        return Err(ReferenceError::MismatchedElementCounts {
            left: left.len(),
            right: right.len(),
        });
    }
    Ok(())
}

fn validate_elements(values: &[f32]) -> Result<(), ReferenceError> {
    if values.is_empty() || values.len() > MAX_REFERENCE_ELEMENTS {
        return Err(ReferenceError::InvalidElementCount(values.len()));
    }
    Ok(())
}

fn validate_finite(values: &[f32]) -> Result<(), ReferenceError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ReferenceError::NonFiniteInput);
    }
    Ok(())
}

fn validate_output(values: Vec<f32>) -> Result<Vec<f32>, ReferenceError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ReferenceError::NonFiniteOutput);
    }
    Ok(values)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillU32Case {
    elements: usize,
    value: u32,
    seed: u64,
}

impl FillU32Case {
    pub fn new(elements: usize, value: u32, seed: u64) -> Result<Self, ReferenceError> {
        if elements == 0 || elements > MAX_REFERENCE_ELEMENTS {
            return Err(ReferenceError::InvalidElementCount(elements));
        }
        Ok(Self {
            elements,
            value,
            seed,
        })
    }

    pub const fn elements(self) -> usize {
        self.elements
    }

    pub const fn value(self) -> u32 {
        self.value
    }

    pub const fn seed(self) -> u64 {
        self.seed
    }

    pub fn canonical_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        bytes.extend_from_slice(b"tentaforge.fill_u32.v1\0");
        bytes.extend_from_slice(&(self.elements as u64).to_le_bytes());
        bytes.extend_from_slice(&self.value.to_le_bytes());
        bytes.extend_from_slice(&self.seed.to_le_bytes());
        bytes
    }

    pub fn evaluate(self) -> Vec<u32> {
        vec![self.value; self.elements]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceError {
    InvalidElementCount(usize),
    MismatchedElementCounts { left: usize, right: usize },
    InvalidEpsilon,
    OddRotaryDimension(usize),
    InvalidFrequencyBase,
    InvalidQuantizedRowElements(usize),
    InvalidQuantizedRowBytes { expected: usize, actual: usize },
    InvalidAttentionShape,
    NonFiniteInput,
    NonFiniteOutput,
    SizeOverflow,
    Numeric(NumericError),
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidElementCount(elements) => {
                write!(formatter, "invalid reference element count: {elements}")
            }
            _ => write!(formatter, "{self:?}"),
        }
    }
}

impl std::error::Error for ReferenceError {}

impl From<NumericError> for ReferenceError {
    fn from(error: NumericError) -> Self {
        Self::Numeric(error)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn q8_rows_keep_shape_precedence_and_share_real_read_budget() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("identity"))
                    .expect("entry"),
            )
            .expect("reference")
        };
        let storage = reference("gguf-q8-0");
        let wrong = reference("gguf-q4-0");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 2,
            input_bytes: 68,
            output_elements: 64,
        });
        let mut bytes = [1_u8; 34];
        bytes[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        assert_eq!(
            q8_0_row_dot(&registry, &wrong, &mut budget, &bytes, &[1.0]),
            Err(ReferenceError::InvalidQuantizedRowElements(1))
        );
        assert_eq!(
            q8_0_row_dot(&registry, &wrong, &mut budget, &bytes, &[f32::NAN; 32]),
            Err(ReferenceError::NonFiniteInput)
        );
        assert_eq!(
            q8_0_row_dot(&registry, &wrong, &mut budget, &[0; 35], &[1.0; 32]),
            Err(ReferenceError::InvalidQuantizedRowBytes {
                expected: 34,
                actual: 35
            })
        );
        assert_eq!(
            q8_0_row_dot(&registry, &wrong, &mut budget, &bytes, &[1.0; 32]),
            Err(ReferenceError::Numeric(NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::InvalidReferenceAssociation
            )))
        );
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (0, 0, 0)
        );
        for _ in 0..2 {
            assert_eq!(
                q8_0_row_dot(&registry, &storage, &mut budget, &bytes, &[1.0; 32]),
                Ok(32.0)
            );
        }
        assert_eq!(
            q8_0_row_dot(&registry, &storage, &mut budget, &bytes, &[1.0; 32]),
            Err(ReferenceError::Numeric(NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::BlockLimit
            )))
        );
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 68, 64)
        );
    }

    #[test]
    fn k_rows_preserve_refusal_order_and_share_budget_across_profiles() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("identity"))
                    .expect("entry"),
            )
            .expect("reference")
        };
        let q4 = reference("gguf-q4-k");
        let q6 = reference("gguf-q6-k");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 2,
            input_bytes: 354,
            output_elements: 512,
        });
        let before = budget;
        let q4_bytes = [0_u8; Q4_K_BLOCK_BYTES];
        let q6_bytes = [0_u8; Q6_K_BLOCK_BYTES];
        assert_eq!(
            q4_k_row_dot(&registry, &q6, &mut budget, &q4_bytes, &[1.0]),
            Err(ReferenceError::InvalidQuantizedRowElements(1))
        );
        assert_eq!(
            q4_k_row_dot(&registry, &q6, &mut budget, &q4_bytes, &[f32::NAN; 256]),
            Err(ReferenceError::NonFiniteInput)
        );
        assert_eq!(
            q4_k_row_dot(&registry, &q6, &mut budget, &[0; 145], &[1.0; 256]),
            Err(ReferenceError::InvalidQuantizedRowBytes {
                expected: 144,
                actual: 145
            })
        );
        assert_eq!(
            q4_k_row_dot(&registry, &q6, &mut budget, &q4_bytes, &[1.0; 256]),
            Err(ReferenceError::Numeric(NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::InvalidReferenceAssociation
            )))
        );
        assert_eq!(budget, before);
        assert_eq!(
            q4_k_row_dot(&registry, &q4, &mut budget, &q4_bytes, &[1.0; 256]),
            Ok(0.0)
        );
        assert_eq!(
            q6_k_row_dot(&registry, &q6, &mut budget, &q6_bytes, &[1.0; 256]),
            Ok(0.0)
        );
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 354, 512)
        );
        let exhausted = budget;
        assert_eq!(
            q4_k_row_dot(&registry, &q4, &mut budget, &q4_bytes, &[1.0; 256]),
            Err(ReferenceError::Numeric(NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::BlockLimit
            )))
        );
        assert_eq!(budget, exhausted);
    }

    #[test]
    fn k_rows_refuse_a_changed_body_under_the_original_identity() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("identity"))
                    .expect("entry"),
            )
            .expect("reference")
        };
        let q4 = reference("gguf-q4-k");
        let q5 = reference("gguf-q5-k");
        let changed = tenta_quant::RegisteredSemantic::new(
            q4.id().clone(),
            tenta_quant::SemanticBody::BlockStorage(
                registry
                    .resolve_block_storage(&q5)
                    .expect("real Q5 body")
                    .clone(),
            ),
        );
        let changed_ref = RegisteredSemanticRef::of(&changed).expect("changed full body");
        let mut isolated = NumericRegistry::new();
        for name in ["fp16", "fp32"] {
            isolated
                .register(
                    registry
                        .resolve(reference(name).id())
                        .expect("dependency")
                        .clone(),
                )
                .expect("register dependency");
        }
        isolated
            .register(changed)
            .expect("genuinely registered same-name different body");
        for selected in [&registry, &isolated] {
            let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                blocks: 1,
                input_bytes: 144,
                output_elements: 256,
            });
            let before = budget;
            assert!(
                matches!(q4_k_row_dot(selected, &changed_ref, &mut budget, &[0; 144], &[1.0; 256]),
                Err(ReferenceError::Numeric(NumericError::SemanticBodyConflict { id })) if id.as_ref() == q4.id())
            );
            assert_eq!(budget, before);
        }
    }

    #[test]
    fn k_nonfinite_storage_refuses_after_an_actual_registered_block_read() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&tenta_quant::standard_alias(&registry, "gguf-q6-k").expect("identity"))
                .expect("entry"),
        )
        .expect("reference");
        for scale in [0x7c00_u16, 0x7e01] {
            let mut bytes = [0_u8; Q6_K_BLOCK_BYTES];
            bytes[192..208].fill(1);
            bytes[208..].copy_from_slice(&scale.to_le_bytes());
            let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                blocks: 1,
                input_bytes: 210,
                output_elements: 256,
            });
            assert_eq!(
                q6_k_row_dot(&registry, &storage, &mut budget, &bytes, &[1.0; 256]),
                Err(ReferenceError::NonFiniteOutput)
            );
            assert_eq!(
                (
                    budget.blocks(),
                    budget.input_bytes(),
                    budget.output_elements()
                ),
                (1, 210, 256)
            );
        }
    }

    #[test]
    fn q8_nonfinite_storage_refuses_after_one_real_block_read() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&tenta_quant::standard_alias(&registry, "gguf-q8-0").expect("identity"))
                .expect("entry"),
        )
        .expect("reference");
        for scale in [0x7c00_u16, 0x7e01] {
            let mut bytes = [1_u8; 34];
            bytes[..2].copy_from_slice(&scale.to_le_bytes());
            let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                blocks: 1,
                input_bytes: 34,
                output_elements: 32,
            });
            assert_eq!(
                q8_0_row_dot(&registry, &storage, &mut budget, &bytes, &[1.0; 32]),
                Err(ReferenceError::NonFiniteOutput)
            );
            assert_eq!(
                (
                    budget.blocks(),
                    budget.input_bytes(),
                    budget.output_elements()
                ),
                (1, 34, 32)
            );
        }
    }

    use super::*;

    /// `ADR-0002` rests on this crate being independent of every backend: the second layer of the
    /// correctness profile compares a backend against this reference, and a comparison of something
    /// with itself measures nothing. So the manifest is read rather than remembered, and any
    /// dependency on anything under `runtime/backends/` fails the build's test run.
    ///
    /// The check is one-directional on purpose. A backend may depend on this crate in its *tests* —
    /// that is what a differential test is — and `tenta-backend-cpu` does. What may never happen is
    /// this crate depending on a backend, in any section of its manifest, including dev.
    #[test]
    fn reference_has_no_dependency_on_any_backend() {
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("the crate can read its own manifest");

        let mut section = String::new();
        let mut dependencies = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                section = line.to_owned();
                continue;
            }
            if section.contains("dependencies")
                && !line.is_empty()
                && !line.starts_with('#')
                && let Some((name, value)) = line.split_once('=')
            {
                // `sha2.workspace = true` names `sha2`.
                let name = name.trim().split('.').next().unwrap_or_default();
                dependencies.push((section.clone(), name.to_owned(), value.trim().to_owned()));
            }
        }

        for (_, name, value) in &dependencies {
            assert!(
                !name.contains("backend"),
                "the reference must not depend on `{name}`: it would stop being independent of                  what it is the reference for"
            );
            assert!(
                !value.contains("backends/"),
                "the reference must not path-depend on anything under runtime/backends/: `{name}`"
            );
        }
        // Stronger than the pattern list and true today, so assert the whole set rather than only
        // the shapes somebody thought of.
        // The library depends on the registry and, since TF-P02-080 S3, on
        // `tenta-execution-artifact` for the decoded `onnx-graph` head structure only (contract
        // 4.1: the codec, never an executor). The one dev-dependency is `sha2`, which the
        // `qwen3-cpu-reference` example uses to name the model it ran in its output header
        // (TF-P02-079 review, LOW-1); no library code can reach it. Since TF-P02-080 S6-A
        // (decision S6-14) it also depends on `tenta-numerics` for `tenta-exp` v1, a numeric
        // primitive fixed by its contract, not a backend's execution code.
        let names = |wanted: &str| {
            dependencies
                .iter()
                .filter(|(section, _, _)| section == wanted)
                .map(|(_, name, _)| name.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names("[dependencies]"),
            vec!["tenta-quant", "tenta-execution-artifact", "tenta-numerics"],
            "the reference grew a dependency nobody in TF-P02-028 or TF-P02-080 asked for"
        );
        // `tenta-test-models` (2026-11-28) names where a test finds a model file; it has no
        // dependency and computes nothing, so it carries nothing of a backend here.
        assert_eq!(
            names("[dev-dependencies]"),
            vec!["tenta-test-models", "sha2"],
            "the reference grew a dev-dependency nobody asked for"
        );
        assert_eq!(
            dependencies.len(),
            5,
            "a dependency section other than the two above: {dependencies:?}"
        );
    }

    #[test]
    fn fill_u32_produces_the_exact_shape_and_value() {
        let case = FillU32Case::new(4, 0xa5a5_5a5a, 7).expect("valid case");
        assert_eq!(case.evaluate(), vec![0xa5a5_5a5a; 4]);
    }

    #[test]
    fn canonical_bytes_change_with_every_case_field() {
        let base = FillU32Case::new(4, 7, 11).expect("valid case");
        assert_ne!(
            base.canonical_bytes(),
            FillU32Case::new(5, 7, 11)
                .expect("valid case")
                .canonical_bytes()
        );
        assert_ne!(
            base.canonical_bytes(),
            FillU32Case::new(4, 8, 11)
                .expect("valid case")
                .canonical_bytes()
        );
        assert_ne!(
            base.canonical_bytes(),
            FillU32Case::new(4, 7, 12)
                .expect("valid case")
                .canonical_bytes()
        );
    }

    #[test]
    fn invalid_element_counts_are_rejected() {
        assert_eq!(
            FillU32Case::new(0, 0, 0),
            Err(ReferenceError::InvalidElementCount(0))
        );
        assert_eq!(
            FillU32Case::new(MAX_REFERENCE_ELEMENTS + 1, 0, 0),
            Err(ReferenceError::InvalidElementCount(
                MAX_REFERENCE_ELEMENTS + 1
            ))
        );
    }

    #[test]
    fn rms_norm_matches_a_hand_calculated_vector() {
        let output = rms_norm(&[3.0, 4.0], &[2.0, 0.5], 1.0).expect("valid RMS norm");
        let inverse_rms = (13.5f32).sqrt().recip();
        assert_eq!(output, vec![6.0 * inverse_rms, 2.0 * inverse_rms]);
    }

    #[test]
    fn residual_and_gated_silu_match_scalar_definitions() {
        assert_eq!(
            residual_add(&[1.0, -2.0], &[3.0, 5.0]).expect("valid residual"),
            vec![4.0, 3.0]
        );
        let output = gated_silu(&[0.0, 1.0], &[7.0, 2.0]).expect("valid gated SiLU");
        assert_eq!(output[0], 0.0);
        assert_eq!(output[1], 2.0 / (1.0 + (-1.0f32).exp()));
    }

    #[test]
    fn rotary_is_identity_at_position_zero() {
        let input = [1.0, 2.0, -3.0, 4.0];
        assert_eq!(
            rotary_interleaved(&input, 0, 10_000.0).expect("valid rotary"),
            input
        );
    }

    #[test]
    fn rotary_interleaved_uses_adjacent_complex_pairs() {
        let output = rotary_interleaved(&[1.0, 0.0, 0.0, 1.0], 1, 1.0).expect("valid rotary");
        assert!((output[0] - 0.540_302_3).abs() < 1e-6);
        assert!((output[1] - 0.841_470_96).abs() < 1e-6);
        assert!((output[2] + 0.841_470_96).abs() < 1e-6);
        assert!((output[3] - 0.540_302_3).abs() < 1e-6);
    }

    #[test]
    fn q4_k_row_dot_matches_a_hand_encoded_block() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&tenta_quant::standard_alias(&registry, "gguf-q4-k").expect("identity"))
                .expect("entry"),
        )
        .expect("reference");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 1,
            input_bytes: Q4_K_BLOCK_BYTES as u64,
            output_elements: K_QUANT_ELEMENTS as u64,
        });
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(1);
        block[12..16].fill(0x11);
        block[16..].fill(0x21);
        assert_eq!(
            q4_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                &block,
                &[1.0; K_QUANT_ELEMENTS]
            )
            .expect("valid Q4_K row"),
            128.0
        );
    }

    #[test]
    fn q6_k_row_dot_matches_a_hand_encoded_block() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&tenta_quant::standard_alias(&registry, "gguf-q6-k").expect("identity"))
                .expect("entry"),
        )
        .expect("reference");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 1,
            input_bytes: Q6_K_BLOCK_BYTES as u64,
            output_elements: K_QUANT_ELEMENTS as u64,
        });
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        block[..64].fill(0x21);
        block[64..128].fill(0x43);
        block[192..208].fill(1);
        block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        assert_eq!(
            q6_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                &block,
                &[1.0; K_QUANT_ELEMENTS]
            )
            .expect("valid Q6_K row"),
            -7_552.0
        );
    }

    #[test]
    fn grouped_query_attention_repeats_each_value_head_at_context_one() {
        let query = vec![0.25; BIELIK_QUERY_HEADS * BIELIK_HEAD_ELEMENTS];
        let keys = vec![0.5; BIELIK_KV_HEADS * BIELIK_HEAD_ELEMENTS];
        let values: Vec<f32> = (0..BIELIK_KV_HEADS * BIELIK_HEAD_ELEMENTS)
            .map(|index| index as f32)
            .collect();
        let output = grouped_query_attention(&query, &keys, &values, 1).expect("valid attention");
        for query_head in 0..BIELIK_QUERY_HEADS {
            let kv_head = query_head / 4;
            assert_eq!(
                &output[query_head * BIELIK_HEAD_ELEMENTS..(query_head + 1) * BIELIK_HEAD_ELEMENTS],
                &values[kv_head * BIELIK_HEAD_ELEMENTS..(kv_head + 1) * BIELIK_HEAD_ELEMENTS]
            );
        }
    }

    #[test]
    fn operator_boundaries_fail_closed() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&tenta_quant::standard_alias(&registry, "gguf-q4-k").expect("identity"))
                .expect("entry"),
        )
        .expect("reference");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 1,
            input_bytes: Q4_K_BLOCK_BYTES as u64,
            output_elements: K_QUANT_ELEMENTS as u64,
        });
        assert_eq!(
            residual_add(&[1.0], &[1.0, 2.0]),
            Err(ReferenceError::MismatchedElementCounts { left: 1, right: 2 })
        );
        assert_eq!(
            rms_norm(&[1.0], &[1.0], 0.0),
            Err(ReferenceError::InvalidEpsilon)
        );
        assert_eq!(
            rotary_interleaved(&[1.0], 0, 10_000.0),
            Err(ReferenceError::OddRotaryDimension(1))
        );
        assert_eq!(
            q4_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                &[0; Q4_K_BLOCK_BYTES],
                &[1.0]
            ),
            Err(ReferenceError::InvalidQuantizedRowElements(1))
        );
        assert_eq!(
            gated_silu(&[f32::NAN], &[1.0]),
            Err(ReferenceError::NonFiniteInput)
        );
    }
}
