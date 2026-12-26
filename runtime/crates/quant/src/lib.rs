// =============================================================================
// File: lib.rs
// Description: Registered bounded block reconstruction and lossless scalar storage,
//              with element types, generative storage descriptors, the versioned semantic registry,
//              `QuantSpec` and the operator contract.
// Example: NumericRegistry::with_standard_formats()?; decode_block(&registry, &storage, input, &mut output, &mut budget)?
// =============================================================================
#![forbid(unsafe_code)]

//! `quant` declares numeric contracts and reconstructs registered storage through one producer.
//! Block references carry a complete semantic identity and one explicit operation decode budget.
//! Standalone FP16 conversion is also used by the state codec.
//!
//! The numeric contract rules are:
//!
//! - a format name is a registry entry resolved to a descriptor, never a variant of an enum, so a
//!   format nobody has invented yet costs no source change and an unknown one is a refusal;
//! - storage, compute and accumulator are three separate types, and a format may only be used in a
//!   role it declared — which is why TF32 is a compute type and cannot be stored;
//! - a numeric contract is data — rounding, saturation, `NaN`, infinity and subnormal behaviour,
//!   accumulator, reduction order, `fast math`, tolerance, determinism and RNG semantics — and
//!   `Deterministic` without batch invariance or a strategy that stands in for it is refused.
//!
//! What is deliberately **not** here: anything about the encoding of a request's state. The key and
//! value cache, the convolution state and the recurrent matrices have their own schema, profile,
//! instance and policy, and a weight `QuantSpec` must never imply any of them.
//!
//! Numeric modules carry the workspace lint rules for input-path code. The standalone FP16
//! conversion remains available to the state codec without adding a separate block decoder.

macro_rules! numeric_module {
    ($name:ident) => {
        #[cfg_attr(
            not(test),
            deny(
                clippy::unwrap_used,
                clippy::expect_used,
                clippy::panic,
                clippy::indexing_slicing
            )
        )]
        pub mod $name;
    };
}

numeric_module!(canonical);
numeric_module!(contract);
numeric_module!(descriptor);
numeric_module!(element);
numeric_module!(error);
numeric_module!(quant_spec);
numeric_module!(registry);
numeric_module!(scalar);
numeric_module!(block);
numeric_module!(codebook);
numeric_module!(grid_facts);
numeric_module!(encode);
numeric_module!(ggml_blocks);
numeric_module!(packed_lanes);
numeric_module!(affine);
numeric_module!(token_int8);
numeric_module!(block_int16);
numeric_module!(coarse_rows);
numeric_module!(short_codes);

pub use contract::{
    BackendId, BatchingStrategy, DeterminismDeclaration, ErrorTolerance, ExecutionFingerprint,
    ExecutionMode, FastMathAllowances, FastMathPolicy, InfinityBehaviour, KernelVersion,
    NanBehaviour, NumericContract, NumericContractDraft, ParallelTopology, ReductionOrderPolicy,
    RngResumePolicy, RngSemantics, RngStreamId, ShapeClassId, SubnormalBehaviour,
};
pub use descriptor::{
    BlockShape, ExponentDescriptor, NumericCodeDescriptor, NumericRole, NumericRoleSet,
    NumericSignedness, NumericStorageDescriptor, NumericStorageDescriptorDraft, RoundingMode,
    SaturationMode, ScaleDescriptor, ScaleLayout, ZeroPointMode,
};
pub use element::{
    ComplexType, CustomTypeId, ElementType, FloatType, IntegerType, ResolvedElement, element_digest,
};
pub use error::{
    ContractDefect, DescriptorDefect, MissingSemanticElement, NumericError, NumericResult,
    ScalarDecodeDefect, TripleDefect,
};
pub use quant_spec::{
    AccumulatorType, ComputeType, QuantSpec, QuantSpecDraft, QuantSpecId, StorageType,
};
pub use registry::{
    AlgorithmicSemantics, CustomSemantics, CustomSemanticsDeclaration, EffectDeclaration,
    LoweringRule, NumericFormat, NumericRegistry, RegisteredSemantic, RegisteredSemanticId,
    RegisteredSemanticRef, STANDARD_FORMAT_ALIASES, STANDARD_NAMESPACE, SemanticBody, SemanticKind,
    SemanticName, SemanticNamespace, SemanticVersion, format_schema_hash, standard_alias,
    standard_encoding_code,
};

pub use scalar::{
    DecodedScalar, ScalarBits, ScalarByteOrder, ScalarDecodeBudget, ScalarDecodeLimits,
    ScalarInput, decode_scalar,
};

pub use encode::{encode_q8_0_block, f32_to_fp16};
pub use token_int8::{
    Q4kRunsRefusal, TOKEN_INT8_MOST, TOKEN_INT8_SCALE_FLOOR, q4_k_one_run, q4_k_plane_runs,
    q4_k_run_dot, q4_k_runs_int8_product, quantize_token_int8, token_int8_code, token_int8_scale,
};

pub use ggml_blocks::{
    Q4_0_ELEMENTS, Q4_K_SUB_BLOCK_ELEMENTS, Q4_K_SUB_BLOCKS, Q4kTerms, decode_q4_0_block,
    decode_q4_k_block, q4_k_block_terms, q4_k_code,
};

pub use block::BlockGridMultiplier;
pub use block::BlockIntegerParameters;
pub use block::BlockMaskLookup;
pub use block::BlockScaleLookupLimits;
pub use block::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, BlockProfileLimits, BlockReconstruction,
    BlockStorageDraft, BlockStorageSemantics, DecodedBlock, IntegerCodeTransform,
    block_schema_hash, decode_block, decode_separated_block,
};
pub use error::{BlockDecodeDefect, BlockProfileDefect};

pub use affine::{
    AffineFamilyDraft, AffineFamilySemantics, AffineGroups, AffineInstance,
    affine_family_schema_hash, decode_affine_groups,
};
pub use error::AffineFamilyDefect;

pub const K_QUANT_ELEMENTS: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q6_K_BLOCK_BYTES: usize = 210;
/// `Q5_K`: `d`, `dmin`, twelve packed bytes of six-bit scales and minima, 32 bytes of fifth bits
/// and 128 bytes of low nibbles — 176 bytes a block of 256.
pub const Q5_K_BLOCK_BYTES: usize = 176;
/// `Q8_0` is not a k-quant: thirty-two values share one half-precision scale and each keeps a whole
/// signed byte, so a block is thirty-four bytes and carries no minimum.
pub const Q8_0_ELEMENTS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    if exponent == 0 {
        let magnitude = (mantissa as f32) * f32::from_bits((127 - 24) << 23);
        if sign == 0 { magnitude } else { -magnitude }
    } else if exponent == 0x1f {
        f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13))
    } else {
        f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_conversion_covers_normal_subnormal_and_special_values() {
        assert_eq!(fp16_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_to_f32(0xbc00), -1.0);
        assert_eq!(fp16_to_f32(0x0001), f32::from_bits((127 - 24) << 23));
        assert!(fp16_to_f32(0x7c00).is_infinite());
        assert!(fp16_to_f32(0x7fff).is_nan());
    }

    #[test]
    fn q8_0_hand_encoded_block_decodes_exactly() {
        let registry = NumericRegistry::with_standard_formats().expect("original registry");
        let id = standard_alias(&registry, "gguf-q8-0").expect("original Q8 ID");
        let storage = RegisteredSemanticRef::of(registry.resolve(&id).expect("Q8 body"))
            .expect("full reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 2,
            input_bytes: 68,
            output_elements: 64,
        });
        let mut block = [0u8; Q8_0_BLOCK_BYTES];
        // scale one half, so every decoded value is the signed byte halved and exact
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for (index, slot) in block[2..].iter_mut().enumerate() {
            *slot = (index as i32 - 16) as i8 as u8;
        }
        let mut output = [0_u32; Q8_0_ELEMENTS];
        let decoded = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("thirty-four bytes");
        let decoded: Vec<f32> = decoded.bits().iter().copied().map(f32::from_bits).collect();
        for (index, value) in decoded.iter().enumerate() {
            assert_eq!(*value, (index as f32 - 16.0) * 0.5);
        }
        // the extremes of a signed byte, which is where a sign error would show
        block[2] = 0x80;
        block[3] = 0x7f;
        let mut output = [0_u32; Q8_0_ELEMENTS];
        let decoded = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("thirty-four bytes");
        let decoded: Vec<f32> = decoded.bits().iter().copied().map(f32::from_bits).collect();
        assert_eq!(decoded[0], -64.0);
        assert_eq!(decoded[1], 63.5);
    }

    #[test]
    fn q8_0_refuses_a_short_range_and_reads_a_block_inside_a_trailing_buffer() {
        let registry = NumericRegistry::with_standard_formats().expect("original registry");
        let id = standard_alias(&registry, "gguf-q8-0").expect("Q8 ID");
        let storage =
            RegisteredSemanticRef::of(registry.resolve(&id).expect("Q8 body")).expect("reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: 34,
            output_elements: 32,
        });
        let before = budget;
        let mut output = [0xdead_beef; Q8_0_ELEMENTS];
        assert_eq!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &[0; Q8_0_BLOCK_BYTES - 1],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut budget
            )
            .err(),
            Some(NumericError::BlockDecode(
                BlockDecodeDefect::RangeOutOfBounds
            ))
        );
        assert_eq!(budget, before);
        assert_eq!(output, [0xdead_beef; Q8_0_ELEMENTS]);
        let mut larger = [0_u8; Q4_K_BLOCK_BYTES];
        larger[37..39].copy_from_slice(&0x3800_u16.to_le_bytes());
        larger[39] = 0x80;
        let decoded = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &larger,
                offset: 37,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("one explicit block range in a larger source");
        assert_eq!(decoded.bits().first(), Some(&(-64.0_f32).to_bits()));
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (1, 34, 32)
        );
    }

    #[test]
    fn q4_k_hand_encoded_block_decodes_exactly() {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(1);
        block[12..16].fill(0x11);
        block[16..].fill(0x21);
        let registry = NumericRegistry::with_standard_formats().expect("original registry");
        let id = standard_alias(&registry, "gguf-q4-k").expect("original K identity");
        let storage = RegisteredSemanticRef::of(registry.resolve(&id).expect("K body"))
            .expect("full reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: Q4_K_BLOCK_BYTES as u64,
            output_elements: K_QUANT_ELEMENTS as u64,
        });
        let mut output = [0_u32; K_QUANT_ELEMENTS];
        let decoded = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("registered K block");
        let values: Vec<f32> = decoded.bits().iter().copied().map(f32::from_bits).collect();
        for group in 0..4 {
            assert_eq!(&values[group * 64..group * 64 + 32], &[0.0; 32]);
            assert_eq!(&values[group * 64 + 32..group * 64 + 64], &[1.0; 32]);
        }
    }

    #[test]
    fn q6_k_hand_encoded_block_decodes_exactly() {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        block[..64].fill(0x21);
        block[64..128].fill(0x43);
        block[192..208].fill(1);
        block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        let registry = NumericRegistry::with_standard_formats().expect("original registry");
        let id = standard_alias(&registry, "gguf-q6-k").expect("original K identity");
        let storage = RegisteredSemanticRef::of(registry.resolve(&id).expect("K body"))
            .expect("full reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: Q6_K_BLOCK_BYTES as u64,
            output_elements: K_QUANT_ELEMENTS as u64,
        });
        let mut output = [0_u32; K_QUANT_ELEMENTS];
        let decoded = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("registered K block");
        let values: Vec<f32> = decoded.bits().iter().copied().map(f32::from_bits).collect();
        assert_eq!(values[0], -31.0);
        assert_eq!(values[32], -31.0);
        assert_eq!(values[64], -30.0);
        assert_eq!(values[96], -30.0);
        assert_eq!(values[128], -29.0);
        assert_eq!(values[160], -29.0);
        assert_eq!(values[192], -28.0);
        assert_eq!(values[224], -28.0);
    }

    #[test]
    fn k_blocks_refuse_short_spans_and_read_contained_trailing_storage() {
        let registry = NumericRegistry::with_standard_formats().expect("original registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&standard_alias(&registry, name).expect("K identity"))
                    .expect("K entry"),
            )
            .expect("full reference")
        };
        let q4 = reference("gguf-q4-k");
        let q6 = reference("gguf-q6-k");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: Q6_K_BLOCK_BYTES as u64,
            output_elements: K_QUANT_ELEMENTS as u64,
        });
        let before = budget;
        let mut output = [0xdead_beef; K_QUANT_ELEMENTS];
        assert_eq!(
            decode_block(
                &registry,
                &q4,
                BlockInput {
                    bytes: &[0; Q4_K_BLOCK_BYTES - 1],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut budget,
            )
            .err(),
            Some(NumericError::BlockDecode(
                BlockDecodeDefect::RangeOutOfBounds
            ))
        );
        assert_eq!(output, [0xdead_beef; K_QUANT_ELEMENTS]);
        assert_eq!(budget, before);
        let mut bytes = [0_u8; Q6_K_BLOCK_BYTES + 1];
        bytes[Q6_K_BLOCK_BYTES] = 0xff;
        let decoded = decode_block(
            &registry,
            &q6,
            BlockInput {
                bytes: &bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("contained block with trailing backing storage");
        assert_eq!(decoded.bits(), &[0x8000_0000; K_QUANT_ELEMENTS]);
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

#[cfg(test)]
mod numeric_tests {
    use super::*;
    use tenta_core_types::{ContentHash, SchemaId};

    fn registry() -> NumericRegistry {
        NumericRegistry::with_standard_formats().expect("the standard formats are consistent")
    }

    fn alias(registry: &NumericRegistry, name: &str) -> RegisteredSemanticId {
        standard_alias(registry, name).expect("a standard alias")
    }

    fn digest(domain: &str, seed: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::new(domain, 1).expect("canonical schema name"),
            [seed; 32],
        )
    }

    fn semantic_name(text: &str) -> SemanticName {
        SemanticName::new(text).expect("canonical name")
    }

    fn quant_draft(
        registry: &NumericRegistry,
        storage: &str,
        compute: &str,
        accumulator: &str,
    ) -> QuantSpecDraft {
        QuantSpecDraft {
            storage: alias(registry, storage),
            compute: alias(registry, compute),
            accumulator: alias(registry, accumulator),
            group_size: None,
            scale_layout: ScaleLayout::PerTensor,
            zero_point: ZeroPointMode::Absent,
            block_shape: None,
            rounding: RoundingMode::NearestTiesToEven,
            saturation: SaturationMode::Saturate,
        }
    }

    #[test]
    fn tf32_is_not_a_storage_type() {
        let registry = registry();
        let tf32 = alias(&registry, "tf32");

        // Compute: legal. That is the only role the entry declares, and it is the only role TF32
        // has ever had.
        let compute = ComputeType::resolve(tf32.clone(), &registry).expect("tf32 computes");
        assert_eq!(compute.id(), &tf32);
        assert_eq!(
            compute
                .descriptor(&registry)
                .expect("the entry resolves")
                .storage_bits(),
            19
        );

        // Storage: refused, and the refusal names the role rather than the format, so the same
        // mechanism holds for every compute-only format that comes later.
        assert_eq!(
            StorageType::resolve(tf32.clone(), &registry),
            Err(NumericError::RoleNotDeclared {
                id: Box::new(tf32.clone()),
                role: NumericRole::Storage
            })
        );
        assert_eq!(
            AccumulatorType::resolve(tf32.clone(), &registry),
            Err(NumericError::RoleNotDeclared {
                id: Box::new(tf32.clone()),
                role: NumericRole::Accumulator
            })
        );

        // And a quantization spec cannot smuggle it in through the storage field either.
        let mut draft = quant_draft(&registry, "fp32", "fp32", "fp32");
        draft.storage = tf32.clone();
        assert_eq!(
            QuantSpec::validate(draft, &registry),
            Err(NumericError::RoleNotDeclared {
                id: Box::new(tf32),
                role: NumericRole::Storage
            })
        );

        // The same three calls with a format that declared all three roles all succeed, so the
        // refusal above is about the declaration and not about the calls.
        let fp32 = alias(&registry, "fp32");
        assert!(StorageType::resolve(fp32.clone(), &registry).is_ok());
        assert!(ComputeType::resolve(fp32.clone(), &registry).is_ok());
        assert!(AccumulatorType::resolve(fp32, &registry).is_ok());
    }

    #[test]
    fn format_alias_resolves_through_registry() {
        let mut registry = registry();

        // Every standard alias resolves to a descriptor. The names are read from the one list the
        // registry itself is checked against, so this sweep cannot fall behind the registry: a
        // format added to one and not the other stops `with_standard_formats` from building.
        assert!(STANDARD_FORMAT_ALIASES.contains(&"fp64"));
        for name in STANDARD_FORMAT_ALIASES {
            let id = alias(&registry, name);
            if matches!(
                *name,
                "ggml-iq4-literal-codebook"
                    | "ggml-iq2-xxs-grid"
                    | "ggml-iq2-xs-grid"
                    | "ggml-iq2-s-grid"
                    | "ggml-iq3-xxs-grid"
                    | "ggml-iq3-s-grid"
                    | "ggml-iq1-grid"
                    | "ggml-iq-sign-mask"
                    | "ggml-q1-literal-codebook"
                    | "ggml-tq1-literal-grid"
                    | "ggml-fp4-literal-codebook"
                    | "ggml-mxfp4-scale-codebook"
                    | "ggml-nvfp4-scale-codebook"
                    | "ocp-e4m3-literal-codebook"
                    | "ocp-e8m0-scale-codebook"
            ) {
                let reference =
                    RegisteredSemanticRef::of(registry.resolve(&id).expect("literal entry"))
                        .expect("literal reference");
                assert!(matches!(
                    registry.resolve_format(&id),
                    Err(NumericError::SemanticKindMismatch {
                        expected: SemanticKind::NumericFormat,
                        found: SemanticKind::LiteralCodebook,
                        ..
                    })
                ));
                let book = registry
                    .resolve_literal_codebook(&reference)
                    .expect("typed table");
                assert_eq!(
                    book.roles(),
                    &NumericRoleSet::new(&[NumericRole::Storage]).expect("storage role")
                );
                continue;
            }
            if matches!(
                *name,
                "gguf-q4-0"
                    | "gguf-q5-0"
                    | "gguf-q8-0"
                    | "gguf-q4-1"
                    | "gguf-q5-1"
                    | "gguf-q4-k"
                    | "gguf-q5-k"
                    | "gguf-q6-k"
                    | "gguf-q2-k"
                    | "gguf-q3-k"
                    | "gguf-iq4-nl"
                    | "gguf-iq4-xs"
                    | "gguf-iq2-xxs"
                    | "gguf-iq2-xs"
                    | "gguf-iq2-s"
                    | "gguf-iq3-xxs"
                    | "gguf-iq3-s"
                    | "gguf-iq1-s"
                    | "gguf-iq1-m"
                    | "gguf-q1-0"
                    | "gguf-q2-0"
                    | "gguf-tq2-0"
                    | "gguf-tq1-0"
                    | "gguf-mxfp4"
                    | "gguf-nvfp4"
                    | "mlx-mxfp4"
                    | "mlx-nvfp4"
                    | "mlx-mxfp8"
            ) {
                let reference =
                    RegisteredSemanticRef::of(registry.resolve(&id).expect("block entry"))
                        .expect("block reference");
                let block = registry
                    .resolve_block_storage(&reference)
                    .expect("typed block body");
                assert_eq!(
                    block.roles(),
                    &NumericRoleSet::new(&[NumericRole::Storage]).expect("storage role")
                );
                assert!(matches!(
                    registry.resolve_format(&id),
                    Err(NumericError::SemanticKindMismatch {
                        expected: SemanticKind::NumericFormat,
                        found: SemanticKind::BlockStorage,
                        ..
                    })
                ));
            } else if *name == "mlx-affine" {
                let reference =
                    RegisteredSemanticRef::of(registry.resolve(&id).expect("family entry"))
                        .expect("family reference");
                assert_eq!(
                    registry
                        .resolve_affine_family(&reference)
                        .expect("typed family body")
                        .roles(),
                    &NumericRoleSet::new(&[NumericRole::Storage]).expect("storage role")
                );
                assert!(matches!(
                    registry.resolve_format(&id),
                    Err(NumericError::SemanticKindMismatch {
                        expected: SemanticKind::NumericFormat,
                        found: SemanticKind::AffineFamily,
                        ..
                    })
                ));
            } else {
                assert!(
                    registry.resolve_format(&id).is_ok(),
                    "{name} does not resolve"
                );
            }
        }
        let fp64 = registry
            .resolve_format(&alias(&registry, "fp64"))
            .expect("fp64 is registered");
        assert_eq!(
            *fp64.descriptor().code(),
            NumericCodeDescriptor::IeeeFloat {
                exponent_bits: 11,
                mantissa_bits: 52
            }
        );
        assert_eq!(fp64.descriptor().storage_bits(), 64);
        // FP64 is the first storage class the architecture names, and it declares that role.
        assert!(fp64.roles().contains(NumericRole::Storage));
        let bf16 = registry
            .resolve_format(&alias(&registry, "bf16"))
            .expect("bf16 is registered");
        assert_eq!(
            *bf16.descriptor().code(),
            NumericCodeDescriptor::IeeeFloat {
                exponent_bits: 8,
                mantissa_bits: 7
            }
        );
        assert_eq!(bf16.descriptor().storage_bits(), 16);
        let nvfp4 = registry
            .resolve_format(&alias(&registry, "nvfp4"))
            .expect("nvfp4 is registered");
        assert_eq!(
            nvfp4.descriptor().block().map(BlockShape::dims),
            Some([16_u64].as_slice())
        );
        assert!(matches!(
            nvfp4.descriptor().code(),
            NumericCodeDescriptor::Microscaled { .. }
        ));

        // A format this crate has never heard of. The name is assembled at run time so that it
        // appears in no source file of the crate, which is the mechanical version of "adding a
        // format did not require changing a public enum".
        let invented = format!("fp{}-e3m2", 6);
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("vendor-x").expect("canonical namespace"),
            SemanticName::new(&invented).expect("canonical name"),
            SemanticVersion::new(1),
            format_schema_hash().expect("the format schema hashes"),
        );
        registry
            .register(RegisteredSemantic::new(
                id.clone(),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                        storage_bits: 6,
                        signedness: NumericSignedness::Signed,
                        code: NumericCodeDescriptor::IeeeFloat {
                            exponent_bits: 3,
                            mantissa_bits: 2,
                        },
                        scale: None,
                        zero_point: ZeroPointMode::Absent,
                        block: None,
                        exponent: None,
                        rounding: RoundingMode::NearestTiesToEven,
                        saturation: SaturationMode::Saturate,
                    })
                    .expect("a consistent descriptor"),
                    NumericRoleSet::new(&[NumericRole::Storage]).expect("one role is a role"),
                )),
            ))
            .expect("a name nobody has used");
        assert_eq!(
            registry
                .resolve_format(&id)
                .expect("the new entry resolves")
                .descriptor()
                .storage_bits(),
            6
        );
        assert!(
            StorageType::resolve(id, &registry).is_ok(),
            "a registered format is usable in the role it declared"
        );

        // The alias name occurs nowhere in this crate's source, so nothing about it was compiled in.
        let source_root = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        for entry in std::fs::read_dir(source_root).expect("the crate can read its own source") {
            let path = entry.expect("a readable directory entry").path();
            let text = std::fs::read_to_string(&path).expect("a readable source file");
            assert!(
                !text.contains(&invented),
                "{} names the format that was supposed to be new",
                path.display()
            );
        }

        // An alias nobody registered is a refusal, never a nearest match.
        assert_eq!(
            registry.resolve_alias(
                &SemanticNamespace::new(STANDARD_NAMESPACE).expect("canonical namespace"),
                &semantic_name("fp5"),
                SemanticVersion::new(1),
            ),
            Err(NumericError::UnknownAlias {
                namespace: SemanticNamespace::new(STANDARD_NAMESPACE).expect("canonical namespace"),
                name: semantic_name("fp5"),
                version: SemanticVersion::new(1),
            })
        );
    }

    #[test]
    fn registry_lookup_compares_full_fields() {
        let mut registry = NumericRegistry::new();
        let namespace = SemanticNamespace::new("collision").expect("canonical namespace");
        let schema_hash = format_schema_hash().expect("the format schema hashes");
        let body = |seed: u8| {
            SemanticBody::Algorithmic(AlgorithmicSemantics::new(
                digest("algorithm-parameters", seed),
                digest("algorithm-reference", seed),
            ))
        };
        let identity = |name: &str| {
            RegisteredSemanticId::new(
                namespace.clone(),
                semantic_name(name),
                SemanticVersion::new(1),
                schema_hash.clone(),
            )
        };

        // Two identities that land in the same index bucket. The index is narrow on purpose: the
        // answer has to come from comparing the fields, and a path that is never taken is a path
        // nobody has tested.
        let mut colliding: Option<(RegisteredSemanticId, RegisteredSemanticId)> = None;
        let mut seen: std::collections::BTreeMap<_, RegisteredSemanticId> =
            std::collections::BTreeMap::new();
        for index in 0..4_096_u32 {
            let id = identity(&format!("entry-{index}"));
            if let Some(previous) = seen.insert(id.digest(), id.clone()) {
                colliding = Some((previous, id));
                break;
            }
        }
        let (first, second) =
            colliding.expect("two of four thousand names share a two-byte bucket");
        assert_eq!(first.digest(), second.digest());
        assert_ne!(first, second);

        registry
            .register(RegisteredSemantic::new(first.clone(), body(1)))
            .expect("the first entry is new");
        // The bucket hits and the fields do not agree: unknown, not the neighbour's body.
        assert_eq!(
            registry.resolve(&second),
            Err(NumericError::UnknownSemantic {
                id: Box::new(second.clone())
            })
        );
        registry
            .register(RegisteredSemantic::new(second.clone(), body(2)))
            .expect("the second entry is new");
        assert_eq!(
            registry.resolve(&first).map(|entry| entry.body().clone()),
            Ok(body(1))
        );
        assert_eq!(
            registry.resolve(&second).map(|entry| entry.body().clone()),
            Ok(body(2))
        );

        // The same identity with another schema hash is a conflict, not an update: the registered
        // body stays and the caller is told which hash is on file.
        let other_hash = RegisteredSemanticId::new(
            namespace.clone(),
            first.name().clone(),
            SemanticVersion::new(1),
            digest("numeric-format-schema", 9),
        );
        assert_eq!(
            registry.register(RegisteredSemantic::new(other_hash.clone(), body(1))),
            Err(NumericError::SemanticHashConflict {
                id: Box::new(other_hash.clone()),
                registered: Box::new(schema_hash.clone())
            })
        );
        assert_eq!(
            registry.resolve(&other_hash),
            Err(NumericError::SemanticHashConflict {
                id: Box::new(other_hash),
                registered: Box::new(schema_hash.clone())
            })
        );
        assert_eq!(
            registry.resolve(&first).map(|entry| entry.body().clone()),
            Ok(body(1)),
            "a refused registration did not replace the body"
        );

        // Another body under the same identity is a conflict too.
        assert_eq!(
            registry.register(RegisteredSemantic::new(first.clone(), body(7))),
            Err(NumericError::SemanticBodyConflict {
                id: Box::new(first.clone())
            })
        );
        // The identical entry is idempotent: two producers naming the same content do not conflict.
        assert_eq!(
            registry.register(RegisteredSemantic::new(first.clone(), body(1))),
            Ok(false)
        );

        // A version nobody registered does not fall back to the version that is registered.
        let version_two = RegisteredSemanticId::new(
            namespace,
            first.name().clone(),
            SemanticVersion::new(2),
            schema_hash,
        );
        assert_eq!(
            registry.resolve(&version_two),
            Err(NumericError::SemanticVersionConflict {
                id: Box::new(version_two),
                registered: SemanticVersion::new(1)
            })
        );
    }

    #[test]
    fn custom_without_registered_semantics_is_refused() {
        let complete = || CustomSemanticsDeclaration {
            namespace: SemanticNamespace::new("vendor-x").expect("canonical namespace"),
            name: semantic_name("ternary-packed"),
            version: SemanticVersion::new(1),
            schema_hash: Some(digest("custom-schema", 1)),
            verifier: Some(digest("custom-verifier", 2)),
            reference: Some(digest("custom-reference", 3)),
            effects: Some(EffectDeclaration {
                mutates_state: false,
                communicates: false,
                consumes_rng: false,
                may_fail: true,
            }),
            serialization: Some(digest("custom-serialization", 4)),
            lowering: vec![LoweringRule::new(
                semantic_name("gpu-simt"),
                digest("custom-lowering", 5),
            )],
        };

        // Every element the architecture requires, missing one at a time.
        type MissingCase = (fn(&mut CustomSemanticsDeclaration), MissingSemanticElement);
        let cases: [MissingCase; 6] = [
            (
                |declaration| declaration.schema_hash = None,
                MissingSemanticElement::SchemaHash,
            ),
            (
                |declaration| declaration.verifier = None,
                MissingSemanticElement::Verifier,
            ),
            (
                |declaration| declaration.reference = None,
                MissingSemanticElement::ReferenceImplementation,
            ),
            (
                |declaration| declaration.effects = None,
                MissingSemanticElement::Effects,
            ),
            (
                |declaration| declaration.serialization = None,
                MissingSemanticElement::Serialization,
            ),
            (
                |declaration| declaration.lowering.clear(),
                MissingSemanticElement::LoweringRule,
            ),
        ];
        for (remove, missing) in cases {
            let mut declaration = complete();
            remove(&mut declaration);
            assert_eq!(
                RegisteredSemantic::custom(declaration),
                Err(NumericError::IncompleteCustomSemantics { missing })
            );
        }

        // The complete declaration registers and an element naming it resolves.
        let entry = RegisteredSemantic::custom(complete()).expect("every element is present");
        let id = entry.id().clone();
        let mut registry = registry();
        registry.register(entry).expect("a new entry");
        let element = ElementType::Custom(CustomTypeId::new(id.clone()));
        assert!(matches!(
            registry.resolve_element(&element),
            Ok(ResolvedElement::Custom(_))
        ));

        // An opaque identifier nobody registered is refused before anything can plan with it.
        let opaque = RegisteredSemanticId::new(
            SemanticNamespace::new("vendor-y").expect("canonical namespace"),
            semantic_name("opaque"),
            SemanticVersion::new(1),
            digest("custom-schema", 8),
        );
        assert_eq!(
            registry.resolve_element(&ElementType::Custom(CustomTypeId::new(opaque.clone()))),
            Err(NumericError::UnknownSemantic {
                id: Box::new(opaque)
            })
        );
        // And an identifier that resolves to something that is not a registered custom semantics
        // is refused for being the wrong kind, not accepted for existing.
        let fp32 = alias(&registry, "fp32");
        assert_eq!(
            registry.resolve_element(&ElementType::Custom(CustomTypeId::new(fp32.clone()))),
            Err(NumericError::SemanticKindMismatch {
                id: Box::new(fp32),
                expected: SemanticKind::Custom,
                found: SemanticKind::NumericFormat
            })
        );
    }

    #[test]
    fn inconsistent_storage_compute_accumulator_is_refused() {
        let registry = registry();

        // A sixteen-bit accumulator, registered here because no standard entry declares the
        // accumulator role at that width — which is itself the point of the role declaration.
        let mut registry = registry;
        let narrow_accumulator = RegisteredSemanticId::new(
            SemanticNamespace::new("vendor-x").expect("canonical namespace"),
            semantic_name("fp16-accumulate"),
            SemanticVersion::new(1),
            format_schema_hash().expect("the format schema hashes"),
        );
        registry
            .register(RegisteredSemantic::new(
                narrow_accumulator.clone(),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                        storage_bits: 16,
                        signedness: NumericSignedness::Signed,
                        code: NumericCodeDescriptor::IeeeFloat {
                            exponent_bits: 5,
                            mantissa_bits: 10,
                        },
                        scale: None,
                        zero_point: ZeroPointMode::Absent,
                        block: None,
                        exponent: None,
                        rounding: RoundingMode::NearestTiesToEven,
                        saturation: SaturationMode::Saturate,
                    })
                    .expect("a consistent descriptor"),
                    NumericRoleSet::new(&[NumericRole::Accumulator]).expect("one role is a role"),
                )),
            ))
            .expect("a name nobody has used");

        let mut narrow = quant_draft(&registry, "fp32", "fp32", "fp32");
        narrow.accumulator = narrow_accumulator;
        assert_eq!(
            QuantSpec::validate(narrow, &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::AccumulatorNarrowerThanCompute
            })
        );
        assert_eq!(
            QuantSpec::validate(quant_draft(&registry, "int8", "fp32", "int32"), &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::FloatComputeIntegerAccumulator
            })
        );

        let mut grouped = quant_draft(&registry, "int8", "fp32", "fp32");
        grouped.group_size = Some(64);
        assert_eq!(
            QuantSpec::validate(grouped, &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::GroupSizeLayoutMismatch
            })
        );

        // The block of a microscaled format is the format's, not the spec's.
        let mut microscaled = quant_draft(&registry, "nvfp4", "fp32", "fp32");
        microscaled.scale_layout = ScaleLayout::PerBlock;
        assert_eq!(
            QuantSpec::validate(microscaled.clone(), &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::BlockShapeMismatch
            })
        );
        let mut wrong_scale = microscaled.clone();
        wrong_scale.block_shape = Some(BlockShape::new(vec![16]).expect("a block of sixteen"));
        wrong_scale.scale_layout = ScaleLayout::PerTensor;
        assert_eq!(
            QuantSpec::validate(wrong_scale, &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::ScaleLayoutMismatch
            })
        );

        // A storage format that fixes its zero point does not let the spec declare another one.
        let offset_int4 = RegisteredSemanticId::new(
            SemanticNamespace::new("vendor-x").expect("canonical namespace"),
            semantic_name("int4-offset"),
            SemanticVersion::new(1),
            format_schema_hash().expect("the format schema hashes"),
        );
        let fixed_zero_point = ZeroPointMode::Present {
            layout: ScaleLayout::PerGroup { group_size: 32 },
            signed: false,
        };
        registry
            .register(RegisteredSemantic::new(
                offset_int4.clone(),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                        storage_bits: 4,
                        signedness: NumericSignedness::Unsigned,
                        code: NumericCodeDescriptor::Integer,
                        scale: Some(
                            ScaleDescriptor::new(16, ScaleLayout::PerGroup { group_size: 32 })
                                .expect("a sixteen-bit scale"),
                        ),
                        zero_point: fixed_zero_point,
                        block: None,
                        exponent: None,
                        rounding: RoundingMode::NearestTiesToEven,
                        saturation: SaturationMode::Saturate,
                    })
                    .expect("a consistent descriptor"),
                    NumericRoleSet::new(&[NumericRole::Storage]).expect("one role is a role"),
                )),
            ))
            .expect("a name nobody has used");
        let offset_draft = |zero_point: ZeroPointMode| {
            let mut draft = quant_draft(&registry, "fp32", "fp32", "fp32");
            draft.storage = offset_int4.clone();
            draft.group_size = Some(32);
            draft.scale_layout = ScaleLayout::PerGroup { group_size: 32 };
            draft.zero_point = zero_point;
            draft
        };
        assert_eq!(
            QuantSpec::validate(
                offset_draft(ZeroPointMode::Present {
                    layout: ScaleLayout::PerGroup { group_size: 32 },
                    signed: true,
                }),
                &registry
            ),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::ZeroPointMismatch
            })
        );
        assert_eq!(
            QuantSpec::validate(offset_draft(ZeroPointMode::Absent), &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::ZeroPointMismatch
            })
        );
        let agreeing = QuantSpec::validate(offset_draft(fixed_zero_point), &registry)
            .expect("the spec agrees with the format");
        assert_eq!(agreeing.zero_point(), fixed_zero_point);

        let mut offset_float = quant_draft(&registry, "fp16", "fp32", "fp32");
        offset_float.zero_point = ZeroPointMode::Present {
            layout: ScaleLayout::PerTensor,
            signed: true,
        };
        assert_eq!(
            QuantSpec::validate(offset_float, &registry),
            Err(NumericError::InconsistentNumericTriple {
                defect: TripleDefect::ZeroPointOnFloatStorage
            })
        );

        // The consistent combinations still build, so the refusals above are about the combination.
        let mut grouped = quant_draft(&registry, "int4", "fp32", "fp32");
        grouped.group_size = Some(32);
        grouped.scale_layout = ScaleLayout::PerGroup { group_size: 32 };
        grouped.zero_point = ZeroPointMode::Present {
            layout: ScaleLayout::PerGroup { group_size: 32 },
            signed: false,
        };
        let spec = QuantSpec::validate(grouped, &registry).expect("a consistent spec");
        assert_eq!(spec.group_size(), Some(32));

        let mut nvfp4 = quant_draft(&registry, "nvfp4", "fp32", "fp32");
        nvfp4.scale_layout = ScaleLayout::PerBlock;
        nvfp4.block_shape = Some(BlockShape::new(vec![16]).expect("a block of sixteen"));
        assert!(QuantSpec::validate(nvfp4, &registry).is_ok());
    }

    #[test]
    fn storage_descriptor_defects_are_refused() {
        let float = |bits: u16, exponent: u8, mantissa: u8| NumericStorageDescriptorDraft {
            storage_bits: bits,
            signedness: NumericSignedness::Signed,
            code: NumericCodeDescriptor::IeeeFloat {
                exponent_bits: exponent,
                mantissa_bits: mantissa,
            },
            scale: None,
            zero_point: ZeroPointMode::Absent,
            block: None,
            exponent: None,
            rounding: RoundingMode::NearestTiesToEven,
            saturation: SaturationMode::Saturate,
        };
        assert_eq!(
            NumericStorageDescriptor::validate(float(16, 8, 23)),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::FloatWidthMismatch
            })
        );
        assert_eq!(
            NumericStorageDescriptor::validate(float(0, 8, 23)),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::ZeroStorageBits
            })
        );
        let mut unsigned = float(32, 8, 23);
        unsigned.signedness = NumericSignedness::Unsigned;
        assert_eq!(
            NumericStorageDescriptor::validate(unsigned),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::UnsignedFloat
            })
        );
        let mut exponent_on_integer = float(32, 8, 23);
        exponent_on_integer.code = NumericCodeDescriptor::Integer;
        exponent_on_integer.exponent =
            Some(ExponentDescriptor::new(8, 0).expect("eight bits is a width"));
        assert_eq!(
            NumericStorageDescriptor::validate(exponent_on_integer),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::ExponentOnNonFloatCode
            })
        );
        let registry = registry();
        let mut microscaled = float(4, 2, 1);
        microscaled.code = NumericCodeDescriptor::Microscaled {
            element_code: alias(&registry, "fp4-e2m1"),
        };
        assert_eq!(
            NumericStorageDescriptor::validate(microscaled),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::MicroscaledWithoutBlock
            })
        );
        let mut microscaled_without_scale = float(4, 2, 1);
        microscaled_without_scale.code = NumericCodeDescriptor::Microscaled {
            element_code: alias(&registry, "fp4-e2m1"),
        };
        microscaled_without_scale.block = Some(BlockShape::new(vec![16]).expect("a block"));
        assert_eq!(
            NumericStorageDescriptor::validate(microscaled_without_scale),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::MicroscaledWithoutScale
            })
        );
        assert_eq!(
            NumericStorageDescriptor::validate(float(1, 0, 0)),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::ZeroWidthExponent
            })
        );

        // The width bound is a boundary, so it is tested at the boundary: sixty-four bits is the
        // widest single code this crate describes and sixty-five is a refusal, not a wider format.
        assert!(NumericStorageDescriptor::validate(float(64, 11, 52)).is_ok());
        assert_eq!(
            NumericStorageDescriptor::validate(float(65, 11, 53)),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::StorageWidthOutOfRange
            })
        );

        // A scale of no bits is not a scale, and the refusal happens where the scale is built.
        assert_eq!(
            ScaleDescriptor::new(0, ScaleLayout::PerBlock),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::ZeroWidthScale
            })
        );

        // The stored code of a lookup format is an index into the codebook, and an index has no
        // sign: a signed one would give two spellings of one entry.
        let mut signed_lookup = float(4, 2, 1);
        signed_lookup.code = NumericCodeDescriptor::LookupTable {
            codebook_schema: digest("nf4-codebook", 7),
        };
        signed_lookup.signedness = NumericSignedness::Signed;
        assert_eq!(
            NumericStorageDescriptor::validate(signed_lookup.clone()),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::SignedLookupIndex
            })
        );
        let mut unsigned_lookup = signed_lookup;
        unsigned_lookup.signedness = NumericSignedness::Unsigned;
        let lookup =
            NumericStorageDescriptor::validate(unsigned_lookup).expect("an unsigned index is fine");
        assert_eq!(lookup.signedness(), NumericSignedness::Unsigned);
        assert!(lookup.exponent().is_none());

        assert_eq!(
            BlockShape::new(vec![32, 0]),
            Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::EmptyBlockShape
            })
        );
        assert_eq!(NumericRoleSet::new(&[]), Err(NumericError::EmptyRoleSet));
    }

    #[test]
    fn quant_spec_identity_is_content_addressed() {
        let mut registry = registry();
        let first = QuantSpec::validate(quant_draft(&registry, "int8", "fp32", "fp32"), &registry)
            .expect("a consistent spec");
        let second = QuantSpec::validate(quant_draft(&registry, "int8", "fp32", "fp32"), &registry)
            .expect("a consistent spec");
        let mut other_draft = quant_draft(&registry, "int8", "fp32", "fp32");
        other_draft.rounding = RoundingMode::TowardZero;
        let other = QuantSpec::validate(other_draft, &registry).expect("a consistent spec");

        assert_eq!(first.id(), second.id());
        assert_ne!(first.id(), other.id());

        let id = registry
            .register_quant_spec(first.clone())
            .expect("the first registration");
        assert_eq!(
            registry.register_quant_spec(second),
            Ok(id.clone()),
            "the same content is the same entry"
        );
        assert_eq!(registry.resolve_quant_spec(&id), Ok(&first));

        let unregistered = other.id().expect("the spec hashes");
        assert_eq!(
            registry.resolve_quant_spec(&unregistered),
            Err(NumericError::UnknownQuantSpec {
                id: Box::new(unregistered)
            })
        );

        // The identity is a digest, and it is readable as one. A downstream identity that folds an
        // element type into its own hash writes the digest, not a hexadecimal rendering of it, and
        // `element_digest` is the one place that encoding lives.
        let quantized = ElementType::Quantized(id.clone());
        assert_eq!(
            element_digest(&quantized),
            element_digest(&ElementType::Quantized(id.clone()))
        );
        assert_ne!(
            element_digest(&quantized),
            element_digest(&ElementType::Quantized(
                other.id().expect("the spec hashes")
            ))
        );
        assert_ne!(
            element_digest(&quantized),
            element_digest(&ElementType::Float(FloatType::new(alias(
                &registry, "fp32"
            ))))
        );
        assert_eq!(
            id.content_hash().digest(),
            first.id().expect("the spec hashes").content_hash().digest()
        );
    }

    #[test]
    fn element_resolution_refuses_the_wrong_kind() {
        let registry = registry();
        let fp32 = alias(&registry, "fp32");
        let int8 = alias(&registry, "int8");

        assert!(matches!(
            registry.resolve_element(&ElementType::Float(FloatType::new(fp32.clone()))),
            Ok(ResolvedElement::Float(_))
        ));
        assert!(matches!(
            registry.resolve_element(&ElementType::Integer(IntegerType::new(int8.clone()))),
            Ok(ResolvedElement::Integer(_))
        ));
        assert_eq!(
            registry.resolve_element(&ElementType::Boolean),
            Ok(ResolvedElement::Boolean)
        );
        // A float element naming an integer entry is a graph that lost track of what it declared.
        assert_eq!(
            registry.resolve_element(&ElementType::Float(FloatType::new(int8.clone()))),
            Err(NumericError::ElementKindMismatch { id: Box::new(int8) })
        );
        assert_eq!(
            registry.resolve_element(&ElementType::Integer(IntegerType::new(fp32.clone()))),
            Err(NumericError::ElementKindMismatch { id: Box::new(fp32) })
        );
    }

    // -------------------------------------------------------------------------------------------
    // Tensor types and views
    // -------------------------------------------------------------------------------------------

    fn contract_draft(registry: &NumericRegistry, accumulator: &str) -> NumericContractDraft {
        NumericContractDraft {
            rounding: RoundingMode::NearestTiesToEven,
            saturation: SaturationMode::Saturate,
            nan: NanBehaviour::Propagate,
            infinity: InfinityBehaviour::Propagate,
            subnormal: SubnormalBehaviour::Preserve,
            accumulator: AccumulatorType::resolve(alias(registry, accumulator), registry)
                .expect("an accumulator format"),
            reduction_order: ReductionOrderPolicy::FixedTree { arity: 2 },
            fast_math: FastMathPolicy::Disabled,
            tolerance: ErrorTolerance::Bounded {
                absolute: Some(5.0e-2),
                relative: Some(1.0e-5),
                ulp: None,
            },
            determinism: DeterminismDeclaration {
                mode: ExecutionMode::Deterministic,
                batch_invariant_kernel: true,
                batching_strategy: None,
            },
            rng: RngSemantics::Unused,
        }
    }

    #[test]
    fn numeric_contract_is_data_not_prose() {
        let registry = registry();
        let contract = NumericContract::validate(contract_draft(&registry, "fp32"))
            .expect("a consistent contract");

        // Every clause is a field a verifier can read, not a sentence it would have to parse.
        assert_eq!(contract.rounding(), RoundingMode::NearestTiesToEven);
        assert_eq!(contract.saturation(), SaturationMode::Saturate);
        assert_eq!(contract.nan(), NanBehaviour::Propagate);
        assert_eq!(contract.infinity(), InfinityBehaviour::Propagate);
        assert_eq!(contract.subnormal(), SubnormalBehaviour::Preserve);
        assert_eq!(contract.accumulator().id(), &alias(&registry, "fp32"));
        assert_eq!(
            contract.reduction_order(),
            ReductionOrderPolicy::FixedTree { arity: 2 }
        );
        assert_eq!(contract.fast_math(), FastMathPolicy::Disabled);
        assert_eq!(
            contract.tolerance(),
            ErrorTolerance::Bounded {
                absolute: Some(5.0e-2),
                relative: Some(1.0e-5),
                ulp: None
            }
        );
        assert_eq!(contract.determinism().mode, ExecutionMode::Deterministic);
        assert_eq!(contract.rng(), &RngSemantics::Unused);

        // And every clause is load-bearing: changing any one of them alone changes the canonical
        // hash the execution fingerprint carries. A clause that could be edited without moving
        // this hash would be decoration. Eleven clauses, twelve changes — the determinism clause
        // has two independently settable parts — so twelve hashes after the sweep and thirteen
        // once the accumulator moves too.
        let mutations: [fn(&mut NumericContractDraft); 11] = [
            |draft| draft.rounding = RoundingMode::TowardZero,
            |draft| draft.saturation = SaturationMode::Refuse,
            |draft| draft.nan = NanBehaviour::PropagateQuiet,
            |draft| draft.infinity = InfinityBehaviour::SaturateToFinite,
            |draft| draft.subnormal = SubnormalBehaviour::FlushToZero,
            |draft| draft.reduction_order = ReductionOrderPolicy::Forbidden,
            |draft| {
                draft.fast_math = FastMathPolicy::Enabled(FastMathAllowances {
                    reassociate: true,
                    reciprocal: true,
                    flush_subnormals: false,
                    assume_no_nan: false,
                });
            },
            |draft| {
                draft.tolerance = ErrorTolerance::Bounded {
                    absolute: Some(5.0e-2),
                    relative: Some(1.0e-5),
                    ulp: Some(2),
                };
            },
            |draft| {
                draft.determinism.batch_invariant_kernel = false;
                draft.determinism.batching_strategy =
                    Some(BatchingStrategy::CrossRequestBatchingExcluded);
            },
            |draft| {
                draft.determinism.batching_strategy =
                    Some(BatchingStrategy::CrossRequestBatchingExcluded);
            },
            |draft| {
                draft.rng = RngSemantics::Consumed {
                    stream: RngStreamId::new(semantic_name("sampling")),
                    draws_per_element: 1,
                    resume: RngResumePolicy::ReplayFromCommittedOffset,
                };
            },
        ];
        let mut hashes = std::collections::BTreeSet::new();
        hashes.insert(contract.body_hash().expect("the contract hashes"));
        for mutate in mutations {
            let mut draft = contract_draft(&registry, "fp32");
            mutate(&mut draft);
            let mutated = NumericContract::validate(draft).expect("still a consistent contract");
            assert!(
                hashes.insert(mutated.body_hash().expect("the contract hashes")),
                "a clause changed and the canonical hash did not"
            );
        }
        assert_eq!(hashes.len(), 12);

        // The accumulator is the twelfth change, and it moves the hash too.
        let other_accumulator = NumericContract::validate(contract_draft(&registry, "int32"))
            .expect("still a consistent contract");
        assert!(hashes.insert(other_accumulator.body_hash().expect("the contract hashes")));
    }

    #[test]
    fn numeric_contract_clauses_are_checked_against_each_other() {
        let registry = registry();

        // Stochastic rounding draws from a stream, so a contract that declares it must say which.
        let mut stochastic = contract_draft(&registry, "fp32");
        stochastic.rounding = RoundingMode::Stochastic;
        assert_eq!(
            NumericContract::validate(stochastic),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::StochasticRoundingWithoutRng
            })
        );

        // `fast math` that assumes there is no NaN, in a contract that promises to propagate one.
        let mut contradictory = contract_draft(&registry, "fp32");
        contradictory.fast_math = FastMathPolicy::Enabled(FastMathAllowances {
            reassociate: false,
            reciprocal: false,
            flush_subnormals: false,
            assume_no_nan: true,
        });
        assert_eq!(
            NumericContract::validate(contradictory),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::FastMathContradictsNanBehaviour
            })
        );

        let mut flushing = contract_draft(&registry, "fp32");
        flushing.fast_math = FastMathPolicy::Enabled(FastMathAllowances {
            reassociate: false,
            reciprocal: false,
            flush_subnormals: true,
            assume_no_nan: false,
        });
        assert_eq!(
            NumericContract::validate(flushing),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::FastMathContradictsSubnormalBehaviour
            })
        );

        let mut reassociating = contract_draft(&registry, "fp32");
        reassociating.reduction_order = ReductionOrderPolicy::Forbidden;
        reassociating.fast_math = FastMathPolicy::Enabled(FastMathAllowances {
            reassociate: true,
            reciprocal: false,
            flush_subnormals: false,
            assume_no_nan: false,
        });
        assert_eq!(
            NumericContract::validate(reassociating),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::FastMathContradictsReductionOrder
            })
        );

        // A bounded tolerance with no bound, and a threshold that is not a number.
        let mut empty = contract_draft(&registry, "fp32");
        empty.tolerance = ErrorTolerance::Bounded {
            absolute: None,
            relative: None,
            ulp: None,
        };
        assert_eq!(
            NumericContract::validate(empty),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::EmptyTolerance
            })
        );
        let mut not_a_number = contract_draft(&registry, "fp32");
        not_a_number.tolerance = ErrorTolerance::Bounded {
            absolute: Some(f64::NAN),
            relative: None,
            ulp: None,
        };
        assert_eq!(
            NumericContract::validate(not_a_number),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::NonNumericTolerance
            })
        );

        // Reference semantics with a degree of freedom in them are not a reference.
        let mut reference = contract_draft(&registry, "fp32");
        reference.determinism = DeterminismDeclaration {
            mode: ExecutionMode::Reference,
            batch_invariant_kernel: true,
            batching_strategy: None,
        };
        assert_eq!(
            NumericContract::validate(reference.clone()),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::ReferenceModeIsAmbiguous
            })
        );
        reference.reduction_order = ReductionOrderPolicy::Forbidden;
        assert!(NumericContract::validate(reference.clone()).is_ok());

        // Randomness is a degree of freedom too, whether it arrives through the rounding mode or
        // through a stream that does not replay. Both make a reference ambiguous.
        let mut stochastic_reference = reference.clone();
        stochastic_reference.rounding = RoundingMode::Stochastic;
        stochastic_reference.rng = RngSemantics::Consumed {
            stream: RngStreamId::new(semantic_name("dither")),
            draws_per_element: 1,
            resume: RngResumePolicy::ReplayFromCommittedOffset,
        };
        assert_eq!(
            NumericContract::validate(stochastic_reference),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::ReferenceModeIsAmbiguous
            })
        );
        let mut resampling_reference = reference;
        resampling_reference.rng = RngSemantics::Consumed {
            stream: RngStreamId::new(semantic_name("dither")),
            draws_per_element: 1,
            resume: RngResumePolicy::FreshDraw,
        };
        assert_eq!(
            NumericContract::validate(resampling_reference),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::ReferenceModeIsAmbiguous
            })
        );

        // Negative zero is a threshold of zero. Two contracts that compare equal must not hash
        // apart, so the sign is dropped on the way in rather than surviving into the fingerprint.
        let mut signed_zero = contract_draft(&registry, "fp32");
        signed_zero.tolerance = ErrorTolerance::Bounded {
            absolute: Some(-0.0),
            relative: None,
            ulp: None,
        };
        let mut plain_zero = contract_draft(&registry, "fp32");
        plain_zero.tolerance = ErrorTolerance::Bounded {
            absolute: Some(0.0),
            relative: None,
            ulp: None,
        };
        let signed_zero = NumericContract::validate(signed_zero).expect("zero is a legal bound");
        let plain_zero = NumericContract::validate(plain_zero).expect("zero is a legal bound");
        assert_eq!(signed_zero, plain_zero);
        assert_eq!(
            signed_zero.body_hash().expect("the contract hashes"),
            plain_zero.body_hash().expect("the contract hashes")
        );
    }

    #[test]
    fn deterministic_mode_requires_batch_invariance() {
        let registry = registry();

        // Neither a batch-invariant kernel nor a strategy that removes the dependence on batch
        // composition: the declaration is refused.
        let mut bare = contract_draft(&registry, "fp32");
        bare.determinism = DeterminismDeclaration {
            mode: ExecutionMode::Deterministic,
            batch_invariant_kernel: false,
            batching_strategy: None,
        };
        assert_eq!(
            NumericContract::validate(bare.clone()),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::DeterministicWithoutBatchInvariance
            })
        );

        // A step that draws a fresh sample on every replay is not deterministic either, whatever
        // its reduction order does: a retry produces another answer.
        let mut resampling = contract_draft(&registry, "fp32");
        resampling.rng = RngSemantics::Consumed {
            stream: RngStreamId::new(semantic_name("sampling")),
            draws_per_element: 1,
            resume: RngResumePolicy::FreshDraw,
        };
        assert_eq!(
            NumericContract::validate(resampling.clone()),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::DeterministicWithFreshRngDraw
            })
        );
        // The same stream that replays from the offset its commit recorded is fine.
        resampling.rng = RngSemantics::Consumed {
            stream: RngStreamId::new(semantic_name("sampling")),
            draws_per_element: 1,
            resume: RngResumePolicy::ReplayFromCommittedOffset,
        };
        assert!(NumericContract::validate(resampling).is_ok());

        // A reduction order that is free to change between runs is not deterministic either, even
        // with a batch-invariant kernel.
        let mut unconstrained = contract_draft(&registry, "fp32");
        unconstrained.reduction_order = ReductionOrderPolicy::Unconstrained;
        assert_eq!(
            NumericContract::validate(unconstrained),
            Err(NumericError::InconsistentNumericContract {
                defect: ContractDefect::DeterministicWithUnconstrainedReduction
            })
        );

        // Each of the three legal ways to be deterministic, and the strategy in the fingerprint.
        let invariant = NumericContract::validate(contract_draft(&registry, "fp32"))
            .expect("a batch-invariant kernel");
        let mut excluded_draft = bare.clone();
        excluded_draft.determinism.batching_strategy =
            Some(BatchingStrategy::CrossRequestBatchingExcluded);
        let excluded =
            NumericContract::validate(excluded_draft).expect("cross-request batching excluded");
        let mut pinned_draft = bare;
        pinned_draft.determinism.batching_strategy = Some(BatchingStrategy::PinnedBatchClass(
            ShapeClassId::new("decode-256").expect("canonical id"),
        ));
        let pinned = NumericContract::validate(pinned_draft).expect("a pinned batch class");

        let backend = BackendId::new("amd-gfx1201").expect("canonical backend id");
        let kernel = KernelVersion::new(semantic_name("gemm-q4-wmma"), 3);
        let topology = ParallelTopology::new(64, 4, 32).expect("a real launch");
        let fp16_operands = [
            ElementType::Float(FloatType::new(alias(&registry, "fp16"))),
            ElementType::Float(FloatType::new(alias(&registry, "fp32"))),
        ];
        let fingerprint = |contract: &NumericContract| {
            ExecutionFingerprint::new(
                backend.clone(),
                kernel.clone(),
                topology,
                &fp16_operands,
                contract,
            )
            .expect("a fingerprint")
            .identity()
            .expect("the fingerprint hashes")
        };
        let invariant_hash = fingerprint(&invariant);
        let excluded_hash = fingerprint(&excluded);
        let pinned_hash = fingerprint(&pinned);
        assert_ne!(invariant_hash, excluded_hash);
        assert_ne!(excluded_hash, pinned_hash);
        assert_ne!(invariant_hash, pinned_hash);

        // The scope of the claim is the whole fingerprint: another parallel topology is another
        // scope, however batch-invariant the kernel is.
        let other_topology = ExecutionFingerprint::new(
            backend.clone(),
            kernel.clone(),
            ParallelTopology::new(64, 8, 32).expect("a real launch"),
            &fp16_operands,
            &invariant,
        )
        .expect("a fingerprint")
        .identity()
        .expect("the fingerprint hashes");
        assert_ne!(invariant_hash, other_topology);
        assert_eq!(
            ParallelTopology::new(0, 4, 32),
            Err(NumericError::MalformedParallelTopology)
        );

        // The architecture puts the operand types in the fingerprint, and this is why: the numeric
        // contract names the accumulator and nothing else, so the same kernel version over BF16
        // inputs and over FP16 inputs shares every other component. Without the types the two runs
        // would carry one identity and a determinism claim would span both.
        let bf16_operands = [
            ElementType::Float(FloatType::new(alias(&registry, "bf16"))),
            ElementType::Float(FloatType::new(alias(&registry, "fp32"))),
        ];
        let with_operands = |operands: &[ElementType]| {
            ExecutionFingerprint::new(
                backend.clone(),
                kernel.clone(),
                topology,
                operands,
                &invariant,
            )
            .expect("a fingerprint")
        };
        let bf16_fingerprint = with_operands(&bf16_operands);
        assert_ne!(
            invariant_hash,
            bf16_fingerprint.identity().expect("the fingerprint hashes")
        );
        assert_eq!(bf16_fingerprint.operands(), bf16_operands.as_slice());
        // Order is part of the identity: the same two types the other way round is another kernel.
        let reversed = [bf16_operands[1].clone(), bf16_operands[0].clone()];
        assert_ne!(
            bf16_fingerprint.identity().expect("the fingerprint hashes"),
            with_operands(&reversed)
                .identity()
                .expect("the fingerprint hashes")
        );
        // A fingerprint over no operand types at all has not scoped anything, so it is refused
        // rather than hashed as "no types".
        assert_eq!(
            ExecutionFingerprint::new(backend, kernel, topology, &[], &invariant).err(),
            Some(NumericError::OperandTypesNotDeclared)
        );

        // A backend identifier arrives from a manifest and from a plugin declaration, so its
        // charset rule is a refusal on external input and is exercised as one.
        assert_eq!(
            BackendId::new("AMD_GFX1201"),
            Err(NumericError::MalformedBackendId)
        );
        assert_eq!(BackendId::new(""), Err(NumericError::MalformedBackendId));
        assert_eq!(
            BackendId::new("amd gfx1201"),
            Err(NumericError::MalformedBackendId)
        );
    }

    #[test]
    fn registry_entry_body_hash_covers_the_whole_body() {
        // A reference to a registry entry is its identity plus the hash of its body: the identity
        // says which entry, the hash says the body behind it has not been rewritten. Both halves
        // have to move when anything in the body does.
        let namespace = SemanticNamespace::new("vendor-x").expect("canonical namespace");
        let id = RegisteredSemanticId::new(
            namespace,
            semantic_name("packed"),
            SemanticVersion::new(1),
            format_schema_hash().expect("the format schema hashes"),
        );
        let format = |bits: u16, roles: &[NumericRole]| {
            SemanticBody::NumericFormat(NumericFormat::new(
                NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                    storage_bits: bits,
                    signedness: NumericSignedness::Signed,
                    code: NumericCodeDescriptor::Integer,
                    scale: None,
                    zero_point: ZeroPointMode::Absent,
                    block: None,
                    exponent: None,
                    rounding: RoundingMode::NearestTiesToEven,
                    saturation: SaturationMode::Saturate,
                })
                .expect("a consistent descriptor"),
                NumericRoleSet::new(roles).expect("one role is a role"),
            ))
        };
        let entry = RegisteredSemantic::new(id.clone(), format(8, &[NumericRole::Storage]));
        let same = RegisteredSemantic::new(id.clone(), format(8, &[NumericRole::Storage]));
        let wider = RegisteredSemantic::new(id.clone(), format(16, &[NumericRole::Storage]));
        let other_role =
            RegisteredSemantic::new(id, format(8, &[NumericRole::Storage, NumericRole::Compute]));

        let hash = |entry: &RegisteredSemantic| entry.body_hash().expect("the entry hashes");
        assert_eq!(hash(&entry), hash(&same));
        assert_ne!(hash(&entry), hash(&wider));
        // Even the declared roles are inside the hash: a body that gained a role is another body,
        // and a reference taken before it did must stop matching.
        assert_ne!(hash(&entry), hash(&other_role));
    }

    #[test]
    fn a_format_naming_an_unregistered_entry_is_refused() {
        // The generative descriptor lets a format be composed of other registered formats. What
        // makes that a contract rather than an advertisement is that the composition is resolved
        // when the entry is registered, not when a kernel finally tries to decode with it.
        let mut registry = registry();
        let namespace = SemanticNamespace::new("vendor-x").expect("canonical namespace");
        let missing = RegisteredSemanticId::new(
            namespace.clone(),
            semantic_name("fp3-e2m0"),
            SemanticVersion::new(1),
            format_schema_hash().expect("the format schema hashes"),
        );
        let microscaled = |element_code: RegisteredSemanticId| {
            SemanticBody::NumericFormat(NumericFormat::new(
                NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                    storage_bits: 4,
                    signedness: NumericSignedness::Signed,
                    code: NumericCodeDescriptor::Microscaled { element_code },
                    scale: Some(
                        ScaleDescriptor::new(8, ScaleLayout::PerBlock).expect("eight bits"),
                    ),
                    zero_point: ZeroPointMode::Absent,
                    block: Some(BlockShape::new(vec![16]).expect("a block of sixteen")),
                    exponent: None,
                    rounding: RoundingMode::NearestTiesToEven,
                    saturation: SaturationMode::Saturate,
                })
                .expect("a consistent descriptor"),
                NumericRoleSet::new(&[NumericRole::Storage]).expect("one role is a role"),
            ))
        };
        let id = |name: &str| {
            RegisteredSemanticId::new(
                namespace.clone(),
                semantic_name(name),
                SemanticVersion::new(1),
                format_schema_hash().expect("the format schema hashes"),
            )
        };
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                id("vendor-microscaled"),
                microscaled(missing.clone())
            )),
            Err(NumericError::UnresolvedNestedSemantic {
                id: Box::new(missing)
            })
        );
        // And a nested identity that resolves to something that is not a format is refused for
        // being the wrong kind rather than accepted for existing.
        let algorithm = id("kivi");
        registry
            .register(RegisteredSemantic::new(
                algorithm.clone(),
                SemanticBody::Algorithmic(AlgorithmicSemantics::new(
                    digest("algorithm-parameters", 1),
                    digest("algorithm-reference", 1),
                )),
            ))
            .expect("a new entry");
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                id("vendor-microscaled"),
                microscaled(algorithm.clone())
            )),
            Err(NumericError::SemanticKindMismatch {
                id: Box::new(algorithm),
                expected: SemanticKind::NumericFormat,
                found: SemanticKind::Algorithmic
            })
        );
        // The element code that does exist registers, which is what the standard NVFP4 entry does.
        let element = standard_alias(&registry, "fp4-e2m1").expect("a standard alias");
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                id("vendor-microscaled"),
                microscaled(element)
            )),
            Ok(true)
        );
    }

    #[test]
    fn lowering_rules_have_a_canonical_order_and_no_duplicates() {
        let declaration = |rules: Vec<LoweringRule>| CustomSemanticsDeclaration {
            namespace: SemanticNamespace::new("vendor-x").expect("canonical namespace"),
            name: semantic_name("ternary-packed"),
            version: SemanticVersion::new(1),
            schema_hash: Some(digest("custom-schema", 1)),
            verifier: Some(digest("custom-verifier", 2)),
            reference: Some(digest("custom-reference", 3)),
            effects: Some(EffectDeclaration {
                mutates_state: false,
                communicates: false,
                consumes_rng: false,
                may_fail: true,
            }),
            serialization: Some(digest("custom-serialization", 4)),
            lowering: rules,
        };
        let gpu = LoweringRule::new(semantic_name("gpu-simt"), digest("custom-lowering", 5));
        let cpu = LoweringRule::new(semantic_name("cpu-vector"), digest("custom-lowering", 6));

        // The same two rules in the other order are the same semantics, so they must be the same
        // body — a canonical hash over a list the producer ordered would say otherwise, and the
        // second registration would be refused against the first as a conflict.
        let one = RegisteredSemantic::custom(declaration(vec![gpu.clone(), cpu.clone()]))
            .expect("every element is present");
        let other = RegisteredSemantic::custom(declaration(vec![cpu.clone(), gpu.clone()]))
            .expect("every element is present");
        assert_eq!(one, other);
        assert_eq!(
            one.body_hash().expect("the entry hashes"),
            other.body_hash().expect("the entry hashes")
        );

        // Two rules for one dialect: which one applies would be decided by whoever read the list
        // first, so the pair is refused rather than ordered.
        let contradictory =
            LoweringRule::new(semantic_name("gpu-simt"), digest("custom-lowering", 7));
        assert_eq!(
            RegisteredSemantic::custom(declaration(vec![gpu, contradictory])),
            Err(NumericError::DuplicateLoweringRule {
                dialect: semantic_name("gpu-simt")
            })
        );
    }

    #[test]
    fn a_reference_carries_the_body_it_expects() {
        // A schema hash is shared by every entry written against that schema, so an identity alone
        // does not pin a body: two registries can hold the same identity over different formats.
        // A reference carries the body hash as well, and `resolve_ref` is where it is compared.
        let entry = |bits: u16| {
            RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    SemanticNamespace::new("vendor-x").expect("canonical namespace"),
                    semantic_name("packed"),
                    SemanticVersion::new(1),
                    format_schema_hash().expect("the format schema hashes"),
                ),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                        storage_bits: bits,
                        signedness: NumericSignedness::Signed,
                        code: NumericCodeDescriptor::Integer,
                        scale: None,
                        zero_point: ZeroPointMode::Absent,
                        block: None,
                        exponent: None,
                        rounding: RoundingMode::NearestTiesToEven,
                        saturation: SaturationMode::Saturate,
                    })
                    .expect("a consistent descriptor"),
                    NumericRoleSet::new(&[NumericRole::Storage]).expect("one role is a role"),
                )),
            )
        };
        let mut narrow = NumericRegistry::new();
        narrow.register(entry(8)).expect("a new entry");
        let mut wide = NumericRegistry::new();
        wide.register(entry(32)).expect("a new entry");

        let reference = RegisteredSemanticRef::of(&entry(8)).expect("the entry hashes");
        // The identity resolves in both, and says nothing about which body it found.
        assert!(narrow.resolve(reference.id()).is_ok());
        assert!(wide.resolve(reference.id()).is_ok());
        // The reference resolves only against the body it was taken from.
        assert!(narrow.resolve_ref(&reference).is_ok());
        assert_eq!(
            wide.resolve_ref(&reference),
            Err(NumericError::SemanticBodyConflict {
                id: Box::new(reference.id().clone())
            })
        );
    }

    #[test]
    fn every_numeric_module_carries_the_input_path_denials() {
        // Numeric modules must not silently omit the input-path denials.
        let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"))
            .expect("the crate can read its own source");
        for line in source.lines() {
            let line = line.trim();
            // The macro's own body is where `pub mod` is allowed to appear, and a test module is
            // outside the rule in either scheme: the denials are `cfg_attr(not(test), ...)`.
            if line == "pub mod $name;"
                || line.starts_with("mod tests")
                || line.starts_with("mod numeric_tests")
            {
                continue;
            }
            assert!(
                !line.starts_with("pub mod ") && !line.starts_with("mod "),
                "`{line}` declares a module outside `numeric_module!`, so it carries no denials"
            );
        }
        assert!(source.contains("macro_rules! numeric_module"));
    }

    #[test]
    fn quant_has_no_backend_or_serving_dependency() {
        // The rule is in the tool, not in the review: the reference semantics and the numeric
        // contract sit under the graph and must not reach a backend or the serving layer.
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
                && let Some((name, _)) = line.split_once('=')
            {
                let name = name.trim().split('.').next().unwrap_or_default();
                dependencies.push(name.to_owned());
            }
        }
        let forbidden = [
            "backend", "serving", "amd", "nvidia", "intel", "vulkan", "cpu", "apple", "xdna",
            "qualcomm", "webgpu", "http", "axum", "hyper", "tokio",
        ];
        for dependency in &dependencies {
            for pattern in forbidden {
                assert!(
                    !dependency.contains(pattern),
                    "quant must not depend on `{dependency}`"
                );
            }
        }
        assert_eq!(
            dependencies,
            vec!["sha2".to_owned(), "tenta-core-types".to_owned()],
            "the dependency list grew without the card that names the consumer"
        );
        // And in particular it does not depend on the tensor crate: the dependency runs the other
        // way, because a tensor type names an element type and not the reverse.
        assert!(!dependencies.iter().any(|name| name.contains("tensor")));
    }
}

pub use codebook::{
    LiteralCodebookDraft, LiteralCodebookLimits, LiteralCodebookSemantics,
    literal_codebook_schema_hash,
};
pub use error::LiteralCodebookDefect;

pub use block::{
    BlockCodes, BlockGridLane, BlockGridLimits, BlockGridShift, BlockGridSigns, BlockScaleField,
};
