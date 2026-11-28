// =============================================================================
// File: lib.rs
// Description: The tensor type system: shapes and their relations, the logical tensor type,
//              explicit views, and shape classes with one deterministic classification.
// Example: let key = class.classify(&shape)?.cache_key();
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `tensor` says what a tensor *is*. It sits on `core-types` and on `quant`, which holds the
//! numeric half of this contract — element types, formats and the operator's numeric promise —
//! because a `TensorType` names an `ElementType` and cannot be defined without one.
//!
//! Three rules shape it, and each of them is a test rather than a paragraph:
//!
//! - a tensor type is semantics, never allocation: there is no address, no device and no memory
//!   space in any type here;
//! - a view is explicit — aliasing is readable from the value, and a reshape that would need a copy
//!   refuses instead of making one;
//! - a shape classifies the same way in every layer, because there is exactly one classification
//!   function and a classification cannot be constructed any other way.

pub mod error;
pub mod shape;
pub mod shape_class;
pub mod tensor_type;

pub use error::{TensorError, TensorResult};
pub use shape::{
    DimExpr, DimSymbol, DimTerm, RaggedShape, Shape, ShapeConstraint, ShapeEnvironment, ShapeExpr,
};
pub use shape_class::{
    ClassifiedShape, DimAssignment, PaddingPolicy, ShapeClass, ShapeClassCacheKey, ShapeClassId,
    ShapeClassSpecVersion,
};
pub use tensor_type::{
    AccessMode, Aliasing, AxisName, LogicalLayout, SparsitySpec, Strides, TensorHandle, TensorType,
    TensorTypeDraft, TensorView,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::{TensorId, TensorVersion};
    use tenta_quant::{
        CustomSemanticsDeclaration, CustomTypeId, EffectDeclaration, ElementType, FloatType,
        IntegerType, LoweringRule, NumericCodeDescriptor, NumericRegistry, NumericRole, QuantSpec,
        QuantSpecDraft, RegisteredSemantic, RegisteredSemanticId, STANDARD_FORMAT_ALIASES,
        ScaleLayout, SemanticName, SemanticNamespace, SemanticVersion, format_schema_hash,
        standard_alias,
    };

    fn registry() -> NumericRegistry {
        NumericRegistry::with_standard_formats().expect("the standard formats are consistent")
    }

    fn alias(registry: &NumericRegistry, name: &str) -> RegisteredSemanticId {
        standard_alias(registry, name).expect("a standard alias")
    }

    fn handle(id: u64, dims: Vec<u64>) -> TensorHandle {
        let registry = registry();
        handle_of(
            id,
            dims,
            ElementType::Float(FloatType::new(alias(&registry, "fp32"))),
            &registry,
        )
    }

    fn handle_of(
        id: u64,
        dims: Vec<u64>,
        element: ElementType,
        registry: &NumericRegistry,
    ) -> TensorHandle {
        let axes = ["batch", "sequence", "feature", "head"];
        let layout = LogicalLayout::new(
            dims.iter()
                .enumerate()
                .map(|(index, _)| {
                    AxisName::new(axes.get(index).copied().unwrap_or("extra")).expect("axis name")
                })
                .collect(),
        )
        .expect("distinct axis names");
        let tensor_type = TensorType::validate(
            TensorTypeDraft {
                shape: ShapeExpr::Static(Shape::new(dims)),
                element,
                logical_layout: layout,
                sparsity: None,
            },
            registry,
        )
        .expect("the layout names every axis and the element resolves");
        TensorHandle::new(
            TensorId::new(id).expect("a non-zero identity"),
            tensor_type,
            TensorVersion::initial(),
        )
    }

    fn full_view(handle: &TensorHandle, dims: Vec<u64>, access: AccessMode) -> TensorView {
        let shape = Shape::new(dims);
        let element_bits = handle
            .tensor_type()
            .element_bits()
            .expect("fp32 has a width");
        let strides = Strides::contiguous(&shape, element_bits).expect("contiguous strides");
        TensorView::new(handle.clone(), 0, shape, strides, access).expect("a well-formed view")
    }

    #[test]
    fn tensor_view_exposes_aliasing() {
        let tensor = handle(1, vec![4, 8]);
        let whole = full_view(&tensor, vec![4, 8], AccessMode::ReadOnly);

        let rows_01 = whole.slice(0, 0, 2).expect("the first two rows");
        let rows_23 = whole.slice(0, 2, 2).expect("the last two rows");
        let rows_12 = whole.slice(0, 1, 2).expect("the middle two rows");

        // Disjoint slices are disjoint, and the overlap of the two that share a row is a value
        // carrying the byte where they first meet.
        assert_eq!(rows_01.aliasing(&rows_23), Aliasing::Disjoint);
        assert_eq!(
            rows_01.aliasing(&rows_12),
            Aliasing::MayOverlap {
                first_shared_bit: 256
            }
        );
        assert!(rows_01.aliasing(&rows_12).may_share_bits());
        assert_eq!(whole.aliasing(&whole.clone()), Aliasing::Identical);

        // A transpose is the same bytes read in another order, and it says so instead of looking
        // like a new tensor.
        let transposed = whole.transpose(&[1, 0]).expect("a permutation");
        assert_eq!(transposed.shape(), &Shape::new(vec![8, 4]));
        assert_eq!(
            whole.aliasing(&transposed),
            Aliasing::MayOverlap {
                first_shared_bit: 0
            }
        );

        // Two tensors are two tensors. Whether their allocations touch is a memory-runtime
        // question, and this crate does not answer it by guessing.
        assert_eq!(
            whole.aliasing(&full_view(
                &handle(2, vec![4, 8]),
                vec![4, 8],
                AccessMode::ReadOnly
            )),
            Aliasing::DistinctTensors
        );

        // Overlap alone is not a conflict; overlap with a writer is.
        let writer = full_view(&tensor, vec![4, 8], AccessMode::ReadWrite)
            .slice(0, 2, 2)
            .expect("the last two rows");
        assert!(!rows_01.write_conflicts_with(&rows_12));
        assert!(rows_12.write_conflicts_with(&writer));
        assert!(!rows_01.write_conflicts_with(&writer));

        // A reshape of a non-contiguous view would be a copy, and a copy is a cost the plan has to
        // see, so the view refuses to be one.
        assert_eq!(
            transposed.try_reshape(Shape::new(vec![32])),
            Err(TensorError::ReshapeRequiresMaterialization)
        );
        assert!(whole.try_reshape(Shape::new(vec![32])).is_ok());
        assert_eq!(
            whole.try_reshape(Shape::new(vec![33])),
            Err(TensorError::ReshapeElementCountMismatch { from: 32, to: 33 })
        );

        // A broadcast view aliases itself. Reading one is legal and says so; writing one is not.
        let broadcast = TensorView::new(
            tensor.clone(),
            0,
            Shape::new(vec![4, 8]),
            Strides::new(vec![0, 32]),
            AccessMode::ReadOnly,
        )
        .expect("a readable broadcast");
        assert_eq!(broadcast.is_self_overlapping(), Ok(true));
        assert_eq!(whole.is_self_overlapping(), Ok(false));
        assert_eq!(
            TensorView::new(
                tensor,
                0,
                Shape::new(vec![4, 8]),
                Strides::new(vec![0, 32]),
                AccessMode::ReadWrite,
            ),
            Err(TensorError::SelfOverlappingWriteView)
        );

        // A view that leaves its tensor is not a view of it. Four rows exist, so a slice of four
        // starting at the third row names bits the tensor does not have, and the refusal happens
        // where the slice is taken rather than where somebody later reads past the end.
        assert_eq!(whole.slice(0, 3, 4), Err(TensorError::ViewOutOfBounds));
        assert_eq!(whole.slice(1, 0, 9), Err(TensorError::ViewOutOfBounds));
        assert!(whole.slice(0, 3, 1).is_ok());
        // A negative stride walked past the start of the tensor leaves it at the other end.
        let reversed = whole
            .transpose(&[1, 0])
            .expect("a permutation")
            .transpose(&[1, 0])
            .expect("a permutation");
        assert_eq!(reversed.shape(), &Shape::new(vec![4, 8]));

        // A permutation is a permutation: repeating an axis and naming one that does not exist are
        // both refusals, not a reordering with a dropped axis.
        assert_eq!(
            whole.transpose(&[0, 0]),
            Err(TensorError::MalformedPermutation)
        );
        assert_eq!(
            whole.transpose(&[0, 2]),
            Err(TensorError::MalformedPermutation)
        );
        assert_eq!(
            whole.transpose(&[0]),
            Err(TensorError::RankMismatch {
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn tensor_type_is_semantics_not_allocation() {
        let registry = registry();
        let element = ElementType::Float(FloatType::new(alias(&registry, "fp32")));
        let draft = |element: ElementType, axes: Vec<&str>| TensorTypeDraft {
            shape: ShapeExpr::Static(Shape::new(vec![4, 8])),
            element,
            logical_layout: LogicalLayout::new(
                axes.into_iter()
                    .map(|axis| AxisName::new(axis).expect("axis name"))
                    .collect(),
            )
            .expect("distinct names"),
            sparsity: None,
        };
        assert_eq!(
            TensorType::validate(draft(element.clone(), vec!["batch"]), &registry),
            Err(TensorError::LayoutRankMismatch {
                shape: 2,
                layout: 1
            })
        );
        assert_eq!(
            LogicalLayout::new(vec![
                AxisName::new("batch").expect("axis name"),
                AxisName::new("batch").expect("axis name")
            ]),
            Err(TensorError::DuplicateAxisName)
        );
        assert_eq!(
            SparsitySpec::structured(4, 4),
            Err(TensorError::MalformedSparsity { n: 4, m: 4 })
        );
        assert!(SparsitySpec::structured(2, 4).is_ok());

        let mut complete = draft(element, vec!["batch", "feature"]);
        complete.sparsity = Some(SparsitySpec::structured(2, 4).expect("a pattern"));
        // An axis name is an identifier that reaches this crate from a graph file, so its charset
        // rule is a refusal on external input and is exercised as one.
        assert_eq!(AxisName::new("Batch"), Err(TensorError::MalformedAxisName));
        assert_eq!(AxisName::new(""), Err(TensorError::MalformedAxisName));
        assert_eq!(
            AxisName::new("batch size"),
            Err(TensorError::MalformedAxisName)
        );
        assert!(AxisName::new("batch-2").is_ok());

        let tensor = TensorType::validate(complete, &registry).expect("a well-formed tensor type");
        assert_eq!(tensor.shape().rank(), 2);
        assert!(tensor.sparsity().is_some());
        assert_eq!(tensor.element_bits(), Some(32));
        assert!(matches!(tensor.element(), ElementType::Float(_)));

        // The invariant this test is named after is checked mechanically, not by reading the struct
        // definition: no field of any type in this crate may name an address, a pointer, a device
        // or a memory space. A field added tomorrow fails here instead of passing review.
        let forbidden = [
            "addr",
            "ptr",
            "pointer",
            "device",
            "memory_space",
            "memoryspace",
            "physical",
            "alloc",
            "vram",
            "gpu",
            "backend",
        ];
        let mut inspected = 0_usize;
        let mut offenders = Vec::new();
        let source_root = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        for entry in std::fs::read_dir(source_root).expect("the crate can read its own source") {
            let path = entry.expect("a readable directory entry").path();
            let text = std::fs::read_to_string(&path).expect("a readable source file");
            let mut in_struct = false;
            for line in text.lines() {
                let trimmed = line.trim();
                if !in_struct {
                    in_struct = (trimmed.starts_with("pub struct ")
                        || trimmed.starts_with("struct "))
                        && trimmed.ends_with('{');
                    continue;
                }
                if trimmed == "}" {
                    in_struct = false;
                    continue;
                }
                if trimmed.starts_with("//") || trimmed.is_empty() {
                    continue;
                }
                inspected += 1;
                let lower = trimmed.to_ascii_lowercase();
                for token in forbidden {
                    if lower.contains(token) {
                        offenders.push(format!("{}: {trimmed}", path.display()));
                    }
                }
            }
        }
        assert!(
            inspected > 10,
            "the scan found almost no fields, so it proves nothing"
        );
        assert!(
            offenders.is_empty(),
            "physical location is not tensor semantics: {offenders:?}"
        );
    }

    #[test]
    fn an_unregistered_custom_element_never_becomes_a_tensor() {
        // The refusal is the type's, not a caller's: there is no constructor that skips the
        // registry, so a `Custom` nobody registered cannot be inside a `TensorType` at all — and a
        // view over one cannot exist either, because a view is built from a tensor.
        let registry = registry();
        let opaque = CustomTypeId::new(RegisteredSemanticId::new(
            SemanticNamespace::new("vendor-y").expect("canonical namespace"),
            SemanticName::new("opaque").expect("canonical name"),
            SemanticVersion::new(1),
            format_schema_hash().expect("the format schema hashes"),
        ));
        let draft = |element: ElementType| TensorTypeDraft {
            shape: ShapeExpr::Static(Shape::new(vec![4, 8])),
            element,
            logical_layout: LogicalLayout::new(vec![
                AxisName::new("batch").expect("axis name"),
                AxisName::new("feature").expect("axis name"),
            ])
            .expect("distinct names"),
            sparsity: None,
        };
        assert!(matches!(
            TensorType::validate(draft(ElementType::Custom(opaque)), &registry),
            Err(TensorError::Numeric(_))
        ));

        // A registered one is a legal tensor type and still has no view: nothing in this crate
        // knows how a custom code is laid out, so the width is unknown and every view refuses
        // rather than guessing a stride.
        let mut registry = registry;
        let entry = RegisteredSemantic::custom(CustomSemanticsDeclaration {
            namespace: SemanticNamespace::new("vendor-x").expect("canonical namespace"),
            name: SemanticName::new("ternary-packed").expect("canonical name"),
            version: SemanticVersion::new(1),
            schema_hash: Some(format_schema_hash().expect("hashes")),
            verifier: Some(format_schema_hash().expect("hashes")),
            reference: Some(format_schema_hash().expect("hashes")),
            effects: Some(EffectDeclaration {
                mutates_state: false,
                communicates: false,
                consumes_rng: false,
                may_fail: true,
            }),
            serialization: Some(format_schema_hash().expect("hashes")),
            lowering: vec![LoweringRule::new(
                SemanticName::new("gpu-simt").expect("canonical name"),
                format_schema_hash().expect("hashes"),
            )],
        })
        .expect("every element is present");
        let id = entry.id().clone();
        registry.register(entry).expect("a new entry");

        let custom =
            TensorType::validate(draft(ElementType::Custom(CustomTypeId::new(id))), &registry)
                .expect("a registered custom element resolves");
        assert_eq!(custom.element_bits(), None);
        let handle = TensorHandle::new(
            TensorId::new(9).expect("a non-zero identity"),
            custom,
            TensorVersion::initial(),
        );
        assert_eq!(
            TensorView::new(
                handle,
                0,
                Shape::new(vec![4, 8]),
                Strides::new(vec![256, 32]),
                AccessMode::ReadOnly,
            ),
            Err(TensorError::ElementWidthUnknown)
        );
    }

    #[test]
    fn a_sub_byte_element_has_an_expressible_view() {
        // Which registered formats are narrower than a byte is read out of the registry, not
        // counted in a comment. `STANDARD_FORMAT_ALIASES` is the same list `with_standard_formats`
        // checks itself against, so a sub-byte format added there is swept here on the next run
        // instead of waiting for three sentences to be updated by hand.
        let mut registry = registry();
        let fp32 = alias(&registry, "fp32");
        let mut planned = Vec::new();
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
                let reference = tenta_quant::RegisteredSemanticRef::of(
                    registry.resolve(&id).expect("literal entry"),
                )
                .expect("literal reference");
                assert!(matches!(
                    registry.resolve_format(&id),
                    Err(tenta_quant::NumericError::SemanticKindMismatch {
                        expected: tenta_quant::SemanticKind::NumericFormat,
                        found: tenta_quant::SemanticKind::LiteralCodebook,
                        ..
                    })
                ));
                let book = registry
                    .resolve_literal_codebook(&reference)
                    .expect("typed table");
                assert_eq!(
                    book.roles(),
                    &tenta_quant::NumericRoleSet::new(&[tenta_quant::NumericRole::Storage])
                        .expect("storage role")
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
                assert!(
                    matches!(registry.resolve_format(&id), Err(tenta_quant::NumericError::SemanticKindMismatch { expected: tenta_quant::SemanticKind::NumericFormat, found: tenta_quant::SemanticKind::BlockStorage, id: refused }) if refused.as_ref() == &id)
                );
                let reference = tenta_quant::RegisteredSemanticRef::of(
                    registry.resolve(&id).expect("registered block"),
                )
                .expect("full block reference");
                let block = registry
                    .resolve_block_storage(&reference)
                    .expect("typed storage block");
                assert_eq!(
                    block.roles(),
                    &tenta_quant::NumericRoleSet::new(&[NumericRole::Storage])
                        .expect("storage role")
                );
                continue;
            }
            // The affine family is one identity over many widths (ADR-0012 amendment of
            // 2026-10-07); a tensor's width is its instance's, not the family's.
            if *name == "mlx-affine" {
                assert!(matches!(
                    registry.resolve_format(&id),
                    Err(tenta_quant::NumericError::SemanticKindMismatch {
                        found: tenta_quant::SemanticKind::AffineFamily,
                        ..
                    })
                ));
                continue;
            }
            let format = registry
                .resolve_format(&id)
                .expect("a standard alias names a format");
            if !format.roles().contains(NumericRole::Storage) {
                continue;
            }
            let descriptor = format.descriptor();
            let bits = u32::from(descriptor.storage_bits());
            if bits >= 8 {
                continue;
            }
            let element = match descriptor.code() {
                NumericCodeDescriptor::IeeeFloat { .. } => {
                    Ok(ElementType::Float(FloatType::new(id.clone())))
                }
                NumericCodeDescriptor::Integer => {
                    Ok(ElementType::Integer(IntegerType::new(id.clone())))
                }
                // A lookup or microscaled code is a quantized element. The spec takes its scale,
                // zero point and block from the format itself, which is exactly what validation
                // compares them against.
                _ => Err(QuantSpecDraft {
                    storage: id.clone(),
                    compute: fp32.clone(),
                    accumulator: fp32.clone(),
                    group_size: match descriptor.scale().map(|scale| scale.layout()) {
                        Some(ScaleLayout::PerGroup { group_size }) => Some(group_size),
                        _ => None,
                    },
                    scale_layout: descriptor
                        .scale()
                        .map_or(ScaleLayout::PerTensor, |scale| scale.layout()),
                    zero_point: descriptor.zero_point(),
                    block_shape: descriptor.block().cloned(),
                    rounding: descriptor.rounding(),
                    saturation: descriptor.saturation(),
                }),
            };
            planned.push(((*name).to_owned(), bits, element));
        }

        let mut swept = Vec::new();
        for (index, (name, bits, element)) in planned.into_iter().enumerate() {
            let element = match element {
                Ok(element) => element,
                Err(draft) => {
                    let spec = QuantSpec::validate(draft, &registry)
                        .unwrap_or_else(|error| panic!("{name} is a consistent spec: {error}"));
                    let id = registry
                        .register_quant_spec(spec)
                        .expect("a spec nobody registered");
                    ElementType::Quantized(id)
                }
            };
            let tensor = handle_of(100 + index as u64, vec![4, 8], element, &registry);
            assert_eq!(
                tensor.tensor_type().element_bits(),
                Some(bits),
                "{name} lost its width"
            );
            let shape = Shape::new(vec![4, 8]);
            let strides = Strides::contiguous(&shape, bits).expect("contiguous strides");
            assert_eq!(strides.steps(), [i64::from(bits) * 8, i64::from(bits)]);
            let view = TensorView::new(tensor, 0, shape, strides, AccessMode::ReadWrite)
                .unwrap_or_else(|error| panic!("{name} has no expressible view: {error}"));
            assert!(view.is_contiguous().expect("the strides compute"));
            // A row of eight elements of `bits` bits starts exactly `8 * bits` bits in: the
            // arithmetic is exact rather than rounded up to a byte, which is the whole reason the
            // unit is a bit.
            let second = view.slice(0, 1, 1).expect("one row");
            assert_eq!(second.offset_bits(), u64::from(bits) * 8, "{name}");
            assert_eq!(
                view.slice(0, 0, 1).expect("one row").aliasing(&second),
                Aliasing::Disjoint,
                "{name}"
            );
            swept.push(name);
        }
        assert!(
            swept.len() > 1,
            "the sweep found no sub-byte format, so it proves nothing"
        );
        // The float sub-byte code is in the sweep. It is named here because a count written from
        // memory once omitted it, and the sweep is what makes the omission impossible to repeat.
        assert!(swept.contains(&"fp4-e2m1".to_owned()), "{swept:?}");
        assert!(swept.contains(&"int4".to_owned()), "{swept:?}");
    }

    // -------------------------------------------------------------------------------------------
    // The numeric contract
    // -------------------------------------------------------------------------------------------

    #[test]
    fn tensor_has_no_backend_or_serving_dependency() {
        // The rule is in the tool, not in the review: this crate sits under the graph and must not
        // reach a backend or the serving layer to name a number.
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
                // `sha2.workspace = true` names the dependency `sha2`.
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
                    "tensor must not depend on `{dependency}`"
                );
            }
        }
        assert_eq!(
            dependencies,
            vec!["tenta-core-types".to_owned(), "tenta-quant".to_owned()],
            "the dependency list grew without the card that names the consumer"
        );
    }
}
