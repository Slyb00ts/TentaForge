// =============================================================================
// File: scalar.rs
// Description: Checked registered scalar byte extraction retaining original bits and identities.
// Example: decode_scalar(&registry, &element, Some(&reference), input, &mut budget)?
// =============================================================================
use crate::{
    ElementType, NumericCodeDescriptor, NumericError, NumericRegistry, NumericResult, NumericRole,
    RegisteredSemanticRef, ResolvedElement, ScalarDecodeDefect, ZeroPointMode,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarByteOrder {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarInput<'a> {
    pub bytes: &'a [u8],
    pub offset: u64,
    pub order: ScalarByteOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarBits {
    BooleanByte(u8),
    SignedInteger { bits: u8, raw: u64 },
    UnsignedInteger { bits: u8, raw: u64 },
    Float { bits: u8, raw: u64 },
    Complex32 { real: u32, imaginary: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedScalar<'a> {
    element: &'a ElementType,
    storage: Option<&'a RegisteredSemanticRef>,
    bits: ScalarBits,
}
impl<'a> DecodedScalar<'a> {
    pub const fn element(&self) -> &'a ElementType {
        self.element
    }
    pub const fn storage(&self) -> Option<&'a RegisteredSemanticRef> {
        self.storage
    }
    pub const fn bits(&self) -> ScalarBits {
        self.bits
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarDecodeLimits {
    pub elements: u64,
    pub input_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarDecodeBudget {
    limits: ScalarDecodeLimits,
    elements: u64,
    input_bytes: u64,
}
impl ScalarDecodeBudget {
    pub const fn new(limits: ScalarDecodeLimits) -> Self {
        Self {
            limits,
            elements: 0,
            input_bytes: 0,
        }
    }
    pub const fn elements(&self) -> u64 {
        self.elements
    }
    pub const fn input_bytes(&self) -> u64 {
        self.input_bytes
    }
    fn charge(&mut self, bytes: u64) -> NumericResult<()> {
        let elements = self
            .elements
            .checked_add(1)
            .ok_or(NumericError::ScalarDecode(
                ScalarDecodeDefect::CounterOverflow,
            ))?;
        let input_bytes = self
            .input_bytes
            .checked_add(bytes)
            .ok_or(NumericError::ScalarDecode(
                ScalarDecodeDefect::CounterOverflow,
            ))?;
        if elements > self.limits.elements {
            return Err(NumericError::ScalarDecode(ScalarDecodeDefect::ElementLimit));
        }
        if input_bytes > self.limits.input_bytes {
            return Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::InputByteLimit,
            ));
        }
        self.elements = elements;
        self.input_bytes = input_bytes;
        Ok(())
    }
}

pub(crate) fn validate_scalar_storage<'a>(
    registry: &'a NumericRegistry,
    element: &ElementType,
    storage: Option<&RegisteredSemanticRef>,
) -> NumericResult<(Option<&'a crate::NumericStorageDescriptor>, u16)> {
    let resolved = registry.resolve_element(element)?;
    let (id, descriptor) = match (element, resolved) {
        (ElementType::Float(value), ResolvedElement::Float(body)) => (Some(value.id()), Some(body)),
        (ElementType::Integer(value), ResolvedElement::Integer(body)) => {
            (Some(value.id()), Some(body))
        }
        (ElementType::Complex(value), ResolvedElement::Complex { component }) => {
            (Some(value.id()), Some(component))
        }
        (ElementType::Boolean, ResolvedElement::Boolean) => (None, None),
        _ => {
            return Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::UnsupportedRepresentation,
            ));
        }
    };
    match (id, storage) {
        (Some(id), Some(reference)) if id == reference.id() => {
            registry.resolve_ref(reference)?;
            if !registry
                .resolve_format(id)?
                .roles()
                .contains(NumericRole::Storage)
            {
                return Err(NumericError::RoleNotDeclared {
                    id: Box::new(id.clone()),
                    role: NumericRole::Storage,
                });
            }
        }
        (None, None) => {}
        _ => {
            return Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::InvalidReferenceAssociation,
            ));
        }
    }
    let bits = if let Some(body) = descriptor {
        if body.scale().is_some()
            || body.block().is_some()
            || body.exponent().is_some()
            || body.zero_point() != ZeroPointMode::Absent
        {
            return Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::UnsupportedRepresentation,
            ));
        }
        let bits = body.storage_bits();
        let supported = match element {
            ElementType::Integer(_) => {
                matches!(bits, 8 | 16 | 32 | 64) && *body.code() == NumericCodeDescriptor::Integer
            }
            ElementType::Float(_) => matches!(bits, 16 | 32 | 64) && body.is_float(),
            ElementType::Complex(_) => {
                bits == 32
                    && matches!(
                        body.code(),
                        NumericCodeDescriptor::IeeeFloat {
                            exponent_bits: 8,
                            mantissa_bits: 23
                        }
                    )
            }
            _ => false,
        };
        if !supported {
            return Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::UnsupportedRepresentation,
            ));
        }
        if matches!(element, ElementType::Complex(_)) {
            64
        } else {
            bits
        }
    } else {
        8
    };
    Ok((descriptor, bits))
}

/// Registry validation may allocate before checked byte extraction and read-work charging.
/// Returned bits retain source data; they supply no casts, logical Bool or model authority.
pub fn decode_scalar<'a>(
    registry: &NumericRegistry,
    element: &'a ElementType,
    storage: Option<&'a RegisteredSemanticRef>,
    input: ScalarInput<'_>,
    budget: &mut ScalarDecodeBudget,
) -> NumericResult<DecodedScalar<'a>> {
    let ScalarInput {
        bytes: input,
        offset,
        order,
    } = input;
    let (descriptor, bits) = validate_scalar_storage(registry, element, storage)?;
    let width = u64::from(bits / 8);
    let end = offset.checked_add(width).ok_or(NumericError::ScalarDecode(
        ScalarDecodeDefect::RangeOverflow,
    ))?;
    let start = usize::try_from(offset)
        .map_err(|_| NumericError::ScalarDecode(ScalarDecodeDefect::RangeOverflow))?;
    let end = usize::try_from(end)
        .map_err(|_| NumericError::ScalarDecode(ScalarDecodeDefect::RangeOverflow))?;
    let bytes = input.get(start..end).ok_or(NumericError::ScalarDecode(
        ScalarDecodeDefect::RangeOutOfBounds,
    ))?;
    let output_kind = match (element, descriptor) {
        (ElementType::Boolean, None) => 0,
        (ElementType::Complex(_), Some(_)) => 1,
        (ElementType::Integer(_), Some(body))
            if body.signedness() == crate::NumericSignedness::Signed =>
        {
            2
        }
        (ElementType::Integer(_), Some(_)) => 3,
        (ElementType::Float(_), Some(_)) => 4,
        _ => {
            return Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::UnsupportedRepresentation,
            ));
        }
    };
    let output = match output_kind {
        0 => {
            let raw = bytes.first().ok_or(NumericError::ScalarDecode(
                ScalarDecodeDefect::RangeOutOfBounds,
            ))?;
            budget.charge(width)?;
            ScalarBits::BooleanByte(*raw)
        }
        1 => {
            let real = bytes.get(..4).ok_or(NumericError::ScalarDecode(
                ScalarDecodeDefect::RangeOutOfBounds,
            ))?;
            let imaginary = bytes.get(4..).ok_or(NumericError::ScalarDecode(
                ScalarDecodeDefect::RangeOutOfBounds,
            ))?;
            budget.charge(width)?;
            ScalarBits::Complex32 {
                real: assemble(real, order) as u32,
                imaginary: assemble(imaginary, order) as u32,
            }
        }
        _ => {
            budget.charge(width)?;
            let raw = assemble(bytes, order);
            match output_kind {
                2 => ScalarBits::SignedInteger {
                    bits: bits as u8,
                    raw,
                },
                3 => ScalarBits::UnsignedInteger {
                    bits: bits as u8,
                    raw,
                },
                _ => ScalarBits::Float {
                    bits: bits as u8,
                    raw,
                },
            }
        }
    };
    Ok(DecodedScalar {
        element,
        storage,
        bits: output,
    })
}

fn assemble(bytes: &[u8], order: ScalarByteOrder) -> u64 {
    match order {
        ScalarByteOrder::Little => bytes
            .iter()
            .rev()
            .fold(0, |value, byte| (value << 8) | u64::from(*byte)),
        ScalarByteOrder::Big => bytes
            .iter()
            .fold(0, |value, byte| (value << 8) | u64::from(*byte)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComplexType, FloatType, IntegerType, standard_alias};

    fn reference(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        let id = standard_alias(registry, name).expect("registered standard identity");
        RegisteredSemanticRef::of(registry.resolve(&id).expect("registered body"))
            .expect("body hash")
    }

    #[test]
    fn every_standard_integer_retains_literal_bits_without_float_conversion() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let cases: &[(&str, &[u8], ScalarBits)] = &[
            (
                "int8",
                &[0x80],
                ScalarBits::SignedInteger { bits: 8, raw: 0x80 },
            ),
            (
                "int16",
                &[0, 0x80],
                ScalarBits::SignedInteger {
                    bits: 16,
                    raw: 0x8000,
                },
            ),
            (
                "int32",
                &[0, 0, 0, 0x80],
                ScalarBits::SignedInteger {
                    bits: 32,
                    raw: 0x80000000,
                },
            ),
            (
                "int64",
                &[0, 0, 0, 0, 0, 0, 0, 0x80],
                ScalarBits::SignedInteger {
                    bits: 64,
                    raw: 0x8000000000000000,
                },
            ),
            (
                "uint8",
                &[0xff],
                ScalarBits::UnsignedInteger { bits: 8, raw: 0xff },
            ),
            (
                "uint16",
                &[0xff, 0xff],
                ScalarBits::UnsignedInteger {
                    bits: 16,
                    raw: 0xffff,
                },
            ),
            (
                "uint32",
                &[0xff; 4],
                ScalarBits::UnsignedInteger {
                    bits: 32,
                    raw: 0xffffffff,
                },
            ),
            (
                "uint64",
                &[0xff; 8],
                ScalarBits::UnsignedInteger {
                    bits: 64,
                    raw: u64::MAX,
                },
            ),
            (
                "uint64",
                &[1, 0, 0, 0, 0, 0, 0x20, 0],
                ScalarBits::UnsignedInteger {
                    bits: 64,
                    raw: 9007199254740993,
                },
            ),
        ];
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 9,
            input_bytes: 38,
        });
        for (name, bytes, expected) in cases {
            let storage = reference(&registry, name);
            let element = ElementType::Integer(IntegerType::new(storage.id().clone()));
            let decoded = decode_scalar(
                &registry,
                &element,
                Some(&storage),
                ScalarInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut budget,
            )
            .expect("literal integer");
            assert_eq!(decoded.bits(), *expected);
            assert_eq!(decoded.element(), &element);
            assert_eq!(decoded.storage(), Some(&storage));
        }
        assert_eq!((budget.elements(), budget.input_bytes()), (9, 38));
    }

    #[test]
    fn floating_nan_payloads_keep_their_distinct_registered_identity() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let cases: &[(&str, &[u8], u8, u64)] = &[
            ("bf16", &[0xc1, 0x7f], 16, 0x7fc1),
            ("fp16", &[1, 0x7e], 16, 0x7e01),
            ("fp32", &[0x45, 0x23, 0xc1, 0x7f], 32, 0x7fc12345),
            (
                "fp64",
                &[0x23, 1, 0, 0, 0, 0, 0xf8, 0x7f],
                64,
                0x7ff8000000000123,
            ),
        ];
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 4,
            input_bytes: 16,
        });
        for (name, bytes, bits, raw) in cases {
            let storage = reference(&registry, name);
            let element = ElementType::Float(FloatType::new(storage.id().clone()));
            let result = decode_scalar(
                &registry,
                &element,
                Some(&storage),
                ScalarInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut budget,
            )
            .expect("raw NaN");
            assert_eq!(
                result.bits(),
                ScalarBits::Float {
                    bits: *bits,
                    raw: *raw
                }
            );
            assert_eq!(result.storage(), Some(&storage));
        }
    }

    #[test]
    fn complex_byte_order_is_applied_to_each_component() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "fp32");
        let element = ElementType::Complex(ComplexType::new(storage.id().clone()));
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 2,
            input_bytes: 16,
        });
        for (bytes, order) in [
            ([0, 0, 0x80, 0x3f, 0, 0, 0, 0x80], ScalarByteOrder::Little),
            ([0x3f, 0x80, 0, 0, 0x80, 0, 0, 0], ScalarByteOrder::Big),
        ] {
            let result = decode_scalar(
                &registry,
                &element,
                Some(&storage),
                ScalarInput {
                    bytes: &bytes,
                    offset: 0,
                    order,
                },
                &mut budget,
            )
            .expect("complex components");
            assert_eq!(
                result.bits(),
                ScalarBits::Complex32 {
                    real: 0x3f800000,
                    imaginary: 0x80000000
                }
            );
        }
    }

    #[test]
    fn bool_noncanonical_bytes_are_retained_without_logical_admission() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let element = ElementType::Boolean;
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 4,
            input_bytes: 4,
        });
        for raw in [0, 1, 2, 0xff] {
            assert_eq!(
                decode_scalar(
                    &registry,
                    &element,
                    None,
                    ScalarInput {
                        bytes: &[raw],
                        offset: 0,
                        order: ScalarByteOrder::Big
                    },
                    &mut budget
                )
                .expect("raw Bool")
                .bits(),
                ScalarBits::BooleanByte(raw)
            );
        }
    }

    #[test]
    fn repeated_reads_charge_shared_budget_and_refusals_leave_counters_unchanged() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let element = ElementType::Boolean;
        let input = ScalarInput {
            bytes: &[1],
            offset: 0,
            order: ScalarByteOrder::Little,
        };
        for (limits, defect) in [
            (
                ScalarDecodeLimits {
                    elements: 0,
                    input_bytes: 1,
                },
                ScalarDecodeDefect::ElementLimit,
            ),
            (
                ScalarDecodeLimits {
                    elements: 1,
                    input_bytes: 0,
                },
                ScalarDecodeDefect::InputByteLimit,
            ),
        ] {
            let mut zero_budget = ScalarDecodeBudget::new(limits);
            assert_eq!(
                decode_scalar(&registry, &element, None, input, &mut zero_budget),
                Err(NumericError::ScalarDecode(defect))
            );
            assert_eq!((zero_budget.elements(), zero_budget.input_bytes()), (0, 0));
        }
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 2,
            input_bytes: 2,
        });
        decode_scalar(&registry, &element, None, input, &mut budget).expect("first read");
        decode_scalar(&registry, &element, None, input, &mut budget)
            .expect("same byte second read");
        assert_eq!(
            decode_scalar(&registry, &element, None, input, &mut budget),
            Err(NumericError::ScalarDecode(ScalarDecodeDefect::ElementLimit))
        );
        assert_eq!((budget.elements(), budget.input_bytes()), (2, 2));
        let storage = reference(&registry, "uint64");
        let integer = ElementType::Integer(IntegerType::new(storage.id().clone()));
        let mut byte_budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 2,
            input_bytes: 7,
        });
        assert_eq!(
            decode_scalar(
                &registry,
                &integer,
                Some(&storage),
                ScalarInput {
                    bytes: &[0; 8],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut byte_budget
            ),
            Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::InputByteLimit
            ))
        );
        assert_eq!((byte_budget.elements(), byte_budget.input_bytes()), (0, 0));
    }

    #[test]
    fn checked_ranges_and_wrong_reference_do_not_charge_read_work() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "uint64");
        let wrong = reference(&registry, "int64");
        let element = ElementType::Integer(IntegerType::new(storage.id().clone()));
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 9,
            input_bytes: 99,
        });
        for (offset, bytes, defect) in [
            (u64::MAX, &[0u8; 8][..], ScalarDecodeDefect::RangeOverflow),
            (1, &[0u8; 8][..], ScalarDecodeDefect::RangeOutOfBounds),
            (0, &[][..], ScalarDecodeDefect::RangeOutOfBounds),
            (0, &[0u8; 7][..], ScalarDecodeDefect::RangeOutOfBounds),
        ] {
            assert_eq!(
                decode_scalar(
                    &registry,
                    &element,
                    Some(&storage),
                    ScalarInput {
                        bytes,
                        offset,
                        order: ScalarByteOrder::Little
                    },
                    &mut budget
                ),
                Err(NumericError::ScalarDecode(defect))
            );
        }
        assert_eq!(
            decode_scalar(
                &registry,
                &element,
                Some(&wrong),
                ScalarInput {
                    bytes: &[0; 8],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut budget
            ),
            Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::InvalidReferenceAssociation
            ))
        );
        assert_eq!((budget.elements(), budget.input_bytes()), (0, 0));
    }

    #[test]
    fn checked_counter_overflow_is_failure_atomic() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let element = ElementType::Boolean;
        for (elements, input_bytes) in [(u64::MAX, 0), (0, u64::MAX)] {
            let mut budget = ScalarDecodeBudget {
                limits: ScalarDecodeLimits {
                    elements: u64::MAX,
                    input_bytes: u64::MAX,
                },
                elements,
                input_bytes,
            };
            assert_eq!(
                decode_scalar(
                    &registry,
                    &element,
                    None,
                    ScalarInput {
                        bytes: &[1],
                        offset: 0,
                        order: ScalarByteOrder::Little
                    },
                    &mut budget
                ),
                Err(NumericError::ScalarDecode(
                    ScalarDecodeDefect::CounterOverflow
                ))
            );
            assert_eq!(
                (budget.elements(), budget.input_bytes()),
                (elements, input_bytes)
            );
        }
    }
    #[test]
    fn same_identity_different_body_and_missing_storage_role_are_refused() {
        use crate::{NumericFormat, NumericRoleSet, RegisteredSemantic, SemanticBody};
        let standard = NumericRegistry::with_standard_formats().expect("standard registry");
        let original = reference(&standard, "fp32");
        let element = ElementType::Float(FloatType::new(original.id().clone()));
        let descriptor = standard
            .resolve_format(original.id())
            .expect("original float body")
            .descriptor()
            .clone();
        let entry = RegisteredSemantic::new(
            original.id().clone(),
            SemanticBody::NumericFormat(NumericFormat::new(
                descriptor,
                NumericRoleSet::new(&[NumericRole::Compute]).expect("compute role"),
            )),
        );
        let changed = RegisteredSemanticRef::of(&entry).expect("different body reference");
        let mut registry = NumericRegistry::new();
        registry
            .register(entry)
            .expect("single actual replacement body");
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 1,
            input_bytes: 4,
        });
        let input = ScalarInput {
            bytes: &[0; 4],
            offset: 0,
            order: ScalarByteOrder::Little,
        };
        let expected = NumericError::SemanticBodyConflict {
            id: Box::new(original.id().clone()),
        };
        assert_eq!(
            decode_scalar(&registry, &element, Some(&original), input, &mut budget),
            Err(expected)
        );
        assert_eq!(
            decode_scalar(&registry, &element, Some(&changed), input, &mut budget),
            Err(NumericError::RoleNotDeclared {
                id: Box::new(original.id().clone()),
                role: NumericRole::Storage
            })
        );
        assert_eq!((budget.elements(), budget.input_bytes()), (0, 0));
    }
    #[test]
    fn six_integer_bodies_match_independent_frozen_domain_hashes_and_storage_only_roles() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let cases = [
            (
                "int16",
                [
                    0xc1, 0xe5, 0x03, 0x3b, 0x90, 0x7b, 0xb5, 0x0b, 0x40, 0x0d, 0x65, 0x7f, 0x19,
                    0x7e, 0x17, 0xfe, 0x11, 0x55, 0xd7, 0xf3, 0x9e, 0xa7, 0xfd, 0xe9, 0xed, 0x9a,
                    0xa8, 0x24, 0xd6, 0x73, 0x53, 0xb9,
                ],
            ),
            (
                "int64",
                [
                    0x07, 0xba, 0x14, 0xa6, 0x6f, 0x5c, 0xb4, 0x7d, 0x7c, 0x6e, 0x3c, 0xfd, 0xe2,
                    0x2f, 0x61, 0xab, 0xad, 0xf1, 0x7c, 0x4a, 0xe7, 0x99, 0xfa, 0xf5, 0x09, 0x64,
                    0x5a, 0xc6, 0xa6, 0x66, 0x06, 0xf9,
                ],
            ),
            (
                "uint8",
                [
                    0xe9, 0x11, 0xb1, 0xf8, 0x2b, 0x46, 0xc7, 0xc7, 0x86, 0xc0, 0x82, 0xd1, 0x34,
                    0xaf, 0x27, 0xca, 0xf7, 0xaf, 0xff, 0x79, 0x5f, 0x1f, 0x3b, 0x19, 0xe0, 0x89,
                    0x91, 0x28, 0xef, 0x64, 0x6c, 0xad,
                ],
            ),
            (
                "uint16",
                [
                    0xc6, 0xa6, 0xc0, 0x04, 0xc8, 0xe7, 0x35, 0xfc, 0x70, 0xd7, 0x91, 0x86, 0x89,
                    0x65, 0xd9, 0x70, 0xb2, 0x24, 0x23, 0x24, 0x33, 0x4c, 0x65, 0xc6, 0xdf, 0x8c,
                    0xcb, 0x4f, 0x2d, 0x13, 0x64, 0xb1,
                ],
            ),
            (
                "uint32",
                [
                    0x4b, 0x3b, 0x2f, 0x31, 0x6d, 0xab, 0x95, 0x96, 0x5a, 0x71, 0x37, 0x9c, 0xeb,
                    0x3f, 0xed, 0xbe, 0x74, 0xb8, 0x4b, 0xfd, 0x1c, 0x96, 0x74, 0xa5, 0xe9, 0x88,
                    0x8a, 0xd7, 0xe2, 0x3b, 0xc4, 0xd0,
                ],
            ),
            (
                "uint64",
                [
                    0x75, 0xed, 0x08, 0x46, 0x22, 0x2a, 0x55, 0xea, 0x0e, 0x5f, 0x45, 0x2b, 0xc6,
                    0x99, 0xc5, 0xbf, 0x08, 0xaf, 0x73, 0xef, 0x8e, 0x7a, 0xd7, 0x24, 0xb1, 0x08,
                    0xf4, 0x2c, 0x53, 0xfa, 0x6e, 0xa0,
                ],
            ),
        ];
        for (name, expected) in cases {
            let reference = reference(&registry, name);
            assert_eq!(reference.body_hash().digest(), &expected);
            let roles = registry
                .resolve_format(reference.id())
                .expect("actual integer body")
                .roles();
            assert!(roles.contains(NumericRole::Storage));
            assert!(!roles.contains(NumericRole::Compute));
            assert!(!roles.contains(NumericRole::Accumulator));
        }
    }
    #[test]
    fn unresolved_and_role_only_formats_never_read_or_charge_scalar_bytes() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 1,
            input_bytes: 8,
        });
        let fp8 = reference(&registry, "fp8-e4m3");
        let fp8_element = ElementType::Float(FloatType::new(fp8.id().clone()));
        assert_eq!(
            decode_scalar(
                &registry,
                &fp8_element,
                Some(&fp8),
                ScalarInput {
                    bytes: &[0],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut budget
            ),
            Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::UnsupportedRepresentation
            ))
        );
        let fp32 = reference(&registry, "fp32");
        let fp32_element = ElementType::Float(FloatType::new(fp32.id().clone()));
        assert_eq!(
            decode_scalar(
                &registry,
                &fp32_element,
                None,
                ScalarInput {
                    bytes: &[0; 4],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut budget
            ),
            Err(NumericError::ScalarDecode(
                ScalarDecodeDefect::InvalidReferenceAssociation
            ))
        );
        let tf32 = reference(&registry, "tf32");
        let tf32_element = ElementType::Float(FloatType::new(tf32.id().clone()));
        assert_eq!(
            decode_scalar(
                &registry,
                &tf32_element,
                Some(&tf32),
                ScalarInput {
                    bytes: &[0; 4],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut budget
            ),
            Err(NumericError::RoleNotDeclared {
                id: Box::new(tf32.id().clone()),
                role: NumericRole::Storage
            })
        );
        assert_eq!((budget.elements(), budget.input_bytes()), (0, 0));
    }
    #[test]
    fn floating_subnormals_keep_raw_bits_and_registered_identity() {
        struct Literal {
            alias: &'static str,
            bits: u8,
            raw: u64,
            little: &'static [u8],
            big: &'static [u8],
        }
        let cases = [
            Literal {
                alias: "bf16",
                bits: 16,
                raw: 0x1,
                little: &[0x01, 0x00],
                big: &[0x00, 0x01],
            },
            Literal {
                alias: "bf16",
                bits: 16,
                raw: 0x8001,
                little: &[0x01, 0x80],
                big: &[0x80, 0x01],
            },
            Literal {
                alias: "fp16",
                bits: 16,
                raw: 0x1,
                little: &[0x01, 0x00],
                big: &[0x00, 0x01],
            },
            Literal {
                alias: "fp16",
                bits: 16,
                raw: 0x8001,
                little: &[0x01, 0x80],
                big: &[0x80, 0x01],
            },
            Literal {
                alias: "fp32",
                bits: 32,
                raw: 0x1,
                little: &[0x01, 0x00, 0x00, 0x00],
                big: &[0x00, 0x00, 0x00, 0x01],
            },
            Literal {
                alias: "fp32",
                bits: 32,
                raw: 0x80000001,
                little: &[0x01, 0x00, 0x00, 0x80],
                big: &[0x80, 0x00, 0x00, 0x01],
            },
            Literal {
                alias: "fp64",
                bits: 64,
                raw: 0x1,
                little: &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
                big: &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01],
            },
            Literal {
                alias: "fp64",
                bits: 64,
                raw: 0x8000000000000001,
                little: &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80],
                big: &[0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01],
            },
        ];
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 16,
            input_bytes: 64,
        });
        for case in cases {
            let storage = reference(&registry, case.alias);
            let element = ElementType::Float(FloatType::new(storage.id().clone()));
            for (bytes, order) in [
                (case.little, ScalarByteOrder::Little),
                (case.big, ScalarByteOrder::Big),
            ] {
                let decoded = decode_scalar(
                    &registry,
                    &element,
                    Some(&storage),
                    ScalarInput {
                        bytes,
                        offset: 0,
                        order,
                    },
                    &mut budget,
                )
                .expect("minimum signed subnormal storage");
                assert_eq!(
                    decoded.bits(),
                    ScalarBits::Float {
                        bits: case.bits,
                        raw: case.raw
                    }
                );
                assert_eq!(decoded.element(), &element);
                assert_eq!(decoded.storage(), Some(&storage));
            }
        }
        assert_eq!((budget.elements(), budget.input_bytes()), (16, 64));
    }
}
