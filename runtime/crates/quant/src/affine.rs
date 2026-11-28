// =============================================================================
// File: affine.rs
// Description: The registered affine family (ADR-0012 amendment of 2026-10-07): unsigned codes packed as one little-endian bit stream per group in 32-bit words, a scale and a bias per group stored apart, and each value `scale · q + bias` rounded once to binary32; one identity for every admitted width, group and parameter scalar.
// Example: decode_affine_groups(&registry, &family, instance, groups, &mut output, &mut budget)?
// =============================================================================

//! **One identity, its parameters per tensor.** PM decision D2 (2026-10-06) registers MLX's affine
//! quantization as one parameterized family rather than one identity per setting. The body names
//! the admitted code widths, group sizes and parameter scalars; a tensor names one of each as its
//! [`AffineInstance`], and the decode refuses any instance the family does not admit.
//!
//! **The physical layout.** A group of `g` values at `b` bits is `g · b / 32` little-endian 32-bit
//! words — whole words for every admitted pair — read as one bit stream, least significant bit
//! first: code `k` is bits `k · b` to `k · b + b - 1`, and a 3-, 5- or 6-bit code may straddle two
//! words. The group's scale and bias are one scalar each, of the instance's parameter scalar, held
//! in their own tensors (sidecars), little-endian.
//!
//! **The value.** `w = scale · q + bias` with `q` unsigned in `[0, 2^b - 1]`, the scale and bias
//! widened exactly to binary32, the product exact, the sum rounded once to binary32, to nearest
//! with ties to even — what a fused multiply-add in binary32 answers. A NaN anywhere is the
//! canonical quiet NaN `0x7fc0_0000`; an infinite scale times a zero code is that NaN; infinities of
//! opposite signs sum to it; an exact zero sum is `+0` unless both terms are `-0`.

use crate::block::{BlockDecodeBudget, DecodedBlock, pack_lattice, validate_reference};
use crate::canonical::{CanonicalWriter, schema};
use crate::{
    AffineFamilyDefect, BlockDecodeDefect, NumericError, NumericRegistry, NumericResult,
    NumericRole, NumericRoleSet, RegisteredSemantic, RegisteredSemanticId, RegisteredSemanticRef,
    ScalarByteOrder, SemanticBody, SemanticKind, SemanticName, SemanticNamespace, SemanticVersion,
    standard_alias,
};
use tenta_core_types::ContentHash;

/// The most code widths, groups and parameter scalars one family names.
const MAX_CODE_WIDTHS: usize = 8;
const MAX_GROUPS: usize = 16;
const MAX_GROUP: u64 = 4096;
const MAX_PARAMETERS: usize = 3;

/// An affine family as declared, before its fields are checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineFamilyDraft {
    /// The admitted code widths, strictly ascending, each 1 to 8 bits.
    pub code_bits: Vec<u8>,
    /// The admitted group sizes, strictly ascending.
    pub groups: Vec<u64>,
    /// The admitted scale-and-bias scalars, full references to the standard `fp32`, `fp16` or
    /// `bf16` bodies, in their standard order.
    pub parameters: Vec<RegisteredSemanticRef>,
    /// The value scalar: the standard `fp32`.
    pub output: RegisteredSemanticRef,
    /// The width of the words the codes are packed in: 32.
    pub word_bits: u8,
    /// The byte order of the words and of the parameters: little-endian.
    pub wire_order: ScalarByteOrder,
    pub roles: NumericRoleSet,
}

/// A checked affine family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineFamilySemantics {
    draft: Box<AffineFamilyDraft>,
}

impl AffineFamilySemantics {
    #[must_use]
    pub fn code_bits(&self) -> &[u8] {
        &self.draft.code_bits
    }
    #[must_use]
    pub fn groups(&self) -> &[u64] {
        &self.draft.groups
    }
    #[must_use]
    pub fn parameters(&self) -> &[RegisteredSemanticRef] {
        &self.draft.parameters
    }
    #[must_use]
    pub const fn output(&self) -> &RegisteredSemanticRef {
        &self.draft.output
    }
    #[must_use]
    pub const fn word_bits(&self) -> u8 {
        self.draft.word_bits
    }
    #[must_use]
    pub const fn wire_order(&self) -> ScalarByteOrder {
        self.draft.wire_order
    }
    #[must_use]
    pub const fn roles(&self) -> &NumericRoleSet {
        &self.draft.roles
    }

    /// Checks every reference the body names against `registry`: each parameter is the standard
    /// `fp32`, `fp16` or `bf16` body and the output is the standard `fp32`.
    pub(crate) fn validate_references(&self, registry: &NumericRegistry) -> NumericResult<()> {
        for parameter in self.parameters() {
            parameter_scalar(registry, parameter)?;
        }
        validate_reference(
            registry,
            self.output(),
            "fp32",
            32,
            8,
            23,
            &[
                NumericRole::Storage,
                NumericRole::Compute,
                NumericRole::Accumulator,
            ],
        )
        .map_err(|_| family(AffineFamilyDefect::OutputReference))
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer
            .u8(self.word_bits())
            .u8(match self.wire_order() {
                ScalarByteOrder::Little => 1,
                ScalarByteOrder::Big => 2,
            })
            .u64(self.code_bits().len() as u64);
        for bits in self.code_bits() {
            writer.u8(*bits);
        }
        writer.u64(self.groups().len() as u64);
        for group in self.groups() {
            writer.u64(*group);
        }
        writer.u64(self.parameters().len() as u64);
        for parameter in self.parameters() {
            parameter.id().encode(writer);
            writer.digest(parameter.body_hash());
        }
        self.output().id().encode(writer);
        writer.digest(self.output().body_hash());
        // The reconstruction this schema has: the exact product plus the bias, rounded once to
        // the output to nearest, ties to even.
        writer.u8(1);
        self.roles().encode(writer);
    }
}

fn family(defect: AffineFamilyDefect) -> NumericError {
    NumericError::AffineFamily(defect)
}

/// The standard scalar a parameter reference names, with its width in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParameterScalar {
    Fp32,
    Fp16,
    Bf16,
}

impl ParameterScalar {
    const fn bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Fp16 | Self::Bf16 => 2,
        }
    }

    /// The parameter widened exactly to the binary32 word of the same value.
    fn word(self, raw: &[u8]) -> u32 {
        match (self, raw) {
            (Self::Fp32, &[a, b, c, d]) => u32::from_le_bytes([a, b, c, d]),
            (Self::Bf16, &[a, b]) => u32::from(u16::from_le_bytes([a, b])) << 16,
            (Self::Fp16, &[a, b]) => half_word(u16::from_le_bytes([a, b])),
            _ => 0x7fc0_0000,
        }
    }
}

/// An IEEE binary16 value as the binary32 word of the same value; a NaN stays a NaN.
fn half_word(half: u16) -> u32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from((half >> 10) & 31);
    let fraction = u32::from(half & 1023);
    match exponent {
        31 => sign | 0x7f80_0000 | (fraction << 13),
        0 if fraction == 0 => sign,
        0 => {
            // `fraction · 2^-24`: normal in binary32, its exponent the leading bit's position.
            let leading = 31 - fraction.leading_zeros();
            sign | ((103 + leading) << 23) | ((fraction << (23 - leading)) & 0x007f_ffff)
        }
        _ => sign | ((exponent + 112) << 23) | (fraction << 13),
    }
}

fn parameter_scalar(
    registry: &NumericRegistry,
    reference: &RegisteredSemanticRef,
) -> NumericResult<ParameterScalar> {
    let storage_compute = [NumericRole::Storage, NumericRole::Compute];
    let every_role = [
        NumericRole::Storage,
        NumericRole::Compute,
        NumericRole::Accumulator,
    ];
    for (name, scalar, bits, exponent, mantissa, roles) in [
        ("fp32", ParameterScalar::Fp32, 32, 8, 23, &every_role[..]),
        ("fp16", ParameterScalar::Fp16, 16, 5, 10, &storage_compute[..]),
        ("bf16", ParameterScalar::Bf16, 16, 8, 7, &storage_compute[..]),
    ] {
        if reference.id() == &standard_alias(registry, name)? {
            validate_reference(registry, reference, name, bits, exponent, mantissa, roles)
                .map_err(|_| family(AffineFamilyDefect::ParameterReference))?;
            return Ok(scalar);
        }
    }
    Err(family(AffineFamilyDefect::ParameterReference))
}

/// Where a parameter's standard alias stands in the registry's list, for the canonical order.
fn parameter_ordinal(reference: &RegisteredSemanticRef) -> Option<usize> {
    crate::STANDARD_FORMAT_ALIASES
        .iter()
        .position(|alias| *alias == reference.id().name().as_str())
}

fn strictly_ascending<T: PartialOrd>(values: &[T]) -> bool {
    values
        .windows(2)
        .all(|pair| matches!(pair, [first, second] if first < second))
}

impl NumericRegistry {
    /// Checks an affine family's fields against each other and against this registry.
    pub fn validate_affine_family(
        &self,
        draft: AffineFamilyDraft,
    ) -> NumericResult<AffineFamilySemantics> {
        if draft.code_bits.is_empty()
            || draft.code_bits.len() > MAX_CODE_WIDTHS
            || !strictly_ascending(&draft.code_bits)
            || draft.code_bits.iter().any(|bits| !(1..=8).contains(bits))
        {
            return Err(family(AffineFamilyDefect::CodeWidths));
        }
        if draft.groups.is_empty()
            || draft.groups.len() > MAX_GROUPS
            || !strictly_ascending(&draft.groups)
            || draft
                .groups
                .iter()
                .any(|group| *group == 0 || *group > MAX_GROUP)
        {
            return Err(family(AffineFamilyDefect::Groups));
        }
        if draft.word_bits != 32 {
            return Err(family(AffineFamilyDefect::WordWidth));
        }
        if draft.wire_order != ScalarByteOrder::Little {
            return Err(family(AffineFamilyDefect::WireOrder));
        }
        for bits in &draft.code_bits {
            for group in &draft.groups {
                if (u64::from(*bits) * group) % u64::from(draft.word_bits) != 0 {
                    return Err(family(AffineFamilyDefect::WordAlignment));
                }
            }
        }
        let ordinals: Option<Vec<usize>> =
            draft.parameters.iter().map(parameter_ordinal).collect();
        if draft.parameters.is_empty()
            || draft.parameters.len() > MAX_PARAMETERS
            || !ordinals.is_some_and(|ordinals| strictly_ascending(&ordinals))
        {
            return Err(family(AffineFamilyDefect::Parameters));
        }
        if draft.roles != NumericRoleSet::new(&[NumericRole::Storage])? {
            return Err(family(AffineFamilyDefect::RoleMismatch));
        }
        let body = AffineFamilySemantics {
            draft: Box::new(draft),
        };
        body.validate_references(self)?;
        Ok(body)
    }

    /// Resolves a reference that must name an affine family, with its references checked.
    pub fn resolve_affine_family(
        &self,
        reference: &RegisteredSemanticRef,
    ) -> NumericResult<&AffineFamilySemantics> {
        let entry = self.resolve_ref(reference)?;
        let SemanticBody::AffineFamily(body) = entry.body() else {
            return Err(NumericError::SemanticKindMismatch {
                id: Box::new(reference.id().clone()),
                expected: SemanticKind::AffineFamily,
                found: entry.body().kind(),
            });
        };
        let expected = affine_family_schema_hash()?;
        if reference.id().schema_hash() != &expected {
            return Err(NumericError::SemanticHashConflict {
                id: Box::new(reference.id().clone()),
                registered: Box::new(expected),
            });
        }
        body.validate_references(self)?;
        Ok(body)
    }
}

/// The schema every affine family is written against.
pub fn affine_family_schema_hash() -> NumericResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("affine-family-semantics").u32(1);
    Ok(writer.hash(schema("numeric-affine-family-schema", 1)?))
}

/// The standard family `mlx-affine`: MLX's bits 2, 3, 4, 5, 6 and 8 at groups 32, 64 and 128, its
/// scales and biases in `fp32`, `fp16` or `bf16`.
pub(crate) fn initial_affine_family(
    registry: &NumericRegistry,
    name: &str,
) -> NumericResult<RegisteredSemantic> {
    if name != "mlx-affine" {
        return Err(NumericError::BlockProfile(
            crate::BlockProfileDefect::ReferenceAssociation,
        ));
    }
    let reference = |alias: &str| -> NumericResult<RegisteredSemanticRef> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(registry, alias)?)?)
    };
    let body = registry.validate_affine_family(AffineFamilyDraft {
        code_bits: vec![2, 3, 4, 5, 6, 8],
        groups: vec![32, 64, 128],
        parameters: vec![reference("fp32")?, reference("fp16")?, reference("bf16")?],
        output: reference("fp32")?,
        word_bits: 32,
        wire_order: ScalarByteOrder::Little,
        roles: NumericRoleSet::new(&[NumericRole::Storage])?,
    })?;
    Ok(RegisteredSemantic::new(
        RegisteredSemanticId::new(
            SemanticNamespace::new("numeric")?,
            SemanticName::new(name)?,
            SemanticVersion::new(1),
            affine_family_schema_hash()?,
        ),
        SemanticBody::AffineFamily(body),
    ))
}

/// **One tensor's setting within a family**: its code width, its group and its parameter scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineInstance<'a> {
    pub bits: u8,
    pub group: u64,
    pub parameter: &'a RegisteredSemanticRef,
}

/// **Whole groups of one tensor, as stored**: their code words' bytes, one scale and one bias each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineGroups<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub biases: &'a [u8],
}

/// **Every value of whole groups of an affine tensor**, as binary32 words, `output.len() / group`
/// groups of them.
///
/// The family is resolved by its full reference and the instance is held to it. Every length,
/// the budget's three counters and the instance are checked before anything is written; a refusal
/// leaves `output` and `budget` as they were. The budget counts groups as blocks.
pub fn decode_affine_groups<'a>(
    registry: &NumericRegistry,
    family_reference: &'a RegisteredSemanticRef,
    instance: AffineInstance<'_>,
    input: AffineGroups<'_>,
    output: &'a mut [u32],
    budget: &mut BlockDecodeBudget,
) -> NumericResult<DecodedBlock<'a>> {
    let body = registry.resolve_affine_family(family_reference)?;
    if !body.roles().contains(NumericRole::Storage) {
        return Err(NumericError::RoleNotDeclared {
            id: Box::new(family_reference.id().clone()),
            role: NumericRole::Storage,
        });
    }
    if !body.code_bits().contains(&instance.bits)
        || !body.groups().contains(&instance.group)
        || !body.parameters().contains(instance.parameter)
    {
        return Err(family(AffineFamilyDefect::InstanceOutsideFamily));
    }
    let scalar = parameter_scalar(registry, instance.parameter)?;
    let group = usize::try_from(instance.group)
        .map_err(|_| NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
    if output.is_empty() || !output.len().is_multiple_of(group) {
        return Err(NumericError::BlockDecode(
            BlockDecodeDefect::OutputLengthMismatch,
        ));
    }
    let groups = output.len() / group;
    let code_bytes = group * usize::from(instance.bits) / 8;
    let width = scalar.bytes();
    if Some(input.codes.len()) != groups.checked_mul(code_bytes)
        || Some(input.scales.len()) != groups.checked_mul(width)
        || Some(input.biases.len()) != groups.checked_mul(width)
    {
        return Err(family(AffineFamilyDefect::InputLength));
    }
    let bytes = input
        .codes
        .len()
        .checked_add(input.scales.len())
        .and_then(|sum| sum.checked_add(input.biases.len()))
        .ok_or(NumericError::BlockDecode(BlockDecodeDefect::CounterOverflow))?;
    let next = budget.preflight(groups as u64, bytes as u64, output.len() as u64)?;
    budget.commit(next);
    let bits = usize::from(instance.bits);
    let mask = (1_u32 << bits) - 1;
    for ((values, codes), (scale, bias)) in output
        .chunks_exact_mut(group)
        .zip(input.codes.chunks_exact(code_bytes))
        .zip(
            input
                .scales
                .chunks_exact(width)
                .zip(input.biases.chunks_exact(width)),
        )
    {
        let (scale, bias) = (scalar.word(scale), scalar.word(bias));
        for (position, value) in values.iter_mut().enumerate() {
            let bit = position * bits;
            let low = codes.get(bit / 8).copied().unwrap_or(0);
            let high = codes.get(bit / 8 + 1).copied().unwrap_or(0);
            let window = u32::from(u16::from_le_bytes([low, high]));
            *value = affine_word(scale, (window >> (bit % 8)) & mask, bias);
        }
    }
    Ok(DecodedBlock::new(family_reference, output))
}

/// A binary32 word's class: NaN, an infinity, or a finite `±m · 2^e` with `m < 2^24`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lattice {
    Nan,
    Infinite { negative: bool },
    Finite { negative: bool, magnitude: u64, exponent: i32 },
}

fn lattice(word: u32) -> Lattice {
    let negative = word >> 31 != 0;
    let exponent = (word >> 23) & 255;
    let fraction = word & 0x007f_ffff;
    match exponent {
        255 if fraction != 0 => Lattice::Nan,
        255 => Lattice::Infinite { negative },
        0 => Lattice::Finite {
            negative,
            magnitude: u64::from(fraction),
            exponent: -149,
        },
        _ => Lattice::Finite {
            negative,
            magnitude: u64::from((1 << 23) | fraction),
            exponent: exponent as i32 - 150,
        },
    }
}

/// **`scale · code + bias`, rounded once to binary32.** The product is exact (a 24-bit significand
/// times a code below 2^8); the sum is aligned exactly in 128 bits or, when the two exponents are
/// more than 90 apart, the smaller term — then wholly below the result's rounding position — is
/// kept only as its sign, one unit below the larger term shifted by 59 bits. The sum is narrowed to
/// 62 significant bits with a sticky bit and packed by the one original lattice packer.
fn affine_word(scale: u32, code: u32, bias: u32) -> u32 {
    const NAN: u32 = 0x7fc0_0000;
    let infinity = |negative: bool| (u32::from(negative) << 31) | 0x7f80_0000;
    let ((product_negative, product_magnitude, product_exponent), (bias_negative, bias_magnitude, bias_exponent)) =
        match (lattice(scale), lattice(bias)) {
            (Lattice::Nan, _) | (_, Lattice::Nan) => return NAN,
            (Lattice::Infinite { .. }, _) if code == 0 => return NAN,
            (Lattice::Infinite { negative: first }, Lattice::Infinite { negative: second }) => {
                return if first == second {
                    infinity(first)
                } else {
                    NAN
                };
            }
            (Lattice::Infinite { negative }, Lattice::Finite { .. })
            | (Lattice::Finite { .. }, Lattice::Infinite { negative }) => return infinity(negative),
            (
                Lattice::Finite {
                    negative,
                    magnitude,
                    exponent,
                },
                Lattice::Finite {
                    negative: bias_negative,
                    magnitude: bias_magnitude,
                    exponent: bias_exponent,
                },
            ) => (
                (negative, magnitude * u64::from(code), exponent),
                (bias_negative, bias_magnitude, bias_exponent),
            ),
        };
    if product_magnitude == 0 {
        // A zero product leaves the bias exact; two zeros are `-0` only when both are.
        return if bias_magnitude == 0 {
            u32::from(product_negative && bias_negative) << 31
        } else {
            bias
        };
    }
    let signed = |negative: bool, magnitude: u64| {
        let value = i128::from(magnitude);
        if negative { -value } else { value }
    };
    let (product, addend) = (
        signed(product_negative, product_magnitude),
        signed(bias_negative, bias_magnitude),
    );
    let ((high, high_exponent), (low, low_exponent)) = if product_exponent >= bias_exponent {
        ((product, product_exponent), (addend, bias_exponent))
    } else {
        ((addend, bias_exponent), (product, product_exponent))
    };
    let distance = high_exponent - low_exponent;
    let (sum, exponent) = if distance > 90 {
        ((high << 59) + low.signum(), high_exponent - 59)
    } else {
        ((high << distance) + low, low_exponent)
    };
    if sum == 0 {
        return 0;
    }
    let magnitude = sum.unsigned_abs();
    let width = 128 - magnitude.leading_zeros();
    let (kept, exponent) = if width <= 62 {
        (magnitude as i64, exponent)
    } else {
        let shift = width - 62;
        let sticky = u128::from(magnitude & ((1_u128 << shift) - 1) != 0);
        (((magnitude >> shift) | sticky) as i64, exponent + shift as i32)
    };
    pack_lattice(if sum < 0 { -kept } else { kept }, exponent)
}

#[cfg(test)]
mod tests {
    use super::{
        AffineFamilyDraft, AffineGroups, AffineInstance, affine_family_schema_hash,
        decode_affine_groups,
    };
    use crate::{
        AffineFamilyDefect, BlockDecodeBudget, BlockDecodeDefect, BlockDecodeLimits,
        NumericError, NumericRegistry, NumericRole, NumericRoleSet, RegisteredSemanticRef,
        ScalarByteOrder, SemanticKind, standard_alias,
    };

    fn reference(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("an alias"))
                .expect("an entry"),
        )
        .expect("a reference")
    }

    fn budget() -> BlockDecodeBudget {
        BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1 << 20,
            input_bytes: 1 << 30,
            output_elements: 1 << 30,
        })
    }

    /// Packs codes LSB first into one stream of little-endian 32-bit words, as MLX lays a row.
    fn pack(codes: &[u32], bits: usize) -> Vec<u8> {
        let mut words = vec![0_u32; codes.len() * bits / 32];
        for (index, code) in codes.iter().enumerate() {
            let at = index * bits;
            let wide = u64::from(*code) << (at % 32);
            words[at / 32] |= wide as u32;
            if let Some(next) = words.get_mut(at / 32 + 1) {
                *next |= (wide >> 32) as u32;
            }
        }
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn decode(
        registry: &NumericRegistry,
        bits: u8,
        group: u64,
        parameter: &str,
        input: AffineGroups<'_>,
        values: usize,
    ) -> Result<Vec<u32>, NumericError> {
        let family = reference(registry, "mlx-affine");
        let parameter = reference(registry, parameter);
        let mut output = vec![0_u32; values];
        decode_affine_groups(
            registry,
            &family,
            AffineInstance {
                bits,
                group,
                parameter: &parameter,
            },
            input,
            &mut output,
            &mut budget(),
        )?;
        Ok(output)
    }

    /// **`mlx-affine` is one family** with MLX's settings, its own schema, and a body that names
    /// its parameter scalars by full reference.
    #[test]
    fn mlx_affine_is_one_family_with_mlx_settings() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let family = reference(&registry, "mlx-affine");
        assert_eq!(
            family.id().schema_hash(),
            &affine_family_schema_hash().expect("schema")
        );
        let body = registry.resolve_affine_family(&family).expect("a family");
        assert_eq!(body.code_bits(), &[2, 3, 4, 5, 6, 8]);
        assert_eq!(body.groups(), &[32, 64, 128]);
        assert_eq!(
            body.parameters(),
            &[
                reference(&registry, "fp32"),
                reference(&registry, "fp16"),
                reference(&registry, "bf16")
            ]
        );
        assert_eq!(body.output(), &reference(&registry, "fp32"));
        assert_eq!((body.word_bits(), body.wire_order()), (32, ScalarByteOrder::Little));
        assert!(matches!(
            registry.resolve_affine_family(&reference(&registry, "gguf-q4-1")),
            Err(NumericError::SemanticKindMismatch {
                expected: SemanticKind::AffineFamily,
                found: SemanticKind::BlockStorage,
                ..
            })
        ));
    }

    /// **A family body is checked field by field**: every malformed field has its own defect.
    ///
    /// Mutation caught: dropping any one of the checks, or checking the word alignment on one
    /// pair only.
    #[test]
    fn a_malformed_family_is_refused_with_its_defect() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let valid = AffineFamilyDraft {
            code_bits: vec![2, 3, 4, 5, 6, 8],
            groups: vec![32, 64, 128],
            parameters: vec![
                reference(&registry, "fp32"),
                reference(&registry, "fp16"),
                reference(&registry, "bf16"),
            ],
            output: reference(&registry, "fp32"),
            word_bits: 32,
            wire_order: ScalarByteOrder::Little,
            roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("roles"),
        };
        assert!(registry.validate_affine_family(valid.clone()).is_ok());
        let cases: Vec<(AffineFamilyDraft, AffineFamilyDefect)> = vec![
            (
                AffineFamilyDraft {
                    code_bits: vec![],
                    ..valid.clone()
                },
                AffineFamilyDefect::CodeWidths,
            ),
            (
                AffineFamilyDraft {
                    code_bits: vec![4, 2],
                    ..valid.clone()
                },
                AffineFamilyDefect::CodeWidths,
            ),
            (
                AffineFamilyDraft {
                    code_bits: vec![4, 9],
                    ..valid.clone()
                },
                AffineFamilyDefect::CodeWidths,
            ),
            (
                AffineFamilyDraft {
                    groups: vec![64, 64],
                    ..valid.clone()
                },
                AffineFamilyDefect::Groups,
            ),
            (
                AffineFamilyDraft {
                    groups: vec![0, 32],
                    ..valid.clone()
                },
                AffineFamilyDefect::Groups,
            ),
            (
                AffineFamilyDraft {
                    groups: vec![32, 48],
                    ..valid.clone()
                },
                AffineFamilyDefect::WordAlignment,
            ),
            (
                AffineFamilyDraft {
                    parameters: vec![reference(&registry, "fp16"), reference(&registry, "fp32")],
                    ..valid.clone()
                },
                AffineFamilyDefect::Parameters,
            ),
            (
                AffineFamilyDraft {
                    parameters: vec![],
                    ..valid.clone()
                },
                AffineFamilyDefect::Parameters,
            ),
            (
                AffineFamilyDraft {
                    parameters: vec![reference(&registry, "fp32"), reference(&registry, "int8")],
                    ..valid.clone()
                },
                AffineFamilyDefect::ParameterReference,
            ),
            (
                AffineFamilyDraft {
                    output: reference(&registry, "fp16"),
                    ..valid.clone()
                },
                AffineFamilyDefect::OutputReference,
            ),
            (
                AffineFamilyDraft {
                    word_bits: 16,
                    ..valid.clone()
                },
                AffineFamilyDefect::WordWidth,
            ),
            (
                AffineFamilyDraft {
                    wire_order: ScalarByteOrder::Big,
                    ..valid.clone()
                },
                AffineFamilyDefect::WireOrder,
            ),
            (
                AffineFamilyDraft {
                    roles: NumericRoleSet::new(&[NumericRole::Compute]).expect("roles"),
                    ..valid.clone()
                },
                AffineFamilyDefect::RoleMismatch,
            ),
        ];
        for (draft, defect) in cases {
            assert_eq!(
                registry.validate_affine_family(draft).err(),
                Some(NumericError::AffineFamily(defect))
            );
        }
    }

    /// **The decode refuses an instance the family does not admit and inputs that are not whole
    /// groups, before it writes or charges anything.**
    ///
    /// Mutation caught: charging the budget before the length checks, or admitting a width or a
    /// group the family does not name.
    #[test]
    fn an_instance_outside_the_family_or_partial_groups_change_nothing() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let family = reference(&registry, "mlx-affine");
        let fp32 = reference(&registry, "fp32");
        let fp64 = reference(&registry, "fp64");
        let codes = [0_u8; 32];
        let parameter = [0_u8; 4];
        let input = AffineGroups {
            codes: &codes,
            scales: &parameter,
            biases: &parameter,
        };
        for (bits, group, parameter, defect) in [
            (7, 64, &fp32, NumericError::AffineFamily(AffineFamilyDefect::InstanceOutsideFamily)),
            (4, 48, &fp32, NumericError::AffineFamily(AffineFamilyDefect::InstanceOutsideFamily)),
            (4, 64, &fp64, NumericError::AffineFamily(AffineFamilyDefect::InstanceOutsideFamily)),
            (4, 32, &fp32, NumericError::BlockDecode(BlockDecodeDefect::OutputLengthMismatch)),
            (8, 64, &fp32, NumericError::AffineFamily(AffineFamilyDefect::InputLength)),
        ] {
            let mut output = vec![7_u32; 64];
            let mut charged = budget();
            let before = charged;
            let values = if group == 32 { 48 } else { 64 };
            let result = decode_affine_groups(
                &registry,
                &family,
                AffineInstance {
                    bits,
                    group,
                    parameter,
                },
                input,
                &mut output[..values],
                &mut charged,
            );
            assert_eq!(result.err(), Some(defect), "{bits} bits at group {group}");
            assert_eq!(charged, before);
            assert!(output.iter().all(|value| *value == 7));
        }
        let mut output = vec![7_u32; 64];
        let mut tight = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: 39,
            output_elements: 64,
        });
        assert_eq!(
            decode_affine_groups(
                &registry,
                &family,
                AffineInstance {
                    bits: 4,
                    group: 64,
                    parameter: &fp32,
                },
                input,
                &mut output,
                &mut tight,
            )
            .err(),
            Some(NumericError::BlockDecode(BlockDecodeDefect::InputByteLimit))
        );
        assert_eq!(tight.input_bytes(), 0);
        assert!(output.iter().all(|value| *value == 7));
    }

    /// **Values by hand**: every width unpacks the stream it was packed into (3, 5 and 6 bits
    /// straddle words), scales and biases of all three scalars widen exactly, and the sum is one
    /// rounding: `(1 + 2^-23) · 3` is exactly halfway between two binary32 neighbours, so a zero
    /// bias goes to the even one and a bias of `±2^-149`, 127 binary places below, decides it; a
    /// bias of `±2^-40` decides it through the exact 128-bit alignment.
    ///
    /// Mutation caught: rounding the product before the sum, dropping the far term's sign, reading
    /// a code from the word's high end, or widening a half's subnormal wrongly.
    #[test]
    fn values_are_the_exact_affine_sum_rounded_once() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for bits in [2_usize, 3, 4, 5, 6, 8] {
            let codes: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % (1 << bits)).collect();
            let packed = pack(&codes, bits);
            let scale = 0.5_f32.to_le_bytes();
            let bias = (-1.0_f32).to_le_bytes();
            let values = decode(
                &registry,
                bits as u8,
                64,
                "fp32",
                AffineGroups {
                    codes: &packed,
                    scales: &scale,
                    biases: &bias,
                },
                64,
            )
            .expect("decoded");
            for (value, code) in values.iter().zip(&codes) {
                assert_eq!(f32::from_bits(*value), *code as f32 * 0.5 - 1.0, "{bits} bits");
            }
        }
        let packed = pack(&[1; 32], 4);
        let one_and_a_half = 0x3e00_u16.to_le_bytes(); // fp16 1.5
        let negative_tiny = 0x8001_u16.to_le_bytes(); // fp16 -2^-24, a subnormal
        let values = decode(
            &registry,
            4,
            32,
            "fp16",
            AffineGroups {
                codes: &packed,
                scales: &one_and_a_half,
                biases: &negative_tiny,
            },
            32,
        )
        .expect("decoded");
        assert_eq!(f32::from_bits(values[0]), 1.5 - 2.0_f32.powi(-24));
        let bf16 = |value: f32| ((value.to_bits() >> 16) as u16).to_le_bytes();
        let values = decode(
            &registry,
            4,
            32,
            "bf16",
            AffineGroups {
                codes: &packed,
                scales: &bf16(-3.0),
                biases: &bf16(0.25),
            },
            32,
        )
        .expect("decoded");
        assert_eq!(f32::from_bits(values[0]), -2.75);

        let packed = pack(&[3; 32], 4);
        let scale = f32::from_bits(0x3f80_0001); // 1 + 2^-23
        let midpoint_cases = [
            (0_u32, 0x4040_0002_u32),        // +0: a tie, to the even neighbour
            (0x0000_0001, 0x4040_0002),      // +2^-149: above the midpoint
            (0x8000_0001, 0x4040_0001),      // -2^-149: below it
            (0x2b80_0000, 0x4040_0002),      // +2^-40: above
            (0xab80_0000, 0x4040_0001),      // -2^-40: below
        ];
        for (bias, expected) in midpoint_cases {
            let values = decode(
                &registry,
                4,
                32,
                "fp32",
                AffineGroups {
                    codes: &packed,
                    scales: &scale.to_le_bytes(),
                    biases: &bias.to_le_bytes(),
                },
                32,
            )
            .expect("decoded");
            assert_eq!(values[0], expected, "bias {bias:#010x}");
        }
    }

    /// **The special values**: a NaN anywhere and an infinite scale times a zero code are the
    /// canonical NaN; opposite infinities are NaN; a zero sum is `-0` only when both terms are.
    ///
    /// Mutation caught: propagating a NaN payload, answering infinity for `inf · 0`, or giving an
    /// exact cancellation a negative sign.
    #[test]
    fn special_values_follow_ieee_with_one_nan() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let packed = pack(&(0..32).map(|i| i % 2).collect::<Vec<_>>(), 4);
        let case = |scale: u32, bias: u32| {
            decode(
                &registry,
                4,
                32,
                "fp32",
                AffineGroups {
                    codes: &packed,
                    scales: &scale.to_le_bytes(),
                    biases: &bias.to_le_bytes(),
                },
                32,
            )
            .map(|values| (values[0], values[1]))
            .expect("decoded")
        };
        let nan = 0x7fc0_0000;
        assert_eq!(case(0x7fa0_0001, 0), (nan, nan));
        assert_eq!(case(0x3f80_0000, 0xffc0_1234), (nan, nan));
        assert_eq!(case(0x7f80_0000, 0x3f80_0000), (nan, 0x7f80_0000));
        assert_eq!(case(0xff80_0000, 0x7f80_0000), (nan, nan));
        assert_eq!(case(0x3f80_0000, 0xff80_0000), (0xff80_0000, 0xff80_0000));
        assert_eq!(case(0xbf80_0000, 0x8000_0000), (0x8000_0000, 0xbf80_0000));
        assert_eq!(case(0xbf80_0000, 0x0000_0000), (0, 0xbf80_0000));
        assert_eq!(case(0x3f80_0000, 0xbf80_0000), (0xbf80_0000, 0));
        assert_eq!(case(0x7f7f_ffff, 0x7f7f_ffff), (0x7f7f_ffff, 0x7f80_0000));
    }
}
