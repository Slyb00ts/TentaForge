// =============================================================================
// File: descriptor.rs
// Description: The generative description of a numeric storage format — bits, code, scale, zero
//              point, block, exponent, rounding, saturation — and the roles it may be used in.
// Example: NumericStorageDescriptor::validate(draft)?
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::error::{DescriptorDefect, NumericError, NumericResult};
use crate::registry::RegisteredSemanticId;
use std::collections::BTreeSet;
use tenta_core_types::ContentHash;

/// Whether the stored code carries a sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NumericSignedness {
    Signed,
    Unsigned,
}

/// How the stored bits are interpreted.
///
/// This is the whole point of the generative descriptor: `FP32`, `BF16`, `FP8-E4M3`, `INT4`, `NF4`,
/// `NVFP4` and `MXFP4` are *entries* naming these five shapes with different parameters, not
/// variants of an enum that would have to grow for every format the world invents.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NumericCodeDescriptor {
    IeeeFloat {
        exponent_bits: u8,
        mantissa_bits: u8,
    },
    Integer,
    LookupTable {
        codebook_schema: ContentHash,
    },
    Microscaled {
        element_code: RegisteredSemanticId,
    },
    Registered(RegisteredSemanticId),
}

impl NumericCodeDescriptor {
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::IeeeFloat {
                exponent_bits,
                mantissa_bits,
            } => {
                writer.tag(1).u8(*exponent_bits).u8(*mantissa_bits);
            }
            Self::Integer => {
                writer.tag(2);
            }
            Self::LookupTable { codebook_schema } => {
                writer.tag(3).digest(codebook_schema);
            }
            Self::Microscaled { element_code } => {
                writer.tag(4);
                element_code.encode(writer);
            }
            Self::Registered(id) => {
                writer.tag(5);
                id.encode(writer);
            }
        }
    }
}

/// Where one scale applies.
///
/// Shared by the scale of a storage descriptor and the scale layout of a `QuantSpec`, so the two
/// can be compared instead of described twice in two vocabularies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScaleLayout {
    PerTensor,
    PerAxis { axis: u32 },
    PerGroup { group_size: u32 },
    PerBlock,
}

impl ScaleLayout {
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::PerTensor => {
                writer.tag(1);
            }
            Self::PerAxis { axis } => {
                writer.tag(2).u32(*axis);
            }
            Self::PerGroup { group_size } => {
                writer.tag(3).u32(*group_size);
            }
            Self::PerBlock => {
                writer.tag(4);
            }
        }
    }
}

/// The scale a format carries, if it carries one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScaleDescriptor {
    bits: u16,
    layout: ScaleLayout,
}

impl ScaleDescriptor {
    /// A scale of zero bits is not a scale, so it is refused rather than stored as one.
    pub fn new(bits: u16, layout: ScaleLayout) -> NumericResult<Self> {
        if bits == 0 {
            return Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::ZeroWidthScale,
            });
        }
        Ok(Self { bits, layout })
    }

    #[must_use]
    pub const fn layout(self) -> ScaleLayout {
        self.layout
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u16(self.bits);
        self.layout.encode(writer);
    }
}

/// Whether the code is offset, and how the offset is shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ZeroPointMode {
    Absent,
    Present { layout: ScaleLayout, signed: bool },
}

impl ZeroPointMode {
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Absent => {
                writer.tag(1);
            }
            Self::Present { layout, signed } => {
                writer.tag(2);
                layout.encode(writer);
                writer.bool(*signed);
            }
        }
    }
}

/// The extent of one quantization block.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockShape {
    dims: Vec<u64>,
}

impl BlockShape {
    /// A block with no axes, or with an axis of zero extent, covers no elements. It is refused
    /// here so no later division by it has to ask what it means.
    pub fn new(dims: Vec<u64>) -> NumericResult<Self> {
        if dims.is_empty() || dims.contains(&0) {
            return Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::EmptyBlockShape,
            });
        }
        Ok(Self { dims })
    }

    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.dims.len() as u64);
        for extent in &self.dims {
            writer.u64(*extent);
        }
    }
}

/// A shared exponent, as microscaled and floating formats carry one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExponentDescriptor {
    bits: u8,
    bias: i32,
}

impl ExponentDescriptor {
    pub fn new(bits: u8, bias: i32) -> NumericResult<Self> {
        if bits == 0 {
            return Err(NumericError::InconsistentStorageDescriptor {
                defect: DescriptorDefect::ZeroWidthExponent,
            });
        }
        Ok(Self { bits, bias })
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u8(self.bits).i32(self.bias);
    }
}

/// How a value that does not land on a representable code is mapped to one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RoundingMode {
    NearestTiesToEven,
    NearestTiesAwayFromZero,
    TowardZero,
    TowardPositive,
    TowardNegative,
    /// Consumes the RNG stream, so a contract declaring it must also declare its RNG semantics.
    Stochastic,
}

impl RoundingMode {
    #[must_use]
    pub const fn consumes_rng(self) -> bool {
        matches!(self, Self::Stochastic)
    }

    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        writer.tag(match self {
            Self::NearestTiesToEven => 1,
            Self::NearestTiesAwayFromZero => 2,
            Self::TowardZero => 3,
            Self::TowardPositive => 4,
            Self::TowardNegative => 5,
            Self::Stochastic => 6,
        });
    }
}

/// What happens to a value outside the representable range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SaturationMode {
    Saturate,
    WrapAround,
    /// The overflow is the answer: the operation refuses rather than producing a number that is
    /// not the one it was asked for.
    Refuse,
}

impl SaturationMode {
    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        writer.tag(match self {
            Self::Saturate => 1,
            Self::WrapAround => 2,
            Self::Refuse => 3,
        });
    }
}

/// A storage format as a manifest, a registry file or a plugin hands it over: nine independent
/// fields, none of them checked against the others yet.
///
/// It exists so that validation has an input. Nothing in the runtime holds a draft; what it holds
/// is the validated descriptor, and the only way to get one is through `validate`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericStorageDescriptorDraft {
    pub storage_bits: u16,
    pub signedness: NumericSignedness,
    pub code: NumericCodeDescriptor,
    pub scale: Option<ScaleDescriptor>,
    pub zero_point: ZeroPointMode,
    pub block: Option<BlockShape>,
    pub exponent: Option<ExponentDescriptor>,
    pub rounding: RoundingMode,
    pub saturation: SaturationMode,
}

/// A storage format whose fields have been checked against each other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericStorageDescriptor {
    storage_bits: u16,
    signedness: NumericSignedness,
    code: NumericCodeDescriptor,
    scale: Option<ScaleDescriptor>,
    zero_point: ZeroPointMode,
    block: Option<BlockShape>,
    exponent: Option<ExponentDescriptor>,
    rounding: RoundingMode,
    saturation: SaturationMode,
}

impl NumericStorageDescriptor {
    /// The maximum width this crate will describe as a single stored code.
    ///
    /// Wider aggregates are blocks of codes, which the descriptor already expresses; a single code
    /// of more than sixty-four bits is a format nobody in this workspace has, and admitting one
    /// would mean the arithmetic here has no upper bound to check against.
    const MAX_STORAGE_BITS: u16 = 64;

    /// Checks a draft's fields against each other.
    ///
    /// Each refusal names the defect as data, because the caller that assembled the draft is
    /// usually a file, and a file is told what it got wrong by a verifier, not by a sentence.
    pub fn validate(draft: NumericStorageDescriptorDraft) -> NumericResult<Self> {
        let defect =
            |defect: DescriptorDefect| NumericError::InconsistentStorageDescriptor { defect };
        if draft.storage_bits == 0 {
            return Err(defect(DescriptorDefect::ZeroStorageBits));
        }
        if draft.storage_bits > Self::MAX_STORAGE_BITS {
            return Err(defect(DescriptorDefect::StorageWidthOutOfRange));
        }
        match &draft.code {
            NumericCodeDescriptor::IeeeFloat {
                exponent_bits,
                mantissa_bits,
            } => {
                if draft.signedness != NumericSignedness::Signed {
                    return Err(defect(DescriptorDefect::UnsignedFloat));
                }
                if *exponent_bits == 0 {
                    return Err(defect(DescriptorDefect::ZeroWidthExponent));
                }
                let width = u16::from(*exponent_bits)
                    .checked_add(u16::from(*mantissa_bits))
                    .and_then(|width| width.checked_add(1))
                    .ok_or_else(|| defect(DescriptorDefect::FloatWidthMismatch))?;
                if width != draft.storage_bits {
                    return Err(defect(DescriptorDefect::FloatWidthMismatch));
                }
            }
            NumericCodeDescriptor::LookupTable { .. } => {
                // The stored code is an index into the codebook. The values it selects carry the
                // sign; the index does not, and a signed index would mean two spellings of one
                // entry.
                if draft.signedness != NumericSignedness::Unsigned {
                    return Err(defect(DescriptorDefect::SignedLookupIndex));
                }
            }
            NumericCodeDescriptor::Microscaled { .. } => {
                if draft.block.is_none() {
                    return Err(defect(DescriptorDefect::MicroscaledWithoutBlock));
                }
                if draft.scale.is_none() {
                    return Err(defect(DescriptorDefect::MicroscaledWithoutScale));
                }
            }
            NumericCodeDescriptor::Integer | NumericCodeDescriptor::Registered(_) => {}
        }
        let exponent_allowed = matches!(
            draft.code,
            NumericCodeDescriptor::IeeeFloat { .. } | NumericCodeDescriptor::Microscaled { .. }
        );
        if draft.exponent.is_some() && !exponent_allowed {
            return Err(defect(DescriptorDefect::ExponentOnNonFloatCode));
        }
        Ok(Self {
            storage_bits: draft.storage_bits,
            signedness: draft.signedness,
            code: draft.code,
            scale: draft.scale,
            zero_point: draft.zero_point,
            block: draft.block,
            exponent: draft.exponent,
            rounding: draft.rounding,
            saturation: draft.saturation,
        })
    }

    #[must_use]
    pub const fn storage_bits(&self) -> u16 {
        self.storage_bits
    }

    /// Whether the stored code carries a sign.
    ///
    /// The architecture names signedness as one of the fields a generative descriptor is made of,
    /// so it is readable: a card that has to decide how to widen a stored code reads it here rather
    /// than inferring it from the code shape.
    #[must_use]
    pub const fn signedness(&self) -> NumericSignedness {
        self.signedness
    }

    #[must_use]
    pub const fn code(&self) -> &NumericCodeDescriptor {
        &self.code
    }

    #[must_use]
    pub const fn scale(&self) -> Option<&ScaleDescriptor> {
        self.scale.as_ref()
    }

    #[must_use]
    pub const fn zero_point(&self) -> ZeroPointMode {
        self.zero_point
    }

    #[must_use]
    pub const fn block(&self) -> Option<&BlockShape> {
        self.block.as_ref()
    }

    /// The shared exponent a microscaled or floating format carries, if it carries one.
    #[must_use]
    pub const fn exponent(&self) -> Option<&ExponentDescriptor> {
        self.exponent.as_ref()
    }

    #[must_use]
    pub const fn rounding(&self) -> RoundingMode {
        self.rounding
    }

    #[must_use]
    pub const fn saturation(&self) -> SaturationMode {
        self.saturation
    }

    /// Whether this format is a floating one, which is what decides several of the consistency
    /// rules between storage, compute and accumulator.
    #[must_use]
    pub const fn is_float(&self) -> bool {
        matches!(self.code, NumericCodeDescriptor::IeeeFloat { .. })
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u16(self.storage_bits);
        writer.tag(match self.signedness {
            NumericSignedness::Signed => 1,
            NumericSignedness::Unsigned => 2,
        });
        self.code.encode(writer);
        match &self.scale {
            Some(scale) => {
                writer.tag(1);
                scale.encode(writer);
            }
            None => {
                writer.tag(0);
            }
        }
        self.zero_point.encode(writer);
        match &self.block {
            Some(block) => {
                writer.tag(1);
                block.encode(writer);
            }
            None => {
                writer.tag(0);
            }
        }
        match &self.exponent {
            Some(exponent) => {
                writer.tag(1);
                exponent.encode(writer);
            }
            None => {
                writer.tag(0);
            }
        }
        self.rounding.encode(writer);
        self.saturation.encode(writer);
    }
}

/// Where a numeric format may legally appear.
///
/// This is the mechanism that keeps TF32 out of storage without naming TF32 anywhere in the code:
/// the entry declares which roles it has, and the typed wrappers refuse a role that was not
/// declared. Any future compute-only format works the same way with no source change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NumericRole {
    Storage,
    Compute,
    Accumulator,
}

impl NumericRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Storage => "storage",
            Self::Compute => "compute",
            Self::Accumulator => "accumulator",
        }
    }

    pub(crate) fn tag(self) -> u8 {
        match self {
            Self::Storage => 1,
            Self::Compute => 2,
            Self::Accumulator => 3,
        }
    }
}

/// The roles one entry declares. An empty set is refused: a format that may be used nowhere is not
/// a format, it is a mistake in the file that declared it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericRoleSet {
    roles: BTreeSet<NumericRole>,
}

impl NumericRoleSet {
    pub fn new(roles: &[NumericRole]) -> NumericResult<Self> {
        let roles: BTreeSet<NumericRole> = roles.iter().copied().collect();
        if roles.is_empty() {
            return Err(NumericError::EmptyRoleSet);
        }
        Ok(Self { roles })
    }

    #[must_use]
    pub fn contains(&self, role: NumericRole) -> bool {
        self.roles.contains(&role)
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.roles.len() as u64);
        for role in &self.roles {
            writer.u8(role.tag());
        }
    }
}
