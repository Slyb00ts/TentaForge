// =============================================================================
// File: block.rs
// Description: Registered integer-scale block layouts and bounded exact binary32 reconstruction.
// Example: decode_block(&registry, &storage, input, &mut output, &mut budget)?
// =============================================================================
use crate::canonical::{CanonicalWriter, schema};
use crate::{
    BlockDecodeDefect, BlockProfileDefect, NumericError, NumericFormat, NumericRegistry,
    NumericResult, NumericRole, NumericRoleSet, NumericStorageDescriptor, RegisteredSemantic,
    RegisteredSemanticId, RegisteredSemanticRef, ScalarByteOrder, SemanticBody, SemanticKind,
    SemanticName, SemanticNamespace, SemanticVersion, format_schema_hash, standard_alias,
};
use std::collections::BTreeSet;
use tenta_core_types::ContentHash;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegerCodeTransform {
    UnsignedBias(u16),
    TwosComplement,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockIntegerParameters {
    pub bits: u8,
    pub transform: IntegerCodeTransform,
    pub bit_positions: Vec<Vec<u32>>,
    pub output_parameters: Vec<u16>,
}
impl BlockIntegerParameters {
    pub const fn bits(&self) -> u8 {
        self.bits
    }
    pub const fn transform(&self) -> IntegerCodeTransform {
        self.transform
    }
    pub fn bit_positions(&self) -> &[Vec<u32>] {
        &self.bit_positions
    }
    pub fn output_parameters(&self) -> &[u16] {
        &self.output_parameters
    }
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u8(self.bits);
        match self.transform {
            IntegerCodeTransform::UnsignedBias(bias) => {
                writer.u8(1).u16(bias);
            }
            IntegerCodeTransform::TwosComplement => {
                writer.u8(2);
            }
        }
        writer.u64(self.bit_positions.len() as u64);
        for row in &self.bit_positions {
            writer.u64(row.len() as u64);
            for position in row {
                writer.u32(*position);
            }
        }
        writer.u64(self.output_parameters.len() as u64);
        for index in &self.output_parameters {
            writer.u16(*index);
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockGridLane {
    pub index_field: u16,
    pub lane: u8,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockCodes {
    Integer {
        bits: u8,
        transform: IntegerCodeTransform,
        bit_positions: Vec<Vec<u32>>,
    },
    Grid {
        index_bits: u8,
        index_bit_positions: Vec<Vec<u32>>,
        output_lanes: Vec<BlockGridLane>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockScaleField {
    ContiguousF16 {
        offset: u64,
    },
    MappedF16 {
        bit_positions: [u32; 16],
    },
    LookupF32 {
        codebook: RegisteredSemanticRef,
        index_bits: u8,
        index_bit_positions: Vec<Vec<u32>>,
        output_parameters: Vec<u16>,
        forbidden_indices: Vec<u8>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockGridShift {
    None,
    OneEighth {
        bit_positions: Vec<u32>,
        output_parameters: Vec<u16>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockGridMultiplier {
    Odd { parameters: BlockIntegerParameters },
    Constant { value: i32 },
}
impl BlockGridMultiplier {
    fn parameters(&self) -> Option<&BlockIntegerParameters> {
        match self {
            Self::Odd { parameters } => Some(parameters),
            Self::Constant { .. } => None,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockGridSigns {
    None,
    Direct {
        bit_positions: Vec<u32>,
        output_parameters: Vec<u16>,
    },
    MaskLookup(Box<BlockMaskLookup>),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockMaskLookup {
    pub codebook: RegisteredSemanticRef,
    pub indices: BlockIntegerParameters,
    pub output_bits: Vec<u8>,
}
impl BlockMaskLookup {
    pub(crate) fn into_owned(
        codebook: RegisteredSemanticRef,
        indices: BlockIntegerParameters,
        output_bits: Vec<u8>,
        limits: BlockGridLimits,
    ) -> NumericResult<Box<Self>> {
        let mut counts = [0_u64; 3];
        let bits = (indices.bit_positions.len() as u64)
            .checked_mul(u64::from(indices.bits))
            .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
        add_grid_auxiliary_counts(
            &mut counts,
            indices.bit_positions.len(),
            bits,
            indices.output_parameters.len(),
        )?;
        add_grid_auxiliary_counts(&mut counts, 0, 0, output_bits.len())?;
        let descriptor = counts[0]
            .checked_add(counts[1])
            .and_then(|value| value.checked_add(counts[2]))
            .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
        preflight_grid_counts(
            [0, 0, 0, 0, counts[0], counts[1], counts[2], 0, descriptor],
            limits,
        )?;
        Ok(Box::new(Self {
            codebook,
            indices,
            output_bits,
        }))
    }
}
fn add_grid_auxiliary_counts(
    counts: &mut [u64; 3],
    fields: usize,
    bits: u64,
    assignments: usize,
) -> NumericResult<()> {
    checked_parameter_add(&mut counts[0], fields as u64)?;
    checked_parameter_add(&mut counts[1], bits)?;
    checked_parameter_add(&mut counts[2], assignments as u64)?;
    Ok(())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockGridLimits {
    pub index_fields: u64,
    pub index_bit_positions: u64,
    pub output_lanes: u64,
    pub scale_bit_positions: u64,
    pub auxiliary_fields: u64,
    pub auxiliary_bit_positions: u64,
    pub auxiliary_assignments: u64,
    pub table_lookups: u64,
    pub descriptor_items: u64,
}
impl Default for BlockGridLimits {
    fn default() -> Self {
        Self {
            index_fields: 64,
            index_bit_positions: 704,
            output_lanes: 256,
            scale_bit_positions: 16,
            auxiliary_fields: 384,
            auxiliary_bit_positions: 512,
            auxiliary_assignments: 1024,
            table_lookups: 512,
            descriptor_items: 4096,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockReconstruction {
    ExactF32ScaleLiteralLookup {
        codebook: RegisteredSemanticRef,
    },
    /// Schema 8 (ADR-0012 amendment of 2026-10-07): the schema-7 binary32 scale lookup times a
    /// binary32 literal coefficient, one product rounded once to binary32.
    ExactF32ScaleF32LiteralLookup {
        codebook: RegisteredSemanticRef,
    },
    ExactF16Grid {
        codebook: RegisteredSemanticRef,
        multiplier: BlockGridMultiplier,
        scale_denominator_log2: u8,
        shift: BlockGridShift,
        signs: BlockGridSigns,
    },
    ExactF16LiteralLookup {
        codebook: RegisteredSemanticRef,
    },
    ExactF16MappedLiteralLookup {
        codebook: RegisteredSemanticRef,
        multipliers: BlockIntegerParameters,
    },
    ExactF16IntegerProduct,
    ExactF16IntegerProductPlusF16 {
        offset: u64,
        addend: RegisteredSemanticRef,
    },
    ExactF16MappedIntegerProduct {
        multipliers: BlockIntegerParameters,
    },
    ExactF16MappedIntegerProductMinusF16Mapped {
        multipliers: BlockIntegerParameters,
        offset: u64,
        subtrahend: RegisteredSemanticRef,
        subtrahend_multipliers: BlockIntegerParameters,
    },
}
impl BlockReconstruction {
    fn codebook(&self) -> Option<&RegisteredSemanticRef> {
        match self {
            Self::ExactF32ScaleLiteralLookup { codebook }
            | Self::ExactF32ScaleF32LiteralLookup { codebook }
            | Self::ExactF16LiteralLookup { codebook }
            | Self::ExactF16MappedLiteralLookup { codebook, .. } => Some(codebook),
            _ => None,
        }
    }
    fn second_field(&self) -> Option<(u64, &RegisteredSemanticRef)> {
        match self {
            Self::ExactF16IntegerProductPlusF16 { offset, addend } => Some((*offset, addend)),
            Self::ExactF16MappedIntegerProductMinusF16Mapped {
                offset, subtrahend, ..
            } => Some((*offset, subtrahend)),
            _ => None,
        }
    }
    fn parameter_maps(
        &self,
    ) -> (
        Option<&BlockIntegerParameters>,
        Option<&BlockIntegerParameters>,
    ) {
        match self {
            Self::ExactF16MappedIntegerProduct { multipliers }
            | Self::ExactF16MappedLiteralLookup { multipliers, .. } => (Some(multipliers), None),
            Self::ExactF16MappedIntegerProductMinusF16Mapped {
                multipliers,
                subtrahend_multipliers,
                ..
            } => (Some(multipliers), Some(subtrahend_multipliers)),
            _ => (None, None),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockScaleLookupLimits {
    pub fields: u64,
    pub input_bits: u64,
    pub output_assignments: u64,
    pub table_lookups: u64,
    pub descriptor_items: u64,
}
impl Default for BlockScaleLookupLimits {
    fn default() -> Self {
        Self {
            fields: 64,
            input_bits: 512,
            output_assignments: 256,
            table_lookups: 256,
            descriptor_items: 4096,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockProfileLimits {
    pub elements: u64,
    pub bytes: u64,
    pub code_bit_positions: u64,
    pub parameter_entries: u64,
    pub parameter_bit_positions: u64,
    pub parameter_assignments: u64,
    pub grid: BlockGridLimits,
    pub lookup: BlockScaleLookupLimits,
}
impl Default for BlockProfileLimits {
    fn default() -> Self {
        Self {
            elements: 256,
            bytes: 512,
            code_bit_positions: 2048,
            parameter_entries: 32,
            parameter_bit_positions: 256,
            parameter_assignments: 512,
            grid: BlockGridLimits::default(),
            lookup: BlockScaleLookupLimits::default(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockStorageDraft {
    pub block_elements: u64,
    pub block_bytes: u64,
    pub wire_order: ScalarByteOrder,
    pub codes: BlockCodes,
    pub scale_field: BlockScaleField,
    pub scale: RegisteredSemanticRef,
    pub output: RegisteredSemanticRef,
    pub reconstruction: BlockReconstruction,
    pub roles: NumericRoleSet,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockStorageSemantics {
    draft: Box<BlockStorageDraft>,
}
fn profile(defect: BlockProfileDefect) -> NumericError {
    NumericError::BlockProfile(defect)
}
fn grid_book<'a>(
    registry: &'a NumericRegistry,
    reference: &RegisteredSemanticRef,
    entries: u64,
    lanes: Option<u64>,
    mask: bool,
) -> NumericResult<(&'a crate::LiteralCodebookSemantics, bool)> {
    let book = registry.resolve_literal_codebook(reference)?;
    if book.entries() != entries
        || !(1..=8).contains(&book.lanes())
        || lanes.is_some_and(|value| value != book.lanes())
        || !book.roles().contains(NumericRole::Storage)
    {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    let u8_id = standard_alias(registry, "uint8")?;
    let i8_id = standard_alias(registry, "int8")?;
    let signed = match book.element() {
        crate::ElementType::Integer(value) if value.id() == &u8_id => false,
        crate::ElementType::Integer(value) if value.id() == &i8_id && !mask => true,
        _ => return Err(profile(BlockProfileDefect::ReferenceAssociation)),
    };
    Ok((book, signed))
}
fn grid_references(registry: &NumericRegistry, draft: &BlockStorageDraft) -> NumericResult<()> {
    validate_reference(
        registry,
        &draft.scale,
        "fp16",
        16,
        5,
        10,
        &[NumericRole::Storage, NumericRole::Compute],
    )?;
    validate_reference(
        registry,
        &draft.output,
        "fp32",
        32,
        8,
        23,
        &[
            NumericRole::Storage,
            NumericRole::Compute,
            NumericRole::Accumulator,
        ],
    )?;
    let BlockCodes::Grid { index_bits, .. } = &draft.codes else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    let BlockReconstruction::ExactF16Grid {
        codebook,
        multiplier,
        scale_denominator_log2,
        shift,
        signs,
    } = &draft.reconstruction
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    if !(1..=11).contains(index_bits) || *scale_denominator_log2 > 3 {
        return Err(profile(BlockProfileDefect::InvalidParameterWidth));
    }
    let maximum_multiplier = match multiplier {
        BlockGridMultiplier::Odd { parameters } => {
            if !(1..=4).contains(&parameters.bits)
                || parameters.transform != IntegerCodeTransform::UnsignedBias(0)
            {
                return Err(profile(BlockProfileDefect::InvalidParameterWidth));
            }
            (1_i32 << (parameters.bits + 1)) - 1
        }
        BlockGridMultiplier::Constant { value } => {
            if !(-4096..=4096).contains(value) {
                return Err(profile(BlockProfileDefect::InvalidGridMultiplier));
            }
            value.abs()
        }
    };
    let (book, signed) = grid_book(registry, codebook, 1_u64 << index_bits, None, false)?;
    if let BlockGridSigns::MaskLookup(mask) = signs {
        let BlockMaskLookup {
            codebook, indices, ..
        } = mask.as_ref();
        grid_book(registry, codebook, 128, Some(1), true)?;
        if indices.bits != 7 || indices.transform != IntegerCodeTransform::UnsignedBias(0) {
            return Err(profile(BlockProfileDefect::InvalidParameterWidth));
        }
    }
    let mut maximum = 0_i32;
    for byte in book.raw_little_endian() {
        let value = if signed {
            i32::from(i8::from_le_bytes([*byte]))
        } else {
            i32::from(*byte)
        };
        let magnitude = match shift {
            BlockGridShift::None => value.abs(),
            BlockGridShift::OneEighth { .. } => (8 * value - 1).abs().max((8 * value + 1).abs()),
        };
        maximum = maximum.max(magnitude);
    }
    if maximum
        .checked_mul(maximum_multiplier)
        .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?
        > 4096
    {
        return Err(profile(BlockProfileDefect::ExactMultiplierLimit));
    }
    Ok(())
}
pub(crate) fn preflight_grid_counts(
    counts: [u64; 9],
    selected: BlockGridLimits,
) -> NumericResult<()> {
    let hard = BlockGridLimits::default();
    let limits = [
        (
            selected.index_fields,
            hard.index_fields,
            BlockProfileDefect::GridIndexFieldLimit,
        ),
        (
            selected.index_bit_positions,
            hard.index_bit_positions,
            BlockProfileDefect::GridIndexBitLimit,
        ),
        (
            selected.output_lanes,
            hard.output_lanes,
            BlockProfileDefect::GridOutputLaneLimit,
        ),
        (
            selected.scale_bit_positions,
            hard.scale_bit_positions,
            BlockProfileDefect::GridScaleBitLimit,
        ),
        (
            selected.auxiliary_fields,
            hard.auxiliary_fields,
            BlockProfileDefect::GridAuxiliaryFieldLimit,
        ),
        (
            selected.auxiliary_bit_positions,
            hard.auxiliary_bit_positions,
            BlockProfileDefect::GridAuxiliaryBitLimit,
        ),
        (
            selected.auxiliary_assignments,
            hard.auxiliary_assignments,
            BlockProfileDefect::GridAuxiliaryAssignmentLimit,
        ),
        (
            selected.table_lookups,
            hard.table_lookups,
            BlockProfileDefect::GridLookupLimit,
        ),
        (
            selected.descriptor_items,
            hard.descriptor_items,
            BlockProfileDefect::GridDescriptorLimit,
        ),
    ];
    for (count, (cap, absolute, defect)) in counts.into_iter().zip(limits) {
        if count > cap || count > absolute {
            return Err(profile(defect));
        }
    }
    Ok(())
}
fn validate_grid(
    draft: &BlockStorageDraft,
    registry: &NumericRegistry,
    limits: BlockProfileLimits,
) -> NumericResult<()> {
    grid_references(registry, draft)?;
    let BlockCodes::Grid {
        index_bits,
        index_bit_positions,
        output_lanes,
    } = &draft.codes
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    let BlockReconstruction::ExactF16Grid {
        codebook,
        multiplier,
        shift,
        signs,
        ..
    } = &draft.reconstruction
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    if draft.roles != NumericRoleSet::new(&[NumericRole::Storage])? {
        return Err(profile(BlockProfileDefect::RoleMismatch));
    }
    let (book, _) = grid_book(registry, codebook, 1_u64 << index_bits, None, false)?;
    let mut auxiliary_counts = [0_u64; 3];
    for map in [
        multiplier.parameters(),
        match signs {
            BlockGridSigns::MaskLookup(mask) => Some(&mask.indices),
            _ => None,
        },
    ]
    .into_iter()
    .flatten()
    {
        let bits = (map.bit_positions.len() as u64)
            .checked_mul(u64::from(map.bits))
            .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
        add_grid_auxiliary_counts(
            &mut auxiliary_counts,
            map.bit_positions.len(),
            bits,
            map.output_parameters.len(),
        )?;
    }
    for fields in [
        match shift {
            BlockGridShift::OneEighth {
                bit_positions,
                output_parameters,
            } => Some((bit_positions, output_parameters)),
            _ => None,
        },
        match signs {
            BlockGridSigns::Direct {
                bit_positions,
                output_parameters,
            } => Some((bit_positions, output_parameters)),
            _ => None,
        },
    ]
    .into_iter()
    .flatten()
    {
        add_grid_auxiliary_counts(
            &mut auxiliary_counts,
            fields.0.len(),
            fields.0.len() as u64,
            fields.1.len(),
        )?;
    }
    if let BlockGridSigns::MaskLookup(mask) = signs {
        add_grid_auxiliary_counts(&mut auxiliary_counts, 0, 0, mask.output_bits.len())?;
    }
    let [aux_fields, aux_bits, aux_assignments] = auxiliary_counts;
    let index_fields = index_bit_positions.len() as u64;
    let index_positions = index_fields
        .checked_mul(u64::from(*index_bits))
        .ok_or_else(|| profile(BlockProfileDefect::MapPositionCountOverflow))?;
    let descriptor = index_fields
        .checked_add(index_positions)
        .and_then(|v| v.checked_add(output_lanes.len() as u64))
        .and_then(|v| v.checked_add(16))
        .and_then(|v| v.checked_add(aux_fields))
        .and_then(|v| v.checked_add(aux_bits))
        .and_then(|v| v.checked_add(aux_assignments))
        .and_then(|v| {
            v.checked_add(u64::from(matches!(
                multiplier,
                BlockGridMultiplier::Constant { .. }
            )))
        })
        .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
    preflight_grid_counts(
        [
            index_fields,
            index_positions,
            output_lanes.len() as u64,
            16,
            aux_fields,
            aux_bits,
            aux_assignments,
            draft.block_elements
                * if matches!(signs, BlockGridSigns::MaskLookup(_)) {
                    2
                } else {
                    1
                },
            descriptor,
        ],
        limits.grid,
    )?;
    if index_fields == 0
        || output_lanes.len() as u64 != draft.block_elements
        || index_bit_positions
            .iter()
            .any(|row| row.len() != usize::from(*index_bits))
        || output_lanes
            .iter()
            .any(|v| u64::from(v.index_field) >= index_fields || u64::from(v.lane) >= book.lanes())
    {
        return Err(profile(BlockProfileDefect::MapShapeMismatch));
    }
    let mut seen = BTreeSet::new();
    let mut position = |bit: u32| -> NumericResult<()> {
        if u64::from(bit) >= draft.block_bytes * 8 {
            return Err(profile(BlockProfileDefect::BitPositionOutOfBounds));
        }
        if !seen.insert(bit) {
            return Err(profile(BlockProfileDefect::DuplicateBitPosition));
        }
        Ok(())
    };
    match &draft.scale_field {
        BlockScaleField::LookupF32 { .. } => {
            return Err(profile(BlockProfileDefect::ReferenceAssociation));
        }
        BlockScaleField::ContiguousF16 { offset } => {
            let end = offset
                .checked_add(2)
                .ok_or_else(|| profile(BlockProfileDefect::ScaleRangeOverflow))?;
            if end > draft.block_bytes {
                return Err(profile(BlockProfileDefect::ScaleRangeOutOfBounds));
            }
            for bit in offset * 8..end * 8 {
                position(bit as u32)?;
            }
        }
        BlockScaleField::MappedF16 { bit_positions } => {
            for bit in bit_positions {
                position(*bit)?;
            }
        }
    }
    for row in index_bit_positions {
        for bit in row {
            position(*bit)?;
        }
    }
    for map in [
        multiplier.parameters(),
        match signs {
            BlockGridSigns::MaskLookup(mask) => Some(&mask.indices),
            _ => None,
        },
    ]
    .into_iter()
    .flatten()
    {
        if map.bit_positions.is_empty()
            || map.output_parameters.len() as u64 != draft.block_elements
            || map
                .bit_positions
                .iter()
                .any(|row| row.len() != usize::from(map.bits))
            || map
                .output_parameters
                .iter()
                .any(|v| usize::from(*v) >= map.bit_positions.len())
        {
            return Err(profile(BlockProfileDefect::ParameterMapShape));
        }
        for row in &map.bit_positions {
            for bit in row {
                position(*bit)?;
            }
        }
    }
    for (fields, assignments) in [
        match shift {
            BlockGridShift::OneEighth {
                bit_positions,
                output_parameters,
            } => Some((bit_positions, output_parameters)),
            _ => None,
        },
        match signs {
            BlockGridSigns::Direct {
                bit_positions,
                output_parameters,
            } => Some((bit_positions, output_parameters)),
            _ => None,
        },
    ]
    .into_iter()
    .flatten()
    {
        if fields.is_empty()
            || assignments.len() as u64 != draft.block_elements
            || assignments.iter().any(|v| usize::from(*v) >= fields.len())
        {
            return Err(profile(BlockProfileDefect::ParameterMapShape));
        }
        for bit in fields {
            position(*bit)?;
        }
    }
    if let BlockGridSigns::MaskLookup(mask) = signs {
        let output_bits = &mask.output_bits;
        if output_bits.len() as u64 != draft.block_elements || output_bits.iter().any(|v| *v >= 8) {
            return Err(profile(BlockProfileDefect::ParameterIndexOutOfBounds));
        }
    }
    Ok(())
}
impl BlockStorageSemantics {
    pub fn validate(
        draft: BlockStorageDraft,
        registry: &NumericRegistry,
        limits: BlockProfileLimits,
    ) -> NumericResult<Self> {
        if draft.block_elements == 0 {
            return Err(profile(BlockProfileDefect::ZeroElements));
        }
        if draft.block_elements > 256 || draft.block_elements > limits.elements {
            return Err(profile(BlockProfileDefect::ElementLimit));
        }
        if lookup_coefficient(&draft.reconstruction).is_some() {
            validate_lookup(&draft, registry, limits)?;
            return Ok(Self {
                draft: Box::new(draft),
            });
        }
        if matches!(
            &draft.reconstruction,
            BlockReconstruction::ExactF16Grid { .. }
        ) {
            if !(2..=512).contains(&draft.block_bytes) {
                return Err(profile(BlockProfileDefect::BlockByteRange));
            }
            if draft.block_bytes > limits.bytes {
                return Err(profile(BlockProfileDefect::BlockByteLimit));
            }
            validate_grid(&draft, registry, limits)?;
            return Ok(Self {
                draft: Box::new(draft),
            });
        }
        let BlockCodes::Integer {
            bits: code_bits,
            transform,
            bit_positions: code_positions,
        } = &draft.codes
        else {
            return Err(profile(BlockProfileDefect::ReferenceAssociation));
        };
        let BlockScaleField::ContiguousF16 {
            offset: scale_offset,
        } = &draft.scale_field
        else {
            return Err(profile(BlockProfileDefect::ReferenceAssociation));
        };
        let code_bits = *code_bits;
        let transform = *transform;
        let scale_offset = *scale_offset;
        if !(1..=8).contains(&code_bits) {
            return Err(profile(BlockProfileDefect::InvalidCodeWidth));
        }
        if !(2..=512).contains(&draft.block_bytes) {
            return Err(profile(BlockProfileDefect::BlockByteRange));
        }
        if draft.block_bytes > limits.bytes {
            return Err(profile(BlockProfileDefect::BlockByteLimit));
        }
        let scale_end = scale_offset
            .checked_add(2)
            .ok_or_else(|| profile(BlockProfileDefect::ScaleRangeOverflow))?;
        if scale_end > draft.block_bytes {
            return Err(profile(BlockProfileDefect::ScaleRangeOutOfBounds));
        }
        let addend_range = if let Some((offset, addend)) = draft.reconstruction.second_field() {
            let end = offset
                .checked_add(2)
                .ok_or_else(|| profile(BlockProfileDefect::AddendRangeOverflow))?;
            if end > draft.block_bytes {
                return Err(profile(BlockProfileDefect::AddendRangeOutOfBounds));
            }
            if offset < scale_end && scale_offset < end {
                return Err(profile(BlockProfileDefect::ScaleAddendOverlap));
            }
            validate_reference(
                registry,
                addend,
                "fp16",
                16,
                5,
                10,
                &[NumericRole::Storage, NumericRole::Compute],
            )?;
            Some(offset..end)
        } else {
            None
        };
        let literal_magnitude = if draft.reconstruction.codebook().is_some() {
            Some(lookup_magnitude(
                registry,
                &draft.reconstruction,
                code_bits,
                transform,
            )?)
        } else {
            None
        };
        let positions = draft
            .block_elements
            .checked_mul(u64::from(code_bits))
            .ok_or_else(|| profile(BlockProfileDefect::MapPositionCountOverflow))?;
        if positions > 2048 || positions > limits.code_bit_positions {
            return Err(profile(BlockProfileDefect::CodeBitPositionLimit));
        }
        if u64::try_from(code_positions.len()).ok() != Some(draft.block_elements)
            || code_positions
                .iter()
                .any(|row| row.len() != usize::from(code_bits))
        {
            return Err(profile(BlockProfileDefect::MapShapeMismatch));
        }
        if let IntegerCodeTransform::UnsignedBias(bias) = transform
            && u32::from(bias) >= (1_u32 << code_bits) {
                return Err(profile(BlockProfileDefect::InvalidIntegerBias));
            }
        if draft.roles != NumericRoleSet::new(&[NumericRole::Storage])? {
            return Err(profile(BlockProfileDefect::RoleMismatch));
        }
        validate_reference(
            registry,
            &draft.scale,
            "fp16",
            16,
            5,
            10,
            &[NumericRole::Storage, NumericRole::Compute],
        )?;
        validate_reference(
            registry,
            &draft.output,
            "fp32",
            32,
            8,
            23,
            &[
                NumericRole::Storage,
                NumericRole::Compute,
                NumericRole::Accumulator,
            ],
        )?;
        let mut seen = BTreeSet::new();
        for position in code_positions.iter().flatten() {
            let position = u64::from(*position);
            if position >= draft.block_bytes * 8 {
                return Err(profile(BlockProfileDefect::BitPositionOutOfBounds));
            }
            if (scale_offset..scale_end).contains(&(position / 8)) {
                return Err(profile(BlockProfileDefect::ScaleCodeOverlap));
            }
            if addend_range
                .as_ref()
                .is_some_and(|range| range.contains(&(position / 8)))
            {
                return Err(profile(BlockProfileDefect::AddendCodeOverlap));
            }
            if !seen.insert(position) {
                return Err(profile(BlockProfileDefect::DuplicateBitPosition));
            }
        }
        let (first, second) = draft.reconstruction.parameter_maps();
        let mut entries = 0_u64;
        let mut bits = 0_u64;
        let mut assignments = 0_u64;
        for (map_index, map) in [first, second].into_iter().enumerate() {
            let Some(map) = map else { continue };
            if !(1..=8).contains(&map.bits) {
                return Err(profile(BlockProfileDefect::InvalidParameterWidth));
            }
            let magnitude = integer_magnitude(map.bits, map.transform)?;
            let entry_count = u64::try_from(map.bit_positions.len())
                .map_err(|_| profile(BlockProfileDefect::ParameterCountOverflow))?;
            if entry_count == 0 {
                return Err(profile(BlockProfileDefect::EmptyParameters));
            }
            entries = entries
                .checked_add(entry_count)
                .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
            bits = bits
                .checked_add(
                    entry_count
                        .checked_mul(u64::from(map.bits))
                        .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?,
                )
                .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
            let assignment_count = u64::try_from(map.output_parameters.len())
                .map_err(|_| profile(BlockProfileDefect::ParameterCountOverflow))?;
            assignments = assignments
                .checked_add(assignment_count)
                .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
            if entries > 32 || entries > limits.parameter_entries {
                return Err(profile(BlockProfileDefect::ParameterEntryLimit));
            }
            if bits > 256 || bits > limits.parameter_bit_positions {
                return Err(profile(BlockProfileDefect::ParameterBitLimit));
            }
            if assignments > 512 || assignments > limits.parameter_assignments {
                return Err(profile(BlockProfileDefect::ParameterAssignmentLimit));
            }
            if assignment_count != draft.block_elements
                || map
                    .bit_positions
                    .iter()
                    .any(|row| row.len() != usize::from(map.bits))
            {
                return Err(profile(BlockProfileDefect::ParameterMapShape));
            }
            if map
                .output_parameters
                .iter()
                .any(|index| u64::from(*index) >= entry_count)
            {
                return Err(profile(BlockProfileDefect::ParameterIndexOutOfBounds));
            }
            if map_index == 0
                && magnitude
                    * match literal_magnitude {
                        Some(value) => value,
                        None => integer_magnitude(code_bits, transform)?,
                    }
                    > 4096
            {
                return Err(profile(BlockProfileDefect::ExactMultiplierLimit));
            }
            for position in map.bit_positions.iter().flatten() {
                let position = u64::from(*position);
                if position >= draft.block_bytes * 8 {
                    return Err(profile(BlockProfileDefect::BitPositionOutOfBounds));
                }
                if (scale_offset..scale_end).contains(&(position / 8))
                    || addend_range
                        .as_ref()
                        .is_some_and(|range| range.contains(&(position / 8)))
                {
                    return Err(profile(BlockProfileDefect::ParameterFieldOverlap));
                }
                if !seen.insert(position) {
                    return Err(profile(BlockProfileDefect::ParameterBitOverlap));
                }
            }
        }
        Ok(Self {
            draft: Box::new(draft),
        })
    }
    pub const fn block_elements(&self) -> u64 {
        self.draft.block_elements
    }
    pub const fn block_bytes(&self) -> u64 {
        self.draft.block_bytes
    }
    pub const fn wire_order(&self) -> ScalarByteOrder {
        self.draft.wire_order
    }
    pub const fn codes(&self) -> &BlockCodes {
        &self.draft.codes
    }
    pub const fn scale_field(&self) -> &BlockScaleField {
        &self.draft.scale_field
    }
    pub const fn scale(&self) -> &RegisteredSemanticRef {
        &self.draft.scale
    }
    pub const fn output(&self) -> &RegisteredSemanticRef {
        &self.draft.output
    }
    pub const fn reconstruction(&self) -> &BlockReconstruction {
        &self.draft.reconstruction
    }
    pub const fn roles(&self) -> &NumericRoleSet {
        &self.draft.roles
    }
    pub(crate) fn validate_references(&self, registry: &NumericRegistry) -> NumericResult<()> {
        if let (
            Some((codebook, coefficient)),
            BlockScaleField::LookupF32 {
                codebook: table,
                index_bits,
                ..
            },
            BlockCodes::Integer {
                bits,
                transform: IntegerCodeTransform::UnsignedBias(0),
                ..
            },
        ) = (
            lookup_coefficient(self.reconstruction()),
            self.scale_field(),
            self.codes(),
        ) {
            lookup_references(
                registry,
                self.scale(),
                self.output(),
                (codebook, coefficient),
                table,
                *bits,
                *index_bits,
            )?;
            return Ok(());
        }
        if lookup_coefficient(self.reconstruction()).is_some()
            || matches!(self.scale_field(), BlockScaleField::LookupF32 { .. })
        {
            return Err(profile(BlockProfileDefect::ReferenceAssociation));
        }
        if matches!(
            self.reconstruction(),
            BlockReconstruction::ExactF16Grid { .. }
        ) {
            return grid_references(registry, &self.draft);
        }
        let BlockCodes::Integer {
            bits, transform, ..
        } = self.codes()
        else {
            return Err(profile(BlockProfileDefect::ReferenceAssociation));
        };
        let magnitude = lookup_magnitude(registry, self.reconstruction(), *bits, *transform)?;
        if let Some(map) = self.reconstruction().parameter_maps().0
            && integer_magnitude(map.bits, map.transform)? * magnitude > 4096 {
                return Err(profile(BlockProfileDefect::ExactMultiplierLimit));
            }
        if let Some((_, addend)) = self.reconstruction().second_field() {
            validate_reference(
                registry,
                addend,
                "fp16",
                16,
                5,
                10,
                &[NumericRole::Storage, NumericRole::Compute],
            )?;
        }
        validate_reference(
            registry,
            self.scale(),
            "fp16",
            16,
            5,
            10,
            &[NumericRole::Storage, NumericRole::Compute],
        )?;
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
    }
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer
            .u64(self.block_elements())
            .u64(self.block_bytes())
            .u8(match self.wire_order() {
                ScalarByteOrder::Little => 1,
                ScalarByteOrder::Big => 2,
            });
        match self.codes() {
            BlockCodes::Integer {
                bits,
                transform,
                bit_positions,
            } => {
                writer.u8(*bits);
                match transform {
                    IntegerCodeTransform::UnsignedBias(bias) => {
                        writer.tag(1).u16(*bias);
                    }
                    IntegerCodeTransform::TwosComplement => {
                        writer.tag(2);
                    }
                }
                writer.u64(self.block_elements());
                for row in bit_positions {
                    writer.u64(u64::from(*bits));
                    for position in row {
                        writer.u32(*position);
                    }
                }
                match self.scale_field() {
                    BlockScaleField::ContiguousF16 { offset } => {
                        writer.u64(*offset);
                    }
                    BlockScaleField::LookupF32 {
                        codebook,
                        index_bits,
                        index_bit_positions,
                        output_parameters,
                        forbidden_indices,
                    } => {
                        writer.u8(3);
                        encode_reference(writer, codebook);
                        writer.u8(*index_bits).u64(index_bit_positions.len() as u64);
                        for row in index_bit_positions {
                            writer.u64(row.len() as u64);
                            for bit in row {
                                writer.u32(*bit);
                            }
                        }
                        writer.u64(output_parameters.len() as u64);
                        for index in output_parameters {
                            writer.u16(*index);
                        }
                        writer.u64(forbidden_indices.len() as u64);
                        for byte in forbidden_indices {
                            writer.u8(*byte);
                        }
                    }
                    BlockScaleField::MappedF16 { .. } => {}
                }
            }
            BlockCodes::Grid {
                index_bits,
                index_bit_positions,
                output_lanes,
            } => {
                writer
                    .u8(2)
                    .u8(*index_bits)
                    .u64(index_bit_positions.len() as u64);
                for row in index_bit_positions {
                    writer.u64(row.len() as u64);
                    for position in row {
                        writer.u32(*position);
                    }
                }
                writer.u64(output_lanes.len() as u64);
                for lane in output_lanes {
                    writer.u16(lane.index_field).u8(lane.lane);
                }
                match self.scale_field() {
                    BlockScaleField::LookupF32 { .. } => {}
                    BlockScaleField::ContiguousF16 { offset } => {
                        writer.u8(1).u64(*offset);
                    }
                    BlockScaleField::MappedF16 { bit_positions } => {
                        writer.u8(2);
                        for bit in bit_positions {
                            writer.u32(*bit);
                        }
                    }
                }
            }
        }
        encode_reference(writer, self.scale());
        encode_reference(writer, self.output());
        match self.reconstruction() {
            BlockReconstruction::ExactF32ScaleLiteralLookup { codebook } => {
                writer.u8(9);
                encode_reference(writer, codebook);
            }
            BlockReconstruction::ExactF32ScaleF32LiteralLookup { codebook } => {
                writer.u8(10);
                encode_reference(writer, codebook);
            }
            BlockReconstruction::ExactF16Grid {
                codebook,
                multiplier,
                scale_denominator_log2,
                shift,
                signs,
            } => {
                writer.u8(if matches!(multiplier, BlockGridMultiplier::Odd { .. }) {
                    7
                } else {
                    8
                });
                encode_reference(writer, codebook);
                match multiplier {
                    BlockGridMultiplier::Odd { parameters } => parameters.encode(writer),
                    BlockGridMultiplier::Constant { value } => {
                        writer.u32(*value as u32);
                    }
                }
                writer.u8(*scale_denominator_log2);
                match shift {
                    BlockGridShift::None => {
                        writer.u8(0);
                    }
                    BlockGridShift::OneEighth {
                        bit_positions,
                        output_parameters,
                    } => {
                        writer.u8(1);
                        encode_grid_bits(writer, bit_positions, output_parameters);
                    }
                }
                match signs {
                    BlockGridSigns::None => {
                        writer.u8(0);
                    }
                    BlockGridSigns::Direct {
                        bit_positions,
                        output_parameters,
                    } => {
                        writer.u8(1);
                        encode_grid_bits(writer, bit_positions, output_parameters);
                    }
                    BlockGridSigns::MaskLookup(mask) => {
                        let BlockMaskLookup {
                            codebook,
                            indices,
                            output_bits,
                        } = mask.as_ref();
                        writer.u8(2);
                        encode_reference(writer, codebook);
                        indices.encode(writer);
                        writer.u64(output_bits.len() as u64);
                        for bit in output_bits {
                            writer.u8(*bit);
                        }
                    }
                }
            }
            BlockReconstruction::ExactF16LiteralLookup { codebook } => {
                writer.u8(5);
                encode_reference(writer, codebook);
            }
            BlockReconstruction::ExactF16MappedLiteralLookup {
                codebook,
                multipliers,
            } => {
                writer.u8(6);
                encode_reference(writer, codebook);
                multipliers.encode(writer);
            }
            BlockReconstruction::ExactF16IntegerProduct => {
                writer.u8(1);
            }
            BlockReconstruction::ExactF16IntegerProductPlusF16 { offset, addend } => {
                writer.u8(2).u64(*offset);
                encode_reference(writer, addend);
                writer.u8(1);
            }
            BlockReconstruction::ExactF16MappedIntegerProduct { multipliers } => {
                writer.u8(3);
                multipliers.encode(writer);
            }
            BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped {
                multipliers,
                offset,
                subtrahend,
                subtrahend_multipliers,
            } => {
                writer.u8(4);
                multipliers.encode(writer);
                writer.u64(*offset);
                encode_reference(writer, subtrahend);
                subtrahend_multipliers.encode(writer);
                writer.u8(1);
            }
        }
        writer.u8(1).u8(1).u8(1).u8(1);
        self.roles().encode(writer);
    }
}
fn encode_grid_bits(writer: &mut CanonicalWriter, bits: &[u32], assignments: &[u16]) {
    writer.u64(bits.len() as u64);
    for bit in bits {
        writer.u32(*bit);
    }
    writer.u64(assignments.len() as u64);
    for assignment in assignments {
        writer.u16(*assignment);
    }
}
fn checked_parameter_add(total: &mut u64, units: u64) -> NumericResult<()> {
    *total = total
        .checked_add(units)
        .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))?;
    Ok(())
}
fn lookup_length(value: usize) -> NumericResult<u64> {
    u64::try_from(value).map_err(|_| profile(BlockProfileDefect::ParameterCountOverflow))
}
fn lookup_reference_units(reference: &RegisteredSemanticRef) -> NumericResult<u64> {
    let mut units = 0;
    for length in [
        reference.id().namespace().as_str().len(),
        reference.id().name().as_str().len(),
    ] {
        checked_parameter_add(&mut units, 1)?;
        checked_parameter_add(&mut units, lookup_length(length)?)?;
    }
    checked_parameter_add(&mut units, 1)?;
    for hash in [reference.id().schema_hash(), reference.body_hash()] {
        checked_parameter_add(&mut units, 1)?;
        checked_parameter_add(&mut units, lookup_length(hash.domain().name().len())?)?;
        checked_parameter_add(&mut units, 1)?;
        checked_parameter_add(&mut units, 32)?;
    }
    Ok(units)
}
fn lookup_encoded_units(encode: impl FnOnce(&mut CanonicalWriter)) -> NumericResult<u64> {
    let mut writer = CanonicalWriter::counting();
    encode(&mut writer);
    writer
        .encoded_len()
        .ok_or_else(|| profile(BlockProfileDefect::ParameterCountOverflow))
}
fn lookup_scalar_units(
    registry: &NumericRegistry,
    reference: &RegisteredSemanticRef,
) -> NumericResult<u64> {
    let format = registry.resolve_format(reference.id())?;
    lookup_encoded_units(|writer| {
        format.descriptor().encode(writer);
        format.roles().encode(writer);
    })
}
fn lookup_table_units(
    registry: &NumericRegistry,
    reference: &RegisteredSemanticRef,
    book: &crate::LiteralCodebookSemantics,
) -> NumericResult<u64> {
    let mut units = lookup_reference_units(reference)?;
    checked_parameter_add(
        &mut units,
        lookup_encoded_units(|writer| crate::element::encode_element(book.element(), writer))?,
    )?;
    checked_parameter_add(&mut units, 1)?;
    let scalar = book
        .storage()
        .ok_or_else(|| profile(BlockProfileDefect::ReferenceAssociation))?;
    checked_parameter_add(&mut units, lookup_reference_units(scalar)?)?;
    checked_parameter_add(&mut units, 3)?;
    checked_parameter_add(&mut units, lookup_length(book.raw_little_endian().len())?)?;
    checked_parameter_add(
        &mut units,
        lookup_encoded_units(|writer| book.roles().encode(writer))?,
    )?;
    checked_parameter_add(&mut units, lookup_scalar_units(registry, scalar)?)?;
    Ok(units)
}
/// **The scalar a scale-lookup body's coefficient table holds**: schema 7's signed bytes or
/// schema 8's binary32 words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LookupCoefficient {
    Int8,
    Fp32,
}
fn lookup_coefficient(
    reconstruction: &BlockReconstruction,
) -> Option<(&RegisteredSemanticRef, LookupCoefficient)> {
    match reconstruction {
        BlockReconstruction::ExactF32ScaleLiteralLookup { codebook } => {
            Some((codebook, LookupCoefficient::Int8))
        }
        BlockReconstruction::ExactF32ScaleF32LiteralLookup { codebook } => {
            Some((codebook, LookupCoefficient::Fp32))
        }
        _ => None,
    }
}
fn lookup_references<'a>(
    registry: &'a NumericRegistry,
    scale: &RegisteredSemanticRef,
    output: &RegisteredSemanticRef,
    (coefficient, scalar): (&RegisteredSemanticRef, LookupCoefficient),
    table: &RegisteredSemanticRef,
    code_bits: u8,
    index_bits: u8,
) -> NumericResult<(
    &'a crate::LiteralCodebookSemantics,
    &'a crate::LiteralCodebookSemantics,
)> {
    let roles = &[
        NumericRole::Storage,
        NumericRole::Compute,
        NumericRole::Accumulator,
    ];
    validate_reference(registry, scale, "fp32", 32, 8, 23, roles)?;
    validate_reference(registry, output, "fp32", 32, 8, 23, roles)?;
    if !(1..=8).contains(&code_bits) {
        return Err(profile(BlockProfileDefect::InvalidCodeWidth));
    }
    if !(1..=8).contains(&index_bits) {
        return Err(profile(BlockProfileDefect::InvalidParameterWidth));
    }
    let coefficients = registry.resolve_literal_codebook(coefficient)?;
    let (scalar_name, width) = match scalar {
        LookupCoefficient::Int8 => ("int8", 1),
        LookupCoefficient::Fp32 => ("fp32", 4),
    };
    let scalar_id = standard_alias(registry, scalar_name)?;
    let scalar_ref = RegisteredSemanticRef::of(registry.resolve(&scalar_id)?)?;
    let element_matches = match (scalar, coefficients.element()) {
        (LookupCoefficient::Int8, crate::ElementType::Integer(value)) => value.id() == &scalar_id,
        (LookupCoefficient::Fp32, crate::ElementType::Float(value)) => value.id() == &scalar_id,
        _ => false,
    };
    if coefficients.entries() != 1_u64 << code_bits
        || coefficients.lanes() != 1
        || !element_matches
        || coefficients.storage() != Some(&scalar_ref)
        || coefficients.raw_little_endian().len() as u64 != coefficients.entries() * width
        || coefficients.roles() != &NumericRoleSet::new(&[NumericRole::Storage])?
    {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    if scalar == LookupCoefficient::Int8 {
        let magnitude = coefficients
            .raw_little_endian()
            .iter()
            .map(|value| i32::from(i8::from_le_bytes([*value])).abs())
            .max()
            .unwrap_or(0);
        if magnitude > 4096 {
            return Err(profile(BlockProfileDefect::ExactMultiplierLimit));
        }
    }
    let scales = registry.resolve_literal_codebook(table)?;
    if scales.entries() != 1_u64 << index_bits
        || scales.lanes() != 1
        || !matches!(scales.element(), crate::ElementType::Float(value) if value.id() == scale.id())
        || scales.storage() != Some(scale)
        || scales.raw_little_endian().len() as u64 != scales.entries() * 4
        || scales.roles() != &NumericRoleSet::new(&[NumericRole::Storage])?
    {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    Ok((coefficients, scales))
}
struct LookupDescription<'a> {
    scale: &'a RegisteredSemanticRef,
    output: &'a RegisteredSemanticRef,
    coefficient: &'a RegisteredSemanticRef,
    table: &'a RegisteredSemanticRef,
    books: (
        &'a crate::LiteralCodebookSemantics,
        &'a crate::LiteralCodebookSemantics,
    ),
    roles: &'a NumericRoleSet,
}
fn lookup_counts(
    registry: &NumericRegistry,
    description: LookupDescription<'_>,
    code_lengths: impl Iterator<Item = usize>,
    scale_lengths: impl Iterator<Item = usize>,
    assignments: usize,
    bitmap_bytes: usize,
    limits: BlockScaleLookupLimits,
) -> NumericResult<u64> {
    let LookupDescription {
        scale,
        output,
        coefficient,
        table,
        books,
        roles,
    } = description;
    let mut descriptor = 8;
    for length in code_lengths {
        checked_parameter_add(&mut descriptor, 1)?;
        checked_parameter_add(&mut descriptor, lookup_length(length)?)?;
    }
    checked_parameter_add(&mut descriptor, 3)?;
    let mut fields = 0;
    let mut bits = 0;
    for length in scale_lengths {
        checked_parameter_add(&mut fields, 1)?;
        let length = lookup_length(length)?;
        checked_parameter_add(&mut bits, length)?;
        checked_parameter_add(&mut descriptor, 1)?;
        checked_parameter_add(&mut descriptor, length)?;
    }
    checked_parameter_add(&mut descriptor, 1)?;
    checked_parameter_add(&mut descriptor, lookup_length(assignments)?)?;
    checked_parameter_add(&mut descriptor, 1)?;
    checked_parameter_add(&mut descriptor, lookup_length(bitmap_bytes)?)?;
    checked_parameter_add(&mut descriptor, 1)?;
    for reference in [scale, output] {
        checked_parameter_add(&mut descriptor, lookup_reference_units(reference)?)?;
        checked_parameter_add(&mut descriptor, lookup_scalar_units(registry, reference)?)?;
    }
    checked_parameter_add(
        &mut descriptor,
        lookup_table_units(registry, coefficient, books.0)?,
    )?;
    checked_parameter_add(
        &mut descriptor,
        lookup_table_units(registry, table, books.1)?,
    )?;
    checked_parameter_add(&mut descriptor, 4)?;
    checked_parameter_add(
        &mut descriptor,
        lookup_encoded_units(|writer| roles.encode(writer))?,
    )?;
    let hard = BlockScaleLookupLimits::default();
    for (count, cap, absolute, defect) in [
        (
            fields,
            limits.fields,
            hard.fields,
            BlockProfileDefect::ScaleLookupFieldLimit,
        ),
        (
            bits,
            limits.input_bits,
            hard.input_bits,
            BlockProfileDefect::ScaleLookupBitLimit,
        ),
        (
            lookup_length(assignments)?,
            limits.output_assignments,
            hard.output_assignments,
            BlockProfileDefect::ScaleLookupAssignmentLimit,
        ),
        (
            lookup_length(assignments)?,
            limits.table_lookups,
            hard.table_lookups,
            BlockProfileDefect::ScaleLookupLimit,
        ),
        (
            descriptor,
            limits.descriptor_items,
            hard.descriptor_items,
            BlockProfileDefect::GridDescriptorLimit,
        ),
    ] {
        if count > cap || count > absolute {
            return Err(profile(defect));
        }
    }
    Ok(descriptor)
}
fn validate_lookup(
    draft: &BlockStorageDraft,
    registry: &NumericRegistry,
    limits: BlockProfileLimits,
) -> NumericResult<()> {
    let (
        BlockCodes::Integer {
            bits,
            transform: IntegerCodeTransform::UnsignedBias(0),
            bit_positions,
        },
        BlockScaleField::LookupF32 {
            codebook: table,
            index_bits,
            index_bit_positions,
            output_parameters,
            forbidden_indices,
        },
        Some((codebook, coefficient)),
    ) = (
        &draft.codes,
        &draft.scale_field,
        lookup_coefficient(&draft.reconstruction),
    )
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    let books = lookup_references(
        registry,
        &draft.scale,
        &draft.output,
        (codebook, coefficient),
        table,
        *bits,
        *index_bits,
    )?;
    if !(2..=512).contains(&draft.block_bytes) {
        return Err(profile(BlockProfileDefect::BlockByteRange));
    }
    if draft.block_bytes > limits.bytes {
        return Err(profile(BlockProfileDefect::BlockByteLimit));
    }
    let code_count = lookup_length(bit_positions.len())?
        .checked_mul(u64::from(*bits))
        .ok_or_else(|| profile(BlockProfileDefect::MapPositionCountOverflow))?;
    if code_count > 2048 || code_count > limits.code_bit_positions {
        return Err(profile(BlockProfileDefect::CodeBitPositionLimit));
    }
    if draft.wire_order != ScalarByteOrder::Little {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    if draft.roles != NumericRoleSet::new(&[NumericRole::Storage])? {
        return Err(profile(BlockProfileDefect::RoleMismatch));
    }
    lookup_counts(
        registry,
        LookupDescription {
            scale: &draft.scale,
            output: &draft.output,
            coefficient: codebook,
            table,
            books,
            roles: &draft.roles,
        },
        bit_positions.iter().map(Vec::len),
        index_bit_positions.iter().map(Vec::len),
        output_parameters.len(),
        forbidden_indices.len(),
        limits.lookup,
    )?;
    if bit_positions.len() as u64 != draft.block_elements
        || bit_positions
            .iter()
            .any(|row| row.len() != usize::from(*bits))
    {
        return Err(profile(BlockProfileDefect::MapShapeMismatch));
    }
    if index_bit_positions.is_empty()
        || index_bit_positions
            .iter()
            .any(|row| row.len() != usize::from(*index_bits))
        || output_parameters.len() as u64 != draft.block_elements
    {
        return Err(profile(BlockProfileDefect::ParameterMapShape));
    }
    if output_parameters
        .iter()
        .any(|index| usize::from(*index) >= index_bit_positions.len())
    {
        return Err(profile(BlockProfileDefect::ParameterIndexOutOfBounds));
    }
    let mut seen = [false; 4096];
    for bit in bit_positions.iter().flatten() {
        if u64::from(*bit) >= draft.block_bytes * 8 {
            return Err(profile(BlockProfileDefect::BitPositionOutOfBounds));
        }
        let owned = seen
            .get_mut(*bit as usize)
            .ok_or_else(|| profile(BlockProfileDefect::BitPositionOutOfBounds))?;
        if *owned {
            return Err(profile(BlockProfileDefect::DuplicateBitPosition));
        }
        *owned = true;
    }
    let mut scales_seen = [false; 4096];
    for bit in index_bit_positions.iter().flatten() {
        if u64::from(*bit) >= draft.block_bytes * 8 {
            return Err(profile(BlockProfileDefect::BitPositionOutOfBounds));
        }
        let owned = scales_seen
            .get_mut(*bit as usize)
            .ok_or_else(|| profile(BlockProfileDefect::BitPositionOutOfBounds))?;
        if *owned {
            return Err(profile(BlockProfileDefect::DuplicateBitPosition));
        }
        if *seen
            .get(*bit as usize)
            .ok_or_else(|| profile(BlockProfileDefect::BitPositionOutOfBounds))?
        {
            return Err(profile(BlockProfileDefect::ScaleCodeOverlap));
        }
        *owned = true;
    }
    let entries = 1_usize << index_bits;
    let bitmap_bytes = entries.div_ceil(8);
    if forbidden_indices.len() != bitmap_bytes {
        return Err(profile(BlockProfileDefect::ScaleLookupBitmapLength));
    }
    let last_mask = if entries < 8 {
        (1_u8 << entries) - 1
    } else {
        u8::MAX
    };
    if forbidden_indices
        .last()
        .copied()
        .ok_or_else(|| profile(BlockProfileDefect::ScaleLookupBitmapLength))?
        & !last_mask
        != 0
    {
        return Err(profile(BlockProfileDefect::ScaleLookupBitmapUnusedBits));
    }
    let mut admitted = false;
    for index in 0..entries {
        let byte = forbidden_indices
            .get(index / 8)
            .ok_or_else(|| profile(BlockProfileDefect::ScaleLookupBitmapLength))?;
        if byte & (1 << (index % 8)) == 0 {
            admitted = true;
            break;
        }
    }
    if !admitted {
        return Err(profile(BlockProfileDefect::ScaleLookupNoAdmittedIndex));
    }
    Ok(())
}
fn initial_lookup_entry(
    registry: &NumericRegistry,
    name: &str,
) -> NumericResult<RegisteredSemantic> {
    // `(elements, bytes, scale fields, scale table, coefficient table, its scalar, code bits)`.
    // The `mlx-*` profiles (ADR-0012 amendment of 2026-10-07) are MLX's separated layout: the
    // group's code bytes, one little-endian bit stream with code `i` at bits `i * bits` up, then
    // the group's one scale byte from its own tensor; `gguf-*` keep llama.cpp's interleaved blocks.
    let (elements, bytes, fields, table_name, coefficient_name, coefficient_scalar, code_bits) =
        match name {
            "gguf-mxfp4" | "mlx-mxfp4" => (
                32_usize,
                17,
                1,
                "ggml-mxfp4-scale-codebook",
                "ggml-fp4-literal-codebook",
                LookupCoefficient::Int8,
                4_usize,
            ),
            "gguf-nvfp4" => (
                64,
                36,
                4,
                "ggml-nvfp4-scale-codebook",
                "ggml-fp4-literal-codebook",
                LookupCoefficient::Int8,
                4,
            ),
            "mlx-nvfp4" => (
                16,
                9,
                1,
                "ggml-nvfp4-scale-codebook",
                "ggml-fp4-literal-codebook",
                LookupCoefficient::Int8,
                4,
            ),
            "mlx-mxfp8" => (
                32,
                33,
                1,
                "ocp-e8m0-scale-codebook",
                "ocp-e4m3-literal-codebook",
                LookupCoefficient::Fp32,
                8,
            ),
            _ => return Err(profile(BlockProfileDefect::ReferenceAssociation)),
        };
    let separated = name.starts_with("mlx-");
    let reference = |name| -> NumericResult<RegisteredSemanticRef> {
        RegisteredSemanticRef::of(registry.resolve(&standard_alias(registry, name)?)?)
    };
    let scale = reference("fp32")?;
    let output = reference("fp32")?;
    let coefficient = reference(coefficient_name)?;
    let table = reference(table_name)?;
    let books = lookup_references(
        registry,
        &scale,
        &output,
        (&coefficient, coefficient_scalar),
        &table,
        code_bits as u8,
        8,
    )?;
    let roles = NumericRoleSet::new(&[NumericRole::Storage])?;
    let limits = BlockProfileLimits::default();
    lookup_counts(
        registry,
        LookupDescription {
            scale: &scale,
            output: &output,
            coefficient: &coefficient,
            table: &table,
            books,
            roles: &roles,
        },
        (0..elements).map(|_| code_bits),
        (0..fields).map(|_| 8),
        elements,
        32,
        limits.lookup,
    )?;
    let code_rows = (0..elements)
        .map(|index| {
            let position = if separated {
                index * code_bits
            } else if fields == 1 {
                (1 + index % 16) * 8 + if index >= 16 { 4 } else { 0 }
            } else {
                (4 + (index / 16) * 8 + index % 8) * 8 + if index % 16 >= 8 { 4 } else { 0 }
            };
            (0..code_bits).map(|bit| (position + bit) as u32).collect()
        })
        .collect();
    let scale_start = if separated { elements * code_bits } else { 0 };
    let scale_rows = (0..fields)
        .map(|index| {
            (0..8)
                .map(|bit| (scale_start + index * 8 + bit) as u32)
                .collect()
        })
        .collect();
    // E8M0 255 is no scale (OCP: NaN; MLX's own decode answers infinity; the shared half table
    // holds a finite 2^127): every E8M0 profile refuses it. MLX's E4M3 scales carry a sign and
    // read 127 and 255 as NaN, where the shared NVFP4 helper table ignores bit 7 and reads 127 as
    // zero; the two agree on 0..=126 only, so MLX's NVFP4 profile refuses 127..=255.
    let mut forbidden = vec![0; 32];
    if name == "mlx-nvfp4" {
        *forbidden
            .get_mut(15)
            .ok_or_else(|| profile(BlockProfileDefect::ScaleLookupBitmapLength))? = 0x80;
        for byte in forbidden.iter_mut().skip(16) {
            *byte = 0xff;
        }
    } else if fields == 1 {
        *forbidden
            .get_mut(31)
            .ok_or_else(|| profile(BlockProfileDefect::ScaleLookupBitmapLength))? = 0x80;
    }
    let reconstruction = match coefficient_scalar {
        LookupCoefficient::Int8 => BlockReconstruction::ExactF32ScaleLiteralLookup {
            codebook: coefficient,
        },
        LookupCoefficient::Fp32 => BlockReconstruction::ExactF32ScaleF32LiteralLookup {
            codebook: coefficient,
        },
    };
    let schema_hash = block_schema_hash(&reconstruction)?;
    let body = BlockStorageSemantics::validate(
        BlockStorageDraft {
            block_elements: elements as u64,
            block_bytes: bytes,
            wire_order: ScalarByteOrder::Little,
            codes: BlockCodes::Integer {
                bits: code_bits as u8,
                transform: IntegerCodeTransform::UnsignedBias(0),
                bit_positions: code_rows,
            },
            scale_field: BlockScaleField::LookupF32 {
                codebook: table,
                index_bits: 8,
                index_bit_positions: scale_rows,
                output_parameters: (0..elements)
                    .map(|index| if fields == 1 { 0 } else { (index / 16) as u16 })
                    .collect(),
                forbidden_indices: forbidden,
            },
            scale,
            output,
            reconstruction,
            roles,
        },
        registry,
        limits,
    )?;
    Ok(RegisteredSemantic::new(
        RegisteredSemanticId::new(
            SemanticNamespace::new("numeric")?,
            SemanticName::new(name)?,
            SemanticVersion::new(1),
            schema_hash,
        ),
        SemanticBody::BlockStorage(body),
    ))
}
fn f32_literal_product(word: u32, coefficient: i32) -> u32 {
    let negative = (word >> 31 != 0) ^ (coefficient < 0);
    let exponent = (word >> 23) & 255;
    let fraction = word & 0x007f_ffff;
    if exponent == 255 {
        if fraction != 0 || coefficient == 0 {
            return 0x7fc0_0000;
        }
        return (u32::from(negative) << 31) | 0x7f80_0000;
    }
    let significand = if exponent == 0 {
        fraction
    } else {
        (1 << 23) | fraction
    };
    if significand == 0 || coefficient == 0 {
        return u32::from(negative) << 31;
    }
    let magnitude = i64::from(significand) * i64::from(coefficient).abs();
    pack_lattice(
        if negative { -magnitude } else { magnitude },
        if exponent == 0 {
            -149
        } else {
            exponent as i32 - 150
        },
    )
}
/// **`scale · coefficient` for two binary32 words, rounded once to binary32** (schema 8): the
/// exact product of the two significands, packed by the one original lattice packer. A NaN in
/// either is the canonical quiet NaN, infinity times zero is that NaN, infinity times anything else
/// is infinity, and a zero takes the exclusive-or of the two signs.
fn f32_word_product(scale: u32, coefficient: u32) -> u32 {
    let negative = ((scale ^ coefficient) >> 31) != 0;
    let parts = |word: u32| ((word >> 23) & 255, word & 0x007f_ffff);
    let ((scale_exponent, scale_fraction), (coefficient_exponent, coefficient_fraction)) =
        (parts(scale), parts(coefficient));
    let nan = |exponent: u32, fraction: u32| exponent == 255 && fraction != 0;
    let infinite = |exponent: u32, fraction: u32| exponent == 255 && fraction == 0;
    let zero = |exponent: u32, fraction: u32| exponent == 0 && fraction == 0;
    if nan(scale_exponent, scale_fraction) || nan(coefficient_exponent, coefficient_fraction) {
        return 0x7fc0_0000;
    }
    let infinity = infinite(scale_exponent, scale_fraction)
        || infinite(coefficient_exponent, coefficient_fraction);
    let nothing =
        zero(scale_exponent, scale_fraction) || zero(coefficient_exponent, coefficient_fraction);
    if infinity {
        return if nothing {
            0x7fc0_0000
        } else {
            (u32::from(negative) << 31) | 0x7f80_0000
        };
    }
    if nothing {
        return u32::from(negative) << 31;
    }
    let lattice = |exponent: u32, fraction: u32| {
        if exponent == 0 {
            (i64::from(fraction), -149)
        } else {
            (i64::from((1 << 23) | fraction), exponent as i32 - 150)
        }
    };
    let (scale_significand, scale_shift) = lattice(scale_exponent, scale_fraction);
    let (coefficient_significand, coefficient_shift) =
        lattice(coefficient_exponent, coefficient_fraction);
    let magnitude = scale_significand * coefficient_significand;
    pack_lattice(
        if negative { -magnitude } else { magnitude },
        scale_shift + coefficient_shift,
    )
}
fn capture_lookup(
    registry: &NumericRegistry,
    body: &BlockStorageSemantics,
    bytes: &[u8],
    output: &mut [u32],
) -> NumericResult<()> {
    let (
        BlockCodes::Integer {
            bits,
            bit_positions,
            ..
        },
        BlockScaleField::LookupF32 {
            codebook: table,
            index_bits,
            index_bit_positions,
            output_parameters,
            forbidden_indices,
        },
        Some((codebook, coefficient)),
    ) = (
        body.codes(),
        body.scale_field(),
        lookup_coefficient(body.reconstruction()),
    )
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    let (coefficients, scales) = lookup_references(
        registry,
        body.scale(),
        body.output(),
        (codebook, coefficient),
        table,
        *bits,
        *index_bits,
    )?;
    let mut captured = [0_u16; 64];
    for (field, (row, raw)) in index_bit_positions
        .iter()
        .zip(captured.iter_mut())
        .enumerate()
    {
        *raw = grid_field(bytes, row)?;
        let forbidden = forbidden_indices
            .get(usize::from(*raw) / 8)
            .ok_or_else(|| profile(BlockProfileDefect::ReferenceAssociation))?;
        if forbidden & (1 << (usize::from(*raw) % 8)) != 0 {
            return Err(NumericError::BlockDecode(
                BlockDecodeDefect::ForbiddenScaleIndex {
                    field: field as u16,
                    index: *raw as u8,
                },
            ));
        }
    }
    for ((row, selector), destination) in bit_positions.iter().zip(output_parameters).zip(output) {
        let raw = usize::from(grid_field(bytes, row)?);
        let width = match coefficient {
            LookupCoefficient::Int8 => 1,
            LookupCoefficient::Fp32 => 4,
        };
        let literal = coefficients
            .raw_little_endian()
            .get(raw * width..raw * width + width)
            .ok_or_else(|| profile(BlockProfileDefect::ReferenceAssociation))?;
        let selected = captured
            .get(usize::from(*selector))
            .ok_or_else(|| profile(BlockProfileDefect::ReferenceAssociation))?;
        let index = usize::from(*selected) * 4;
        let scale_bytes: [u8; 4] = scales
            .raw_little_endian()
            .get(index..index + 4)
            .ok_or_else(|| profile(BlockProfileDefect::ReferenceAssociation))?
            .try_into()
            .map_err(|_| profile(BlockProfileDefect::ReferenceAssociation))?;
        let scale = u32::from_le_bytes(scale_bytes);
        *destination = match (coefficient, literal) {
            (LookupCoefficient::Int8, [byte]) => {
                f32_literal_product(scale, i32::from(i8::from_le_bytes([*byte])))
            }
            (LookupCoefficient::Fp32, &[a, b, c, d]) => {
                f32_word_product(scale, u32::from_le_bytes([a, b, c, d]))
            }
            _ => return Err(profile(BlockProfileDefect::ReferenceAssociation)),
        };
    }
    Ok(())
}

fn lookup_magnitude(
    registry: &NumericRegistry,
    reconstruction: &BlockReconstruction,
    bits: u8,
    transform: IntegerCodeTransform,
) -> NumericResult<i32> {
    let Some(reference) = reconstruction.codebook() else {
        return integer_magnitude(bits, transform);
    };
    let book = registry.resolve_literal_codebook(reference)?;
    if transform != IntegerCodeTransform::UnsignedBias(0)
        || !(1..=8).contains(&bits)
        || book.entries() != 1_u64 << bits
        || book.lanes() != 1
    {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    let expected = standard_alias(registry, "int8")?;
    if !matches!(book.element(), crate::ElementType::Integer(value) if value.id() == &expected) {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    Ok(book
        .raw_little_endian()
        .iter()
        .map(|value| i32::from(i8::from_le_bytes([*value])).abs())
        .fold(0, i32::max))
}
fn integer_magnitude(bits: u8, transform: IntegerCodeTransform) -> NumericResult<i32> {
    match transform {
        IntegerCodeTransform::UnsignedBias(bias) => {
            let top = (1_i32 << bits) - 1;
            if i32::from(bias) > top {
                return Err(profile(BlockProfileDefect::InvalidIntegerBias));
            }
            Ok(i32::from(bias).max(top - i32::from(bias)))
        }
        IntegerCodeTransform::TwosComplement => Ok(1_i32 << (bits - 1)),
    }
}
pub(crate) fn validate_reference(
    registry: &NumericRegistry,
    reference: &RegisteredSemanticRef,
    name: &str,
    bits: u16,
    exponent: u8,
    mantissa: u8,
    roles: &[NumericRole],
) -> NumericResult<()> {
    let entry = registry.resolve_ref(reference)?;
    let SemanticBody::NumericFormat(body) = entry.body() else {
        return Err(NumericError::SemanticKindMismatch {
            id: Box::new(reference.id().clone()),
            expected: SemanticKind::NumericFormat,
            found: entry.body().kind(),
        });
    };
    let id = standard_alias(registry, name)?;
    if reference.id() != &id || id.schema_hash() != &format_schema_hash()? {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    let expected = NumericFormat::new(
        NumericStorageDescriptor::validate(crate::registry::ieee_float_draft(
            bits, exponent, mantissa,
        ))?,
        NumericRoleSet::new(roles)?,
    );
    if body != &expected {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    }
    Ok(())
}
fn encode_reference(writer: &mut CanonicalWriter, reference: &RegisteredSemanticRef) {
    reference.id().encode(writer);
    writer.digest(reference.body_hash());
}
pub fn block_schema_hash(reconstruction: &BlockReconstruction) -> NumericResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer
        .text("block-storage-semantics")
        .u32(match reconstruction {
            BlockReconstruction::ExactF32ScaleLiteralLookup { .. } => 7,
            BlockReconstruction::ExactF32ScaleF32LiteralLookup { .. } => 8,
            BlockReconstruction::ExactF16Grid { multiplier, .. } => match multiplier {
                BlockGridMultiplier::Odd { .. } => 5,
                BlockGridMultiplier::Constant { .. } => 6,
            },
            BlockReconstruction::ExactF16LiteralLookup { .. }
            | BlockReconstruction::ExactF16MappedLiteralLookup { .. } => 4,
            BlockReconstruction::ExactF16IntegerProduct => 1,
            BlockReconstruction::ExactF16IntegerProductPlusF16 { .. } => 2,
            BlockReconstruction::ExactF16MappedIntegerProduct { .. }
            | BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped { .. } => 3,
        });
    Ok(writer.hash(schema("numeric-block-storage-schema", 1)?))
}
pub(crate) fn initial_block_entry(
    registry: &NumericRegistry,
    name: &str,
) -> NumericResult<RegisteredSemantic> {
    if matches!(
        name,
        "gguf-mxfp4" | "gguf-nvfp4" | "mlx-mxfp4" | "mlx-nvfp4" | "mlx-mxfp8"
    ) {
        return initial_lookup_entry(registry, name);
    }
    if matches!(
        name,
        "gguf-iq2-xxs"
            | "gguf-iq2-xs"
            | "gguf-iq2-s"
            | "gguf-iq3-xxs"
            | "gguf-iq3-s"
            | "gguf-iq1-s"
            | "gguf-iq1-m"
            | "gguf-tq1-0"
    ) {
        return crate::grid_facts::block_entry(registry, name);
    }
    let (bits, bytes, transform) = match name {
        "gguf-q1-0" => (1_u8, 18_u64, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q2-0" => (2, 18, IntegerCodeTransform::UnsignedBias(1)),
        "gguf-tq2-0" => (2, 66, IntegerCodeTransform::UnsignedBias(1)),
        "gguf-iq4-nl" => (4_u8, 18_u64, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-iq4-xs" => (4_u8, 136_u64, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q4-0" => (4_u8, 18_u64, IntegerCodeTransform::UnsignedBias(8)),
        "gguf-q5-0" => (5, 22, IntegerCodeTransform::UnsignedBias(16)),
        "gguf-q8-0" => (8, 34, IntegerCodeTransform::TwosComplement),
        "gguf-q4-1" => (4, 20, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q5-1" => (5, 24, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q4-k" => (4, 144, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q5-k" => (5, 176, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q6-k" => (6, 210, IntegerCodeTransform::UnsignedBias(32)),
        "gguf-q2-k" => (2, 84, IntegerCodeTransform::UnsignedBias(0)),
        "gguf-q3-k" => (3, 110, IntegerCodeTransform::UnsignedBias(4)),
        _ => return Err(profile(BlockProfileDefect::ReferenceAssociation)),
    };
    let scale = RegisteredSemanticRef::of(registry.resolve(&standard_alias(registry, "fp16")?)?)?;
    let output = RegisteredSemanticRef::of(registry.resolve(&standard_alias(registry, "fp32")?)?)?;
    let affine = matches!(name, "gguf-q4-1" | "gguf-q5-1");
    let mapped = matches!(
        name,
        "gguf-q4-k" | "gguf-q5-k" | "gguf-q6-k" | "gguf-q2-k" | "gguf-q3-k"
    );
    let elements = match name {
        "gguf-q1-0" => 128_u32,
        "gguf-q2-0" => 64,
        "gguf-tq2-0" => 256,
        _ if mapped || name == "gguf-iq4-xs" => 256,
        _ => 32,
    };
    let reconstruction = if name == "gguf-q1-0" {
        BlockReconstruction::ExactF16LiteralLookup {
            codebook: RegisteredSemanticRef::of(
                registry.resolve(&standard_alias(registry, "ggml-q1-literal-codebook")?)?,
            )?,
        }
    } else if matches!(name, "gguf-iq4-nl" | "gguf-iq4-xs") {
        let codebook = RegisteredSemanticRef::of(
            registry.resolve(&standard_alias(registry, "ggml-iq4-literal-codebook")?)?,
        )?;
        if name == "gguf-iq4-nl" {
            BlockReconstruction::ExactF16LiteralLookup { codebook }
        } else {
            BlockReconstruction::ExactF16MappedLiteralLookup {
                codebook,
                multipliers: BlockIntegerParameters {
                    bits: 6,
                    transform: IntegerCodeTransform::UnsignedBias(32),
                    bit_positions: (0..8_u32)
                        .map(|group| {
                            (0..6)
                                .map(|bit| {
                                    if bit < 4 {
                                        (4 + group / 2) * 8 + (group % 2) * 4 + bit
                                    } else {
                                        16 + group * 2 + bit - 4
                                    }
                                })
                                .collect()
                        })
                        .collect(),
                    output_parameters: (0..256_u16).map(|row| row / 32).collect(),
                },
            }
        }
    } else if name == "gguf-q2-k" {
        BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped {
            multipliers: BlockIntegerParameters {
                bits: 4,
                transform: IntegerCodeTransform::UnsignedBias(0),
                bit_positions: (0..16_u32)
                    .map(|j| (0..4).map(|k| j * 8 + k).collect())
                    .collect(),
                output_parameters: (0..256_u16).map(|i| i / 16).collect(),
            },
            offset: 82,
            subtrahend: scale.clone(),
            subtrahend_multipliers: BlockIntegerParameters {
                bits: 4,
                transform: IntegerCodeTransform::UnsignedBias(0),
                bit_positions: (0..16_u32)
                    .map(|j| (0..4).map(|k| j * 8 + 4 + k).collect())
                    .collect(),
                output_parameters: (0..256_u16).map(|i| i / 16).collect(),
            },
        }
    } else if name == "gguf-q3-k" {
        BlockReconstruction::ExactF16MappedIntegerProduct {
            multipliers: BlockIntegerParameters {
                bits: 6,
                transform: IntegerCodeTransform::UnsignedBias(32),
                bit_positions: (0..16_u32)
                    .map(|j| {
                        (0..6)
                            .map(|k| {
                                if k < 4 {
                                    (96 + j % 8) * 8 + 4 * (j / 8) + k
                                } else {
                                    (104 + j % 4) * 8 + 2 * (j / 4) + k - 4
                                }
                            })
                            .collect()
                    })
                    .collect(),
                output_parameters: (0..256_u16).map(|i| i / 16).collect(),
            },
        }
    } else if name == "gguf-q6-k" {
        BlockReconstruction::ExactF16MappedIntegerProduct {
            multipliers: BlockIntegerParameters {
                bits: 8,
                transform: IntegerCodeTransform::TwosComplement,
                bit_positions: (0..16_u32)
                    .map(|j| (0..8).map(|k| 1536 + j * 8 + k).collect())
                    .collect(),
                output_parameters: (0..256_u16).map(|i| i / 16).collect(),
            },
        }
    } else if mapped {
        let mut scales = Vec::with_capacity(8);
        let mut minima = Vec::with_capacity(8);
        for j in 0..8_u32 {
            let mut scale_row = Vec::with_capacity(6);
            let mut min_row = Vec::with_capacity(6);
            for k in 0..6_u32 {
                scale_row.push(
                    32 + if j < 4 {
                        j * 8 + k
                    } else if k < 4 {
                        (j + 4) * 8 + k
                    } else {
                        (j - 4) * 8 + 6 + k - 4
                    },
                );
                min_row.push(
                    32 + if j < 4 {
                        (j + 4) * 8 + k
                    } else if k < 4 {
                        (j + 4) * 8 + 4 + k
                    } else {
                        j * 8 + 6 + k - 4
                    },
                );
            }
            scales.push(scale_row);
            minima.push(min_row);
        }
        BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped {
            multipliers: BlockIntegerParameters {
                bits: 6,
                transform: IntegerCodeTransform::UnsignedBias(0),
                bit_positions: scales,
                output_parameters: (0..256_u16).map(|i| i / 32).collect(),
            },
            offset: 2,
            subtrahend: scale.clone(),
            subtrahend_multipliers: BlockIntegerParameters {
                bits: 6,
                transform: IntegerCodeTransform::UnsignedBias(0),
                bit_positions: minima,
                output_parameters: (0..256_u16).map(|i| i / 32).collect(),
            },
        }
    } else if affine {
        BlockReconstruction::ExactF16IntegerProductPlusF16 {
            offset: 2,
            addend: scale.clone(),
        }
    } else {
        BlockReconstruction::ExactF16IntegerProduct
    };
    let schema_hash = block_schema_hash(&reconstruction)?;
    let extra = if affine { 16 } else { 0 };
    let mut rows = Vec::with_capacity(elements as usize);
    for i in 0..elements {
        let mut row = Vec::with_capacity(usize::from(bits));
        for k in 0..u32::from(bits) {
            let position = if name == "gguf-q1-0" {
                16 + i
            } else if name == "gguf-q2-0" {
                16 + 2 * i + k
            } else if name == "gguf-tq2-0" {
                (32 * (i / 128) + i % 32) * 8 + 2 * ((i % 128) / 32) + k
            } else if name == "gguf-iq4-xs" {
                (8 + (i / 32) * 16 + i % 16) * 8 + ((i % 32) / 16) * 4 + k
            } else if name == "gguf-q2-k" {
                let chunk = i / 128;
                let local = i % 128;
                (16 + chunk * 32 + local % 32) * 8 + (local / 32) * 2 + k
            } else if name == "gguf-q3-k" {
                let chunk = i / 128;
                let local = i % 128;
                if k < 2 {
                    (32 + chunk * 32 + local % 32) * 8 + (local / 32) * 2 + k
                } else {
                    (local % 32) * 8 + i / 32
                }
            } else if name == "gguf-q6-k" {
                let chunk = i / 128;
                let local = i % 128;
                let segment = local / 32;
                let lane = local % 32;
                if k < 4 {
                    (chunk * 64 + lane + 32 * (segment % 2)) * 8 + 4 * (segment / 2) + k
                } else {
                    (128 + chunk * 32 + lane) * 8 + 2 * segment + k - 4
                }
            } else if mapped {
                let group = i / 32;
                let lane = i % 32;
                if k == 4 {
                    (16 + lane) * 8 + group
                } else {
                    ((if bits == 4 { 16 } else { 48 }) + (group / 2) * 32 + lane) * 8
                        + (group % 2) * 4
                        + k
                }
            } else {
                match bits {
                    4 => 16 + 8 * (i % 16) + if i >= 16 { 4 } else { 0 } + k,
                    5 if k == 4 => 16 + i,
                    5 => 48 + 8 * (i % 16) + if i >= 16 { 4 } else { 0 } + k,
                    _ => 16 + 8 * i + k,
                }
            };
            row.push(position + extra);
        }
        rows.push(row);
    }
    let body = BlockStorageSemantics::validate(
        BlockStorageDraft {
            block_elements: u64::from(elements),
            block_bytes: bytes,
            wire_order: ScalarByteOrder::Little,
            codes: BlockCodes::Integer {
                bits,
                transform,
                bit_positions: rows,
            },
            scale_field: BlockScaleField::ContiguousF16 {
                offset: match name {
                    "gguf-tq2-0" => 64,
                    "gguf-q6-k" => 208,
                    "gguf-q2-k" => 80,
                    "gguf-q3-k" => 108,
                    _ => 0,
                },
            },
            scale,
            output,
            reconstruction,
            roles: NumericRoleSet::new(&[NumericRole::Storage])?,
        },
        registry,
        BlockProfileLimits::default(),
    )?;
    Ok(RegisteredSemantic::new(
        RegisteredSemanticId::new(
            SemanticNamespace::new("numeric")?,
            SemanticName::new(name)?,
            SemanticVersion::new(1),
            schema_hash,
        ),
        SemanticBody::BlockStorage(body),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockInput<'a> {
    pub bytes: &'a [u8],
    pub offset: u64,
    pub order: ScalarByteOrder,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDecodeLimits {
    pub blocks: u64,
    pub input_bytes: u64,
    pub output_elements: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDecodeBudget {
    limits: BlockDecodeLimits,
    blocks: u64,
    input_bytes: u64,
    output_elements: u64,
}
impl BlockDecodeBudget {
    pub const fn new(limits: BlockDecodeLimits) -> Self {
        Self {
            limits,
            blocks: 0,
            input_bytes: 0,
            output_elements: 0,
        }
    }
    pub const fn blocks(&self) -> u64 {
        self.blocks
    }
    pub const fn input_bytes(&self) -> u64 {
        self.input_bytes
    }
    pub const fn output_elements(&self) -> u64 {
        self.output_elements
    }
    /// The three counters after `blocks`, `input_bytes` and `output_elements` more, refused past
    /// a limit or on overflow, without charging anything.
    pub(crate) fn preflight(
        &self,
        blocks: u64,
        input_bytes: u64,
        output_elements: u64,
    ) -> NumericResult<[u64; 3]> {
        let overflow = NumericError::BlockDecode(BlockDecodeDefect::CounterOverflow);
        let next = [
            self.blocks.checked_add(blocks).ok_or(overflow.clone())?,
            self.input_bytes
                .checked_add(input_bytes)
                .ok_or(overflow.clone())?,
            self.output_elements
                .checked_add(output_elements)
                .ok_or(overflow)?,
        ];
        if next[0] > self.limits.blocks {
            return Err(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit));
        }
        if next[1] > self.limits.input_bytes {
            return Err(NumericError::BlockDecode(BlockDecodeDefect::InputByteLimit));
        }
        if next[2] > self.limits.output_elements {
            return Err(NumericError::BlockDecode(
                BlockDecodeDefect::OutputElementLimit,
            ));
        }
        Ok(next)
    }
    /// Charges what [`Self::preflight`] answered.
    pub(crate) fn commit(&mut self, [blocks, input_bytes, output_elements]: [u64; 3]) {
        self.blocks = blocks;
        self.input_bytes = input_bytes;
        self.output_elements = output_elements;
    }
}
#[derive(Debug, PartialEq, Eq)]
pub struct DecodedBlock<'a> {
    storage: &'a RegisteredSemanticRef,
    output: &'a [u32],
}
impl<'a> DecodedBlock<'a> {
    pub(crate) const fn new(storage: &'a RegisteredSemanticRef, output: &'a [u32]) -> Self {
        Self { storage, output }
    }
    pub const fn storage(&self) -> &'a RegisteredSemanticRef {
        self.storage
    }
    pub const fn bits(&self) -> &'a [u32] {
        self.output
    }
}
fn grid_field(bytes: &[u8], positions: &[u32]) -> NumericResult<u16> {
    let mut value = 0_u16;
    for (bit, position) in positions.iter().copied().enumerate() {
        let byte = bytes
            .get((position / 8) as usize)
            .ok_or(NumericError::BlockDecode(
                BlockDecodeDefect::RangeOutOfBounds,
            ))?;
        value |= u16::from((byte >> (position % 8)) & 1) << bit;
    }
    Ok(value)
}
fn grid_product(
    scale: u16,
    multiplier: i32,
    grid: i32,
    denominator: u8,
    shift: Option<bool>,
    negative: bool,
) -> u32 {
    let numerator = match shift {
        None => grid,
        Some(sign) => 8 * grid + if sign { -1 } else { 1 },
    };
    let exponent = (scale >> 10) & 31;
    let sign = ((scale >> 15) != 0) ^ (multiplier < 0) ^ (numerator < 0);
    let result = if exponent == 31 && ((scale & 1023) != 0 || multiplier == 0 || numerator == 0) {
        0x7fc0_0000
    } else if exponent == 31 {
        (u32::from(sign) << 31) | 0x7f80_0000
    } else {
        let value = f16_lattice(scale) * i64::from(multiplier) * i64::from(numerator);
        if value == 0 {
            u32::from(sign) << 31
        } else {
            pack_lattice(
                value,
                -24 - i32::from(denominator) - if shift.is_some() { 3 } else { 0 },
            )
        }
    };
    result ^ (u32::from(negative) << 31)
}
fn capture_grid(
    registry: &NumericRegistry,
    body: &BlockStorageSemantics,
    bytes: &[u8],
    order: ScalarByteOrder,
    prepared: &mut [u32],
) -> NumericResult<()> {
    let BlockCodes::Grid {
        index_bits,
        index_bit_positions,
        output_lanes,
    } = body.codes()
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    let BlockReconstruction::ExactF16Grid {
        codebook,
        multiplier,
        scale_denominator_log2,
        shift,
        signs,
    } = body.reconstruction()
    else {
        return Err(profile(BlockProfileDefect::ReferenceAssociation));
    };
    let (book, signed) = grid_book(registry, codebook, 1_u64 << index_bits, None, false)?;
    let mask = match signs {
        BlockGridSigns::MaskLookup(mask) => {
            Some(grid_book(registry, &mask.codebook, 128, Some(1), true)?.0)
        }
        _ => None,
    };
    let scale = match body.scale_field() {
        BlockScaleField::LookupF32 { .. } => {
            return Err(profile(BlockProfileDefect::ReferenceAssociation));
        }
        BlockScaleField::ContiguousF16 { offset } => {
            let offset = usize::try_from(*offset)
                .map_err(|_| NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
            let a = *bytes.get(offset).ok_or(NumericError::BlockDecode(
                BlockDecodeDefect::RangeOutOfBounds,
            ))?;
            let b = *bytes.get(offset + 1).ok_or(NumericError::BlockDecode(
                BlockDecodeDefect::RangeOutOfBounds,
            ))?;
            match order {
                ScalarByteOrder::Little => u16::from_le_bytes([a, b]),
                ScalarByteOrder::Big => u16::from_be_bytes([a, b]),
            }
        }
        BlockScaleField::MappedF16 { bit_positions } => grid_field(bytes, bit_positions)?,
    };
    let mut indices = [0_u16; 64];
    for (value, row) in indices.iter_mut().zip(index_bit_positions) {
        *value = grid_field(bytes, row)?;
    }
    let mut odds = [0_u16; 384];
    if let Some(parameters) = multiplier.parameters() {
        for (value, row) in odds.iter_mut().zip(&parameters.bit_positions) {
            *value = grid_field(bytes, row)?;
        }
    }
    let mut sign_values = [0_u16; 384];
    match signs {
        BlockGridSigns::None => {}
        BlockGridSigns::Direct { bit_positions, .. } => {
            for (value, bit) in sign_values.iter_mut().zip(bit_positions) {
                *value = grid_field(bytes, std::slice::from_ref(bit))?;
            }
        }
        BlockGridSigns::MaskLookup(mask) => {
            for (value, row) in sign_values.iter_mut().zip(&mask.indices.bit_positions) {
                *value = grid_field(bytes, row)?;
            }
        }
    }
    let mut shifts = [0_u16; 384];
    if let BlockGridShift::OneEighth { bit_positions, .. } = shift {
        for (value, bit) in shifts.iter_mut().zip(bit_positions) {
            *value = grid_field(bytes, std::slice::from_ref(bit))?;
        }
    }
    let association = || profile(BlockProfileDefect::ReferenceAssociation);
    for (row, destination) in prepared.iter_mut().enumerate() {
        let lane = output_lanes.get(row).ok_or_else(association)?;
        let index = indices
            .get(usize::from(lane.index_field))
            .ok_or_else(association)?;
        let offset = u64::from(*index)
            .checked_mul(book.lanes())
            .and_then(|v| v.checked_add(u64::from(lane.lane)))
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(association)?;
        let raw = *book
            .raw_little_endian()
            .get(offset)
            .ok_or_else(association)?;
        let grid = if signed {
            i32::from(i8::from_le_bytes([raw]))
        } else {
            i32::from(raw)
        };
        let selected_multiplier = match multiplier {
            BlockGridMultiplier::Odd { parameters } => {
                let index = parameters
                    .output_parameters
                    .get(row)
                    .ok_or_else(association)?;
                2 * i32::from(*odds.get(usize::from(*index)).ok_or_else(association)?) + 1
            }
            BlockGridMultiplier::Constant { value } => *value,
        };
        let shift = match shift {
            BlockGridShift::None => None,
            BlockGridShift::OneEighth {
                output_parameters, ..
            } => {
                let selector = output_parameters.get(row).ok_or_else(association)?;
                Some(*shifts.get(usize::from(*selector)).ok_or_else(association)? != 0)
            }
        };
        let negative = match signs {
            BlockGridSigns::None => false,
            BlockGridSigns::Direct {
                output_parameters, ..
            } => {
                let selector = output_parameters.get(row).ok_or_else(association)?;
                *sign_values
                    .get(usize::from(*selector))
                    .ok_or_else(association)?
                    != 0
            }
            BlockGridSigns::MaskLookup(mask_payload) => {
                let BlockMaskLookup {
                    indices,
                    output_bits,
                    ..
                } = mask_payload.as_ref();
                let selector = indices.output_parameters.get(row).ok_or_else(association)?;
                let index = sign_values
                    .get(usize::from(*selector))
                    .ok_or_else(association)?;
                let value = mask
                    .ok_or_else(association)?
                    .raw_little_endian()
                    .get(usize::from(*index))
                    .ok_or_else(association)?;
                let bit = output_bits.get(row).ok_or_else(association)?;
                (value >> bit) & 1 != 0
            }
        };
        *destination = grid_product(
            scale,
            selected_multiplier,
            grid,
            *scale_denominator_log2,
            shift,
            negative,
        );
    }
    Ok(())
}
pub fn decode_block<'a>(
    registry: &NumericRegistry,
    storage: &'a RegisteredSemanticRef,
    input: BlockInput<'_>,
    output: &'a mut [u32],
    budget: &mut BlockDecodeBudget,
) -> NumericResult<DecodedBlock<'a>> {
    let body = registry.resolve_block_storage(storage)?;
    if !body.roles().contains(NumericRole::Storage) {
        return Err(NumericError::RoleNotDeclared {
            id: Box::new(storage.id().clone()),
            role: NumericRole::Storage,
        });
    }
    if input.order != body.wire_order() {
        return Err(NumericError::BlockDecode(BlockDecodeDefect::OrderMismatch));
    }
    let end = input
        .offset
        .checked_add(body.block_bytes())
        .ok_or(NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
    let begin = usize::try_from(input.offset)
        .map_err(|_| NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
    let end = usize::try_from(end)
        .map_err(|_| NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
    let bytes = input
        .bytes
        .get(begin..end)
        .ok_or(NumericError::BlockDecode(
            BlockDecodeDefect::RangeOutOfBounds,
        ))?;
    if u64::try_from(output.len()).ok() != Some(body.block_elements()) {
        return Err(NumericError::BlockDecode(
            BlockDecodeDefect::OutputLengthMismatch,
        ));
    }
    let lookup = body
        .reconstruction()
        .codebook()
        .map(|reference| registry.resolve_literal_codebook(reference))
        .transpose()?;
    let next_blocks = budget
        .blocks
        .checked_add(1)
        .ok_or(NumericError::BlockDecode(
            BlockDecodeDefect::CounterOverflow,
        ))?;
    let next_bytes =
        budget
            .input_bytes
            .checked_add(body.block_bytes())
            .ok_or(NumericError::BlockDecode(
                BlockDecodeDefect::CounterOverflow,
            ))?;
    let next_output = budget
        .output_elements
        .checked_add(body.block_elements())
        .ok_or(NumericError::BlockDecode(
            BlockDecodeDefect::CounterOverflow,
        ))?;
    if next_blocks > budget.limits.blocks {
        return Err(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit));
    }
    if next_bytes > budget.limits.input_bytes {
        return Err(NumericError::BlockDecode(BlockDecodeDefect::InputByteLimit));
    }
    if next_output > budget.limits.output_elements {
        return Err(NumericError::BlockDecode(
            BlockDecodeDefect::OutputElementLimit,
        ));
    }
    let mut prepared = [0_u32; 256];
    match body.codes() {
        BlockCodes::Integer { .. } if lookup_coefficient(body.reconstruction()).is_some() => {
            capture_lookup(
                registry,
                body,
                bytes,
                prepared
                    .get_mut(..output.len())
                    .ok_or(NumericError::BlockDecode(
                        BlockDecodeDefect::OutputLengthMismatch,
                    ))?,
            )?;
        }
        BlockCodes::Grid { .. } => {
            capture_grid(
                registry,
                body,
                bytes,
                input.order,
                prepared
                    .get_mut(..output.len())
                    .ok_or(NumericError::BlockDecode(
                        BlockDecodeDefect::OutputLengthMismatch,
                    ))?,
            )?;
        }
        BlockCodes::Integer {
            bits,
            transform,
            bit_positions,
        } => {
            let BlockScaleField::ContiguousF16 {
                offset: scale_offset,
            } = body.scale_field()
            else {
                return Err(profile(BlockProfileDefect::ReferenceAssociation));
            };
            // The profile bounds the block to 512 bytes and validates every
            // field and bit location. Capture the input span once. Walk the
            // maps once each, including codes that straddle disjoint planes.
            let mut captured = [0_u8; 512];
            let invalid = || profile(BlockProfileDefect::ReferenceAssociation);
            let captured = captured.get_mut(..bytes.len()).ok_or_else(invalid)?;
            captured.copy_from_slice(bytes);
            let half = |offset: u64| {
                let start = usize::try_from(offset).map_err(|_| invalid())?;
                let pair = *captured
                    .get(start..)
                    .and_then(|b| b.first_chunk::<2>())
                    .ok_or_else(invalid)?;
                Ok::<_, NumericError>(match input.order {
                    ScalarByteOrder::Little => u16::from_le_bytes(pair),
                    ScalarByteOrder::Big => u16::from_be_bytes(pair),
                })
            };
            let scale = half(*scale_offset)?;
            let addend = match body.reconstruction().second_field() {
                Some((offset, _)) => half(offset)?,
                None => 0,
            };
            let (multipliers, minima) = body.reconstruction().parameter_maps();
            let mut codes = [0_u16; 256];
            let mut raw_multipliers = [0_u16; 32];
            let mut raw_minima = [0_u16; 32];
            mapped_words(captured, bit_positions, &mut codes)?;
            if let Some(map) = multipliers {
                mapped_words(captured, map.bit_positions(), &mut raw_multipliers)?;
            }
            if let Some(map) = minima {
                mapped_words(captured, map.bit_positions(), &mut raw_minima)?;
            }
            let mut row_multipliers = [0_i32; 256];
            let mut row_minima = [0_i32; 256];
            if let Some(map) = multipliers {
                expand_parameters(map, &raw_multipliers, &mut row_multipliers);
            }
            if let Some(map) = minima {
                expand_parameters(map, &raw_minima, &mut row_minima);
            }
            let mut literals = [0_i32; 256];
            if let Some(book) = lookup {
                for (raw, literal) in codes.iter().zip(literals.iter_mut()).take(output.len()) {
                    let byte = book
                        .raw_little_endian()
                        .get(usize::from(*raw))
                        .ok_or_else(|| profile(BlockProfileDefect::ReferenceAssociation))?;
                    *literal = i32::from(i8::from_le_bytes([*byte]));
                }
            }
            for ((((raw, multiplier), minimum), literal), destination) in codes
                .iter()
                .copied()
                .zip(row_multipliers)
                .zip(row_minima)
                .zip(literals)
                .zip(prepared.iter_mut().take(output.len()))
            {
                let integer = decoded_integer(raw, *bits, *transform);
                *destination = match body.reconstruction() {
                    BlockReconstruction::ExactF32ScaleLiteralLookup { .. }
                    | BlockReconstruction::ExactF32ScaleF32LiteralLookup { .. } => {
                        return Err(profile(BlockProfileDefect::ReferenceAssociation));
                    }
                    BlockReconstruction::ExactF16Grid { .. } => {
                        return Err(profile(BlockProfileDefect::ReferenceAssociation));
                    }
                    BlockReconstruction::ExactF16LiteralLookup { .. } => {
                        exact_product(scale, literal)
                    }
                    BlockReconstruction::ExactF16MappedLiteralLookup { .. } => {
                        mapped_product(scale, multiplier, literal)
                    }
                    BlockReconstruction::ExactF16IntegerProduct => exact_product(scale, integer),
                    BlockReconstruction::ExactF16IntegerProductPlusF16 { .. } => {
                        exact_affine(scale, integer, addend)
                    }
                    BlockReconstruction::ExactF16MappedIntegerProduct { .. } => {
                        mapped_product(scale, multiplier, integer)
                    }
                    BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped { .. } => {
                        mapped_subtraction(scale, multiplier, integer, addend, minimum)
                    }
                };
            }
        }
    }
    budget.blocks = next_blocks;
    budget.input_bytes = next_bytes;
    budget.output_elements = next_output;
    for (destination, value) in output.iter_mut().zip(prepared) {
        *destination = value;
    }
    Ok(DecodedBlock { storage, output })
}
/// **One group of a profile whose scale is stored apart from its codes** (ADR-0012 amendment of
/// 2026-10-07, MLX's MX modes): the profile's block is the group's code bytes followed by its
/// scale bytes, and this assembles it from the two tensors and decodes it through
/// [`decode_block`].
///
/// The split is held to the body, not assumed: every code bit must lie in the first
/// `codes.len()` bytes and every scale bit after them. A body laid out otherwise (a GGUF block,
/// whose scale leads) is refused before anything is read.
pub fn decode_separated_block<'a>(
    registry: &NumericRegistry,
    storage: &'a RegisteredSemanticRef,
    codes: &[u8],
    scale: &[u8],
    output: &'a mut [u32],
    budget: &mut BlockDecodeBudget,
) -> NumericResult<DecodedBlock<'a>> {
    let body = registry.resolve_block_storage(storage)?;
    let code_bits = (codes.len() as u64)
        .checked_mul(8)
        .ok_or(NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
    let total = codes
        .len()
        .checked_add(scale.len())
        .ok_or(NumericError::BlockDecode(BlockDecodeDefect::RangeOverflow))?;
    let (BlockCodes::Integer { bit_positions, .. }, BlockScaleField::LookupF32 {
        index_bit_positions,
        ..
    }) = (body.codes(), body.scale_field())
    else {
        return Err(NumericError::BlockDecode(
            BlockDecodeDefect::UnsupportedReconstruction,
        ));
    };
    if total as u64 != body.block_bytes()
        || bit_positions
            .iter()
            .flatten()
            .any(|bit| u64::from(*bit) >= code_bits)
        || index_bit_positions
            .iter()
            .flatten()
            .any(|bit| u64::from(*bit) < code_bits)
    {
        return Err(NumericError::BlockDecode(
            BlockDecodeDefect::RangeOutOfBounds,
        ));
    }
    let mut block = [0_u8; 512];
    block
        .get_mut(..codes.len())
        .ok_or(NumericError::BlockDecode(BlockDecodeDefect::RangeOutOfBounds))?
        .copy_from_slice(codes);
    block
        .get_mut(codes.len()..total)
        .ok_or(NumericError::BlockDecode(BlockDecodeDefect::RangeOutOfBounds))?
        .copy_from_slice(scale);
    decode_block(
        registry,
        storage,
        BlockInput {
            bytes: block
                .get(..total)
                .ok_or(NumericError::BlockDecode(BlockDecodeDefect::RangeOutOfBounds))?,
            offset: 0,
            order: body.wire_order(),
        },
        output,
        budget,
    )
}
fn mapped_words(bytes: &[u8], positions: &[Vec<u32>], raw: &mut [u16]) -> NumericResult<()> {
    for (destination, row) in raw.iter_mut().zip(positions) {
        *destination = grid_field(bytes, row)
            .map_err(|_| profile(BlockProfileDefect::ReferenceAssociation))?;
    }
    Ok(())
}
fn decoded_integer(raw: u16, bits: u8, transform: IntegerCodeTransform) -> i32 {
    match transform {
        IntegerCodeTransform::UnsignedBias(bias) => i32::from(raw) - i32::from(bias),
        IntegerCodeTransform::TwosComplement => {
            if raw & (1_u16 << (bits - 1)) == 0 {
                i32::from(raw)
            } else {
                i32::from(raw) - (1_i32 << bits)
            }
        }
    }
}
fn expand_parameters(map: &BlockIntegerParameters, raw: &[u16; 32], rows: &mut [i32; 256]) {
    for (index, (value, _)) in raw.iter().copied().zip(map.bit_positions()).enumerate() {
        let value = decoded_integer(value, map.bits(), map.transform());
        for (destination, assignment) in rows.iter_mut().zip(map.output_parameters()) {
            if usize::from(*assignment) == index {
                *destination = value;
            }
        }
    }
}
fn mapped_product(scale: u16, multiplier: i32, code: i32) -> u32 {
    let value = exact_product(scale, multiplier * code);
    if value & 0x7fff_ffff == 0 {
        u32::from((scale & 0x8000 != 0) ^ (multiplier < 0) ^ (code < 0)) << 31
    } else {
        value
    }
}
fn mapped_subtraction(scale: u16, multiplier: i32, code: i32, second: u16, minimum: i32) -> u32 {
    let first = mapped_product(scale, multiplier, code);
    let subtrahend = exact_product(second, minimum);
    let first_infinite = first & 0x7f80_0000 == 0x7f80_0000;
    let second_infinite = subtrahend & 0x7f80_0000 == 0x7f80_0000;
    if (first_infinite && first & 0x007f_ffff != 0)
        || (second_infinite && subtrahend & 0x007f_ffff != 0)
    {
        return 0x7fc0_0000;
    }
    if first_infinite {
        return if second_infinite && (first ^ subtrahend) & 0x8000_0000 == 0 {
            0x7fc0_0000
        } else {
            first
        };
    }
    if second_infinite {
        return subtrahend ^ 0x8000_0000;
    }
    let value = f16_lattice(scale) * i64::from(multiplier) * i64::from(code)
        - f16_lattice(second) * i64::from(minimum);
    if value == 0 {
        return if first & 0x7fff_ffff == 0
            && subtrahend & 0x7fff_ffff == 0
            && first & 0x8000_0000 != 0
            && subtrahend & 0x8000_0000 == 0
        {
            0x8000_0000
        } else {
            0
        };
    }
    pack_lattice(value, -24)
}
fn exact_product(scale: u16, integer: i32) -> u32 {
    let sign = u32::from(((scale >> 15) != 0) ^ (integer < 0)) << 31;
    let exponent = (scale >> 10) & 31;
    let fraction = scale & 1023;
    if exponent == 31 {
        return if fraction != 0 || integer == 0 {
            0x7fc0_0000
        } else {
            sign | 0x7f80_0000
        };
    }
    let (significand, shift) = if exponent == 0 {
        (u32::from(fraction), -24_i32)
    } else {
        (1024 + u32::from(fraction), i32::from(exponent) - 25)
    };
    let product = significand * integer.unsigned_abs();
    if product == 0 {
        return sign;
    }
    let leading = 31 - product.leading_zeros();
    let output_exponent = (127 + leading as i32 + shift) as u32;
    sign | (output_exponent << 23) | ((product - (1_u32 << leading)) << (23 - leading))
}

fn f16_lattice(bits: u16) -> i64 {
    let exponent = (bits >> 10) & 31;
    let fraction = i64::from(bits & 1023);
    let magnitude = if exponent == 0 {
        fraction
    } else {
        (1024 + fraction) << (exponent - 1)
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}
fn exact_affine(scale: u16, integer: i32, addend: u16) -> u32 {
    let scale_exponent = (scale >> 10) & 31;
    let addend_exponent = (addend >> 10) & 31;
    let product_sign = ((scale >> 15) != 0) ^ (integer < 0);
    let addend_sign = (addend >> 15) != 0;
    if (scale_exponent == 31 && (scale & 1023 != 0 || integer == 0))
        || (addend_exponent == 31 && addend & 1023 != 0)
    {
        return 0x7fc0_0000;
    }
    if scale_exponent == 31 {
        return if addend_exponent == 31 && product_sign != addend_sign {
            0x7fc0_0000
        } else {
            (u32::from(product_sign) << 31) | 0x7f80_0000
        };
    }
    if addend_exponent == 31 {
        return (u32::from(addend_sign) << 31) | 0x7f80_0000;
    }
    let product = f16_lattice(scale) * i64::from(integer);
    let value = product + f16_lattice(addend);
    if value == 0 {
        return if product == 0 && addend & 0x7fff == 0 && product_sign && addend_sign {
            0x8000_0000
        } else {
            0
        };
    }
    pack_lattice(value, -24)
}
pub(crate) fn pack_lattice(value: i64, binary_exponent: i32) -> u32 {
    let sign = u32::from(value < 0) << 31;
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return sign;
    }
    let leading = 63 - magnitude.leading_zeros();
    let actual_exponent = i64::from(leading) + i64::from(binary_exponent);
    if actual_exponent < -126 {
        let shift = -149_i64 - i64::from(binary_exponent);
        let fraction = if shift <= 0 {
            magnitude << (-shift as u32)
        } else if shift > 64 {
            0
        } else if shift == 64 {
            u64::from(magnitude > (1_u64 << 63))
        } else {
            let shift = shift as u32;
            let kept = magnitude >> shift;
            let remainder = magnitude & ((1_u64 << shift) - 1);
            let halfway = 1_u64 << (shift - 1);
            kept + u64::from(remainder > halfway || (remainder == halfway && kept & 1 != 0))
        };
        return sign | fraction as u32;
    }
    if actual_exponent > 127 {
        return sign | 0x7f80_0000;
    }
    let mut exponent = (127 + actual_exponent) as u32;
    let significand = if leading <= 23 {
        magnitude << (23 - leading)
    } else {
        let shift = leading - 23;
        let kept = magnitude >> shift;
        let discarded = magnitude & ((1_u64 << shift) - 1);
        let halfway = 1_u64 << (shift - 1);
        kept + u64::from(discarded > halfway || (discarded == halfway && kept & 1 != 0))
    };
    let significand = if significand == 1_u64 << 24 {
        exponent += 1;
        significand >> 1
    } else {
        significand
    };
    if exponent >= 255 {
        return sign | 0x7f80_0000;
    }
    sign | (exponent << 23) | ((significand as u32) & 0x007f_ffff)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("standard identity"))
                .expect("registered entry"),
        )
        .expect("full reference")
    }
    fn budget(blocks: u64, input_bytes: u64, output_elements: u64) -> BlockDecodeBudget {
        BlockDecodeBudget::new(BlockDecodeLimits {
            blocks,
            input_bytes,
            output_elements,
        })
    }
    #[test]
    fn affine_fields_follow_the_registered_big_endian_order_at_a_nonzero_offset() {
        let mut registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "gguf-q4-1");
        let original = registry.resolve_block_storage(&storage).expect("affine");
        let mut draft = original.draft.as_ref().clone();
        draft.wire_order = ScalarByteOrder::Big;
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("big-endian-affine").expect("name"),
            SemanticVersion::new(1),
            block_schema_hash(&draft.reconstruction).expect("schema"),
        );
        let body = BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
            .expect("valid affine block");
        let entry = RegisteredSemantic::new(id, SemanticBody::BlockStorage(body));
        let big = RegisteredSemanticRef::of(&entry).expect("big-endian reference");
        registry.register(entry).expect("register big-endian block");
        let mut bytes = [0x33_u8; 22];
        bytes[1..5].copy_from_slice(&[0x40, 0, 0x3c, 0]);
        let mut output = [0_u32; 32];
        let decoded = decode_block(
            &registry,
            &big,
            BlockInput {
                bytes: &bytes,
                offset: 1,
                order: ScalarByteOrder::Big,
            },
            &mut output,
            &mut budget(1, 20, 32),
        )
        .expect("big-endian scale and addend");
        assert_eq!(decoded.bits(), &[7.0_f32.to_bits(); 32]);
    }
    #[test]
    fn mapped_planes_follow_bit_order_across_byte_and_block_boundaries() {
        let bytes = std::array::from_fn::<_, 512, _>(|i| (i as u8).wrapping_mul(137));
        for bits in 1..=8 {
            let positions: Vec<Vec<u32>> = (0..256)
                .map(|lane| (0..bits).map(|bit| 4095 - 2 * lane - 511 * bit).collect())
                .collect();
            let mut expected = [0_u16; 256];
            for (index, byte) in bytes.iter().enumerate() {
                for (word, row) in expected.iter_mut().zip(&positions) {
                    for (shift, &position) in row.iter().enumerate() {
                        if position as usize / 8 == index {
                            *word |= u16::from((byte >> (position % 8)) & 1) << shift;
                        }
                    }
                }
            }
            let mut actual = [0_u16; 256];
            mapped_words(&bytes, &positions, &mut actual).expect("all locations in bounds");
            assert_eq!(actual, expected);
        }
    }
    fn draft(registry: &NumericRegistry) -> BlockStorageDraft {
        registry
            .resolve_block_storage(&reference(registry, "gguf-q4-0"))
            .expect("q4 body")
            .draft
            .as_ref()
            .clone()
    }
    #[test]
    fn standard_block_requirement_refuses_same_geometry_and_same_id_changed_body() {
        let mut standard = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&standard, "gguf-q8-0");
        let original = standard.resolve_block_storage(&storage).expect("Q8 body");
        let mut changed = original.draft.as_ref().clone();
        let BlockCodes::Integer { transform, .. } = &mut changed.codes else {
            panic!("integer draft")
        };
        *transform = IntegerCodeTransform::UnsignedBias(128);
        let body =
            BlockStorageSemantics::validate(changed, &standard, BlockProfileLimits::default())
                .expect("valid different 32-element 34-byte body");
        assert_eq!((body.block_elements(), body.block_bytes()), (32, 34));
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("foreign-q8-geometry").expect("name"),
            SemanticVersion::new(1),
            block_schema_hash(&BlockReconstruction::ExactF16IntegerProduct).expect("schema"),
        );
        let foreign = RegisteredSemantic::new(id, SemanticBody::BlockStorage(body.clone()));
        let foreign_ref = RegisteredSemanticRef::of(&foreign).expect("actual foreign reference");
        standard
            .register(foreign)
            .expect("valid generic registration");
        assert_eq!(
            standard
                .require_standard_block_storage(&foreign_ref, "gguf-q8-0")
                .err(),
            Some(NumericError::BlockDecode(
                BlockDecodeDefect::InvalidReferenceAssociation
            ))
        );
        let changed =
            RegisteredSemantic::new(storage.id().clone(), SemanticBody::BlockStorage(body));
        let changed_ref = RegisteredSemanticRef::of(&changed).expect("changed full reference");
        let mut isolated = NumericRegistry::new();
        for name in ["fp16", "fp32"] {
            isolated
                .register(
                    standard
                        .resolve(reference(&standard, name).id())
                        .expect("original numeric body")
                        .clone(),
                )
                .expect("register numeric dependency");
        }
        isolated
            .register(changed)
            .expect("genuinely registered changed body");
        assert!(
            matches!(isolated.require_standard_block_storage(&changed_ref, "gguf-q8-0"),
            Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == storage.id())
        );
        assert!(
            matches!(standard.require_standard_block_storage(&changed_ref, "gguf-q8-0"),
            Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == storage.id())
        );
        assert_eq!(
            standard
                .require_standard_block_storage(&storage, "gguf-q8-0")
                .expect("original exact body"),
            standard
                .resolve_block_storage(&storage)
                .expect("resolved body")
        );
    }

    #[test]
    fn schema_and_three_complete_bodies_match_independent_primitives() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        assert_eq!(
            block_schema_hash(&BlockReconstruction::ExactF16IntegerProduct)
                .expect("schema")
                .digest(),
            &[
                138, 25, 127, 54, 244, 44, 138, 204, 104, 32, 138, 40, 44, 77, 252, 39, 143, 218,
                253, 116, 55, 114, 99, 126, 237, 80, 174, 236, 191, 63, 142, 50
            ]
        );
        {
            let storage = reference(&registry, "gguf-q4-0");
            let block = registry
                .resolve_block_storage(&storage)
                .expect("typed block");
            let mut writer = CanonicalWriter::new();
            writer.tag(4);
            block.encode(&mut writer);
            assert_eq!(
                writer.body(),
                include_bytes!("../tests/fixtures/registered-block/gguf-q4-0-body.bin")
            );
            assert_eq!(
                storage.body_hash().digest(),
                &[
                    196, 175, 32, 0, 197, 158, 47, 88, 76, 140, 109, 118, 171, 63, 99, 244, 66, 73,
                    122, 85, 83, 96, 70, 223, 190, 85, 185, 120, 71, 70, 103, 233
                ]
            );
            assert!(matches!(
                registry.resolve_format(storage.id()),
                Err(NumericError::SemanticKindMismatch {
                    expected: SemanticKind::NumericFormat,
                    found: SemanticKind::BlockStorage,
                    ..
                })
            ));
        }
        {
            let storage = reference(&registry, "gguf-q5-0");
            let block = registry
                .resolve_block_storage(&storage)
                .expect("typed block");
            let mut writer = CanonicalWriter::new();
            writer.tag(4);
            block.encode(&mut writer);
            assert_eq!(
                writer.body(),
                include_bytes!("../tests/fixtures/registered-block/gguf-q5-0-body.bin")
            );
            assert_eq!(
                storage.body_hash().digest(),
                &[
                    77, 200, 44, 244, 100, 73, 189, 178, 217, 248, 26, 219, 232, 85, 153, 216, 134,
                    237, 43, 248, 101, 247, 195, 180, 148, 17, 159, 137, 251, 177, 195, 176
                ]
            );
            assert!(matches!(
                registry.resolve_format(storage.id()),
                Err(NumericError::SemanticKindMismatch {
                    expected: SemanticKind::NumericFormat,
                    found: SemanticKind::BlockStorage,
                    ..
                })
            ));
        }
        {
            let storage = reference(&registry, "gguf-q8-0");
            let block = registry
                .resolve_block_storage(&storage)
                .expect("typed block");
            let mut writer = CanonicalWriter::new();
            writer.tag(4);
            block.encode(&mut writer);
            assert_eq!(
                writer.body(),
                include_bytes!("../tests/fixtures/registered-block/gguf-q8-0-body.bin")
            );
            assert_eq!(
                storage.body_hash().digest(),
                &[
                    197, 80, 246, 171, 124, 36, 68, 50, 255, 28, 129, 218, 31, 27, 163, 117, 191,
                    93, 248, 207, 70, 59, 254, 85, 182, 94, 245, 32, 160, 226, 124, 144
                ]
            );
            assert!(matches!(
                registry.resolve_format(storage.id()),
                Err(NumericError::SemanticKindMismatch {
                    expected: SemanticKind::NumericFormat,
                    found: SemanticKind::BlockStorage,
                    ..
                })
            ));
        }
    }
    #[test]
    fn finite_lanes_high_planes_and_signed_extrema_match_independent_bits() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let mut usage = budget(3, 74, 96);
        {
            let storage = reference(&registry, "gguf-q4-0");
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/finite-0.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("finite block");
            assert_eq!(
                result.bits(),
                &[
                    0xc1800000_u32,
                    0xc1600000_u32,
                    0xc1400000_u32,
                    0xc1200000_u32,
                    0xc1000000_u32,
                    0xc0c00000_u32,
                    0xc0800000_u32,
                    0xc0000000_u32,
                    0x00000000_u32,
                    0x40000000_u32,
                    0x40800000_u32,
                    0x40c00000_u32,
                    0x41000000_u32,
                    0x41200000_u32,
                    0x41400000_u32,
                    0x41600000_u32,
                    0x41600000_u32,
                    0x41400000_u32,
                    0x41200000_u32,
                    0x41000000_u32,
                    0x40c00000_u32,
                    0x40800000_u32,
                    0x40000000_u32,
                    0x00000000_u32,
                    0xc0000000_u32,
                    0xc0800000_u32,
                    0xc0c00000_u32,
                    0xc1000000_u32,
                    0xc1200000_u32,
                    0xc1400000_u32,
                    0xc1600000_u32,
                    0xc1800000_u32
                ]
            );
            assert_eq!(result.storage(), &storage);
        }
        {
            let storage = reference(&registry, "gguf-q5-0");
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/finite-1.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("finite block");
            assert_eq!(
                result.bits(),
                &[
                    0xc1000000_u32,
                    0xc0f00000_u32,
                    0xc0e00000_u32,
                    0xc0d00000_u32,
                    0xc0c00000_u32,
                    0xc0b00000_u32,
                    0xc0a00000_u32,
                    0xc0900000_u32,
                    0xc0800000_u32,
                    0xc0600000_u32,
                    0xc0400000_u32,
                    0xc0200000_u32,
                    0xc0000000_u32,
                    0xbfc00000_u32,
                    0xbf800000_u32,
                    0xbf000000_u32,
                    0x00000000_u32,
                    0x3f000000_u32,
                    0x3f800000_u32,
                    0x3fc00000_u32,
                    0x40000000_u32,
                    0x40200000_u32,
                    0x40400000_u32,
                    0x40600000_u32,
                    0x40800000_u32,
                    0x40900000_u32,
                    0x40a00000_u32,
                    0x40b00000_u32,
                    0x40c00000_u32,
                    0x40d00000_u32,
                    0x40e00000_u32,
                    0x40f00000_u32
                ]
            );
            assert_eq!(result.storage(), &storage);
        }
        {
            let storage = reference(&registry, "gguf-q8-0");
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/finite-2.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("finite block");
            assert_eq!(
                result.bits(),
                &[
                    0xc3800000_u32,
                    0xc0000000_u32,
                    0x00000000_u32,
                    0x40000000_u32,
                    0x437e0000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32
                ]
            );
            assert_eq!(result.storage(), &storage);
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (3, 74, 96)
        );
    }
    #[test]
    fn zero_subnormal_infinity_and_nan_follow_declared_portable_policy() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "gguf-q4-0");
        let mut usage = budget(13, 234, 416);
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-0.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("positive-zero");
            assert_eq!(
                result.bits(),
                &[
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-1.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("negative-zero");
            assert_eq!(
                result.bits(),
                &[
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-2.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("positive-min-subnormal");
            assert_eq!(
                result.bits(),
                &[
                    0xb5000000_u32,
                    0xb4e00000_u32,
                    0xb3800000_u32,
                    0x00000000_u32,
                    0x33800000_u32,
                    0x34e00000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x34e00000_u32,
                    0x33800000_u32,
                    0x00000000_u32,
                    0xb3800000_u32,
                    0xb4e00000_u32,
                    0xb5000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-3.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("negative-min-subnormal");
            assert_eq!(
                result.bits(),
                &[
                    0x35000000_u32,
                    0x34e00000_u32,
                    0x33800000_u32,
                    0x80000000_u32,
                    0xb3800000_u32,
                    0xb4e00000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0xb4e00000_u32,
                    0xb3800000_u32,
                    0x80000000_u32,
                    0x33800000_u32,
                    0x34e00000_u32,
                    0x35000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-4.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("max-subnormal");
            assert_eq!(
                result.bits(),
                &[
                    0xb9ffc000_u32,
                    0xb9dfc800_u32,
                    0xb87fc000_u32,
                    0x00000000_u32,
                    0x387fc000_u32,
                    0x39dfc800_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x39dfc800_u32,
                    0x387fc000_u32,
                    0x00000000_u32,
                    0xb87fc000_u32,
                    0xb9dfc800_u32,
                    0xb9ffc000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-5.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("min-normal");
            assert_eq!(
                result.bits(),
                &[
                    0xba000000_u32,
                    0xb9e00000_u32,
                    0xb8800000_u32,
                    0x00000000_u32,
                    0x38800000_u32,
                    0x39e00000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x39e00000_u32,
                    0x38800000_u32,
                    0x00000000_u32,
                    0xb8800000_u32,
                    0xb9e00000_u32,
                    0xba000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-6.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("positive-max-finite");
            assert_eq!(
                result.bits(),
                &[
                    0xc8ffe000_u32,
                    0xc8dfe400_u32,
                    0xc77fe000_u32,
                    0x00000000_u32,
                    0x477fe000_u32,
                    0x48dfe400_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x48dfe400_u32,
                    0x477fe000_u32,
                    0x00000000_u32,
                    0xc77fe000_u32,
                    0xc8dfe400_u32,
                    0xc8ffe000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-7.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("negative-two");
            assert_eq!(
                result.bits(),
                &[
                    0x41800000_u32,
                    0x41600000_u32,
                    0x40000000_u32,
                    0x80000000_u32,
                    0xc0000000_u32,
                    0xc1600000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0xc1600000_u32,
                    0xc0000000_u32,
                    0x80000000_u32,
                    0x40000000_u32,
                    0x41600000_u32,
                    0x41800000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32,
                    0x80000000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-8.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("positive-infinity");
            assert_eq!(
                result.bits(),
                &[
                    0xff800000_u32,
                    0xff800000_u32,
                    0xff800000_u32,
                    0x7fc00000_u32,
                    0x7f800000_u32,
                    0x7f800000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7f800000_u32,
                    0x7f800000_u32,
                    0x7fc00000_u32,
                    0xff800000_u32,
                    0xff800000_u32,
                    0xff800000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-9.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("negative-infinity");
            assert_eq!(
                result.bits(),
                &[
                    0x7f800000_u32,
                    0x7f800000_u32,
                    0x7f800000_u32,
                    0x7fc00000_u32,
                    0xff800000_u32,
                    0xff800000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0xff800000_u32,
                    0xff800000_u32,
                    0x7fc00000_u32,
                    0x7f800000_u32,
                    0x7f800000_u32,
                    0x7f800000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-10.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("quiet-payload-nan");
            assert_eq!(
                result.bits(),
                &[
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-11.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("signaling-payload-nan");
            assert_eq!(
                result.bits(),
                &[
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32
                ]
            );
        }
        {
            let mut output = [0xdead_beef; 32];
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block/special-12.bin"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("negative-payload-nan");
            assert_eq!(
                result.bits(),
                &[
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32,
                    0x7fc00000_u32
                ]
            );
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (13, 234, 416)
        );
    }
    #[test]
    fn contained_scale_map_shape_and_zero_profile_caps_refuse_exactly() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        struct MutationCase {
            mutate: fn(&mut BlockStorageDraft),
            expected: BlockProfileDefect,
        }
        let cases: [MutationCase; 14] = [
            MutationCase {
                mutate: |d| d.block_elements = 0,
                expected: BlockProfileDefect::ZeroElements,
            },
            MutationCase {
                mutate: |d| d.block_elements = 257,
                expected: BlockProfileDefect::ElementLimit,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { bits, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    *bits = 0;
                },
                expected: BlockProfileDefect::InvalidCodeWidth,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { bits, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    *bits = 9;
                },
                expected: BlockProfileDefect::InvalidCodeWidth,
            },
            MutationCase {
                mutate: |d| d.block_bytes = 1,
                expected: BlockProfileDefect::BlockByteRange,
            },
            MutationCase {
                mutate: |d| d.block_bytes = 513,
                expected: BlockProfileDefect::BlockByteRange,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { bit_positions, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    *bit_positions
                        .first_mut()
                        .expect("row")
                        .first_mut()
                        .expect("bit") = 144
                },
                expected: BlockProfileDefect::BitPositionOutOfBounds,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { transform, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    *transform = IntegerCodeTransform::UnsignedBias(16);
                },
                expected: BlockProfileDefect::InvalidIntegerBias,
            },
            MutationCase {
                mutate: |d| {
                    d.roles = NumericRoleSet::new(&[NumericRole::Storage, NumericRole::Compute])
                        .expect("roles")
                },
                expected: BlockProfileDefect::RoleMismatch,
            },
            MutationCase {
                mutate: |d| d.scale_field = BlockScaleField::ContiguousF16 { offset: u64::MAX },
                expected: BlockProfileDefect::ScaleRangeOverflow,
            },
            MutationCase {
                mutate: |d| d.scale_field = BlockScaleField::ContiguousF16 { offset: 17 },
                expected: BlockProfileDefect::ScaleRangeOutOfBounds,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { bit_positions, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    bit_positions.pop();
                },
                expected: BlockProfileDefect::MapShapeMismatch,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { bit_positions, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    *bit_positions
                        .first_mut()
                        .expect("row")
                        .first_mut()
                        .expect("bit") = 0;
                },
                expected: BlockProfileDefect::ScaleCodeOverlap,
            },
            MutationCase {
                mutate: |d| {
                    let BlockCodes::Integer { bit_positions, .. } = &mut d.codes else {
                        panic!("integer draft")
                    };
                    *bit_positions
                        .first_mut()
                        .expect("row")
                        .get_mut(1)
                        .expect("bit") = 16;
                },
                expected: BlockProfileDefect::DuplicateBitPosition,
            },
        ];
        for MutationCase {
            mutate: change,
            expected,
        } in cases
        {
            let mut value = draft(&registry);
            change(&mut value);
            assert_eq!(
                BlockStorageSemantics::validate(value, &registry, BlockProfileLimits::default())
                    .err(),
                Some(NumericError::BlockProfile(expected))
            );
        }
        for (limits, expected) in [
            (
                BlockProfileLimits {
                    elements: 0,
                    bytes: 512,
                    code_bit_positions: 2048,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ElementLimit,
            ),
            (
                BlockProfileLimits {
                    elements: 256,
                    bytes: 0,
                    code_bit_positions: 2048,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::BlockByteLimit,
            ),
            (
                BlockProfileLimits {
                    elements: 256,
                    bytes: 512,
                    code_bit_positions: 0,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::CodeBitPositionLimit,
            ),
            (
                BlockProfileLimits {
                    elements: 32,
                    bytes: 18,
                    code_bit_positions: 127,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::CodeBitPositionLimit,
            ),
        ] {
            assert_eq!(
                BlockStorageSemantics::validate(draft(&registry), &registry, limits).err(),
                Some(NumericError::BlockProfile(expected))
            );
        }
        assert!(
            BlockStorageSemantics::validate(
                draft(&registry),
                &registry,
                BlockProfileLimits {
                    elements: 32,
                    bytes: 18,
                    code_bit_positions: 128,
                    ..BlockProfileLimits::default()
                }
            )
            .is_ok()
        );
        let mut contained = draft(&registry);
        contained.scale_field = BlockScaleField::ContiguousF16 { offset: 16 };
        let BlockCodes::Integer { bit_positions, .. } = &mut contained.codes else {
            panic!("integer draft")
        };
        for position in bit_positions.iter_mut().flatten() {
            *position -= 16;
        }
        assert!(
            BlockStorageSemantics::validate(contained, &registry, BlockProfileLimits::default())
                .is_ok()
        );
    }
    #[test]
    fn generic_eight_bit_unsigned_bias_reaches_both_255_extrema() {
        let mut registry = NumericRegistry::with_standard_formats().expect("standard registry");
        for (name, bias, byte, expected) in [
            ("positive-255", 0_u16, 255_u8, 0x4b7e_e020_u32),
            ("negative-255", 255, 0, 0xcb7e_e020),
        ] {
            let mut value = draft(&registry);
            value.block_elements = 1;
            value.block_bytes = 3;
            value.codes = BlockCodes::Integer {
                bits: 8,
                transform: IntegerCodeTransform::UnsignedBias(bias),
                bit_positions: vec![(16..24).collect()],
            };
            let body =
                BlockStorageSemantics::validate(value, &registry, BlockProfileLimits::default())
                    .expect("generic body");
            let id = RegisteredSemanticId::new(
                SemanticNamespace::new("test").expect("namespace"),
                SemanticName::new(name).expect("name"),
                SemanticVersion::new(1),
                block_schema_hash(&BlockReconstruction::ExactF16IntegerProduct).expect("schema"),
            );
            let entry = RegisteredSemantic::new(id, SemanticBody::BlockStorage(body));
            let storage = RegisteredSemanticRef::of(&entry).expect("generic full reference");
            assert!(registry.register(entry.clone()).expect("register"));
            assert!(
                !registry
                    .register(entry)
                    .expect("same full entry idempotent")
            );
            let mut changed = registry
                .resolve_block_storage(&storage)
                .expect("registered generic body")
                .draft
                .as_ref()
                .clone();
            let BlockCodes::Integer { transform, .. } = &mut changed.codes else {
                panic!("integer draft")
            };
            *transform = IntegerCodeTransform::UnsignedBias(if bias == 0 { 1 } else { 254 });
            let changed =
                BlockStorageSemantics::validate(changed, &registry, BlockProfileLimits::default())
                    .expect("different valid body");
            let changed_entry =
                RegisteredSemantic::new(storage.id().clone(), SemanticBody::BlockStorage(changed));
            let changed_reference =
                RegisteredSemanticRef::of(&changed_entry).expect("different full reference");
            assert!(
                matches!(registry.register(changed_entry), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == storage.id())
            );
            assert!(
                matches!(registry.resolve_ref(&changed_reference), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == storage.id())
            );
            let input = [0xff, 0x7b, byte];
            let mut output = [0xdead_beef];
            let mut usage = budget(1, 3, 1);
            let result = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &input,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("generic exact product");
            assert_eq!(result.bits(), &[expected]);
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (1, 3, 1)
            );
        }
    }
    #[test]
    fn nested_same_id_descriptor_with_changed_roles_is_not_an_original_body() {
        let standard = NumericRegistry::with_standard_formats().expect("standard registry");
        let original_scale = reference(&standard, "fp16");
        let original = standard
            .resolve_format(original_scale.id())
            .expect("scale descriptor");
        let changed = RegisteredSemantic::new(
            original_scale.id().clone(),
            SemanticBody::NumericFormat(NumericFormat::new(
                original.descriptor().clone(),
                NumericRoleSet::new(&[NumericRole::Storage]).expect("changed roles"),
            )),
        );
        let changed_reference =
            RegisteredSemanticRef::of(&changed).expect("actual changed full reference");
        assert_ne!(changed_reference.body_hash(), original_scale.body_hash());
        let mut registry = NumericRegistry::new();
        registry.register(changed).expect("isolated actual entry");
        let out = reference(&standard, "fp32");
        registry
            .register(standard.resolve(out.id()).expect("output entry").clone())
            .expect("actual output");
        let mut value = draft(&standard);
        value.scale = changed_reference;
        assert_eq!(
            BlockStorageSemantics::validate(value, &registry, BlockProfileLimits::default()).err(),
            Some(NumericError::BlockProfile(
                BlockProfileDefect::ReferenceAssociation
            ))
        );
        let mut value = draft(&standard);
        value.scale = reference(&standard, "gguf-q4-0");
        assert!(matches!(
            BlockStorageSemantics::validate(value, &standard, BlockProfileLimits::default()),
            Err(NumericError::SemanticKindMismatch {
                expected: SemanticKind::NumericFormat,
                found: SemanticKind::BlockStorage,
                ..
            })
        ));
    }
    #[test]
    fn shared_decode_limits_ranges_and_counter_overflow_keep_outputs_atomic() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "gguf-q4-0");
        let bytes = include_bytes!("../tests/fixtures/registered-block/finite-0.bin");
        for (mut usage, expected) in [
            (budget(0, 18, 32), BlockDecodeDefect::BlockLimit),
            (budget(1, 0, 32), BlockDecodeDefect::InputByteLimit),
            (budget(1, 18, 0), BlockDecodeDefect::OutputElementLimit),
            (budget(1, 17, 32), BlockDecodeDefect::InputByteLimit),
            (budget(1, 18, 31), BlockDecodeDefect::OutputElementLimit),
        ] {
            let mut output = [0xdead_beef; 32];
            let before = usage;
            assert_eq!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little
                    },
                    &mut output,
                    &mut usage
                )
                .err(),
                Some(NumericError::BlockDecode(expected))
            );
            assert_eq!(usage, before);
            assert_eq!(output, [0xdead_beef; 32]);
        }
        let mut usage = budget(2, 36, 64);
        let mut output = [0xdead_beef; 32];
        for (span, offset, order, expected) in [
            (
                &[][..],
                0,
                ScalarByteOrder::Little,
                BlockDecodeDefect::RangeOutOfBounds,
            ),
            (
                bytes.get(..17).expect("truncated literal"),
                0,
                ScalarByteOrder::Little,
                BlockDecodeDefect::RangeOutOfBounds,
            ),
            (
                &bytes[..],
                u64::MAX,
                ScalarByteOrder::Little,
                BlockDecodeDefect::RangeOverflow,
            ),
            (
                &bytes[..],
                0,
                ScalarByteOrder::Big,
                BlockDecodeDefect::OrderMismatch,
            ),
        ] {
            assert_eq!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: span,
                        offset,
                        order
                    },
                    &mut output,
                    &mut usage
                )
                .err(),
                Some(NumericError::BlockDecode(expected))
            );
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (0, 0, 0)
            );
            assert_eq!(output, [0xdead_beef; 32]);
        }
        let mut short = [0xdead_beef; 31];
        assert_eq!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut short,
                &mut usage
            )
            .err(),
            Some(NumericError::BlockDecode(
                BlockDecodeDefect::OutputLengthMismatch
            ))
        );
        assert_eq!(short, [0xdead_beef; 31]);
        for _ in 0..2 {
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("same span charged again");
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (2, 36, 64)
        );
        let before = output;
        assert_eq!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut usage
            )
            .err(),
            Some(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        );
        assert_eq!(output, before);
        for overflow in 0..3 {
            let mut usage = budget(u64::MAX, u64::MAX, u64::MAX);
            match overflow {
                0 => usage.blocks = u64::MAX,
                1 => usage.input_bytes = u64::MAX,
                _ => usage.output_elements = u64::MAX,
            }
            let before = usage;
            let mut output = [0xdead_beef; 32];
            assert_eq!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little
                    },
                    &mut output,
                    &mut usage
                )
                .err(),
                Some(NumericError::BlockDecode(
                    BlockDecodeDefect::CounterOverflow
                ))
            );
            assert_eq!(usage, before);
            assert_eq!(output, [0xdead_beef; 32]);
        }
    }
    #[test]
    fn missing_wrong_output_and_cross_registry_nested_bodies_refuse_exactly() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let original = draft(&registry);
        let scale_id = original.scale.id().clone();
        let empty = NumericRegistry::new();
        assert!(
            matches!(BlockStorageSemantics::validate(original.clone(), &empty, BlockProfileLimits::default()), Err(NumericError::UnknownSemantic { id }) if id.as_ref() == &scale_id)
        );
        let mut wrong = original.clone();
        wrong.output = wrong.scale.clone();
        assert_eq!(
            BlockStorageSemantics::validate(wrong, &registry, BlockProfileLimits::default()).err(),
            Some(NumericError::BlockProfile(
                BlockProfileDefect::ReferenceAssociation
            ))
        );
        let mut changed = NumericRegistry::new();
        changed
            .register(RegisteredSemantic::new(
                scale_id.clone(),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(crate::registry::ieee_float_draft(
                        16, 5, 10,
                    ))
                    .expect("original descriptor"),
                    NumericRoleSet::new(&[NumericRole::Storage]).expect("changed roles"),
                )),
            ))
            .expect("isolated changed body");
        let fp32 = registry
            .resolve(original.output.id())
            .expect("original output body")
            .clone();
        changed.register(fp32).expect("same output body");
        assert!(
            matches!(BlockStorageSemantics::validate(original, &changed, BlockProfileLimits::default()), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == &scale_id)
        );
        let block = registry
            .resolve(&standard_alias(&registry, "gguf-q4-0").expect("original block ID"))
            .expect("original block")
            .clone();
        assert!(
            matches!(changed.register(block), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == &scale_id)
        );
    }

    #[test]
    fn independent_affine_bits_cover_signed_ties_sticky_and_specials() {
        let cases = [
            (0x3e00, 0, 0xb800, 0xbf000000),
            (0x3e00, 1, 0xb800, 0x3f800000),
            (0x3e00, 2, 0xb800, 0x40200000),
            (0x3e00, 15, 0xb800, 0x41b00000),
            (0x3e00, 31, 0xb800, 0x42380000),
            (0x3c00, 1, 0x0001, 0x3f800000),
            (0x3c00, 1, 0x0003, 0x3f800002),
            (0x3c00, 1, 0xbc00, 0x00000000),
            (0x8000, 1, 0x8000, 0x80000000),
            (0x0001, 0, 0x8001, 0xb3800000),
            (0x0001, 1, 0x8001, 0x00000000),
            (0x0001, 2, 0x8001, 0x33800000),
            (0x0001, 31, 0x8001, 0x35f00000),
            (0x7c00, 0, 0x3c00, 0x7fc00000),
            (0x7c00, 1, 0x3c00, 0x7f800000),
            (0x7c00, 1, 0xfc00, 0x7fc00000),
            (0x7e01, 1, 0x0000, 0x7fc00000),
            (0x7bff, 255, 0x7bff, 0x4b7fe000),
            (0x3e00, -128, 0xb800, 0xc3408000),
            (0x3e00, -1, 0xb800, 0xc0000000),
            (0x3e00, 0, 0xb800, 0xbf000000),
            (0x3e00, 127, 0xb800, 0x433e0000),
            (0xbe00, -128, 0x3800, 0x43408000),
            (0xbe00, -1, 0x3800, 0x40000000),
            (0xbe00, 0, 0x3800, 0x3f000000),
            (0xbe00, 127, 0x3800, 0xc33e0000),
            (0x3c00, 1, 0x7e01, 0x7fc00000),
            (0x8000, 1, 0x0000, 0x00000000),
            (0x0000, 1, 0x8000, 0x00000000),
            (0x3c00, 3, 0x0001, 0x40400000),
            (0x3c00, 3, 0x0003, 0x40400001),
        ];
        for (scale, code, addend, expected) in cases {
            assert_eq!(
                exact_affine(scale, code, addend),
                expected,
                "scale={scale:04x}, code={code}, addend={addend:04x}"
            );
        }
    }
    #[test]
    fn affine_schema_and_full_bodies_match_independent_preimages() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        for (name, expected) in [
            (
                "gguf-q4-1",
                include_bytes!("../tests/fixtures/registered-block-affine/q4-1-body.preimage")
                    .as_slice(),
            ),
            (
                "gguf-q5-1",
                include_bytes!("../tests/fixtures/registered-block-affine/q5-1-body.preimage")
                    .as_slice(),
            ),
        ] {
            let entry = registry
                .resolve(&standard_alias(&registry, name).expect("affine ID"))
                .expect("affine entry");
            let body = registry
                .resolve_block_storage(&RegisteredSemanticRef::of(entry).expect("ref"))
                .expect("actual affine body");
            assert_eq!(
                block_schema_hash(body.reconstruction())
                    .expect("schema")
                    .digest(),
                &[
                    0x7d, 0x46, 0x56, 0xb0, 0xf4, 0xf0, 0x81, 0x4e, 0x25, 0xaa, 0xf7, 0x54, 0x03,
                    0xd7, 0xac, 0xc7, 0x12, 0xe6, 0x64, 0x2a, 0xd0, 0x6f, 0x99, 0x20, 0xe4, 0x51,
                    0x72, 0x31, 0xd6, 0x84, 0x3d, 0x30
                ]
            );
            let mut writer = CanonicalWriter::new();
            writer.tag(4);
            body.encode(&mut writer);
            assert_eq!(writer.body(), expected);
        }
    }

    #[test]
    fn affine_containment_overlap_and_wrong_schema_refuse_exactly() {
        let mut registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let reference = reference(&registry, "gguf-q4-1");
        let original = registry
            .resolve_block_storage(&reference)
            .expect("affine body")
            .draft
            .as_ref()
            .clone();
        for (offset, expected) in [
            (u64::MAX, BlockProfileDefect::AddendRangeOverflow),
            (19, BlockProfileDefect::AddendRangeOutOfBounds),
            (0, BlockProfileDefect::ScaleAddendOverlap),
            (4, BlockProfileDefect::AddendCodeOverlap),
        ] {
            let mut draft = original.clone();
            if let BlockReconstruction::ExactF16IntegerProductPlusF16 { offset: target, .. } =
                &mut draft.reconstruction
            {
                *target = offset;
            }
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default()),
                Err(NumericError::BlockProfile(expected))
            );
        }
        let body =
            BlockStorageSemantics::validate(original, &registry, BlockProfileLimits::default())
                .expect("valid affine body");
        let bad_id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("wrong-affine-schema").expect("name"),
            SemanticVersion::new(1),
            block_schema_hash(&BlockReconstruction::ExactF16IntegerProduct).expect("old schema"),
        );
        let bad_ref = RegisteredSemanticRef::of(&RegisteredSemantic::new(
            bad_id.clone(),
            SemanticBody::BlockStorage(body.clone()),
        ))
        .expect("declared invalid schema reference");
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                bad_id.clone(),
                SemanticBody::BlockStorage(body.clone())
            )),
            Err(NumericError::SemanticHashConflict {
                id: Box::new(bad_id.clone()),
                registered: Box::new(
                    block_schema_hash(body.reconstruction()).expect("actual affine schema")
                )
            })
        );
        assert_eq!(
            registry.resolve_ref(&bad_ref),
            Err(NumericError::UnknownSemantic {
                id: Box::new(bad_id)
            })
        );
    }

    #[test]
    fn affine_addend_full_references_and_reverse_schema_refuse_exactly() {
        let mut registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let affine = reference(&registry, "gguf-q4-1");
        let original = registry
            .resolve_block_storage(&affine)
            .expect("affine body")
            .draft
            .as_ref()
            .clone();
        let fp16 = reference(&registry, "fp16");
        let format = registry
            .resolve_format(fp16.id())
            .expect("actual fp16 body")
            .clone();
        let changed = RegisteredSemanticRef::of(&RegisteredSemantic::new(
            fp16.id().clone(),
            SemanticBody::NumericFormat(NumericFormat::new(
                format.descriptor().clone(),
                NumericRoleSet::new(&[NumericRole::Storage]).expect("changed roles"),
            )),
        ))
        .expect("same ID different complete role body");
        let missing_id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("missing-affine-addend").expect("name"),
            SemanticVersion::new(1),
            fp16.id().schema_hash().clone(),
        );
        let missing = RegisteredSemanticRef::of(&RegisteredSemantic::new(
            missing_id.clone(),
            SemanticBody::NumericFormat(format),
        ))
        .expect("actual unregistered declaration");
        let block_ref = reference(&registry, "gguf-q4-0");
        struct AddendCase {
            reference: RegisteredSemanticRef,
            expected: NumericError,
        }
        for case in [
            AddendCase {
                reference: missing,
                expected: NumericError::UnknownSemantic {
                    id: Box::new(missing_id),
                },
            },
            AddendCase {
                reference: changed,
                expected: NumericError::SemanticBodyConflict {
                    id: Box::new(fp16.id().clone()),
                },
            },
            AddendCase {
                reference: block_ref.clone(),
                expected: NumericError::SemanticKindMismatch {
                    id: Box::new(block_ref.id().clone()),
                    expected: SemanticKind::NumericFormat,
                    found: SemanticKind::BlockStorage,
                },
            },
            AddendCase {
                reference: reference(&registry, "fp32"),
                expected: profile(BlockProfileDefect::ReferenceAssociation),
            },
        ] {
            let mut draft = original.clone();
            if let BlockReconstruction::ExactF16IntegerProductPlusF16 { addend, .. } =
                &mut draft.reconstruction
            {
                *addend = case.reference;
            }
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default()),
                Err(case.expected)
            );
        }
        let product = registry
            .resolve_block_storage(&block_ref)
            .expect("product body")
            .clone();
        let expected = block_schema_hash(product.reconstruction()).expect("old product schema");
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("wrong-product-schema").expect("name"),
            SemanticVersion::new(1),
            block_schema_hash(&original.reconstruction).expect("affine schema"),
        );
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                id.clone(),
                SemanticBody::BlockStorage(product)
            )),
            Err(NumericError::SemanticHashConflict {
                id: Box::new(id.clone()),
                registered: Box::new(expected)
            })
        );
        assert_eq!(
            registry.resolve(&id),
            Err(NumericError::UnknownSemantic { id: Box::new(id) })
        );
    }
    #[test]
    fn mixed_product_and_affine_reads_share_exhaustion_and_atomic_refusal() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let product = reference(&registry, "gguf-q8-0");
        let affine = reference(&registry, "gguf-q4-1");
        let mut budget = budget(2, 54, 64);
        let mut first = [0xdead_beef; 32];
        decode_block(
            &registry,
            &product,
            BlockInput {
                bytes: include_bytes!("../tests/fixtures/registered-block/finite-2.bin"),
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut first,
            &mut budget,
        )
        .expect("product read");
        let mut second = [0xdead_beef; 32];
        decode_block(
            &registry,
            &affine,
            BlockInput {
                bytes: include_bytes!(
                    "../../model-runtime/tests/fixtures/registered-block-affine/q4-1.gguf"
                ),
                offset: 64,
                order: ScalarByteOrder::Little,
            },
            &mut second,
            &mut budget,
        )
        .expect("affine read");
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 54, 64)
        );
        let mut sentinel = [0xdead_beef; 32];
        assert!(matches!(
            decode_block(
                &registry,
                &affine,
                BlockInput {
                    bytes: include_bytes!(
                        "../../model-runtime/tests/fixtures/registered-block-affine/q4-1.gguf"
                    ),
                    offset: 64,
                    order: ScalarByteOrder::Little
                },
                &mut sentinel,
                &mut budget
            ),
            Err(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        ));
        assert_eq!(sentinel, [0xdead_beef; 32]);
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 54, 64)
        );
    }
    #[test]
    fn mapped_bodies_and_all_literal_outputs_match_independent_facts() {
        struct MappedCase {
            name: &'static str,
            block: &'static [u8],
            expected: &'static [u8],
            body: &'static [u8],
            body_hash: [u8; 32],
        }
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let mut usage = budget(3, 530, 768);
        for case in [
            MappedCase {
                name: "gguf-q4-k",
                block: include_bytes!("../tests/fixtures/registered-block-mapped/q4-k.block"),
                expected: include_bytes!(
                    "../tests/fixtures/registered-block-mapped/q4-k.expected-f32le"
                ),
                body: include_bytes!(
                    "../tests/fixtures/registered-block-mapped/q4-k.body.preimage"
                ),
                body_hash: [
                    0xb6, 0x64, 0x0b, 0x4a, 0xd3, 0xbf, 0xee, 0xb3, 0x2e, 0x38, 0xc0, 0xc6, 0x09,
                    0x40, 0xab, 0xcc, 0x1b, 0x0d, 0x77, 0x36, 0xb5, 0xa3, 0x7f, 0xef, 0xe2, 0xd4,
                    0x70, 0x77, 0x68, 0x86, 0xa9, 0xf2,
                ],
            },
            MappedCase {
                name: "gguf-q5-k",
                block: include_bytes!("../tests/fixtures/registered-block-mapped/q5-k.block"),
                expected: include_bytes!(
                    "../tests/fixtures/registered-block-mapped/q5-k.expected-f32le"
                ),
                body: include_bytes!(
                    "../tests/fixtures/registered-block-mapped/q5-k.body.preimage"
                ),
                body_hash: [
                    0x2c, 0xc0, 0x7d, 0xcc, 0x98, 0xc0, 0x6f, 0xe7, 0x0c, 0x9e, 0x59, 0x93, 0xf1,
                    0x87, 0x3a, 0x3e, 0xe9, 0x5b, 0xc3, 0x58, 0xa1, 0xb0, 0x87, 0x5a, 0xc4, 0x2f,
                    0xf9, 0x89, 0x8b, 0x9e, 0xc8, 0xfb,
                ],
            },
            MappedCase {
                name: "gguf-q6-k",
                block: include_bytes!("../tests/fixtures/registered-block-mapped/q6-k.block"),
                expected: include_bytes!(
                    "../tests/fixtures/registered-block-mapped/q6-k.expected-f32le"
                ),
                body: include_bytes!(
                    "../tests/fixtures/registered-block-mapped/q6-k.body.preimage"
                ),
                body_hash: [
                    0x18, 0x83, 0xb8, 0x3d, 0x07, 0x38, 0x3b, 0x2d, 0x1d, 0x23, 0xb9, 0x54, 0x3f,
                    0xd1, 0xae, 0x3b, 0x38, 0x62, 0x9e, 0x82, 0x0c, 0xe2, 0xe0, 0xd8, 0xa7, 0xb5,
                    0x31, 0x48, 0xf6, 0x03, 0x50, 0x73,
                ],
            },
        ] {
            let storage = reference(&registry, case.name);
            let entry = registry.resolve(storage.id()).expect("mapped entry");
            assert_eq!(
                entry.body_hash().expect("full body hash").digest(),
                &case.body_hash
            );
            let body = registry
                .resolve_block_storage(&storage)
                .expect("mapped body");
            let mut writer = CanonicalWriter::new();
            writer.tag(4);
            body.encode(&mut writer);
            assert_eq!(writer.body(), case.body);
            let mut output = [0xdead_beef; 256];
            let decoded = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: case.block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("mapped literal");
            let expected: Vec<u32> = case
                .expected
                .as_chunks::<4>().0.iter()
                .map(|bytes| u32::from_le_bytes(*bytes))
                .collect();
            assert_eq!(decoded.bits(), expected);
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (3, 530, 768)
        );
        let storage = reference(&registry, "gguf-q4-k");
        let mut sentinel = [0xdead_beef; 256];
        assert_eq!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block-mapped/q4-k.block"),
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut sentinel,
                &mut usage
            )
            .err(),
            Some(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        );
        assert_eq!(sentinel, [0xdead_beef; 256]);
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (3, 530, 768)
        );
    }
    #[test]
    fn mapped_sequential_special_signs_and_lattice_rounding_are_explicit() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = reference(&registry, "gguf-q6-k");
        let mut usage = budget(5, 1050, 1280);
        for (scale, parameter, raw_code, expected) in [
            (0x7e35_u16, 0_u8, 0_u8, 0x7fc0_0000),
            (0x7c00, 0, 33, 0x7fc0_0000),
            (0x7c00, 2, 32, 0x7fc0_0000),
            (0x8000, 254, 32, 0),
            (0x0000, 254, 32, 0x8000_0000),
        ] {
            let mut bytes =
                include_bytes!("../tests/fixtures/registered-block-mapped/q6-k.block").to_vec();
            bytes
                .get_mut(208..210)
                .expect("scale field")
                .copy_from_slice(&scale.to_le_bytes());
            *bytes.get_mut(192).expect("parameter field") = parameter;
            let low = bytes.get_mut(0).expect("code low plane");
            *low = (*low & 0xf0) | (raw_code & 15);
            let high = bytes.get_mut(128).expect("code high plane");
            *high = (*high & 0xfc) | (raw_code >> 4);
            let mut output = [0xdead_beef; 256];
            let decoded = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("captured mapped special");
            assert_eq!(decoded.bits().first(), Some(&expected));
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (5, 1050, 1280)
        );
        for (scale, multiplier, code, expected) in [
            (0x7e35, 0, 0, 0x7fc0_0000),
            (0x7c00, 0, 1, 0x7fc0_0000),
            (0x7c00, -2, 0, 0x7fc0_0000),
            (0x8000, -2, 1, 0),
            (0x0001, 1, 1, 0x3380_0000),
            (0x7bff, -128, -32, 0x4d7f_e000),
            (0x8000, -2, 0, 0),
            (0x0000, -2, 0, 0x8000_0000),
        ] {
            assert_eq!(mapped_product(scale, multiplier, code), expected);
        }
        for (scale, multiplier, code, second, minimum, expected) in [
            (0x3c00, 1, 1, 0xfe35, 0, 0x7fc0_0000),
            (0x3c00, 1, 1, 0x7c00, 0, 0x7fc0_0000),
            (0x7c00, 1, 1, 0x7c00, 1, 0x7fc0_0000),
            (0x7c00, 1, 1, 0xfc00, 1, 0x7f80_0000),
            (0xfc00, 1, 1, 0x7c00, 1, 0xff80_0000),
            (0x8000, 1, 1, 0x8000, 1, 0),
            (0x8000, 1, 1, 0x0000, 1, 0x8000_0000),
            (0x0000, 1, 1, 0x8000, 1, 0),
            (0x3e00, 3, 2, 0x3e00, 6, 0),
            (0x7bff, 63, 15, 0x4000, 1, 0x4c6c2278),
            (0x7bff, 63, 15, 0x4000, 3, 0x4c6c2276),
            (0x7bff, 63, 15, 0x3c00, 1, 0x4c6c2278),
            (0x7bff, 63, 15, 0x4200, 1, 0x4c6c2277),
        ] {
            assert_eq!(
                mapped_subtraction(scale, multiplier, code, second, minimum),
                expected
            );
        }
    }
    #[test]
    fn mapped_limits_indices_overlaps_and_generic_bound_refuse_exactly() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "gguf-q4-k");
        let original = registry
            .resolve_block_storage(&storage)
            .expect("mapped body")
            .draft
            .as_ref()
            .clone();
        for (limits, expected) in [
            (
                BlockProfileLimits {
                    parameter_entries: 15,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterEntryLimit,
            ),
            (
                BlockProfileLimits {
                    parameter_bit_positions: 0,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterBitLimit,
            ),
            (
                BlockProfileLimits {
                    parameter_assignments: 0,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterAssignmentLimit,
            ),
            (
                BlockProfileLimits {
                    parameter_entries: 0,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterEntryLimit,
            ),
            (
                BlockProfileLimits {
                    parameter_bit_positions: 95,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterBitLimit,
            ),
            (
                BlockProfileLimits {
                    parameter_assignments: 511,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterAssignmentLimit,
            ),
        ] {
            assert_eq!(
                BlockStorageSemantics::validate(original.clone(), &registry, limits).err(),
                Some(profile(expected))
            );
        }
        type MapMutation = fn(&mut BlockIntegerParameters);
        let mutations: [(MapMutation, BlockProfileDefect); 6] = [
            (
                |m| {
                    *m.output_parameters.first_mut().expect("assignment") = 8;
                },
                BlockProfileDefect::ParameterIndexOutOfBounds,
            ),
            (
                |m| {
                    m.output_parameters.pop();
                },
                BlockProfileDefect::ParameterMapShape,
            ),
            (
                |m| {
                    *m.bit_positions
                        .first_mut()
                        .expect("entry")
                        .first_mut()
                        .expect("bit") = 0;
                },
                BlockProfileDefect::ParameterFieldOverlap,
            ),
            (
                |m| {
                    *m.bit_positions
                        .first_mut()
                        .expect("entry")
                        .first_mut()
                        .expect("bit") = 128;
                },
                BlockProfileDefect::ParameterBitOverlap,
            ),
            (
                |m| {
                    *m.bit_positions
                        .first_mut()
                        .expect("entry")
                        .first_mut()
                        .expect("bit") = 1152;
                },
                BlockProfileDefect::BitPositionOutOfBounds,
            ),
            (
                |m| {
                    m.bits = 0;
                },
                BlockProfileDefect::InvalidParameterWidth,
            ),
        ];
        for (mutate, expected) in mutations {
            let mut changed = original.clone();
            let BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped {
                multipliers, ..
            } = &mut changed.reconstruction
            else {
                panic!("actual mapped subtraction")
            };
            mutate(multipliers);
            assert_eq!(
                BlockStorageSemantics::validate(changed, &registry, BlockProfileLimits::default())
                    .err(),
                Some(profile(expected))
            );
        }
        let q6 = reference(&registry, "gguf-q6-k");
        let mut changed = registry
            .resolve_block_storage(&q6)
            .expect("Q6 body")
            .draft
            .as_ref()
            .clone();
        let BlockReconstruction::ExactF16MappedIntegerProduct { multipliers } =
            &mut changed.reconstruction
        else {
            panic!("mapped product")
        };
        multipliers.transform = IntegerCodeTransform::UnsignedBias(0);
        assert_eq!(
            BlockStorageSemantics::validate(changed, &registry, BlockProfileLimits::default())
                .err(),
            Some(profile(BlockProfileDefect::ExactMultiplierLimit))
        );
        let mut generic = registry
            .resolve_block_storage(&q6)
            .expect("Q6 body")
            .draft
            .as_ref()
            .clone();
        let BlockCodes::Integer { transform, .. } = &mut generic.codes else {
            panic!("integer draft")
        };
        *transform = IntegerCodeTransform::UnsignedBias(0);
        let BlockReconstruction::ExactF16MappedIntegerProduct { multipliers } =
            &mut generic.reconstruction
        else {
            panic!("mapped product")
        };
        multipliers.bits = 6;
        multipliers.transform = IntegerCodeTransform::UnsignedBias(32);
        for row in &mut multipliers.bit_positions {
            row.truncate(6);
        }
        BlockStorageSemantics::validate(generic, &registry, BlockProfileLimits::default())
            .expect("generic noncatalog parameter geometry");
    }
    #[test]
    fn mapped_schema_and_nested_full_references_revalidate_atomically() {
        let mut registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let storage = reference(&registry, "gguf-q4-k");
        let original = registry
            .resolve_block_storage(&storage)
            .expect("mapped body")
            .clone();
        let wrong_schema = block_schema_hash(&BlockReconstruction::ExactF16IntegerProduct)
            .expect("original schema");
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("wrong-mapped-schema").expect("name"),
            SemanticVersion::new(1),
            wrong_schema,
        );
        let expected = block_schema_hash(original.reconstruction()).expect("schema3");
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                id.clone(),
                SemanticBody::BlockStorage(original.clone())
            )),
            Err(NumericError::SemanticHashConflict {
                id: Box::new(id.clone()),
                registered: Box::new(expected.clone())
            })
        );
        assert_eq!(
            registry.resolve(&id).err(),
            Some(NumericError::UnknownSemantic { id: Box::new(id) })
        );
        let product = registry
            .resolve_block_storage(&reference(&registry, "gguf-q4-0"))
            .expect("old body")
            .clone();
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("test").expect("namespace"),
            SemanticName::new("old-product-schema3").expect("name"),
            SemanticVersion::new(1),
            expected,
        );
        let expected_old = block_schema_hash(product.reconstruction()).expect("schema1");
        assert_eq!(
            registry.register(RegisteredSemantic::new(
                id.clone(),
                SemanticBody::BlockStorage(product)
            )),
            Err(NumericError::SemanticHashConflict {
                id: Box::new(id.clone()),
                registered: Box::new(expected_old)
            })
        );
        assert_eq!(
            registry.resolve(&id).err(),
            Some(NumericError::UnknownSemantic { id: Box::new(id) })
        );
        let fp16 = registry
            .resolve(reference(&registry, "fp16").id())
            .expect("fp16 entry")
            .clone();
        let SemanticBody::NumericFormat(format) = fp16.body() else {
            panic!("original numeric body")
        };
        let changed = RegisteredSemantic::new(
            fp16.id().clone(),
            SemanticBody::NumericFormat(NumericFormat::new(
                format.descriptor().clone(),
                NumericRoleSet::new(&[NumericRole::Storage]).expect("changed roles"),
            )),
        );
        let mut isolated = NumericRegistry::new();
        isolated
            .register(changed)
            .expect("actual changed numeric body");
        isolated
            .register(
                registry
                    .resolve(reference(&registry, "fp32").id())
                    .expect("fp32")
                    .clone(),
            )
            .expect("output dependency");
        let entry = registry
            .resolve(storage.id())
            .expect("mapped entry")
            .clone();
        assert!(
            matches!(isolated.register(entry), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == fp16.id())
        );
        assert!(matches!(
            isolated.resolve(storage.id()),
            Err(NumericError::UnknownSemantic { .. })
        ));
        let mut absent = NumericRegistry::new();
        absent
            .register(
                registry
                    .resolve(reference(&registry, "fp32").id())
                    .expect("fp32")
                    .clone(),
            )
            .expect("only output dependency");
        assert!(
            matches!(absent.register(registry.resolve(storage.id()).expect("mapped entry").clone()), Err(NumericError::UnknownSemantic { id }) if id.as_ref() == fp16.id())
        );
    }

    #[test]
    fn q2_q3_full_body_literals_and_all_independent_outputs_match() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut usage = budget(2, 194, 512);
        for (alias, bytes, expected, raw_body, expected_hash) in [
            (
                "gguf-q2-k",
                include_bytes!("../tests/fixtures/registered-block-mapped/q2-k.block").as_slice(),
                include_bytes!("../tests/fixtures/registered-block-mapped/q2-k.expected-f32le")
                    .as_slice(),
                include_bytes!("../tests/fixtures/registered-block-mapped/q2-k.body.preimage")
                    .as_slice(),
                [
                    0x2d, 0xfb, 0xbe, 0x7c, 0xff, 0x66, 0x03, 0x28, 0x41, 0xed, 0x03, 0x67, 0x91,
                    0x72, 0xf8, 0x97, 0xae, 0x88, 0x07, 0x8d, 0x39, 0x82, 0x40, 0x93, 0x83, 0xd4,
                    0xf2, 0x08, 0x1e, 0xc1, 0xf9, 0xf9,
                ],
            ),
            (
                "gguf-q3-k",
                include_bytes!("../tests/fixtures/registered-block-mapped/q3-k.block").as_slice(),
                include_bytes!("../tests/fixtures/registered-block-mapped/q3-k.expected-f32le")
                    .as_slice(),
                include_bytes!("../tests/fixtures/registered-block-mapped/q3-k.body.preimage")
                    .as_slice(),
                [
                    0xc4, 0xa1, 0x86, 0x68, 0x0e, 0xed, 0x01, 0xa0, 0xca, 0xc9, 0x0f, 0x97, 0xa0,
                    0x33, 0x8d, 0x62, 0xf4, 0x4d, 0xa2, 0x79, 0x42, 0x6d, 0x86, 0x64, 0xa5, 0xfb,
                    0x17, 0xf9, 0x7c, 0x83, 0x5b, 0x2b,
                ],
            ),
        ] {
            let storage = reference(&registry, alias);
            let entry = registry.resolve(storage.id()).expect("entry");
            assert_eq!(
                entry.body_hash().expect("full hash").digest(),
                &expected_hash
            );
            let body = registry
                .resolve_block_storage(&storage)
                .expect("mapped body");
            let mut writer = CanonicalWriter::new();
            writer.tag(4);
            body.encode(&mut writer);
            assert_eq!(writer.body(), raw_body);
            let mut output = [0xdead_beef; 256];
            let decoded = decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("independent literal");
            let words: Vec<u32> = expected
                .as_chunks::<4>().0.iter()
                .map(|x| u32::from_le_bytes(*x))
                .collect();
            assert_eq!(decoded.bits(), words);
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (2, 194, 512)
        );
        let mut sentinel = [0xdead_beef; 256];
        assert_eq!(
            decode_block(
                &registry,
                &reference(&registry, "gguf-q2-k"),
                BlockInput {
                    bytes: include_bytes!("../tests/fixtures/registered-block-mapped/q2-k.block"),
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut sentinel,
                &mut usage
            )
            .err(),
            Some(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        );
        assert_eq!(sentinel, [0xdead_beef; 256]);
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (2, 194, 512)
        );
    }
    #[test]
    fn q2_exact_aggregate_caps_and_q3_full_body_conflict_refuse() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let q2 = reference(&registry, "gguf-q2-k");
        let draft = registry
            .resolve_block_storage(&q2)
            .expect("q2 body")
            .draft
            .as_ref()
            .clone();
        BlockStorageSemantics::validate(draft.clone(), &registry, BlockProfileLimits::default())
            .expect("exact32 entries512 assignments");
        for (limits, expected) in [
            (
                BlockProfileLimits {
                    parameter_entries: 31,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterEntryLimit,
            ),
            (
                BlockProfileLimits {
                    parameter_assignments: 511,
                    ..BlockProfileLimits::default()
                },
                BlockProfileDefect::ParameterAssignmentLimit,
            ),
        ] {
            assert_eq!(
                BlockStorageSemantics::validate(draft.clone(), &registry, limits).err(),
                Some(profile(expected))
            );
        }
        let q3 = reference(&registry, "gguf-q3-k");
        let mut draft = registry
            .resolve_block_storage(&q3)
            .expect("q3 body")
            .draft
            .as_ref()
            .clone();
        let BlockReconstruction::ExactF16MappedIntegerProduct { multipliers } =
            &mut draft.reconstruction
        else {
            panic!("mapped product")
        };
        assert_eq!(
            multipliers.transform(),
            IntegerCodeTransform::UnsignedBias(32)
        );
        multipliers.transform = IntegerCodeTransform::TwosComplement;
        let changed =
            BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                .expect("valid distinct coefficient semantics");
        let changed = RegisteredSemanticRef::of(&RegisteredSemantic::new(
            q3.id().clone(),
            SemanticBody::BlockStorage(changed),
        ))
        .expect("full changed ref");
        assert!(
            matches!(registry.resolve_block_storage(&changed), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == q3.id())
        );
        let mut output = [0xdead_beef; 256];
        let mut usage = budget(1, 110, 256);
        assert!(matches!(decode_block(&registry, &changed, BlockInput {
            bytes: include_bytes!("../tests/fixtures/registered-block-mapped/q3-k.block"), offset: 0, order: ScalarByteOrder::Little,
        }, &mut output, &mut usage), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == q3.id()));
        assert_eq!(output, [0xdead_beef; 256]);
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (0, 0, 0)
        );
    }
    #[test]
    fn q1_q2_tq2_all_physical_fields_match_independent_full_row_bits() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut total_cases = 0;
        for (name, block_bytes, elements, blocks, expected) in [
            (
                "gguf-q1-0",
                18_usize,
                128_usize,
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0.blocks").as_slice(),
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0.f32le").as_slice(),
            ),
            (
                "gguf-q2-0",
                18_usize,
                64_usize,
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0.blocks").as_slice(),
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0.f32le").as_slice(),
            ),
            (
                "gguf-tq2-0",
                66_usize,
                256_usize,
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0.blocks").as_slice(),
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0.f32le").as_slice(),
            ),
        ] {
            assert_eq!(blocks.len() % block_bytes, 0);
            let count = blocks.len() / block_bytes;
            assert_eq!(expected.len(), count * elements * 4);
            let storage = reference(&registry, name);
            let mut usage = budget(count as u64, blocks.len() as u64, (count * elements) as u64);
            for (ordinal, (bytes, expected)) in blocks
                .chunks_exact(block_bytes)
                .zip(expected.chunks_exact(elements * 4))
                .enumerate()
            {
                let mut output = vec![0xdead_beef; elements];
                let decoded = decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut usage,
                )
                .expect("physical block");
                for (row, (actual, expected)) in decoded
                    .bits()
                    .iter()
                    .zip(expected.as_chunks::<4>().0.iter())
                    .enumerate()
                {
                    assert_eq!(
                        *actual,
                        u32::from_le_bytes(*expected),
                        "{name} case {ordinal} row {row}"
                    );
                }
            }
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (count as u64, blocks.len() as u64, (count * elements) as u64)
            );
            total_cases += count;
        }
        assert_eq!(total_cases, 1654);
    }

    #[test]
    fn q1_q2_tq2_every_half_and_raw_code_matches_independent_first_row_bits() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut total_words = 0;
        for (name, expected) in [
            (
                "gguf-q1-0",
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0.all-half-f32le")
                    .as_slice(),
            ),
            (
                "gguf-q2-0",
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0.all-half-f32le")
                    .as_slice(),
            ),
            (
                "gguf-tq2-0",
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0.all-half-f32le")
                    .as_slice(),
            ),
        ] {
            let standard = reference(&registry, name);
            let mut selected = registry
                .resolve_block_storage(&standard)
                .expect("standard body")
                .draft
                .as_ref()
                .clone();
            let BlockCodes::Integer {
                bits,
                bit_positions,
                ..
            } = &mut selected.codes
            else {
                panic!("integer map")
            };
            let code_bits = *bits;
            let positions = bit_positions[0].clone();
            bit_positions.truncate(1);
            selected.block_elements = 1;
            let BlockScaleField::ContiguousF16 {
                offset: scale_offset,
            } = &selected.scale_field
            else {
                panic!("contiguous scale")
            };
            let scale_offset = *scale_offset;
            let block_bytes = selected.block_bytes;
            let body =
                BlockStorageSemantics::validate(selected, &registry, BlockProfileLimits::default())
                    .expect("genuine generic first-row geometry");
            let entry = RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    SemanticNamespace::new("numeric").expect("namespace"),
                    SemanticName::new(&format!("{name}-half-first-row")).expect("name"),
                    SemanticVersion::new(1),
                    block_schema_hash(body.reconstruction()).expect("schema"),
                ),
                SemanticBody::BlockStorage(body),
            );
            let storage = RegisteredSemanticRef::of(&entry).expect("full reference");
            registry.register(entry).expect("generic row registration");
            let codes = 1_usize << code_bits;
            assert_eq!(expected.len(), 65536 * codes * 4);
            let mut usage = budget(
                (65536 * codes) as u64,
                65536 * codes as u64 * block_bytes,
                (65536 * codes) as u64,
            );
            let mut bytes = vec![0; block_bytes as usize];
            let mut output = [0xdead_beef];
            for half in 0..=u16::MAX {
                bytes[scale_offset as usize..scale_offset as usize + 2]
                    .copy_from_slice(&half.to_le_bytes());
                for code in 0..codes {
                    for (bit, position) in positions.iter().copied().enumerate() {
                        let mask = 1_u8 << (position % 8);
                        bytes[position as usize / 8] &= !mask;
                        bytes[position as usize / 8] |=
                            (((code >> bit) & 1) as u8) << (position % 8);
                    }
                    let index = (usize::from(half) * codes + code) * 4;
                    let expected = u32::from_le_bytes(
                        expected[index..index + 4]
                            .try_into()
                            .expect("independent word"),
                    );
                    let actual = decode_block(
                        &registry,
                        &storage,
                        BlockInput {
                            bytes: &bytes,
                            offset: 0,
                            order: ScalarByteOrder::Little,
                        },
                        &mut output,
                        &mut usage,
                    )
                    .expect("half/code decode")
                    .bits()[0];
                    assert_eq!(actual, expected, "{name} half {half:04x} raw {code}");
                }
            }
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (
                    (65536 * codes) as u64,
                    65536 * codes as u64 * block_bytes,
                    (65536 * codes) as u64
                )
            );
            total_words += 65536 * codes;
        }
        assert_eq!(total_words, 655360);
    }

    #[test]
    fn q1_q2_tq2_new_bodies_and_all_prior_identities_match_independent_primitives() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for (name, schema, expected) in [
            (
                "fp64",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x5a, 0x41, 0x37, 0x9a, 0x24, 0x11, 0xc0, 0xd9, 0xad, 0xd6, 0x9c, 0xa6, 0xa1,
                    0xa4, 0x82, 0xe7, 0x1d, 0xb8, 0xa2, 0x0e, 0x19, 0x75, 0xef, 0xbc, 0x65, 0x73,
                    0xfc, 0x55, 0xb4, 0xe3, 0xf1, 0x1f,
                ],
            ),
            (
                "fp32",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x28, 0x1c, 0x9c, 0x40, 0x2c, 0x68, 0xf0, 0x07, 0x93, 0x10, 0x93, 0x21, 0x64,
                    0x8c, 0x7b, 0x7f, 0xcb, 0x6c, 0x0c, 0xd6, 0xe8, 0xd5, 0x9a, 0xea, 0x09, 0xf3,
                    0x8f, 0xd0, 0x1e, 0x73, 0x3b, 0x2f,
                ],
            ),
            (
                "fp16",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xab, 0x48, 0x9a, 0xa4, 0xd8, 0xf5, 0xd9, 0x04, 0x90, 0x2d, 0xca, 0x1c, 0x30,
                    0x0d, 0xcd, 0xec, 0x80, 0x13, 0xe1, 0x07, 0xb4, 0xb8, 0x9a, 0xa5, 0x0b, 0xce,
                    0x97, 0xb4, 0xa4, 0x57, 0x56, 0xef,
                ],
            ),
            (
                "bf16",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x93, 0x8a, 0xfa, 0xd8, 0xa9, 0x52, 0xf8, 0x8c, 0x21, 0xa4, 0xf3, 0x6c, 0x76,
                    0x96, 0x2c, 0x4b, 0x8e, 0x53, 0xd0, 0x4e, 0xc2, 0xa4, 0x90, 0xe8, 0xda, 0x5a,
                    0x1d, 0x63, 0x73, 0x3f, 0xe8, 0x07,
                ],
            ),
            (
                "fp8-e4m3",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x40, 0xd5, 0xa8, 0x48, 0xcd, 0xf7, 0x53, 0x0e, 0xe0, 0xd3, 0x39, 0xdb, 0x94,
                    0xe3, 0x31, 0xe8, 0xbd, 0x69, 0xa9, 0x0b, 0x85, 0x79, 0xf7, 0x39, 0x80, 0x06,
                    0x64, 0x1c, 0xde, 0x66, 0x9b, 0xaf,
                ],
            ),
            (
                "fp8-e5m2",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x02, 0x08, 0x6a, 0x01, 0xe5, 0xd7, 0x81, 0x7e, 0x9a, 0xd8, 0x51, 0xf7, 0x72,
                    0xf5, 0xbf, 0x19, 0x55, 0x93, 0x79, 0x30, 0x37, 0x7d, 0x7a, 0x5a, 0xeb, 0x8b,
                    0xfc, 0xab, 0x30, 0xfe, 0x7a, 0x21,
                ],
            ),
            (
                "fp4-e2m1",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x29, 0xf0, 0xd9, 0x45, 0x92, 0x7a, 0x21, 0x22, 0x5b, 0x3b, 0xf7, 0x90, 0x7c,
                    0xbe, 0x0d, 0xee, 0xa1, 0x69, 0x50, 0x31, 0x83, 0x97, 0x90, 0x90, 0x1d, 0x5a,
                    0x33, 0xab, 0x05, 0xc6, 0x53, 0xdb,
                ],
            ),
            (
                "tf32",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x71, 0xb5, 0x82, 0x87, 0xa9, 0x12, 0x9d, 0xd0, 0xec, 0xb5, 0x28, 0x14, 0x52,
                    0x02, 0x62, 0x8d, 0x4a, 0x4a, 0xb6, 0xb0, 0xf6, 0x1d, 0x18, 0x46, 0xa5, 0xc4,
                    0xa1, 0xa7, 0x1b, 0xc3, 0x29, 0x7a,
                ],
            ),
            (
                "int32",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x06, 0xe5, 0x89, 0xb5, 0xf4, 0x05, 0xa3, 0x7c, 0xdc, 0xdf, 0xdc, 0xab, 0xa9,
                    0xf5, 0x7a, 0x5d, 0xf2, 0xdb, 0xa6, 0x03, 0x52, 0xe0, 0x80, 0xcf, 0x35, 0x05,
                    0x5b, 0x04, 0x43, 0x59, 0x20, 0x0c,
                ],
            ),
            (
                "int8",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x7e, 0x36, 0xf4, 0x19, 0x81, 0x7a, 0xde, 0xa4, 0x57, 0x9e, 0x90, 0x1c, 0xf3,
                    0x31, 0xa1, 0x1e, 0x90, 0x87, 0x4e, 0x3d, 0x25, 0xbe, 0x8e, 0xf1, 0x45, 0xc1,
                    0xbf, 0x85, 0xcc, 0x76, 0x2d, 0x70,
                ],
            ),
            (
                "int4",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x2a, 0x9a, 0x0b, 0xec, 0x76, 0x8a, 0x48, 0x48, 0x86, 0xf4, 0x16, 0xd7, 0x68,
                    0xfa, 0xe9, 0x60, 0xe6, 0xa9, 0xa4, 0x78, 0xa3, 0xd9, 0xae, 0x7d, 0xd7, 0x61,
                    0xdb, 0x01, 0x5c, 0xf5, 0x5e, 0x6e,
                ],
            ),
            (
                "int3",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xc9, 0xce, 0x7f, 0x40, 0x52, 0x4a, 0x7c, 0xeb, 0x93, 0x5a, 0x63, 0x85, 0xf6,
                    0x2f, 0x78, 0x55, 0x09, 0xc7, 0x18, 0x5a, 0xc5, 0xc6, 0x8b, 0x1a, 0x0a, 0x1f,
                    0x97, 0x12, 0x47, 0x86, 0x0e, 0xea,
                ],
            ),
            (
                "int2",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xe7, 0xbe, 0xa2, 0x0d, 0x06, 0x1d, 0x1d, 0xfa, 0xb3, 0x45, 0xc5, 0x3f, 0x1f,
                    0x0e, 0xdc, 0x13, 0x05, 0x4f, 0xa1, 0x44, 0x81, 0xf4, 0x69, 0x72, 0x17, 0xb6,
                    0x92, 0x78, 0x96, 0x57, 0xce, 0xf5,
                ],
            ),
            (
                "nf4",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xed, 0x8c, 0x7d, 0xa8, 0x48, 0x70, 0xb2, 0xf6, 0x26, 0xd4, 0x64, 0x55, 0x23,
                    0x6b, 0x98, 0x6e, 0x40, 0x76, 0xd8, 0xc4, 0x28, 0x6d, 0x8f, 0xcf, 0x33, 0x61,
                    0xf4, 0x53, 0xf6, 0xd0, 0x49, 0x2d,
                ],
            ),
            (
                "nvfp4",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xc9, 0x8c, 0x51, 0xf1, 0x3b, 0x84, 0x01, 0xe5, 0xf8, 0x26, 0x08, 0xbf, 0xc0,
                    0xe4, 0x54, 0x0b, 0x3f, 0x02, 0x8b, 0x52, 0xbf, 0x0e, 0x07, 0x4a, 0xfe, 0xc5,
                    0x35, 0xc6, 0x77, 0x36, 0xea, 0x0b,
                ],
            ),
            (
                "mxfp4",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x30, 0xb4, 0x40, 0xb4, 0x54, 0xaa, 0x6c, 0x68, 0x41, 0xee, 0x26, 0x0d, 0xac,
                    0xb8, 0x29, 0x08, 0xff, 0x8e, 0x87, 0x0d, 0xfc, 0x29, 0x09, 0x47, 0xdc, 0x74,
                    0x14, 0xe1, 0x34, 0xce, 0x72, 0xd6,
                ],
            ),
            (
                "int16",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xc1, 0xe5, 0x03, 0x3b, 0x90, 0x7b, 0xb5, 0x0b, 0x40, 0x0d, 0x65, 0x7f, 0x19,
                    0x7e, 0x17, 0xfe, 0x11, 0x55, 0xd7, 0xf3, 0x9e, 0xa7, 0xfd, 0xe9, 0xed, 0x9a,
                    0xa8, 0x24, 0xd6, 0x73, 0x53, 0xb9,
                ],
            ),
            (
                "int64",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x07, 0xba, 0x14, 0xa6, 0x6f, 0x5c, 0xb4, 0x7d, 0x7c, 0x6e, 0x3c, 0xfd, 0xe2,
                    0x2f, 0x61, 0xab, 0xad, 0xf1, 0x7c, 0x4a, 0xe7, 0x99, 0xfa, 0xf5, 0x09, 0x64,
                    0x5a, 0xc6, 0xa6, 0x66, 0x06, 0xf9,
                ],
            ),
            (
                "uint8",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xe9, 0x11, 0xb1, 0xf8, 0x2b, 0x46, 0xc7, 0xc7, 0x86, 0xc0, 0x82, 0xd1, 0x34,
                    0xaf, 0x27, 0xca, 0xf7, 0xaf, 0xff, 0x79, 0x5f, 0x1f, 0x3b, 0x19, 0xe0, 0x89,
                    0x91, 0x28, 0xef, 0x64, 0x6c, 0xad,
                ],
            ),
            (
                "uint16",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0xc6, 0xa6, 0xc0, 0x04, 0xc8, 0xe7, 0x35, 0xfc, 0x70, 0xd7, 0x91, 0x86, 0x89,
                    0x65, 0xd9, 0x70, 0xb2, 0x24, 0x23, 0x24, 0x33, 0x4c, 0x65, 0xc6, 0xdf, 0x8c,
                    0xcb, 0x4f, 0x2d, 0x13, 0x64, 0xb1,
                ],
            ),
            (
                "uint32",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x4b, 0x3b, 0x2f, 0x31, 0x6d, 0xab, 0x95, 0x96, 0x5a, 0x71, 0x37, 0x9c, 0xeb,
                    0x3f, 0xed, 0xbe, 0x74, 0xb8, 0x4b, 0xfd, 0x1c, 0x96, 0x74, 0xa5, 0xe9, 0x88,
                    0x8a, 0xd7, 0xe2, 0x3b, 0xc4, 0xd0,
                ],
            ),
            (
                "uint64",
                [
                    0xe9, 0xbe, 0xba, 0xe2, 0x1b, 0x8a, 0x91, 0xcc, 0xd5, 0x04, 0x5b, 0x6a, 0xb8,
                    0x9a, 0xda, 0xb9, 0x28, 0x86, 0xa8, 0xa7, 0xa1, 0xd3, 0xfa, 0x84, 0xe5, 0xba,
                    0x91, 0x17, 0x62, 0x4c, 0x02, 0x69,
                ],
                [
                    0x75, 0xed, 0x08, 0x46, 0x22, 0x2a, 0x55, 0xea, 0x0e, 0x5f, 0x45, 0x2b, 0xc6,
                    0x99, 0xc5, 0xbf, 0x08, 0xaf, 0x73, 0xef, 0x8e, 0x7a, 0xd7, 0x24, 0xb1, 0x08,
                    0xf4, 0x2c, 0x53, 0xfa, 0x6e, 0xa0,
                ],
            ),
            (
                "gguf-q4-0",
                [
                    0x8a, 0x19, 0x7f, 0x36, 0xf4, 0x2c, 0x8a, 0xcc, 0x68, 0x20, 0x8a, 0x28, 0x2c,
                    0x4d, 0xfc, 0x27, 0x8f, 0xda, 0xfd, 0x74, 0x37, 0x72, 0x63, 0x7e, 0xed, 0x50,
                    0xae, 0xec, 0xbf, 0x3f, 0x8e, 0x32,
                ],
                [
                    0xc4, 0xaf, 0x20, 0x00, 0xc5, 0x9e, 0x2f, 0x58, 0x4c, 0x8c, 0x6d, 0x76, 0xab,
                    0x3f, 0x63, 0xf4, 0x42, 0x49, 0x7a, 0x55, 0x53, 0x60, 0x46, 0xdf, 0xbe, 0x55,
                    0xb9, 0x78, 0x47, 0x46, 0x67, 0xe9,
                ],
            ),
            (
                "gguf-q5-0",
                [
                    0x8a, 0x19, 0x7f, 0x36, 0xf4, 0x2c, 0x8a, 0xcc, 0x68, 0x20, 0x8a, 0x28, 0x2c,
                    0x4d, 0xfc, 0x27, 0x8f, 0xda, 0xfd, 0x74, 0x37, 0x72, 0x63, 0x7e, 0xed, 0x50,
                    0xae, 0xec, 0xbf, 0x3f, 0x8e, 0x32,
                ],
                [
                    0x4d, 0xc8, 0x2c, 0xf4, 0x64, 0x49, 0xbd, 0xb2, 0xd9, 0xf8, 0x1a, 0xdb, 0xe8,
                    0x55, 0x99, 0xd8, 0x86, 0xed, 0x2b, 0xf8, 0x65, 0xf7, 0xc3, 0xb4, 0x94, 0x11,
                    0x9f, 0x89, 0xfb, 0xb1, 0xc3, 0xb0,
                ],
            ),
            (
                "gguf-q8-0",
                [
                    0x8a, 0x19, 0x7f, 0x36, 0xf4, 0x2c, 0x8a, 0xcc, 0x68, 0x20, 0x8a, 0x28, 0x2c,
                    0x4d, 0xfc, 0x27, 0x8f, 0xda, 0xfd, 0x74, 0x37, 0x72, 0x63, 0x7e, 0xed, 0x50,
                    0xae, 0xec, 0xbf, 0x3f, 0x8e, 0x32,
                ],
                [
                    0xc5, 0x50, 0xf6, 0xab, 0x7c, 0x24, 0x44, 0x32, 0xff, 0x1c, 0x81, 0xda, 0x1f,
                    0x1b, 0xa3, 0x75, 0xbf, 0x5d, 0xf8, 0xcf, 0x46, 0x3b, 0xfe, 0x55, 0xb6, 0x5e,
                    0xf5, 0x20, 0xa0, 0xe2, 0x7c, 0x90,
                ],
            ),
            (
                "gguf-q4-1",
                [
                    0x7d, 0x46, 0x56, 0xb0, 0xf4, 0xf0, 0x81, 0x4e, 0x25, 0xaa, 0xf7, 0x54, 0x03,
                    0xd7, 0xac, 0xc7, 0x12, 0xe6, 0x64, 0x2a, 0xd0, 0x6f, 0x99, 0x20, 0xe4, 0x51,
                    0x72, 0x31, 0xd6, 0x84, 0x3d, 0x30,
                ],
                [
                    0x3d, 0xe4, 0x98, 0xdf, 0x7d, 0x3a, 0x6c, 0xee, 0x13, 0xcd, 0x34, 0x47, 0x5c,
                    0x4a, 0x64, 0xb1, 0x29, 0x1a, 0x15, 0x9f, 0xf7, 0x36, 0x4d, 0xf9, 0x14, 0x7e,
                    0xb5, 0x01, 0xb5, 0x24, 0xce, 0x42,
                ],
            ),
            (
                "gguf-q5-1",
                [
                    0x7d, 0x46, 0x56, 0xb0, 0xf4, 0xf0, 0x81, 0x4e, 0x25, 0xaa, 0xf7, 0x54, 0x03,
                    0xd7, 0xac, 0xc7, 0x12, 0xe6, 0x64, 0x2a, 0xd0, 0x6f, 0x99, 0x20, 0xe4, 0x51,
                    0x72, 0x31, 0xd6, 0x84, 0x3d, 0x30,
                ],
                [
                    0xdd, 0x04, 0xe5, 0x5e, 0xb5, 0x7a, 0x4e, 0xfd, 0x35, 0x43, 0x95, 0xaa, 0xbe,
                    0x13, 0x3c, 0x75, 0x92, 0xb6, 0x3b, 0x58, 0xf8, 0x33, 0x9c, 0x1c, 0x7b, 0x40,
                    0xd9, 0xd3, 0x5f, 0x4d, 0xdb, 0x06,
                ],
            ),
            (
                "gguf-q4-k",
                [
                    0x0b, 0x2e, 0xae, 0xb7, 0x97, 0x94, 0x97, 0xb4, 0xee, 0xe1, 0xb1, 0xfd, 0x0b,
                    0x9a, 0x2e, 0xbc, 0x8c, 0x91, 0xb6, 0x3d, 0x2b, 0x51, 0x05, 0xd3, 0x92, 0xc1,
                    0x6a, 0x48, 0x4f, 0x10, 0xeb, 0x27,
                ],
                [
                    0xb6, 0x64, 0x0b, 0x4a, 0xd3, 0xbf, 0xee, 0xb3, 0x2e, 0x38, 0xc0, 0xc6, 0x09,
                    0x40, 0xab, 0xcc, 0x1b, 0x0d, 0x77, 0x36, 0xb5, 0xa3, 0x7f, 0xef, 0xe2, 0xd4,
                    0x70, 0x77, 0x68, 0x86, 0xa9, 0xf2,
                ],
            ),
            (
                "gguf-q5-k",
                [
                    0x0b, 0x2e, 0xae, 0xb7, 0x97, 0x94, 0x97, 0xb4, 0xee, 0xe1, 0xb1, 0xfd, 0x0b,
                    0x9a, 0x2e, 0xbc, 0x8c, 0x91, 0xb6, 0x3d, 0x2b, 0x51, 0x05, 0xd3, 0x92, 0xc1,
                    0x6a, 0x48, 0x4f, 0x10, 0xeb, 0x27,
                ],
                [
                    0x2c, 0xc0, 0x7d, 0xcc, 0x98, 0xc0, 0x6f, 0xe7, 0x0c, 0x9e, 0x59, 0x93, 0xf1,
                    0x87, 0x3a, 0x3e, 0xe9, 0x5b, 0xc3, 0x58, 0xa1, 0xb0, 0x87, 0x5a, 0xc4, 0x2f,
                    0xf9, 0x89, 0x8b, 0x9e, 0xc8, 0xfb,
                ],
            ),
            (
                "gguf-q6-k",
                [
                    0x0b, 0x2e, 0xae, 0xb7, 0x97, 0x94, 0x97, 0xb4, 0xee, 0xe1, 0xb1, 0xfd, 0x0b,
                    0x9a, 0x2e, 0xbc, 0x8c, 0x91, 0xb6, 0x3d, 0x2b, 0x51, 0x05, 0xd3, 0x92, 0xc1,
                    0x6a, 0x48, 0x4f, 0x10, 0xeb, 0x27,
                ],
                [
                    0x18, 0x83, 0xb8, 0x3d, 0x07, 0x38, 0x3b, 0x2d, 0x1d, 0x23, 0xb9, 0x54, 0x3f,
                    0xd1, 0xae, 0x3b, 0x38, 0x62, 0x9e, 0x82, 0x0c, 0xe2, 0xe0, 0xd8, 0xa7, 0xb5,
                    0x31, 0x48, 0xf6, 0x03, 0x50, 0x73,
                ],
            ),
            (
                "gguf-q2-k",
                [
                    0x0b, 0x2e, 0xae, 0xb7, 0x97, 0x94, 0x97, 0xb4, 0xee, 0xe1, 0xb1, 0xfd, 0x0b,
                    0x9a, 0x2e, 0xbc, 0x8c, 0x91, 0xb6, 0x3d, 0x2b, 0x51, 0x05, 0xd3, 0x92, 0xc1,
                    0x6a, 0x48, 0x4f, 0x10, 0xeb, 0x27,
                ],
                [
                    0x2d, 0xfb, 0xbe, 0x7c, 0xff, 0x66, 0x03, 0x28, 0x41, 0xed, 0x03, 0x67, 0x91,
                    0x72, 0xf8, 0x97, 0xae, 0x88, 0x07, 0x8d, 0x39, 0x82, 0x40, 0x93, 0x83, 0xd4,
                    0xf2, 0x08, 0x1e, 0xc1, 0xf9, 0xf9,
                ],
            ),
            (
                "gguf-q3-k",
                [
                    0x0b, 0x2e, 0xae, 0xb7, 0x97, 0x94, 0x97, 0xb4, 0xee, 0xe1, 0xb1, 0xfd, 0x0b,
                    0x9a, 0x2e, 0xbc, 0x8c, 0x91, 0xb6, 0x3d, 0x2b, 0x51, 0x05, 0xd3, 0x92, 0xc1,
                    0x6a, 0x48, 0x4f, 0x10, 0xeb, 0x27,
                ],
                [
                    0xc4, 0xa1, 0x86, 0x68, 0x0e, 0xed, 0x01, 0xa0, 0xca, 0xc9, 0x0f, 0x97, 0xa0,
                    0x33, 0x8d, 0x62, 0xf4, 0x4d, 0xa2, 0x79, 0x42, 0x6d, 0x86, 0x64, 0xa5, 0xfb,
                    0x17, 0xf9, 0x7c, 0x83, 0x5b, 0x2b,
                ],
            ),
            (
                "ggml-iq4-literal-codebook",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0x9d, 0x34, 0xaf, 0x91, 0x43, 0xee, 0x06, 0x10, 0x8f, 0x85, 0x3c, 0x3a, 0xa8,
                    0xc9, 0xa4, 0xfb, 0x80, 0x27, 0xc9, 0x13, 0x8d, 0x09, 0x7f, 0xb1, 0x7d, 0x72,
                    0xcf, 0xd5, 0xa2, 0x34, 0x2d, 0x76,
                ],
            ),
            (
                "gguf-iq4-nl",
                [
                    0x2d, 0xcf, 0x1d, 0xff, 0x60, 0x61, 0x39, 0x90, 0x33, 0x25, 0x41, 0xdb, 0x2d,
                    0x8b, 0xfd, 0x6c, 0x7f, 0x59, 0x39, 0x3a, 0xd0, 0x60, 0x58, 0x93, 0xc6, 0x14,
                    0xd3, 0x24, 0xca, 0x9f, 0xff, 0x22,
                ],
                [
                    0x86, 0x24, 0x18, 0x92, 0xc8, 0x45, 0x20, 0xec, 0xfa, 0x9e, 0x27, 0x7a, 0x07,
                    0x17, 0xa8, 0x5c, 0xbe, 0xf3, 0xe1, 0xc6, 0x11, 0x35, 0x3b, 0xd0, 0x63, 0xc4,
                    0x3f, 0x71, 0x90, 0x8d, 0xbb, 0x14,
                ],
            ),
            (
                "gguf-iq4-xs",
                [
                    0x2d, 0xcf, 0x1d, 0xff, 0x60, 0x61, 0x39, 0x90, 0x33, 0x25, 0x41, 0xdb, 0x2d,
                    0x8b, 0xfd, 0x6c, 0x7f, 0x59, 0x39, 0x3a, 0xd0, 0x60, 0x58, 0x93, 0xc6, 0x14,
                    0xd3, 0x24, 0xca, 0x9f, 0xff, 0x22,
                ],
                [
                    0xe6, 0xf6, 0x32, 0x7a, 0x58, 0x9e, 0xf0, 0x60, 0xb0, 0x39, 0x18, 0xd6, 0x10,
                    0xf5, 0xeb, 0x45, 0xd4, 0x8f, 0x74, 0xd5, 0x90, 0xb9, 0xc9, 0x74, 0xa1, 0x49,
                    0x50, 0xeb, 0x9b, 0x2d, 0x25, 0x4c,
                ],
            ),
            (
                "ggml-iq2-xxs-grid",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0x78, 0xcb, 0x4c, 0x92, 0x4e, 0x15, 0xa3, 0x48, 0x40, 0x3f, 0xee, 0x16, 0xf0,
                    0x52, 0x6d, 0xdf, 0x46, 0x75, 0x68, 0x5e, 0x60, 0x0d, 0x04, 0x7f, 0x81, 0x5f,
                    0xeb, 0x21, 0x27, 0xc0, 0x0b, 0x4e,
                ],
            ),
            (
                "ggml-iq2-xs-grid",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0xf1, 0x52, 0x0e, 0xe7, 0x65, 0x06, 0x9c, 0x59, 0x14, 0x5e, 0xd8, 0xaf, 0x48,
                    0x8a, 0x31, 0x2a, 0xbd, 0xf4, 0xeb, 0x40, 0xbd, 0x08, 0x65, 0x0a, 0xc5, 0x69,
                    0xf2, 0x2d, 0x3c, 0xf6, 0xf8, 0xb5,
                ],
            ),
            (
                "ggml-iq2-s-grid",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0xa2, 0x9b, 0x68, 0xe9, 0xaf, 0x99, 0x65, 0x36, 0xc1, 0x6f, 0xb8, 0xa1, 0x17,
                    0xa6, 0x4e, 0xa1, 0xf4, 0xcd, 0xd7, 0x38, 0x2a, 0xd4, 0xed, 0x21, 0x7b, 0x23,
                    0x27, 0x58, 0xfe, 0x0b, 0x88, 0xa4,
                ],
            ),
            (
                "ggml-iq3-xxs-grid",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0xea, 0xed, 0x2e, 0x07, 0xda, 0x48, 0x66, 0x5a, 0x24, 0x0b, 0xdd, 0x9f, 0x70,
                    0x97, 0xf5, 0xfb, 0xc0, 0x5c, 0x13, 0x1a, 0x83, 0x48, 0x43, 0x6c, 0x6a, 0xeb,
                    0xa4, 0x5a, 0x06, 0x30, 0xc9, 0x4c,
                ],
            ),
            (
                "ggml-iq3-s-grid",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0x90, 0x69, 0x1d, 0x3f, 0x9c, 0x79, 0x34, 0x6d, 0x77, 0x36, 0x2e, 0x5f, 0x47,
                    0x35, 0x74, 0x33, 0xc1, 0x28, 0xf5, 0xb8, 0x5e, 0x10, 0x9c, 0xc4, 0x88, 0xd3,
                    0x52, 0x13, 0x3e, 0x5c, 0xf5, 0xc3,
                ],
            ),
            (
                "ggml-iq1-grid",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0xb9, 0x0a, 0x1a, 0x16, 0x06, 0x96, 0x10, 0x5f, 0x9b, 0xec, 0x1f, 0xe4, 0x93,
                    0x58, 0xea, 0x82, 0x5e, 0x49, 0x1d, 0x98, 0x8f, 0xdb, 0x0c, 0x62, 0x3a, 0xf8,
                    0xd1, 0x9a, 0x75, 0xa2, 0xb1, 0x7a,
                ],
            ),
            (
                "ggml-iq-sign-mask",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0xa8, 0xc1, 0xdc, 0x9b, 0x3a, 0x05, 0xff, 0x50, 0x08, 0xaa, 0x8b, 0xaf, 0xf3,
                    0xff, 0x73, 0x27, 0xb4, 0x1c, 0xc4, 0x6f, 0x71, 0xef, 0x28, 0xf9, 0xe1, 0x0d,
                    0xd0, 0xf6, 0x1e, 0x6b, 0x40, 0x95,
                ],
            ),
            (
                "gguf-iq2-xxs",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0x1e, 0xf6, 0x2c, 0x34, 0x78, 0x5f, 0x3f, 0x8e, 0x9d, 0x37, 0xdb, 0x2d, 0x74,
                    0x36, 0xb0, 0xa1, 0x30, 0x68, 0x52, 0x8b, 0x44, 0x94, 0xf5, 0x99, 0x23, 0x9f,
                    0xc5, 0x00, 0xd3, 0x7a, 0x3e, 0x02,
                ],
            ),
            (
                "gguf-iq2-xs",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0xc5, 0xfc, 0xa2, 0x0f, 0x06, 0xe2, 0xfc, 0xd4, 0x48, 0xca, 0x3e, 0x8e, 0xaa,
                    0x42, 0xca, 0xcc, 0x54, 0x5f, 0xc1, 0xf0, 0xd7, 0xa7, 0x26, 0xa5, 0xea, 0xdd,
                    0x45, 0xdc, 0xfe, 0x2d, 0x12, 0x7a,
                ],
            ),
            (
                "gguf-iq2-s",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0x0f, 0x09, 0x52, 0xa5, 0x26, 0xe0, 0xd8, 0xaa, 0x64, 0xb5, 0xd3, 0x3f, 0x4c,
                    0x7b, 0x2e, 0x82, 0x3b, 0x7f, 0xa8, 0x76, 0x19, 0x4e, 0xd5, 0xcd, 0x05, 0x9c,
                    0x33, 0xf4, 0xdc, 0x2f, 0xba, 0x7b,
                ],
            ),
            (
                "gguf-iq3-xxs",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0xe4, 0xeb, 0x4a, 0xd1, 0xc6, 0x25, 0xaa, 0xa8, 0x60, 0x90, 0x62, 0xf6, 0xbd,
                    0x7e, 0x1a, 0x6c, 0xba, 0x0b, 0x0a, 0x59, 0x12, 0x9b, 0x91, 0x62, 0xc5, 0x1d,
                    0x26, 0x3a, 0x3d, 0xef, 0x11, 0x7d,
                ],
            ),
            (
                "gguf-iq3-s",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0x9a, 0x0f, 0xf9, 0xed, 0x14, 0x76, 0x69, 0x10, 0x93, 0xf6, 0xd9, 0x50, 0x7c,
                    0x00, 0x24, 0x0c, 0x9e, 0x20, 0xd7, 0xc9, 0xbf, 0xf3, 0x5b, 0x7b, 0x9d, 0x2a,
                    0xf8, 0x01, 0x8a, 0x4c, 0x4a, 0xbe,
                ],
            ),
            (
                "gguf-iq1-s",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0x00, 0x24, 0x40, 0x87, 0x8b, 0x92, 0x00, 0xb4, 0x62, 0x3f, 0xf2, 0x9c, 0x3e,
                    0xfb, 0xdd, 0x51, 0x74, 0x0c, 0x9e, 0x95, 0xbe, 0x33, 0x89, 0x4b, 0x73, 0xca,
                    0xc8, 0x87, 0xdf, 0x58, 0xb5, 0x54,
                ],
            ),
            (
                "gguf-iq1-m",
                [
                    0x3f, 0x7a, 0x5c, 0xd5, 0x52, 0x01, 0x1b, 0xbf, 0xa0, 0x41, 0x38, 0x48, 0x3a,
                    0x22, 0xcb, 0x9a, 0xca, 0xb8, 0xdb, 0x68, 0x51, 0xe5, 0x86, 0x84, 0x6a, 0xa1,
                    0x3f, 0xa3, 0x0d, 0x17, 0x73, 0x69,
                ],
                [
                    0xf8, 0x70, 0x5f, 0xf1, 0x20, 0x70, 0x00, 0x68, 0x55, 0xfc, 0xb6, 0xe5, 0xf0,
                    0x5f, 0x47, 0xb3, 0x68, 0xcd, 0x18, 0xaf, 0xef, 0xe7, 0xb1, 0x53, 0x74, 0xf2,
                    0xb2, 0xdc, 0xd9, 0x26, 0x8c, 0xc5,
                ],
            ),
            (
                "ggml-q1-literal-codebook",
                [
                    0x6e, 0x3c, 0x53, 0x22, 0x7c, 0x9d, 0x23, 0x77, 0x90, 0x9d, 0x0f, 0xcc, 0x96,
                    0x9f, 0x58, 0x08, 0x6e, 0x15, 0x49, 0x27, 0xa6, 0x50, 0x15, 0x47, 0x75, 0xee,
                    0xf0, 0xb9, 0x0d, 0x86, 0xad, 0xdc,
                ],
                [
                    0x8b, 0x64, 0x66, 0x89, 0xe0, 0x71, 0xdb, 0xf3, 0xba, 0xab, 0x73, 0x57, 0xae,
                    0x6d, 0x90, 0xde, 0xe2, 0xfb, 0xda, 0x79, 0x37, 0x7f, 0x2c, 0x0e, 0x04, 0x42,
                    0x5a, 0xda, 0xda, 0xc1, 0xc7, 0x04,
                ],
            ),
            (
                "gguf-q1-0",
                [
                    0x2d, 0xcf, 0x1d, 0xff, 0x60, 0x61, 0x39, 0x90, 0x33, 0x25, 0x41, 0xdb, 0x2d,
                    0x8b, 0xfd, 0x6c, 0x7f, 0x59, 0x39, 0x3a, 0xd0, 0x60, 0x58, 0x93, 0xc6, 0x14,
                    0xd3, 0x24, 0xca, 0x9f, 0xff, 0x22,
                ],
                [
                    0x1f, 0x0a, 0xff, 0x1b, 0x3f, 0xd6, 0x8b, 0x43, 0x6a, 0x55, 0x32, 0xb5, 0x4a,
                    0xcd, 0x42, 0x23, 0x85, 0x77, 0x7c, 0x48, 0xc7, 0x93, 0x42, 0xd9, 0x44, 0xf6,
                    0xa7, 0x78, 0xe7, 0xa9, 0x34, 0xb9,
                ],
            ),
            (
                "gguf-q2-0",
                [
                    0x8a, 0x19, 0x7f, 0x36, 0xf4, 0x2c, 0x8a, 0xcc, 0x68, 0x20, 0x8a, 0x28, 0x2c,
                    0x4d, 0xfc, 0x27, 0x8f, 0xda, 0xfd, 0x74, 0x37, 0x72, 0x63, 0x7e, 0xed, 0x50,
                    0xae, 0xec, 0xbf, 0x3f, 0x8e, 0x32,
                ],
                [
                    0x08, 0xf8, 0xf1, 0x71, 0xab, 0xfc, 0xf9, 0xcc, 0xcc, 0x46, 0xaa, 0x2c, 0xac,
                    0x49, 0x4d, 0xde, 0xf9, 0x00, 0xa7, 0x4e, 0x8e, 0x6a, 0x3b, 0xa4, 0x8e, 0x9e,
                    0xd1, 0x4d, 0x05, 0x01, 0x35, 0xfe,
                ],
            ),
            (
                "gguf-tq2-0",
                [
                    0x8a, 0x19, 0x7f, 0x36, 0xf4, 0x2c, 0x8a, 0xcc, 0x68, 0x20, 0x8a, 0x28, 0x2c,
                    0x4d, 0xfc, 0x27, 0x8f, 0xda, 0xfd, 0x74, 0x37, 0x72, 0x63, 0x7e, 0xed, 0x50,
                    0xae, 0xec, 0xbf, 0x3f, 0x8e, 0x32,
                ],
                [
                    0x05, 0xb8, 0xca, 0x27, 0xb1, 0x58, 0x87, 0xfd, 0xbc, 0xd3, 0xdb, 0x8a, 0x8f,
                    0xbf, 0xba, 0x07, 0x7c, 0x58, 0x3d, 0xe9, 0x05, 0xae, 0xff, 0x6c, 0xf2, 0x74,
                    0x90, 0x06, 0x90, 0xd0, 0xf2, 0x58,
                ],
            ),
        ] {
            let id = standard_alias(&registry, name).expect("original producer identity");
            let entry = registry.resolve(&id).expect("original producer body");
            assert_eq!(id.schema_hash().digest(), &schema, "{name} schema");
            assert_eq!(
                entry.body_hash().expect("body hash").digest(),
                &expected,
                "{name} body"
            );
        }
        for (name, expected) in [
            (
                "ggml-q1-literal-codebook",
                include_bytes!(
                    "../tests/fixtures/registered-q1-q2-tq2/ggml-q1-literal-codebook.body"
                )
                .as_slice(),
            ),
            (
                "gguf-q1-0",
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/gguf-q1-0.body").as_slice(),
            ),
            (
                "gguf-q2-0",
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/gguf-q2-0.body").as_slice(),
            ),
            (
                "gguf-tq2-0",
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/gguf-tq2-0.body").as_slice(),
            ),
        ] {
            let id = standard_alias(&registry, name).expect("new identity");
            let entry = registry.resolve(&id).expect("new body");
            let mut writer = CanonicalWriter::new();
            match entry.body() {
                SemanticBody::BlockStorage(body) => {
                    writer.tag(4);
                    body.encode(&mut writer);
                }
                SemanticBody::LiteralCodebook(body) => {
                    writer.tag(5);
                    body.encode(&mut writer);
                }
                _ => panic!("selected new body kind"),
            }
            assert_eq!(writer.body(), expected, "{name} complete body preimage");
        }
        assert_eq!(
            &crate::STANDARD_FORMAT_ALIASES[..53],
            &[
                "fp64",
                "fp32",
                "fp16",
                "bf16",
                "fp8-e4m3",
                "fp8-e5m2",
                "fp4-e2m1",
                "tf32",
                "int32",
                "int8",
                "int4",
                "int3",
                "int2",
                "nf4",
                "nvfp4",
                "mxfp4",
                "int16",
                "int64",
                "uint8",
                "uint16",
                "uint32",
                "uint64",
                "gguf-q4-0",
                "gguf-q5-0",
                "gguf-q8-0",
                "gguf-q4-1",
                "gguf-q5-1",
                "gguf-q4-k",
                "gguf-q5-k",
                "gguf-q6-k",
                "gguf-q2-k",
                "gguf-q3-k",
                "ggml-iq4-literal-codebook",
                "gguf-iq4-nl",
                "gguf-iq4-xs",
                "ggml-iq2-xxs-grid",
                "ggml-iq2-xs-grid",
                "ggml-iq2-s-grid",
                "ggml-iq3-xxs-grid",
                "ggml-iq3-s-grid",
                "ggml-iq1-grid",
                "ggml-iq-sign-mask",
                "gguf-iq2-xxs",
                "gguf-iq2-xs",
                "gguf-iq2-s",
                "gguf-iq3-xxs",
                "gguf-iq3-s",
                "gguf-iq1-s",
                "gguf-iq1-m",
                "ggml-q1-literal-codebook",
                "gguf-q1-0",
                "gguf-q2-0",
                "gguf-tq2-0",
            ]
        );
        // Identities appended later (the MLX entries from ordinal 60) leave these where they are.
        assert_eq!(
            &crate::STANDARD_FORMAT_ALIASES[53..60],
            &[
                "ggml-tq1-literal-grid",
                "gguf-tq1-0",
                "ggml-fp4-literal-codebook",
                "ggml-mxfp4-scale-codebook",
                "ggml-nvfp4-scale-codebook",
                "gguf-mxfp4",
                "gguf-nvfp4",
            ]
        );
    }
    #[test]
    fn q1_q2_tq2_real_map_shape_caps_roles_and_containment_refuse_precisely() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for name in ["gguf-q1-0", "gguf-q2-0", "gguf-tq2-0"] {
            let storage = reference(&registry, name);
            let original = registry
                .resolve_block_storage(&storage)
                .expect("body")
                .draft
                .as_ref()
                .clone();
            let BlockCodes::Integer { bits, .. } = &original.codes else {
                panic!("integer map")
            };
            let bits = *bits;
            let exact = BlockProfileLimits {
                elements: original.block_elements,
                bytes: original.block_bytes,
                code_bit_positions: original.block_elements * u64::from(bits),
                ..BlockProfileLimits::default()
            };
            BlockStorageSemantics::validate(original.clone(), &registry, exact)
                .expect("exact three geometry caps");
            for (limits, expected) in [
                (
                    BlockProfileLimits {
                        elements: exact.elements - 1,
                        ..exact
                    },
                    BlockProfileDefect::ElementLimit,
                ),
                (
                    BlockProfileLimits {
                        bytes: exact.bytes - 1,
                        ..exact
                    },
                    BlockProfileDefect::BlockByteLimit,
                ),
                (
                    BlockProfileLimits {
                        code_bit_positions: exact.code_bit_positions - 1,
                        ..exact
                    },
                    BlockProfileDefect::CodeBitPositionLimit,
                ),
                (
                    BlockProfileLimits {
                        elements: 0,
                        ..exact
                    },
                    BlockProfileDefect::ElementLimit,
                ),
                (
                    BlockProfileLimits { bytes: 0, ..exact },
                    BlockProfileDefect::BlockByteLimit,
                ),
                (
                    BlockProfileLimits {
                        code_bit_positions: 0,
                        ..exact
                    },
                    BlockProfileDefect::CodeBitPositionLimit,
                ),
            ] {
                assert!(
                    matches!(BlockStorageSemantics::validate(original.clone(), &registry, limits),
                    Err(NumericError::BlockProfile(actual)) if actual == expected),
                    "{name} {expected:?}"
                );
            }
            for (mutation, expected) in [
                (0, BlockProfileDefect::MapShapeMismatch),
                (1, BlockProfileDefect::MapShapeMismatch),
                (2, BlockProfileDefect::MapShapeMismatch),
                (3, BlockProfileDefect::MapShapeMismatch),
                (4, BlockProfileDefect::BitPositionOutOfBounds),
                (5, BlockProfileDefect::DuplicateBitPosition),
                (6, BlockProfileDefect::ScaleCodeOverlap),
            ] {
                let mut changed = original.clone();
                let BlockScaleField::ContiguousF16 { offset } = &changed.scale_field else {
                    panic!("contiguous scale")
                };
                let offset = *offset;
                let BlockCodes::Integer { bit_positions, .. } = &mut changed.codes else {
                    panic!("integer map")
                };
                match mutation {
                    0 => {
                        bit_positions[0].pop();
                    }
                    1 => bit_positions[0].push(17),
                    2 => {
                        bit_positions.pop();
                    }
                    3 => bit_positions.push(vec![16; usize::from(bits)]),
                    4 => bit_positions[0][0] = (original.block_bytes * 8) as u32,
                    5 => bit_positions[1][0] = bit_positions[0][0],
                    6 => bit_positions[0][0] = (offset * 8) as u32,
                    _ => panic!("known mutation"),
                }
                assert!(
                    matches!(BlockStorageSemantics::validate(changed, &registry, exact),
                    Err(NumericError::BlockProfile(actual)) if actual == expected),
                    "{name} mutation {mutation}"
                );
            }
            let mut changed = original.clone();
            changed.roles = NumericRoleSet::new(&[NumericRole::Compute]).expect("different role");
            assert!(matches!(
                BlockStorageSemantics::validate(changed, &registry, exact),
                Err(NumericError::BlockProfile(BlockProfileDefect::RoleMismatch))
            ));
            let mut changed = original;
            changed.output = changed.scale.clone();
            assert!(matches!(
                BlockStorageSemantics::validate(changed, &registry, exact),
                Err(NumericError::BlockProfile(
                    BlockProfileDefect::ReferenceAssociation
                ))
            ));
        }
    }

    #[test]
    fn q1_full_literal_body_kind_and_real_two_lane_table_refuse_before_decode() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = reference(&registry, "gguf-q1-0");
        let original = registry
            .resolve_block_storage(&storage)
            .expect("body")
            .draft
            .as_ref()
            .clone();
        let book = reference(&registry, "ggml-q1-literal-codebook");
        let empty = NumericRegistry::new();
        assert!(
            matches!(BlockStorageSemantics::validate(original.clone(), &empty,
            BlockProfileLimits::default()), Err(NumericError::UnknownSemantic { id }) if id.as_ref() == book.id())
        );
        let mut wrong_kind = original.clone();
        wrong_kind.reconstruction = BlockReconstruction::ExactF16LiteralLookup {
            codebook: reference(&registry, "fp16"),
        };
        assert!(matches!(
            BlockStorageSemantics::validate(wrong_kind, &registry, BlockProfileLimits::default()),
            Err(NumericError::SemanticKindMismatch {
                expected: SemanticKind::LiteralCodebook,
                found: SemanticKind::NumericFormat,
                ..
            })
        ));
        let mut foreign = NumericRegistry::new();
        for name in ["int8", "fp16", "fp32"] {
            foreign
                .register(
                    registry
                        .resolve(reference(&registry, name).id())
                        .expect("dependency")
                        .clone(),
                )
                .expect("original numeric dependency");
        }
        let int8 = reference(&foreign, "int8");
        let body = foreign
            .validate_literal_codebook(
                crate::LiteralCodebookDraft {
                    element: crate::ElementType::Integer(crate::IntegerType::new(
                        int8.id().clone(),
                    )),
                    storage: Some(int8),
                    entries: 2,
                    lanes: 2,
                    raw_little_endian: vec![255, 1, 255, 1],
                    roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("storage role"),
                },
                crate::LiteralCodebookLimits::default(),
            )
            .expect("real valid two-lane table");
        let entry = RegisteredSemantic::new(book.id().clone(), SemanticBody::LiteralCodebook(body));
        let changed = RegisteredSemanticRef::of(&entry).expect("changed complete reference");
        assert_eq!(
            entry.body_hash().expect("actual two-lane hash").digest(),
            &[
                0xfe, 0x5a, 0x97, 0x11, 0x0d, 0x2c, 0xf9, 0x10, 0x75, 0xf8, 0x01, 0x15, 0x20, 0xd1,
                0x81, 0xc1, 0x55, 0x53, 0x52, 0x75, 0x22, 0x1c, 0xa4, 0x27, 0x33, 0x5d, 0x2d, 0x18,
                0xdf, 0x45, 0x51, 0xb7
            ]
        );
        foreign
            .register(entry)
            .expect("genuine changed table registration");
        let mut changed_draft = original.clone();
        changed_draft.reconstruction =
            BlockReconstruction::ExactF16LiteralLookup { codebook: changed };
        assert!(matches!(
            BlockStorageSemantics::validate(changed_draft, &foreign, BlockProfileLimits::default()),
            Err(NumericError::BlockProfile(
                BlockProfileDefect::ReferenceAssociation
            ))
        ));
        assert!(matches!(BlockStorageSemantics::validate(original, &foreign,
            BlockProfileLimits::default()), Err(NumericError::SemanticBodyConflict { id }) if id.as_ref() == book.id()));
        let bytes = include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0.blocks");
        let mut output = [0xdead_beef; 128];
        let mut usage = budget(1, 18, 128);
        let before = usage;
        assert!(matches!(
            decode_block(
                &empty,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut usage
            ),
            Err(NumericError::UnknownSemantic { .. })
        ));
        assert_eq!(usage, before);
        assert_eq!(output, [0xdead_beef; 128]);
    }

    #[test]
    fn q1_q2_tq2_mixed_budget_ranges_order_and_overflow_keep_outputs_atomic() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let cases = [
            (
                "gguf-q1-0",
                18_usize,
                128_usize,
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0.blocks").as_slice(),
            ),
            (
                "gguf-q2-0",
                18,
                64,
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0.blocks").as_slice(),
            ),
            (
                "gguf-tq2-0",
                66,
                256,
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0.blocks").as_slice(),
            ),
        ];
        let mut usage = budget(3, 102, 448);
        for (name, block_bytes, elements, bytes) in cases {
            let storage = reference(&registry, name);
            let mut output = vec![0xdead_beef; elements];
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("mixed family");
            for (limits, expected) in [
                (
                    BlockDecodeLimits {
                        blocks: 0,
                        input_bytes: block_bytes as u64,
                        output_elements: elements as u64,
                    },
                    BlockDecodeDefect::BlockLimit,
                ),
                (
                    BlockDecodeLimits {
                        blocks: 1,
                        input_bytes: block_bytes as u64 - 1,
                        output_elements: elements as u64,
                    },
                    BlockDecodeDefect::InputByteLimit,
                ),
                (
                    BlockDecodeLimits {
                        blocks: 1,
                        input_bytes: block_bytes as u64,
                        output_elements: elements as u64 - 1,
                    },
                    BlockDecodeDefect::OutputElementLimit,
                ),
                (
                    BlockDecodeLimits {
                        blocks: 1,
                        input_bytes: 0,
                        output_elements: elements as u64,
                    },
                    BlockDecodeDefect::InputByteLimit,
                ),
                (
                    BlockDecodeLimits {
                        blocks: 1,
                        input_bytes: block_bytes as u64,
                        output_elements: 0,
                    },
                    BlockDecodeDefect::OutputElementLimit,
                ),
            ] {
                let mut denied = BlockDecodeBudget::new(limits);
                let before = denied;
                output.fill(0xdead_beef);
                assert!(
                    matches!(decode_block(&registry, &storage, BlockInput { bytes,
                    offset: 0, order: ScalarByteOrder::Little }, &mut output, &mut denied),
                    Err(NumericError::BlockDecode(actual)) if actual == expected)
                );
                assert_eq!(denied, before);
                assert!(output.iter().all(|word| *word == 0xdead_beef));
            }
            for (input, length, expected) in [
                (
                    BlockInput {
                        bytes: &bytes[..block_bytes - 1],
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    elements,
                    BlockDecodeDefect::RangeOutOfBounds,
                ),
                (
                    BlockInput {
                        bytes,
                        offset: u64::MAX,
                        order: ScalarByteOrder::Little,
                    },
                    elements,
                    BlockDecodeDefect::RangeOverflow,
                ),
                (
                    BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Big,
                    },
                    elements,
                    BlockDecodeDefect::OrderMismatch,
                ),
                (
                    BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    elements - 1,
                    BlockDecodeDefect::OutputLengthMismatch,
                ),
            ] {
                let mut denied = budget(1, block_bytes as u64, elements as u64);
                let before = denied;
                let mut untouched = vec![0xdead_beef; length];
                assert!(
                    matches!(decode_block(&registry, &storage, input, &mut untouched, &mut denied),
                    Err(NumericError::BlockDecode(actual)) if actual == expected)
                );
                assert_eq!(denied, before);
                assert!(untouched.iter().all(|word| *word == 0xdead_beef));
            }
            let mut overflowing = budget(u64::MAX, u64::MAX, u64::MAX);
            overflowing.blocks = u64::MAX;
            let before = overflowing;
            output.fill(0xdead_beef);
            assert!(matches!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little
                    },
                    &mut output,
                    &mut overflowing
                ),
                Err(NumericError::BlockDecode(
                    BlockDecodeDefect::CounterOverflow
                ))
            ));
            assert_eq!(overflowing, before);
            assert!(output.iter().all(|word| *word == 0xdead_beef));
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (3, 102, 448)
        );
        let before = usage;
        let storage = reference(&registry, "gguf-q1-0");
        let mut output = [0xdead_beef; 128];
        assert!(matches!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: cases[0].3,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut usage
            ),
            Err(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        ));
        assert_eq!(usage, before);
        assert_eq!(output, [0xdead_beef; 128]);
    }
}

#[cfg(test)]
mod literal_tests {
    use super::*;
    #[test]
    fn all_literal_iq4_special_and_finite_words_match_independent_bits() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 26,
            input_bytes: 2002,
            output_elements: 3744,
        });
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-3e00.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-3e00.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-0000.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-0000.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-8000.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-8000.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-0001.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-0001.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-8001.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-8001.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-03ff.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-03ff.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-0400.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-0400.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7bff.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7bff.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-fbff.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-fbff.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7c00.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7c00.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-fc00.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-fc00.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7e01.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7e01.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7c01.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-nl-7c01.expected-f32le");
        let mut output = [0xdead_beef; 32];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-3e00.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-3e00.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-0000.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-0000.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-8000.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-8000.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-0001.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-0001.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-8001.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-8001.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-03ff.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-03ff.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-0400.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-0400.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7bff.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7bff.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-fbff.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-fbff.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7c00.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7c00.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-fc00.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-fc00.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7e01.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7e01.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-xs").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7c01.block");
        let expected =
            include_bytes!("../tests/fixtures/registered-literal/iq4-xs-7c01.expected-f32le");
        let mut output = [0xdead_beef; 256];
        let result = decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("physical block");
        let words: Vec<u32> = expected
            .as_chunks::<4>().0.iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(result.bits(), words);
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (26, 2002, 3744)
        );
    }
    #[test]
    fn old_and_literal_reads_share_atomic_budget_and_output_refusals() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let old = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q8-0").expect("old ID"))
                .expect("old body"),
        )
        .expect("old reference");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-iq4-nl").expect("ID"))
                .expect("body"),
        )
        .expect("reference");
        let bytes = include_bytes!("../tests/fixtures/registered-literal/iq4-nl-3e00.block");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 2,
            input_bytes: 52,
            output_elements: 64,
        });
        let mut output = [0; 32];
        decode_block(
            &registry,
            &old,
            BlockInput {
                bytes: &[0; 34],
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("old read");
        decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("literal read");
        output.fill(0xdead_beef);
        assert!(matches!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut budget
            ),
            Err(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        ));
        assert_eq!(output, [0xdead_beef; 32]);
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 52, 64)
        );
    }
    fn table(registry: &mut NumericRegistry, name: &str, values: Vec<u8>) -> RegisteredSemanticRef {
        let id = standard_alias(registry, "int8").expect("I8 ID");
        let storage = RegisteredSemanticRef::of(registry.resolve(&id).expect("I8 body"))
            .expect("I8 reference");
        let body = registry
            .validate_literal_codebook(
                crate::LiteralCodebookDraft {
                    element: crate::ElementType::Integer(crate::IntegerType::new(id)),
                    storage: Some(storage),
                    entries: values.len() as u64,
                    lanes: 1,
                    raw_little_endian: values,
                    roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                },
                crate::LiteralCodebookLimits::default(),
            )
            .expect("literal body");
        let entry = RegisteredSemantic::new(
            RegisteredSemanticId::new(
                SemanticNamespace::new("numeric").expect("namespace"),
                SemanticName::new(name).expect("name"),
                SemanticVersion::new(1),
                crate::literal_codebook_schema_hash().expect("schema"),
            ),
            SemanticBody::LiteralCodebook(body),
        );
        let reference = RegisteredSemanticRef::of(&entry).expect("table reference");
        registry.register(entry).expect("table registration");
        reference
    }
    fn one_row(
        registry: &NumericRegistry,
        codebook: RegisteredSemanticRef,
        bits: u8,
        transform: IntegerCodeTransform,
    ) -> BlockStorageDraft {
        BlockStorageDraft {
            block_elements: 1,
            block_bytes: 4,
            wire_order: ScalarByteOrder::Little,
            codes: BlockCodes::Integer {
                bits: 1,
                transform: IntegerCodeTransform::UnsignedBias(0),
                bit_positions: vec![vec![16]],
            },
            scale_field: BlockScaleField::ContiguousF16 { offset: 0 },
            scale: RegisteredSemanticRef::of(
                registry
                    .resolve(&standard_alias(registry, "fp16").expect("scale ID"))
                    .expect("scale"),
            )
            .expect("scale reference"),
            output: RegisteredSemanticRef::of(
                registry
                    .resolve(&standard_alias(registry, "fp32").expect("output ID"))
                    .expect("output"),
            )
            .expect("output reference"),
            reconstruction: BlockReconstruction::ExactF16MappedLiteralLookup {
                codebook,
                multipliers: BlockIntegerParameters {
                    bits,
                    transform,
                    bit_positions: vec![(0..u32::from(bits)).map(|bit| 24 + bit).collect()],
                    output_parameters: vec![0],
                },
            },
            roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
        }
    }
    #[test]
    fn literal_magnitudes_bound_actual_generic_stages_and_zero_specials() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        for (ordinal, values, scale, raw, expected) in [
            (0, vec![1, 1], 0x7c00_u16, 32_u8, 0x7fc0_0000),
            (1, vec![0, 0], 0x7c00, 33, 0x7fc0_0000),
            (2, vec![0, 0], 0xfc00, 31, 0x7fc0_0000),
            (3, vec![0, 0], 0x8000, 31, 0),
            (4, vec![255, 255], 0, 31, 0),
            (5, vec![128, 128], 1, 0, 0x3980_0000),
            (6, vec![128, 128], 0x7bff, 0, 0x4d7f_e000),
        ] {
            let book = table(&mut registry, &format!("generic-table-{ordinal}"), values);
            let draft = one_row(&registry, book, 6, IntegerCodeTransform::UnsignedBias(32));
            let body =
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .expect("bounded formula");
            let entry = RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    SemanticNamespace::new("numeric").expect("namespace"),
                    SemanticName::new(&format!("generic-block-{ordinal}")).expect("name"),
                    SemanticVersion::new(1),
                    block_schema_hash(body.reconstruction()).expect("schema"),
                ),
                SemanticBody::BlockStorage(body),
            );
            let reference = RegisteredSemanticRef::of(&entry).expect("reference");
            registry.register(entry).expect("register");
            let [low, high] = scale.to_le_bytes();
            let bytes = [low, high, 0, raw];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: 1,
                input_bytes: 4,
                output_elements: 1,
            });
            let mut result = [0xdead_beef];
            assert_eq!(
                decode_block(
                    &registry,
                    &reference,
                    BlockInput {
                        bytes: &bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little
                    },
                    &mut result,
                    &mut budget
                )
                .expect("stages")
                .bits(),
                &[expected]
            );
        }
        let book = table(&mut registry, "over-bound-table", vec![17, 17]);
        let exact_one_over = one_row(
            &registry,
            book.clone(),
            8,
            IntegerCodeTransform::UnsignedBias(14),
        );
        assert!(matches!(
            BlockStorageSemantics::validate(
                exact_one_over,
                &registry,
                BlockProfileLimits::default()
            ),
            Err(NumericError::BlockProfile(
                BlockProfileDefect::ExactMultiplierLimit
            ))
        ));
        let draft = one_row(&registry, book, 8, IntegerCodeTransform::UnsignedBias(0));
        assert!(matches!(
            BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default()),
            Err(NumericError::BlockProfile(
                BlockProfileDefect::ExactMultiplierLimit
            ))
        ));
    }
    #[test]
    fn lookup_schema_shape_and_full_table_body_refusals_precede_counters() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let id = standard_alias(&registry, "gguf-iq4-xs").expect("ID");
        let storage =
            RegisteredSemanticRef::of(registry.resolve(&id).expect("entry")).expect("reference");
        let original = registry.resolve_block_storage(&storage).expect("body");
        let mut wrong_transform = (*original.draft).clone();
        let BlockCodes::Integer { transform, .. } = &mut wrong_transform.codes else {
            panic!("integer draft")
        };
        *transform = IntegerCodeTransform::UnsignedBias(1);
        assert!(matches!(
            BlockStorageSemantics::validate(
                wrong_transform,
                &registry,
                BlockProfileLimits::default()
            ),
            Err(NumericError::BlockProfile(
                BlockProfileDefect::ReferenceAssociation
            ))
        ));
        let mut wrong_kind = (*original.draft).clone();
        if let BlockReconstruction::ExactF16MappedLiteralLookup { codebook, .. } =
            &mut wrong_kind.reconstruction
        {
            *codebook = storage.clone();
        }
        assert!(matches!(
            BlockStorageSemantics::validate(wrong_kind, &registry, BlockProfileLimits::default()),
            Err(NumericError::SemanticKindMismatch {
                expected: SemanticKind::LiteralCodebook,
                found: SemanticKind::BlockStorage,
                ..
            })
        ));
        let mut foreign = NumericRegistry::with_standard_formats().expect("foreign");
        let changed_ref = table(&mut foreign, "changed-table", vec![0; 16]);
        let changed_book = foreign
            .resolve_literal_codebook(&changed_ref)
            .expect("changed table")
            .clone();
        let book_id = standard_alias(&registry, "ggml-iq4-literal-codebook").expect("book ID");
        let changed_entry =
            RegisteredSemantic::new(book_id, SemanticBody::LiteralCodebook(changed_book));
        let changed_ref =
            RegisteredSemanticRef::of(&changed_entry).expect("changed full reference");
        let mut changed = (*original.draft).clone();
        if let BlockReconstruction::ExactF16MappedLiteralLookup { codebook, .. } =
            &mut changed.reconstruction
        {
            *codebook = changed_ref;
        }
        assert!(matches!(
            BlockStorageSemantics::validate(changed, &registry, BlockProfileLimits::default()),
            Err(NumericError::SemanticBodyConflict { .. })
        ));
        let mut target = NumericRegistry::with_standard_formats().expect("target");
        let wrong = RegisteredSemantic::new(
            RegisteredSemanticId::new(
                SemanticNamespace::new("numeric").expect("namespace"),
                SemanticName::new("wrong-lookup-schema").expect("name"),
                SemanticVersion::new(1),
                block_schema_hash(&BlockReconstruction::ExactF16IntegerProduct).expect("schema1"),
            ),
            SemanticBody::BlockStorage(original.clone()),
        );
        assert!(matches!(
            target.register(wrong),
            Err(NumericError::SemanticHashConflict { .. })
        ));
    }
}

#[cfg(test)]
mod grid_boundary_tests {
    use super::*;
    fn storage(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("ID"))
                .expect("entry"),
        )
        .expect("reference")
    }
    #[test]
    fn every_observed_grid_cap_accepts_exactly_and_refuses_one_lower_and_zero() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for (name, counts) in [
            ("gguf-iq2-xxs", [32, 256, 256, 16, 40, 256, 768, 512, 1624]),
            ("gguf-iq2-xs", [32, 288, 256, 16, 48, 288, 768, 512, 1696]),
            ("gguf-iq2-s", [32, 320, 256, 16, 272, 320, 512, 256, 1728]),
            ("gguf-iq3-xxs", [64, 512, 256, 16, 40, 256, 768, 512, 1912]),
            ("gguf-iq3-s", [64, 576, 256, 16, 264, 288, 512, 256, 1976]),
            ("gguf-iq1-s", [32, 352, 256, 16, 16, 32, 512, 256, 1216]),
            ("gguf-iq1-m", [32, 352, 256, 16, 48, 80, 512, 256, 1296]),
        ] {
            let reference = storage(&registry, name);
            let original = registry.resolve_block_storage(&reference).expect("body");
            for (slot, observed) in counts.into_iter().enumerate() {
                for cap in [observed, observed - 1, 0] {
                    let mut limits = BlockProfileLimits::default();
                    let selected = &mut limits.grid;
                    let (target, defect) = match slot {
                        0 => (
                            &mut selected.index_fields,
                            BlockProfileDefect::GridIndexFieldLimit,
                        ),
                        1 => (
                            &mut selected.index_bit_positions,
                            BlockProfileDefect::GridIndexBitLimit,
                        ),
                        2 => (
                            &mut selected.output_lanes,
                            BlockProfileDefect::GridOutputLaneLimit,
                        ),
                        3 => (
                            &mut selected.scale_bit_positions,
                            BlockProfileDefect::GridScaleBitLimit,
                        ),
                        4 => (
                            &mut selected.auxiliary_fields,
                            BlockProfileDefect::GridAuxiliaryFieldLimit,
                        ),
                        5 => (
                            &mut selected.auxiliary_bit_positions,
                            BlockProfileDefect::GridAuxiliaryBitLimit,
                        ),
                        6 => (
                            &mut selected.auxiliary_assignments,
                            BlockProfileDefect::GridAuxiliaryAssignmentLimit,
                        ),
                        7 => (
                            &mut selected.table_lookups,
                            BlockProfileDefect::GridLookupLimit,
                        ),
                        8 => (
                            &mut selected.descriptor_items,
                            BlockProfileDefect::GridDescriptorLimit,
                        ),
                        _ => panic!("nine descriptor caps"),
                    };
                    *target = cap;
                    let result = BlockStorageSemantics::validate(
                        (*original.draft).clone(),
                        &registry,
                        limits,
                    );
                    if cap == observed {
                        assert!(result.is_ok(), "{name}/{slot}/{cap}");
                    } else {
                        assert_eq!(result.err(), Some(profile(defect)), "{name}/{slot}/{cap}");
                    }
                }
            }
        }
    }
    #[test]
    fn old_and_grid_calls_share_budget_and_late_refusal_preserves_output() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let old = storage(&registry, "gguf-q4-0");
        let grid = storage(&registry, "gguf-iq2-xxs");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 2,
            input_bytes: 84,
            output_elements: 288,
        });
        let mut old_output = [0xdead_beef; 32];
        decode_block(
            &registry,
            &old,
            BlockInput {
                bytes: &[0; 18],
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut old_output,
            &mut budget,
        )
        .expect("old call");
        let mut grid_output = [0xdead_beef; 256];
        decode_block(
            &registry,
            &grid,
            BlockInput {
                bytes: &[0; 66],
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut grid_output,
            &mut budget,
        )
        .expect("grid call");
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 84, 288)
        );
        let before = budget;
        let mut sentinel = [0xdead_beef; 32];
        assert_eq!(
            decode_block(
                &registry,
                &old,
                BlockInput {
                    bytes: &[0; 18],
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut sentinel,
                &mut budget
            )
            .err(),
            Some(NumericError::BlockDecode(BlockDecodeDefect::BlockLimit))
        );
        assert_eq!(budget, before);
        assert_eq!(sentinel, [0xdead_beef; 32]);
    }
}
#[cfg(test)]
mod grid_shape_refusal_tests {
    use super::*;
    struct ShapeCase {
        mutate: fn(&mut BlockStorageDraft),
        defect: BlockProfileDefect,
    }
    #[test]
    fn malformed_grid_rows_selectors_and_cross_field_bits_refuse_precisely() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let id = standard_alias(&registry, "gguf-iq2-xxs").expect("ID");
        let reference =
            RegisteredSemanticRef::of(registry.resolve(&id).expect("entry")).expect("reference");
        let body = registry.resolve_block_storage(&reference).expect("body");
        let cases = [
            ShapeCase {
                mutate: |draft| {
                    let BlockCodes::Grid {
                        index_bit_positions,
                        ..
                    } = &mut draft.codes
                    else {
                        panic!("grid")
                    };
                    index_bit_positions[0].pop();
                },
                defect: BlockProfileDefect::MapShapeMismatch,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockCodes::Grid { output_lanes, .. } = &mut draft.codes else {
                        panic!("grid")
                    };
                    output_lanes[0].lane = 8;
                },
                defect: BlockProfileDefect::MapShapeMismatch,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockCodes::Grid { output_lanes, .. } = &mut draft.codes else {
                        panic!("grid")
                    };
                    output_lanes[0].index_field = 64;
                },
                defect: BlockProfileDefect::MapShapeMismatch,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockCodes::Grid {
                        index_bit_positions,
                        ..
                    } = &mut draft.codes
                    else {
                        panic!("grid")
                    };
                    index_bit_positions[0][0] = 0;
                },
                defect: BlockProfileDefect::DuplicateBitPosition,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockCodes::Grid {
                        index_bit_positions,
                        ..
                    } = &mut draft.codes
                    else {
                        panic!("grid")
                    };
                    index_bit_positions[0][0] = 528;
                },
                defect: BlockProfileDefect::BitPositionOutOfBounds,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockReconstruction::ExactF16Grid {
                        multiplier: BlockGridMultiplier::Odd { parameters: odd },
                        ..
                    } = &mut draft.reconstruction
                    else {
                        panic!("grid")
                    };
                    odd.bit_positions[0].pop();
                },
                defect: BlockProfileDefect::ParameterMapShape,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockReconstruction::ExactF16Grid {
                        multiplier: BlockGridMultiplier::Odd { parameters: odd },
                        ..
                    } = &mut draft.reconstruction
                    else {
                        panic!("grid")
                    };
                    odd.output_parameters.pop();
                },
                defect: BlockProfileDefect::ParameterMapShape,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockReconstruction::ExactF16Grid {
                        signs: BlockGridSigns::MaskLookup(mask),
                        ..
                    } = &mut draft.reconstruction
                    else {
                        panic!("mask")
                    };
                    mask.indices.bit_positions[0].pop();
                },
                defect: BlockProfileDefect::ParameterMapShape,
            },
            ShapeCase {
                mutate: |draft| {
                    let BlockReconstruction::ExactF16Grid {
                        signs: BlockGridSigns::MaskLookup(mask),
                        ..
                    } = &mut draft.reconstruction
                    else {
                        panic!("mask")
                    };
                    mask.output_bits[0] = 8;
                },
                defect: BlockProfileDefect::ParameterIndexOutOfBounds,
            },
            ShapeCase {
                mutate: |draft| {
                    draft.scale_field = BlockScaleField::MappedF16 {
                        bit_positions: [0; 16],
                    };
                },
                defect: BlockProfileDefect::DuplicateBitPosition,
            },
            ShapeCase {
                mutate: |draft| {
                    draft.roles = NumericRoleSet::new(&[NumericRole::Compute]).expect("role");
                },
                defect: BlockProfileDefect::RoleMismatch,
            },
        ];
        for case in cases {
            let mut changed = (*body.draft).clone();
            (case.mutate)(&mut changed);
            assert_eq!(
                BlockStorageSemantics::validate(changed, &registry, BlockProfileLimits::default())
                    .err(),
                Some(profile(case.defect))
            );
        }
    }
}

#[cfg(test)]
mod generic_grid_stage_tests {
    use super::*;
    fn reference(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("scalar ID"))
                .expect("scalar body"),
        )
        .expect("full ref")
    }
    fn identity(name: &str, schema: tenta_core_types::ContentHash) -> RegisteredSemanticId {
        RegisteredSemanticId::new(
            SemanticNamespace::new("numeric").expect("namespace"),
            SemanticName::new(name).expect("name"),
            SemanticVersion::new(1),
            schema,
        )
    }
    #[test]
    fn admitted_custom_zero_fraction_sign_special_and_whole_table_bound_controls() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        {
            let book = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: crate::ElementType::Integer(crate::IntegerType::new(
                            standard_alias(&registry, "uint8").expect("u8"),
                        )),
                        storage: Some(reference(&registry, "uint8")),
                        entries: 2,
                        lanes: 1,
                        raw_little_endian: vec![0, 1],
                        roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("typed custom book");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-zero-shift-table",
                    crate::literal_codebook_schema_hash().expect("literal schema"),
                ),
                SemanticBody::LiteralCodebook(book),
            );
            assert_eq!(
                entry.body_hash().expect("book full body").digest(),
                &[
                    236, 54, 61, 117, 47, 103, 230, 146, 34, 73, 23, 171, 136, 213, 212, 36, 200,
                    49, 169, 98, 13, 210, 117, 44, 17, 155, 5, 107, 66, 244, 123, 159
                ]
            );
            let book = RegisteredSemanticRef::of(&entry).expect("book reference");
            registry.register(entry).expect("book registration");
            let reconstruction = BlockReconstruction::ExactF16Grid {
                codebook: book,
                multiplier: BlockGridMultiplier::Odd {
                    parameters: BlockIntegerParameters {
                        bits: 1,
                        transform: IntegerCodeTransform::UnsignedBias(0),
                        bit_positions: vec![vec![17]],
                        output_parameters: vec![0],
                    },
                },
                scale_denominator_log2: 3,
                shift: BlockGridShift::OneEighth {
                    bit_positions: vec![18],
                    output_parameters: vec![0],
                },
                signs: BlockGridSigns::Direct {
                    bit_positions: vec![19],
                    output_parameters: vec![0],
                },
            };
            let draft = BlockStorageDraft {
                block_elements: 1,
                block_bytes: 3,
                wire_order: ScalarByteOrder::Little,
                codes: BlockCodes::Grid {
                    index_bits: 1,
                    index_bit_positions: vec![vec![16]],
                    output_lanes: vec![BlockGridLane {
                        index_field: 0,
                        lane: 0,
                    }],
                },
                scale_field: BlockScaleField::ContiguousF16 { offset: 0 },
                scale: reference(&registry, "fp16"),
                output: reference(&registry, "fp32"),
                reconstruction: reconstruction.clone(),
                roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
            };
            let body =
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .expect("bounded generic body");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-zero-shift",
                    block_schema_hash(&reconstruction).expect("schema5"),
                ),
                SemanticBody::BlockStorage(body),
            );
            assert_eq!(
                entry.body_hash().expect("block full body").digest(),
                &[
                    38, 244, 114, 64, 215, 105, 14, 76, 5, 168, 102, 88, 63, 188, 47, 142, 190, 57,
                    203, 243, 22, 209, 112, 12, 69, 127, 50, 145, 55, 200, 85, 153
                ]
            );
            let storage = RegisteredSemanticRef::of(&entry).expect("block reference");
            registry.register(entry).expect("block registration");
            let cases: &[(&[u8], u32)] = &[
                (&[0, 0, 2], 0x00000000),
                (&[0, 0, 6], 0x80000000),
                (&[0, 0, 10], 0x80000000),
                (&[0, 0, 14], 0x00000000),
                (&[0, 0, 3], 0x00000000),
                (&[0, 0, 7], 0x00000000),
                (&[0, 0, 11], 0x80000000),
                (&[0, 0, 15], 0x80000000),
                (&[0, 128, 2], 0x80000000),
                (&[0, 128, 6], 0x00000000),
                (&[0, 128, 10], 0x00000000),
                (&[0, 128, 14], 0x80000000),
                (&[0, 128, 3], 0x80000000),
                (&[0, 128, 7], 0x80000000),
                (&[0, 128, 11], 0x00000000),
                (&[0, 128, 15], 0x00000000),
                (&[1, 0, 2], 0x31400000),
                (&[1, 0, 6], 0xb1400000),
                (&[1, 0, 10], 0xb1400000),
                (&[1, 0, 14], 0x31400000),
                (&[1, 0, 3], 0x32d80000),
                (&[1, 0, 7], 0x32a80000),
                (&[1, 0, 11], 0xb2d80000),
                (&[1, 0, 15], 0xb2a80000),
                (&[1, 128, 2], 0xb1400000),
                (&[1, 128, 6], 0x31400000),
                (&[1, 128, 10], 0x31400000),
                (&[1, 128, 14], 0xb1400000),
                (&[1, 128, 3], 0xb2d80000),
                (&[1, 128, 7], 0xb2a80000),
                (&[1, 128, 11], 0x32d80000),
                (&[1, 128, 15], 0x32a80000),
                (&[0, 124, 2], 0x7f800000),
                (&[0, 124, 6], 0xff800000),
                (&[0, 124, 10], 0xff800000),
                (&[0, 124, 14], 0x7f800000),
                (&[0, 124, 3], 0x7f800000),
                (&[0, 124, 7], 0x7f800000),
                (&[0, 124, 11], 0xff800000),
                (&[0, 124, 15], 0xff800000),
                (&[0, 252, 2], 0xff800000),
                (&[0, 252, 6], 0x7f800000),
                (&[0, 252, 10], 0x7f800000),
                (&[0, 252, 14], 0xff800000),
                (&[0, 252, 3], 0xff800000),
                (&[0, 252, 7], 0xff800000),
                (&[0, 252, 11], 0x7f800000),
                (&[0, 252, 15], 0x7f800000),
                (&[1, 124, 2], 0x7fc00000),
                (&[1, 124, 6], 0x7fc00000),
                (&[1, 124, 10], 0xffc00000),
                (&[1, 124, 14], 0xffc00000),
                (&[1, 124, 3], 0x7fc00000),
                (&[1, 124, 7], 0x7fc00000),
                (&[1, 124, 11], 0xffc00000),
                (&[1, 124, 15], 0xffc00000),
                (&[1, 254, 2], 0x7fc00000),
                (&[1, 254, 6], 0x7fc00000),
                (&[1, 254, 10], 0xffc00000),
                (&[1, 254, 14], 0xffc00000),
                (&[1, 254, 3], 0x7fc00000),
                (&[1, 254, 7], 0x7fc00000),
                (&[1, 254, 11], 0xffc00000),
                (&[1, 254, 15], 0xffc00000),
                (&[0, 62, 2], 0x3d900000),
                (&[0, 62, 6], 0xbd900000),
                (&[0, 62, 10], 0xbd900000),
                (&[0, 62, 14], 0x3d900000),
                (&[0, 62, 3], 0x3f220000),
                (&[0, 62, 7], 0x3efc0000),
                (&[0, 62, 11], 0xbf220000),
                (&[0, 62, 15], 0xbefc0000),
                (&[1, 0, 0], 0x30800000),
                (&[1, 0, 4], 0xb0800000),
            ];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: cases.len() as u64,
                input_bytes: cases.len() as u64 * 3,
                output_elements: cases.len() as u64,
            });
            for (physical, expected) in cases {
                let mut output = [0xdead_beef];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: physical,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut budget,
                )
                .expect("generic literal stage");
                assert_eq!(output, [*expected]);
            }
        }
        {
            let book = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: crate::ElementType::Integer(crate::IntegerType::new(
                            standard_alias(&registry, "uint8").expect("u8"),
                        )),
                        storage: Some(reference(&registry, "uint8")),
                        entries: 2,
                        lanes: 1,
                        raw_little_endian: vec![0, 25],
                        roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("typed custom book");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-fraction-table",
                    crate::literal_codebook_schema_hash().expect("literal schema"),
                ),
                SemanticBody::LiteralCodebook(book),
            );
            assert_eq!(
                entry.body_hash().expect("book full body").digest(),
                &[
                    177, 198, 212, 96, 190, 174, 251, 204, 196, 14, 235, 2, 32, 100, 55, 192, 128,
                    118, 162, 198, 157, 68, 1, 163, 17, 64, 43, 16, 127, 250, 62, 187
                ]
            );
            let book = RegisteredSemanticRef::of(&entry).expect("book reference");
            registry.register(entry).expect("book registration");
            let reconstruction = BlockReconstruction::ExactF16Grid {
                codebook: book,
                multiplier: BlockGridMultiplier::Odd {
                    parameters: BlockIntegerParameters {
                        bits: 1,
                        transform: IntegerCodeTransform::UnsignedBias(0),
                        bit_positions: vec![vec![17]],
                        output_parameters: vec![0],
                    },
                },
                scale_denominator_log2: 3,
                shift: BlockGridShift::None,
                signs: BlockGridSigns::Direct {
                    bit_positions: vec![18],
                    output_parameters: vec![0],
                },
            };
            let draft = BlockStorageDraft {
                block_elements: 1,
                block_bytes: 3,
                wire_order: ScalarByteOrder::Little,
                codes: BlockCodes::Grid {
                    index_bits: 1,
                    index_bit_positions: vec![vec![16]],
                    output_lanes: vec![BlockGridLane {
                        index_field: 0,
                        lane: 0,
                    }],
                },
                scale_field: BlockScaleField::ContiguousF16 { offset: 0 },
                scale: reference(&registry, "fp16"),
                output: reference(&registry, "fp32"),
                reconstruction: reconstruction.clone(),
                roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
            };
            let body =
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .expect("bounded generic body");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-fraction",
                    block_schema_hash(&reconstruction).expect("schema5"),
                ),
                SemanticBody::BlockStorage(body),
            );
            assert_eq!(
                entry.body_hash().expect("block full body").digest(),
                &[
                    202, 208, 219, 130, 87, 106, 191, 134, 169, 225, 53, 250, 96, 207, 55, 18, 199,
                    217, 210, 104, 231, 98, 214, 67, 38, 201, 195, 212, 85, 89, 169, 45
                ]
            );
            let storage = RegisteredSemanticRef::of(&entry).expect("block reference");
            registry.register(entry).expect("block registration");
            let cases: &[(&[u8], u32)] = &[
                (&[0, 0, 2], 0x00000000),
                (&[0, 0, 6], 0x80000000),
                (&[0, 0, 3], 0x00000000),
                (&[0, 0, 7], 0x80000000),
                (&[0, 128, 2], 0x80000000),
                (&[0, 128, 6], 0x00000000),
                (&[0, 128, 3], 0x80000000),
                (&[0, 128, 7], 0x00000000),
                (&[1, 0, 2], 0x00000000),
                (&[1, 0, 6], 0x80000000),
                (&[1, 0, 3], 0x35160000),
                (&[1, 0, 7], 0xb5160000),
                (&[1, 128, 2], 0x80000000),
                (&[1, 128, 6], 0x00000000),
                (&[1, 128, 3], 0xb5160000),
                (&[1, 128, 7], 0x35160000),
                (&[0, 124, 2], 0x7fc00000),
                (&[0, 124, 6], 0xffc00000),
                (&[0, 124, 3], 0x7f800000),
                (&[0, 124, 7], 0xff800000),
                (&[0, 252, 2], 0x7fc00000),
                (&[0, 252, 6], 0xffc00000),
                (&[0, 252, 3], 0xff800000),
                (&[0, 252, 7], 0x7f800000),
                (&[1, 124, 2], 0x7fc00000),
                (&[1, 124, 6], 0xffc00000),
                (&[1, 124, 3], 0x7fc00000),
                (&[1, 124, 7], 0xffc00000),
                (&[1, 254, 2], 0x7fc00000),
                (&[1, 254, 6], 0xffc00000),
                (&[1, 254, 3], 0x7fc00000),
                (&[1, 254, 7], 0xffc00000),
                (&[0, 62, 2], 0x00000000),
                (&[0, 62, 6], 0x80000000),
                (&[0, 62, 3], 0x41610000),
                (&[0, 62, 7], 0xc1610000),
                (&[1, 0, 1], 0x34480000),
            ];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: cases.len() as u64,
                input_bytes: cases.len() as u64 * 3,
                output_elements: cases.len() as u64,
            });
            for (physical, expected) in cases {
                let mut output = [0xdead_beef];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: physical,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut budget,
                )
                .expect("generic literal stage");
                assert_eq!(output, [*expected]);
            }
        }
        {
            let book = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: crate::ElementType::Integer(crate::IntegerType::new(
                            standard_alias(&registry, "uint8").expect("u8"),
                        )),
                        storage: Some(reference(&registry, "uint8")),
                        entries: 2,
                        lanes: 1,
                        raw_little_endian: vec![132, 132],
                        roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("typed custom book");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-near-admitted-table",
                    crate::literal_codebook_schema_hash().expect("literal schema"),
                ),
                SemanticBody::LiteralCodebook(book),
            );
            assert_eq!(
                entry.body_hash().expect("book full body").digest(),
                &[
                    230, 2, 94, 214, 42, 169, 135, 5, 186, 115, 6, 13, 153, 193, 251, 185, 56, 247,
                    48, 186, 212, 88, 51, 216, 135, 213, 29, 188, 246, 244, 98, 46
                ]
            );
            let book = RegisteredSemanticRef::of(&entry).expect("book reference");
            registry.register(entry).expect("book registration");
            let reconstruction = BlockReconstruction::ExactF16Grid {
                codebook: book,
                multiplier: BlockGridMultiplier::Odd {
                    parameters: BlockIntegerParameters {
                        bits: 4,
                        transform: IntegerCodeTransform::UnsignedBias(0),
                        bit_positions: vec![vec![17, 18, 19, 20]],
                        output_parameters: vec![0],
                    },
                },
                scale_denominator_log2: 0,
                shift: BlockGridShift::None,
                signs: BlockGridSigns::None,
            };
            let draft = BlockStorageDraft {
                block_elements: 1,
                block_bytes: 3,
                wire_order: ScalarByteOrder::Little,
                codes: BlockCodes::Grid {
                    index_bits: 1,
                    index_bit_positions: vec![vec![16]],
                    output_lanes: vec![BlockGridLane {
                        index_field: 0,
                        lane: 0,
                    }],
                },
                scale_field: BlockScaleField::ContiguousF16 { offset: 0 },
                scale: reference(&registry, "fp16"),
                output: reference(&registry, "fp32"),
                reconstruction: reconstruction.clone(),
                roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
            };
            let body =
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .expect("bounded generic body");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-near-admitted",
                    block_schema_hash(&reconstruction).expect("schema5"),
                ),
                SemanticBody::BlockStorage(body),
            );
            assert_eq!(
                entry.body_hash().expect("block full body").digest(),
                &[
                    197, 146, 122, 231, 233, 159, 223, 142, 97, 161, 16, 201, 167, 57, 22, 142,
                    189, 53, 244, 83, 95, 172, 94, 182, 99, 7, 94, 123, 101, 179, 184, 14
                ]
            );
            let storage = RegisteredSemanticRef::of(&entry).expect("block reference");
            registry.register(entry).expect("block registration");
            let cases: &[(&[u8], u32)] = &[
                (&[0, 0, 30], 0x00000000),
                (&[0, 0, 31], 0x00000000),
                (&[0, 128, 30], 0x80000000),
                (&[0, 128, 31], 0x80000000),
                (&[1, 0, 30], 0x397fc000),
                (&[1, 0, 31], 0x397fc000),
                (&[1, 128, 30], 0xb97fc000),
                (&[1, 128, 31], 0xb97fc000),
                (&[0, 124, 30], 0x7f800000),
                (&[0, 124, 31], 0x7f800000),
                (&[0, 252, 30], 0xff800000),
                (&[0, 252, 31], 0xff800000),
                (&[1, 124, 30], 0x7fc00000),
                (&[1, 124, 31], 0x7fc00000),
                (&[1, 254, 30], 0x7fc00000),
                (&[1, 254, 31], 0x7fc00000),
                (&[0, 62, 30], 0x45bfd000),
                (&[0, 62, 31], 0x45bfd000),
            ];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: cases.len() as u64,
                input_bytes: cases.len() as u64 * 3,
                output_elements: cases.len() as u64,
            });
            for (physical, expected) in cases {
                let mut output = [0xdead_beef];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: physical,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut budget,
                )
                .expect("generic literal stage");
                assert_eq!(output, [*expected]);
            }
        }
        {
            let book = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: crate::ElementType::Integer(crate::IntegerType::new(
                            standard_alias(&registry, "uint8").expect("u8"),
                        )),
                        storage: Some(reference(&registry, "uint8")),
                        entries: 2,
                        lanes: 1,
                        raw_little_endian: vec![133, 133],
                        roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("typed custom book");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-near-refused-table",
                    crate::literal_codebook_schema_hash().expect("literal schema"),
                ),
                SemanticBody::LiteralCodebook(book),
            );
            assert_eq!(
                entry.body_hash().expect("book full body").digest(),
                &[
                    6, 145, 61, 241, 155, 246, 101, 232, 147, 151, 0, 45, 175, 232, 1, 231, 140,
                    111, 176, 95, 66, 237, 6, 13, 106, 55, 84, 180, 193, 206, 90, 54
                ]
            );
            let book = RegisteredSemanticRef::of(&entry).expect("book reference");
            registry.register(entry).expect("book registration");
            let reconstruction = BlockReconstruction::ExactF16Grid {
                codebook: book,
                multiplier: BlockGridMultiplier::Odd {
                    parameters: BlockIntegerParameters {
                        bits: 4,
                        transform: IntegerCodeTransform::UnsignedBias(0),
                        bit_positions: vec![vec![17, 18, 19, 20]],
                        output_parameters: vec![0],
                    },
                },
                scale_denominator_log2: 0,
                shift: BlockGridShift::None,
                signs: BlockGridSigns::None,
            };
            let draft = BlockStorageDraft {
                block_elements: 1,
                block_bytes: 3,
                wire_order: ScalarByteOrder::Little,
                codes: BlockCodes::Grid {
                    index_bits: 1,
                    index_bit_positions: vec![vec![16]],
                    output_lanes: vec![BlockGridLane {
                        index_field: 0,
                        lane: 0,
                    }],
                },
                scale_field: BlockScaleField::ContiguousF16 { offset: 0 },
                scale: reference(&registry, "fp16"),
                output: reference(&registry, "fp32"),
                reconstruction: reconstruction.clone(),
                roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
            };
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .err(),
                Some(profile(BlockProfileDefect::ExactMultiplierLimit))
            );
        }
        {
            let book = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: crate::ElementType::Integer(crate::IntegerType::new(
                            standard_alias(&registry, "uint8").expect("u8"),
                        )),
                        storage: Some(reference(&registry, "uint8")),
                        entries: 2,
                        lanes: 1,
                        raw_little_endian: vec![0, 1],
                        roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("typed custom book");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-unshifted-zero-table",
                    crate::literal_codebook_schema_hash().expect("literal schema"),
                ),
                SemanticBody::LiteralCodebook(book),
            );
            assert_eq!(
                entry.body_hash().expect("book full body").digest(),
                &[
                    124, 229, 21, 65, 203, 131, 41, 227, 255, 246, 160, 155, 118, 147, 190, 201,
                    41, 95, 168, 234, 172, 55, 68, 101, 77, 14, 165, 47, 227, 85, 2, 67
                ]
            );
            let book = RegisteredSemanticRef::of(&entry).expect("book reference");
            registry.register(entry).expect("book registration");
            let reconstruction = BlockReconstruction::ExactF16Grid {
                codebook: book,
                multiplier: BlockGridMultiplier::Odd {
                    parameters: BlockIntegerParameters {
                        bits: 1,
                        transform: IntegerCodeTransform::UnsignedBias(0),
                        bit_positions: vec![vec![17]],
                        output_parameters: vec![0],
                    },
                },
                scale_denominator_log2: 3,
                shift: BlockGridShift::None,
                signs: BlockGridSigns::Direct {
                    bit_positions: vec![18],
                    output_parameters: vec![0],
                },
            };
            let draft = BlockStorageDraft {
                block_elements: 1,
                block_bytes: 3,
                wire_order: ScalarByteOrder::Little,
                codes: BlockCodes::Grid {
                    index_bits: 1,
                    index_bit_positions: vec![vec![16]],
                    output_lanes: vec![BlockGridLane {
                        index_field: 0,
                        lane: 0,
                    }],
                },
                scale_field: BlockScaleField::ContiguousF16 { offset: 0 },
                scale: reference(&registry, "fp16"),
                output: reference(&registry, "fp32"),
                reconstruction: reconstruction.clone(),
                roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
            };
            let body =
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .expect("bounded generic body");
            let entry = RegisteredSemantic::new(
                identity(
                    "generic-unshifted-zero",
                    block_schema_hash(&reconstruction).expect("schema5"),
                ),
                SemanticBody::BlockStorage(body),
            );
            assert_eq!(
                entry.body_hash().expect("block full body").digest(),
                &[
                    106, 5, 71, 138, 85, 200, 23, 235, 8, 163, 143, 99, 236, 219, 248, 6, 143, 137,
                    2, 11, 252, 216, 124, 239, 75, 102, 103, 231, 136, 125, 230, 47
                ]
            );
            let storage = RegisteredSemanticRef::of(&entry).expect("block reference");
            registry.register(entry).expect("block registration");
            let cases: &[(&[u8], u32)] = &[
                (&[0, 0, 0], 0x00000000),
                (&[0, 0, 4], 0x80000000),
                (&[0, 0, 1], 0x00000000),
                (&[0, 0, 5], 0x80000000),
                (&[0, 128, 0], 0x80000000),
                (&[0, 128, 4], 0x00000000),
                (&[0, 128, 1], 0x80000000),
                (&[0, 128, 5], 0x00000000),
                (&[1, 0, 0], 0x00000000),
                (&[1, 0, 4], 0x80000000),
                (&[1, 0, 1], 0x32000000),
                (&[1, 0, 5], 0xb2000000),
                (&[1, 128, 0], 0x80000000),
                (&[1, 128, 4], 0x00000000),
                (&[1, 128, 1], 0xb2000000),
                (&[1, 128, 5], 0x32000000),
                (&[0, 124, 0], 0x7fc00000),
                (&[0, 124, 4], 0xffc00000),
                (&[0, 124, 1], 0x7f800000),
                (&[0, 124, 5], 0xff800000),
                (&[0, 252, 0], 0x7fc00000),
                (&[0, 252, 4], 0xffc00000),
                (&[0, 252, 1], 0xff800000),
                (&[0, 252, 5], 0x7f800000),
                (&[1, 124, 0], 0x7fc00000),
                (&[1, 124, 4], 0xffc00000),
                (&[1, 124, 1], 0x7fc00000),
                (&[1, 124, 5], 0xffc00000),
                (&[1, 254, 0], 0x7fc00000),
                (&[1, 254, 4], 0xffc00000),
                (&[1, 254, 1], 0x7fc00000),
                (&[1, 254, 5], 0xffc00000),
            ];
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: cases.len() as u64,
                input_bytes: cases.len() as u64 * 3,
                output_elements: cases.len() as u64,
            });
            for (physical, expected) in cases {
                let mut output = [0xdead_beef];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: physical,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut budget,
                )
                .expect("generic literal stage");
                assert_eq!(output, [*expected]);
            }
        }
    }
}
#[cfg(test)]
mod grid_nested_reference_tests {
    use super::*;
    fn full(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("ID"))
                .expect("entry"),
        )
        .expect("full reference")
    }
    #[test]
    fn nested_grid_mask_scale_output_full_bodies_and_kinds_revalidate_before_admission() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let original = registry
            .resolve_block_storage(&full(&registry, "gguf-iq2-xxs"))
            .expect("block");
        for scale in [true, false] {
            let mut draft = (*original.draft).clone();
            let expected = if scale {
                draft.scale.clone()
            } else {
                draft.output.clone()
            };
            let entry = registry.resolve(expected.id()).expect("float entry");
            let SemanticBody::NumericFormat(format) = entry.body() else {
                panic!("numeric float")
            };
            let changed = RegisteredSemantic::new(
                expected.id().clone(),
                SemanticBody::NumericFormat(NumericFormat::new(
                    format.descriptor().clone(),
                    NumericRoleSet::new(&[NumericRole::Compute]).expect("different roles"),
                )),
            );
            let changed_ref =
                RegisteredSemanticRef::of(&changed).expect("same-ID changed-role body");
            assert_eq!(changed_ref.id(), expected.id());
            assert_ne!(changed_ref.body_hash(), expected.body_hash());
            if scale {
                draft.scale = changed_ref;
            } else {
                draft.output = changed_ref;
            }
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .err(),
                Some(NumericError::SemanticBodyConflict {
                    id: Box::new(expected.id().clone())
                })
            );
        }
        for scale in [true, false] {
            let mut draft = (*original.draft).clone();
            let wrong = full(&registry, "gguf-q4-0");
            if scale {
                draft.scale = wrong.clone();
            } else {
                draft.output = wrong.clone();
            }
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .err(),
                Some(NumericError::SemanticKindMismatch {
                    id: Box::new(wrong.id().clone()),
                    expected: SemanticKind::NumericFormat,
                    found: SemanticKind::BlockStorage,
                })
            );
        }
        for mask in [false, true] {
            let target = if mask {
                "ggml-iq-sign-mask"
            } else {
                "ggml-iq2-xxs-grid"
            };
            let expected = full(&registry, target);
            let book = registry
                .resolve_literal_codebook(&expected)
                .expect("literal body");
            let mut raw = book.raw_little_endian().to_vec();
            raw[0] ^= 1;
            let changed = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: book.element().clone(),
                        storage: book.storage().cloned(),
                        entries: book.entries(),
                        lanes: book.lanes(),
                        raw_little_endian: raw,
                        roles: book.roles().clone(),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("changed valid literal body");
            let entry = RegisteredSemantic::new(
                expected.id().clone(),
                SemanticBody::LiteralCodebook(changed),
            );
            let mut draft = (*original.draft).clone();
            let BlockReconstruction::ExactF16Grid {
                codebook, signs, ..
            } = &mut draft.reconstruction
            else {
                panic!("grid")
            };
            if mask {
                let BlockGridSigns::MaskLookup(mask) = signs else {
                    panic!("mask")
                };
                mask.codebook = RegisteredSemanticRef::of(&entry).expect("changed mask ref");
            } else {
                *codebook = RegisteredSemanticRef::of(&entry).expect("changed grid ref");
            }
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .err(),
                Some(NumericError::SemanticBodyConflict {
                    id: Box::new(expected.id().clone())
                })
            );
            let mut draft = (*original.draft).clone();
            let wrong = full(&registry, "fp32");
            let BlockReconstruction::ExactF16Grid {
                codebook, signs, ..
            } = &mut draft.reconstruction
            else {
                panic!("grid")
            };
            if mask {
                let BlockGridSigns::MaskLookup(mask) = signs else {
                    panic!("mask")
                };
                mask.codebook = wrong.clone();
            } else {
                *codebook = wrong.clone();
            }
            assert_eq!(
                BlockStorageSemantics::validate(draft, &registry, BlockProfileLimits::default())
                    .err(),
                Some(NumericError::SemanticKindMismatch {
                    id: Box::new(wrong.id().clone()),
                    expected: SemanticKind::LiteralCodebook,
                    found: SemanticKind::NumericFormat
                })
            );
        }
        let mut missing = NumericRegistry::new();
        for name in crate::STANDARD_FORMAT_ALIASES.iter().take(22) {
            missing
                .register(
                    registry
                        .resolve(&standard_alias(&registry, name).expect("scalar ID"))
                        .expect("scalar entry")
                        .clone(),
                )
                .expect("original scalar entry");
        }
        let grid = full(&registry, "ggml-iq2-xxs-grid");
        assert_eq!(
            BlockStorageSemantics::validate(
                (*original.draft).clone(),
                &missing,
                BlockProfileLimits::default()
            )
            .err(),
            Some(NumericError::UnknownSemantic {
                id: Box::new(grid.id().clone())
            })
        );
        missing
            .register(registry.resolve(grid.id()).expect("grid entry").clone())
            .expect("grid without mask");
        let mask = full(&registry, "ggml-iq-sign-mask");
        assert_eq!(
            BlockStorageSemantics::validate(
                (*original.draft).clone(),
                &missing,
                BlockProfileLimits::default()
            )
            .err(),
            Some(NumericError::UnknownSemantic {
                id: Box::new(mask.id().clone())
            })
        );
    }
}
#[cfg(test)]
mod grid_decode_atomic_refusal_tests {
    use super::*;
    #[test]
    fn range_order_output_and_each_counter_refuse_without_publication() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let id = standard_alias(&registry, "gguf-iq2-xxs").expect("ID");
        let storage =
            RegisteredSemanticRef::of(registry.resolve(&id).expect("entry")).expect("reference");
        let physical = [0_u8; 66];
        struct Case {
            length: usize,
            offset: u64,
            order: ScalarByteOrder,
            output: usize,
            limits: BlockDecodeLimits,
            initial: [u64; 3],
            expected: BlockDecodeDefect,
        }
        let ordinary = BlockDecodeLimits {
            blocks: 1,
            input_bytes: 66,
            output_elements: 256,
        };
        let cases = [
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Big,
                output: 256,
                limits: ordinary,
                initial: [0; 3],
                expected: BlockDecodeDefect::OrderMismatch,
            },
            Case {
                length: 65,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: ordinary,
                initial: [0; 3],
                expected: BlockDecodeDefect::RangeOutOfBounds,
            },
            Case {
                length: 66,
                offset: u64::MAX,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: ordinary,
                initial: [0; 3],
                expected: BlockDecodeDefect::RangeOverflow,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 255,
                limits: ordinary,
                initial: [0; 3],
                expected: BlockDecodeDefect::OutputLengthMismatch,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: BlockDecodeLimits {
                    blocks: 0,
                    ..ordinary
                },
                initial: [0; 3],
                expected: BlockDecodeDefect::BlockLimit,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: BlockDecodeLimits {
                    input_bytes: 65,
                    ..ordinary
                },
                initial: [0; 3],
                expected: BlockDecodeDefect::InputByteLimit,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: BlockDecodeLimits {
                    output_elements: 255,
                    ..ordinary
                },
                initial: [0; 3],
                expected: BlockDecodeDefect::OutputElementLimit,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: ordinary,
                initial: [u64::MAX, 0, 0],
                expected: BlockDecodeDefect::CounterOverflow,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: ordinary,
                initial: [0, u64::MAX, 0],
                expected: BlockDecodeDefect::CounterOverflow,
            },
            Case {
                length: 66,
                offset: 0,
                order: ScalarByteOrder::Little,
                output: 256,
                limits: ordinary,
                initial: [0, 0, u64::MAX],
                expected: BlockDecodeDefect::CounterOverflow,
            },
        ];
        for case in cases {
            let mut budget = BlockDecodeBudget::new(case.limits);
            budget.blocks = case.initial[0];
            budget.input_bytes = case.initial[1];
            budget.output_elements = case.initial[2];
            let before = budget;
            let mut sentinel = vec![0xdead_beef; case.output];
            assert_eq!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &physical[..case.length],
                        offset: case.offset,
                        order: case.order
                    },
                    &mut sentinel,
                    &mut budget
                )
                .err(),
                Some(NumericError::BlockDecode(case.expected))
            );
            assert_eq!(budget, before);
            assert_eq!(sentinel, vec![0xdead_beef; case.output]);
        }
    }
}

#[cfg(test)]
mod grid_assignment_refusal_tests {
    use super::*;
    #[test]
    fn direct_and_shift_assignments_and_physical_fields_refuse_exactly() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for (name, shift) in [("gguf-iq2-s", false), ("gguf-iq1-s", true)] {
            let id = standard_alias(&registry, name).expect("ID");
            let reference = RegisteredSemanticRef::of(registry.resolve(&id).expect("entry"))
                .expect("reference");
            let body = registry.resolve_block_storage(&reference).expect("body");
            for mutation in 0..4 {
                let mut draft = (*body.draft).clone();
                let BlockReconstruction::ExactF16Grid {
                    shift: field_shift,
                    signs,
                    ..
                } = &mut draft.reconstruction
                else {
                    panic!("grid")
                };
                let (fields, assignments) = if shift {
                    let BlockGridShift::OneEighth {
                        bit_positions,
                        output_parameters,
                    } = field_shift
                    else {
                        panic!("shift")
                    };
                    (bit_positions, output_parameters)
                } else {
                    let BlockGridSigns::Direct {
                        bit_positions,
                        output_parameters,
                    } = signs
                    else {
                        panic!("direct")
                    };
                    (bit_positions, output_parameters)
                };
                let expected = match mutation {
                    0 => {
                        assignments.pop();
                        BlockProfileDefect::ParameterMapShape
                    }
                    1 => {
                        assignments[0] = u16::try_from(fields.len()).expect("bounded fields");
                        BlockProfileDefect::ParameterMapShape
                    }
                    2 => {
                        fields.clear();
                        BlockProfileDefect::ParameterMapShape
                    }
                    _ => {
                        fields[0] = u32::try_from(draft.block_bytes * 8).expect("bounded extent");
                        BlockProfileDefect::BitPositionOutOfBounds
                    }
                };
                assert_eq!(
                    BlockStorageSemantics::validate(
                        draft,
                        &registry,
                        BlockProfileLimits::default()
                    )
                    .err(),
                    Some(profile(expected))
                );
            }
        }
    }
}

#[cfg(test)]
mod grid_scalar_storage_constructor_tests {
    use super::*;
    #[test]
    fn actual_grid_table_scalar_storage_and_roles_refuse_before_body_creation() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let id = standard_alias(&registry, "ggml-iq2-xxs-grid").expect("grid ID");
        let reference = RegisteredSemanticRef::of(registry.resolve(&id).expect("grid entry"))
            .expect("grid reference");
        let book = registry
            .resolve_literal_codebook(&reference)
            .expect("grid table");
        let draft = || crate::LiteralCodebookDraft {
            element: book.element().clone(),
            storage: book.storage().cloned(),
            entries: book.entries(),
            lanes: book.lanes(),
            raw_little_endian: book.raw_little_endian().to_vec(),
            roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("storage"),
        };
        let mut absent = draft();
        absent.storage = None;
        assert_eq!(
            registry
                .validate_literal_codebook(absent, crate::LiteralCodebookLimits::default())
                .err(),
            Some(NumericError::ScalarDecode(
                crate::ScalarDecodeDefect::InvalidReferenceAssociation
            ))
        );
        let mut role = draft();
        role.roles = NumericRoleSet::new(&[NumericRole::Compute]).expect("compute");
        assert_eq!(
            registry
                .validate_literal_codebook(role, crate::LiteralCodebookLimits::default())
                .err(),
            Some(NumericError::LiteralCodebook(
                crate::LiteralCodebookDefect::RoleMismatch
            ))
        );
        let scalar = book.storage().expect("scalar ref");
        let original = registry.resolve_format(scalar.id()).expect("scalar body");
        let changed = RegisteredSemantic::new(
            scalar.id().clone(),
            SemanticBody::NumericFormat(NumericFormat::new(
                original.descriptor().clone(),
                NumericRoleSet::new(&[NumericRole::Compute]).expect("changed scalar roles"),
            )),
        );
        let mut altered = draft();
        altered.storage =
            Some(RegisteredSemanticRef::of(&changed).expect("valid full changed ref"));
        assert_eq!(
            registry
                .validate_literal_codebook(altered, crate::LiteralCodebookLimits::default())
                .err(),
            Some(NumericError::SemanticBodyConflict {
                id: Box::new(scalar.id().clone())
            })
        );
    }
}

#[cfg(test)]
mod mask_ownership_tests {
    use super::*;

    fn reference(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("identity"))
                .expect("entry"),
        )
        .expect("full reference")
    }

    #[test]
    fn owned_mask_clone_keeps_full_refs_and_maps_after_original_drop() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = reference(&registry, "gguf-iq2-xxs");
        let original = registry.resolve_block_storage(&storage).expect("grid body");
        let original_draft = (*original.draft).clone();
        let mut expected_writer = CanonicalWriter::new();
        original.encode(&mut expected_writer);
        let expected_canonical = expected_writer.body().to_vec();
        let BlockReconstruction::ExactF16Grid {
            signs: BlockGridSigns::MaskLookup(original_mask),
            ..
        } = &original_draft.reconstruction
        else {
            panic!("mask body")
        };
        let expected_ref = original_mask.codebook.clone();
        let expected_indices = original_mask.indices.clone();
        let expected_bits = original_mask.output_bits.clone();
        for mutation in 0..3 {
            let mut changed = original_draft.clone();
            let BlockReconstruction::ExactF16Grid {
                signs: BlockGridSigns::MaskLookup(mask),
                ..
            } = &mut changed.reconstruction
            else {
                panic!("clone mask")
            };
            assert!(!std::ptr::eq(original_mask.as_ref(), mask.as_ref()));
            let expected_error = match mutation {
                0 => {
                    let book = registry
                        .resolve_literal_codebook(&expected_ref)
                        .expect("original full table");
                    let mut raw = book.raw_little_endian().to_vec();
                    raw[0] ^= 1;
                    let changed_book = registry
                        .validate_literal_codebook(
                            crate::LiteralCodebookDraft {
                                element: book.element().clone(),
                                storage: book.storage().cloned(),
                                entries: book.entries(),
                                lanes: book.lanes(),
                                raw_little_endian: raw,
                                roles: book.roles().clone(),
                            },
                            crate::LiteralCodebookLimits::default(),
                        )
                        .expect("independently admitted changed table");
                    let changed_entry = RegisteredSemantic::new(
                        expected_ref.id().clone(),
                        SemanticBody::LiteralCodebook(changed_book),
                    );
                    mask.codebook = RegisteredSemanticRef::of(&changed_entry)
                        .expect("same-ID changed full body");
                    assert_eq!(mask.codebook.id(), expected_ref.id());
                    assert_ne!(mask.codebook.body_hash(), expected_ref.body_hash());
                    NumericError::SemanticBodyConflict {
                        id: Box::new(expected_ref.id().clone()),
                    }
                }
                1 => {
                    mask.indices.bit_positions[0].pop();
                    profile(BlockProfileDefect::ParameterMapShape)
                }
                _ => {
                    mask.output_bits[0] = 8;
                    profile(BlockProfileDefect::ParameterIndexOutOfBounds)
                }
            };
            assert_eq!(
                BlockStorageSemantics::validate(changed, &registry, BlockProfileLimits::default())
                    .err(),
                Some(expected_error),
            );
            assert_eq!(original_mask.codebook, expected_ref);
            assert_eq!(original_mask.indices, expected_indices);
            assert_eq!(original_mask.output_bits, expected_bits);
        }
        let survivor = original_draft.clone();
        drop(original_draft);
        let survivor_body =
            BlockStorageSemantics::validate(survivor, &registry, BlockProfileLimits::default())
                .expect("whole deep clone survives original owned draft drop");
        let mut actual_writer = CanonicalWriter::new();
        survivor_body.encode(&mut actual_writer);
        assert_eq!(actual_writer.body(), expected_canonical.as_slice());
        let survivor_id = RegisteredSemanticId::new(
            SemanticNamespace::new("numeric").expect("namespace"),
            SemanticName::new("owned-mask-survivor").expect("name"),
            SemanticVersion::new(1),
            block_schema_hash(survivor_body.reconstruction()).expect("unchanged schema"),
        );
        let survivor_entry =
            RegisteredSemantic::new(survivor_id, SemanticBody::BlockStorage(survivor_body));
        let survivor_ref = RegisteredSemanticRef::of(&survivor_entry).expect("survivor full ref");
        registry
            .register(survivor_entry)
            .expect("original registry admission");
        let bytes =
            include_bytes!("../tests/fixtures/indexed-grid/vectors/iq2-xxs/grid-0000.block");
        let expected =
            include_bytes!("../tests/fixtures/indexed-grid/vectors/iq2-xxs/grid-0000.f32le");
        let mut output = [0xdead_beef; 256];
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: bytes.len() as u64,
            output_elements: 256,
        });
        decode_block(
            &registry,
            &survivor_ref,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget,
        )
        .expect("actual surviving whole body decoder");
        for (word, literal) in output.iter().zip(expected.as_chunks::<4>().0.iter()) {
            assert_eq!(*word, u32::from_le_bytes(*literal));
        }
    }

    #[test]
    fn local_mask_caps_accept_exact_and_refuse_lower_zero_and_hard_excess() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let codebook = reference(&registry, "ggml-iq-sign-mask");
        let indices = BlockIntegerParameters {
            bits: 7,
            transform: IntegerCodeTransform::UnsignedBias(0),
            bit_positions: vec![vec![0, 1, 2, 3, 4, 5, 6]],
            output_parameters: vec![0],
        };
        for slot in 0..4 {
            let (observed, defect) = match slot {
                0 => (1, BlockProfileDefect::GridAuxiliaryFieldLimit),
                1 => (7, BlockProfileDefect::GridAuxiliaryBitLimit),
                2 => (2, BlockProfileDefect::GridAuxiliaryAssignmentLimit),
                _ => (10, BlockProfileDefect::GridDescriptorLimit),
            };
            for cap in [observed, observed - 1, 0] {
                let mut limits = BlockGridLimits::default();
                match slot {
                    0 => limits.auxiliary_fields = cap,
                    1 => limits.auxiliary_bit_positions = cap,
                    2 => limits.auxiliary_assignments = cap,
                    _ => limits.descriptor_items = cap,
                }
                let result =
                    BlockMaskLookup::into_owned(codebook.clone(), indices.clone(), vec![0], limits);
                if cap == observed {
                    let owned = result.expect("exact local contribution");
                    assert_eq!(owned.codebook, codebook);
                    assert_eq!(owned.indices, indices);
                    assert_eq!(owned.output_bits, vec![0]);
                } else {
                    assert_eq!(result.err(), Some(profile(defect)));
                }
            }
        }
        let hard = BlockGridLimits {
            auxiliary_bit_positions: u64::MAX,
            ..BlockGridLimits::default()
        };
        let mut excessive = indices.clone();
        excessive.bit_positions = vec![vec![0, 1, 2, 3, 4, 5, 6]; 74];
        assert_eq!(
            BlockMaskLookup::into_owned(codebook, excessive, vec![0], hard).err(),
            Some(profile(BlockProfileDefect::GridAuxiliaryBitLimit)),
        );
    }

    #[test]
    fn shared_auxiliary_count_overflow_keeps_original_error_classification() {
        for slot in 0..3 {
            let mut counts = [0; 3];
            counts[slot] = u64::MAX;
            let (fields, bits, assignments) = match slot {
                0 => (1, 0, 0),
                1 => (0, 1, 0),
                _ => (0, 0, 1),
            };
            assert_eq!(
                add_grid_auxiliary_counts(&mut counts, fields, bits, assignments),
                Err(profile(BlockProfileDefect::ParameterCountOverflow)),
            );
        }
    }
}

#[cfg(test)]
mod f32_lookup_tests {
    use super::*;
    fn reference(registry: &NumericRegistry, name: &str) -> RegisteredSemanticRef {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(registry, name).expect("ID"))
                .expect("entry"),
        )
        .expect("full reference")
    }
    fn draft(registry: &NumericRegistry, name: &str) -> BlockStorageDraft {
        registry
            .resolve_block_storage(&reference(registry, name))
            .expect("block")
            .draft
            .as_ref()
            .clone()
    }
    fn budget(blocks: u64, input_bytes: u64, output_elements: u64) -> BlockDecodeBudget {
        BlockDecodeBudget::new(BlockDecodeLimits {
            blocks,
            input_bytes,
            output_elements,
        })
    }
    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>().0.iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect()
    }
    fn book(
        registry: &mut NumericRegistry,
        name: &str,
        scalar: &str,
        raw: Vec<u8>,
    ) -> RegisteredSemanticRef {
        let id = standard_alias(registry, scalar).expect("scalar");
        let storage = reference(registry, scalar);
        let body = registry
            .validate_literal_codebook(
                crate::LiteralCodebookDraft {
                    element: if scalar == "fp32" {
                        crate::ElementType::Float(crate::FloatType::new(id))
                    } else {
                        crate::ElementType::Integer(crate::IntegerType::new(id))
                    },
                    storage: Some(storage),
                    entries: (raw.len() / if scalar == "fp32" { 4 } else { 1 }) as u64,
                    lanes: 1,
                    raw_little_endian: raw,
                    roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                },
                crate::LiteralCodebookLimits::default(),
            )
            .expect("valid literal draft");
        let entry = RegisteredSemantic::new(
            RegisteredSemanticId::new(
                SemanticNamespace::new("numeric").expect("namespace"),
                SemanticName::new(name).expect("name"),
                SemanticVersion::new(1),
                crate::literal_codebook_schema_hash().expect("schema"),
            ),
            SemanticBody::LiteralCodebook(body),
        );
        let result = RegisteredSemanticRef::of(&entry).expect("reference");
        registry.register(entry).expect("registration");
        result
    }
    fn register_block(
        registry: &mut NumericRegistry,
        name: &str,
        draft: BlockStorageDraft,
    ) -> RegisteredSemanticRef {
        let schema_hash = block_schema_hash(&draft.reconstruction).expect("schema");
        let body = BlockStorageSemantics::validate(draft, registry, BlockProfileLimits::default())
            .expect("valid draft");
        let entry = RegisteredSemantic::new(
            RegisteredSemanticId::new(
                SemanticNamespace::new("numeric").expect("namespace"),
                SemanticName::new(name).expect("name"),
                SemanticVersion::new(1),
                schema_hash,
            ),
            SemanticBody::BlockStorage(body),
        );
        let result = RegisteredSemanticRef::of(&entry).expect("reference");
        registry.register(entry).expect("registration");
        result
    }
    fn description<'a>(
        registry: &'a NumericRegistry,
        draft: &'a BlockStorageDraft,
    ) -> LookupDescription<'a> {
        let BlockReconstruction::ExactF32ScaleLiteralLookup { codebook } = &draft.reconstruction
        else {
            panic!("lookup")
        };
        let BlockScaleField::LookupF32 {
            codebook: table,
            index_bits,
            ..
        } = &draft.scale_field
        else {
            panic!("lookup scale")
        };
        let BlockCodes::Integer { bits, .. } = &draft.codes else {
            panic!("integer codes")
        };
        let books = lookup_references(
            registry,
            &draft.scale,
            &draft.output,
            (codebook, LookupCoefficient::Int8),
            table,
            *bits,
            *index_bits,
        )
        .expect("full associations");
        LookupDescription {
            scale: &draft.scale,
            output: &draft.output,
            coefficient: codebook,
            table,
            books,
            roles: &draft.roles,
        }
    }
    fn units(registry: &NumericRegistry, d: &BlockStorageDraft) -> u64 {
        let BlockCodes::Integer { bit_positions, .. } = &d.codes else {
            panic!("codes")
        };
        let BlockScaleField::LookupF32 {
            index_bit_positions,
            output_parameters,
            forbidden_indices,
            ..
        } = &d.scale_field
        else {
            panic!("scale")
        };
        lookup_counts(
            registry,
            description(registry, d),
            bit_positions.iter().map(Vec::len),
            index_bit_positions.iter().map(Vec::len),
            output_parameters.len(),
            forbidden_indices.len(),
            BlockScaleLookupLimits::default(),
        )
        .expect("counts")
    }
    #[test]
    fn old55_and_five_schema7_identities_match_independent_full_preimages() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let old: &[(&str, [u8; 32])] = &[
            (
                "fp64",
                [
                    90, 65, 55, 154, 36, 17, 192, 217, 173, 214, 156, 166, 161, 164, 130, 231, 29,
                    184, 162, 14, 25, 117, 239, 188, 101, 115, 252, 85, 180, 227, 241, 31,
                ],
            ),
            (
                "fp32",
                [
                    40, 28, 156, 64, 44, 104, 240, 7, 147, 16, 147, 33, 100, 140, 123, 127, 203,
                    108, 12, 214, 232, 213, 154, 234, 9, 243, 143, 208, 30, 115, 59, 47,
                ],
            ),
            (
                "fp16",
                [
                    171, 72, 154, 164, 216, 245, 217, 4, 144, 45, 202, 28, 48, 13, 205, 236, 128,
                    19, 225, 7, 180, 184, 154, 165, 11, 206, 151, 180, 164, 87, 86, 239,
                ],
            ),
            (
                "bf16",
                [
                    147, 138, 250, 216, 169, 82, 248, 140, 33, 164, 243, 108, 118, 150, 44, 75,
                    142, 83, 208, 78, 194, 164, 144, 232, 218, 90, 29, 99, 115, 63, 232, 7,
                ],
            ),
            (
                "fp8-e4m3",
                [
                    64, 213, 168, 72, 205, 247, 83, 14, 224, 211, 57, 219, 148, 227, 49, 232, 189,
                    105, 169, 11, 133, 121, 247, 57, 128, 6, 100, 28, 222, 102, 155, 175,
                ],
            ),
            (
                "fp8-e5m2",
                [
                    2, 8, 106, 1, 229, 215, 129, 126, 154, 216, 81, 247, 114, 245, 191, 25, 85,
                    147, 121, 48, 55, 125, 122, 90, 235, 139, 252, 171, 48, 254, 122, 33,
                ],
            ),
            (
                "fp4-e2m1",
                [
                    41, 240, 217, 69, 146, 122, 33, 34, 91, 59, 247, 144, 124, 190, 13, 238, 161,
                    105, 80, 49, 131, 151, 144, 144, 29, 90, 51, 171, 5, 198, 83, 219,
                ],
            ),
            (
                "tf32",
                [
                    113, 181, 130, 135, 169, 18, 157, 208, 236, 181, 40, 20, 82, 2, 98, 141, 74,
                    74, 182, 176, 246, 29, 24, 70, 165, 196, 161, 167, 27, 195, 41, 122,
                ],
            ),
            (
                "int32",
                [
                    6, 229, 137, 181, 244, 5, 163, 124, 220, 223, 220, 171, 169, 245, 122, 93, 242,
                    219, 166, 3, 82, 224, 128, 207, 53, 5, 91, 4, 67, 89, 32, 12,
                ],
            ),
            (
                "int8",
                [
                    126, 54, 244, 25, 129, 122, 222, 164, 87, 158, 144, 28, 243, 49, 161, 30, 144,
                    135, 78, 61, 37, 190, 142, 241, 69, 193, 191, 133, 204, 118, 45, 112,
                ],
            ),
            (
                "int4",
                [
                    42, 154, 11, 236, 118, 138, 72, 72, 134, 244, 22, 215, 104, 250, 233, 96, 230,
                    169, 164, 120, 163, 217, 174, 125, 215, 97, 219, 1, 92, 245, 94, 110,
                ],
            ),
            (
                "int3",
                [
                    201, 206, 127, 64, 82, 74, 124, 235, 147, 90, 99, 133, 246, 47, 120, 85, 9,
                    199, 24, 90, 197, 198, 139, 26, 10, 31, 151, 18, 71, 134, 14, 234,
                ],
            ),
            (
                "int2",
                [
                    231, 190, 162, 13, 6, 29, 29, 250, 179, 69, 197, 63, 31, 14, 220, 19, 5, 79,
                    161, 68, 129, 244, 105, 114, 23, 182, 146, 120, 150, 87, 206, 245,
                ],
            ),
            (
                "nf4",
                [
                    237, 140, 125, 168, 72, 112, 178, 246, 38, 212, 100, 85, 35, 107, 152, 110, 64,
                    118, 216, 196, 40, 109, 143, 207, 51, 97, 244, 83, 246, 208, 73, 45,
                ],
            ),
            (
                "nvfp4",
                [
                    201, 140, 81, 241, 59, 132, 1, 229, 248, 38, 8, 191, 192, 228, 84, 11, 63, 2,
                    139, 82, 191, 14, 7, 74, 254, 197, 53, 198, 119, 54, 234, 11,
                ],
            ),
            (
                "mxfp4",
                [
                    48, 180, 64, 180, 84, 170, 108, 104, 65, 238, 38, 13, 172, 184, 41, 8, 255,
                    142, 135, 13, 252, 41, 9, 71, 220, 116, 20, 225, 52, 206, 114, 214,
                ],
            ),
            (
                "int16",
                [
                    193, 229, 3, 59, 144, 123, 181, 11, 64, 13, 101, 127, 25, 126, 23, 254, 17, 85,
                    215, 243, 158, 167, 253, 233, 237, 154, 168, 36, 214, 115, 83, 185,
                ],
            ),
            (
                "int64",
                [
                    7, 186, 20, 166, 111, 92, 180, 125, 124, 110, 60, 253, 226, 47, 97, 171, 173,
                    241, 124, 74, 231, 153, 250, 245, 9, 100, 90, 198, 166, 102, 6, 249,
                ],
            ),
            (
                "uint8",
                [
                    233, 17, 177, 248, 43, 70, 199, 199, 134, 192, 130, 209, 52, 175, 39, 202, 247,
                    175, 255, 121, 95, 31, 59, 25, 224, 137, 145, 40, 239, 100, 108, 173,
                ],
            ),
            (
                "uint16",
                [
                    198, 166, 192, 4, 200, 231, 53, 252, 112, 215, 145, 134, 137, 101, 217, 112,
                    178, 36, 35, 36, 51, 76, 101, 198, 223, 140, 203, 79, 45, 19, 100, 177,
                ],
            ),
            (
                "uint32",
                [
                    75, 59, 47, 49, 109, 171, 149, 150, 90, 113, 55, 156, 235, 63, 237, 190, 116,
                    184, 75, 253, 28, 150, 116, 165, 233, 136, 138, 215, 226, 59, 196, 208,
                ],
            ),
            (
                "uint64",
                [
                    117, 237, 8, 70, 34, 42, 85, 234, 14, 95, 69, 43, 198, 153, 197, 191, 8, 175,
                    115, 239, 142, 122, 215, 36, 177, 8, 244, 44, 83, 250, 110, 160,
                ],
            ),
            (
                "gguf-q4-0",
                [
                    196, 175, 32, 0, 197, 158, 47, 88, 76, 140, 109, 118, 171, 63, 99, 244, 66, 73,
                    122, 85, 83, 96, 70, 223, 190, 85, 185, 120, 71, 70, 103, 233,
                ],
            ),
            (
                "gguf-q5-0",
                [
                    77, 200, 44, 244, 100, 73, 189, 178, 217, 248, 26, 219, 232, 85, 153, 216, 134,
                    237, 43, 248, 101, 247, 195, 180, 148, 17, 159, 137, 251, 177, 195, 176,
                ],
            ),
            (
                "gguf-q8-0",
                [
                    197, 80, 246, 171, 124, 36, 68, 50, 255, 28, 129, 218, 31, 27, 163, 117, 191,
                    93, 248, 207, 70, 59, 254, 85, 182, 94, 245, 32, 160, 226, 124, 144,
                ],
            ),
            (
                "gguf-q4-1",
                [
                    61, 228, 152, 223, 125, 58, 108, 238, 19, 205, 52, 71, 92, 74, 100, 177, 41,
                    26, 21, 159, 247, 54, 77, 249, 20, 126, 181, 1, 181, 36, 206, 66,
                ],
            ),
            (
                "gguf-q5-1",
                [
                    221, 4, 229, 94, 181, 122, 78, 253, 53, 67, 149, 170, 190, 19, 60, 117, 146,
                    182, 59, 88, 248, 51, 156, 28, 123, 64, 217, 211, 95, 77, 219, 6,
                ],
            ),
            (
                "gguf-q4-k",
                [
                    182, 100, 11, 74, 211, 191, 238, 179, 46, 56, 192, 198, 9, 64, 171, 204, 27,
                    13, 119, 54, 181, 163, 127, 239, 226, 212, 112, 119, 104, 134, 169, 242,
                ],
            ),
            (
                "gguf-q5-k",
                [
                    44, 192, 125, 204, 152, 192, 111, 231, 12, 158, 89, 147, 241, 135, 58, 62, 233,
                    91, 195, 88, 161, 176, 135, 90, 196, 47, 249, 137, 139, 158, 200, 251,
                ],
            ),
            (
                "gguf-q6-k",
                [
                    24, 131, 184, 61, 7, 56, 59, 45, 29, 35, 185, 84, 63, 209, 174, 59, 56, 98,
                    158, 130, 12, 226, 224, 216, 167, 181, 49, 72, 246, 3, 80, 115,
                ],
            ),
            (
                "gguf-q2-k",
                [
                    45, 251, 190, 124, 255, 102, 3, 40, 65, 237, 3, 103, 145, 114, 248, 151, 174,
                    136, 7, 141, 57, 130, 64, 147, 131, 212, 242, 8, 30, 193, 249, 249,
                ],
            ),
            (
                "gguf-q3-k",
                [
                    196, 161, 134, 104, 14, 237, 1, 160, 202, 201, 15, 151, 160, 51, 141, 98, 244,
                    77, 162, 121, 66, 109, 134, 100, 165, 251, 23, 249, 124, 131, 91, 43,
                ],
            ),
            (
                "ggml-iq4-literal-codebook",
                [
                    157, 52, 175, 145, 67, 238, 6, 16, 143, 133, 60, 58, 168, 201, 164, 251, 128,
                    39, 201, 19, 141, 9, 127, 177, 125, 114, 207, 213, 162, 52, 45, 118,
                ],
            ),
            (
                "gguf-iq4-nl",
                [
                    134, 36, 24, 146, 200, 69, 32, 236, 250, 158, 39, 122, 7, 23, 168, 92, 190,
                    243, 225, 198, 17, 53, 59, 208, 99, 196, 63, 113, 144, 141, 187, 20,
                ],
            ),
            (
                "gguf-iq4-xs",
                [
                    230, 246, 50, 122, 88, 158, 240, 96, 176, 57, 24, 214, 16, 245, 235, 69, 212,
                    143, 116, 213, 144, 185, 201, 116, 161, 73, 80, 235, 155, 45, 37, 76,
                ],
            ),
            (
                "ggml-iq2-xxs-grid",
                [
                    120, 203, 76, 146, 78, 21, 163, 72, 64, 63, 238, 22, 240, 82, 109, 223, 70,
                    117, 104, 94, 96, 13, 4, 127, 129, 95, 235, 33, 39, 192, 11, 78,
                ],
            ),
            (
                "ggml-iq2-xs-grid",
                [
                    241, 82, 14, 231, 101, 6, 156, 89, 20, 94, 216, 175, 72, 138, 49, 42, 189, 244,
                    235, 64, 189, 8, 101, 10, 197, 105, 242, 45, 60, 246, 248, 181,
                ],
            ),
            (
                "ggml-iq2-s-grid",
                [
                    162, 155, 104, 233, 175, 153, 101, 54, 193, 111, 184, 161, 23, 166, 78, 161,
                    244, 205, 215, 56, 42, 212, 237, 33, 123, 35, 39, 88, 254, 11, 136, 164,
                ],
            ),
            (
                "ggml-iq3-xxs-grid",
                [
                    234, 237, 46, 7, 218, 72, 102, 90, 36, 11, 221, 159, 112, 151, 245, 251, 192,
                    92, 19, 26, 131, 72, 67, 108, 106, 235, 164, 90, 6, 48, 201, 76,
                ],
            ),
            (
                "ggml-iq3-s-grid",
                [
                    144, 105, 29, 63, 156, 121, 52, 109, 119, 54, 46, 95, 71, 53, 116, 51, 193, 40,
                    245, 184, 94, 16, 156, 196, 136, 211, 82, 19, 62, 92, 245, 195,
                ],
            ),
            (
                "ggml-iq1-grid",
                [
                    185, 10, 26, 22, 6, 150, 16, 95, 155, 236, 31, 228, 147, 88, 234, 130, 94, 73,
                    29, 152, 143, 219, 12, 98, 58, 248, 209, 154, 117, 162, 177, 122,
                ],
            ),
            (
                "ggml-iq-sign-mask",
                [
                    168, 193, 220, 155, 58, 5, 255, 80, 8, 170, 139, 175, 243, 255, 115, 39, 180,
                    28, 196, 111, 113, 239, 40, 249, 225, 13, 208, 246, 30, 107, 64, 149,
                ],
            ),
            (
                "gguf-iq2-xxs",
                [
                    30, 246, 44, 52, 120, 95, 63, 142, 157, 55, 219, 45, 116, 54, 176, 161, 48,
                    104, 82, 139, 68, 148, 245, 153, 35, 159, 197, 0, 211, 122, 62, 2,
                ],
            ),
            (
                "gguf-iq2-xs",
                [
                    197, 252, 162, 15, 6, 226, 252, 212, 72, 202, 62, 142, 170, 66, 202, 204, 84,
                    95, 193, 240, 215, 167, 38, 165, 234, 221, 69, 220, 254, 45, 18, 122,
                ],
            ),
            (
                "gguf-iq2-s",
                [
                    15, 9, 82, 165, 38, 224, 216, 170, 100, 181, 211, 63, 76, 123, 46, 130, 59,
                    127, 168, 118, 25, 78, 213, 205, 5, 156, 51, 244, 220, 47, 186, 123,
                ],
            ),
            (
                "gguf-iq3-xxs",
                [
                    228, 235, 74, 209, 198, 37, 170, 168, 96, 144, 98, 246, 189, 126, 26, 108, 186,
                    11, 10, 89, 18, 155, 145, 98, 197, 29, 38, 58, 61, 239, 17, 125,
                ],
            ),
            (
                "gguf-iq3-s",
                [
                    154, 15, 249, 237, 20, 118, 105, 16, 147, 246, 217, 80, 124, 0, 36, 12, 158,
                    32, 215, 201, 191, 243, 91, 123, 157, 42, 248, 1, 138, 76, 74, 190,
                ],
            ),
            (
                "gguf-iq1-s",
                [
                    0, 36, 64, 135, 139, 146, 0, 180, 98, 63, 242, 156, 62, 251, 221, 81, 116, 12,
                    158, 149, 190, 51, 137, 75, 115, 202, 200, 135, 223, 88, 181, 84,
                ],
            ),
            (
                "gguf-iq1-m",
                [
                    248, 112, 95, 241, 32, 112, 0, 104, 85, 252, 182, 229, 240, 95, 71, 179, 104,
                    205, 24, 175, 239, 231, 177, 83, 116, 242, 178, 220, 217, 38, 140, 197,
                ],
            ),
            (
                "ggml-q1-literal-codebook",
                [
                    139, 100, 102, 137, 224, 113, 219, 243, 186, 171, 115, 87, 174, 109, 144, 222,
                    226, 251, 218, 121, 55, 127, 44, 14, 4, 66, 90, 218, 218, 193, 199, 4,
                ],
            ),
            (
                "gguf-q1-0",
                [
                    31, 10, 255, 27, 63, 214, 139, 67, 106, 85, 50, 181, 74, 205, 66, 35, 133, 119,
                    124, 72, 199, 147, 66, 217, 68, 246, 167, 120, 231, 169, 52, 185,
                ],
            ),
            (
                "gguf-q2-0",
                [
                    8, 248, 241, 113, 171, 252, 249, 204, 204, 70, 170, 44, 172, 73, 77, 222, 249,
                    0, 167, 78, 142, 106, 59, 164, 142, 158, 209, 77, 5, 1, 53, 254,
                ],
            ),
            (
                "gguf-tq2-0",
                [
                    5, 184, 202, 39, 177, 88, 135, 253, 188, 211, 219, 138, 143, 191, 186, 7, 124,
                    88, 61, 233, 5, 174, 255, 108, 242, 116, 144, 6, 144, 208, 242, 88,
                ],
            ),
            (
                "ggml-tq1-literal-grid",
                [
                    173, 127, 86, 120, 31, 120, 4, 241, 59, 183, 62, 178, 124, 67, 204, 19, 234,
                    22, 8, 208, 200, 60, 134, 40, 63, 174, 226, 123, 192, 205, 65, 138,
                ],
            ),
            (
                "gguf-tq1-0",
                [
                    60, 179, 199, 74, 156, 193, 221, 100, 162, 39, 251, 67, 207, 85, 5, 133, 106,
                    96, 97, 190, 117, 139, 235, 123, 248, 139, 97, 139, 207, 41, 146, 5,
                ],
            ),
        ];
        let new: &[(&str, [u8; 32])] = &[
            (
                "ggml-fp4-literal-codebook",
                [
                    92, 59, 168, 94, 8, 55, 247, 79, 51, 98, 215, 157, 84, 180, 73, 118, 127, 221,
                    226, 166, 198, 42, 166, 126, 44, 77, 128, 244, 207, 42, 16, 226,
                ],
            ),
            (
                "ggml-mxfp4-scale-codebook",
                [
                    15, 222, 58, 47, 86, 122, 105, 216, 8, 88, 74, 210, 77, 123, 148, 79, 93, 132,
                    221, 217, 121, 120, 17, 83, 233, 133, 184, 250, 215, 203, 64, 74,
                ],
            ),
            (
                "ggml-nvfp4-scale-codebook",
                [
                    92, 203, 141, 16, 90, 137, 11, 251, 109, 193, 158, 169, 227, 218, 115, 240,
                    117, 201, 236, 137, 168, 85, 115, 119, 211, 188, 64, 117, 178, 58, 34, 184,
                ],
            ),
            (
                "gguf-mxfp4",
                [
                    174, 100, 139, 150, 240, 28, 88, 116, 192, 131, 21, 150, 234, 145, 213, 35,
                    129, 62, 84, 188, 24, 56, 234, 184, 166, 136, 163, 241, 60, 208, 94, 36,
                ],
            ),
            (
                "gguf-nvfp4",
                [
                    221, 251, 108, 95, 246, 86, 127, 44, 217, 192, 182, 134, 109, 111, 124, 13, 47,
                    246, 191, 255, 69, 215, 101, 98, 112, 81, 235, 188, 250, 139, 147, 72,
                ],
            ),
        ];
        assert_eq!(
            &crate::STANDARD_FORMAT_ALIASES[..55],
            old.iter().map(|v| v.0).collect::<Vec<_>>().as_slice()
        );
        assert_eq!(
            &crate::STANDARD_FORMAT_ALIASES[55..60],
            new.iter().map(|v| v.0).collect::<Vec<_>>().as_slice()
        );
        for (name, expected) in old.iter().chain(new) {
            let entry = registry
                .resolve(&standard_alias(&registry, name).expect("ID"))
                .expect("entry");
            assert_eq!(
                entry.body_hash().expect("body hash").digest(),
                expected,
                "{name}"
            );
        }
        for (alias, expected) in [
            (
                "gguf-mxfp4",
                include_bytes!("../tests/fixtures/f32-lookup/canonical/gguf-mxfp4.body").as_slice(),
            ),
            (
                "gguf-nvfp4",
                include_bytes!("../tests/fixtures/f32-lookup/canonical/gguf-nvfp4.body").as_slice(),
            ),
        ] {
            let body = registry
                .resolve_block_storage(&reference(&registry, alias))
                .expect("body");
            let mut writer = CanonicalWriter::new();
            writer.u8(4);
            body.encode(&mut writer);
            assert_eq!(writer.body(), expected);
        }
    }
    #[test]
    fn selected_lookup_counts_and_complete_descriptor_boundaries_preserve_old_code_caps() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        for (name, expected) in [("gguf-mxfp4", 2403), ("gguf-nvfp4", 2622)] {
            let d = draft(&registry, name);
            assert_eq!(units(&registry, &d), expected);
            for (slot, error) in [
                (0, BlockProfileDefect::ScaleLookupFieldLimit),
                (1, BlockProfileDefect::ScaleLookupBitLimit),
                (2, BlockProfileDefect::ScaleLookupAssignmentLimit),
                (3, BlockProfileDefect::ScaleLookupLimit),
                (4, BlockProfileDefect::GridDescriptorLimit),
            ] {
                let BlockScaleField::LookupF32 {
                    index_bit_positions,
                    output_parameters,
                    ..
                } = &d.scale_field
                else {
                    panic!("scale")
                };
                let count = match slot {
                    0 => index_bit_positions.len() as u64,
                    1 => index_bit_positions.iter().map(|v| v.len() as u64).sum(),
                    2 | 3 => output_parameters.len() as u64,
                    _ => expected,
                };
                for low in [count - 1, 0] {
                    let mut limits = BlockProfileLimits::default();
                    match slot {
                        0 => limits.lookup.fields = low,
                        1 => limits.lookup.input_bits = low,
                        2 => limits.lookup.output_assignments = low,
                        3 => limits.lookup.table_lookups = low,
                        _ => limits.lookup.descriptor_items = low,
                    }
                    assert_eq!(
                        BlockStorageSemantics::validate(d.clone(), &registry, limits).err(),
                        Some(profile(error))
                    );
                }
            }
        }
        let all = book(
            &mut registry,
            "readiness-i8-all-values",
            "int8",
            (0..=255).collect(),
        );
        let raw = include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-0.body");
        let scales = book(
            &mut registry,
            "readiness-f32-scales-0",
            "fp32",
            raw[raw.len() - 1033..raw.len() - 9].to_vec(),
        );
        let mut d = draft(&registry, "gguf-mxfp4");
        d.block_elements = 165;
        d.block_bytes = 166;
        d.codes = BlockCodes::Integer {
            bits: 8,
            transform: IntegerCodeTransform::UnsignedBias(0),
            bit_positions: (0..165)
                .map(|i| (0..8).map(|b| 8 * (i + 1) + b).collect())
                .collect(),
        };
        d.scale_field = BlockScaleField::LookupF32 {
            codebook: scales.clone(),
            index_bits: 8,
            index_bit_positions: vec![(0..8).collect()],
            output_parameters: vec![0; 165],
            forbidden_indices: vec![0; 32],
        };
        d.reconstruction = BlockReconstruction::ExactF32ScaleLiteralLookup { codebook: all };
        assert_eq!(units(&registry, &d), 4096);
        assert_eq!(165 * 8, 1320);
        assert!(1320 <= BlockProfileLimits::default().code_bit_positions);
        BlockStorageSemantics::validate(d.clone(), &registry, BlockProfileLimits::default())
            .expect("complete hard bound");
        let mut beyond = d.clone();
        beyond.block_elements = 166;
        beyond.block_bytes = 167;
        let BlockCodes::Integer { bit_positions, .. } = &mut beyond.codes else {
            panic!("codes")
        };
        bit_positions.push((0..8).map(|bit| 1328 + bit).collect());
        let BlockScaleField::LookupF32 {
            output_parameters, ..
        } = &mut beyond.scale_field
        else {
            panic!("scale")
        };
        output_parameters.push(0);
        assert_eq!(166 * 8, 1328);
        assert!(1328 <= BlockProfileLimits::default().code_bit_positions);
        let BlockCodes::Integer { bit_positions, .. } = &beyond.codes else {
            panic!("codes")
        };
        let maximum_bit = bit_positions
            .iter()
            .flatten()
            .max()
            .expect("physical code bit");
        assert!(u64::from(*maximum_bit) < beyond.block_bytes * 8);
        assert_eq!(
            BlockStorageSemantics::validate(beyond, &registry, BlockProfileLimits::default()).err(),
            Some(profile(BlockProfileDefect::GridDescriptorLimit))
        );
        let longer = book(
            &mut registry,
            "readiness-f32-scales-00",
            "fp32",
            raw[raw.len() - 1033..raw.len() - 9].to_vec(),
        );
        let BlockScaleField::LookupF32 { codebook, .. } = &mut d.scale_field else {
            panic!("scale")
        };
        *codebook = longer;
        assert_eq!(
            BlockStorageSemantics::validate(d, &registry, BlockProfileLimits::default()).err(),
            Some(profile(BlockProfileDefect::GridDescriptorLimit))
        );
    }
    #[test]
    fn malformed_lookup_maps_and_bitmap_select_precise_typed_refusals() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        for (case, error) in [
            (0, BlockProfileDefect::ParameterMapShape),
            (1, BlockProfileDefect::DuplicateBitPosition),
            (2, BlockProfileDefect::ScaleCodeOverlap),
            (3, BlockProfileDefect::BitPositionOutOfBounds),
            (4, BlockProfileDefect::ParameterMapShape),
            (5, BlockProfileDefect::ParameterIndexOutOfBounds),
            (6, BlockProfileDefect::ScaleLookupBitmapLength),
            (7, BlockProfileDefect::ScaleLookupNoAdmittedIndex),
            (8, BlockProfileDefect::InvalidParameterWidth),
            (9, BlockProfileDefect::InvalidParameterWidth),
        ] {
            let mut d = draft(&registry, "gguf-mxfp4");
            let BlockScaleField::LookupF32 {
                index_bits,
                index_bit_positions,
                output_parameters,
                forbidden_indices,
                ..
            } = &mut d.scale_field
            else {
                panic!("scale")
            };
            match case {
                0 => {
                    index_bit_positions[0].pop();
                }
                1 => index_bit_positions[0][1] = index_bit_positions[0][0],
                2 => index_bit_positions[0][0] = 8,
                3 => index_bit_positions[0][0] = 136,
                4 => {
                    output_parameters.pop();
                }
                5 => output_parameters[0] = 1,
                6 => {
                    forbidden_indices.pop();
                }
                7 => forbidden_indices.fill(255),
                8 => *index_bits = 0,
                _ => *index_bits = 9,
            }
            assert_eq!(
                BlockStorageSemantics::validate(d, &registry, BlockProfileLimits::default()).err(),
                Some(profile(error)),
                "case {case}"
            );
        }
        let two = book(
            &mut registry,
            "readiness-two-scales",
            "fp32",
            vec![0, 0, 0, 0, 0, 0, 128, 63],
        );
        let mut d = draft(&registry, "gguf-mxfp4");
        let BlockScaleField::LookupF32 {
            codebook,
            index_bits,
            index_bit_positions,
            forbidden_indices,
            ..
        } = &mut d.scale_field
        else {
            panic!("scale")
        };
        *codebook = two;
        *index_bits = 1;
        *index_bit_positions = vec![vec![0]];
        *forbidden_indices = vec![0];
        BlockStorageSemantics::validate(d.clone(), &registry, BlockProfileLimits::default())
            .expect("genuine two-entry body");
        let BlockScaleField::LookupF32 {
            forbidden_indices, ..
        } = &mut d.scale_field
        else {
            panic!("scale")
        };
        forbidden_indices[0] = 128;
        assert_eq!(
            BlockStorageSemantics::validate(d, &registry, BlockProfileLimits::default()).err(),
            Some(profile(BlockProfileDefect::ScaleLookupBitmapUnusedBits))
        );
    }
    #[test]
    fn all_scale_code_blocks_and_each_physical_lane_bit_match_independent_words() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        type Case = (&'static str, usize, usize, &'static [u8], &'static [u8]);
        let cases: &[Case] = &[
            (
                "gguf-mxfp4",
                17,
                32,
                include_bytes!("../tests/fixtures/f32-lookup/physical/mxfp4.all-scale-code.blocks"),
                include_bytes!(
                    "../tests/fixtures/f32-lookup/physical/mxfp4.numeric-helper-expected.f32le"
                ),
            ),
            (
                "gguf-nvfp4",
                36,
                64,
                include_bytes!("../tests/fixtures/f32-lookup/physical/nvfp4.all-scale-code.blocks"),
                include_bytes!(
                    "../tests/fixtures/f32-lookup/physical/nvfp4.numeric-helper-expected.f32le"
                ),
            ),
            (
                "gguf-mxfp4",
                17,
                32,
                include_bytes!(
                    "../tests/fixtures/f32-lookup/physical/mxfp4.lane-bit-isolation.blocks"
                ),
                include_bytes!(
                    "../tests/fixtures/f32-lookup/physical/mxfp4.lane-bit-isolation.f32le"
                ),
            ),
            (
                "gguf-nvfp4",
                36,
                64,
                include_bytes!(
                    "../tests/fixtures/f32-lookup/physical/nvfp4.lane-bit-isolation.blocks"
                ),
                include_bytes!(
                    "../tests/fixtures/f32-lookup/physical/nvfp4.lane-bit-isolation.f32le"
                ),
            ),
        ];
        for (name, bytes, elements, source, expected) in cases {
            let storage = reference(&registry, name);
            let mut usage = budget(u64::MAX, u64::MAX, u64::MAX);
            for (index, block) in source.chunks_exact(*bytes).enumerate() {
                let mut output = vec![0xdead_beef; *elements];
                let before = usage;
                let result = decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: block,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut usage,
                );
                if *name == "gguf-mxfp4" && block[0] == 255 {
                    assert_eq!(
                        result.err(),
                        Some(NumericError::BlockDecode(
                            BlockDecodeDefect::ForbiddenScaleIndex {
                                field: 0,
                                index: 255
                            }
                        ))
                    );
                    assert_eq!(usage, before);
                    assert!(output.iter().all(|v| *v == 0xdead_beef));
                } else {
                    result.expect("admitted physical block");
                    assert_eq!(
                        output,
                        words(&expected[index * elements * 4..(index + 1) * elements * 4]),
                        "{name} block {index}"
                    );
                }
            }
        }
        let mx = registry
            .resolve_literal_codebook(&reference(&registry, "ggml-mxfp4-scale-codebook"))
            .expect("table");
        assert_eq!(
            &mx.raw_little_endian()[255 * 4..256 * 4],
            &0x7f00_0000_u32.to_le_bytes()
        );
    }
    #[test]
    fn every_declared_scale_field_is_refused_before_zero_coefficients_and_commit() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut d = draft(&registry, "gguf-nvfp4");
        let BlockScaleField::LookupF32 {
            forbidden_indices, ..
        } = &mut d.scale_field
        else {
            panic!("scale")
        };
        forbidden_indices[0] = (1 << 1) | (1 << 2);
        let storage = register_block(&mut registry, "readiness-forbidden-fields", d);
        for (scales, field, index) in [
            ([2, 0, 0, 0], 0, 2),
            ([0, 1, 0, 0], 1, 1),
            ([0, 0, 2, 0], 2, 2),
            ([0, 0, 0, 1], 3, 1),
            ([0, 1, 2, 1], 1, 1),
            ([0, 0, 2, 1], 2, 2),
        ] {
            let mut source = [0_u8; 36];
            source[..4].copy_from_slice(&scales);
            let mut output = [0xdead_beef; 64];
            let mut usage = budget(1, 36, 64);
            let before = usage;
            assert_eq!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &source,
                        offset: 0,
                        order: ScalarByteOrder::Little
                    },
                    &mut output,
                    &mut usage
                )
                .err(),
                Some(NumericError::BlockDecode(
                    BlockDecodeDefect::ForbiddenScaleIndex { field, index }
                ))
            );
            assert_eq!(usage, before);
            assert_eq!(output, [0xdead_beef; 64]);
        }
    }
    #[test]
    fn mixed_old_and_new_operations_share_all_three_atomic_budget_dimensions() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let old = reference(&registry, "gguf-q8-0");
        let old_bytes = include_bytes!("../tests/fixtures/f32-lookup-gap/mixed/q8-0.block");
        let old_expected = words(include_bytes!(
            "../tests/fixtures/f32-lookup-gap/mixed/q8-0.f32le"
        ));
        type Case = (&'static str, u64, usize, &'static [u8], &'static [u8]);
        let cases: [Case; 2] = [
            (
                "gguf-mxfp4",
                17_u64,
                32_usize,
                include_bytes!("../tests/fixtures/f32-lookup-gap/mixed/mxfp4.block").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup-gap/mixed/mxfp4.f32le").as_slice(),
            ),
            (
                "gguf-nvfp4",
                36,
                64,
                include_bytes!("../tests/fixtures/f32-lookup-gap/mixed/nvfp4.block").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup-gap/mixed/nvfp4.f32le").as_slice(),
            ),
        ];
        for (name, bytes, elements, input, expected) in cases {
            let storage = reference(&registry, name);
            for (dimension, error) in [
                (0, BlockDecodeDefect::BlockLimit),
                (1, BlockDecodeDefect::InputByteLimit),
                (2, BlockDecodeDefect::OutputElementLimit),
            ] {
                for after_two in [false, true] {
                    let mut limits = BlockDecodeLimits {
                        blocks: if after_two { 3 } else { 2 },
                        input_bytes: 34 + bytes * if after_two { 2 } else { 1 },
                        output_elements: 32 + elements as u64 * if after_two { 2 } else { 1 },
                    };
                    match dimension {
                        0 => limits.blocks = if after_two { 2 } else { 1 },
                        1 => limits.input_bytes = 34 + bytes - u64::from(!after_two),
                        _ => limits.output_elements = 32 + elements as u64 - u64::from(!after_two),
                    }
                    let mut usage = BlockDecodeBudget::new(limits);
                    let mut old_output = [0; 32];
                    decode_block(
                        &registry,
                        &old,
                        BlockInput {
                            bytes: old_bytes,
                            offset: 0,
                            order: ScalarByteOrder::Little,
                        },
                        &mut old_output,
                        &mut usage,
                    )
                    .expect("old block");
                    assert_eq!(old_output.as_slice(), old_expected.as_slice());
                    if after_two {
                        let mut positive = vec![0; elements];
                        decode_block(
                            &registry,
                            &storage,
                            BlockInput {
                                bytes: input,
                                offset: 0,
                                order: ScalarByteOrder::Little,
                            },
                            &mut positive,
                            &mut usage,
                        )
                        .expect("positive mixed commit");
                        assert_eq!(positive, words(expected));
                    }
                    let before = usage;
                    let mut output = vec![0xdead_beef; elements];
                    assert_eq!(
                        decode_block(
                            &registry,
                            &storage,
                            BlockInput {
                                bytes: input,
                                offset: 0,
                                order: ScalarByteOrder::Little
                            },
                            &mut output,
                            &mut usage
                        )
                        .err(),
                        Some(NumericError::BlockDecode(error))
                    );
                    assert_eq!(usage, before);
                    assert!(output.iter().all(|v| *v == 0xdead_beef));
                }
            }
            let mut usage = budget(2, 34 + bytes, 32 + elements as u64);
            let mut old_output = [0; 32];
            let mut output = vec![0; elements];
            decode_block(
                &registry,
                &old,
                BlockInput {
                    bytes: old_bytes,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut old_output,
                &mut usage,
            )
            .expect("old exact");
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: input,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut output,
                &mut usage,
            )
            .expect("new exact");
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (2, 34 + bytes, 32 + elements as u64)
            );
            assert_eq!(output, words(expected));
        }
    }
    #[test]
    fn range_order_output_and_private_counter_failures_leave_lookup_outputs_untouched() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = reference(&registry, "gguf-mxfp4");
        let source = include_bytes!("../tests/fixtures/f32-lookup-gap/mixed/mxfp4.block");
        for (offset, order, length, source_len, error) in [
            (
                0,
                ScalarByteOrder::Big,
                32,
                17,
                BlockDecodeDefect::OrderMismatch,
            ),
            (
                u64::MAX,
                ScalarByteOrder::Little,
                32,
                17,
                BlockDecodeDefect::RangeOverflow,
            ),
            (
                0,
                ScalarByteOrder::Little,
                32,
                16,
                BlockDecodeDefect::RangeOutOfBounds,
            ),
            (
                0,
                ScalarByteOrder::Little,
                31,
                17,
                BlockDecodeDefect::OutputLengthMismatch,
            ),
        ] {
            let mut usage = budget(1, 17, 32);
            let before = usage;
            let mut output = vec![0xdead_beef; length];
            assert_eq!(
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &source[..source_len],
                        offset,
                        order
                    },
                    &mut output,
                    &mut usage
                )
                .err(),
                Some(NumericError::BlockDecode(error))
            );
            assert_eq!(usage, before);
            assert!(output.iter().all(|v| *v == 0xdead_beef));
        }
        let mut usage = BlockDecodeBudget {
            limits: BlockDecodeLimits {
                blocks: u64::MAX,
                input_bytes: u64::MAX,
                output_elements: u64::MAX,
            },
            blocks: u64::MAX,
            input_bytes: 0,
            output_elements: 0,
        };
        let before = usage;
        let mut output = [0xdead_beef; 32];
        assert_eq!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: source,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut usage
            )
            .err(),
            Some(NumericError::BlockDecode(
                BlockDecodeDefect::CounterOverflow
            ))
        );
        assert_eq!(usage, before);
        assert_eq!(output, [0xdead_beef; 32]);
    }
    #[test]
    fn private_general_packer_below_lattice_witnesses_remain_nonphysical() {
        for (value, exponent, expected) in [
            (1, -150, 0),
            (-1, -150, 0x8000_0000),
            (3, -150, 2),
            (16777215, -150, 0x0080_0000),
            (1, -4096, 0),
        ] {
            assert_eq!(pack_lattice(value, exponent), expected);
        }
    }

    #[test]
    fn generic_f32_samples_and_every_i8_coefficient_match_independent_complete_bodies() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        let coefficient = book(
            &mut registry,
            "readiness-i8-all-values",
            "int8",
            (0..=255).collect(),
        );
        type Case = (
            &'static str,
            &'static str,
            &'static [u8],
            &'static [u8],
            &'static [u8],
            &'static [u8],
        );
        let cases: &[Case] = &[
            (
                "readiness-f32-scales-0",
                "readiness-f32-block-0",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-0.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-0.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-0.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-0.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-1",
                "readiness-f32-block-1",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-1.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-1.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-1.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-1.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-2",
                "readiness-f32-block-2",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-2.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-2.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-2.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-2.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-3",
                "readiness-f32-block-3",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-3.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-3.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-3.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-3.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-4",
                "readiness-f32-block-4",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-4.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-4.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-4.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-4.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-5",
                "readiness-f32-block-5",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-5.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-5.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-5.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-5.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-6",
                "readiness-f32-block-6",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-6.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-6.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-6.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-6.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-7",
                "readiness-f32-block-7",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-7.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-7.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-7.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-7.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-8",
                "readiness-f32-block-8",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-8.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-8.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-8.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-8.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-9",
                "readiness-f32-block-9",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-9.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-9.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-9.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-9.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-10",
                "readiness-f32-block-10",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-10.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-10.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-10.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-10.f32le").as_slice(),
            ),
            (
                "readiness-f32-scales-11",
                "readiness-f32-block-11",
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-scales-11.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/custom/readiness-f32-block-11.body")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-11.blocks").as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/generic/generic-11.f32le").as_slice(),
            ),
        ];
        for (scale_name, block_name, scale_body, expected_body, source, expected) in cases {
            let scale = book(
                &mut registry,
                scale_name,
                "fp32",
                scale_body[scale_body.len() - 1033..scale_body.len() - 9].to_vec(),
            );
            let d = BlockStorageDraft {
                block_elements: 8,
                block_bytes: 9,
                codes: BlockCodes::Integer {
                    bits: 8,
                    transform: IntegerCodeTransform::UnsignedBias(0),
                    bit_positions: (0..8)
                        .map(|row| (0..8).map(|bit| (8 * (row + 1) + bit) as u32).collect())
                        .collect(),
                },
                scale_field: BlockScaleField::LookupF32 {
                    codebook: scale,
                    index_bits: 8,
                    index_bit_positions: vec![(0..8).collect()],
                    output_parameters: vec![0; 8],
                    forbidden_indices: vec![0; 32],
                },
                scale: reference(&registry, "fp32"),
                output: reference(&registry, "fp32"),
                reconstruction: BlockReconstruction::ExactF32ScaleLiteralLookup {
                    codebook: coefficient.clone(),
                },
                wire_order: ScalarByteOrder::Little,
                roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("roles"),
            };
            let storage = register_block(&mut registry, block_name, d);
            let body = registry
                .resolve_block_storage(&storage)
                .expect("complete body");
            let mut writer = CanonicalWriter::new();
            writer.u8(4);
            body.encode(&mut writer);
            assert_eq!(writer.body(), *expected_body);
            assert_eq!(source.len() / 9 * 8 * 4, expected.len());
            let mut usage = budget(
                (source.len() / 9) as u64,
                source.len() as u64,
                (expected.len() / 4) as u64,
            );
            for (index, block) in source.as_chunks::<9>().0.iter().enumerate() {
                let mut output = [0xdead_beef; 8];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: block,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut output,
                    &mut usage,
                )
                .expect("generic decode");
                assert_eq!(
                    output.as_slice(),
                    words(&expected[index * 32..(index + 1) * 32]).as_slice(),
                    "{block_name} block {index}"
                );
            }
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (
                    (source.len() / 9) as u64,
                    source.len() as u64,
                    (expected.len() / 4) as u64
                )
            );
        }
    }
    #[test]
    fn complete_full_reference_conflicts_and_earlier_kind_refusals_keep_original_traversal() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let original = reference(&registry, "ggml-fp4-literal-codebook");
        let old = registry
            .resolve_literal_codebook(&original)
            .expect("old table");
        let changed = registry
            .validate_literal_codebook(
                crate::LiteralCodebookDraft {
                    element: old.element().clone(),
                    storage: old.storage().cloned(),
                    entries: old.entries(),
                    lanes: old.lanes(),
                    raw_little_endian: {
                        let mut bytes = old.raw_little_endian().to_vec();
                        bytes[0] = 1;
                        bytes
                    },
                    roles: old.roles().clone(),
                },
                crate::LiteralCodebookLimits::default(),
            )
            .expect("changed but valid literal body");
        let changed = RegisteredSemantic::new(
            original.id().clone(),
            SemanticBody::LiteralCodebook(changed),
        );
        let conflict = RegisteredSemanticRef::of(&changed).expect("complete changed reference");
        let missing = RegisteredSemantic::new(
            RegisteredSemanticId::new(
                SemanticNamespace::new("numeric").expect("namespace"),
                SemanticName::new("readiness-unregistered-coefficient").expect("name"),
                SemanticVersion::new(1),
                crate::literal_codebook_schema_hash().expect("schema"),
            ),
            changed.body().clone(),
        );
        let missing = RegisteredSemanticRef::of(&missing).expect("real unregistered body");
        for later in [conflict.clone(), missing] {
            let mut d = draft(&registry, "gguf-mxfp4");
            let BlockReconstruction::ExactF32ScaleLiteralLookup { codebook } =
                &mut d.reconstruction
            else {
                panic!("reconstruction")
            };
            *codebook = later.clone();
            for outer in [0, 1] {
                let mut bad = d.clone();
                if outer == 0 {
                    bad.scale = original.clone();
                } else {
                    bad.output = original.clone();
                }
                let error =
                    BlockStorageSemantics::validate(bad, &registry, BlockProfileLimits::default())
                        .expect_err("earlier kind");
                assert_eq!(
                    error,
                    NumericError::SemanticKindMismatch {
                        id: Box::new(original.id().clone()),
                        expected: SemanticKind::NumericFormat,
                        found: SemanticKind::LiteralCodebook
                    }
                );
            }
            let error =
                BlockStorageSemantics::validate(d, &registry, BlockProfileLimits::default())
                    .expect_err("later genuine conflict");
            if later == conflict {
                assert_eq!(
                    error,
                    NumericError::SemanticBodyConflict {
                        id: Box::new(later.id().clone())
                    }
                );
            } else {
                assert_eq!(
                    error,
                    NumericError::UnknownSemantic {
                        id: Box::new(later.id().clone())
                    }
                );
            }
        }
        let fp32 = reference(&registry, "fp32");
        let descriptor = registry
            .resolve_format(fp32.id())
            .expect("fp32")
            .descriptor()
            .clone();
        let changed_scalar = RegisteredSemantic::new(
            fp32.id().clone(),
            SemanticBody::NumericFormat(NumericFormat::new(
                descriptor,
                NumericRoleSet::new(&[NumericRole::Storage]).expect("different valid roles"),
            )),
        );
        let changed_scalar_ref =
            RegisteredSemanticRef::of(&changed_scalar).expect("changed scalar reference");
        let mut d = draft(&registry, "gguf-mxfp4");
        d.scale = changed_scalar_ref.clone();
        let BlockReconstruction::ExactF32ScaleLiteralLookup { codebook } = &mut d.reconstruction
        else {
            panic!("reconstruction")
        };
        *codebook = original;
        assert_eq!(
            BlockStorageSemantics::validate(d, &registry, BlockProfileLimits::default()).err(),
            Some(NumericError::SemanticBodyConflict {
                id: Box::new(fp32.id().clone())
            })
        );
        let literal = reference(&registry, "ggml-mxfp4-scale-codebook");
        let body = registry
            .resolve_literal_codebook(&literal)
            .expect("scale table");
        let literal_draft = crate::LiteralCodebookDraft {
            element: body.element().clone(),
            storage: Some(changed_scalar_ref),
            entries: body.entries(),
            lanes: body.lanes(),
            raw_little_endian: body.raw_little_endian().to_vec(),
            roles: body.roles().clone(),
        };
        assert_eq!(
            registry
                .validate_literal_codebook(literal_draft, crate::LiteralCodebookLimits::default())
                .err(),
            Some(NumericError::SemanticBodyConflict {
                id: Box::new(fp32.id().clone())
            })
        );
        let mut foreign = NumericRegistry::new();
        foreign
            .register(changed_scalar)
            .expect("actual foreign scalar");
        assert_eq!(
            foreign
                .register(
                    registry
                        .resolve_ref(&literal)
                        .expect("valid original table")
                        .clone()
                )
                .err(),
            Some(NumericError::SemanticBodyConflict {
                id: Box::new(fp32.id().clone())
            })
        );
        let d = crate::LiteralCodebookDraft {
            element: body.element().clone(),
            storage: body.storage().cloned(),
            entries: body.entries(),
            lanes: body.lanes(),
            raw_little_endian: body.raw_little_endian().to_vec(),
            roles: NumericRoleSet::new(&[NumericRole::Compute]).expect("wrong role"),
        };
        assert_eq!(
            registry
                .validate_literal_codebook(d, crate::LiteralCodebookLimits::default())
                .err(),
            Some(NumericError::LiteralCodebook(
                crate::LiteralCodebookDefect::RoleMismatch
            ))
        );
    }
    #[test]
    fn valid_wrong_literal_profiles_fail_association_without_registering_invalid_bodies() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        for scalar in ["uint8", "int32"] {
            let id = standard_alias(&registry, scalar).expect("integer ID");
            let storage = reference(&registry, scalar);
            let width = if scalar == "uint8" { 1 } else { 4 };
            let body = registry
                .validate_literal_codebook(
                    crate::LiteralCodebookDraft {
                        element: crate::ElementType::Integer(crate::IntegerType::new(id)),
                        storage: Some(storage),
                        entries: if width == 1 { 16 } else { 256 },
                        lanes: 1,
                        raw_little_endian: vec![0; if width == 1 { 16 } else { 1024 }],
                        roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("role"),
                    },
                    crate::LiteralCodebookLimits::default(),
                )
                .expect("genuinely valid other literal profile");
            let entry = RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    SemanticNamespace::new("numeric").expect("namespace"),
                    SemanticName::new(if width == 1 {
                        "readiness-wrong-coefficients"
                    } else {
                        "readiness-wrong-scales"
                    })
                    .expect("name"),
                    SemanticVersion::new(1),
                    crate::literal_codebook_schema_hash().expect("schema"),
                ),
                SemanticBody::LiteralCodebook(body),
            );
            let reference = RegisteredSemanticRef::of(&entry).expect("fullref");
            registry
                .register(entry)
                .expect("valid different profile registration");
            let mut d = draft(&registry, "gguf-mxfp4");
            if width == 1 {
                let BlockReconstruction::ExactF32ScaleLiteralLookup { codebook } =
                    &mut d.reconstruction
                else {
                    panic!("body")
                };
                *codebook = reference;
            } else {
                let BlockScaleField::LookupF32 { codebook, .. } = &mut d.scale_field else {
                    panic!("scale")
                };
                *codebook = reference;
            }
            assert_eq!(
                BlockStorageSemantics::validate(d, &registry, BlockProfileLimits::default()).err(),
                Some(profile(BlockProfileDefect::ReferenceAssociation))
            );
        }
    }

    #[test]
    fn unused_declared_scale_field_is_still_captured_before_zero_output_commit() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut d = draft(&registry, "gguf-nvfp4");
        let BlockScaleField::LookupF32 {
            output_parameters,
            forbidden_indices,
            ..
        } = &mut d.scale_field
        else {
            panic!("scale")
        };
        output_parameters.fill(0);
        forbidden_indices[0] = 1 << 1;
        let storage = register_block(&mut registry, "readiness-unused-field", d);
        let mut source = [0_u8; 36];
        source[3] = 1;
        let mut output = [0xdead_beef; 64];
        let mut usage = budget(1, 36, 64);
        let before = usage;
        assert_eq!(
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &source,
                    offset: 0,
                    order: ScalarByteOrder::Little
                },
                &mut output,
                &mut usage
            )
            .err(),
            Some(NumericError::BlockDecode(
                BlockDecodeDefect::ForbiddenScaleIndex { field: 3, index: 1 }
            ))
        );
        assert_eq!(usage, before);
        assert_eq!(output, [0xdead_beef; 64]);
    }
}

#[cfg(test)]
mod mlx_profile_tests {
    use super::{decode_block, decode_separated_block};
    use crate::{
        BlockDecodeBudget, BlockDecodeDefect, BlockDecodeLimits, BlockInput, BlockReconstruction,
        NumericCodeDescriptor, NumericError, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, SemanticBody, block_schema_hash, standard_alias,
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

    fn separated(
        registry: &NumericRegistry,
        profile: &RegisteredSemanticRef,
        codes: &[u8],
        scale: u8,
        values: usize,
    ) -> Result<Vec<u32>, NumericError> {
        let mut output = vec![0_u32; values];
        decode_separated_block(registry, profile, codes, &[scale], &mut output, &mut budget())?;
        Ok(output)
    }

    fn block(
        registry: &NumericRegistry,
        profile: &RegisteredSemanticRef,
        bytes: &[u8],
        values: usize,
    ) -> Vec<u32> {
        let mut output = vec![0_u32; values];
        decode_block(
            registry,
            profile,
            BlockInput {
                bytes,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            &mut budget(),
        )
        .expect("decoded");
        output
    }

    /// Four-bit codes as MLX packs a group: lane `i` in byte `i / 2`, low nibble first.
    fn nibbles(codes: &[u8]) -> Vec<u8> {
        codes
            .as_chunks::<2>().0.iter()
            .map(|pair| pair[0] | (pair[1] << 4))
            .collect()
    }

    /// **The seven MLX entries are appended after the sixty earlier ones**, at ordinals 60 to 66
    /// and registry codes 184 to 197. `mlx-mxfp4` and `mlx-nvfp4` are schema-7 bodies over the
    /// very value tables of `gguf-mxfp4` and `gguf-nvfp4`; `mlx-mxfp8` is schema 8; `mxfp8` is
    /// the microscaled descriptor beside `mxfp4`, over `fp8-e4m3`.
    #[test]
    fn the_mlx_entries_follow_the_sixty_earlier_identities() {
        use tenta_core_types::encoding_code::EncodingLayout;
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        assert_eq!(
            &crate::STANDARD_FORMAT_ALIASES[60..67],
            &[
                "mlx-affine",
                "mlx-mxfp4",
                "mlx-nvfp4",
                "mxfp8",
                "ocp-e4m3-literal-codebook",
                "ocp-e8m0-scale-codebook",
                "mlx-mxfp8",
            ]
        );
        for (ordinal, alias) in crate::STANDARD_FORMAT_ALIASES.iter().enumerate().skip(60).take(7) {
            let code = 64 + 2 * ordinal as u32;
            assert_eq!(
                crate::standard_encoding_code(alias, EncodingLayout::RowMajor),
                Some(code)
            );
            assert_eq!(
                crate::standard_encoding_code(alias, EncodingLayout::ResidentInterleaved),
                Some(code + 1)
            );
        }
        let body = |name: &str| {
            registry
                .resolve_block_storage(&reference(&registry, name))
                .expect("a block body")
        };
        for (mlx, gguf) in [("mlx-mxfp4", "gguf-mxfp4"), ("mlx-nvfp4", "gguf-nvfp4")] {
            assert_eq!(
                reference(&registry, mlx).id().schema_hash(),
                reference(&registry, gguf).id().schema_hash()
            );
            assert_eq!(body(mlx).reconstruction(), body(gguf).reconstruction());
            let (super::BlockScaleField::LookupF32 { codebook: ours, .. }, super::BlockScaleField::LookupF32 { codebook: theirs, .. }) =
                (body(mlx).scale_field(), body(gguf).scale_field())
            else {
                panic!("scale lookups");
            };
            assert_eq!(ours, theirs);
        }
        let schema8 = block_schema_hash(&BlockReconstruction::ExactF32ScaleF32LiteralLookup {
            codebook: reference(&registry, "ocp-e4m3-literal-codebook"),
        })
        .expect("schema 8");
        assert_eq!(reference(&registry, "mlx-mxfp8").id().schema_hash(), &schema8);
        assert_ne!(&schema8, reference(&registry, "mlx-mxfp4").id().schema_hash());
        let mxfp8 = registry
            .resolve_format(&standard_alias(&registry, "mxfp8").expect("an alias"))
            .expect("a format");
        assert_eq!(mxfp8.descriptor().storage_bits(), 8);
        assert_eq!(
            mxfp8.descriptor().code(),
            &NumericCodeDescriptor::Microscaled {
                element_code: standard_alias(&registry, "fp8-e4m3").expect("an alias")
            }
        );
        // Regression pins of the seven new identities' schema and body hashes, as this
        // implementation first produced them; a change to either is a new identity, not an edit.
        let hex = |digest: &[u8]| digest.iter().map(|b| format!("{b:02x}")).collect::<String>();
        for (name, schema, body) in [
            ("mlx-affine", "52027e9a7f13067325068bd2da849bfa1559b7d00e98c2866d430d8c293468ca", "36bb751c8455cf3d9ff74803db8a7a12bd250f0d2b10b300d8ce59938d50fdce"),
            ("mlx-mxfp4", "85023c5095dfdd4cc9687910dbef74bcf47be725daa926d3a1fa759205a48e7e", "5d41060ff107466f6682acd6187113e00c58eea6c6cdbd4edf90158d3f281158"),
            ("mlx-nvfp4", "85023c5095dfdd4cc9687910dbef74bcf47be725daa926d3a1fa759205a48e7e", "35a674f191f3354f5d99c0bae504d201039d787317b34dfd78dfb9e4253a9b9b"),
            ("mxfp8", "e9bebae21b8a91ccd5045b6ab89adab92886a8a7a1d3fa84e5ba9117624c0269", "4fe5c54d1835f2180ecac596572b9467a295f32f575a188d7e4a1f48e3825ae0"),
            ("ocp-e4m3-literal-codebook", "6e3c53227c9d2377909d0fcc969f58086e154927a650154775eef0b90d86addc", "7aeda1c625296f717013cdc22ec96bb0c572e3045d3296b8bd95e6095e5a119a"),
            ("ocp-e8m0-scale-codebook", "6e3c53227c9d2377909d0fcc969f58086e154927a650154775eef0b90d86addc", "60e418e89e878d105f9fd60323226cf2c3697d3d6268d2c82be2e1073c543671"),
            ("mlx-mxfp8", "9dd70c3ba4e7ddffaf3c5515389a15aaa80c770bd2e4b7d028977b2d209653e1", "5fc5a708ed2a42df555ccb1a834c8f954b9e223126865eeb7296bd802f12fff0"),
        ] {
            let entry = registry
                .resolve(&standard_alias(&registry, name).expect("an alias"))
                .expect("an entry");
            assert_eq!(hex(entry.id().schema_hash().digest()), schema, "{name} schema");
            assert_eq!(
                hex(entry.body_hash().expect("a body hash").digest()),
                body,
                "{name} body"
            );
        }
        for name in ["ocp-e4m3-literal-codebook", "ocp-e8m0-scale-codebook"] {
            assert!(matches!(
                registry
                    .resolve(&standard_alias(&registry, name).expect("an alias"))
                    .expect("an entry")
                    .body(),
                SemanticBody::LiteralCodebook(_)
            ));
        }
    }

    /// **The OCP tables hold the OCP values**, computed here independently in `f64`: E4M3
    /// `(1 + m/8) · 2^(e - 7)` and `m · 2^-9`, NaN at `S.1111.111`; E8M0 `2^(x - 127)`, NaN at 255.
    #[test]
    fn the_ocp_tables_hold_the_ocp_values() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let words = |name: &str| -> Vec<u32> {
            registry
                .resolve_literal_codebook(&reference(&registry, name))
                .expect("a table")
                .raw_little_endian()
                .as_chunks::<4>().0.iter()
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect()
        };
        for (code, word) in words("ocp-e4m3-literal-codebook").into_iter().enumerate() {
            match e4m3(code as u8) {
                None => assert!(f32::from_bits(word).is_nan(), "{code:#04x}"),
                Some(value) => assert_eq!(word, (value as f32).to_bits(), "{code:#04x}"),
            }
        }
        for (code, word) in words("ocp-e8m0-scale-codebook").into_iter().enumerate() {
            if code == 255 {
                assert!(f32::from_bits(word).is_nan());
            } else {
                assert_eq!(word, (2.0_f64.powi(code as i32 - 127) as f32).to_bits());
            }
        }
    }

    /// An OCP E4M3 code's value, `None` for NaN.
    fn e4m3(code: u8) -> Option<f64> {
        let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
        let (exponent, mantissa) = (i32::from((code >> 3) & 15), f64::from(code & 7));
        if exponent == 15 && code & 7 == 7 {
            return None;
        }
        Some(
            sign * if exponent == 0 {
                mantissa * 2.0_f64.powi(-9)
            } else {
                (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
            },
        )
    }

    /// **MLX's `mxfp4` and `nvfp4` decode as the GGUF profiles of the same value identities**, on
    /// every admitted scale and every code at every lane: an MLX group's codes, a nibble stream,
    /// are laid into a GGUF block (`mxfp4`: byte 0 the scale, lane `i` byte `1 + i % 16`, high
    /// nibble from lane 16; `nvfp4`: four groups, scales bytes 0–3, lane `k` of group `g` byte
    /// `4 + 8g + k % 8`, high nibble from lane 8), and the two decodes are bit for bit equal.
    ///
    /// Mutation caught: a code map off by one nibble, a scale table other than the GGUF one, or a
    /// bitmap that refuses an admitted scale.
    #[test]
    fn mlx_mx_profiles_decode_as_the_gguf_profiles_on_the_same_values() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let (mlx, gguf) = (
            reference(&registry, "mlx-mxfp4"),
            reference(&registry, "gguf-mxfp4"),
        );
        for scale in 0..=254_u8 {
            for shift in 0..16_u8 {
                let lanes: Vec<u8> = (0..32).map(|lane| (lane + shift) % 16).collect();
                let mut bytes = vec![scale];
                bytes.extend((0..16).map(|i| lanes[i] | (lanes[i + 16] << 4)));
                assert_eq!(
                    separated(&registry, &mlx, &nibbles(&lanes), scale, 32).expect("decoded"),
                    block(&registry, &gguf, &bytes, 32),
                    "scale {scale}, shift {shift}"
                );
            }
        }
        let (mlx, gguf) = (
            reference(&registry, "mlx-nvfp4"),
            reference(&registry, "gguf-nvfp4"),
        );
        for first in 0..=126_u8 {
            for shift in 0..16_u8 {
                let scales: Vec<u8> = (0..4).map(|g| (first + 31 * g) % 127).collect();
                let lanes: Vec<u8> = (0..64).map(|lane| (lane + shift) % 16).collect();
                let mut bytes = scales.clone();
                for group in 0..4 {
                    bytes.extend((0..8).map(|k| {
                        lanes[16 * group + k] | (lanes[16 * group + k + 8] << 4)
                    }));
                }
                let expected = block(&registry, &gguf, &bytes, 64);
                for group in 0..4 {
                    assert_eq!(
                        separated(
                            &registry,
                            &mlx,
                            &nibbles(&lanes[16 * group..16 * group + 16]),
                            scales[group],
                            16
                        )
                        .expect("decoded"),
                        expected[16 * group..16 * group + 16],
                        "scales {scales:?}, shift {shift}, group {group}"
                    );
                }
            }
        }
    }

    /// **MLX's `mxfp8` is E4M3 times `2^(e - 127)`**, checked against the independent `f64`
    /// computation on every admitted scale and every code: exact wherever binary32 holds it,
    /// infinity past it, the canonical NaN for the two NaN codes.
    ///
    /// Mutation caught: a scale table off by one exponent, an E4M3 table that ignores the sign or
    /// the subnormals, or a product rounded twice.
    #[test]
    fn mlx_mxfp8_is_e4m3_times_the_e8m0_power_of_two() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let profile = reference(&registry, "mlx-mxfp8");
        for scale in 0..=254_u8 {
            for group in 0..8_u8 {
                let codes: Vec<u8> = (0..32).map(|lane| group * 32 + lane).collect();
                let values = separated(&registry, &profile, &codes, scale, 32).expect("decoded");
                for (code, value) in codes.iter().zip(values) {
                    let expected = e4m3(*code).map_or(0x7fc0_0000, |element| {
                        ((element * 2.0_f64.powi(i32::from(scale) - 127)) as f32).to_bits()
                    });
                    assert_eq!(value, expected, "scale {scale}, code {code:#04x}");
                }
            }
        }
    }

    /// **MLX's own reading of its FP4 modes**, computed here in `f64` from MLX's E2M1 table
    /// (`mlx/ops.cpp`, `fp_dequantize`, at `2b2bb497`) and its scales: `mxfp4` is
    /// `e2m1 · 2^(s - 127)`, `nvfp4` is `e2m1 · e4m3(s)` with the sign of the E4M3 scale honoured.
    /// The registry answers the same binary32 word for every admitted scale and code but one:
    /// MLX's code 8 is `-0.0`, which the shared value table reads as the integer zero, so the
    /// registry answers `+0` there — equal as a number, apart only in the sign of a zero.
    ///
    /// Mutation caught: a scale table that is not MLX's scale, or a bitmap that admits a scale on
    /// which the shared table and MLX's E4M3 part.
    #[test]
    fn mlx_fp4_modes_are_e2m1_times_mlx_scales_but_for_the_sign_of_zero() {
        const E2M1: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for (name, scales, scale_of) in [
            (
                "mlx-mxfp4",
                0..=254_u8,
                (|s: u8| Some(2.0_f64.powi(i32::from(s) - 127))) as fn(u8) -> Option<f64>,
            ),
            ("mlx-nvfp4", 0..=126, e4m3),
        ] {
            let profile = reference(&registry, name);
            let lanes = if name == "mlx-mxfp4" { 32 } else { 16 };
            for scale in scales {
                let codes: Vec<u8> = (0..lanes).map(|lane| (lane % 16) as u8).collect();
                let values = separated(&registry, &profile, &nibbles(&codes), scale, lanes)
                    .expect("decoded");
                let factor = scale_of(scale).expect("an admitted scale is a number");
                for (code, value) in codes.iter().zip(values) {
                    let mlx = (E2M1[usize::from(*code)] * factor) as f32;
                    if *code == 8 {
                        assert_eq!((mlx.to_bits(), value), (0x8000_0000, 0), "{name} {scale}");
                    } else {
                        assert_eq!(value, mlx.to_bits(), "{name} scale {scale} code {code}");
                    }
                }
            }
        }
    }

    /// **What the MLX profiles refuse**: the E8M0 scale 255, MLX NVFP4 scales 127 to 255 (where
    /// MLX's signed E4M3 and the shared table part), and a split the body is not laid out as.
    ///
    /// Mutation caught: an empty bitmap, a bitmap off by one byte, or decoding a GGUF body through
    /// the separated split.
    #[test]
    fn forbidden_scales_and_a_foreign_split_are_refused() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let refused = |name: &str, codes: usize, scale: u8, values: usize| {
            separated(&registry, &reference(&registry, name), &vec![0; codes], scale, values)
                .err()
        };
        for (name, codes, values, scale) in [
            ("mlx-mxfp4", 16, 32, 255_u8),
            ("mlx-mxfp8", 32, 32, 255),
        ] {
            assert_eq!(
                refused(name, codes, scale, values),
                Some(NumericError::BlockDecode(
                    BlockDecodeDefect::ForbiddenScaleIndex {
                        field: 0,
                        index: scale
                    }
                ))
            );
            assert!(refused(name, codes, scale - 1, values).is_none());
        }
        for scale in 127..=255_u8 {
            assert_eq!(
                refused("mlx-nvfp4", 8, scale, 16),
                Some(NumericError::BlockDecode(
                    BlockDecodeDefect::ForbiddenScaleIndex { field: 0, index: scale }
                ))
            );
        }
        assert!(refused("mlx-nvfp4", 8, 126, 16).is_none());
        for (name, codes, values) in [("gguf-mxfp4", 16, 32), ("mlx-mxfp4", 15, 32)] {
            assert_eq!(
                refused(name, codes, 1, values),
                Some(NumericError::BlockDecode(BlockDecodeDefect::RangeOutOfBounds))
            );
        }
    }
}
