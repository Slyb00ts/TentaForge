// =============================================================================
// File: region.rs
// Description: What this backend can be asked to run: a closed set of operators, a shape, an input
//              distribution and a seed — content-addressed, so a hash names exactly one program.
// Example: CpuRegion::residual_add(2, 64).content_hash()
// =============================================================================

//! The plugin ABI names an executable region by a content address and by nothing else:
//! `compile_region` takes a `*const ContentHashRepr`. A backend therefore has to be able to turn an
//! address into a program, and this module is how this one does it — a fixed catalogue whose
//! entries hash to their own canonical description. An address outside the catalogue is a refusal
//! rather than an empty executable, which is what fail-closed means here.
//!
//! That the catalogue is fixed is not a design choice. It is what is left after the observation
//! recorded in `evidence/TF-P02-028/abi-gaps.md`: the ABI carries the address of an artifact and
//! defines no function that delivers the artifact behind it.

use crate::error::{CpuRefusal, CpuResult, ShapeDefect};
use sha2::{Digest, Sha256};
use tenta_device::plugin::repr::ContentHashRepr;
use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS};

/// The schema every region address is written in.
pub const REGION_SCHEMA_NAME: &[u8] = b"tentaforge.cpu-region";
/// The version of that schema. A change to [`CpuRegion::canonical_bytes`] is a change to this.
pub const REGION_SCHEMA_VERSION: u32 = 1;

/// The largest row this backend accepts.
///
/// Below `tenta-reference`'s own limit on purpose: the differential test feeds the same rows to
/// both, and a backend that accepted a row the reference refuses would have cases with no oracle.
pub const MAX_ROW_ELEMENTS: u32 = 8_192;
/// The most rows one region may carry.
pub const MAX_ROWS: u32 = 8;

/// One operator this backend executes.
///
/// Closed, and each entry has an independent definition in `tenta-reference` that the differential
/// test compares against. The discriminants are part of the canonical description, so reordering
/// them changes every address in the catalogue — which is why they are written down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum CpuOperation {
    FillU32 = 0,
    ResidualAdd = 1,
    RmsNorm = 2,
    GatedSilu = 3,
    RotaryInterleaved = 4,
    Q8RowDot = 5,
}

impl CpuOperation {
    pub const ALL: [Self; 6] = [
        Self::FillU32,
        Self::ResidualAdd,
        Self::RmsNorm,
        Self::GatedSilu,
        Self::RotaryInterleaved,
        Self::Q8RowDot,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FillU32 => "fill_u32",
            Self::ResidualAdd => "residual_add",
            Self::RmsNorm => "rms_norm",
            Self::GatedSilu => "gated_silu",
            Self::RotaryInterleaved => "rotary_interleaved",
            Self::Q8RowDot => "q8_0_row_dot",
        }
    }

    /// Whether the operator reads a second `f32` input of the same length.
    #[must_use]
    pub const fn takes_secondary(self) -> bool {
        matches!(self, Self::ResidualAdd | Self::RmsNorm | Self::GatedSilu)
    }

    /// Whether the operator reads a quantized block row.
    #[must_use]
    pub const fn takes_blocks(self) -> bool {
        matches!(self, Self::Q8RowDot)
    }

    /// Whether the operator reads the region's `f32` scalar: the epsilon of an RMS norm, the
    /// frequency base of a rotary. A region that carries one for an operator that does not read it
    /// is refused rather than having the field ignored.
    #[must_use]
    pub const fn reads_scalar(self) -> bool {
        matches!(self, Self::RmsNorm | Self::RotaryInterleaved)
    }

    /// Whether the operator reads the region's position. Only the rotary does.
    #[must_use]
    pub const fn reads_position(self) -> bool {
        matches!(self, Self::RotaryInterleaved)
    }
}

/// How a region's inputs are drawn.
///
/// Chapter 36 asks for random and boundary data, naming NaN/Inf, extreme quantisation scales and
/// range boundaries. These are those cases as values, so a catalogue entry can name one and the
/// differential report can print which one it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum InputDistribution {
    /// Ordinary magnitudes, a few units either side of zero.
    Uniform = 0,
    /// Alternating magnitudes six decades apart, which is where a summation order shows.
    WideRange = 1,
    /// Subnormal magnitudes, below `f32::MIN_POSITIVE`.
    Denormal = 2,
    /// Magnitudes within a factor of two of `f32::MAX`. Most operators overflow here, and both
    /// sides are then required to refuse rather than to answer.
    Overflowing = 3,
    /// Contains a NaN and an infinity. Both sides are required to refuse.
    NonFinite = 4,
}

impl InputDistribution {
    pub const ALL: [Self; 5] = [
        Self::Uniform,
        Self::WideRange,
        Self::Denormal,
        Self::Overflowing,
        Self::NonFinite,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::WideRange => "wide-range",
            Self::Denormal => "denormal",
            Self::Overflowing => "overflowing",
            Self::NonFinite => "non-finite",
        }
    }

    /// The half-precision scale a quantised block carries under this distribution.
    ///
    /// Written as the sixteen bits rather than as a float, because that is what a block holds and
    /// because decoding it is `tenta-quant`'s job and not this module's.
    #[must_use]
    pub const fn block_scale_bits(self) -> u16 {
        match self {
            // 1.0
            Self::Uniform | Self::NonFinite => 0x3c00,
            // 65504.0, the largest finite half.
            Self::WideRange | Self::Overflowing => 0x7bff,
            // The smallest positive subnormal half.
            Self::Denormal => 0x0001,
        }
    }
}

/// One program, whole.
///
/// Every field is part of the canonical description, so two regions that differ anywhere have
/// different addresses. `stride` is what makes a non-contiguous view a case rather than a claim:
/// the values live every `stride` elements apart in the backing buffer and the executor gathers
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CpuRegion {
    pub operation: CpuOperation,
    pub rows: u32,
    pub row_elements: u32,
    /// How much shorter each row is than the one before it. Zero is a rectangular region.
    pub ragged_step: u32,
    /// The distance between two consecutive values of a row in the backing buffer.
    pub stride: u32,
    pub distribution: InputDistribution,
    /// The `f32` scalar, as bits: the epsilon of an RMS norm, the frequency base of a rotary.
    pub scalar_bits: u32,
    /// The rotary position. Zero for every other operator.
    pub position: u32,
    pub seed: u64,
}

impl CpuRegion {
    /// The scalar this region carries, as the number it is.
    #[must_use]
    pub fn scalar(&self) -> f32 {
        f32::from_bits(self.scalar_bits)
    }

    /// The length of one row, after the ragged step has shortened it.
    #[must_use]
    pub fn row_len(&self, row: u32) -> usize {
        let reduction = u64::from(self.ragged_step).saturating_mul(u64::from(row));
        let length = u64::from(self.row_elements).saturating_sub(reduction);
        usize::try_from(length).unwrap_or(0)
    }

    /// The number of `f32` values in the backing buffer of one input.
    #[must_use]
    pub fn backing_elements(&self) -> usize {
        (0..self.rows)
            .map(|row| self.row_len(row).saturating_mul(self.stride as usize))
            .sum()
    }

    /// Admits a region, or names what is wrong with its shape.
    ///
    /// Every rule here is checkable before anything is allocated, which is the point: a region that
    /// cannot be run is refused at `compile_region` and never becomes an executable a planner might
    /// commit to.
    pub fn admit(self) -> CpuResult<Self> {
        if self.rows == 0 || self.row_elements == 0 {
            return Err(CpuRefusal::Shape(ShapeDefect::Empty));
        }
        if self.rows > MAX_ROWS || self.row_elements > MAX_ROW_ELEMENTS {
            return Err(CpuRefusal::Shape(ShapeDefect::TooLarge));
        }
        if self.stride == 0 {
            return Err(CpuRefusal::Shape(ShapeDefect::ZeroStride));
        }
        if self.row_len(self.rows.saturating_sub(1)) == 0 {
            return Err(CpuRefusal::Shape(ShapeDefect::RaggedStepPastRow));
        }
        if self.backing_elements() > (MAX_ROWS as usize) * (MAX_ROW_ELEMENTS as usize) {
            return Err(CpuRefusal::Shape(ShapeDefect::TooLarge));
        }
        for row in 0..self.rows {
            let length = self.row_len(row);
            if self.operation == CpuOperation::RotaryInterleaved && !length.is_multiple_of(2) {
                return Err(CpuRefusal::Shape(ShapeDefect::OddRotaryDimension));
            }
            if self.operation == CpuOperation::Q8RowDot && !length.is_multiple_of(Q8_0_ELEMENTS) {
                return Err(CpuRefusal::Shape(ShapeDefect::PartialQuantBlock));
            }
        }
        // A field an operator does not read may not be set. The alternative is a parameter that is
        // accepted and dropped, and a caller who believed it meant something.
        if !self.operation.reads_scalar() && self.scalar_bits != 0 {
            return Err(CpuRefusal::MalformedStruct("region.scalar_bits"));
        }
        if !self.operation.reads_position() && self.position != 0 {
            return Err(CpuRefusal::MalformedStruct("region.position"));
        }
        if self.operation.reads_scalar() {
            let scalar = self.scalar();
            if !scalar.is_finite() || scalar <= 0.0 {
                return Err(CpuRefusal::MalformedStruct("region.scalar_bits"));
            }
        }
        Ok(self)
    }

    /// The canonical description this region's address is the digest of.
    ///
    /// Written field by field with a leading schema tag, so a region of a future shape cannot
    /// collide with one of this shape by accident.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(64);
        bytes.extend_from_slice(REGION_SCHEMA_NAME);
        bytes.push(0);
        bytes.extend_from_slice(&REGION_SCHEMA_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(self.operation as u32).to_le_bytes());
        bytes.extend_from_slice(&self.rows.to_le_bytes());
        bytes.extend_from_slice(&self.row_elements.to_le_bytes());
        bytes.extend_from_slice(&self.ragged_step.to_le_bytes());
        bytes.extend_from_slice(&self.stride.to_le_bytes());
        bytes.extend_from_slice(&(self.distribution as u32).to_le_bytes());
        bytes.extend_from_slice(&self.scalar_bits.to_le_bytes());
        bytes.extend_from_slice(&self.position.to_le_bytes());
        bytes.extend_from_slice(&self.seed.to_le_bytes());
        bytes
    }

    /// Reconstructs and admits a region from its canonical bytes.
    pub fn from_canonical_bytes(bytes: &[u8]) -> CpuResult<Self> {
        let name_len = REGION_SCHEMA_NAME.len();
        let expected_len = name_len + 1 + 4 + 4 * 8 + 8;
        if bytes.len() != expected_len {
            return Err(CpuRefusal::MalformedStruct("region.canonical_bytes.length"));
        }
        if bytes.get(..name_len) != Some(REGION_SCHEMA_NAME) || bytes.get(name_len) != Some(&0) {
            return Err(CpuRefusal::MalformedStruct("region.schema_name"));
        }
        let offset = name_len + 1;
        let version = u32::from_le_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.schema_version"))?,
        );
        if version != REGION_SCHEMA_VERSION {
            return Err(CpuRefusal::MalformedStruct("region.schema_version"));
        }
        let op_raw = u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.operation"))?,
        );
        let operation = CpuOperation::ALL
            .into_iter()
            .find(|op| *op as u32 == op_raw)
            .ok_or(CpuRefusal::MalformedStruct("region.operation"))?;

        let rows = u32::from_le_bytes(
            bytes[offset + 8..offset + 12]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.rows"))?,
        );
        let row_elements = u32::from_le_bytes(
            bytes[offset + 12..offset + 16]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.row_elements"))?,
        );
        let ragged_step = u32::from_le_bytes(
            bytes[offset + 16..offset + 20]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.ragged_step"))?,
        );
        let stride = u32::from_le_bytes(
            bytes[offset + 20..offset + 24]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.stride"))?,
        );
        let dist_raw = u32::from_le_bytes(
            bytes[offset + 24..offset + 28]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.distribution"))?,
        );
        let distribution = InputDistribution::ALL
            .into_iter()
            .find(|dist| *dist as u32 == dist_raw)
            .ok_or(CpuRefusal::MalformedStruct("region.distribution"))?;

        let scalar_bits = u32::from_le_bytes(
            bytes[offset + 28..offset + 32]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.scalar_bits"))?,
        );
        let position = u32::from_le_bytes(
            bytes[offset + 32..offset + 36]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.position"))?,
        );
        let seed = u64::from_le_bytes(
            bytes[offset + 36..offset + 44]
                .try_into()
                .map_err(|_| CpuRefusal::MalformedStruct("region.seed"))?,
        );

        let region = Self {
            operation,
            rows,
            row_elements,
            ragged_step,
            stride,
            distribution,
            scalar_bits,
            position,
            seed,
        };
        region.admit()
    }

    /// The content address of this region, as it crosses the ABI.
    #[must_use]
    pub fn content_hash(&self) -> ContentHashRepr {
        let digest: [u8; 32] = Sha256::digest(self.canonical_bytes()).into();
        let mut schema_name = [0_u8; 32];
        if let Some(slot) = schema_name.get_mut(..REGION_SCHEMA_NAME.len()) {
            slot.copy_from_slice(REGION_SCHEMA_NAME);
        }
        ContentHashRepr {
            digest,
            schema_name,
            schema_version: REGION_SCHEMA_VERSION,
            schema_name_len: u32::try_from(REGION_SCHEMA_NAME.len()).unwrap_or(0),
        }
    }

    /// The backing buffers, with the region's values `stride` elements apart.
    #[must_use]
    pub fn backing(&self) -> CpuRegionBacking {
        let elements = self.backing_elements();
        let mut primary = vec![0.0_f32; elements];
        let mut secondary = if self.operation.takes_secondary() {
            vec![0.0_f32; elements]
        } else {
            Vec::new()
        };
        let mut generator = Generator::new(self.seed);
        let mut cursor = 0_usize;
        for row in 0..self.rows {
            for index in 0..self.row_len(row) {
                let slot = cursor.saturating_add(index.saturating_mul(self.stride as usize));
                if let Some(value) = primary.get_mut(slot) {
                    let drawn = self.distribution.draw(&mut generator, index);
                    // A reduction is compared against the reference at the scale of its own answer,
                    // and a dot product of terms with mixed signs has an answer much smaller than
                    // its terms — so a relative tolerance on it would be a tolerance on the
                    // cancellation rather than on the arithmetic. The catalogue's reduction regions
                    // therefore draw one sign. `abs` leaves a NaN a NaN and an infinity an
                    // infinity, so the boundary cases are untouched.
                    *value = if self.operation.takes_blocks() {
                        drawn.abs()
                    } else {
                        drawn
                    };
                }
                if !secondary.is_empty()
                    && let Some(value) = secondary.get_mut(slot)
                {
                    *value = self.distribution.draw(&mut generator, index);
                }
            }
            cursor = cursor.saturating_add(self.row_len(row).saturating_mul(self.stride as usize));
        }
        let blocks = if self.operation.takes_blocks() {
            self.quantized_blocks(&mut generator)
        } else {
            Vec::new()
        };
        CpuRegionBacking {
            primary,
            secondary,
            blocks,
        }
    }

    fn quantized_blocks(&self, generator: &mut Generator) -> Vec<u8> {
        let total: usize = (0..self.rows).map(|row| self.row_len(row)).sum();
        let block_count = total / Q8_0_ELEMENTS;
        let mut blocks = Vec::with_capacity(block_count.saturating_mul(Q8_0_BLOCK_BYTES));
        let scale = self.distribution.block_scale_bits().to_le_bytes();
        for _ in 0..block_count {
            blocks.extend_from_slice(&scale);
            for _ in 0..Q8_0_ELEMENTS {
                // Seven bits, so every quantised weight is a non-negative `i8` and the reduction
                // keeps one sign. See the note in `backing`.
                let word = generator.next();
                blocks.push(((word >> 57) & 0x7f) as u8);
            }
        }
        blocks
    }

    /// The rows of a region, gathered out of its backing buffers.
    ///
    /// This is where the stride stops being a number and becomes work: a row is read one element
    /// every `stride`, so a non-contiguous view is what the kernel actually sees.
    #[must_use]
    pub fn gather(&self, backing: &CpuRegionBacking) -> Vec<CpuRowInputs> {
        let mut rows = Vec::with_capacity(self.rows as usize);
        let mut cursor = 0_usize;
        let mut block_cursor = 0_usize;
        for row in 0..self.rows {
            let length = self.row_len(row);
            let primary = gather_one(&backing.primary, cursor, length, self.stride as usize);
            let secondary = if backing.secondary.is_empty() {
                Vec::new()
            } else {
                gather_one(&backing.secondary, cursor, length, self.stride as usize)
            };
            let block_bytes = (length / Q8_0_ELEMENTS).saturating_mul(Q8_0_BLOCK_BYTES);
            let blocks = backing
                .blocks
                .get(block_cursor..block_cursor.saturating_add(block_bytes))
                .unwrap_or(&[])
                .to_vec();
            block_cursor = block_cursor.saturating_add(block_bytes);
            cursor = cursor.saturating_add(length.saturating_mul(self.stride as usize));
            rows.push(CpuRowInputs {
                primary,
                secondary,
                blocks,
            });
        }
        rows
    }
}

fn gather_one(source: &[f32], start: usize, length: usize, stride: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(length);
    for index in 0..length {
        let slot = start.saturating_add(index.saturating_mul(stride));
        values.push(source.get(slot).copied().unwrap_or(0.0));
    }
    values
}

/// The buffers a region reads from, before the gather.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuRegionBacking {
    pub primary: Vec<f32>,
    pub secondary: Vec<f32>,
    pub blocks: Vec<u8>,
}

/// One row, as the kernel sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuRowInputs {
    pub primary: Vec<f32>,
    /// Empty for the operators that read one input.
    pub secondary: Vec<f32>,
    /// Empty for the operators that read no blocks.
    pub blocks: Vec<u8>,
}

/// What one execution produced.
#[derive(Clone, Debug, PartialEq)]
pub enum CpuRegionOutput {
    /// One value per element of the row, or a single value for a reduction.
    Floats(Vec<f32>),
    /// The integer fill, which has no tolerance and no oracle other than equality.
    Words(Vec<u32>),
}

impl InputDistribution {
    fn draw(self, generator: &mut Generator, index: usize) -> f32 {
        let unit = generator.unit();
        match self {
            Self::Uniform => unit * 4.0,
            Self::WideRange => {
                if index.is_multiple_of(2) {
                    unit * 1.0e6
                } else {
                    unit * 1.0e-6
                }
            }
            // Below `f32::MIN_POSITIVE`, so every value is subnormal.
            Self::Denormal => unit * (f32::MIN_POSITIVE / 64.0),
            // Within a factor of two of `f32::MAX`; the operators overflow and are required to say
            // so rather than to answer with an infinity.
            Self::Overflowing => unit * (f32::MAX / 2.0),
            // One NaN, one infinity and one ordinary value per three elements, so a row of any
            // length carries both shapes and neither is at a position an implementation could
            // special-case. The arm is over a remainder rather than over a type of this tree, so
            // there is no closed set a wildcard could hide a variant of.
            Self::NonFinite => match index % 3 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => unit * 4.0,
            },
        }
    }
}

/// The one generator this backend draws inputs from.
///
/// `splitmix64`, written out rather than pulled in: the dependency policy of this workspace is two
/// external crates, and a sixteen-line integer mixer is not a third.
#[derive(Clone, Copy, Debug)]
struct Generator {
    state: u64,
}

impl Generator {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut word = self.state;
        word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        word ^ (word >> 31)
    }

    /// A value in `[-1, 1)`, from the twenty-four bits an `f32` mantissa holds.
    fn unit(&mut self) -> f32 {
        let bits = (self.next() >> 40) as u32;
        let scaled = f64::from(bits) / f64::from(1_u32 << 24);
        (scaled * 2.0 - 1.0) as f32
    }
}

/// The epsilon every RMS-norm region in the catalogue carries.
///
/// It is a region field rather than a constant of the kernel, so `tenta-reference` is handed the
/// same number the kernel used instead of a number that happens to match.
pub const CATALOGUE_RMS_EPSILON: f32 = 1.0e-5;
/// The rotary frequency base every rotary region in the catalogue carries.
pub const CATALOGUE_ROTARY_BASE: f32 = 10_000.0;
/// The rotary position every rotary region in the catalogue carries.
pub const CATALOGUE_ROTARY_POSITION: u32 = 7;

/// Which of the three shapes a catalogue entry has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CatalogueShape {
    /// Rectangular rows, contiguous.
    Rectangular,
    /// Rows of decreasing length.
    Ragged,
    /// Rectangular rows read every third element of the backing buffer.
    Strided,
}

impl CatalogueShape {
    const ALL: [Self; 3] = [Self::Rectangular, Self::Ragged, Self::Strided];
}

/// Every region this backend can be asked for.
///
/// Built rather than written out, so the cross product of operator, input distribution and shape is
/// complete by construction. It is deterministic and depends on nothing outside this function,
/// which is what lets a worker process build the identical catalogue without receiving it.
#[must_use]
pub fn catalogue() -> Vec<CpuRegion> {
    let mut regions = Vec::new();
    for operation in CpuOperation::ALL {
        for distribution in InputDistribution::ALL {
            // `fill_u32` reads no `f32` input, so the input distributions would produce five
            // regions that differ only in their seed and in nothing a reader could act on.
            if operation == CpuOperation::FillU32 && distribution != InputDistribution::Uniform {
                continue;
            }
            for shape in CatalogueShape::ALL {
                if let Ok(region) = entry(operation, distribution, shape).admit() {
                    regions.push(region);
                }
            }
        }
    }
    regions
}

fn entry(
    operation: CpuOperation,
    distribution: InputDistribution,
    shape: CatalogueShape,
) -> CpuRegion {
    let quantized = operation == CpuOperation::Q8RowDot;
    let row_elements = if quantized { 256 } else { 64 };
    // Every arm names its shape. A wildcard here would mean a shape added later silently getting
    // whichever number happened to be the default.
    let ragged_step = match shape {
        CatalogueShape::Rectangular | CatalogueShape::Strided => 0,
        // The step has to keep every row legal for the operator: a whole number of quantised
        // blocks, an even rotary dimension, and anything for the elementwise ones.
        CatalogueShape::Ragged if quantized => Q8_0_ELEMENTS as u32,
        CatalogueShape::Ragged if operation == CpuOperation::RotaryInterleaved => 2,
        CatalogueShape::Ragged => 5,
    };
    let rows = match (operation, shape) {
        // The integer fill has one row: its answer does not depend on the row, so a second one
        // would be the same case twice.
        (CpuOperation::FillU32, _) => 1,
        (_, CatalogueShape::Ragged) => 4,
        (_, CatalogueShape::Rectangular | CatalogueShape::Strided) => 2,
    };
    let stride = match shape {
        CatalogueShape::Strided => 3,
        CatalogueShape::Rectangular | CatalogueShape::Ragged => 1,
    };
    CpuRegion {
        operation,
        rows,
        row_elements,
        ragged_step,
        stride,
        distribution,
        // The two operators that read a scalar read two different scalars, and the ones that do
        // not read one may not carry one — `CpuRegion::admit` refuses a region that does.
        scalar_bits: match operation {
            CpuOperation::RmsNorm => CATALOGUE_RMS_EPSILON.to_bits(),
            CpuOperation::RotaryInterleaved => CATALOGUE_ROTARY_BASE.to_bits(),
            CpuOperation::FillU32
            | CpuOperation::ResidualAdd
            | CpuOperation::GatedSilu
            | CpuOperation::Q8RowDot => 0,
        },
        position: if operation.reads_position() {
            CATALOGUE_ROTARY_POSITION
        } else {
            0
        },
        seed: (operation as u64)
            .wrapping_mul(1_000)
            .wrapping_add((distribution as u64).wrapping_mul(10))
            .wrapping_add(shape as u64)
            .wrapping_add(1),
    }
}

/// Finds the region one content address names.
///
/// Linear over a catalogue of a few dozen entries, and the whole of the fail-closed rule: an
/// address nobody put in the catalogue resolves to nothing, and `compile_region` refuses.
#[must_use]
pub fn resolve(address: &ContentHashRepr) -> Option<CpuRegion> {
    catalogue()
        .into_iter()
        .find(|region| region.content_hash() == *address)
}
