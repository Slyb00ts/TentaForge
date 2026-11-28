// =============================================================================
// File: error.rs
// Description: Every refusal the tensor type system can produce, with the defect carried as data
//              rather than as a sentence.
// Example: view.try_reshape(shape)?
// =============================================================================

use crate::shape::DimSymbol;
use std::error::Error;
use std::fmt;
use tenta_quant::NumericError;

/// The result every fallible entry point of this crate returns.
pub type TensorResult<T> = Result<T, TensorError>;

/// Every refusal of this crate.
///
/// `#[non_exhaustive]`, without a `Default` and without a catch-all: a refusal nobody has named
/// must not decode as one somebody already handles.
///
/// The numeric layer has its own refusal type in `tenta-quant`. The two are not merged, because a
/// shape that does not fit and a format that was never registered are answered by different layers
/// and a caller that handles one has no business silently absorbing the other.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TensorError {
    /// A refusal from the numeric layer, carried rather than flattened. A tensor type resolves its
    /// element against the registry, so the registry's answers reach here.
    Numeric(NumericError),

    // ---- shapes ----------------------------------------------------------------------------
    AxisOutOfRange {
        axis: usize,
        rank: usize,
    },
    RankMismatch {
        expected: usize,
        found: usize,
    },
    DimensionMismatch {
        axis: usize,
        expected: u64,
        found: u64,
    },
    DimensionOutOfBounds {
        symbol: DimSymbol,
        value: u64,
        min: u64,
        max: u64,
    },
    /// One symbol was asked to be two lengths at once.
    SymbolConflict {
        symbol: DimSymbol,
        bound: u64,
        offered: u64,
    },
    UnboundSymbol {
        symbol: DimSymbol,
    },
    MalformedDimSymbol,
    ShapeArithmeticOverflow,
    EmptyRaggedShape,
    /// A ragged batch has no dense shape until somebody pays for the padding.
    RaggedShapeIsNotDense,
    ZeroDivisor,
    UnsatisfiedEquality {
        left: u64,
        right: u64,
    },
    UnsatisfiedDivisibility {
        dividend: u64,
        divisor: u64,
    },

    // ---- tensor types and views ------------------------------------------------------------
    MalformedAxisName,
    DuplicateAxisName,
    MalformedSparsity {
        n: u32,
        m: u32,
    },
    LayoutRankMismatch {
        shape: usize,
        layout: usize,
    },
    /// The element is a registered `Custom` whose in-memory width nothing in this crate knows, so
    /// no view of it can be measured.
    ElementWidthUnknown,
    ViewArithmeticOverflow,
    ViewOutOfBounds,
    /// Two elements of one write would land on one byte.
    SelfOverlappingWriteView,
    MalformedPermutation,
    ReshapeElementCountMismatch {
        from: u64,
        to: u64,
    },
    /// The reshape would need a copy, and a copy is a cost the plan has to see.
    ReshapeRequiresMaterialization,

    // ---- shape classes ---------------------------------------------------------------------
    MalformedShapeClass,
    PaddingPolicyMismatch,
    ShapeOutsideClass {
        axis: usize,
        value: u64,
    },
    /// The defined migration event: the value grew past the top bucket.
    ShapeExceedsClass {
        axis: usize,
        value: u64,
        limit: u64,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Numeric(error) => write!(formatter, "{error}"),
            Self::AxisOutOfRange { axis, rank } => {
                write!(formatter, "axis {axis} of a shape of rank {rank}")
            }
            Self::RankMismatch { expected, found } => {
                write!(formatter, "expected rank {expected}, found {found}")
            }
            Self::DimensionMismatch {
                axis,
                expected,
                found,
            } => write!(
                formatter,
                "axis {axis} is declared {expected} and arrived as {found}"
            ),
            Self::DimensionOutOfBounds {
                symbol,
                value,
                min,
                max,
            } => write!(formatter, "{symbol} = {value} is outside [{min}, {max}]"),
            Self::SymbolConflict {
                symbol,
                bound,
                offered,
            } => write!(
                formatter,
                "{symbol} is bound to {bound} and was offered {offered}"
            ),
            Self::UnboundSymbol { symbol } => write!(formatter, "{symbol} is unbound"),
            Self::MalformedDimSymbol => formatter.write_str("dimension symbol is not canonical"),
            Self::ShapeArithmeticOverflow => formatter.write_str("shape arithmetic overflowed"),
            Self::EmptyRaggedShape => formatter.write_str("a ragged shape has no rows"),
            Self::RaggedShapeIsNotDense => {
                formatter.write_str("a ragged shape does not resolve to a dense one")
            }
            Self::ZeroDivisor => formatter.write_str("zero divides nothing"),
            Self::UnsatisfiedEquality { left, right } => {
                write!(formatter, "{left} and {right} are declared equal")
            }
            Self::UnsatisfiedDivisibility { dividend, divisor } => {
                write!(formatter, "{divisor} does not divide {dividend}")
            }
            Self::MalformedAxisName => formatter.write_str("axis name is not canonical"),
            Self::DuplicateAxisName => formatter.write_str("two axes carry one name"),
            Self::MalformedSparsity { n, m } => {
                write!(formatter, "{n}:{m} is not a sparsity pattern")
            }
            Self::LayoutRankMismatch { shape, layout } => write!(
                formatter,
                "a shape of rank {shape} with a layout naming {layout} axes"
            ),
            Self::ElementWidthUnknown => {
                formatter.write_str("the element has no width this crate can measure")
            }
            Self::ViewArithmeticOverflow => formatter.write_str("view arithmetic overflowed"),
            Self::ViewOutOfBounds => formatter.write_str("the view leaves its tensor"),
            Self::SelfOverlappingWriteView => formatter.write_str("a writing view overlaps itself"),
            Self::MalformedPermutation => formatter.write_str("not a permutation of the axes"),
            Self::ReshapeElementCountMismatch { from, to } => {
                write!(formatter, "reshape from {from} elements to {to}")
            }
            Self::ReshapeRequiresMaterialization => {
                formatter.write_str("the reshape would need a copy the plan has not accounted for")
            }
            Self::MalformedShapeClass => formatter.write_str("shape class cannot classify"),
            Self::PaddingPolicyMismatch => {
                formatter.write_str("the padding policy contradicts the dimension classes")
            }
            Self::ShapeOutsideClass { axis, value } => {
                write!(formatter, "axis {axis} = {value} is outside its class")
            }
            Self::ShapeExceedsClass { axis, value, limit } => write!(
                formatter,
                "axis {axis} = {value} grew past the top bucket {limit}"
            ),
        }
    }
}

impl Error for TensorError {}

impl From<NumericError> for TensorError {
    fn from(error: NumericError) -> Self {
        Self::Numeric(error)
    }
}
