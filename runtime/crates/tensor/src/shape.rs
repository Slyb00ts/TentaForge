// =============================================================================
// File: shape.rs
// Description: Shapes, symbolic and ragged shape expressions, the dimension relations a graph
//              declares, and the inference that binds symbols against a concrete shape.
// Example: expression.bind_against(&Shape::new(vec![2, 512]), &mut environment)?
// =============================================================================

use crate::error::{TensorError, TensorResult};
use std::collections::BTreeMap;
use std::fmt;

/// A concrete shape: one extent per axis, already resolved.
///
/// A zero extent is legal — an empty batch is a shape, not a defect — so nothing here refuses it.
/// What is refused is arithmetic that would silently wrap.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Shape {
    dims: Vec<u64>,
}

impl Shape {
    #[must_use]
    pub fn new(dims: Vec<u64>) -> Self {
        Self { dims }
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// The extent of one axis, refusing an axis this shape does not have.
    pub fn dim(&self, axis: usize) -> TensorResult<u64> {
        self.dims
            .get(axis)
            .copied()
            .ok_or(TensorError::AxisOutOfRange {
                axis,
                rank: self.dims.len(),
            })
    }

    /// The number of elements, refusing an overflow rather than wrapping into a small allocation.
    pub fn element_count(&self) -> TensorResult<u64> {
        let mut count: u64 = 1;
        for extent in &self.dims {
            count = count
                .checked_mul(*extent)
                .ok_or(TensorError::ShapeArithmeticOverflow)?;
        }
        Ok(count)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("[")?;
        for (index, extent) in self.dims.iter().enumerate() {
            if index > 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{extent}")?;
        }
        formatter.write_str("]")
    }
}

/// The name of a dynamic dimension.
///
/// The charset is closed for the same reason a capability segment's is: two spellings of one
/// symbol would let a graph declare a relation between a dimension and itself under another name,
/// and the relation would hold vacuously.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DimSymbol {
    name: String,
}

impl DimSymbol {
    pub fn new(name: &str) -> TensorResult<Self> {
        let legal = !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if legal {
            Ok(Self {
                name: name.to_owned(),
            })
        } else {
            Err(TensorError::MalformedDimSymbol)
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for DimSymbol {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.name)
    }
}

/// One axis of a shape expression.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DimExpr {
    /// Known at graph construction.
    Static(u64),
    /// Dynamic and unconstrained beyond whatever relations name it.
    Symbolic(DimSymbol),
    /// Dynamic and range-bounded. The bounds are checked at binding time, so a value outside them
    /// is a refusal at the boundary rather than a wrong specialization later.
    Bounded {
        symbol: DimSymbol,
        min: u64,
        max: u64,
    },
}

/// A batch whose rows have different lengths.
///
/// The row lengths are the shape: padding them to a rectangle is a plan decision with a cost, and
/// this type refuses to make it silently by never resolving to a dense shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaggedShape {
    row_lengths: Vec<u64>,
    element_dims: Shape,
}

impl RaggedShape {
    pub fn new(row_lengths: Vec<u64>, element_dims: Shape) -> TensorResult<Self> {
        if row_lengths.is_empty() {
            return Err(TensorError::EmptyRaggedShape);
        }
        Ok(Self {
            row_lengths,
            element_dims,
        })
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.row_lengths.len()
    }

    #[must_use]
    pub fn element_dims(&self) -> &Shape {
        &self.element_dims
    }

    /// The total element count of the ragged batch, which is what an allocation actually needs.
    pub fn element_count(&self) -> TensorResult<u64> {
        let per_row = self.element_dims.element_count()?;
        let mut total: u64 = 0;
        for length in &self.row_lengths {
            let row = length
                .checked_mul(per_row)
                .ok_or(TensorError::ShapeArithmeticOverflow)?;
            total = total
                .checked_add(row)
                .ok_or(TensorError::ShapeArithmeticOverflow)?;
        }
        Ok(total)
    }
}

/// A shape as a graph declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeExpr {
    Static(Shape),
    Symbolic(Vec<DimExpr>),
    Ragged(RaggedShape),
}

impl ShapeExpr {
    /// The number of axes. A ragged shape has one row axis plus the axes each element carries.
    #[must_use]
    pub fn rank(&self) -> usize {
        match self {
            Self::Static(shape) => shape.rank(),
            Self::Symbolic(dims) => dims.len(),
            Self::Ragged(ragged) => 1 + ragged.element_dims().rank(),
        }
    }

    /// Resolves to a concrete shape under a binding of symbols.
    ///
    /// An unbound symbol is a refusal, never a guess: a shape inferred from a default would
    /// specialize a plan for a size nobody asked for.
    pub fn resolve(&self, environment: &ShapeEnvironment) -> TensorResult<Shape> {
        match self {
            Self::Static(shape) => Ok(shape.clone()),
            Self::Symbolic(dims) => {
                let mut resolved = Vec::with_capacity(dims.len());
                for dim in dims {
                    resolved.push(match dim {
                        DimExpr::Static(extent) => *extent,
                        DimExpr::Symbolic(symbol) => environment.require(symbol)?,
                        DimExpr::Bounded { symbol, min, max } => {
                            let value = environment.require(symbol)?;
                            check_bounds(symbol, value, *min, *max)?;
                            value
                        }
                    });
                }
                Ok(Shape::new(resolved))
            }
            Self::Ragged(_) => Err(TensorError::RaggedShapeIsNotDense),
        }
    }

    /// Infers symbol bindings by matching this expression against a concrete shape.
    ///
    /// This is the inference direction the runtime actually uses: a request arrives with a
    /// sequence length and the graph learns what its symbols are. A static axis that disagrees
    /// with the concrete shape is a refusal, and a symbol that would have to take two values at
    /// once is a refusal too.
    pub fn bind_against(
        &self,
        concrete: &Shape,
        environment: &mut ShapeEnvironment,
    ) -> TensorResult<()> {
        if self.rank() != concrete.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.rank(),
                found: concrete.rank(),
            });
        }
        match self {
            Self::Static(shape) => {
                for (axis, expected) in shape.dims().iter().enumerate() {
                    let found = concrete.dim(axis)?;
                    if *expected != found {
                        return Err(TensorError::DimensionMismatch {
                            axis,
                            expected: *expected,
                            found,
                        });
                    }
                }
                Ok(())
            }
            Self::Symbolic(dims) => {
                for (axis, dim) in dims.iter().enumerate() {
                    let found = concrete.dim(axis)?;
                    match dim {
                        DimExpr::Static(expected) => {
                            if *expected != found {
                                return Err(TensorError::DimensionMismatch {
                                    axis,
                                    expected: *expected,
                                    found,
                                });
                            }
                        }
                        DimExpr::Symbolic(symbol) => environment.bind(symbol.clone(), found)?,
                        DimExpr::Bounded { symbol, min, max } => {
                            check_bounds(symbol, found, *min, *max)?;
                            environment.bind(symbol.clone(), found)?;
                        }
                    }
                }
                Ok(())
            }
            Self::Ragged(_) => Err(TensorError::RaggedShapeIsNotDense),
        }
    }
}

fn check_bounds(symbol: &DimSymbol, value: u64, min: u64, max: u64) -> TensorResult<()> {
    if value < min || value > max {
        return Err(TensorError::DimensionOutOfBounds {
            symbol: symbol.clone(),
            value,
            min,
            max,
        });
    }
    Ok(())
}

/// What the symbols of a shape expression are bound to.
///
/// A binding is write-once per symbol. Rebinding to another value is the refusal, because the
/// two axes that named the same symbol were declaring that they are the same length.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShapeEnvironment {
    bindings: BTreeMap<DimSymbol, u64>,
}

impl ShapeEnvironment {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind(&mut self, symbol: DimSymbol, value: u64) -> TensorResult<()> {
        match self.bindings.get(&symbol) {
            Some(bound) if *bound != value => Err(TensorError::SymbolConflict {
                symbol,
                bound: *bound,
                offered: value,
            }),
            Some(_) => Ok(()),
            None => {
                self.bindings.insert(symbol, value);
                Ok(())
            }
        }
    }

    #[must_use]
    pub fn get(&self, symbol: &DimSymbol) -> Option<u64> {
        self.bindings.get(symbol).copied()
    }

    /// The bound value, refusing an unbound symbol.
    pub fn require(&self, symbol: &DimSymbol) -> TensorResult<u64> {
        self.get(symbol).ok_or_else(|| TensorError::UnboundSymbol {
            symbol: symbol.clone(),
        })
    }
}

/// One side of a dimension relation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DimTerm {
    Constant(u64),
    Symbol(DimSymbol),
}

impl DimTerm {
    fn value(&self, environment: &ShapeEnvironment) -> TensorResult<u64> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Symbol(symbol) => environment.require(symbol),
        }
    }
}

/// A relation between dimensions that a graph declares and a verifier checks.
///
/// Equality and divisibility are the two the architecture names, and they are the two that decide
/// whether a tiling, a head split or a group quantization is legal at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeConstraint {
    Equal { left: DimTerm, right: DimTerm },
    Divisible { dividend: DimTerm, divisor: u64 },
}

impl ShapeConstraint {
    #[must_use]
    pub fn equal(left: DimTerm, right: DimTerm) -> Self {
        Self::Equal { left, right }
    }

    /// A divisibility relation, refusing a zero divisor at construction.
    ///
    /// Zero cannot divide anything, so a constraint carrying it is not a weak constraint but a
    /// malformed one, and it must not reach the point where it would be evaluated.
    pub fn divisible(dividend: DimTerm, divisor: u64) -> TensorResult<Self> {
        if divisor == 0 {
            return Err(TensorError::ZeroDivisor);
        }
        Ok(Self::Divisible { dividend, divisor })
    }

    pub fn check(&self, environment: &ShapeEnvironment) -> TensorResult<()> {
        match self {
            Self::Equal { left, right } => {
                let left_value = left.value(environment)?;
                let right_value = right.value(environment)?;
                if left_value == right_value {
                    Ok(())
                } else {
                    Err(TensorError::UnsatisfiedEquality {
                        left: left_value,
                        right: right_value,
                    })
                }
            }
            Self::Divisible { dividend, divisor } => {
                let value = dividend.value(environment)?;
                if *divisor == 0 {
                    return Err(TensorError::ZeroDivisor);
                }
                if value % divisor == 0 {
                    Ok(())
                } else {
                    Err(TensorError::UnsatisfiedDivisibility {
                        dividend: value,
                        divisor: *divisor,
                    })
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> DimSymbol {
        DimSymbol::new(name).expect("canonical symbol name")
    }

    #[test]
    fn shape_relations_check_equality_and_divisibility() {
        let mut environment = ShapeEnvironment::new();
        environment.bind(symbol("heads"), 32).expect("first bind");
        environment
            .bind(symbol("hidden"), 4_096)
            .expect("first bind");
        environment.bind(symbol("kv-heads"), 8).expect("first bind");

        let constraints = [
            ShapeConstraint::equal(DimTerm::Symbol(symbol("hidden")), DimTerm::Constant(4_096)),
            ShapeConstraint::divisible(DimTerm::Symbol(symbol("hidden")), 128)
                .expect("non-zero divisor"),
            ShapeConstraint::divisible(DimTerm::Symbol(symbol("heads")), 8)
                .expect("non-zero divisor"),
        ];
        for constraint in &constraints {
            assert_eq!(constraint.check(&environment), Ok(()));
        }

        // A grouped-query split that does not divide is refused, not rounded.
        let indivisible = ShapeConstraint::divisible(DimTerm::Symbol(symbol("heads")), 7)
            .expect("non-zero divisor");
        assert_eq!(
            indivisible.check(&environment),
            Err(TensorError::UnsatisfiedDivisibility {
                dividend: 32,
                divisor: 7
            })
        );

        let unequal = ShapeConstraint::equal(
            DimTerm::Symbol(symbol("heads")),
            DimTerm::Symbol(symbol("kv-heads")),
        );
        assert_eq!(
            unequal.check(&environment),
            Err(TensorError::UnsatisfiedEquality { left: 32, right: 8 })
        );

        // Zero never divides, and the constraint carrying it never gets built.
        assert_eq!(
            ShapeConstraint::divisible(DimTerm::Constant(64), 0),
            Err(TensorError::ZeroDivisor)
        );
    }

    #[test]
    fn symbolic_shape_inference_binds_and_refuses_conflict() {
        let expression = ShapeExpr::Symbolic(vec![
            DimExpr::Bounded {
                symbol: symbol("batch"),
                min: 1,
                max: 64,
            },
            DimExpr::Symbolic(symbol("sequence")),
            DimExpr::Static(4_096),
        ]);

        let mut environment = ShapeEnvironment::new();
        expression
            .bind_against(&Shape::new(vec![4, 512, 4_096]), &mut environment)
            .expect("the concrete shape matches the expression");
        assert_eq!(environment.get(&symbol("batch")), Some(4));
        assert_eq!(environment.get(&symbol("sequence")), Some(512));
        assert_eq!(
            expression.resolve(&environment),
            Ok(Shape::new(vec![4, 512, 4_096]))
        );

        // The same symbol cannot take two values: that is what naming it twice declared.
        assert_eq!(
            expression.bind_against(&Shape::new(vec![4, 640, 4_096]), &mut environment),
            Err(TensorError::SymbolConflict {
                symbol: symbol("sequence"),
                bound: 512,
                offered: 640
            })
        );
        // A static axis is not negotiable.
        let mut fresh = ShapeEnvironment::new();
        assert_eq!(
            expression.bind_against(&Shape::new(vec![4, 512, 2_048]), &mut fresh),
            Err(TensorError::DimensionMismatch {
                axis: 2,
                expected: 4_096,
                found: 2_048
            })
        );
        // A bound is checked at the boundary, not after specialization.
        let mut fresh = ShapeEnvironment::new();
        assert_eq!(
            expression.bind_against(&Shape::new(vec![65, 512, 4_096]), &mut fresh),
            Err(TensorError::DimensionOutOfBounds {
                symbol: symbol("batch"),
                value: 65,
                min: 1,
                max: 64
            })
        );
        // Rank disagreement is refused before any axis is read.
        assert_eq!(
            expression.bind_against(&Shape::new(vec![4, 512]), &mut fresh),
            Err(TensorError::RankMismatch {
                expected: 3,
                found: 2
            })
        );
        // An unbound symbol does not resolve to a default.
        assert_eq!(
            expression.resolve(&ShapeEnvironment::new()),
            Err(TensorError::UnboundSymbol {
                symbol: symbol("batch")
            })
        );
    }

    #[test]
    fn ragged_shape_is_not_dense() {
        let ragged = RaggedShape::new(vec![7, 3, 512], Shape::new(vec![8, 128]))
            .expect("three rows is not empty");
        assert_eq!(ragged.rows(), 3);
        assert_eq!(ragged.element_count(), Ok((7 + 3 + 512) * 8 * 128));

        let expression = ShapeExpr::Ragged(ragged);
        assert_eq!(expression.rank(), 3);
        // Padding a ragged batch into a rectangle is a plan decision with a cost. Nothing here
        // makes it silently.
        assert_eq!(
            expression.resolve(&ShapeEnvironment::new()),
            Err(TensorError::RaggedShapeIsNotDense)
        );
        assert_eq!(
            RaggedShape::new(Vec::new(), Shape::new(vec![4])),
            Err(TensorError::EmptyRaggedShape)
        );
    }

    #[test]
    fn element_count_refuses_overflow_instead_of_wrapping() {
        let shape = Shape::new(vec![u64::MAX, 2]);
        assert_eq!(
            shape.element_count(),
            Err(TensorError::ShapeArithmeticOverflow)
        );
        assert_eq!(Shape::new(vec![2, 3, 4]).element_count(), Ok(24));
        assert_eq!(Shape::new(Vec::new()).element_count(), Ok(1));
        assert_eq!(
            Shape::new(vec![4]).dim(1),
            Err(TensorError::AxisOutOfRange { axis: 1, rank: 1 })
        );
        assert_eq!(
            DimSymbol::new("Sequence"),
            Err(TensorError::MalformedDimSymbol)
        );
        assert_eq!(DimSymbol::new(""), Err(TensorError::MalformedDimSymbol));
    }
}
