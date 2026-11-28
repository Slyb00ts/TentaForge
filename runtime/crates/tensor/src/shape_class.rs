// =============================================================================
// File: shape_class.rs
// Description: Shape classes, their padding policy, and the single deterministic classification
//              every layer has to go through.
// Example: let key = class.classify(&shape)?.cache_key();
// =============================================================================

use crate::error::{TensorError, TensorResult};
use crate::shape::Shape;
pub use tenta_quant::ShapeClassId;

/// The version of the class specification.
///
/// It is part of every cache key derived from a classification. Moving a bucket boundary is a
/// change of what a key means, so the entries under the old boundaries have to stop matching —
/// visibly, by the version changing, not silently by luck.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeClassSpecVersion(u32);

impl ShapeClassSpecVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// How one axis is classified.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DimClass {
    Exact(u64),
    Bucketed { boundaries: Vec<u64> },
    Unbounded { granularity: u64 },
}

/// What the plan does with the gap between the real extent and its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PaddingPolicy {
    /// Run the bucket's upper bound and ignore the tail. The padded extent is what the kernel is
    /// specialized for and what the cost model is charged for.
    PadToBucketBoundary,
    /// Run the real extents, with the ragged metadata the kernel needs.
    RaggedNoPadding,
    /// Compile for this exact shape.
    ExactSpecialization,
}

/// A named, versioned bucketing of the dynamic dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeClass {
    id: ShapeClassId,
    spec_version: ShapeClassSpecVersion,
    dims: Vec<DimClass>,
    padding_policy: PaddingPolicy,
}

impl ShapeClass {
    /// Builds a class, refusing a bucketing that cannot classify deterministically.
    ///
    /// Boundaries must be strictly increasing and positive, because the rule "the first boundary
    /// at least as large as the value" needs a unique answer; a zero granularity would divide by
    /// zero; and `ExactSpecialization` over a bucketed axis is a contradiction — it says both
    /// "compile for this shape" and "compile for this range".
    pub fn new(
        id: ShapeClassId,
        spec_version: ShapeClassSpecVersion,
        dims: Vec<DimClass>,
        padding_policy: PaddingPolicy,
    ) -> TensorResult<Self> {
        if dims.is_empty() {
            return Err(TensorError::MalformedShapeClass);
        }
        for dim in &dims {
            match dim {
                DimClass::Exact(_) => {}
                DimClass::Bucketed { boundaries } => {
                    if boundaries.is_empty() || boundaries.first() == Some(&0) {
                        return Err(TensorError::MalformedShapeClass);
                    }
                    if boundaries.windows(2).any(|pair| match pair {
                        [left, right] => left >= right,
                        _ => false,
                    }) {
                        return Err(TensorError::MalformedShapeClass);
                    }
                }
                DimClass::Unbounded { granularity } => {
                    if *granularity == 0 {
                        return Err(TensorError::MalformedShapeClass);
                    }
                }
            }
        }
        if padding_policy == PaddingPolicy::ExactSpecialization
            && dims.iter().any(|dim| !matches!(dim, DimClass::Exact(_)))
        {
            return Err(TensorError::PaddingPolicyMismatch);
        }
        Ok(Self {
            id,
            spec_version,
            dims,
            padding_policy,
        })
    }

    #[must_use]
    pub const fn id(&self) -> &ShapeClassId {
        &self.id
    }

    #[must_use]
    pub const fn spec_version(&self) -> ShapeClassSpecVersion {
        self.spec_version
    }

    /// Assigns a concrete shape to this class.
    ///
    /// **This is the only classification function in the workspace.** A `ClassifiedShape` has
    /// private fields and no other constructor, so a second layer cannot produce one by writing
    /// its own bucketing: it either calls this or it has nothing to key a cache with. That is the
    /// structural half of "two layers must not classify the same shape differently"; the other
    /// half is the test that sweeps values through both call sites.
    ///
    /// Growing past the top bucket is a defined event, not a clamp: the refusal names the axis,
    /// the value and the limit, which is what a migration to the neighbouring class needs.
    pub fn classify(&self, shape: &Shape) -> TensorResult<ClassifiedShape> {
        if shape.rank() != self.dims.len() {
            return Err(TensorError::RankMismatch {
                expected: self.dims.len(),
                found: shape.rank(),
            });
        }
        let mut assignments = Vec::with_capacity(self.dims.len());
        let mut padded = Vec::with_capacity(self.dims.len());
        for (axis, dim) in self.dims.iter().enumerate() {
            let value = shape.dim(axis)?;
            let assignment = match dim {
                DimClass::Exact(expected) => {
                    if value != *expected {
                        return Err(TensorError::ShapeOutsideClass { axis, value });
                    }
                    DimAssignment::Exact(value)
                }
                DimClass::Bucketed { boundaries } => {
                    let found = boundaries
                        .iter()
                        .enumerate()
                        .find(|(_, boundary)| **boundary >= value);
                    match found {
                        Some((index, boundary)) => DimAssignment::Bucket {
                            index: u32::try_from(index)
                                .map_err(|_| TensorError::ShapeArithmeticOverflow)?,
                            upper: *boundary,
                        },
                        None => {
                            return Err(TensorError::ShapeExceedsClass {
                                axis,
                                value,
                                limit: boundaries.last().copied().unwrap_or_default(),
                            });
                        }
                    }
                }
                DimClass::Unbounded { granularity } => {
                    let index = value.div_ceil(*granularity);
                    let upper = index
                        .checked_mul(*granularity)
                        .ok_or(TensorError::ShapeArithmeticOverflow)?;
                    DimAssignment::Granule { index, upper }
                }
            };
            padded.push(match self.padding_policy {
                PaddingPolicy::PadToBucketBoundary => assignment.upper(),
                PaddingPolicy::RaggedNoPadding | PaddingPolicy::ExactSpecialization => value,
            });
            assignments.push(assignment);
        }
        Ok(ClassifiedShape {
            class: self.id.clone(),
            spec_version: self.spec_version,
            padding_policy: self.padding_policy,
            assignments,
            padded: Shape::new(padded),
        })
    }
}

/// Where one axis landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DimAssignment {
    Exact(u64),
    Bucket { index: u32, upper: u64 },
    Granule { index: u64, upper: u64 },
}

impl DimAssignment {
    /// The extent a padded plan actually runs for this axis.
    #[must_use]
    pub const fn upper(self) -> u64 {
        match self {
            Self::Exact(value) => value,
            Self::Bucket { upper, .. } | Self::Granule { upper, .. } => upper,
        }
    }
}

/// The result of classifying a shape.
///
/// The fields are private and there is no constructor other than [`ShapeClass::classify`]. That is
/// deliberate: an assignment that some other layer computed for itself must not be expressible.
///
/// ```compile_fail
/// use tenta_tensor::shape::Shape;
/// use tenta_tensor::shape_class::{
///     ClassifiedShape, DimAssignment, PaddingPolicy, ShapeClassId, ShapeClassSpecVersion,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let hand_rolled = ClassifiedShape {
///     class: ShapeClassId::new("decode")?,
///     spec_version: ShapeClassSpecVersion::new(1),
///     padding_policy: PaddingPolicy::PadToBucketBoundary,
///     assignments: vec![DimAssignment::Bucket { index: 0, upper: 128 }],
///     padded: Shape::new(vec![128]),
/// };
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClassifiedShape {
    class: ShapeClassId,
    spec_version: ShapeClassSpecVersion,
    padding_policy: PaddingPolicy,
    assignments: Vec<DimAssignment>,
    padded: Shape,
}

impl ClassifiedShape {
    #[must_use]
    pub const fn spec_version(&self) -> ShapeClassSpecVersion {
        self.spec_version
    }

    #[must_use]
    pub fn assignments(&self) -> &[DimAssignment] {
        &self.assignments
    }

    /// The padding policy of the class this shape was classified against.
    ///
    /// The architecture makes the policy part of the plan variant and of its cost, so the variant
    /// identity computed downstream has to be able to read it: padding to a bucket boundary, ragged
    /// execution and exact specialization are three different plans over one classified shape.
    #[must_use]
    pub const fn padding_policy(&self) -> PaddingPolicy {
        self.padding_policy
    }

    /// The extents the plan runs, after the padding policy has been applied.
    #[must_use]
    pub const fn padded_shape(&self) -> &Shape {
        &self.padded
    }

    /// The key any cache holding this classification must use.
    ///
    /// It carries the specification version, so moving a boundary invalidates the entries written
    /// under the old one instead of quietly matching them.
    #[must_use]
    pub fn cache_key(&self) -> ShapeClassCacheKey {
        ShapeClassCacheKey {
            class: self.class.clone(),
            spec_version: self.spec_version,
            padding_policy: self.padding_policy,
            assignments: self.assignments.clone(),
        }
    }
}

/// The cache key of a classified shape.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeClassCacheKey {
    class: ShapeClassId,
    spec_version: ShapeClassSpecVersion,
    padding_policy: PaddingPolicy,
    assignments: Vec<DimAssignment>,
}

impl ShapeClassCacheKey {
    #[must_use]
    pub const fn spec_version(&self) -> ShapeClassSpecVersion {
        self.spec_version
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_class(version: u32) -> ShapeClass {
        ShapeClass::new(
            ShapeClassId::new("decode-attention").expect("canonical id"),
            ShapeClassSpecVersion::new(version),
            vec![
                DimClass::Exact(1),
                DimClass::Bucketed {
                    boundaries: vec![128, 512, 2_048],
                },
                DimClass::Unbounded { granularity: 256 },
            ],
            PaddingPolicy::PadToBucketBoundary,
        )
        .expect("a well-formed class")
    }

    /// An oracle written from the rule as stated, not from the implementation.
    fn expected_bucket(boundaries: &[u64], value: u64) -> Option<(u32, u64)> {
        for (index, boundary) in boundaries.iter().enumerate() {
            if *boundary >= value {
                return Some((u32::try_from(index).expect("a small index"), *boundary));
            }
        }
        None
    }

    #[test]
    fn shape_class_assignment_is_layer_invariant() {
        // "Two layers cannot classify one shape differently" is not something a test can observe by
        // calling one function twice. It reduces to two properties, and this test carries the first
        // while the `compile_fail` doctest on `ClassifiedShape` carries the second:
        //
        //   1. the rule is a pure function of the class and the value — checked here against an
        //      oracle written from the rule rather than from the implementation, over every value
        //      in the class;
        //   2. there is no second way to obtain a classification — `ClassifiedShape` has private
        //      fields and one producer, so a layer that wanted its own bucketing has nothing to
        //      key a cache with.
        //
        // The scan below is what keeps (2) true as the crate grows.
        let class = decode_class(1);
        let boundaries = [128_u64, 512, 2_048];

        for sequence in 1..=2_048_u64 {
            let shape = Shape::new(vec![1, sequence, 3_000]);
            let classified = class.classify(&shape).expect("within the class");
            let (index, upper) = expected_bucket(&boundaries, sequence).expect("within the class");
            assert_eq!(
                classified.assignments().get(1),
                Some(&DimAssignment::Bucket { index, upper }),
                "sequence {sequence} did not land where the rule says"
            );
            assert_eq!(classified.padded_shape().dim(1), Ok(upper));
            // The unbounded axis rounds up to its granularity, and 3000 is not a multiple of 256.
            assert_eq!(
                classified.assignments().get(2),
                Some(&DimAssignment::Granule {
                    index: 12,
                    upper: 3_072
                })
            );
            // Pure: the same class and value give the same key however many callers ask.
            assert_eq!(
                classified.cache_key(),
                class
                    .classify(&shape)
                    .expect("within the class")
                    .cache_key()
            );
        }

        // Exactly one function in the crate hands back a classification. If a second one appears,
        // this fails, and the property above stops resting on review.
        let mut producers = Vec::new();
        let source_root = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        for entry in std::fs::read_dir(source_root).expect("the crate can read its own source") {
            let path = entry.expect("a readable directory entry").path();
            let text = std::fs::read_to_string(&path).expect("a readable source file");
            for line in text.lines() {
                let line = line.trim();
                if line.starts_with("pub fn") && line.contains("ClassifiedShape") {
                    producers.push(line.to_owned());
                }
            }
        }
        assert_eq!(
            producers,
            vec![
                "pub fn classify(&self, shape: &Shape) -> TensorResult<ClassifiedShape> {"
                    .to_owned()
            ],
            "a second producer of ClassifiedShape appeared"
        );

        // The specification version is part of the key: moving a boundary cannot silently reuse an
        // entry compiled under the old one.
        let shape = Shape::new(vec![1, 300, 256]);
        let first = class
            .classify(&shape)
            .expect("within the class")
            .cache_key();
        let second = decode_class(2)
            .classify(&shape)
            .expect("within the class")
            .cache_key();
        assert_ne!(first, second);
        assert_eq!(first.spec_version(), ShapeClassSpecVersion::new(1));

        // Growing past the top bucket is a named event with the numbers a migration needs.
        assert_eq!(
            class.classify(&Shape::new(vec![1, 2_049, 256])),
            Err(TensorError::ShapeExceedsClass {
                axis: 1,
                value: 2_049,
                limit: 2_048
            })
        );
        // An exact axis is exact.
        assert_eq!(
            class.classify(&Shape::new(vec![2, 128, 256])),
            Err(TensorError::ShapeOutsideClass { axis: 0, value: 2 })
        );
        assert_eq!(
            class.classify(&Shape::new(vec![1, 128])),
            Err(TensorError::RankMismatch {
                expected: 3,
                found: 2
            })
        );
    }

    #[test]
    fn malformed_shape_classes_are_refused() {
        let id = ShapeClassId::new("prefill").expect("canonical id");
        let version = ShapeClassSpecVersion::new(1);
        // Boundaries that are not strictly increasing have no unique first match.
        assert_eq!(
            ShapeClass::new(
                id.clone(),
                version,
                vec![DimClass::Bucketed {
                    boundaries: vec![128, 128]
                }],
                PaddingPolicy::PadToBucketBoundary
            ),
            Err(TensorError::MalformedShapeClass)
        );
        assert_eq!(
            ShapeClass::new(
                id.clone(),
                version,
                vec![DimClass::Bucketed {
                    boundaries: Vec::new()
                }],
                PaddingPolicy::PadToBucketBoundary
            ),
            Err(TensorError::MalformedShapeClass)
        );
        assert_eq!(
            ShapeClass::new(
                id.clone(),
                version,
                vec![DimClass::Unbounded { granularity: 0 }],
                PaddingPolicy::RaggedNoPadding
            ),
            Err(TensorError::MalformedShapeClass)
        );
        // "Compile for this exact shape" over a bucketed axis says two things at once.
        assert_eq!(
            ShapeClass::new(
                id,
                version,
                vec![DimClass::Bucketed {
                    boundaries: vec![64]
                }],
                PaddingPolicy::ExactSpecialization
            ),
            Err(TensorError::PaddingPolicyMismatch)
        );
        // The identity is the numeric layer's canonical name, so a non-canonical one is refused
        // there — one charset, one check, and a shape class and a fingerprint cannot spell one
        // class two ways.
        assert!(ShapeClassId::new("Prefill").is_err());
    }

    #[test]
    fn padding_policy_decides_what_the_plan_runs() {
        let padded = decode_class(1)
            .classify(&Shape::new(vec![1, 300, 300]))
            .expect("within the class");
        assert_eq!(padded.padded_shape(), &Shape::new(vec![1, 512, 512]));

        let ragged = ShapeClass::new(
            ShapeClassId::new("decode-attention").expect("canonical id"),
            ShapeClassSpecVersion::new(1),
            vec![
                DimClass::Exact(1),
                DimClass::Bucketed {
                    boundaries: vec![128, 512, 2_048],
                },
                DimClass::Unbounded { granularity: 256 },
            ],
            PaddingPolicy::RaggedNoPadding,
        )
        .expect("a well-formed class")
        .classify(&Shape::new(vec![1, 300, 300]))
        .expect("within the class");
        assert_eq!(ragged.padded_shape(), &Shape::new(vec![1, 300, 300]));
        // The two policies produce different keys, so a variant compiled for one is not reused for
        // the other.
        assert_ne!(padded.cache_key(), ragged.cache_key());
    }
}
