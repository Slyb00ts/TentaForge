// =============================================================================
// File: specialization.rs
// Description: The shape class a variant was specialized for, as one value that yields both the
//              cache key and the bytes that go into the variant identity.
// Example: ShapeClassSpecialization::new(&class, &shape)?
// =============================================================================

//! A variant is compiled for a shape class, and two facts about that class have to agree: the key a
//! cache files it under, and the identity two variants are compared by. Keeping them as two values
//! is how a plan compiled for `decode` comes to answer a lookup made for `prefill`.
//!
//! So there is one value. It is built from a [`ShapeClass`] and a concrete [`Shape`], it classifies
//! through [`ShapeClass::classify`] — the only classification function in the workspace — and both
//! the key and the encoding come out of that one classification.

use crate::canonical::CanonicalWriter;
use crate::error::PlanResult;
use tenta_quant::ShapeClassId;
use tenta_tensor::{ClassifiedShape, DimAssignment, Shape, ShapeClass, ShapeClassCacheKey};

/// One shape class, specialized to one shape.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeClassSpecialization {
    id: ShapeClassId,
    shape: Shape,
    classified: ClassifiedShape,
}

impl ShapeClassSpecialization {
    /// Classifies a shape against a class.
    ///
    /// The identity comes from the same [`ShapeClass`] the classification did, so the two cannot
    /// name different classes.
    pub fn new(class: &ShapeClass, shape: &Shape) -> PlanResult<Self> {
        Ok(Self {
            id: class.id().clone(),
            shape: shape.clone(),
            classified: class.classify(shape)?,
        })
    }

    #[must_use]
    pub const fn id(&self) -> &ShapeClassId {
        &self.id
    }

    /// The key a cache files this under.
    #[must_use]
    pub fn cache_key(&self) -> ShapeClassCacheKey {
        self.classified.cache_key()
    }

    #[must_use]
    pub const fn classified(&self) -> &ClassifiedShape {
        &self.classified
    }

    /// The bytes that go into a variant identity.
    ///
    /// The class name, the specification version, the axis assignments, the padded extents and the
    /// shape that was classified. The padding policy is *not* here, because `tenta-tensor` exposes
    /// no accessor for it; the cache key does carry it, and the cache is keyed by that key rather
    /// than by this digest, so the gap is bounded to the identity and is recorded in the evidence.
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.id.as_str());
        writer.u32(self.classified.spec_version().get());
        let assignments = self.classified.assignments();
        writer.count(assignments.len());
        for assignment in assignments {
            match assignment {
                DimAssignment::Exact(value) => {
                    writer.tag(1).u64(*value);
                }
                DimAssignment::Bucket { index, upper } => {
                    writer.tag(2).u32(*index).u64(*upper);
                }
                DimAssignment::Granule { index, upper } => {
                    writer.tag(3).u64(*index).u64(*upper);
                }
            }
        }
        let padded = self.classified.padded_shape();
        writer.count(padded.rank());
        for axis in 0..padded.rank() {
            writer.u64(padded.dim(axis).unwrap_or_default());
        }
        writer.count(self.shape.rank());
        for axis in 0..self.shape.rank() {
            writer.u64(self.shape.dim(axis).unwrap_or_default());
        }
    }
}
