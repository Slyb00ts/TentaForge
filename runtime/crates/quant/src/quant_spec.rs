// =============================================================================
// File: quant_spec.rs
// Description: The separated storage, compute and accumulator types, and the quantization spec
//              of weights and tensors — never of request state.
// Example: QuantSpec::validate(draft, &registry)?
// =============================================================================

use crate::canonical::{CanonicalWriter, schema};
use crate::descriptor::{
    BlockShape, NumericRole, NumericStorageDescriptor, RoundingMode, SaturationMode, ScaleLayout,
    ZeroPointMode,
};
use crate::error::{NumericError, NumericResult, TripleDefect};
use crate::registry::{NumericRegistry, RegisteredSemanticId};
use std::fmt;
use tenta_core_types::ContentHash;

macro_rules! role_type {
    ($name:ident, $role:expr, $doc:literal) => {
        #[doc = $doc]
        ///
        /// The inner identity is private and the only constructor resolves it against a registry,
        /// so a value of this type is evidence that the entry exists and declared this role. There
        /// is no way to build one by asserting it.
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name {
            id: RegisteredSemanticId,
        }

        impl $name {
            /// The role a format must declare to be used here.
            pub const ROLE: NumericRole = $role;

            /// Resolves the identity and checks that the entry declared this role.
            pub fn resolve(
                id: RegisteredSemanticId,
                registry: &NumericRegistry,
            ) -> NumericResult<Self> {
                let format = registry.resolve_format(&id)?;
                if !format.roles().contains(Self::ROLE) {
                    return Err(NumericError::RoleNotDeclared {
                        id: Box::new(id),
                        role: Self::ROLE,
                    });
                }
                Ok(Self { id })
            }

            #[must_use]
            pub const fn id(&self) -> &RegisteredSemanticId {
                &self.id
            }

            /// The descriptor behind this type, from the registry that admitted it.
            pub fn descriptor<'a>(
                &self,
                registry: &'a NumericRegistry,
            ) -> NumericResult<&'a NumericStorageDescriptor> {
                Ok(registry.resolve_format(&self.id)?.descriptor())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}", self.id)
            }
        }
    };
}

role_type!(
    StorageType,
    NumericRole::Storage,
    "The format bits actually live in."
);
role_type!(
    ComputeType,
    NumericRole::Compute,
    "The format a multiply is performed in. This is where TF32 is legal, and the only place it is."
);
role_type!(
    AccumulatorType,
    NumericRole::Accumulator,
    "The format partial sums are kept in. Distinct from the compute type, because the width that \
     holds a product is not the width that holds a sum of ten thousand of them."
);

/// A quantization spec as a manifest declares it, before its fields have been checked against each
/// other or against the registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantSpecDraft {
    pub storage: RegisteredSemanticId,
    pub compute: RegisteredSemanticId,
    pub accumulator: RegisteredSemanticId,
    pub group_size: Option<u32>,
    pub scale_layout: ScaleLayout,
    pub zero_point: ZeroPointMode,
    pub block_shape: Option<BlockShape>,
    pub rounding: RoundingMode,
    pub saturation: SaturationMode,
}

/// How the weights and tensors of a model are encoded.
///
/// **This is not a state encoding.** The representation of a request's key/value cache, its
/// convolution state or its recurrent matrices changes with block age, memory tier and access
/// phase, and it is described by the state encoding contract of its own card. Nothing in this
/// type is reachable from there, and nothing here should ever be read as "the format the state is
/// in": a weight format that implied one would make the two move together, which is exactly what
/// the invariants forbid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    storage: StorageType,
    compute: ComputeType,
    accumulator: AccumulatorType,
    group_size: Option<u32>,
    scale_layout: ScaleLayout,
    zero_point: ZeroPointMode,
    block_shape: Option<BlockShape>,
    rounding: RoundingMode,
    saturation: SaturationMode,
}

impl QuantSpec {
    /// Resolves the three types and checks the combination.
    ///
    /// The checks are the ones that have an answer independent of a device: an accumulator
    /// narrower than the compute type cannot hold what it accumulates, an integer accumulator
    /// cannot accumulate floating products, a group size and a scale layout that disagree describe
    /// two different tensors, and a block or scale the format itself fixes cannot be overridden by
    /// the spec that uses it. What a particular device supports is a capability question and
    /// belongs to the device card, not here.
    pub fn validate(draft: QuantSpecDraft, registry: &NumericRegistry) -> NumericResult<Self> {
        let storage = StorageType::resolve(draft.storage, registry)?;
        let compute = ComputeType::resolve(draft.compute, registry)?;
        let accumulator = AccumulatorType::resolve(draft.accumulator, registry)?;

        let storage_descriptor = storage.descriptor(registry)?;
        let compute_descriptor = compute.descriptor(registry)?;
        let accumulator_descriptor = accumulator.descriptor(registry)?;
        let defect = |defect: TripleDefect| NumericError::InconsistentNumericTriple { defect };

        if accumulator_descriptor.storage_bits() < compute_descriptor.storage_bits() {
            return Err(defect(TripleDefect::AccumulatorNarrowerThanCompute));
        }
        if compute_descriptor.is_float() && !accumulator_descriptor.is_float() {
            return Err(defect(TripleDefect::FloatComputeIntegerAccumulator));
        }
        // Exhaustive over `ScaleLayout` rather than closed with a wildcard. The enum is in this
        // tree and is not `#[non_exhaustive]`, so a layout added later that needs a group size
        // would have been admitted silently by a `_ => {}` arm — the same shape `CodeKind::of` was
        // made exhaustive for.
        match (draft.group_size, draft.scale_layout) {
            (Some(size), ScaleLayout::PerGroup { group_size }) if size == group_size => {}
            (None, ScaleLayout::PerGroup { .. }) | (Some(_), _) => {
                return Err(defect(TripleDefect::GroupSizeLayoutMismatch));
            }
            (
                None,
                ScaleLayout::PerTensor | ScaleLayout::PerAxis { .. } | ScaleLayout::PerBlock,
            ) => {}
        }
        if let Some(block) = storage_descriptor.block()
            && draft.block_shape.as_ref() != Some(block) {
                return Err(defect(TripleDefect::BlockShapeMismatch));
            }
        if let Some(scale) = storage_descriptor.scale()
            && scale.layout() != draft.scale_layout {
                return Err(defect(TripleDefect::ScaleLayoutMismatch));
            }
        if storage_descriptor.zero_point() != ZeroPointMode::Absent
            && storage_descriptor.zero_point() != draft.zero_point
        {
            return Err(defect(TripleDefect::ZeroPointMismatch));
        }
        if storage_descriptor.is_float() && draft.zero_point != ZeroPointMode::Absent {
            return Err(defect(TripleDefect::ZeroPointOnFloatStorage));
        }
        Ok(Self {
            storage,
            compute,
            accumulator,
            group_size: draft.group_size,
            scale_layout: draft.scale_layout,
            zero_point: draft.zero_point,
            block_shape: draft.block_shape,
            rounding: draft.rounding,
            saturation: draft.saturation,
        })
    }

    #[must_use]
    pub const fn storage(&self) -> &StorageType {
        &self.storage
    }

    /// The format the multiply is performed in.
    ///
    /// This is the separation the card is named after: a kernel-selection card decides between a
    /// TF32 and an FP32 multiply over the same stored bits by reading this, and it can only do that
    /// if the validated spec hands it back.
    #[must_use]
    pub const fn compute(&self) -> &ComputeType {
        &self.compute
    }

    #[must_use]
    pub const fn accumulator(&self) -> &AccumulatorType {
        &self.accumulator
    }

    #[must_use]
    pub const fn group_size(&self) -> Option<u32> {
        self.group_size
    }

    /// Where one scale applies. Checked against the storage descriptor at validation, so what is
    /// read here agrees with the format.
    #[must_use]
    pub const fn scale_layout(&self) -> ScaleLayout {
        self.scale_layout
    }

    #[must_use]
    pub const fn zero_point(&self) -> ZeroPointMode {
        self.zero_point
    }

    /// The block a blocked format is quantized over, if it is blocked.
    #[must_use]
    pub const fn block_shape(&self) -> Option<&BlockShape> {
        self.block_shape.as_ref()
    }

    #[must_use]
    pub const fn rounding(&self) -> RoundingMode {
        self.rounding
    }

    #[must_use]
    pub const fn saturation(&self) -> SaturationMode {
        self.saturation
    }

    /// The content-addressed identity of this spec.
    ///
    /// It is derived from the whole canonical body, so two specs that differ in any clause have
    /// different identities and an element type naming one cannot silently become the other.
    pub fn id(&self) -> NumericResult<QuantSpecId> {
        let mut writer = CanonicalWriter::new();
        self.storage.id().encode(&mut writer);
        self.compute.id().encode(&mut writer);
        self.accumulator.id().encode(&mut writer);
        match self.group_size {
            Some(size) => {
                writer.tag(1).u32(size);
            }
            None => {
                writer.tag(0);
            }
        }
        self.scale_layout.encode(&mut writer);
        self.zero_point.encode(&mut writer);
        match &self.block_shape {
            Some(block) => {
                writer.tag(1);
                block.encode(&mut writer);
            }
            None => {
                writer.tag(0);
            }
        }
        self.rounding.encode(&mut writer);
        self.saturation.encode(&mut writer);
        Ok(QuantSpecId(writer.hash(schema("tensor-quant-spec", 1)?)))
    }
}

/// The identity of a quantization spec: the content hash of its canonical body.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuantSpecId(ContentHash);

impl QuantSpecId {
    /// The content hash this identity is.
    ///
    /// A downstream identity that folds an element type into its own hash needs the digest, not a
    /// rendering of it: hashing `Display` output would put a hexadecimal string into a
    /// domain-separated body and lose the domain the digest carries.
    #[must_use]
    pub const fn content_hash(&self) -> &ContentHash {
        &self.0
    }
}

impl fmt::Display for QuantSpecId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The three role types are nominal, and the proof is a compilation that must fail.
///
/// A format admitted for storage is not thereby admitted for computation. Passing one where the
/// other is required does not compile, so the role check cannot be lost by an assignment.
///
/// ```compile_fail
/// use tenta_quant::{ComputeType, NumericRegistry, StorageType, standard_alias};
///
/// fn multiplies_in(_format: ComputeType) {}
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let registry = NumericRegistry::with_standard_formats()?;
/// let fp32 = standard_alias(&registry, "fp32")?;
/// let storage = StorageType::resolve(fp32, &registry)?;
/// multiplies_in(storage);
/// # Ok(())
/// # }
/// ```
///
/// Nor can the check be skipped by building the type directly: the identity inside is private, so
/// `resolve` — which asks the registry whether the entry declared the role — is the only way in.
///
/// ```compile_fail
/// use tenta_quant::{NumericRegistry, StorageType, standard_alias};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let registry = NumericRegistry::with_standard_formats()?;
/// let tf32 = standard_alias(&registry, "tf32")?;
/// let storage = StorageType { id: tf32 };
/// # Ok(())
/// # }
/// ```
pub mod numeric_role_types_do_not_interconvert {}

/// A draft is not a specification, and the compiler says so.
///
/// ```compile_fail
/// use tenta_quant::{QuantSpec, QuantSpecDraft};
///
/// fn plans_with(_spec: QuantSpec) {}
///
/// # fn main() {
/// let draft: QuantSpecDraft = unimplemented!();
/// plans_with(draft);
/// # }
/// ```
pub mod a_quant_spec_draft_is_not_a_quant_spec {}

