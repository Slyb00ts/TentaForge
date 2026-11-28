// =============================================================================
// File: high.rs
// Description: The typed model semantics of chapter 9.1 — position encoding, attention memory,
//              linear recurrence and gated DeltaNet, cross attention, MoE routing, multimodal
//              sequence assembly and the ordered output transform pipeline.
// Example: PositionEncodingSpec::Rotary(RotaryPositionSpec::new(128, base, ..)?)
// =============================================================================

//! These types exist so that nothing downstream ever has to ask which model it is running.
//!
//! Chapter 42 forbids a model-specific implementation of DeltaNet, position encoding,
//! indexed/compressed attention, cross attention, MoE routing, multimodal assembly or output
//! transforms outside the typed High IR. What makes that enforceable is that the semantics are
//! *data on the operation*: a verifier can read a `MoERoutingSpec` and refuse it, and there is no
//! second place where a model name could decide the same thing differently.
//!
//! Every family that could grow has a `Custom` arm, and every `Custom` arm carries a registry
//! identity rather than a string. Invariant 76 is what makes that safe: the identity has to resolve
//! to a complete registered semantics or the graph is refused.

use crate::identity::ExpertId;
use crate::refusal::{Refusal, SpecificationDefect};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_quant::{ErrorTolerance, RegisteredSemanticId, SemanticName, SemanticVersion};
use tenta_tensor::AxisName;

// ---- position encoding ---------------------------------------------------------------------

/// A `Custom` position encoding, named by a registry identity.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CustomPositionEncodingId(RegisteredSemanticId);

/// A `Custom` attention memory, named by a registry identity.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CustomAttentionMemoryId(RegisteredSemanticId);

/// A `Custom` operation a backend implements as a native region, named by a registry identity.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CustomOperationId(RegisteredSemanticId);

macro_rules! custom_identity {
    ($name:ident) => {
        impl $name {
            #[must_use]
            pub const fn new(id: RegisteredSemanticId) -> Self {
                Self(id)
            }

            #[must_use]
            pub const fn id(&self) -> &RegisteredSemanticId {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}", self.0)
            }
        }
    };
}

// No `family()` accessor: the family of a registered semantics is what the registration said, not
// what the use site assumed. Reading it off the wrapper type would answer the question by restating
// the question, which is exactly how a position encoding got accepted as an attention memory.
custom_identity!(CustomPositionEncodingId);
custom_identity!(CustomAttentionMemoryId);
custom_identity!(CustomOperationId);

/// Which family a `Custom` identity was used in.
///
/// The refusal for an unregistered `Custom` names the family, because "this identity is not
/// registered" and "this identity is registered, but as an attention memory and you used it as a
/// position encoding" are different defects with different fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CustomFamily {
    PositionEncoding,
    AttentionMemory,
    /// The encoding a state slot is held in. Not a `QuantSpec`: invariant 55 keeps weight formats
    /// and state encodings apart, and so does this list.
    StateEncoding,
    BackendOperation,
}

impl fmt::Display for CustomFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PositionEncoding => formatter.write_str("position encoding"),
            Self::AttentionMemory => formatter.write_str("attention memory"),
            Self::StateEncoding => formatter.write_str("state encoding"),
            Self::BackendOperation => formatter.write_str("backend operation"),
        }
    }
}

/// Whether the rotary pairs are adjacent or split across the halves of the head dimension.
///
/// Two models that agree on every number and disagree here compute different things, which is why
/// this is a declared field and not a convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RotaryInterleave {
    /// Pairs are `(2i, 2i+1)`.
    Interleaved,
    /// Pairs are `(i, i + rotary_dim/2)`.
    Halved,
}

/// Which layers an encoding applies to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LayerAssignment {
    AllLayers,
    /// A non-empty explicit set. An empty one would mean "no layers", which is `None` encoding
    /// spelled in a way a reader would mistake for "every layer".
    Layers(BTreeSet<u32>),
}

impl LayerAssignment {
    pub fn layers(layers: BTreeSet<u32>) -> Result<Self, Refusal> {
        if layers.is_empty() {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::EmptyLayerAssignment,
            ));
        }
        Ok(Self::Layers(layers))
    }
}

/// How the context is stretched beyond the length the model was trained at.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum PositionScaling {
    None,
    Linear { factor: f64 },
    Ntk { factor: f64 },
}

impl PositionScaling {
    fn validate(self) -> Result<Self, Refusal> {
        let factor = match self {
            Self::None => return Ok(self),
            Self::Linear { factor } | Self::Ntk { factor } => factor,
        };
        if !factor.is_finite() || factor <= 0.0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::NonPositiveScalingFactor,
            ));
        }
        Ok(self)
    }
}

/// Rotary position encoding, with every number that changes the answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotaryPositionSpec {
    rotary_dim: u32,
    base: f64,
    interleave: RotaryInterleave,
    original_context: u32,
    scaling: PositionScaling,
}

impl RotaryPositionSpec {
    /// Builds a rotary spec, refusing the numbers that cannot describe one.
    ///
    /// An odd rotary dimension has no last pair to rotate, and a base at or below one gives every
    /// frequency the same value. Both are refused here rather than producing a plausible-looking
    /// table of frequencies further down.
    pub fn new(
        rotary_dim: u32,
        base: f64,
        interleave: RotaryInterleave,
        original_context: u32,
        scaling: PositionScaling,
    ) -> Result<Self, Refusal> {
        if rotary_dim == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroRotaryDimension,
            ));
        }
        if !rotary_dim.is_multiple_of(2) {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::OddRotaryDimension,
            ));
        }
        if !base.is_finite() || base <= 1.0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::NonPositiveRotaryBase,
            ));
        }
        if original_context == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroOriginalContext,
            ));
        }
        Ok(Self {
            rotary_dim,
            base,
            interleave,
            original_context,
            scaling: scaling.validate()?,
        })
    }

    #[must_use]
    pub const fn rotary_dim(&self) -> u32 {
        self.rotary_dim
    }

    #[must_use]
    pub const fn base(&self) -> f64 {
        self.base
    }

    #[must_use]
    pub const fn interleave(&self) -> RotaryInterleave {
        self.interleave
    }

    #[must_use]
    pub const fn original_context(&self) -> u32 {
        self.original_context
    }

    #[must_use]
    pub const fn scaling(&self) -> PositionScaling {
        self.scaling
    }
}

/// The fraction of the head dimension a partial rotary rotates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartialRotaryFraction {
    numerator: u32,
    denominator: u32,
}

impl PartialRotaryFraction {
    pub fn new(numerator: u32, denominator: u32) -> Result<Self, Refusal> {
        if denominator == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroDenominator,
            ));
        }
        if numerator == 0 || numerator > denominator {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::PartialRotaryFractionOutOfRange,
            ));
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    #[must_use]
    pub const fn numerator(&self) -> u32 {
        self.numerator
    }

    #[must_use]
    pub const fn denominator(&self) -> u32 {
        self.denominator
    }
}

/// A rotary applied to part of the head dimension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartialRotaryPositionSpec {
    pub rotary: RotaryPositionSpec,
    pub fraction: PartialRotaryFraction,
}

/// One section of a multi-axis rotary: a named span of the rotary dimension.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PositionSection {
    name: SemanticName,
    width: u32,
}

impl PositionSection {
    pub fn new(name: SemanticName, width: u32) -> Result<Self, Refusal> {
        if width == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroSectionWidth,
            ));
        }
        Ok(Self { name, width })
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }
}

/// Which tensor axis carries which section of the position.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PositionAxisMapping {
    entries: BTreeMap<AxisName, SemanticName>,
}

impl PositionAxisMapping {
    pub fn new(entries: BTreeMap<AxisName, SemanticName>) -> Result<Self, Refusal> {
        if entries.is_empty() {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::EmptyAxisMapping,
            ));
        }
        Ok(Self { entries })
    }

    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<AxisName, SemanticName> {
        &self.entries
    }
}

/// A rotary whose dimension is split into sections mapped onto different axes — time, height and
/// width for a video model, for example.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiAxisRotaryPositionSpec {
    pub rotary: RotaryPositionSpec,
    pub sections: Vec<PositionSection>,
    pub axis_mapping: PositionAxisMapping,
}

/// YaRN, with the four numbers that distinguish it from a linear stretch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YarnPositionSpec {
    pub rotary: RotaryPositionSpec,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attention_factor: f64,
}

/// A relative position bias.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RelativePositionSpec {
    pub buckets: u32,
    pub max_distance: u32,
}

/// How a model encodes position, as chapter 9.1 writes it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PositionEncodingSpec {
    Rotary(RotaryPositionSpec),
    PartialRotary(PartialRotaryPositionSpec),
    MultiAxisRotary(MultiAxisRotaryPositionSpec),
    Yarn(YarnPositionSpec),
    Relative(RelativePositionSpec),
    None,
    Custom(CustomPositionEncodingId),
}

/// Which layers of the model this encoding is assigned to, carried beside the encoding so that a
/// model with a rotary on some layers and none on others is expressible without a second type.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredPositionEncoding {
    pub encoding: PositionEncodingSpec,
    pub layers: LayerAssignment,
}

// ---- attention memory ----------------------------------------------------------------------

/// How far back an attention operation may look.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AttentionWindow {
    Full,
    Sliding { width: u32 },
}

/// Dense key/value attention: the ordinary cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DenseKvSpec {
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub window: AttentionWindow,
}

/// Attention over a low-rank latent projection of the cache.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LatentCompressedAttentionSpec {
    pub latent_dim: u32,
    pub projection: RegisteredSemanticId,
    pub state_schema: StateSchemaRef,
}

/// How ties are broken when two candidates score equally.
///
/// Not an optimization detail: without a declared rule, two runs of the same request can select
/// different keys and the answer stops being reproducible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum DeterministicTieBreak {
    LowestIndex,
    HighestScoreThenLowestIndex,
}

/// The index an indexed-sparse attention selects through.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttentionIndexSpec {
    pub builder: RegisteredSemanticId,
    pub version: SemanticVersion,
}

/// Attention that selects a subset of the cache through an index.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IndexedSparseAttentionSpec {
    pub index: AttentionIndexSpec,
    pub top_k: u32,
    pub tie_break: DeterministicTieBreak,
    pub state_schema: StateSchemaRef,
    /// The numeric contract the selection is graded against. Chapter 9.1 forbids lowering this to
    /// dense attention without an explicit plan transformation *and* a matching numeric contract,
    /// so the contract has to be on the specification for the two sides to be comparable at all.
    pub numeric_contract: NumericContractRef,
}

/// Attention over a compressed summary of the older part of the sequence.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompressiveAttentionSpec {
    pub window: AttentionWindow,
    pub compressor: RegisteredSemanticId,
    pub state_schema: StateSchemaRef,
}

/// The semantics of an attention operation's memory.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AttentionMemorySpec {
    DenseKv(DenseKvSpec),
    LatentCompressed(LatentCompressedAttentionSpec),
    IndexedSparse(IndexedSparseAttentionSpec),
    Compressive(CompressiveAttentionSpec),
    Custom(CustomAttentionMemoryId),
}

// ---- linear recurrence and gated DeltaNet --------------------------------------------------

/// A versioned reference to a state schema.
///
/// Version is not optional here and is optional in [`EncoderOutputStateSchema`], because a cache
/// schema that a model declares is always written by the architecture builder, whereas an encoder
/// output arrives from another model and can arrive without one. The difference is the point:
/// invariant 16 wants the missing case expressible so it can be refused.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateSchemaRef {
    pub schema: RegisteredSemanticId,
    pub version: SemanticVersion,
}

/// The recurrence itself.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecurrenceSpec {
    pub state_dim: u32,
    pub decay: RegisteredSemanticId,
}

/// The explicit convolution state a linear-attention layer keeps beside its recurrent matrix.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConvolutionStateSpec {
    pub kernel_width: u32,
    pub channels: u32,
    pub schema: StateSchemaRef,
}

/// The gating applied to the recurrence.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GatingSpec {
    pub gate: RegisteredSemanticId,
}

/// The shape and schema of the recurrent matrix state.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecurrentStateLayout {
    pub rows: u32,
    pub columns: u32,
    pub schema: StateSchemaRef,
}

/// What chunked prefill promises about the answer relative to a reference execution.
///
/// Chapter 9.1 calls for a tolerance *or* bit equivalence, and this is that choice made explicit.
/// The tolerance type is the numeric layer's, so a chunk contract and a kernel contract are graded
/// on the same scale.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ChunkEquivalenceContract {
    BitExact,
    WithinTolerance(ErrorTolerance),
}

/// A linear recurrent attention layer.
///
/// `chunk_equivalence` is an `Option` for one reason: leaving it out has to be expressible so that
/// it can be refused. A layer whose chunked prefill promises nothing about matching the reference
/// is a layer whose prefill and decode paths are allowed to disagree.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearRecurrentAttentionSpec {
    pub recurrence: RecurrenceSpec,
    pub convolution: Option<ConvolutionStateSpec>,
    pub gating: GatingSpec,
    pub state_layout: RecurrentStateLayout,
    pub chunk_equivalence: Option<ChunkEquivalenceContract>,
}

/// The normalization inside a gated DeltaNet block.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NormalizationSpec {
    pub normalization: RegisteredSemanticId,
}

/// The delta update rule.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeltaUpdateRule {
    pub rule: RegisteredSemanticId,
}

/// A gated DeltaNet layer, defined in terms of the linear recurrence it is.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaNetSpec {
    pub linear_attention: LinearRecurrentAttentionSpec,
    pub normalization: NormalizationSpec,
    pub update_rule: DeltaUpdateRule,
}

// ---- cross attention -----------------------------------------------------------------------

/// The encoder output a decoder attends to.
///
/// The version is an `Option` because an unversioned encoder output is exactly what arrives when
/// two models are wired together by hand, and that is the case chapter 9.1 wants refused.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EncoderOutputStateSchema {
    pub schema: RegisteredSemanticId,
    pub version: Option<SemanticVersion>,
}

/// How the decoder projects the encoder output into keys and values.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrossAttentionProjectionSpec {
    pub projection: RegisteredSemanticId,
}

/// Whether the projected keys and values are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CrossAttentionCachePolicy {
    /// The projections are computed once and stored, which is a write to state and has to be
    /// declared as one.
    CacheProjections,
    /// The projections are recomputed each step.
    Recompute,
}

/// How the encoder output is masked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CrossAttentionMaskSpec {
    Full,
    /// The encoder output is padded, and the valid lengths travel with the encoder state rather
    /// than as a graph value: a mask spec naming a `ValueId` would be a reference into a module the
    /// specification does not belong to, and nothing here could check it.
    PaddedEncoderLengths,
}

/// Cross attention, binding a versioned encoder output to a decoder.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrossAttentionSpec {
    pub source: EncoderOutputStateSchema,
    pub projection: CrossAttentionProjectionSpec,
    pub cache: CrossAttentionCachePolicy,
    pub masking: CrossAttentionMaskSpec,
}

// ---- MoE routing ---------------------------------------------------------------------------

/// How the router scores experts.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouterScoreFunction {
    pub score: RegisteredSemanticId,
}

/// How router weights are normalized.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouterNormalization {
    pub normalization: RegisteredSemanticId,
}

/// How many experts a token goes to, and whether selection is grouped.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertSelectionSpec {
    top_k: u32,
    groups: Option<u32>,
}

impl ExpertSelectionSpec {
    pub fn new(top_k: u32, groups: Option<u32>) -> Result<Self, Refusal> {
        if top_k == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroTopK,
            ));
        }
        if groups == Some(0) {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroExpertGroups,
            ));
        }
        Ok(Self { top_k, groups })
    }

    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.top_k
    }

    #[must_use]
    pub const fn groups(&self) -> Option<u32> {
        self.groups
    }
}

/// How much work one expert may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ExpertCapacityPolicy {
    Unbounded,
    /// Capacity as a fraction of the even share, expressed exactly so two runs compute the same
    /// bound.
    Factor {
        numerator: u32,
        denominator: u32,
    },
}

/// What happens to a token an expert has no room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ExpertOverflowPolicy {
    Drop,
    RouteToShared,
    Fail,
}

/// The whole routing semantics, not the expert count and top-k.
///
/// `overflow` and `tie_break` are `Option` so that leaving them out is expressible and refusable.
/// A capacity policy without an overflow rule silently picks one at execution time, and a router
/// without a tie-break gives two runs of one request two different sets of experts.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MoERoutingSpec {
    pub score: RouterScoreFunction,
    pub selection: ExpertSelectionSpec,
    pub normalization: RouterNormalization,
    pub shared_experts: BTreeSet<ExpertId>,
    pub capacity: ExpertCapacityPolicy,
    pub overflow: Option<ExpertOverflowPolicy>,
    pub tie_break: Option<DeterministicTieBreak>,
}

// ---- multimodal sequence assembly ----------------------------------------------------------

/// One modality the assembled sequence takes input from.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModalityInputContract {
    pub modality: SemanticName,
    pub encoder: RegisteredSemanticId,
}

/// Where one modality's embeddings are spliced into the token sequence.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaceholderContract {
    pub modality: SemanticName,
    pub token: u32,
}

/// The patch grid a visual or audio modality is cut into.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PatchLayoutSpec {
    dims: Vec<u64>,
}

impl PatchLayoutSpec {
    pub fn new(dims: Vec<u64>) -> Result<Self, Refusal> {
        if dims.is_empty() {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::EmptyPatchLayout,
            ));
        }
        if dims.contains(&0) {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroPatchExtent,
            ));
        }
        Ok(Self { dims })
    }

    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }
}

/// Merging neighbouring patches before they enter the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpatialMergeSpec {
    pub factor: u32,
}

/// How a temporal axis maps onto position.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemporalAxisSpec {
    pub axis: AxisName,
    pub stride: u32,
}

/// How a multimodal sequence is assembled.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MultimodalSequenceAssemblySpec {
    pub modalities: Vec<ModalityInputContract>,
    pub placeholders: Vec<PlaceholderContract>,
    pub patch_layout: PatchLayoutSpec,
    pub spatial_merge: Option<SpatialMergeSpec>,
    pub temporal_mapping: Option<TemporalAxisSpec>,
    pub position_mapping: PositionAxisMapping,
}

// ---- output transforms -----------------------------------------------------------------------

/// A stage of the output pipeline, by kind.
///
/// This is the one place a closed list is the contract rather than a limitation: chapter 9.1 names
/// this order — logit scale, softcap, masking and suppression, processors, final transforms — and
/// says it is part of the model fingerprint. What can grow is the semantics inside a stage, which
/// is a registry identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum OutputTransformStageKind {
    LogitScale,
    Softcap,
    MaskingAndSuppression,
    Processor,
    Final,
}

impl OutputTransformStageKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LogitScale => "logit-scale",
            Self::Softcap => "softcap",
            Self::MaskingAndSuppression => "masking-and-suppression",
            Self::Processor => "processor",
            Self::Final => "final",
        }
    }
}

impl fmt::Display for OutputTransformStageKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One stage: what kind of transform it is and which registered semantics performs it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputTransformStage {
    pub kind: OutputTransformStageKind,
    pub transform: RegisteredSemanticId,
}

/// Which ordering of stages a pipeline claims to follow.
///
/// An unknown version is a refusal, not a fallback to the newest known order: a pipeline written
/// against an order this build does not have would otherwise be silently reordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputTransformOrderingVersion(u32);

impl OutputTransformOrderingVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The canonical order of stage kinds for this version, or `None` if this build does not know
    /// the version.
    #[must_use]
    pub const fn canonical_order(self) -> Option<&'static [OutputTransformStageKind]> {
        match self.0 {
            1 => Some(&[
                OutputTransformStageKind::LogitScale,
                OutputTransformStageKind::Softcap,
                OutputTransformStageKind::MaskingAndSuppression,
                OutputTransformStageKind::Processor,
                OutputTransformStageKind::Final,
            ]),
            _ => None,
        }
    }
}

impl fmt::Display for OutputTransformOrderingVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "ordering-v{}", self.0)
    }
}

/// The ordered output transform pipeline.
///
/// `ordering_version` is an `Option` because a pipeline without one is exactly what a model
/// converted by hand produces, and chapter 9.1 makes the order part of the model fingerprint: a
/// pipeline that does not say which order it follows cannot be part of a fingerprint.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelOutputTransformPipeline {
    pub stages: Vec<OutputTransformStage>,
    pub ordering_version: Option<OutputTransformOrderingVersion>,
}

/// The numeric identity of a lossy plan transformation, for the places that have to prove two
/// paths compute the same thing.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericContractRef(ContentHash);

impl NumericContractRef {
    #[must_use]
    pub const fn new(hash: ContentHash) -> Self {
        Self(hash)
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

/// The typed model semantics one high-level operation carries.
///
/// A closed list of *specification kinds*, which is what chapter 9.1 enumerates — not a list of
/// operator names. Which operation this is remains a registry identity, so a model family nobody
/// has written yet costs no change here.
///
/// Deliberately **not** `#[non_exhaustive]`, unlike almost everything else in this crate. A
/// downstream wildcard arm is exactly what would let a ninth kind of model semantics pass through
/// the verifier unchecked; closing the enum means adding one stops the verifier compiling, which is
/// the loudest possible reminder that it needs a rule and a rejection case.
#[derive(Clone, Debug, PartialEq)]
pub enum HighSemanticSpec {
    PositionEncoding(LayeredPositionEncoding),
    AttentionMemory(AttentionMemorySpec),
    LinearRecurrentAttention(Box<LinearRecurrentAttentionSpec>),
    GatedDeltaNet(Box<GatedDeltaNetSpec>),
    CrossAttention(Box<CrossAttentionSpec>),
    MoERouting(Box<MoERoutingSpec>),
    MultimodalSequenceAssembly(Box<MultimodalSequenceAssemblySpec>),
    OutputTransforms(Box<ModelOutputTransformPipeline>),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_rotary() -> RotaryPositionSpec {
        match RotaryPositionSpec::new(
            128,
            10_000.0,
            RotaryInterleave::Halved,
            4096,
            PositionScaling::None,
        ) {
            Ok(spec) => spec,
            Err(refusal) => panic!("the base rotary is well formed: {refusal}"),
        }
    }

    #[test]
    fn an_odd_rotary_dimension_has_no_last_pair() {
        assert!(
            RotaryPositionSpec::new(
                127,
                10_000.0,
                RotaryInterleave::Halved,
                4096,
                PositionScaling::None
            )
            .is_err()
        );
        assert_eq!(base_rotary().rotary_dim(), 128);
    }

    #[test]
    fn a_rotary_base_of_one_gives_every_frequency_the_same_value() {
        assert!(
            RotaryPositionSpec::new(
                128,
                1.0,
                RotaryInterleave::Halved,
                4096,
                PositionScaling::None
            )
            .is_err()
        );
        assert!(
            RotaryPositionSpec::new(
                128,
                f64::NAN,
                RotaryInterleave::Halved,
                4096,
                PositionScaling::None
            )
            .is_err()
        );
    }

    #[test]
    fn a_partial_rotary_fraction_is_a_fraction() {
        assert!(PartialRotaryFraction::new(1, 0).is_err());
        assert!(PartialRotaryFraction::new(3, 2).is_err());
        assert!(PartialRotaryFraction::new(0, 2).is_err());
        assert!(PartialRotaryFraction::new(1, 2).is_ok());
    }

    #[test]
    fn an_empty_layer_assignment_is_not_every_layer() {
        assert!(LayerAssignment::layers(BTreeSet::new()).is_err());
    }

    #[test]
    fn an_unknown_ordering_version_has_no_order() {
        assert!(
            OutputTransformOrderingVersion::new(1)
                .canonical_order()
                .is_some()
        );
        assert!(
            OutputTransformOrderingVersion::new(2)
                .canonical_order()
                .is_none()
        );
    }
}
