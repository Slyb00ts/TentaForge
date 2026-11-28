// =============================================================================
// File: refusal.rs
// Description: A refusal as data: the check class it belongs to, the rules that class cites, where
//              in the graph it was found, and what exactly was wrong. Never a `bool`, never a
//              sentence, and never a catch-all.
// Example: Refusal::at(CheckClass::ValueDominanceAndSsa, Location::Op(op), kind)
// =============================================================================

use crate::check::{CheckClass, RuleCitation};
use crate::effect::{MissingEffect, ResourceRef};
use crate::high::{CustomFamily, OutputTransformOrderingVersion, OutputTransformStageKind};
use crate::identity::{
    CommunicatorId, DialectLevel, DomainDialect, OpId, ParticipantId, RegionId, StateSlot,
    TargetDialect, TokenId, ValueId,
};
use crate::state::StateEncodingPhase;
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use tenta_core_types::{DeviceId, Unsupported};
use tenta_quant::{BackendId, ElementType, NumericError, RegisteredSemanticId, SemanticName};
use tenta_tensor::{DimSymbol, LogicalLayout, TensorError};

/// Where the defect is.
///
/// Carried beside the kind rather than inside it, so that the kinds describe defects and nothing
/// else. A caller that wants to point at the offending node reads `at`; a caller that wants to
/// classify the defect reads `kind`; neither has to unpack the other.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Location {
    /// The module as a whole.
    Module,
    Op(OpId),
    Value(ValueId),
    Region(RegionId),
    /// A registration, not a graph: the defect was found when the semantics were registered.
    Registration(Box<RegisteredSemanticId>),
    /// A specification being built, before any graph exists.
    Specification,
}

impl fmt::Display for Location {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Module => formatter.write_str("module"),
            Self::Op(op) => write!(formatter, "{op}"),
            Self::Value(value) => write!(formatter, "{value}"),
            Self::Region(region) => write!(formatter, "{region}"),
            Self::Registration(id) => write!(formatter, "registration of {id}"),
            Self::Specification => formatter.write_str("specification"),
        }
    }
}

/// Which side of an operation's signature a defect is on.
///
/// The signature constrains operands *and* results, and a refusal that did not say which would send
/// a caller to the wrong half of the node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValueRole {
    Operand,
    Result,
}

impl fmt::Display for ValueRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operand => formatter.write_str("operand"),
            Self::Result => formatter.write_str("result"),
        }
    }
}

/// Why a specification's own numbers do not describe one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SpecificationDefect {
    ZeroRotaryDimension,
    /// A rotary rotates pairs, so an odd dimension has a coordinate with no partner.
    OddRotaryDimension,
    /// A base at or below one gives every frequency the same value.
    NonPositiveRotaryBase,
    ZeroOriginalContext,
    NonPositiveScalingFactor,
    ZeroDenominator,
    PartialRotaryFractionOutOfRange,
    ZeroSectionWidth,
    EmptyAxisMapping,
    /// An empty explicit layer set means "no layers" but reads as "every layer".
    EmptyLayerAssignment,
    ZeroTopK,
    ZeroExpertGroups,
    EmptyPatchLayout,
    ZeroPatchExtent,
    /// Zero shards is a division by zero waiting for the first axis extent.
    ZeroShardCount,
    EmptyCommunicator,
    /// A limit of zero admits no graph at all, which is not a limit but a closed door.
    ZeroLimit,
    // The defects below are found by the verifier on a graph rather than by a constructor. The
    // fields they name are `pub`, so the value arrives already built and the only place that can
    // refuse it is the gate.
    /// A query or key/value head count of zero. Attention over no heads is not attention.
    ZeroAttentionHeadCount,
    /// A head dimension of zero.
    ZeroHeadDimension,
    /// Query heads that do not group evenly over the key/value heads, which leaves the grouping a
    /// kernel would have to invent.
    QueryHeadsNotGroupedOverKvHeads,
    /// A sliding window of width zero, which admits no key at all and reads as "no limit".
    ZeroAttentionWindow,
    /// A latent projection onto zero dimensions.
    ZeroLatentDimension,
    /// A recurrence carrying no state.
    ZeroRecurrentStateDimension,
    /// A recurrent matrix with a zero extent.
    ZeroRecurrentStateExtent,
    /// A convolution state whose kernel spans no tokens.
    ZeroConvolutionKernelWidth,
    /// A convolution state over no channels.
    ZeroConvolutionChannels,
    /// A relative position bias with no buckets.
    ZeroRelativePositionBuckets,
    /// A relative position bias whose maximum distance is zero, so every distance falls in one
    /// bucket and the buckets mean nothing.
    ZeroRelativePositionMaxDistance,
    /// A YaRN factor that is not a positive finite number.
    NonPositiveYarnFactor,
    /// A YaRN ramp bound that is not finite, or a ramp whose fast bound is not above its slow one.
    MalformedYarnRamp,
    /// A spatial merge of zero neighbouring patches.
    ZeroSpatialMergeFactor,
    /// A temporal axis whose stride is zero, so every frame maps onto one position.
    ZeroTemporalStride,
    /// An expert capacity factor of zero, or one with a zero denominator.
    ExpertCapacityFactorOutOfRange,
    /// A versioned reference whose declared version is not the version of the identity it names.
    /// Two places holding one number, and this is the check that makes them one.
    ReferenceVersionDisagreesWithIdentity,
}

/// Which element of an operation's semantics was missing at registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum MissingOperationElement {
    SchemaHash,
    /// A `Custom` body offered through the path that does not record which family it belongs to.
    CustomFamily,
    Signature,
    Effects,
    /// Neither a decomposition into Core IR nor a backend claiming it as a native region.
    Realization,
}

/// Why a recompute decision is not legal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RecomputeObstacle {
    /// Recomputing a draw does not reproduce the draw.
    ConsumesRng,
    /// Recomputing something that may fail turns one failure into two chances to fail.
    MayFail,
    /// Recomputing something that writes state writes it twice.
    WritesState,
}

/// Why an operation may not be declared a schedulable region.
///
/// Chapter 9.3 puts schedulable regions at the Mid level beside layouts, sharding, placement and
/// fusion. A region a scheduler may place as a whole is a region whose placement changes nothing
/// observable, and each of these makes that false.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SchedulingObstacle {
    /// Communication is a rendezvous with a peer; moving one side of it moves a deadlock.
    Communicates,
    /// A failure inside a region the scheduler may place anywhere is a failure whose ordering
    /// relative to the rest of the graph is not decided.
    MayFail,
}

/// Why lowering an indexed-sparse attention to a dense one is not legal here.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum IndexedSparseDefect {
    /// The lowering carries no plan transformation saying the index was materialized.
    NoPlanTransform,
    /// The plan transformation is there and the numeric contract on the two sides differs.
    NumericContractChanged,
}

/// Why a multi-axis rotary's sections and axis mapping do not describe one encoding.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PositionSectionDefect {
    /// An axis maps to a section nobody declared.
    UnknownSection(SemanticName),
    /// A section nothing maps onto contributes nothing and rotates part of the head dimension by
    /// an amount no axis supplies.
    UnmappedSection(SemanticName),
    /// Two sections with one name make every mapping that names it ambiguous.
    DuplicateSection(SemanticName),
}

/// Every refusal this IR and its verifier can produce.
///
/// `#[non_exhaustive]`, with no `Default` and no catch-all variant. A defect nobody has named must
/// not decode as one somebody already handles: that is what a catch-all would do, and it is how a
/// verifier quietly stops refusing what it used to refuse.
///
/// The variants carry the two sides of the comparison wherever there are two, because a refusal
/// that says only "mismatch" leaves the caller to guess which side to change.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum RefusalKind {
    // ---- graph bounds ----------------------------------------------------------------------
    OperationLimitExceeded {
        limit: usize,
        found: usize,
    },
    ValueLimitExceeded {
        limit: usize,
        found: usize,
    },
    OperandLimitExceeded {
        limit: usize,
        found: usize,
    },
    RegionDepthLimitExceeded {
        limit: usize,
        found: usize,
    },

    // ---- SSA and dominance -----------------------------------------------------------------
    /// Two operations define one value.
    DuplicateDefinition {
        value: ValueId,
    },
    /// A value nothing in the module defines.
    UndefinedValue {
        value: ValueId,
    },
    /// A value used above the operation that defines it.
    UseBeforeDefinition {
        value: ValueId,
        defined_by: OpId,
    },
    /// A value defined inside a region that does not enclose the use.
    DominanceViolation {
        value: ValueId,
        defined_in: RegionId,
        used_in: RegionId,
    },
    /// A dependency cycle, with the operations on it.
    CyclicDependency {
        cycle: Vec<OpId>,
    },
    /// Two operations carrying one identity. Every refusal that names an operation, every
    /// dependency edge and every lowering step keys on it, so a repeat is not a cosmetic defect: it
    /// makes the graph mean two things at once.
    DuplicateOperationId {
        op: OpId,
    },
    /// Two regions carrying one identity. Dominance is decided by comparing region identities, so a
    /// repeat makes a value defined in one region visible from an unrelated one.
    DuplicateRegionId {
        region: RegionId,
    },

    // ---- types, shapes and layouts ---------------------------------------------------------
    OperandCountMismatch {
        expected: usize,
        found: usize,
    },
    ResultCountMismatch {
        expected: usize,
        found: usize,
    },
    ElementTypeMismatch {
        role: ValueRole,
        index: usize,
        expected: Box<ElementType>,
        found: Box<ElementType>,
    },
    RankMismatch {
        role: ValueRole,
        index: usize,
        expected: usize,
        found: usize,
    },
    DimensionMismatch {
        operand: usize,
        axis: usize,
        expected: u64,
        found: u64,
    },
    LayoutMismatch {
        role: ValueRole,
        index: usize,
        expected: Box<LogicalLayout>,
        found: Box<LogicalLayout>,
    },
    /// A dynamic axis with no shape class. Without one there is nothing to specialize a plan
    /// against and nothing to key a plan cache by.
    DynamicDimensionWithoutShapeClass {
        symbol: DimSymbol,
    },
    /// A ragged operand with no row metadata. The row lengths *are* the shape.
    RaggedOperandWithoutMetadata {
        operand: usize,
    },
    /// The value type itself did not validate.
    MalformedValueType {
        defect: Box<TensorError>,
    },

    // ---- effects and aliasing --------------------------------------------------------------
    /// The semantics say the operation mutates state and its effect set writes none.
    UnderstatedWrite,
    /// The semantics say the operation draws randomness and its effect set does not.
    UnderstatedRng,
    /// The semantics say the operation communicates and its effect set does not.
    UnderstatedCommunication,
    /// Two writes to one resource with nothing ordering them.
    AliasingConflict {
        resource: ResourceRef,
        other: OpId,
    },
    /// A Mid-level recompute decision over an operation that cannot be recomputed.
    IllegalRecompute {
        obstacle: RecomputeObstacle,
    },
    /// A communicating operation marked fusable. Communication is a boundary.
    IllegalFusionAcrossCommunication,
    /// An operation declared a schedulable region that something inside it makes unschedulable.
    /// `op` is the operation carrying the obstacle, which is the enclosing operation itself when
    /// the obstacle is its own.
    IllegalSchedulableRegion {
        obstacle: SchedulingObstacle,
        op: OpId,
    },
    /// A scheduling decision on an operation that is not at the Mid level. Chapter 9.3 is where
    /// schedulable regions are decided; a High or target operation claiming one is a decision
    /// taken at a level that does not make it.
    SchedulingDecisionOutsideMid {
        level: DialectLevel,
    },

    // ---- sharding and collectives ----------------------------------------------------------
    ShardAxisOutOfRange {
        axis: usize,
        rank: usize,
    },
    ShardAxisNotDivisible {
        axis: usize,
        extent: u64,
        shards: u32,
    },
    ShardCountMismatch {
        operand: usize,
        expected: u32,
        found: u32,
    },
    /// A shard count declared over a dynamic axis, which cannot be checked for divisibility.
    ShardedDynamicAxis {
        axis: usize,
    },
    UnknownCommunicator {
        communicator: CommunicatorId,
    },
    CollectiveParticipantMismatch {
        declared: BTreeSet<ParticipantId>,
        membership: BTreeSet<ParticipantId>,
    },

    // ---- capabilities ----------------------------------------------------------------------
    /// The target profile did not declare a capability the operation requires. The answer carries
    /// its own reason, so a planner can decide to lower to an older version rather than give up.
    MissingCapability {
        unsupported: Box<Unsupported>,
    },

    // ---- state representation --------------------------------------------------------------
    UnknownStateSlot {
        slot: StateSlot,
    },
    /// A kernel demanding one phase over a representation in another.
    StatePhaseViolation {
        slot: StateSlot,
        required: StateEncodingPhase,
        actual: StateEncodingPhase,
    },
    /// A change of encoding with no transcode operation performing it.
    ImplicitTranscode {
        slot: StateSlot,
        from: Box<RegisteredSemanticId>,
        to: Box<RegisteredSemanticId>,
    },
    /// A transcode declaring a source the slot is not in.
    TranscodeSourceMismatch {
        slot: StateSlot,
        declared: Box<RegisteredSemanticId>,
        actual: Box<RegisteredSemanticId>,
    },
    /// A transcode inside a nested region. The verifier walks in pre-order and has no model of
    /// which region runs, so a transcode on a path that may not execute would launder every later
    /// access against a representation the slot might never be in. Refused until regions are
    /// modelled.
    TranscodeInNestedRegion {
        slot: StateSlot,
    },

    // ---- numeric contract ------------------------------------------------------------------
    LossyEdgeWithoutErrorContract,
    LossyEdgeWithoutLineage,
    /// A transcode between two different state encodings declaring itself exact. Whether the
    /// change of representation loses anything is the question invariants 6 and 58 are about, and
    /// the constructor's default answer is not an answer.
    TranscodeDeclaredExact {
        slot: StateSlot,
        from: Box<RegisteredSemanticId>,
        to: Box<RegisteredSemanticId>,
    },

    // ---- asynchronous dependencies ---------------------------------------------------------
    /// A value produced asynchronously consumed by an operation that awaits nothing.
    MissingDependencyToken {
        producer: OpId,
        value: ValueId,
    },
    UnknownDependencyToken {
        token: TokenId,
    },
    DuplicateCompletionToken {
        token: TokenId,
    },
    /// A completion no region output can reach: the region can finish while the operation is still
    /// running.
    UnreachableCompletion {
        token: TokenId,
    },

    // ---- registered semantics --------------------------------------------------------------
    /// A `Custom` identity the registry does not hold.
    UnregisteredCustom {
        family: CustomFamily,
        id: Box<RegisteredSemanticId>,
    },
    /// A `Custom` identity registered at another version. Versions do not substitute.
    CustomVersionMismatch {
        family: CustomFamily,
        id: Box<RegisteredSemanticId>,
    },
    /// A `Custom` identity registered as one kind of semantics and used as another — a position
    /// encoding used as an attention memory, say. The registration decides the family; the use site
    /// does not get a vote.
    CustomFamilyMismatch {
        id: Box<RegisteredSemanticId>,
        expected: CustomFamily,
        registered: CustomFamily,
    },
    /// A registry identity named inside one of chapter 9.1's typed specifications that the registry
    /// does not hold. A routing function nobody registered is not a routing function.
    UnregisteredSemanticReference {
        id: Box<RegisteredSemanticId>,
    },
    /// An operation whose semantics were never registered.
    UnregisteredOperation {
        id: Box<RegisteredSemanticId>,
    },
    /// A registration missing an element the architecture requires of one.
    IncompleteOperationSemantics {
        missing: MissingOperationElement,
    },
    /// The same identity registered twice over different bodies. A conflict, not an update: there
    /// is no in-place replacement, which is what makes a reference to an entry mean the same thing
    /// tomorrow.
    ConflictingOperationSemantics,
    /// The numeric registry refused the registration, carrying its answer rather than flattening
    /// it into a sentence.
    RejectedByNumericRegistry {
        defect: Box<NumericError>,
    },

    // ---- dialect legality ------------------------------------------------------------------
    OperationNotInDialect {
        expected: DialectLevel,
        found: DialectLevel,
    },
    OperationNotInDomain {
        expected: DomainDialect,
        found: DomainDialect,
    },
    OperationNotInTargetFamily {
        expected: TargetDialect,
        found: TargetDialect,
    },
    /// A high-level operation with neither a decomposition into Core IR nor a native region on the
    /// backend being compiled for.
    NoRealizationForTarget {
        backend: BackendId,
    },
    IndexedSparseLoweredToDense {
        defect: IndexedSparseDefect,
    },
    LinearRecurrentWithoutChunkEquivalence,
    MoERoutingWithoutTieBreak,
    MoERoutingWithoutOverflowPolicy,
    OutputPipelineWithoutOrderingVersion,
    UnknownOutputOrderingVersion {
        version: OutputTransformOrderingVersion,
    },
    OutputPipelineOrderMismatch {
        expected: Vec<OutputTransformStageKind>,
        found: Vec<OutputTransformStageKind>,
    },
    MultimodalPlaceholderMismatch {
        modalities: usize,
        placeholders: usize,
    },
    MultimodalPlaceholderUnknownModality {
        modality: SemanticName,
    },
    CrossAttentionEncoderStateUnversioned,
    /// Cached cross-attention projections are a write to state, and the effect set has to say so.
    CrossAttentionCacheWithoutStateWrite,
    PositionSectionMismatch {
        defect: PositionSectionDefect,
    },
    /// A placement hint naming a device the target profile is not for.
    PlacementOutsideTargetProfile {
        expected: DeviceId,
        found: DeviceId,
    },
    /// A specification whose own numbers do not describe one.
    MalformedSpecification {
        defect: SpecificationDefect,
    },

    // ---- semantic preservation -------------------------------------------------------------
    /// The result of a lowering does not carry an effect its source declared.
    LoweringDroppedEffect {
        source: OpId,
        missing: MissingEffect,
    },
    /// The result of a lowering carries an effect its source did not declare. The other half of
    /// "each pass preserves the declared semantics": a pass that gains a state write, a draw of
    /// randomness, a communication or a way to fail has changed what the graph does just as surely
    /// as one that lost one.
    LoweringAddedEffect {
        source: OpId,
        added: MissingEffect,
    },
    /// A source operation no witness accounts for. Silence about an operation is not evidence that
    /// it was preserved.
    LoweringWitnessIncomplete {
        source: OpId,
    },
    /// A witness naming an operation that is not in the module it claims to be about.
    LoweringWitnessUnknownOp {
        op: OpId,
    },
    /// Two steps of one witness claiming the same source operation. Which one applies would be
    /// decided by whoever read the list first.
    DuplicateLoweringStep {
        source: OpId,
    },
    /// A verified module handed to a backend it was not verified for. The capability check and the
    /// realization check are both answers about one profile, so the answer does not travel.
    VerifiedForAnotherBackend {
        verified_for: BackendId,
        requested: BackendId,
    },
}

/// One refusal: the class it belongs to, where it is, and what is wrong.
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    class: CheckClass,
    at: Location,
    kind: RefusalKind,
}

impl Refusal {
    #[must_use]
    pub const fn at(class: CheckClass, at: Location, kind: RefusalKind) -> Self {
        Self { class, at, kind }
    }

    /// A specification that does not describe anything, refused where it was built.
    #[must_use]
    pub const fn malformed_specification(defect: SpecificationDefect) -> Self {
        Self {
            class: CheckClass::DialectLegality,
            at: Location::Specification,
            kind: RefusalKind::MalformedSpecification { defect },
        }
    }

    #[must_use]
    pub const fn class(&self) -> CheckClass {
        self.class
    }

    #[must_use]
    pub const fn at_location(&self) -> &Location {
        &self.at
    }

    #[must_use]
    pub const fn kind(&self) -> &RefusalKind {
        &self.kind
    }

    /// The rules this refusal cites, taken from its class rather than repeated on the refusal.
    #[must_use]
    pub const fn rules(&self) -> &'static [RuleCitation] {
        self.class.rules()
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "[{}] at {}: {:?}",
            self.class, self.at, self.kind
        )
    }
}

/// Every refusal one verification produced, never empty.
///
/// A verifier that stopped at the first defect would make fixing a graph a sequence of runs, and
/// each run would only ever show one problem. There is no constructor that makes an empty set:
/// "no refusals" is `Ok`, and this type is what the `Err` side carries.
#[derive(Clone, Debug, PartialEq)]
pub struct RefusalSet {
    refusals: Vec<Refusal>,
}

impl RefusalSet {
    /// Builds a set from a non-empty list, or `None` if the list is empty.
    #[must_use]
    pub fn new(refusals: Vec<Refusal>) -> Option<Self> {
        if refusals.is_empty() {
            None
        } else {
            Some(Self { refusals })
        }
    }

    /// A set holding one refusal.
    #[must_use]
    pub fn one(refusal: Refusal) -> Self {
        Self {
            refusals: vec![refusal],
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[Refusal] {
        &self.refusals
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.refusals.len()
    }

    /// Always false. The type cannot hold an empty set, and the method exists because clippy asks
    /// for it beside `len`; it is a constant, and a test pins that.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    pub fn iter(&self) -> impl Iterator<Item = &Refusal> {
        self.refusals.iter()
    }

    /// The classes represented in this set, deduplicated and ordered.
    #[must_use]
    pub fn classes(&self) -> BTreeSet<CheckClass> {
        self.refusals.iter().map(Refusal::class).collect()
    }

    /// Whether some refusal matches a class and kind exactly.
    #[must_use]
    pub fn contains(&self, class: CheckClass, kind: &RefusalKind) -> bool {
        self.refusals
            .iter()
            .any(|refusal| refusal.class == class && refusal.kind == *kind)
    }
}

impl fmt::Display for RefusalSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} refusal(s):", self.refusals.len())?;
        for refusal in &self.refusals {
            write!(formatter, "\n  {refusal}")?;
        }
        Ok(())
    }
}

impl Error for RefusalSet {}

impl Error for Refusal {}

/// A verification result: the value on success, every refusal on failure.
pub type Verdict<T> = Result<T, RefusalSet>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_refusal_set_cannot_be_built() {
        assert!(RefusalSet::new(Vec::new()).is_none());
        let set = RefusalSet::one(Refusal::malformed_specification(
            SpecificationDefect::ZeroTopK,
        ));
        assert_eq!(set.len(), 1);
        assert!(!set.is_empty());
    }

    #[test]
    fn a_refusal_cites_the_rules_of_its_class() {
        let refusal = Refusal::at(
            CheckClass::StateRepresentation,
            Location::Op(OpId::new(1)),
            RefusalKind::UnderstatedWrite,
        );
        assert!(refusal.rules().contains(&RuleCitation::Invariant(57)));
    }
}
