// =============================================================================
// File: contract.rs
// Description: The numeric contract of an operator or kernel as data, the three execution modes,
//              and the fingerprint determinism is scoped by.
// Example: let fingerprint = ExecutionFingerprint::new(backend, kernel, topology, &types, &c)?;
// =============================================================================

use crate::canonical::{CanonicalWriter, schema};
use crate::descriptor::{RoundingMode, SaturationMode};
use crate::element::{ElementType, encode_element};
use crate::error::{ContractDefect, NumericError, NumericResult};
use crate::quant_spec::AccumulatorType;
use crate::registry::SemanticName;
use std::fmt;
use tenta_core_types::ContentHash;

/// What an operator does with a `NaN` it is handed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NanBehaviour {
    /// The payload survives the operation.
    Propagate,
    /// A `NaN` comes out, but not necessarily the same one.
    PropagateQuiet,
    /// The operation refuses. A comparison that must not let a `NaN` through an inverted operator
    /// says so here instead of hoping.
    Refuse,
}

/// What an operator does with an infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InfinityBehaviour {
    Propagate,
    SaturateToFinite,
    Refuse,
}

/// What an operator does with a subnormal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubnormalBehaviour {
    Preserve,
    FlushToZero,
    Refuse,
}

/// How much freedom a kernel has to reassociate a reduction.
///
/// This is the clause that decides whether two runs can differ in their last bits, so it is a
/// declaration rather than an implementation detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReductionOrderPolicy {
    /// One fixed order. Changing it changes the answer and is a change of the model's output.
    Forbidden,
    /// A fixed-arity tree, so the order depends on the arity and nothing else.
    FixedTree { arity: u32 },
    /// Whatever the hardware finds fastest, including an order that varies between runs.
    Unconstrained,
}

/// What `fast math` is allowed to assume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FastMathAllowances {
    pub reassociate: bool,
    pub reciprocal: bool,
    pub flush_subnormals: bool,
    pub assume_no_nan: bool,
}

/// Whether `fast math` is on, and what exactly it is allowed to do.
///
/// A boolean would not be a contract. Each allowance is checked against the clause it could
/// contradict, so a kernel cannot promise to propagate `NaN` and also assume there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FastMathPolicy {
    Disabled,
    Enabled(FastMathAllowances),
}

/// The error an operator is allowed to have against its reference.
///
/// Deliberately not `PartialOrd`: an ordering derived from the variant order would say `Exact` is
/// less than every bound and say nothing about which of two bounds is tighter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ErrorTolerance {
    /// Bit-identical to the reference.
    Exact,
    /// At least one of the three bounds must be present, and every present bound must be a
    /// non-negative number. A threshold that is not a number would make every comparison against
    /// it pass through an inverted operator, which is the defect `ADR-0002` names.
    Bounded {
        absolute: Option<f64>,
        relative: Option<f64>,
        ulp: Option<u32>,
    },
}

/// Which stream a kernel draws from.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RngStreamId {
    name: SemanticName,
}

impl RngStreamId {
    #[must_use]
    pub const fn new(name: SemanticName) -> Self {
        Self { name }
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }
}

/// What a replay of the same step does to the stream position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RngResumePolicy {
    /// The step replays from the offset its commit recorded, so a retry reproduces the draw.
    ReplayFromCommittedOffset,
    /// The step draws afresh, so a retry is a different sample and the operator is not replayable.
    FreshDraw,
}

/// Whether and how the operator consumes randomness.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RngSemantics {
    Unused,
    Consumed {
        stream: RngStreamId,
        draws_per_element: u32,
        resume: RngResumePolicy,
    },
}

impl RngSemantics {
    /// Whether running the same step twice draws different numbers.
    ///
    /// This is what makes randomness incompatible with a mode that promises the same answer twice,
    /// and it is a property of the resume policy rather than of consuming a stream at all.
    #[must_use]
    pub const fn resamples_on_replay(&self) -> bool {
        matches!(
            self,
            Self::Consumed {
                resume: RngResumePolicy::FreshDraw,
                ..
            }
        )
    }
}

/// Drops the sign of a zero threshold.
fn normalize_zero(bound: f64) -> f64 {
    if bound == 0.0 { 0.0 } else { bound }
}

/// The three execution modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutionMode {
    /// Maximum performance within the contract.
    Fast,
    /// Repeatable for a given execution fingerprint.
    Deterministic,
    /// Unambiguous comparison semantics.
    Reference,
}

/// The identity of a shape class.
///
/// It lives here, underneath the tensor crate, rather than beside the `ShapeClass` it names. The
/// execution fingerprint has to record which class a request was pinned to, and a fingerprint that
/// recorded a bare string would let two layers spell one class two ways. There is one identity
/// type, the tensor crate re-exports this one, and a `ShapeClass` and a `BatchingStrategy` cannot
/// disagree about what a class is called.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeClassId {
    name: SemanticName,
}

impl ShapeClassId {
    /// Builds a class identity, refusing a name outside the canonical charset.
    pub fn new(text: &str) -> NumericResult<Self> {
        Ok(Self {
            name: SemanticName::new(text)?,
        })
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.name.as_str()
    }
}

impl fmt::Display for ShapeClassId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name.as_str())
    }
}

/// How determinism survives continuous batching when the kernel itself cannot provide it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchingStrategy {
    /// The region is not batched across requests at all.
    CrossRequestBatchingExcluded,
    /// The request is pinned to one batch class for the life of the region. The identity is the
    /// same type a `ShapeClass` carries, so a fingerprint cannot name a class in a second spelling.
    PinnedBatchClass(ShapeClassId),
}

impl BatchingStrategy {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::CrossRequestBatchingExcluded => {
                writer.tag(1);
            }
            Self::PinnedBatchClass(class) => {
                writer.tag(2).text(class.as_str());
            }
        }
    }
}

/// The determinism a kernel declares, together with what makes the declaration true.
///
/// Declaring `Deterministic` is not a property of the mode; it is a claim about the kernel. Either
/// the kernel's reduction order and split do not depend on the composition of the batch, or the
/// region takes one of the two strategies that make the dependence impossible. A declaration with
/// neither is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterminismDeclaration {
    pub mode: ExecutionMode,
    pub batch_invariant_kernel: bool,
    pub batching_strategy: Option<BatchingStrategy>,
}

/// A numeric contract as an operator, a kernel manifest or a plugin declares it.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericContractDraft {
    pub rounding: RoundingMode,
    pub saturation: SaturationMode,
    pub nan: NanBehaviour,
    pub infinity: InfinityBehaviour,
    pub subnormal: SubnormalBehaviour,
    pub accumulator: AccumulatorType,
    pub reduction_order: ReductionOrderPolicy,
    pub fast_math: FastMathPolicy,
    pub tolerance: ErrorTolerance,
    pub determinism: DeterminismDeclaration,
    pub rng: RngSemantics,
}

/// The numeric contract of one operator or kernel.
///
/// Eleven clauses, all of them data. A kernel card does not write "we round to nearest and
/// accumulate in `f32`" in a comment; it writes a value of this type, and the verifier that admits
/// the kernel reads it. The clauses are also checked against each other, because several pairs of
/// them can be individually reasonable and jointly impossible.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericContract {
    rounding: RoundingMode,
    saturation: SaturationMode,
    nan: NanBehaviour,
    infinity: InfinityBehaviour,
    subnormal: SubnormalBehaviour,
    accumulator: AccumulatorType,
    reduction_order: ReductionOrderPolicy,
    fast_math: FastMathPolicy,
    tolerance: ErrorTolerance,
    determinism: DeterminismDeclaration,
    rng: RngSemantics,
}

impl NumericContract {
    /// Checks a declared contract for the contradictions a single clause cannot show.
    pub fn validate(draft: NumericContractDraft) -> NumericResult<Self> {
        let defect = |defect: ContractDefect| NumericError::InconsistentNumericContract { defect };

        if draft.rounding.consumes_rng() && draft.rng == RngSemantics::Unused {
            return Err(defect(ContractDefect::StochasticRoundingWithoutRng));
        }
        if let FastMathPolicy::Enabled(allowances) = draft.fast_math {
            if allowances.assume_no_nan && draft.nan != NanBehaviour::Refuse {
                return Err(defect(ContractDefect::FastMathContradictsNanBehaviour));
            }
            if allowances.flush_subnormals && draft.subnormal == SubnormalBehaviour::Preserve {
                return Err(defect(
                    ContractDefect::FastMathContradictsSubnormalBehaviour,
                ));
            }
            if allowances.reassociate && draft.reduction_order == ReductionOrderPolicy::Forbidden {
                return Err(defect(ContractDefect::FastMathContradictsReductionOrder));
            }
        }
        let tolerance = match draft.tolerance {
            ErrorTolerance::Exact => ErrorTolerance::Exact,
            ErrorTolerance::Bounded {
                absolute,
                relative,
                ulp,
            } => {
                if absolute.is_none() && relative.is_none() && ulp.is_none() {
                    return Err(defect(ContractDefect::EmptyTolerance));
                }
                for bound in [absolute, relative].into_iter().flatten() {
                    if !bound.is_finite() || bound < 0.0 {
                        return Err(defect(ContractDefect::NonNumericTolerance));
                    }
                }
                // Negative zero is a threshold of zero that hashes differently, so two contracts
                // would compare equal and fingerprint apart: a deduplication and a fingerprint
                // disagreeing about one object. The sign is dropped here, once, on the way in.
                ErrorTolerance::Bounded {
                    absolute: absolute.map(normalize_zero),
                    relative: relative.map(normalize_zero),
                    ulp,
                }
            }
        };
        match draft.determinism.mode {
            ExecutionMode::Deterministic => {
                if !draft.determinism.batch_invariant_kernel
                    && draft.determinism.batching_strategy.is_none()
                {
                    return Err(defect(ContractDefect::DeterministicWithoutBatchInvariance));
                }
                if draft.reduction_order == ReductionOrderPolicy::Unconstrained {
                    return Err(defect(
                        ContractDefect::DeterministicWithUnconstrainedReduction,
                    ));
                }
                // A step that draws a fresh sample every time it runs is not repeatable, whatever
                // its reduction order does. Determinism is a claim about the answer, and a replay
                // that resamples produces another one.
                if draft.rng.resamples_on_replay() {
                    return Err(defect(ContractDefect::DeterministicWithFreshRngDraw));
                }
            }
            ExecutionMode::Reference => {
                // Reference semantics are the yardstick everything else is measured against, so
                // they may not contain a degree of freedom — and randomness is one, whether it
                // arrives through the rounding mode or through a stream that does not replay.
                if draft.fast_math != FastMathPolicy::Disabled
                    || draft.reduction_order != ReductionOrderPolicy::Forbidden
                    || draft.rounding.consumes_rng()
                    || draft.rng.resamples_on_replay()
                {
                    return Err(defect(ContractDefect::ReferenceModeIsAmbiguous));
                }
            }
            ExecutionMode::Fast => {}
        }
        Ok(Self {
            rounding: draft.rounding,
            saturation: draft.saturation,
            nan: draft.nan,
            infinity: draft.infinity,
            subnormal: draft.subnormal,
            accumulator: draft.accumulator,
            reduction_order: draft.reduction_order,
            fast_math: draft.fast_math,
            tolerance,
            determinism: draft.determinism,
            rng: draft.rng,
        })
    }

    #[must_use]
    pub const fn rounding(&self) -> RoundingMode {
        self.rounding
    }

    #[must_use]
    pub const fn saturation(&self) -> SaturationMode {
        self.saturation
    }

    #[must_use]
    pub const fn nan(&self) -> NanBehaviour {
        self.nan
    }

    #[must_use]
    pub const fn infinity(&self) -> InfinityBehaviour {
        self.infinity
    }

    #[must_use]
    pub const fn subnormal(&self) -> SubnormalBehaviour {
        self.subnormal
    }

    #[must_use]
    pub const fn accumulator(&self) -> &AccumulatorType {
        &self.accumulator
    }

    #[must_use]
    pub const fn reduction_order(&self) -> ReductionOrderPolicy {
        self.reduction_order
    }

    #[must_use]
    pub const fn fast_math(&self) -> FastMathPolicy {
        self.fast_math
    }

    #[must_use]
    pub const fn tolerance(&self) -> ErrorTolerance {
        self.tolerance
    }

    #[must_use]
    pub const fn determinism(&self) -> &DeterminismDeclaration {
        &self.determinism
    }

    #[must_use]
    pub const fn rng(&self) -> &RngSemantics {
        &self.rng
    }

    /// The canonical hash of every clause.
    ///
    /// Changing any one of them changes this, which is what puts the numeric configuration into
    /// the execution fingerprint rather than leaving it as an assumption.
    pub fn body_hash(&self) -> NumericResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.rounding.encode(&mut writer);
        self.saturation.encode(&mut writer);
        writer.tag(match self.nan {
            NanBehaviour::Propagate => 1,
            NanBehaviour::PropagateQuiet => 2,
            NanBehaviour::Refuse => 3,
        });
        writer.tag(match self.infinity {
            InfinityBehaviour::Propagate => 1,
            InfinityBehaviour::SaturateToFinite => 2,
            InfinityBehaviour::Refuse => 3,
        });
        writer.tag(match self.subnormal {
            SubnormalBehaviour::Preserve => 1,
            SubnormalBehaviour::FlushToZero => 2,
            SubnormalBehaviour::Refuse => 3,
        });
        self.accumulator.id().encode(&mut writer);
        match self.reduction_order {
            ReductionOrderPolicy::Forbidden => {
                writer.tag(1);
            }
            ReductionOrderPolicy::FixedTree { arity } => {
                writer.tag(2).u32(arity);
            }
            ReductionOrderPolicy::Unconstrained => {
                writer.tag(3);
            }
        }
        match self.fast_math {
            FastMathPolicy::Disabled => {
                writer.tag(1);
            }
            FastMathPolicy::Enabled(allowances) => {
                writer
                    .tag(2)
                    .bool(allowances.reassociate)
                    .bool(allowances.reciprocal)
                    .bool(allowances.flush_subnormals)
                    .bool(allowances.assume_no_nan);
            }
        }
        match self.tolerance {
            ErrorTolerance::Exact => {
                writer.tag(1);
            }
            ErrorTolerance::Bounded {
                absolute,
                relative,
                ulp,
            } => {
                writer.tag(2);
                for bound in [absolute, relative] {
                    match bound {
                        Some(value) => {
                            writer.tag(1).f64(value);
                        }
                        None => {
                            writer.tag(0);
                        }
                    }
                }
                match ulp {
                    Some(value) => {
                        writer.tag(1).u32(value);
                    }
                    None => {
                        writer.tag(0);
                    }
                }
            }
        }
        writer.tag(match self.determinism.mode {
            ExecutionMode::Fast => 1,
            ExecutionMode::Deterministic => 2,
            ExecutionMode::Reference => 3,
        });
        writer.bool(self.determinism.batch_invariant_kernel);
        match &self.determinism.batching_strategy {
            Some(strategy) => {
                writer.tag(1);
                strategy.encode(&mut writer);
            }
            None => {
                writer.tag(0);
            }
        }
        match &self.rng {
            RngSemantics::Unused => {
                writer.tag(1);
            }
            RngSemantics::Consumed {
                stream,
                draws_per_element,
                resume,
            } => {
                writer
                    .tag(2)
                    .text(stream.name().as_str())
                    .u32(*draws_per_element);
                writer.tag(match resume {
                    RngResumePolicy::ReplayFromCommittedOffset => 1,
                    RngResumePolicy::FreshDraw => 2,
                });
            }
        }
        Ok(writer.hash(schema("numeric-contract", 1)?))
    }
}

/// The backend a fingerprint belongs to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendId {
    text: String,
}

impl BackendId {
    pub fn new(text: &str) -> NumericResult<Self> {
        let legal = !text.is_empty()
            && text
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if legal {
            Ok(Self {
                text: text.to_owned(),
            })
        } else {
            Err(NumericError::MalformedBackendId)
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}

/// Which kernel, at which version.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KernelVersion {
    name: SemanticName,
    version: u32,
}

impl KernelVersion {
    #[must_use]
    pub const fn new(name: SemanticName, version: u32) -> Self {
        Self { name, version }
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

/// The parallel decomposition a launch uses.
///
/// It is in the fingerprint because it is what decides the order of a reduction: a different split
/// is a different sum of the same numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParallelTopology {
    partitions: u32,
    reduction_split: u32,
    vector_width: u32,
}

impl ParallelTopology {
    /// Builds a topology, refusing a zero in any position: a launch with no partitions, no
    /// reduction split or no lanes did not happen.
    pub fn new(partitions: u32, reduction_split: u32, vector_width: u32) -> NumericResult<Self> {
        if partitions == 0 || reduction_split == 0 || vector_width == 0 {
            return Err(NumericError::MalformedParallelTopology);
        }
        Ok(Self {
            partitions,
            reduction_split,
            vector_width,
        })
    }

    #[must_use]
    pub const fn partitions(self) -> u32 {
        self.partitions
    }

    #[must_use]
    pub const fn reduction_split(self) -> u32 {
        self.reduction_split
    }

    #[must_use]
    pub const fn vector_width(self) -> u32 {
        self.vector_width
    }
}

/// The scope a determinism claim is true within.
///
/// Determinism is never "the same bits anywhere". It is the same bits for the same backend, kernel
/// version, parallel topology, **operand types**, numeric configuration, mode and — when the kernel
/// is not itself batch-invariant — the strategy that stands in for batch invariance. All of that is
/// here, and the identity hash covers all of it.
///
/// The operand types are in the list the architecture gives for a reason: the numeric contract
/// names the accumulator and nothing else, so a fingerprint without them would give one identity to
/// a run over FP16 inputs and to a run over BF16 inputs of the same kernel version, and a
/// determinism claim scoped by that identity would span two runs that cannot produce the same bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionFingerprint {
    backend: BackendId,
    kernel: KernelVersion,
    topology: ParallelTopology,
    operands: Vec<ElementType>,
    mode: ExecutionMode,
    batching_strategy: Option<BatchingStrategy>,
    numeric: ContentHash,
}

impl ExecutionFingerprint {
    /// Builds a fingerprint over the operand element types the launch actually reads and writes, in
    /// the order the kernel declares them.
    ///
    /// An empty operand list is refused rather than hashed as "no types": a kernel with no operands
    /// does not exist, so an empty list means the caller did not declare them, which is exactly the
    /// hole this field closes.
    pub fn new(
        backend: BackendId,
        kernel: KernelVersion,
        topology: ParallelTopology,
        operands: &[ElementType],
        contract: &NumericContract,
    ) -> NumericResult<Self> {
        if operands.is_empty() {
            return Err(NumericError::OperandTypesNotDeclared);
        }
        Ok(Self {
            backend,
            kernel,
            topology,
            operands: operands.to_vec(),
            mode: contract.determinism().mode,
            batching_strategy: contract.determinism().batching_strategy.clone(),
            numeric: contract.body_hash()?,
        })
    }

    /// The operand element types this claim is scoped to, in declaration order.
    #[must_use]
    pub fn operands(&self) -> &[ElementType] {
        &self.operands
    }

    /// The single hash two runs compare to decide whether determinism was even claimed between
    /// them.
    pub fn identity(&self) -> NumericResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text(self.backend.as_str());
        writer
            .text(self.kernel.name().as_str())
            .u32(self.kernel.version());
        writer
            .u32(self.topology.partitions())
            .u32(self.topology.reduction_split())
            .u32(self.topology.vector_width());
        writer.u64(self.operands.len() as u64);
        for operand in &self.operands {
            encode_element(operand, &mut writer);
        }
        writer.tag(match self.mode {
            ExecutionMode::Fast => 1,
            ExecutionMode::Deterministic => 2,
            ExecutionMode::Reference => 3,
        });
        match &self.batching_strategy {
            Some(strategy) => {
                writer.tag(1);
                strategy.encode(&mut writer);
            }
            None => {
                writer.tag(0);
            }
        }
        writer.digest(&self.numeric);
        Ok(writer.hash(schema("execution-fingerprint", 1)?))
    }
}

/// A declared contract is not a checked one, and the difference is in the type.
///
/// `NumericContract::validate` is the only way from one to the other. There is no `From`, no
/// `Into` and no public constructor, so a contract whose clauses were never checked against each
/// other cannot reach a planner by assignment.
///
/// ```compile_fail
/// use tenta_quant::{NumericContract, NumericContractDraft};
///
/// fn admits(_contract: NumericContract) {}
///
/// # fn main() {
/// let draft: NumericContractDraft = unimplemented!();
/// admits(draft);
/// # }
/// ```
pub mod a_declared_contract_is_not_a_checked_one {}

