// =============================================================================
// File: ops.rs
// Description: What a collective is, what it carries, and the receipt it hands back. An unknown
//              code is a refusal; a root nobody declared is a refusal; a missing member is a
//              refusal.
// Example: CollectiveOp::all_reduce(&communicator, ReductionOperator::Sum, contributions)?
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::rank::RankId;
use std::collections::BTreeMap;
use tenta_core_types::ContentHash;
use tenta_transport::frame::TransferIdentity;
use tenta_transport::plane::ControlEpoch;

/// The collective operations `TF-P02-026` is asked for, and no others.
///
/// Closed and `from_code`-only from the wire. Chapter 28.2 gives `CollectiveRuntime` one `execute`
/// taking a `CollectiveOp`; the set of ops is therefore the whole vocabulary, and a code nobody has
/// implemented must not decode as the neighbour that happens to be next.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CollectiveKind {
    /// Every rank ends holding the reduction of every rank's buffer.
    AllReduce,
    /// Every rank ends holding its own contiguous slice of the reduction.
    ReduceScatter,
    /// Every rank ends holding every rank's buffer, concatenated in rank order.
    AllGather,
    /// Rank `i` ends holding, in slot `j`, the block rank `j` had addressed to `i`.
    AllToAll,
    /// Every rank ends holding the root's buffer.
    Broadcast,
    /// The expert-parallel exchange that sends each token's activation to the rank holding its
    /// expert. An all-to-all of token blocks, named separately because its operand is a routing
    /// decision and its cost model is the expert placement, not the shape.
    ExpertDispatch,
    /// The return leg: each expert's output goes back to the rank the token came from.
    ExpertCombine,
}

impl CollectiveKind {
    pub const ALL: [Self; 7] = [
        Self::AllReduce,
        Self::ReduceScatter,
        Self::AllGather,
        Self::AllToAll,
        Self::Broadcast,
        Self::ExpertDispatch,
        Self::ExpertCombine,
    ];

    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::AllReduce => 1,
            Self::ReduceScatter => 2,
            Self::AllGather => 3,
            Self::AllToAll => 4,
            Self::Broadcast => 5,
            Self::ExpertDispatch => 6,
            Self::ExpertCombine => 7,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AllReduce => "all-reduce",
            Self::ReduceScatter => "reduce-scatter",
            Self::AllGather => "all-gather",
            Self::AllToAll => "all-to-all",
            Self::Broadcast => "broadcast",
            Self::ExpertDispatch => "expert-dispatch",
            Self::ExpertCombine => "expert-combine",
        }
    }

    /// Reads a kind from its wire code, refusing anything else.
    pub fn from_code(code: u16) -> CollectiveResult<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.code() == code)
            .ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::UnknownCollectiveOpCode { code })
            })
    }

    /// Whether this operation sums, and therefore has an order of summation to fix.
    #[must_use]
    pub const fn reduces(self) -> bool {
        matches!(self, Self::AllReduce | Self::ReduceScatter)
    }

    /// Whether this operation has a root.
    #[must_use]
    pub const fn is_rooted(self) -> bool {
        matches!(self, Self::Broadcast)
    }

    /// Whether the operation's element count has to divide by the member count.
    #[must_use]
    pub const fn needs_whole_blocks(self) -> bool {
        matches!(
            self,
            Self::ReduceScatter | Self::AllToAll | Self::ExpertDispatch | Self::ExpertCombine
        )
    }
}

/// The operator a collective reduction applies elementwise across ranks.
///
/// **Not `ReductionKind`.** `tenta_telemetry::ReductionKind` already holds that name for a
/// different concept — `MeanOfTrials` and `BestOfTrials`, how a set of benchmark trials is
/// collapsed into one statistic. This one is how two tensors are combined. Two different things do
/// not share a name, so this one was renamed rather than allowlisted.
///
/// `Sum` is the one whose order matters, and it is the reason this crate exists. `Max` and `Min`
/// are associative *and* commutative on a finite input and so are order-independent — but they are
/// still executed in the schedule's order, because a reduction whose order depends on which
/// operator it is would be two code paths, and one of them would drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReductionOperator {
    Sum,
    Max,
    Min,
}

impl ReductionOperator {
    pub const ALL: [Self; 3] = [Self::Sum, Self::Max, Self::Min];

    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::Sum => 1,
            Self::Max => 2,
            Self::Min => 3,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Max => "max",
            Self::Min => "min",
        }
    }

    pub fn from_code(code: u16) -> CollectiveResult<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.code() == code)
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::UnknownReductionCode { code }))
    }
}

/// The element type a collective moves.
///
/// Part of the schedule's identity because `ADR-0002` is about bits: the same order of summation in
/// `f32` and in `f64` is not the same answer, so the two must not share a schedule hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ElementKind {
    F32,
    F64,
}

impl ElementKind {
    pub const ALL: [Self; 2] = [Self::F32, Self::F64];

    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::F32 => 1,
            Self::F64 => 2,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// The width of one element, in bytes.
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    pub fn from_code(code: u16) -> CollectiveResult<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.code() == code)
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::UnknownElementCode { code }))
    }
}

/// One rank's buffer.
///
/// The element type is on the value, not only on the operation, so an operation that declares
/// `F32` and is handed `F64` is a refusal rather than a reinterpretation.
#[derive(Clone, Debug, PartialEq)]
pub enum CollectiveBuffer {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl CollectiveBuffer {
    #[must_use]
    pub const fn kind(&self) -> ElementKind {
        match self {
            Self::F32(_) => ElementKind::F32,
            Self::F64(_) => ElementKind::F64,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `f32` view, or a refusal. Never a lossy conversion.
    pub fn as_f32(&self) -> CollectiveResult<&[f32]> {
        match self {
            Self::F32(values) => Ok(values),
            Self::F64(_) => Err(CollectiveError::new(
                CollectiveErrorKind::BufferKindMismatch {
                    expected: "f32",
                    found: "f64",
                },
            )),
        }
    }

    /// The `f64` view, or a refusal.
    pub fn as_f64(&self) -> CollectiveResult<&[f64]> {
        match self {
            Self::F64(values) => Ok(values),
            Self::F32(_) => Err(CollectiveError::new(
                CollectiveErrorKind::BufferKindMismatch {
                    expected: "f64",
                    found: "f32",
                },
            )),
        }
    }
}

/// What every rank brought.
///
/// A map keyed by rank, so "rank two brought nothing" is a missing key rather than a short vector
/// that reduces to a smaller sum and looks like an answer.
#[derive(Clone, Debug, PartialEq)]
pub struct ContributionSet {
    buffers: BTreeMap<RankId, CollectiveBuffer>,
}

impl ContributionSet {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffers: BTreeMap::new(),
        }
    }

    /// Records one rank's buffer, refusing a second buffer for one rank.
    ///
    /// **The check happens before the mutation, and that ordering is the contract.** Until
    /// 2026-08-24 this was `self.buffers.insert(..).is_some()`, which installs the new value
    /// before it returns the old one: the refusal was raised *after* the replacement had already
    /// landed, and `get`/`buffers` are public, so the second operand survived where
    /// `crate::execute` could not see it — that function checks only that every member rank has a
    /// key of the right length, which an overwritten set satisfies. A caller reading
    /// `UnexpectedContribution` as "duplicate, already have it" then reduced the wrong bytes.
    pub fn insert(&mut self, rank: RankId, buffer: CollectiveBuffer) -> CollectiveResult<()> {
        if self.buffers.contains_key(&rank) {
            return Err(CollectiveError::new(
                CollectiveErrorKind::UnexpectedContribution { rank: rank.get() },
            ));
        }
        self.buffers.insert(rank, buffer);
        Ok(())
    }

    #[must_use]
    pub fn get(&self, rank: RankId) -> Option<&CollectiveBuffer> {
        self.buffers.get(&rank)
    }

    #[must_use]
    pub const fn buffers(&self) -> &BTreeMap<RankId, CollectiveBuffer> {
        &self.buffers
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }
}

impl Default for ContributionSet {
    fn default() -> Self {
        Self::new()
    }
}

/// The shape half of a collective's identity: how many elements, of what type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CollectiveShape {
    elements: u64,
    element_kind: ElementKind,
}

impl CollectiveShape {
    /// Builds a shape, refusing a zero element count.
    ///
    /// Zero is refused rather than treated as a no-op collective: a rank that reduces nothing and
    /// a rank that was never asked to reduce look identical afterwards, and the difference is
    /// exactly what a hung job needs to be told apart.
    pub fn new(elements: u64, element_kind: ElementKind) -> CollectiveResult<Self> {
        if elements == 0 {
            return Err(CollectiveError::new(CollectiveErrorKind::ZeroElementCount));
        }
        Ok(Self {
            elements,
            element_kind,
        })
    }

    #[must_use]
    pub const fn elements(&self) -> u64 {
        self.elements
    }

    #[must_use]
    pub const fn element_kind(&self) -> ElementKind {
        self.element_kind
    }
}

/// Which group, at which epoch, under whose identity.
///
/// The three travel together because they are checked together: an operation for the right
/// communicator at the wrong epoch, or under another tenant, is refused by the same gate. Grouping
/// them also keeps [`CollectiveOp::new`] to the arguments a caller actually chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveTarget {
    communicator: tenta_ir::identity::CommunicatorId,
    epoch: ControlEpoch,
    identity: TransferIdentity,
}

impl CollectiveTarget {
    #[must_use]
    pub const fn new(
        communicator: tenta_ir::identity::CommunicatorId,
        epoch: ControlEpoch,
        identity: TransferIdentity,
    ) -> Self {
        Self {
            communicator,
            epoch,
            identity,
        }
    }

    #[must_use]
    pub const fn communicator(&self) -> tenta_ir::identity::CommunicatorId {
        self.communicator
    }

    #[must_use]
    pub const fn epoch(&self) -> ControlEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.identity
    }
}

/// One collective, complete: the group, the operation, the shape, the operand and the context it
/// runs under.
///
/// `root` is an `Option` **so that leaving it out is expressible and refusable**. A rooted
/// operation with `None` is `RootNotDeclared`; an unrooted operation with `Some` is
/// `RootOnUnrootedOperation`. Neither is silently corrected, and there is no `Default` that would
/// make rank zero the answer to a question nobody asked.
#[derive(Clone, Debug, PartialEq)]
pub struct CollectiveOp {
    target: CollectiveTarget,
    kind: CollectiveKind,
    reduction: Option<ReductionOperator>,
    root: Option<RankId>,
    shape: CollectiveShape,
    contributions: ContributionSet,
}

impl CollectiveOp {
    /// Builds an operation, refusing the four ways its declaration can be internally wrong.
    ///
    /// The checks that need the communicator — that the root is a member, that the contributions
    /// are exactly the membership, that the epoch is current — belong to execution, not here: this
    /// constructor is what a caller can get right without holding the group.
    pub fn new(
        target: CollectiveTarget,
        kind: CollectiveKind,
        reduction: Option<ReductionOperator>,
        root: Option<RankId>,
        shape: CollectiveShape,
        contributions: ContributionSet,
    ) -> CollectiveResult<Self> {
        if kind.reduces() && reduction.is_none() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ReductionNotDeclared,
            ));
        }
        if !kind.reduces() && reduction.is_some() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ReductionOnNonReducingOperation,
            ));
        }
        if kind.is_rooted() && root.is_none() {
            return Err(CollectiveError::new(CollectiveErrorKind::RootNotDeclared));
        }
        if !kind.is_rooted() && root.is_some() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::RootOnUnrootedOperation,
            ));
        }
        Ok(Self {
            target,
            kind,
            reduction,
            root,
            shape,
            contributions,
        })
    }

    #[must_use]
    pub const fn target(&self) -> CollectiveTarget {
        self.target
    }

    #[must_use]
    pub const fn communicator(&self) -> tenta_ir::identity::CommunicatorId {
        self.target.communicator()
    }

    #[must_use]
    pub const fn epoch(&self) -> ControlEpoch {
        self.target.epoch()
    }

    #[must_use]
    pub const fn kind(&self) -> CollectiveKind {
        self.kind
    }

    #[must_use]
    pub const fn reduction(&self) -> Option<ReductionOperator> {
        self.reduction
    }

    #[must_use]
    pub const fn root(&self) -> Option<RankId> {
        self.root
    }

    #[must_use]
    pub const fn shape(&self) -> CollectiveShape {
        self.shape
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.target.identity()
    }

    #[must_use]
    pub const fn contributions(&self) -> &ContributionSet {
        &self.contributions
    }

    /// The root, refused rather than defaulted.
    pub fn require_root(&self) -> CollectiveResult<RankId> {
        self.root
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::RootNotDeclared))
    }

    /// The reduction, refused rather than defaulted to a sum.
    pub fn require_reduction(&self) -> CollectiveResult<ReductionOperator> {
        self.reduction
            .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::ReductionNotDeclared))
    }
}

/// The receipt of one executed collective.
///
/// On the reference CPU runtime the outputs are already here when this is returned, because that
/// runtime executes synchronously. That is a property of *this* runtime and is said here rather
/// than implied: a device runtime would hand back a ticket whose outputs are not yet written, and
/// the ticket's shape is what a caller would then wait on.
#[derive(Clone, Debug, PartialEq)]
pub struct CollectiveTicket {
    kind: CollectiveKind,
    communicator: tenta_ir::identity::CommunicatorId,
    epoch: ControlEpoch,
    schedule_hash: ContentHash,
    shape: CollectiveShape,
    participants: u32,
    /// How many pairwise combine steps the schedule actually ran. A reduction that reported a
    /// result without folding anything would say so here.
    combine_steps: u64,
    outputs: BTreeMap<RankId, CollectiveBuffer>,
}

impl CollectiveTicket {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        kind: CollectiveKind,
        communicator: tenta_ir::identity::CommunicatorId,
        epoch: ControlEpoch,
        schedule_hash: ContentHash,
        shape: CollectiveShape,
        participants: u32,
        combine_steps: u64,
        outputs: BTreeMap<RankId, CollectiveBuffer>,
    ) -> Self {
        Self {
            kind,
            communicator,
            epoch,
            schedule_hash,
            shape,
            participants,
            combine_steps,
            outputs,
        }
    }

    #[must_use]
    pub const fn kind(&self) -> CollectiveKind {
        self.kind
    }

    #[must_use]
    pub const fn communicator(&self) -> tenta_ir::identity::CommunicatorId {
        self.communicator
    }

    #[must_use]
    pub const fn epoch(&self) -> ControlEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn schedule_hash(&self) -> &ContentHash {
        &self.schedule_hash
    }

    #[must_use]
    pub const fn shape(&self) -> CollectiveShape {
        self.shape
    }

    #[must_use]
    pub const fn participants(&self) -> u32 {
        self.participants
    }

    #[must_use]
    pub const fn combine_steps(&self) -> u64 {
        self.combine_steps
    }

    #[must_use]
    pub const fn outputs(&self) -> &BTreeMap<RankId, CollectiveBuffer> {
        &self.outputs
    }

    /// One rank's output, refusing a rank that has none.
    pub fn output_of(&self, rank: RankId) -> CollectiveResult<&CollectiveBuffer> {
        self.outputs.get(&rank).ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::MissingContribution { rank: rank.get() })
        })
    }
}
