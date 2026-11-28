// =============================================================================
// File: transcode.rs
// Description: The versioned capability graph of conversions. A node is the whole triple; an edge
//              is exact or carries the contract that says what it costs.
// Example: graph.plan(from, to, &contracts)?
// =============================================================================

//! Chapter 17.3's graph, with the rule that makes it more than a routing table: an edge is either
//! exact or it names a [`crate::encoding::StateErrorContractId`], and a plan over a lossy edge
//! whose contract is missing — or whose contract has no quality profile — is not a plan. The refusal
//! names which of the two is missing, because "cannot plan this" is not actionable and "this edge
//! is lossy and nothing says what it costs" is.
//!
//! Two searches, deliberately separate. [`StateTranscodeGraph::plan`] finds the cheapest reachable
//! path; [`StateTranscodeGraph::exact_plan`] finds the cheapest path that loses nothing. A caller
//! that must not lose precision cannot take the first and check afterwards, because the cheapest
//! path may be lossy while an exact one exists.

use crate::encoding::error_contract::{StateErrorContract, StateErrorContractId};
use crate::error::{StateRefusal, StateResult, VariantSubject};
use crate::representation::StateLayout;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use tenta_device::state::{StateEncodingPhase, StateEncodingProfilePattern};

/// One node of the conversion graph.
///
/// The whole triple, as chapter 17.3 has it: the profile pattern, the phase and the layout. Two of
/// the three being equal is not being at the same node, and a graph keyed on fewer fields would
/// find paths between things that are not connected — a kernel that reads an in-use paged
/// representation cannot read an at-rest blocked one of the same profile.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateEncodingNode {
    profile: StateEncodingProfilePattern,
    phase: StateEncodingPhase,
    layout: StateLayout,
}

impl StateEncodingNode {
    #[must_use]
    pub const fn new(
        profile: StateEncodingProfilePattern,
        phase: StateEncodingPhase,
        layout: StateLayout,
    ) -> Self {
        Self {
            profile,
            phase,
            layout,
        }
    }

    #[must_use]
    pub const fn profile(&self) -> &StateEncodingProfilePattern {
        &self.profile
    }

    #[must_use]
    pub const fn phase(&self) -> StateEncodingPhase {
        self.phase
    }

    #[must_use]
    pub const fn layout(&self) -> StateLayout {
        self.layout
    }
}

impl fmt::Display for StateEncodingNode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/{:?}/{}",
            self.profile, self.phase, self.layout
        )
    }
}

/// Whether an edge loses anything, and what says so.
///
/// The contract identity is *inside* the lossy variant rather than beside the edge. An edge that
/// could be lossy with no contract would be representable, and the whole point of chapter 17.3's
/// rule is that it must not be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResolvedTranscodeExactness {
    Exact,
    Lossy(StateErrorContractId),
}

impl ResolvedTranscodeExactness {
    #[must_use]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact)
    }

    #[must_use]
    pub const fn contract(self) -> Option<StateErrorContractId> {
        match self {
            Self::Exact => None,
            Self::Lossy(id) => Some(id),
        }
    }
}

/// What one conversion does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TranscodeEdgeKind {
    Copy,
    Cast,
    Quantize,
    Transpose,
    Repack,
    Encrypt,
    Decrypt,
    Compress,
}

impl TranscodeEdgeKind {
    /// The eight kinds chapter 17 names, in that order.
    pub const ALL: [Self; 8] = [
        Self::Copy,
        Self::Cast,
        Self::Quantize,
        Self::Transpose,
        Self::Repack,
        Self::Encrypt,
        Self::Decrypt,
        Self::Compress,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Cast => "cast",
            Self::Quantize => "quantize",
            Self::Transpose => "transpose",
            Self::Repack => "repack",
            Self::Encrypt => "encrypt",
            Self::Decrypt => "decrypt",
            Self::Compress => "compress",
        }
    }

    pub fn parse(text: &str) -> StateResult<Self> {
        for kind in Self::ALL {
            if kind.as_str() == text {
                return Ok(kind);
            }
        }
        Err(StateRefusal::UnknownVariant {
            subject: VariantSubject::TranscodeEdgeKind,
        })
    }
}

impl fmt::Display for TranscodeEdgeKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One declared conversion capability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTranscodeEdge {
    source: StateEncodingNode,
    target: StateEncodingNode,
    kind: TranscodeEdgeKind,
    exactness: ResolvedTranscodeExactness,
    kernel: tenta_device::state::KernelCapabilityId,
    temporary_bytes: u64,
    cost: u64,
    deterministic: bool,
}

impl StateTranscodeEdge {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        source: StateEncodingNode,
        target: StateEncodingNode,
        kind: TranscodeEdgeKind,
        exactness: ResolvedTranscodeExactness,
        kernel: tenta_device::state::KernelCapabilityId,
        temporary_bytes: u64,
        cost: u64,
        deterministic: bool,
    ) -> Self {
        Self {
            source,
            target,
            kind,
            exactness,
            kernel,
            temporary_bytes,
            cost,
            deterministic,
        }
    }

    #[must_use]
    pub const fn source(&self) -> &StateEncodingNode {
        &self.source
    }

    #[must_use]
    pub const fn target(&self) -> &StateEncodingNode {
        &self.target
    }

    #[must_use]
    pub const fn kind(&self) -> TranscodeEdgeKind {
        self.kind
    }

    #[must_use]
    pub const fn exactness(&self) -> ResolvedTranscodeExactness {
        self.exactness
    }

    /// The kernel capability that performs it. A capability, not a kernel: this crate declares what
    /// must exist, and `TF-P02-010`'s registry is what has one.
    #[must_use]
    pub const fn kernel(&self) -> &tenta_device::state::KernelCapabilityId {
        &self.kernel
    }

    /// How much scratch the edge needs.
    #[must_use]
    pub const fn temporary_bytes(&self) -> u64 {
        self.temporary_bytes
    }

    #[must_use]
    pub const fn cost(&self) -> u64 {
        self.cost
    }

    #[must_use]
    pub const fn deterministic(&self) -> bool {
        self.deterministic
    }

    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.exactness.is_exact()
    }
}

/// A planned conversion: the edges, and what the whole of it costs numerically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscodePlan {
    edges: Vec<StateTranscodeEdge>,
    accumulated: Option<StateErrorContract>,
}

impl TranscodePlan {
    #[must_use]
    pub fn edges(&self) -> &[StateTranscodeEdge] {
        &self.edges
    }

    /// Whether every step is exact.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.edges.iter().all(StateTranscodeEdge::is_exact)
    }

    #[must_use]
    pub fn is_deterministic(&self) -> bool {
        self.edges.iter().all(StateTranscodeEdge::deterministic)
    }

    /// What this plan costs numerically, if anything.
    ///
    /// Accumulated across every lossy edge in order. This is the number the plan is legal or
    /// illegal by, and it is computed at planning time rather than at execution time — a plan whose
    /// legality is discovered while it runs is a plan that has already lost something.
    #[must_use]
    pub const fn accumulated_error(&self) -> Option<&StateErrorContract> {
        self.accumulated.as_ref()
    }

    /// The total scratch the plan needs at its widest point.
    #[must_use]
    pub fn peak_temporary_bytes(&self) -> u64 {
        self.edges
            .iter()
            .map(StateTranscodeEdge::temporary_bytes)
            .max()
            .unwrap_or(0)
    }

    pub fn cost(&self) -> StateResult<u64> {
        let mut total = 0_u64;
        for edge in &self.edges {
            total = total
                .checked_add(edge.cost())
                .ok_or(StateRefusal::RangeOverflow { at: total })?;
        }
        Ok(total)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }
}

/// The declared conversions, as a versioned graph.
#[derive(Clone, Debug, Default)]
pub struct StateTranscodeGraph {
    version: u32,
    edges: Vec<StateTranscodeEdge>,
}

impl StateTranscodeGraph {
    #[must_use]
    pub const fn versioned(version: u32) -> Self {
        Self {
            version,
            edges: Vec::new(),
        }
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Declares an edge, refusing one from a node to itself.
    pub fn declare(&mut self, edge: StateTranscodeEdge) -> StateResult<()> {
        if edge.source() == edge.target() {
            return Err(StateRefusal::UnknownTranscodeEdge);
        }
        self.edges.push(edge);
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Plans the cheapest reachable conversion, and prices it.
    ///
    /// Every lossy edge on the chosen path must have its contract in `contracts` and that contract
    /// must carry a quality profile. Both refusals name what is missing: a contract nobody pinned
    /// and a contract with no conformance profile are two different configuration mistakes, and a
    /// planner that reported "illegal" for both would send an operator looking in the wrong place.
    pub fn plan(
        &self,
        from: &StateEncodingNode,
        to: &StateEncodingNode,
        contracts: &BTreeMap<StateErrorContractId, StateErrorContract>,
    ) -> StateResult<TranscodePlan> {
        let edges = self.route(from, to, false)?;
        Self::price(edges, contracts)
    }

    /// Plans the cheapest reachable conversion to what a kernel's access profile requires.
    ///
    /// Chapter 17.3: "the planner picks only a reachable path from the available representation to
    /// the `StateKernelAccessProfile`". The target node is derived from the profile rather than
    /// supplied beside it, so a plan cannot be made to a node the kernel does not read. The block
    /// granularity comes from the source, because an access profile says which layout *class* a
    /// kernel reads and nothing about how many positions a block holds.
    pub fn plan_to_access(
        &self,
        from: &StateEncodingNode,
        access: &tenta_device::state::StateKernelAccessProfile,
        contracts: &BTreeMap<StateErrorContractId, StateErrorContract>,
    ) -> StateResult<TranscodePlan> {
        let target = StateEncodingNode::new(
            access.encoding.clone(),
            access.phase,
            StateLayout::new(access.layout, from.layout().block_positions())?,
        );
        self.plan(from, &target, contracts)
    }

    /// Plans the cheapest conversion that loses nothing.
    pub fn exact_plan(
        &self,
        from: &StateEncodingNode,
        to: &StateEncodingNode,
    ) -> StateResult<TranscodePlan> {
        let edges = self.route(from, to, true)?;
        Self::price(edges, &BTreeMap::new())
    }

    fn price(
        edges: Vec<StateTranscodeEdge>,
        contracts: &BTreeMap<StateErrorContractId, StateErrorContract>,
    ) -> StateResult<TranscodePlan> {
        let mut accumulated: Option<StateErrorContract> = None;
        for edge in &edges {
            let Some(id) = edge.exactness().contract() else {
                continue;
            };
            let contract = contracts
                .get(&id)
                .ok_or(StateRefusal::LossyEdgeWithoutContract { contract: id })?;
            // A contract exists and names no conformance profile: chapter 17.3 requires one for
            // every lossy edge, and without it there is nothing to conform against.
            if contract.quality_profile().is_none() {
                return Err(StateRefusal::LossyEdgeWithoutQualityProfile { contract: id });
            }
            accumulated = Some(match accumulated {
                Some(previous) => previous.accumulate(contract)?,
                None => contract.applied()?,
            });
        }
        Ok(TranscodePlan { edges, accumulated })
    }

    fn route(
        &self,
        from: &StateEncodingNode,
        to: &StateEncodingNode,
        exact_only: bool,
    ) -> StateResult<Vec<StateTranscodeEdge>> {
        if from == to {
            return Ok(Vec::new());
        }
        let usable: Vec<&StateTranscodeEdge> = self
            .edges
            .iter()
            .filter(|edge| !exact_only || edge.is_exact())
            .collect();

        // A node whose best cost improves *after* it has already been expanded has to be expanded
        // again, or the improvement never reaches its successors. Enqueueing each node once was the
        // bug: with `a->c` cost 100 declared before `a->b` cost 1 and `b->c` cost 1, `c` was
        // expanded at 100 and `d` was priced from it, and the later relaxation of `c` to 2 went
        // nowhere. Re-enqueueing on improvement is what makes this a shortest-path search rather
        // than a first-arrival one; the costs are non-negative, so every enqueue strictly lowers a
        // node's best total and the queue drains.
        let mut best: BTreeMap<StateEncodingNode, Vec<StateTranscodeEdge>> = BTreeMap::new();
        let mut queue = VecDeque::new();
        let mut queued = BTreeSet::new();
        queue.push_back(from.clone());
        queued.insert(from.clone());
        best.insert(from.clone(), Vec::new());

        while let Some(node) = queue.pop_front() {
            queued.remove(&node);
            let so_far = best.get(&node).cloned().unwrap_or_default();
            for edge in usable.iter().filter(|edge| edge.source() == &node) {
                let mut next = so_far.clone();
                next.push((*edge).clone());
                let improves = match best.get(edge.target()) {
                    None => true,
                    Some(existing) => Self::total(&next)? < Self::total(existing)?,
                };
                if improves {
                    best.insert(edge.target().clone(), next);
                    if queued.insert(edge.target().clone()) {
                        queue.push_back(edge.target().clone());
                    }
                }
            }
        }

        best.get(to)
            .filter(|edges| !edges.is_empty())
            .cloned()
            .ok_or(StateRefusal::NoTranscodePath)
    }

    fn total(edges: &[StateTranscodeEdge]) -> StateResult<u64> {
        let mut total = 0_u64;
        for edge in edges {
            total = total
                .checked_add(edge.cost())
                .ok_or(StateRefusal::RangeOverflow { at: total })?;
        }
        Ok(total)
    }
}
