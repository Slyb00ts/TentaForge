// =============================================================================
// File: schedule.rs
// Description: The order of summation, written down. A pure function of membership, topology,
//              operation, shape and element type — content-addressed, and compared rather than
//              remembered.
// Example: let schedule = ReductionSchedule::canonical(&communicator, kind, reduction, shape)?;
// =============================================================================

use crate::canonical::{SCHEDULE_SCHEMA, domain};
use crate::communicator::{Communicator, CommunicatorBinding};
use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::ops::{CollectiveKind, CollectiveShape, ReductionOperator};
use crate::rank::RankId;
use tenta_core_types::ContentHash;
use tenta_security::CanonicalWriter;

/// A half-open range of elements inside a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ElementRange {
    offset: u64,
    length: u64,
}

impl ElementRange {
    /// Builds a range, refusing an empty one and refusing one whose end overflows.
    pub fn new(offset: u64, length: u64) -> CollectiveResult<Self> {
        if length == 0 {
            return Err(CollectiveError::new(CollectiveErrorKind::ZeroElementCount));
        }
        offset.checked_add(length).ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
        })?;
        Ok(Self { offset, length })
    }

    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }

    /// The range as `usize` bounds inside a buffer of `elements`, refusing anything outside it.
    ///
    /// The one place a range becomes an index. Everything downstream slices through this, so a
    /// range that does not fit is a refusal at one site rather than a panic at many.
    pub fn bounds(&self, elements: u64) -> CollectiveResult<(usize, usize)> {
        let end = self.offset.checked_add(self.length).ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
        })?;
        if end > elements {
            return Err(CollectiveError::new(
                CollectiveErrorKind::StepRangeOutOfBounds {
                    offset: self.offset,
                    length: self.length,
                    elements,
                },
            ));
        }
        let start = usize::try_from(self.offset)
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
        let stop = usize::try_from(end)
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
        Ok((start, stop))
    }
}

/// One step of a schedule.
///
/// The list of these **is** the answer to "in what order was this summed". Two runs of one schedule
/// walk the same list in the same order and get the same bits; two different topologies produce
/// two different lists and, for a floating-point sum, two different answers — which `ADR-0002`
/// calls a changed answer, not an implementation detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReductionStep {
    /// Fold the whole of `source`'s buffer into `target`'s accumulator. The order of these is the
    /// order of summation.
    Combine { target: RankId, source: RankId },
    /// Copy `range` of `source`'s accumulator into `target`'s output at the same offset.
    Publish {
        target: RankId,
        source: RankId,
        range: ElementRange,
    },
    /// Place the whole of `source`'s buffer into `target`'s output at slot `slot`.
    Place {
        target: RankId,
        source: RankId,
        slot: u32,
    },
    /// Move `source`'s block `block` into `target`'s output block `source`.
    Exchange {
        target: RankId,
        source: RankId,
        block: u32,
    },
}

impl ReductionStep {
    #[must_use]
    const fn code(&self) -> u32 {
        match self {
            Self::Combine { .. } => 1,
            Self::Publish { .. } => 2,
            Self::Place { .. } => 3,
            Self::Exchange { .. } => 4,
        }
    }
}

/// The canonical, content-addressed order a collective is executed in.
///
/// It is a **pure function** of `(membership, topology, operation, shape, element type)` — the
/// card's words — and it carries the communicator binding it was built for. Execution compares that
/// binding against the communicator's; it does not remember which schedule went with which group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReductionSchedule {
    binding: CommunicatorBinding,
    kind: CollectiveKind,
    reduction: Option<ReductionOperator>,
    root: Option<RankId>,
    shape: CollectiveShape,
    steps: Vec<ReductionStep>,
    content_hash: ContentHash,
}

impl ReductionSchedule {
    /// Builds the canonical schedule for one operation on one communicator.
    ///
    /// `root` is only read by a rooted operation and is refused when it is missing there; passing
    /// one to an unrooted operation is refused too, in [`crate::ops::CollectiveOp::new`], so the
    /// two cannot disagree.
    pub fn canonical(
        communicator: &Communicator,
        kind: CollectiveKind,
        reduction: Option<ReductionOperator>,
        root: Option<RankId>,
        shape: CollectiveShape,
    ) -> CollectiveResult<Self> {
        communicator.check_active()?;
        let members = communicator.members();
        let member_count = u64::from(members.len());
        let elements = shape.elements();
        if kind.needs_whole_blocks() && !elements.is_multiple_of(member_count) {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ElementCountNotDivisible {
                    elements,
                    members: member_count,
                },
            ));
        }
        if kind.reduces() && reduction.is_none() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ReductionNotDeclared,
            ));
        }
        if let Some(root) = root {
            members.check_rank(root)?;
        } else if kind.is_rooted() {
            return Err(CollectiveError::new(CollectiveErrorKind::RootNotDeclared));
        }

        let steps = build_steps(communicator, kind, root, shape)?;
        let binding = communicator.binding().clone();
        // The hash is computed from the parts *before* the value exists, so there is no moment at
        // which a `ReductionSchedule` holds a placeholder digest and no `Option` to forget to fill.
        let content_hash = schedule_hash(&binding, kind, reduction, root, shape, &steps)?;
        Ok(Self {
            binding,
            kind,
            reduction,
            root,
            shape,
            steps,
            content_hash,
        })
    }

    #[must_use]
    pub const fn binding(&self) -> &CommunicatorBinding {
        &self.binding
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
    pub fn steps(&self) -> &[ReductionStep] {
        &self.steps
    }

    #[must_use]
    pub const fn content_hash(&self) -> &ContentHash {
        &self.content_hash
    }

    /// How many folds this schedule performs. Zero for the operations that do not reduce.
    #[must_use]
    pub fn combine_steps(&self) -> u64 {
        self.steps
            .iter()
            .filter(|step| matches!(step, ReductionStep::Combine { .. }))
            .count() as u64
    }

    /// Refuses a schedule that was not built for this communicator, and one whose body no longer
    /// matches its own hash.
    ///
    /// Both halves matter. The first stops a schedule for another group; the second stops a
    /// schedule whose steps were edited after it was hashed, which is the only way the first check
    /// could be passed by something that is no longer canonical.
    pub fn check_bound_to(&self, communicator: &Communicator) -> CollectiveResult<()> {
        communicator.binding().check_matches(&self.binding)?;
        let recomputed = self.compute_hash()?;
        // `try_equals` refuses a comparison across two hash domains. Both sides here come out of
        // `schedule_hash` under `SCHEDULE_SCHEMA`, so that arm is unreachable by construction —
        // noted 2026-08-25 rather than left looking like a second, different check. It maps to the
        // same refusal as an unequal digest because a schedule whose hash cannot even be compared
        // is no more usable than one whose hash disagrees.
        let same = recomputed
            .try_equals(&self.content_hash)
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::ScheduleHashMismatch))?;
        if !same {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ScheduleHashMismatch,
            ));
        }
        Ok(())
    }

    /// The canonical encoding of everything that decides the order of summation, recomputed from
    /// this value's own body.
    fn compute_hash(&self) -> CollectiveResult<ContentHash> {
        schedule_hash(
            &self.binding,
            self.kind,
            self.reduction,
            self.root,
            self.shape,
            &self.steps,
        )
    }
}

/// The canonical encoding of everything that decides the order of summation.
///
/// Every input the card names is in the body: the membership hash, the topology hash, the epoch,
/// the operation, the reduction, the root, the element count, the element type — and the step list
/// itself, so a schedule cannot be edited without its hash moving. It is a free function so that
/// the constructor and the re-check call the same code rather than two copies that agree today.
fn schedule_hash(
    binding: &CommunicatorBinding,
    kind: CollectiveKind,
    reduction: Option<ReductionOperator>,
    root: Option<RankId>,
    shape: CollectiveShape,
    steps: &[ReductionStep],
) -> CollectiveResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("reduction-schedule");
    writer.u32(binding.communicator().get());
    writer.digest(binding.membership_hash());
    writer.digest(binding.topology_hash());
    writer.u64(binding.epoch().get());
    writer.u32(u32::from(kind.code()));
    match reduction {
        Some(reduction) => {
            writer.u32(1);
            writer.u32(u32::from(reduction.code()));
        }
        None => writer.u32(0),
    }
    match root {
        Some(root) => {
            writer.u32(1);
            writer.u32(root.get());
        }
        None => writer.u32(0),
    }
    writer.u64(shape.elements());
    writer.u32(u32::from(shape.element_kind().code()));
    writer.list(steps.len());
    for step in steps {
        writer.u32(step.code());
        match step {
            ReductionStep::Combine { target, source } => {
                writer.u32(target.get());
                writer.u32(source.get());
            }
            ReductionStep::Publish {
                target,
                source,
                range,
            } => {
                writer.u32(target.get());
                writer.u32(source.get());
                writer.u64(range.offset());
                writer.u64(range.length());
            }
            ReductionStep::Place {
                target,
                source,
                slot,
            } => {
                writer.u32(target.get());
                writer.u32(source.get());
                writer.u32(*slot);
            }
            ReductionStep::Exchange {
                target,
                source,
                block,
            } => {
                writer.u32(target.get());
                writer.u32(source.get());
                writer.u32(*block);
            }
        }
    }
    writer
        .hash(domain(SCHEDULE_SCHEMA)?)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))
}

/// The step list for one operation, in the canonical order.
///
/// Every branch is written out; there is no wildcard, so a new [`CollectiveKind`] does not compile
/// until somebody has decided what order it runs in.
fn build_steps(
    communicator: &Communicator,
    kind: CollectiveKind,
    root: Option<RankId>,
    shape: CollectiveShape,
) -> CollectiveResult<Vec<ReductionStep>> {
    let members = communicator.members();
    let topology = communicator.topology();
    let member_count = u64::from(members.len());
    let elements = shape.elements();
    let mut steps = Vec::new();
    match kind {
        CollectiveKind::AllReduce => {
            let fold_root = topology.fold_root()?;
            for (target, source) in topology.fold_order()? {
                steps.push(ReductionStep::Combine { target, source });
            }
            let whole = ElementRange::new(0, elements)?;
            for rank in members.ranks() {
                steps.push(ReductionStep::Publish {
                    target: rank,
                    source: fold_root,
                    range: whole,
                });
            }
        }
        CollectiveKind::ReduceScatter => {
            let fold_root = topology.fold_root()?;
            for (target, source) in topology.fold_order()? {
                steps.push(ReductionStep::Combine { target, source });
            }
            let block = elements / member_count;
            for rank in members.ranks() {
                let offset = u64::from(rank.get()).checked_mul(block).ok_or_else(|| {
                    CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
                })?;
                steps.push(ReductionStep::Publish {
                    target: rank,
                    source: fold_root,
                    range: ElementRange::new(offset, block)?,
                });
            }
        }
        CollectiveKind::AllGather => {
            for target in members.ranks() {
                for source in members.ranks() {
                    steps.push(ReductionStep::Place {
                        target,
                        source,
                        slot: source.get(),
                    });
                }
            }
        }
        CollectiveKind::AllToAll
        | CollectiveKind::ExpertDispatch
        | CollectiveKind::ExpertCombine => {
            // Rank `t` ends holding, in block `s`, what rank `s` addressed to block `t`.
            //
            // The three kinds share this arm, and that is a decision rather than an oversight. On
            // a symmetric block partition the exchange is an **involution**: running it twice
            // returns every rank its own buffer, so the return leg of a dispatch is the dispatch
            // again. Writing a second, mirrored step builder for `ExpertCombine` would be a copy
            // that agrees with this one today and drifts later, and
            // `expert_combine_is_the_inverse_of_expert_dispatch` is the test that holds the
            // property.
            //
            // The three are still three kinds: the schedule hash covers the kind, so their
            // receipts differ, and `CollectiveCostInputs` attributes their bytes to different legs
            // of the MoE region. What they share is the movement, not the meaning.
            for target in members.ranks() {
                for source in members.ranks() {
                    steps.push(ReductionStep::Exchange {
                        target,
                        source,
                        block: target.get(),
                    });
                }
            }
        }
        CollectiveKind::Broadcast => {
            let Some(root) = root else {
                return Err(CollectiveError::new(CollectiveErrorKind::RootNotDeclared));
            };
            let whole = ElementRange::new(0, elements)?;
            for rank in members.ranks() {
                steps.push(ReductionStep::Publish {
                    target: rank,
                    source: root,
                    range: whole,
                });
            }
        }
    }
    Ok(steps)
}
