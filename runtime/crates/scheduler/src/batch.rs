// =============================================================================
// File: batch.rs
// Description: Continuous batching: joining, leaving, resizing and interleaving, with the grouping
//              predicate and the isolation decision in front of every join.
// Example: let composition = batch.join(member)?;
// =============================================================================

//! Chapter 23: *continuous batching allows requests to join and leave, prefill and decode to be
//! interleaved, operations to be batched across requests, and the batch size to change. Grouping is
//! allowed only for compatible model versions, types, adapters, state semantics and numerical
//! plan.*
//!
//! Everything a join has to pass is in one place, in this order, and each step's refusal is its own.
//!
//! 1. The backend has to admit the mutation at all — [`tenta_executor::BatchMutationProtocol`],
//!    which reads the device's own declaration. This crate does not hold a second idea of what a
//!    backend admits.
//! 2. There has to be a free slot.
//! 3. The grouping key has to be compatible with every member already in — five dimensions, five
//!    refusals, from [`crate::grouping`].
//! 4. The isolation decision has to admit the resulting set of contexts —
//!    [`tenta_security::admit_isolation`], which is where chapter 33's rule lives. Under
//!    `SingleSecurityContext` two different `SecurityContextId`s are split; under `PerSlot` two
//!    tenants need the device capability *and* the policy, and the absence of either is a refusal
//!    rather than a warning.
//!
//! The composition this crate produces is `tenta_plan::BatchComposition`, so a change of it is
//! classified by the one classifier in `tenta_plan::change` rather than by a rule restated here.

use crate::error::{SchedulerRefusal, SchedulerResult};
use crate::grouping::GroupingKey;
use crate::objective::HardConstraint;
use crate::work::WorkId;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::RequestId;
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_executor::{BatchMutationKind, BatchMutationProtocol};
use tenta_plan::BatchComposition;
use tenta_security::{CrossTenantBatching, SecurityContext, SecurityRefusal, admit_isolation};

/// Which half of the loop a member is in this step.
///
/// Chapter 23 asks for the two to be interleaved in one batch, so they are one enum on one member
/// rather than two batches that would have to be kept in step by hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WorkPhase {
    /// A chunk of the prompt.
    Prefill,
    /// One token.
    Decode,
}

impl WorkPhase {
    pub const ALL: &'static [Self] = &[Self::Prefill, Self::Decode];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

impl fmt::Display for WorkPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One request in the batch.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchMember {
    work: WorkId,
    request: RequestId,
    phase: WorkPhase,
    context: SecurityContext,
    key: GroupingKey,
}

impl BatchMember {
    #[must_use]
    pub const fn new(
        work: WorkId,
        request: RequestId,
        phase: WorkPhase,
        context: SecurityContext,
        key: GroupingKey,
    ) -> Self {
        Self {
            work,
            request,
            phase,
            context,
            key,
        }
    }

    #[must_use]
    pub const fn work(&self) -> WorkId {
        self.work
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn phase(&self) -> WorkPhase {
        self.phase
    }

    #[must_use]
    pub const fn context(&self) -> &SecurityContext {
        &self.context
    }

    #[must_use]
    pub const fn key(&self) -> &GroupingKey {
        &self.key
    }
}

/// One member, with the slot it sits in.
#[derive(Clone, Debug, PartialEq)]
struct SeatedMember {
    member: BatchMember,
    slot: u32,
}

/// A batch whose composition changes while the model is being served.
#[derive(Debug)]
pub struct ContinuousBatch {
    isolation: ExecutionIsolationCapabilities,
    protocol: BatchMutationProtocol,
    cross_tenant: CrossTenantBatching,
    cardinality: u32,
    seated: BTreeMap<u64, SeatedMember>,
}

impl ContinuousBatch {
    /// Opens an empty batch of a declared size.
    ///
    /// A batch of no slots is refused: it is not an empty batch, it is a batch that can never hold
    /// anything, and `BatchComposition` refuses one too.
    pub fn open(
        isolation: ExecutionIsolationCapabilities,
        protocol: BatchMutationProtocol,
        cross_tenant: CrossTenantBatching,
        cardinality: u32,
    ) -> SchedulerResult<Self> {
        if cardinality == 0 {
            return Err(SchedulerRefusal::BatchIsFull { cardinality });
        }
        Ok(Self {
            isolation,
            protocol,
            cross_tenant,
            cardinality,
            seated: BTreeMap::new(),
        })
    }

    #[must_use]
    pub const fn cardinality(&self) -> u32 {
        self.cardinality
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.seated.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seated.is_empty()
    }

    /// The members, in slot order.
    #[must_use]
    pub fn members(&self) -> Vec<&BatchMember> {
        let mut seated: Vec<&SeatedMember> = self.seated.values().collect();
        seated.sort_by_key(|entry| entry.slot);
        seated.iter().map(|entry| &entry.member).collect()
    }

    /// The members in one phase, in slot order.
    #[must_use]
    pub fn in_phase(&self, phase: WorkPhase) -> Vec<&BatchMember> {
        self.members()
            .into_iter()
            .filter(|member| member.phase() == phase)
            .collect()
    }

    /// The order one step runs the members in: the prefill chunks, then the decodes.
    ///
    /// Both phases are in one step, which is what interleaving means here. The order inside a phase
    /// is the slot order, so a step over an unchanged composition is the same step.
    #[must_use]
    pub fn interleaved(&self) -> Vec<WorkId> {
        WorkPhase::ALL
            .iter()
            .flat_map(|phase| {
                self.in_phase(*phase)
                    .into_iter()
                    .map(BatchMember::work)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The members grouped into the sets whose operations may be issued as one.
    ///
    /// Cross-request operation batching is exactly this: members in the same phase whose grouping
    /// keys are compatible. The grouping predicate is the same one a join passes, so a group here
    /// can never be wider than what a join admitted.
    ///
    /// The groups come back in the slot order of their first member, and each group in slot order,
    /// so two calls over an unchanged composition answer identically.
    pub fn co_batchable(&self) -> SchedulerResult<Vec<Vec<WorkId>>> {
        let mut groups: Vec<(WorkPhase, GroupingKey, Vec<WorkId>)> = Vec::new();
        for member in self.members() {
            let mut placed = false;
            for (phase, key, works) in &mut groups {
                if *phase != member.phase() {
                    continue;
                }
                if key.compatible_with(member.key()).is_ok() {
                    works.push(member.work());
                    placed = true;
                    break;
                }
            }
            if !placed {
                groups.push((member.phase(), member.key().clone(), vec![member.work()]));
            }
        }
        Ok(groups.into_iter().map(|(_, _, works)| works).collect())
    }

    /// Adds a request to the batch mid-flight.
    pub fn join(&mut self, member: BatchMember) -> SchedulerResult<BatchComposition> {
        self.require_admitted(BatchMutationKind::Join)?;
        if self.seated.contains_key(&member.work().get()) {
            return Err(SchedulerRefusal::AlreadyInBatch {
                work: member.work().get(),
            });
        }
        let Some(slot) = self.free_slot() else {
            return Err(SchedulerRefusal::BatchIsFull {
                cardinality: self.cardinality,
            });
        };
        for seated in self.seated.values() {
            seated.member.key().compatible_with(member.key())?;
        }
        self.admit_isolation_with(Some(member.context()))?;
        self.seated
            .insert(member.work().get(), SeatedMember { member, slot });
        self.composition()
    }

    /// Removes a request from the batch mid-flight.
    ///
    /// The slot it held stays vacant. Compacting it away is a separate operation, because a device
    /// that cannot compact must still be able to let a request leave.
    pub fn leave(&mut self, work: WorkId) -> SchedulerResult<BatchComposition> {
        self.require_admitted(BatchMutationKind::Leave)?;
        if self.seated.remove(&work.get()).is_none() {
            return Err(SchedulerRefusal::NotInBatch { work: work.get() });
        }
        self.composition()
    }

    /// Changes the batch size without interrupting the requests already in flight.
    ///
    /// Shrinking is refused if the members would not fit, and it needs the device's compaction if
    /// any of them sits above the new last slot. Neither case moves a member out: a resize that
    /// evicted a request would be the interruption chapter 23 says a resize is not.
    pub fn resize(&mut self, cardinality: u32) -> SchedulerResult<BatchComposition> {
        if cardinality == 0 || (self.seated.len() as u64) > u64::from(cardinality) {
            return Err(SchedulerRefusal::BatchIsFull { cardinality });
        }
        let needs_compaction = self
            .seated
            .values()
            .any(|seated| seated.slot >= cardinality);
        if needs_compaction {
            self.require_admitted(BatchMutationKind::Compact)?;
            let mut order: Vec<u64> = self.seated.keys().copied().collect();
            order.sort_unstable_by_key(|work| {
                self.seated.get(work).map_or(u32::MAX, |seated| seated.slot)
            });
            for (index, work) in order.into_iter().enumerate() {
                let slot = u32::try_from(index)
                    .map_err(|_| SchedulerRefusal::BatchIsFull { cardinality })?;
                if let Some(seated) = self.seated.get_mut(&work) {
                    seated.slot = slot;
                }
            }
        }
        self.cardinality = cardinality;
        self.composition()
    }

    /// The composition, as `tenta-plan` names it.
    ///
    /// This is the value a change is classified from, so the scheduler's idea of "the batch changed"
    /// and the plan crate's are the same value rather than two that have to agree.
    pub fn composition(&self) -> SchedulerResult<BatchComposition> {
        let occupied: BTreeSet<u32> = self.seated.values().map(|seated| seated.slot).collect();
        BatchComposition::new(self.cardinality, occupied).map_err(SchedulerRefusal::from)
    }

    /// Whether one more context could join, without joining it.
    ///
    /// It is the same call the join makes, exposed so a scheduler can ask before it commits to a
    /// candidate — and so the refusal a caller sees when it asks is the refusal it would have got.
    pub fn would_admit_context(&self, context: &SecurityContext) -> SchedulerResult<()> {
        self.admit_isolation_with(Some(context))
    }

    /// The hard constraint a candidate would violate by joining this batch, if any.
    ///
    /// It runs the same two checks a join runs, in the same order, and turns their refusals into
    /// the objective's vocabulary — so a candidate is eliminated by the condition that would
    /// actually have refused it rather than by one a caller wrote out by hand.
    pub fn admission_constraint(
        &self,
        key: &GroupingKey,
        context: &SecurityContext,
    ) -> SchedulerResult<Option<HardConstraint>> {
        for seated in self.seated.values() {
            match seated.member.key().compatible_with(key) {
                Ok(()) => {}
                Err(SchedulerRefusal::GroupingIncompatible { incompatibility }) => {
                    return Ok(Some(HardConstraint::GroupingIncompatible {
                        incompatibility,
                    }));
                }
                Err(refusal) => return Err(refusal),
            }
        }
        match self.admit_isolation_with(Some(context)) {
            Ok(()) => Ok(None),
            Err(SchedulerRefusal::Isolation(refusal)) => match *refusal {
                SecurityRefusal::IsolationWouldMixContexts { first, second, .. } => {
                    Ok(Some(HardConstraint::SecurityContextWouldMix {
                        first,
                        second,
                    }))
                }
                other => Err(SchedulerRefusal::Isolation(Box::new(other))),
            },
            Err(refusal) => Err(refusal),
        }
    }

    fn require_admitted(&self, kind: BatchMutationKind) -> SchedulerResult<()> {
        if self.protocol.admits(kind) {
            return Ok(());
        }
        Err(SchedulerRefusal::BatchMutationNotAdmitted { kind })
    }

    fn free_slot(&self) -> Option<u32> {
        let taken: BTreeSet<u32> = self.seated.values().map(|seated| seated.slot).collect();
        (0..self.cardinality).find(|slot| !taken.contains(slot))
    }

    /// The isolation decision over the seated contexts plus an optional candidate.
    ///
    /// The decision is `tenta-security`'s. This function's whole contribution is assembling the
    /// list, which is why the refusal it returns is that crate's refusal and not a paraphrase.
    fn admit_isolation_with(&self, candidate: Option<&SecurityContext>) -> SchedulerResult<()> {
        let mut ordered: Vec<&SeatedMember> = self.seated.values().collect();
        ordered.sort_by_key(|entry| entry.slot);
        let mut contexts: Vec<&SecurityContext> =
            ordered.iter().map(|entry| entry.member.context()).collect();
        if let Some(context) = candidate {
            contexts.push(context);
        }
        admit_isolation(&self.isolation, &contexts, self.cross_tenant)
            .map_err(SchedulerRefusal::from)
    }
}
