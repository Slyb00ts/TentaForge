// =============================================================================
// File: runtime.rs
// Description: Chapter 28.2's `CollectiveRuntime`, and the reference CPU implementation of it.
//              Communicator lifecycle lives here; fencing is borrowed from the transport.
// Example: let ticket = runtime.execute(operation)?;
// =============================================================================

use crate::communicator::Communicator;
use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::execute::execute_schedule;
use crate::limits::CollectiveLimits;
use crate::ops::{CollectiveOp, CollectiveTicket};
use crate::rank::{CollectiveEndpoint, MemberSet};
use crate::schedule::ReductionSchedule;
use crate::topology::{GroupWidth, Topology};
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use tenta_ir::identity::CommunicatorId;
use tenta_transport::plane::{ControlEpoch, ControlGate};

/// Chapter 28.2's contract, verbatim in shape.
///
/// `create_communicator` takes the members and nothing else, which is why a runtime has to be told
/// how it shapes a group before it is asked to make one — see [`TopologyPlan`].
pub trait CollectiveRuntime: Send + Sync {
    /// Builds a communicator over these endpoints, at this runtime's current control epoch.
    fn create_communicator(&self, members: &[CollectiveEndpoint])
    -> CollectiveResult<Communicator>;

    /// Runs one collective and returns its receipt.
    fn execute(&self, operation: CollectiveOp) -> CollectiveResult<CollectiveTicket>;
}

/// How a runtime shapes a new communicator's topology.
///
/// Declared, never inferred. The card makes the reduction order a function of the topology and
/// `ADR-0002` makes a changed reduction order a changed answer, so a runtime that guessed a shape
/// from a member count would be changing model output by configuration accident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyPlan {
    /// One group: fold in rank order.
    Flat,
    /// Two levels: `ranks_per_group` ranks folded together, then the group leaders folded.
    ///
    /// Refused at communicator creation when the member count is not a multiple of the group size,
    /// rather than rounded into a shape nobody asked for.
    Hierarchical { ranks_per_group: u32 },
}

impl TopologyPlan {
    /// The topology this plan gives a member set, or a refusal.
    pub fn topology(self, members: &MemberSet) -> CollectiveResult<Topology> {
        match self {
            Self::Flat => Topology::flat(members),
            Self::Hierarchical { ranks_per_group } => {
                let inner = GroupWidth::new(ranks_per_group)?;
                let count = members.len();
                if ranks_per_group == 0 || !count.is_multiple_of(ranks_per_group) {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::TopologyExtentMismatch {
                            product: u64::from(ranks_per_group),
                            members: u64::from(count),
                        },
                    ));
                }
                let outer = GroupWidth::new(count / ranks_per_group)?;
                Topology::new(&[inner, outer], members)
            }
        }
    }
}

/// The communicators one runtime holds, and the identity counter that names them.
///
/// Not `RuntimeState`: `tenta_executor::runtime` already has a private struct of that name holding
/// something else entirely. Both are private and can never meet, which is exactly why the gate
/// cannot see the collision and why it was renamed by hand.
#[derive(Debug, Default)]
struct CommunicatorRegistry {
    next_id: u32,
    communicators: BTreeMap<u32, Communicator>,
}

/// The reference CPU implementation of chapter 28.2.
///
/// It is the card's "reference execution on the CPU": it gives every collective its exact semantics
/// and its exact order of summation, on one process, so that a device implementation has something
/// to be compared against. It is **not** a multi-device runtime and does not pretend to be — see
/// this card's evidence for what it deliberately does not do.
#[derive(Debug)]
pub struct ReferenceCollectiveRuntime {
    limits: CollectiveLimits,
    plan: TopologyPlan,
    gate: Mutex<ControlGate>,
    state: Mutex<CommunicatorRegistry>,
}

impl ReferenceCollectiveRuntime {
    /// Builds a runtime over a control gate.
    ///
    /// The gate is the transport's. Fencing, epochs and the local node identity are decided there
    /// and read here; this crate does not keep a second copy of any of them.
    #[must_use]
    pub fn new(limits: CollectiveLimits, plan: TopologyPlan, gate: ControlGate) -> Self {
        Self {
            limits,
            plan,
            gate: Mutex::new(gate),
            state: Mutex::new(CommunicatorRegistry::default()),
        }
    }

    #[must_use]
    pub const fn limits(&self) -> &CollectiveLimits {
        &self.limits
    }

    /// Runs `action` against the control gate.
    ///
    /// A poisoned lock is not an error condition here: the guard is taken back rather than turned
    /// into a refusal, because a panic in another thread says nothing about whether this epoch is
    /// fenced. That is the same choice `tenta-transport` makes with its registration table.
    fn with_gate<T>(&self, action: impl FnOnce(&ControlGate) -> T) -> T {
        let guard = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        action(&guard)
    }

    fn with_state<T>(&self, action: impl FnOnce(&mut CommunicatorRegistry) -> T) -> T {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        action(&mut guard)
    }

    /// Applies a control decision to the gate this runtime reads fencing from.
    ///
    /// It is the transport's `apply`, and its monotonic-epoch refusal is the transport's too.
    pub fn apply_control(
        &self,
        message: &tenta_transport::plane::ControlMessage,
        now: tenta_transport::plane::LogicalTime,
    ) -> CollectiveResult<()> {
        let mut guard = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        guard.apply(message, now)?;
        Ok(())
    }

    /// The communicator this runtime holds under an id, refusing an unknown one.
    pub fn communicator(&self, id: CommunicatorId) -> CollectiveResult<Communicator> {
        self.with_state(|state| {
            state.communicators.get(&id.get()).cloned().ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::UnknownCommunicator {
                    communicator: id.get(),
                })
            })
        })
    }

    /// Retires a communicator because membership changed, and publishes its replacement.
    ///
    /// The card's rule, carried out literally: the old communicator is **invalidated**, and the new
    /// membership is a new communicator at a strictly newer epoch. Nothing is repaired in flight,
    /// and an operation still holding the old id gets `CommunicatorInvalidated` rather than a result
    /// computed over a group that no longer exists.
    ///
    /// **The successor is built before the predecessor is retired**, corrected 2026-08-24. Until
    /// then `old.invalidate(epoch)` ran first, so a refusal from `next_id` or `Communicator::new`
    /// left the group with a retired communicator and no replacement — a mutate-then-refuse of the
    /// same shape as the two this crate fixed on the same day.
    pub fn change_membership(
        &self,
        retiring: CommunicatorId,
        members: &[CollectiveEndpoint],
        epoch: ControlEpoch,
    ) -> CollectiveResult<Communicator> {
        let member_set = MemberSet::new(members, &self.limits)?;
        let topology = self.plan.topology(&member_set)?;
        self.with_state(|state| {
            if !state.communicators.contains_key(&retiring.get()) {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::UnknownCommunicator {
                        communicator: retiring.get(),
                    },
                ));
            }
            // Everything that can refuse happens on the candidate first. Only a complete successor
            // reaches the two mutations below, and neither of those can fail.
            let id = next_id_candidate(state)?;
            let communicator = Communicator::new(id, member_set, topology, epoch)?;
            let Some(old) = state.communicators.get_mut(&retiring.get()) else {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::UnknownCommunicator {
                        communicator: retiring.get(),
                    },
                ));
            };
            old.invalidate(epoch)?;
            state.next_id = id.get();
            state.communicators.insert(id.get(), communicator.clone());
            Ok(communicator)
        })
    }

    /// Builds the canonical schedule an operation would run under, without running it.
    ///
    /// Exposed because the schedule is the artefact this card is judged on: a caller — or a test —
    /// has to be able to take its hash and compare it against another topology's without executing
    /// anything.
    pub fn schedule_for(&self, operation: &CollectiveOp) -> CollectiveResult<ReductionSchedule> {
        let communicator = self.communicator(operation.communicator())?;
        ReductionSchedule::canonical(
            &communicator,
            operation.kind(),
            operation.reduction(),
            operation.root(),
            operation.shape(),
        )
    }
}

fn next_id(state: &mut CommunicatorRegistry) -> CollectiveResult<CommunicatorId> {
    let id = next_id_candidate(state)?;
    state.next_id = id.get();
    Ok(id)
}

/// The next id **without** consuming it, so a caller that may still refuse does not burn one.
fn next_id_candidate(state: &CommunicatorRegistry) -> CollectiveResult<CommunicatorId> {
    let raw = state
        .next_id
        .checked_add(1)
        .ok_or_else(|| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
    Ok(CommunicatorId::new(raw))
}

impl CollectiveRuntime for ReferenceCollectiveRuntime {
    fn create_communicator(
        &self,
        members: &[CollectiveEndpoint],
    ) -> CollectiveResult<Communicator> {
        let member_set = MemberSet::new(members, &self.limits)?;
        let topology = self.plan.topology(&member_set)?;
        let epoch = self.with_gate(ControlGate::applied_epoch);
        self.with_state(|state| {
            let id = next_id(state)?;
            let communicator = Communicator::new(id, member_set, topology, epoch)?;
            state.communicators.insert(id.get(), communicator.clone());
            Ok(communicator)
        })
    }

    /// **Check and use happen inside one lock window**, corrected 2026-08-24.
    ///
    /// Until then this called `self.communicator(id)`, which takes the state mutex, *clones* and
    /// releases; every check then ran against a detached copy while `change_membership` mutated
    /// the registry's. The trait is published `Send + Sync`, so concurrent use is the contract, and
    /// the doc on `change_membership` promises an operation holding a retired id gets
    /// `CommunicatorInvalidated` rather than a result computed over a group that no longer exists.
    /// That promise needs the communicator that is checked and the communicator that is reduced
    /// over to be the same object, so the registry lock is held for the whole operation.
    ///
    /// Lock order is gate, then state. Nothing in this file takes them the other way round.
    fn execute(&self, operation: CollectiveOp) -> CollectiveResult<CollectiveTicket> {
        let gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        self.with_state(|state| {
            let communicator = state
                .communicators
                .get(&operation.communicator().get())
                .ok_or_else(|| {
                    CollectiveError::new(CollectiveErrorKind::UnknownCommunicator {
                        communicator: operation.communicator().get(),
                    })
                })?;
            // Every refusal of the public entry point, in its documented order, on this object —
            // taken before the schedule is built, so a fenced or retired communicator never gets
            // one made for it.
            crate::execute::check_admission(communicator, &gate, &self.limits, &operation)?;
            let schedule = ReductionSchedule::canonical(
                communicator,
                operation.kind(),
                operation.reduction(),
                operation.root(),
                operation.shape(),
            )?;
            let outputs =
                execute_schedule(communicator, &gate, &self.limits, &schedule, &operation)?;
            Ok(CollectiveTicket::new(
                operation.kind(),
                communicator.id(),
                communicator.epoch(),
                schedule.content_hash().clone(),
                operation.shape(),
                communicator.members().len(),
                schedule.combine_steps(),
                outputs,
            ))
        })
    }
}
