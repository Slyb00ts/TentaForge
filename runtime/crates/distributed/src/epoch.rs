// =============================================================================
// File: epoch.rs
// Description: The ten-step protocol as a state machine, and the two states that are not one state.
// Example: machine.quiesce()?; machine.fence(&mut medium)?; machine.close_final_delta(&set)?;
// =============================================================================

//! Chapter 29 step 3 and step 5 are two decisions, and collapsing them into one is the shortest
//! path to two writers.
//!
//! **`Quiescing` refuses new steps and lets one already-admitted final commit finish.** That is
//! useful and it is *not* evidence that no writer remains — there is, by construction, possibly one
//! left. [`HandoffEpochMachine::check_no_writers`] therefore refuses in `Quiescing`, and the refusal
//! has its own name so that a caller cannot mistake it for a transport failure.
//!
//! **`Fenced` refuses every write, commit and callback of the old epoch**, and only a *durable*
//! fence closes the final delta. The durability is not a flag: [`HandoffEpochMachine::fence`] writes
//! the fence record through a [`BlockStore`] and crosses a barrier, and
//! [`HandoffEpochMachine::close_final_delta`] reads the record **back off the medium** before it
//! agrees that the delta is closed. A machine whose medium lost the record refuses.
//!
//! ## The transition table is data
//!
//! [`HandoffPhase::may_advance_to`] is one table. Every legal edge is in it and nothing else is,
//! `phase_transition_table_reaches_published_and_cancels_only_before_the_fence` walks it, and the
//! phase code in the fence record is read back through [`HandoffPhase::from_code`], so an unknown
//! code is [`HandoffErrorKind::UnknownEpochState`] rather than a default.
//!
//! The table is not advice: [`HandoffEpochMachine::check_phase`] is a precondition of the import
//! transaction and of the owner compare-and-swap, so neither can be reached from a machine that
//! skipped a step.

use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::identity::HandoffEpoch;
use crate::versions::StateVersionSet;
use tenta_core_types::RequestId;
use tenta_state::tiering::persistent::BlockStore;
use tenta_transport::plane::{ControlGate, TransportNodeId};

/// How far one handoff has got.
///
/// The ten steps of chapter 29, plus the cancellation that is legal only before the fence. Closed,
/// and every value has a wire code so a durable record can name one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HandoffPhase {
    /// Step 1: the target reserved resources and holds a handoff epoch.
    Reserved,
    /// Step 2: versioned blocks are streaming as unpublished preparation.
    Preparing,
    /// Step 3: the old writer refuses new steps; one admitted final commit may still finish.
    Quiescing,
    /// Step 4: the old writer's final authorized commit is durable and its set is reported.
    FinalCommitted,
    /// Step 5: the old epoch is fenced, durably.
    Fenced,
    /// Step 6: the final delta for exactly that set is closed.
    DeltaClosed,
    /// Step 7: the target verified both sets, the head, the claims and the durability.
    Verified,
    /// Step 8: the import commit and the imported head are installed.
    Imported,
    /// Step 9a: the durability proof exists for the exact body.
    Proven,
    /// Step 9b and 10: the owner record is published and decode may start.
    Published,
    /// Cancelled through the epoch state machine. Legal only before [`Self::Fenced`].
    Cancelled,
}

impl HandoffPhase {
    /// Every phase, in the order chapter 29 lists them, with the cancellation last.
    pub const ALL: [Self; 11] = [
        Self::Reserved,
        Self::Preparing,
        Self::Quiescing,
        Self::FinalCommitted,
        Self::Fenced,
        Self::DeltaClosed,
        Self::Verified,
        Self::Imported,
        Self::Proven,
        Self::Published,
        Self::Cancelled,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reserved => "reserved",
            Self::Preparing => "preparing",
            Self::Quiescing => "quiescing",
            Self::FinalCommitted => "final-committed",
            Self::Fenced => "fenced",
            Self::DeltaClosed => "delta-closed",
            Self::Verified => "verified",
            Self::Imported => "imported",
            Self::Proven => "proven",
            Self::Published => "published",
            Self::Cancelled => "cancelled",
        }
    }

    /// The wire code, for a durable record.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Reserved => 0,
            Self::Preparing => 1,
            Self::Quiescing => 2,
            Self::FinalCommitted => 3,
            Self::Fenced => 4,
            Self::DeltaClosed => 5,
            Self::Verified => 6,
            Self::Imported => 7,
            Self::Proven => 8,
            Self::Published => 9,
            Self::Cancelled => 10,
        }
    }

    /// The phase a wire code names, or a refusal. Never a default.
    pub fn from_code(code: u32) -> HandoffResult<Self> {
        Self::ALL
            .get(code as usize)
            .copied()
            .ok_or_else(|| HandoffError::new(HandoffErrorKind::UnknownEpochState { code }))
    }

    /// The transition table, and the only one.
    ///
    /// Cancellation is reachable from every phase strictly before [`Self::Fenced`] and from none
    /// at or after it, which is chapter 29's "before `Fenced` the handoff may be cancelled only
    /// through the epoch state machine; after `Fenced` the old writer is never reactivated".
    #[must_use]
    pub const fn may_advance_to(self, next: Self) -> bool {
        match (self, next) {
            (Self::Reserved, Self::Preparing)
            | (Self::Preparing, Self::Quiescing)
            | (Self::Quiescing, Self::FinalCommitted)
            | (Self::FinalCommitted, Self::Fenced)
            | (Self::Fenced, Self::DeltaClosed)
            | (Self::DeltaClosed, Self::Verified)
            | (Self::Verified, Self::Imported)
            | (Self::Imported, Self::Proven)
            | (Self::Proven, Self::Published) => true,
            (Self::Reserved | Self::Preparing | Self::Quiescing, Self::Cancelled) => true,
            // Everything else, spelled out rather than left to a wildcard over the pair: a phase
            // may not skip a step, may not go back, and may not be cancelled once fenced.
            (
                Self::Reserved
                | Self::Preparing
                | Self::Quiescing
                | Self::FinalCommitted
                | Self::Fenced
                | Self::DeltaClosed
                | Self::Verified
                | Self::Imported
                | Self::Proven
                | Self::Published
                | Self::Cancelled,
                _,
            ) => false,
        }
    }

    /// Whether the old writer may still admit a **new** step in this phase.
    #[must_use]
    pub const fn admits_new_steps(self) -> bool {
        matches!(self, Self::Reserved | Self::Preparing)
    }

    /// Whether the fence has been reached, so every write, commit and callback of the old epoch is
    /// refused.
    #[must_use]
    pub const fn is_fenced(self) -> bool {
        matches!(
            self,
            Self::Fenced
                | Self::DeltaClosed
                | Self::Verified
                | Self::Imported
                | Self::Proven
                | Self::Published
        )
    }
}

/// What the old writer is trying to do when the fence refuses it.
///
/// Three named acts rather than one, because chapter 29 names three and the card asks for three
/// refusals: a write, a commit and a callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OldEpochAct {
    Write,
    Commit,
    Callback,
}

impl OldEpochAct {
    pub const ALL: [Self; 3] = [Self::Write, Self::Commit, Self::Callback];

    #[must_use]
    const fn refusal(self) -> HandoffErrorKind {
        match self {
            Self::Write => HandoffErrorKind::WriteFromFencedEpoch,
            Self::Commit => HandoffErrorKind::CommitFromFencedEpoch,
            Self::Callback => HandoffErrorKind::CallbackFromFencedEpoch,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Write => "write",
            Self::Commit => "commit",
            Self::Callback => "callback",
        }
    }
}

/// The name the durable fence record lives under on the medium.
#[must_use]
pub fn fence_record_name(request: RequestId, epoch: HandoffEpoch) -> String {
    format!("handoff-fence-{}-{}", request.get(), epoch.get())
}

/// One handoff's epoch state machine, for one request.
///
/// It holds no clock. Chapter 30: correctness rests on fencing tokens bound to an epoch, and lease
/// deadlines only trigger recovery — so nothing here compares wall time, and a fence that has been
/// written is a fence whether or not the old writer has heard about it.
#[derive(Debug)]
pub struct HandoffEpochMachine {
    request: RequestId,
    epoch: HandoffEpoch,
    phase: HandoffPhase,
    /// The steps the old writer admitted before the switch to `Quiescing`. Exactly these may still
    /// produce a final commit.
    admitted_in_flight: Vec<u64>,
    /// The set the old writer reported at its final commit. The final delta is closed for exactly
    /// this set and no other.
    final_set: Option<StateVersionSet>,
}

impl HandoffEpochMachine {
    /// Step 1: the target reserved resources and holds this epoch.
    #[must_use]
    pub const fn reserved(request: RequestId, epoch: HandoffEpoch) -> Self {
        Self {
            request,
            epoch,
            phase: HandoffPhase::Reserved,
            admitted_in_flight: Vec::new(),
            final_set: None,
        }
    }

    /// Rebuilds a machine at a phase the caller establishes.
    ///
    /// **The limitation, written down.** No durable record in this crate carries a phase — the only
    /// epoch artifact on a medium is the fence record, and chapter 28 puts control-plane epoch state
    /// in a replicated store this card declares out of scope. So the phase comes from the caller,
    /// and the two members a running machine accumulates do not: a machine rebuilt at
    /// [`HandoffPhase::Fenced`] holds no admitted steps and no reported set, and therefore cannot
    /// close its final delta ([`Self::close_final_delta`] answers `MissingComponent`). That is
    /// fail-closed and it is not resumption.
    #[must_use]
    pub const fn resumed(request: RequestId, epoch: HandoffEpoch, phase: HandoffPhase) -> Self {
        Self {
            request,
            epoch,
            phase,
            admitted_in_flight: Vec::new(),
            final_set: None,
        }
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn epoch(&self) -> HandoffEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn phase(&self) -> HandoffPhase {
        self.phase
    }

    #[must_use]
    pub fn final_state_versions(&self) -> Option<&StateVersionSet> {
        self.final_set.as_ref()
    }

    /// Refuses unless this machine is for `request` and stands at exactly `expected`.
    ///
    /// The ordering `DeltaClosed → Verified → Imported → Proven → Published` was enforced only
    /// while a caller drove the machine: [`HandoffPhase::may_advance_to`] is a closed table and
    /// nothing consulted it. The import transaction and the owner compare-and-swap now do, so a
    /// caller that skipped a step has to present a machine that skipped it too — and the phase a
    /// machine can reach is bounded by the table, whose only route past [`HandoffPhase::Fenced`]
    /// runs through a durable fence read back off the medium.
    pub fn check_phase(&self, request: RequestId, expected: HandoffPhase) -> HandoffResult<()> {
        if self.request != request {
            return Err(HandoffError::new(
                HandoffErrorKind::SourceHeadForAnotherRequest,
            ));
        }
        if self.phase != expected {
            return Err(HandoffError::new(
                HandoffErrorKind::IllegalEpochTransition {
                    from: self.phase.as_str(),
                    to: expected.as_str(),
                },
            ));
        }
        Ok(())
    }

    fn advance(&mut self, next: HandoffPhase) -> HandoffResult<()> {
        if !self.phase.may_advance_to(next) {
            return Err(HandoffError::new(
                HandoffErrorKind::IllegalEpochTransition {
                    from: self.phase.as_str(),
                    to: next.as_str(),
                },
            ));
        }
        self.phase = next;
        Ok(())
    }

    /// Step 2: versioned blocks may stream as unpublished preparation.
    pub fn begin_preparation(&mut self) -> HandoffResult<()> {
        self.advance(HandoffPhase::Preparing)
    }

    /// Admits one step of the old writer. Refused once the switch to `Quiescing` has happened.
    ///
    /// The step is remembered, because chapter 29 lets *an already admitted* final commit finish
    /// and a machine that did not know which steps were admitted could not tell one from a new one.
    pub fn admit_step(&mut self, step: u64) -> HandoffResult<()> {
        if !self.phase.admits_new_steps() {
            return Err(HandoffError::new(
                HandoffErrorKind::NewStepRefusedWhileQuiescing,
            ));
        }
        if !self.admitted_in_flight.contains(&step) {
            self.admitted_in_flight.push(step);
        }
        Ok(())
    }

    /// Step 3: the old writer stops taking new steps.
    pub fn quiesce(&mut self) -> HandoffResult<()> {
        self.advance(HandoffPhase::Quiescing)
    }

    /// Whether no writer remains.
    ///
    /// **`Quiescing` is not that proof.** An admitted in-flight final commit may still be running,
    /// which is precisely why chapter 29 makes the two states distinct. Only a durable fence
    /// answers yes.
    pub fn check_no_writers(&self) -> HandoffResult<()> {
        if self.phase.is_fenced() {
            return Ok(());
        }
        if self.phase == HandoffPhase::Quiescing || self.phase == HandoffPhase::FinalCommitted {
            return Err(HandoffError::new(
                HandoffErrorKind::QuiescingIsNotProofOfNoWriters,
            ));
        }
        Err(HandoffError::new(
            HandoffErrorKind::IllegalEpochTransition {
                from: self.phase.as_str(),
                to: HandoffPhase::Fenced.as_str(),
            },
        ))
    }

    /// Step 4: the old writer's final authorized commit, for a step it admitted before quiescing.
    ///
    /// `authorized` is the answer of the live check chapter 33 requires **again** at the final
    /// commit. When it is false the handoff keeps the last previously committed set: the machine
    /// stays in `Quiescing`, the caller is told why, and nothing is reported.
    pub fn final_commit(
        &mut self,
        step: u64,
        authorized: bool,
        set: StateVersionSet,
    ) -> HandoffResult<()> {
        if self.phase != HandoffPhase::Quiescing {
            return Err(HandoffError::new(
                HandoffErrorKind::IllegalEpochTransition {
                    from: self.phase.as_str(),
                    to: HandoffPhase::FinalCommitted.as_str(),
                },
            ));
        }
        if !self.admitted_in_flight.contains(&step) {
            return Err(HandoffError::new(
                HandoffErrorKind::FinalCommitNotAdmittedBeforeQuiescing,
            ));
        }
        if !authorized {
            return Err(HandoffError::new(
                HandoffErrorKind::FinalCommitNotAuthorized,
            ));
        }
        self.final_set = Some(set);
        self.advance(HandoffPhase::FinalCommitted)
    }

    /// Step 5: fence the old epoch, durably.
    ///
    /// The record is written and a barrier is crossed before the phase moves. A medium that refuses
    /// leaves the machine in `FinalCommitted`, which is the honest state: the fence did not happen.
    pub fn fence<S: BlockStore>(&mut self, medium: &mut S) -> HandoffResult<()> {
        if self.phase != HandoffPhase::FinalCommitted {
            return Err(HandoffError::new(
                HandoffErrorKind::IllegalEpochTransition {
                    from: self.phase.as_str(),
                    to: HandoffPhase::Fenced.as_str(),
                },
            ));
        }
        let name = fence_record_name(self.request, self.epoch);
        let mut body = Vec::with_capacity(24);
        body.extend_from_slice(&self.request.get().to_be_bytes());
        body.extend_from_slice(&self.epoch.get().to_be_bytes());
        body.extend_from_slice(&u64::from(HandoffPhase::Fenced.code()).to_be_bytes());
        medium.publish(&name, &body)?;
        medium.barrier()?;
        self.phase = HandoffPhase::Fenced;
        Ok(())
    }

    /// Whether the fence for this epoch is on the medium.
    ///
    /// Reads the record back rather than trusting the phase field. A flag says what this process
    /// believes; the record says what a reopened process would find. The phase code in the record
    /// goes through [`HandoffPhase::from_code`], so a record naming a code this build does not know
    /// is [`HandoffErrorKind::UnknownEpochState`] rather than "not fenced".
    pub fn fence_is_durable<S: BlockStore>(&self, medium: &S) -> HandoffResult<bool> {
        let name = fence_record_name(self.request, self.epoch);
        let Some(bytes) = medium.read(&name)? else {
            return Ok(false);
        };
        if bytes.len() != 24 {
            return Err(HandoffError::new(HandoffErrorKind::RecordCorrupt { name }));
        }
        let mut field = [0_u8; 8];
        field.copy_from_slice(bytes.get(0..8).unwrap_or(&[0_u8; 8]));
        let request = u64::from_be_bytes(field);
        field.copy_from_slice(bytes.get(8..16).unwrap_or(&[0_u8; 8]));
        let epoch = u64::from_be_bytes(field);
        field.copy_from_slice(bytes.get(16..24).unwrap_or(&[0_u8; 8]));
        let code = u32::try_from(u64::from_be_bytes(field))
            .map_err(|_| HandoffError::new(HandoffErrorKind::WireArithmeticOverflow))?;
        let phase = HandoffPhase::from_code(code)?;
        Ok(request == self.request.get()
            && epoch == self.epoch.get()
            && phase == HandoffPhase::Fenced)
    }

    /// Refuses one act of the old epoch once it has been fenced.
    ///
    /// The refusal is the control gate's decision, not a second implementation of it: the token is
    /// built from this handoff's epoch and handed to
    /// [`ControlGate::check_not_fenced`]. What this adds is *which* act was refused, because
    /// chapter 29 names three and a caller reporting "fenced" for all three would lose that.
    pub fn check_old_epoch_act(
        &self,
        gate: &ControlGate,
        holder: TransportNodeId,
        act: OldEpochAct,
    ) -> HandoffResult<()> {
        match gate.check_not_fenced(self.epoch.fencing_token(holder)) {
            Ok(()) => {
                if self.phase.is_fenced() {
                    Err(HandoffError::new(act.refusal()))
                } else {
                    Ok(())
                }
            }
            Err(transport) => Err(HandoffError::new(act.refusal()).with_cause(transport)),
        }
    }

    /// Step 6: close the final delta for exactly the reported set.
    ///
    /// Refused before the fence is **durable**, and refused for any set other than the one the old
    /// writer reported at its final commit.
    pub fn close_final_delta<S: BlockStore>(
        &mut self,
        medium: &S,
        delta_for: &StateVersionSet,
    ) -> HandoffResult<()> {
        if self.phase != HandoffPhase::Fenced || !self.fence_is_durable(medium)? {
            return Err(HandoffError::new(
                HandoffErrorKind::FinalDeltaBeforeDurableFence,
            ));
        }
        let Some(reported) = self.final_set.as_ref() else {
            return Err(HandoffError::new(HandoffErrorKind::MissingComponent {
                component: crate::error::HandoffComponent::StateVersionSet,
            }));
        };
        reported.check_same_set(delta_for)?;
        self.advance(HandoffPhase::DeltaClosed)
    }

    /// Step 7: the target's verification passed.
    pub fn verified(&mut self) -> HandoffResult<()> {
        self.advance(HandoffPhase::Verified)
    }

    /// Step 8: the import commit and the imported head are installed.
    pub fn imported(&mut self) -> HandoffResult<()> {
        self.advance(HandoffPhase::Imported)
    }

    /// Step 9a: the durability proof exists.
    pub fn proven(&mut self) -> HandoffResult<()> {
        self.advance(HandoffPhase::Proven)
    }

    /// Step 9b and 10: the owner record is published.
    pub fn published(&mut self) -> HandoffResult<()> {
        self.advance(HandoffPhase::Published)
    }

    /// Cancels the handoff. Legal only before the fence.
    pub fn cancel(&mut self) -> HandoffResult<()> {
        if self.phase.is_fenced() {
            return Err(HandoffError::new(HandoffErrorKind::CancellationAfterFence));
        }
        self.advance(HandoffPhase::Cancelled)
    }
}
