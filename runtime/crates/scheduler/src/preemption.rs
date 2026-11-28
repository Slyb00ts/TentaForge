// =============================================================================
// File: preemption.rs
// Description: Preemption of a stateful workload at a committed safe point, and the separate,
//              stateless path that retries from the region entry.
// Example: machine.observe_commit(&commit)?
// =============================================================================

//! Chapter 23: *preemption of a stateful workload happens only at a `CommittedSafePoint` written by
//! `StepCommit`. Preemption does not create a separate mechanism for saving state. A stateless
//! forward may be interrupted only at a declared backend safe point and is retried from the region
//! entry, because it publishes no logical state.*
//!
//! Two paths, one machine, and the shape of the API is the enforcement.
//!
//! **A stateful workload has exactly one way to be preempted.** [`PreemptionMachine::observe_commit`]
//! takes `&tenta_request_runtime::StepCommit` — a value only the request runtime can produce — and
//! it is the only function in this crate that produces a [`ResumePoint::CommittedSafePoint`]. There
//! is no `preempt()`, no flag and no method that takes a step number: preemption anywhere else is
//! not forbidden, it is unwritable.
//!
//! **Asking is not stopping.** [`PreemptionMachine::request_preemption`] moves the machine to
//! `Requested` and nothing else. [`PreemptionMachine::step_may_continue`] stays true until a commit
//! is observed, so the step that is running finishes.
//!
//! **The scheduler saves nothing.** The resume point is copied out of the commit's safe point: the
//! request, the step, the workload and the state versions the commit published. Everything a resume
//! needs was written by `TF-P02-019`'s transaction, and this crate adds no second record of it.
//!
//! **The stateless path publishes nothing.** [`ResumePoint::RegionEntry`] has no state versions and
//! [`ResumePoint::published_state_versions`] answers with an empty slice for it — not because a
//! field was left blank, but because the variant has no field to leave blank.

use crate::error::{OverflowSite, SchedulerRefusal, SchedulerResult};
use std::fmt;
use tenta_core_types::{RequestId, StateVersion, StepId};
use tenta_device::concurrency::{BatchMutationCapabilities, BatchMutationSafePoint};
use tenta_ir::RegionId;
use tenta_request_runtime::{StatefulWorkloadKind, StepCommit};
use tenta_state::identity::StateId;

/// Which kind of workload the machine is driving.
///
/// One enum rather than two machines, because the two refusals that matter are each about calling
/// the *other* path's entry point, and two machines would have no way to refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Decode, a prefill chunk or a solver iteration: it publishes logical state and commits.
    Stateful(StatefulWorkloadKind),
    /// A forward with no autoregressive state — an encoder, an embedding, a reranker.
    Stateless,
}

/// Where work resumes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResumePoint {
    /// The committed safe point of a stateful step, restated exactly as the commit wrote it.
    CommittedSafePoint {
        request: RequestId,
        step: StepId,
        workload: StatefulWorkloadKind,
        versions: Vec<(StateId, StateVersion)>,
    },
    /// The entry of the region. There is no state version here because a stateless forward
    /// published none.
    RegionEntry(RegionId),
}

impl ResumePoint {
    /// The logical state versions this resume point stands on.
    ///
    /// Empty for a stateless forward, and empty because the variant carries no list — not because
    /// one was left unfilled.
    #[must_use]
    pub fn published_state_versions(&self) -> &[(StateId, StateVersion)] {
        match self {
            Self::CommittedSafePoint { versions, .. } => versions,
            Self::RegionEntry(_) => &[],
        }
    }
}

/// Where the machine is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PreemptionState {
    /// Nothing has been asked.
    Running,
    /// A preemption has been asked for and the step is still running.
    Requested,
    /// The work has stopped and can be resumed.
    Preempted,
}

impl PreemptionState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Requested => "requested",
            Self::Preempted => "preempted",
        }
    }
}

impl fmt::Display for PreemptionState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What observing a point did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreemptionOutcome {
    /// Nothing was asked for, so the work carries on.
    StepContinues,
    /// The work stopped here.
    Preempted(ResumePoint),
}

/// The preemption machine for one piece of work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreemptionMachine {
    request: RequestId,
    workload: WorkloadKind,
    state: PreemptionState,
    resume: Option<ResumePoint>,
    attempts: u32,
}

impl PreemptionMachine {
    #[must_use]
    pub const fn running(request: RequestId, workload: WorkloadKind) -> Self {
        Self {
            request,
            workload,
            state: PreemptionState::Running,
            resume: None,
            attempts: 1,
        }
    }

    #[must_use]
    pub const fn state(&self) -> PreemptionState {
        self.state
    }

    #[must_use]
    pub const fn workload(&self) -> WorkloadKind {
        self.workload
    }

    /// How many times the work has been started. A stateless retry increments it.
    #[must_use]
    pub const fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Whether the step that is running may keep running.
    ///
    /// Asking for a preemption does not make this false. That is the whole of chapter 23's rule:
    /// the request is a signal, and the step ends where the workload ends it.
    #[must_use]
    pub const fn step_may_continue(&self) -> bool {
        !matches!(self.state, PreemptionState::Preempted)
    }

    /// Asks for a preemption. Idempotent, and it stops nothing.
    pub const fn request_preemption(&mut self) -> PreemptionState {
        if matches!(self.state, PreemptionState::Running) {
            self.state = PreemptionState::Requested;
        }
        self.state
    }

    /// Where the work resumes, once it has been preempted.
    pub fn resume_point(&self) -> SchedulerResult<&ResumePoint> {
        self.resume.as_ref().ok_or(SchedulerRefusal::NotPreempted)
    }

    /// Observes a committed step, which is the only place a stateful workload may be preempted.
    ///
    /// The commit is the argument, so there is no path that preempts on a safe point nobody wrote,
    /// and the resume point is copied out of it rather than assembled here.
    pub fn observe_commit(&mut self, commit: &StepCommit) -> SchedulerResult<PreemptionOutcome> {
        let WorkloadKind::Stateful(_) = self.workload else {
            return Err(SchedulerRefusal::StatelessWorkloadHasNoCommittedSafePoint);
        };
        if commit.request() != self.request {
            return Err(SchedulerRefusal::SafePointForAnotherRequest);
        }
        if !matches!(self.state, PreemptionState::Requested) {
            return Ok(PreemptionOutcome::StepContinues);
        }
        let safe_point = commit.safe_point();
        let resume = ResumePoint::CommittedSafePoint {
            request: safe_point.request(),
            step: safe_point.step(),
            workload: safe_point.workload(),
            versions: safe_point.logical_state_versions().to_vec(),
        };
        self.state = PreemptionState::Preempted;
        self.resume = Some(resume.clone());
        Ok(PreemptionOutcome::Preempted(resume))
    }

    /// Interrupts a stateless forward at a safe point the backend declared.
    ///
    /// It refuses three things: a stateful workload, which has its own path; a point the backend
    /// did not declare; and a committed safe point, which a workload that publishes no logical
    /// state does not have.
    pub fn interrupt_stateless(
        &mut self,
        at: BatchMutationSafePoint,
        capabilities: &BatchMutationCapabilities,
        region: RegionId,
    ) -> SchedulerResult<PreemptionOutcome> {
        if matches!(self.workload, WorkloadKind::Stateful(_)) {
            return Err(SchedulerRefusal::StatefulPreemptionNeedsCommittedSafePoint);
        }
        if matches!(at, BatchMutationSafePoint::CommittedSafePoint) {
            return Err(SchedulerRefusal::StatelessWorkloadHasNoCommittedSafePoint);
        }
        if !capabilities.safe_points.contains(&at) {
            return Err(SchedulerRefusal::BackendSafePointNotDeclared);
        }
        if !matches!(self.state, PreemptionState::Requested) {
            return Ok(PreemptionOutcome::StepContinues);
        }
        let resume = ResumePoint::RegionEntry(region);
        self.state = PreemptionState::Preempted;
        self.resume = Some(resume.clone());
        Ok(PreemptionOutcome::Preempted(resume))
    }

    /// Restarts a preempted stateless forward from its region entry.
    ///
    /// The region comes from the resume point rather than from the caller, so a retry cannot start
    /// somewhere the interruption did not name.
    pub fn retry_stateless(&mut self) -> SchedulerResult<RegionId> {
        if matches!(self.workload, WorkloadKind::Stateful(_)) {
            return Err(SchedulerRefusal::StatefulPreemptionNeedsCommittedSafePoint);
        }
        let ResumePoint::RegionEntry(region) = self.resume_point()? else {
            return Err(SchedulerRefusal::NotPreempted);
        };
        let region = *region;
        self.attempts = self
            .attempts
            .checked_add(1)
            .ok_or(SchedulerRefusal::Overflow {
                site: OverflowSite::IdentityCounter,
            })?;
        self.state = PreemptionState::Running;
        self.resume = None;
        Ok(region)
    }
}
