// =============================================================================
// File: payload.rs
// Description: The four payloads and the normative table of what each may and may not carry.
// Example: payload.variant().rules().transitions
// =============================================================================

//! Chapter 21.2 states the conflict rules as a table, so they are a table here, and the table is
//! the only place they exist. The verifier reads it; nothing restates it.
//!
//! | payload | position | publications | transitions | output |
//! |---|---|---|---|---|
//! | `Decode`, `PrefillChunk`, `Solver`, `Flush` | advanced | allowed, 1:1 with the contracts | forbidden | as the workload says |
//! | `StateMaintenance` | unchanged | forbidden | at least one, unique `StateId` | always none |
//!
//! Two things keep the table honest. [`PayloadVariant::rules`] is an exhaustive match with no
//! wildcard, so a variant added without a rule does not compile. And
//! `payload_conflict_table_covers_every_variant` walks [`PayloadVariant::ALL`] and checks that each
//! entry is present exactly once and that [`StepCommitPayload::variant`] maps onto it — so a
//! variant added to the enum and forgotten in `ALL` fails a test rather than passing quietly.

use crate::canonical::CanonicalWriter;
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::{StatefulWorkloadKind, TokenId};
use crate::resume::{Checkpoint, CheckpointKind};
use std::fmt;
use tenta_state::encoding::NumericalRepresentationTransition;
use tenta_state::identity::StateRange;

/// Whether a commit moved the workload forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StepPositionAdvance {
    WorkloadAdvanced,
    UnchangedMaintenance,
}

impl StepPositionAdvance {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WorkloadAdvanced => "workload advanced",
            Self::UnchangedMaintenance => "unchanged maintenance",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::WorkloadAdvanced => 0,
            Self::UnchangedMaintenance => 1,
        }
    }

    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::WorkloadAdvanced),
            1 => Some(Self::UnchangedMaintenance),
            _ => None,
        }
    }
}

impl fmt::Display for StepPositionAdvance {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What the table says about one kind of list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ListRule {
    /// The list may be empty or not, and is checked against its contracts.
    Allowed,
    /// The list must be empty.
    Forbidden,
    /// The list must hold at least one entry.
    RequiredNonEmpty,
}

impl ListRule {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::Forbidden => "forbidden",
            Self::RequiredNonEmpty => "at least one",
        }
    }
}

impl fmt::Display for ListRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What the table says about output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputRule {
    /// The workload decides. A step may emit or not.
    ByWorkload,
    /// Never. Maintenance produced nothing to say.
    AlwaysAbsent,
}

impl OutputRule {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ByWorkload => "as the workload says",
            Self::AlwaysAbsent => "always absent",
        }
    }
}

impl fmt::Display for OutputRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One row of the conflict table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PayloadRules {
    pub position_advance: StepPositionAdvance,
    pub state_publications: ListRule,
    pub transitions: ListRule,
    pub output: OutputRule,
}

/// Which payload a commit carries, without carrying it.
///
/// Separate from [`StepCommitPayload`] so the table can be indexed and enumerated without building
/// a payload for each row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PayloadVariant {
    Decode,
    PrefillChunk,
    Solver,
    StateMaintenance,
    Flush,
}

impl PayloadVariant {
    pub const ALL: &'static [Self] = &[
        Self::Decode,
        Self::PrefillChunk,
        Self::Solver,
        Self::StateMaintenance,
        Self::Flush,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::PrefillChunk => "prefill chunk",
            Self::Solver => "solver",
            Self::StateMaintenance => "state maintenance",
            Self::Flush => "flush",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Decode => 0,
            Self::PrefillChunk => 1,
            Self::Solver => 2,
            Self::StateMaintenance => 3,
            Self::Flush => 4,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The row of the table for this variant.
    ///
    /// Exhaustive, no wildcard arm. A variant added to the enum without a row here does not
    /// compile, which is the strongest form the card asks for.
    #[must_use]
    pub const fn rules(self) -> PayloadRules {
        match self {
            Self::Decode | Self::PrefillChunk | Self::Solver | Self::Flush => PayloadRules {
                position_advance: StepPositionAdvance::WorkloadAdvanced,
                state_publications: ListRule::Allowed,
                transitions: ListRule::Forbidden,
                output: OutputRule::ByWorkload,
            },
            Self::StateMaintenance => PayloadRules {
                position_advance: StepPositionAdvance::UnchangedMaintenance,
                state_publications: ListRule::Forbidden,
                transitions: ListRule::RequiredNonEmpty,
                output: OutputRule::AlwaysAbsent,
            },
        }
    }

    /// The workload this variant belongs to, or nothing for maintenance.
    #[must_use]
    pub const fn workload(self) -> Option<StatefulWorkloadKind> {
        match self {
            Self::Decode => Some(StatefulWorkloadKind::Decode),
            Self::PrefillChunk => Some(StatefulWorkloadKind::PrefillChunk),
            Self::Solver => Some(StatefulWorkloadKind::Solver),
            Self::StateMaintenance => None,
            Self::Flush => Some(StatefulWorkloadKind::Flush),
        }
    }
}

impl fmt::Display for PayloadVariant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a decode step committed.
///
/// The tokens are the ones **accepted by verify**. A speculative proposal that was rejected leaves
/// no trace here; what it leaves is the deterministic advance of the RNG, which is in the
/// checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeStepPayload {
    accepted_tokens: Vec<TokenId>,
    rng: Checkpoint,
    sampler: Checkpoint,
    constraints: Checkpoint,
    speculation: Checkpoint,
    detokenizer: Checkpoint,
}

impl DecodeStepPayload {
    pub fn new(
        accepted_tokens: Vec<TokenId>,
        rng: Checkpoint,
        sampler: Checkpoint,
        constraints: Checkpoint,
        speculation: Checkpoint,
        detokenizer: Checkpoint,
    ) -> StepCommitResult<Self> {
        rng.require(CheckpointKind::Rng)?;
        sampler.require(CheckpointKind::Sampler)?;
        constraints.require(CheckpointKind::Constraint)?;
        speculation.require(CheckpointKind::Speculation)?;
        detokenizer.require(CheckpointKind::Detokenizer)?;
        Ok(Self {
            accepted_tokens,
            rng,
            sampler,
            constraints,
            speculation,
            detokenizer,
        })
    }

    #[must_use]
    pub fn accepted_tokens(&self) -> &[TokenId] {
        &self.accepted_tokens
    }

    #[must_use]
    pub const fn rng(&self) -> &Checkpoint {
        &self.rng
    }

    #[must_use]
    pub const fn sampler(&self) -> &Checkpoint {
        &self.sampler
    }

    #[must_use]
    pub const fn constraints(&self) -> &Checkpoint {
        &self.constraints
    }

    #[must_use]
    pub const fn speculation(&self) -> &Checkpoint {
        &self.speculation
    }

    #[must_use]
    pub const fn detokenizer(&self) -> &Checkpoint {
        &self.detokenizer
    }
}

/// What a prefill chunk committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillChunkPayload {
    committed_range: StateRange,
    preprocessing: Checkpoint,
    position: Checkpoint,
}

impl PrefillChunkPayload {
    pub fn new(
        committed_range: StateRange,
        preprocessing: Checkpoint,
        position: Checkpoint,
    ) -> StepCommitResult<Self> {
        preprocessing.require(CheckpointKind::Preprocessing)?;
        position.require(CheckpointKind::Position)?;
        Ok(Self {
            committed_range,
            preprocessing,
            position,
        })
    }

    #[must_use]
    pub const fn committed_range(&self) -> StateRange {
        self.committed_range
    }

    #[must_use]
    pub const fn preprocessing(&self) -> &Checkpoint {
        &self.preprocessing
    }

    #[must_use]
    pub const fn position(&self) -> &Checkpoint {
        &self.position
    }
}

/// What a solver step committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolverStepPayload {
    solver: Checkpoint,
    schedule: Checkpoint,
    conditioning: Checkpoint,
    rng: Checkpoint,
}

impl SolverStepPayload {
    pub fn new(
        solver: Checkpoint,
        schedule: Checkpoint,
        conditioning: Checkpoint,
        rng: Checkpoint,
    ) -> StepCommitResult<Self> {
        solver.require(CheckpointKind::Solver)?;
        schedule.require(CheckpointKind::SolverSchedule)?;
        conditioning.require(CheckpointKind::Conditioning)?;
        rng.require(CheckpointKind::Rng)?;
        Ok(Self {
            solver,
            schedule,
            conditioning,
            rng,
        })
    }

    #[must_use]
    pub const fn solver(&self) -> &Checkpoint {
        &self.solver
    }

    #[must_use]
    pub const fn schedule(&self) -> &Checkpoint {
        &self.schedule
    }

    #[must_use]
    pub const fn conditioning(&self) -> &Checkpoint {
        &self.conditioning
    }

    #[must_use]
    pub const fn rng(&self) -> &Checkpoint {
        &self.rng
    }
}

/// What a maintenance step committed: representation transitions and nothing else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateMaintenancePayload {
    transitions: Vec<NumericalRepresentationTransition>,
    /// The admission payload hash of each transition, in the same order.
    ///
    /// Computed once at construction rather than at encoding time, because the canonical encoder
    /// cannot fail and a hash can. A commit's checksum covers these, so a transition swapped for
    /// another with the same state changes the commit.
    transition_hashes: Vec<tenta_core_types::ContentHash>,
    unchanged_workload_resume:
        tenta_core_types::ContentAddress<crate::resume::CanonicalResumeDescriptor>,
}

impl StateMaintenancePayload {
    /// Builds a maintenance payload, refusing an empty transition list and a duplicated state.
    ///
    /// The list is sorted here rather than checked, because the canonical order is a property of
    /// the payload and not a discipline for the caller; the duplicate is a refusal, because two
    /// transitions of one state in one commit is a caller that does not know what it is publishing.
    pub fn new(
        mut transitions: Vec<NumericalRepresentationTransition>,
        unchanged_workload_resume: tenta_core_types::ContentAddress<
            crate::resume::CanonicalResumeDescriptor,
        >,
    ) -> StepCommitResult<Self> {
        if transitions.is_empty() {
            return Err(StepCommitRefusal::MaintenanceWithoutTransitions);
        }
        transitions.sort_by_key(|transition| transition.state().get());
        for pair in transitions.windows(2) {
            let [left, right] = pair else { continue };
            if left.state() == right.state() {
                return Err(StepCommitRefusal::DuplicateStateInList {
                    list: ListSubject::Transitions,
                    state: *left.state(),
                });
            }
        }
        let mut transition_hashes = Vec::with_capacity(transitions.len());
        for transition in &transitions {
            transition_hashes.push(transition.admission_payload_hash()?);
        }
        Ok(Self {
            transitions,
            transition_hashes,
            unchanged_workload_resume,
        })
    }

    #[must_use]
    pub fn transitions(&self) -> &[NumericalRepresentationTransition] {
        &self.transitions
    }

    #[must_use]
    pub const fn unchanged_workload_resume(
        &self,
    ) -> &tenta_core_types::ContentAddress<crate::resume::CanonicalResumeDescriptor> {
        &self.unchanged_workload_resume
    }
}

/// Which of the three canonically sorted lists a refusal is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ListSubject {
    ExpectedPublications,
    ActualPublications,
    Transitions,
}

impl ListSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExpectedPublications => "the expected publications",
            Self::ActualPublications => "the actual publications",
            Self::Transitions => "the transitions",
        }
    }
}

impl fmt::Display for ListSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The one envelope payload, in its four shapes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepCommitPayload {
    Decode(DecodeStepPayload),
    PrefillChunk(PrefillChunkPayload),
    Solver(SolverStepPayload),
    StateMaintenance(StateMaintenancePayload),
    /// A request's last commit: the detokenizer checkpoint of the text its stream still held, and nothing else.
    Flush(FlushStepPayload),
}

impl StepCommitPayload {
    /// Which row of the table this payload is held to.
    #[must_use]
    pub const fn variant(&self) -> PayloadVariant {
        match self {
            Self::Decode(_) => PayloadVariant::Decode,
            Self::PrefillChunk(_) => PayloadVariant::PrefillChunk,
            Self::Solver(_) => PayloadVariant::Solver,
            Self::StateMaintenance(_) => PayloadVariant::StateMaintenance,
            Self::Flush(_) => PayloadVariant::Flush,
        }
    }

    /// The decode payload, for the store that has to remember what a step committed.
    ///
    /// Recovery resumes from the last `CommittedSafePoint`, so what it puts back has to be what was
    /// committed. That is these tokens and no recomputation of them.
    #[must_use]
    pub const fn decode(&self) -> Option<&DecodeStepPayload> {
        match self {
            Self::Decode(payload) => Some(payload),
            _ => None,
        }
    }

    /// The maintenance payload, for the verifier that has to compare transitions against the head.
    #[must_use]
    pub const fn maintenance(&self) -> Option<&StateMaintenancePayload> {
        match self {
            Self::StateMaintenance(payload) => Some(payload),
            _ => None,
        }
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.variant().code());
        match self {
            Self::Decode(payload) => {
                writer.list(payload.accepted_tokens().len());
                for token in payload.accepted_tokens() {
                    writer.u32(token.get());
                }
                for checkpoint in [
                    payload.rng(),
                    payload.sampler(),
                    payload.constraints(),
                    payload.speculation(),
                    payload.detokenizer(),
                ] {
                    checkpoint.write_canonical(writer);
                }
            }
            Self::PrefillChunk(payload) => {
                writer.u64(payload.committed_range().start());
                writer.u64(payload.committed_range().end());
                payload.preprocessing().write_canonical(writer);
                payload.position().write_canonical(writer);
            }
            Self::Solver(payload) => {
                for checkpoint in [
                    payload.solver(),
                    payload.schedule(),
                    payload.conditioning(),
                    payload.rng(),
                ] {
                    checkpoint.write_canonical(writer);
                }
            }
            Self::StateMaintenance(payload) => {
                writer.list(payload.transition_hashes.len());
                for hash in &payload.transition_hashes {
                    writer.digest(hash);
                }
                writer.digest(payload.unchanged_workload_resume().hash());
            }
            Self::Flush(payload) => payload.detokenizer().write_canonical(writer),
        }
    }
}

/// **What a flush committed**: the detokenizer's checkpoint once it gave out the text it still held, and no token
/// (the owner's decision of 2026-11-20; [`StatefulWorkloadKind::Flush`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlushStepPayload {
    detokenizer: Checkpoint,
}

impl FlushStepPayload {
    pub fn new(detokenizer: Checkpoint) -> StepCommitResult<Self> {
        detokenizer.require(CheckpointKind::Detokenizer)?;
        Ok(Self { detokenizer })
    }

    #[must_use]
    pub const fn detokenizer(&self) -> &Checkpoint {
        &self.detokenizer
    }
}
