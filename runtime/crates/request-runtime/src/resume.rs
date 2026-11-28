// =============================================================================
// File: resume.rs
// Description: What a resume needs, and the chain a maintenance commit leaves behind it.
// Example: CanonicalResumeDescriptor::seal(request, step, workload, checkpoints)?
// =============================================================================

//! A safe point is only a safe point if something can start from it. That "something" is a
//! [`CanonicalResumeDescriptor`]: the request, the step, the workload kind, and the checkpoints of
//! everything that carries state across a step boundary.
//!
//! Maintenance is the interesting case. A maintenance commit belongs to its own `StepId`, so it has
//! its own descriptor — but it did not advance the workload, so its descriptor holds no workload
//! checkpoints at all. It holds the address of the previous head's descriptor instead, and recovery
//! follows that chain until it reaches a workload checkpoint. A maintenance descriptor that pointed
//! anywhere but at the exact previous head would make a resume start from a state that never
//! existed, so the verifier compares it against both the payload and the head.

use crate::address::{ContentAddressed, address_of};
use crate::canonical::{CanonicalWriter, schema};
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::StatefulWorkloadKind;
use std::fmt;
use tenta_core_types::{AddressedBody, ContentAddress};
use tenta_core_types::{ContentHash, RequestId, StepId};
use tenta_state::identity::StateRange;

/// What kind of thing a checkpoint checkpoints.
///
/// One closed set rather than ten empty structs. What each of them contains belongs to the card
/// that owns the thing being checkpointed — the sampler to `TF-P02-022`, the constraint engine to
/// the structured-output card, speculation to `TF-P02-021` — and this card carries the content
/// address and the kind, which is what the verifier can actually check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CheckpointKind {
    Rng,
    Sampler,
    Constraint,
    Speculation,
    Detokenizer,
    Preprocessing,
    Position,
    Solver,
    SolverSchedule,
    Conditioning,
}

impl CheckpointKind {
    pub const ALL: &'static [Self] = &[
        Self::Rng,
        Self::Sampler,
        Self::Constraint,
        Self::Speculation,
        Self::Detokenizer,
        Self::Preprocessing,
        Self::Position,
        Self::Solver,
        Self::SolverSchedule,
        Self::Conditioning,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rng => "rng",
            Self::Sampler => "sampler",
            Self::Constraint => "constraint",
            Self::Speculation => "speculation",
            Self::Detokenizer => "detokenizer",
            Self::Preprocessing => "preprocessing",
            Self::Position => "position",
            Self::Solver => "solver",
            Self::SolverSchedule => "solver schedule",
            Self::Conditioning => "conditioning",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Rng => 0,
            Self::Sampler => 1,
            Self::Constraint => 2,
            Self::Speculation => 3,
            Self::Detokenizer => 4,
            Self::Preprocessing => 5,
            Self::Position => 6,
            Self::Solver => 7,
            Self::SolverSchedule => 8,
            Self::Conditioning => 9,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for CheckpointKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One checkpoint: what it is, and the content that is it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Checkpoint {
    kind: CheckpointKind,
    content: ContentHash,
}

impl Checkpoint {
    #[must_use]
    pub const fn new(kind: CheckpointKind, content: ContentHash) -> Self {
        Self { kind, content }
    }

    #[must_use]
    pub const fn kind(&self) -> CheckpointKind {
        self.kind
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }

    /// Refuses a checkpoint of the wrong kind in a slot.
    ///
    /// The slots of a resume payload are positional, and a sampler checkpoint in the constraint
    /// slot would resume a request with the wrong machine restored and no error anywhere.
    pub fn require(&self, kind: CheckpointKind) -> StepCommitResult<()> {
        if self.kind != kind {
            return Err(StepCommitRefusal::CheckpointKindMismatch {
                expected: kind,
                found: self.kind,
            });
        }
        Ok(())
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.kind.code());
        writer.digest(&self.content);
    }
}

/// What a resume restores, per workload.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResumeCheckpointPayload {
    Decode {
        rng: Checkpoint,
        sampler: Checkpoint,
        constraints: Checkpoint,
        speculation: Checkpoint,
        detokenizer: Checkpoint,
    },
    PrefillChunk {
        committed_range: StateRange,
        preprocessing: Checkpoint,
        position: Checkpoint,
    },
    Solver {
        solver: Checkpoint,
        schedule: Checkpoint,
        conditioning: Checkpoint,
        rng: Checkpoint,
    },
    /// Maintenance restores nothing of its own. It points at the descriptor of the head it did not
    /// move, and recovery follows the chain.
    StateMaintenance {
        unchanged_workload_resume: ContentAddress<CanonicalResumeDescriptor>,
    },
    /// A flush restores the detokenizer it ended on; the request it ends is finished.
    Flush { detokenizer: Checkpoint },
}

impl ResumeCheckpointPayload {
    /// Checks that every slot holds a checkpoint of the kind that slot is for.
    pub fn admit(&self) -> StepCommitResult<()> {
        match self {
            Self::Decode {
                rng,
                sampler,
                constraints,
                speculation,
                detokenizer,
            } => {
                rng.require(CheckpointKind::Rng)?;
                sampler.require(CheckpointKind::Sampler)?;
                constraints.require(CheckpointKind::Constraint)?;
                speculation.require(CheckpointKind::Speculation)?;
                detokenizer.require(CheckpointKind::Detokenizer)
            }
            Self::PrefillChunk {
                preprocessing,
                position,
                committed_range: _,
            } => {
                preprocessing.require(CheckpointKind::Preprocessing)?;
                position.require(CheckpointKind::Position)
            }
            Self::Solver {
                solver,
                schedule,
                conditioning,
                rng,
            } => {
                solver.require(CheckpointKind::Solver)?;
                schedule.require(CheckpointKind::SolverSchedule)?;
                conditioning.require(CheckpointKind::Conditioning)?;
                rng.require(CheckpointKind::Rng)
            }
            Self::StateMaintenance { .. } => Ok(()),
            Self::Flush { detokenizer } => detokenizer.require(CheckpointKind::Detokenizer),
        }
    }

    /// The workload kind this payload restores, or nothing for maintenance.
    #[must_use]
    pub const fn workload(&self) -> Option<StatefulWorkloadKind> {
        match self {
            Self::Decode { .. } => Some(StatefulWorkloadKind::Decode),
            Self::PrefillChunk { .. } => Some(StatefulWorkloadKind::PrefillChunk),
            Self::Solver { .. } => Some(StatefulWorkloadKind::Solver),
            Self::StateMaintenance { .. } => None,
            Self::Flush { .. } => Some(StatefulWorkloadKind::Flush),
        }
    }

    /// The descriptor this one defers to, if it is a maintenance payload.
    #[must_use]
    pub const fn deferred_to(&self) -> Option<&ContentAddress<CanonicalResumeDescriptor>> {
        match self {
            Self::StateMaintenance {
                unchanged_workload_resume,
            } => Some(unchanged_workload_resume),
            _ => None,
        }
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Decode {
                rng,
                sampler,
                constraints,
                speculation,
                detokenizer,
            } => {
                writer.text("decode");
                for checkpoint in [rng, sampler, constraints, speculation, detokenizer] {
                    checkpoint.write_canonical(writer);
                }
            }
            Self::PrefillChunk {
                committed_range,
                preprocessing,
                position,
            } => {
                writer.text("prefill-chunk");
                writer.u64(committed_range.start());
                writer.u64(committed_range.end());
                preprocessing.write_canonical(writer);
                position.write_canonical(writer);
            }
            Self::Solver {
                solver,
                schedule,
                conditioning,
                rng,
            } => {
                writer.text("solver");
                for checkpoint in [solver, schedule, conditioning, rng] {
                    checkpoint.write_canonical(writer);
                }
            }
            Self::StateMaintenance {
                unchanged_workload_resume,
            } => {
                writer.text("state-maintenance");
                writer.digest(unchanged_workload_resume.hash());
            }
            Self::Flush { detokenizer } => {
                writer.text("flush");
                detokenizer.write_canonical(writer);
            }
        }
    }
}

/// Everything a resume needs, sealed under its own hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalResumeDescriptor {
    request: RequestId,
    step: StepId,
    workload: StatefulWorkloadKind,
    checkpoints: ResumeCheckpointPayload,
    canonical_hash: ContentHash,
}

impl CanonicalResumeDescriptor {
    /// Seals a descriptor, checking every checkpoint slot on the way in.
    ///
    /// `workload` is the workload that will resume. For a maintenance descriptor that is the
    /// suspended workload rather than "maintenance", because maintenance is not something anybody
    /// resumes into.
    pub fn seal(
        request: RequestId,
        step: StepId,
        workload: StatefulWorkloadKind,
        checkpoints: ResumeCheckpointPayload,
    ) -> StepCommitResult<Self> {
        checkpoints.admit()?;
        if let Some(named) = checkpoints.workload()
            && named != workload
        {
            return Err(StepCommitRefusal::ResumeWorkloadMismatch {
                declared: workload,
                checkpoints: named,
            });
        }
        let mut writer = CanonicalWriter::new();
        Self::write_body(request, step, workload, &checkpoints, &mut writer);
        let canonical_hash = writer.hash(schema("canonical-resume-descriptor", 1)?)?;
        Ok(Self {
            request,
            step,
            workload,
            checkpoints,
            canonical_hash,
        })
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn step(&self) -> StepId {
        self.step
    }

    #[must_use]
    pub const fn workload(&self) -> StatefulWorkloadKind {
        self.workload
    }

    #[must_use]
    pub const fn checkpoints(&self) -> &ResumeCheckpointPayload {
        &self.checkpoints
    }

    /// The descriptor's own hash, which is also its content address.
    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    /// The address of this descriptor, for the safe point and the maintenance chain that name it.
    pub fn address(&self) -> StepCommitResult<ContentAddress<Self>> {
        address_of(self)
    }

    fn write_body(
        request: RequestId,
        step: StepId,
        workload: StatefulWorkloadKind,
        checkpoints: &ResumeCheckpointPayload,
        writer: &mut CanonicalWriter,
    ) {
        writer.text("canonical-resume-descriptor");
        writer.u64(request.get());
        writer.u64(step.get());
        writer.u32(workload.code());
        checkpoints.write_canonical(writer);
    }
}

impl AddressedBody for CanonicalResumeDescriptor {
    // The same domain and the same body as [`CanonicalResumeDescriptor::seal`], so the descriptor's
    // own hash **is** its address. Two hashes of one body in two domains is two things that have to
    // be kept equal by hand, and this tree has been bitten by that shape already.
    const DOMAIN: &'static str = "canonical-resume-descriptor";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for CanonicalResumeDescriptor {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        // The self-hash is the one field excluded, because it is a function of the rest.
        Self::write_body(
            self.request,
            self.step,
            self.workload,
            &self.checkpoints,
            writer,
        );
    }
}
