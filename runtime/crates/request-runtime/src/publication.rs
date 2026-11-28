// =============================================================================
// File: publication.rs
// Description: What a step promised to publish, what it published, and what would let it be redone.
// Example: contract.satisfied_by(&publication)?
// =============================================================================

//! A workload step declares what it is going to publish **before** it runs, in a submission intent
//! that is made durable, and reports what it published after. Chapter 21.2 requires the two to line
//! up exactly: the commit's expected list must be bit-for-bit what the intent recorded, and every
//! actual result must satisfy exactly one expected contract. A missing result and an extra one are
//! both refusals, because both mean the step did something other than what it said it would.
//!
//! [`StateRecoveryRecord`] is the other half: what would make this publication reproducible if the
//! process died. A checkpoint, a delta from a named base, or a deterministic replay — and the
//! replay variant is the one worth being strict about, because a descriptor that names a device
//! handle is a recovery plan that stops working when the device does.

use crate::address::{ContentAddressed, address_of};
use crate::canonical::CanonicalWriter;
use crate::error::{StepCommitRefusal, StepCommitResult};
use std::fmt;
use tenta_core_types::{AddressedBody, ContentAddress};
use tenta_core_types::{ContentHash, StateVersion, WriterEpoch};
use tenta_memory::RepresentationGeneration;
use tenta_state::encoding::{NumericalLineageRoot, StateErrorContractId};
use tenta_state::identity::StateId;

/// What a step said it was going to publish.
///
/// Recorded in the durable submission intent before the step runs, and compared bit for bit
/// afterwards.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StatePublicationContract {
    state: StateId,
    expected_version: StateVersion,
    writer_epoch: WriterEpoch,
    error_contract: StateErrorContractId,
}

impl StatePublicationContract {
    #[must_use]
    pub const fn new(
        state: StateId,
        expected_version: StateVersion,
        writer_epoch: WriterEpoch,
        error_contract: StateErrorContractId,
    ) -> Self {
        Self {
            state,
            expected_version,
            writer_epoch,
            error_contract,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn expected_version(&self) -> StateVersion {
        self.expected_version
    }

    #[must_use]
    pub const fn writer_epoch(&self) -> WriterEpoch {
        self.writer_epoch
    }

    #[must_use]
    pub const fn error_contract(&self) -> StateErrorContractId {
        self.error_contract
    }

    /// Whether a result is a result of exactly this contract.
    ///
    /// Every field is compared, and the published version has to be strictly later than the
    /// expected one: a publication that did not move the version is not a publication.
    pub fn satisfied_by(&self, result: &CommittedStatePublication) -> StepCommitResult<()> {
        if result.state() != self.state {
            return Err(StepCommitRefusal::PublicationForAnotherState {
                expected: self.state,
                found: result.state(),
            });
        }
        if result.expected_version() != self.expected_version
            || result.writer_epoch() != self.writer_epoch
            || result.error_contract() != self.error_contract
        {
            return Err(StepCommitRefusal::PublicationDoesNotMatchContract { state: self.state });
        }
        if result.published_version() <= self.expected_version {
            return Err(StepCommitRefusal::PublicationDidNotAdvance {
                state: self.state,
                expected: self.expected_version,
                published: result.published_version(),
            });
        }
        Ok(())
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("state-publication-contract");
        writer.u64(self.state.get());
        writer.u64(self.expected_version.get());
        writer.u64(self.writer_epoch.get());
        writer.u64(self.error_contract.get());
    }
}

/// What a step actually published for one state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommittedStatePublication {
    state: StateId,
    expected_version: StateVersion,
    published_version: StateVersion,
    writer_epoch: WriterEpoch,
    numerical_lineage_root: NumericalLineageRoot,
    error_contract: StateErrorContractId,
    encoding_map_root: ContentHash,
    representation_generation: RepresentationGeneration,
    block_replica_set_root: ContentHash,
    representation_manifest: Option<ContentHash>,
}

impl CommittedStatePublication {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        state: StateId,
        expected_version: StateVersion,
        published_version: StateVersion,
        writer_epoch: WriterEpoch,
        numerical_lineage_root: NumericalLineageRoot,
        error_contract: StateErrorContractId,
        encoding_map_root: ContentHash,
        representation_generation: RepresentationGeneration,
        block_replica_set_root: ContentHash,
        representation_manifest: Option<ContentHash>,
    ) -> Self {
        Self {
            state,
            expected_version,
            published_version,
            writer_epoch,
            numerical_lineage_root,
            error_contract,
            encoding_map_root,
            representation_generation,
            block_replica_set_root,
            representation_manifest,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn expected_version(&self) -> StateVersion {
        self.expected_version
    }

    #[must_use]
    pub const fn published_version(&self) -> StateVersion {
        self.published_version
    }

    #[must_use]
    pub const fn writer_epoch(&self) -> WriterEpoch {
        self.writer_epoch
    }

    #[must_use]
    pub const fn numerical_lineage_root(&self) -> &NumericalLineageRoot {
        &self.numerical_lineage_root
    }

    #[must_use]
    pub const fn error_contract(&self) -> StateErrorContractId {
        self.error_contract
    }

    #[must_use]
    pub const fn encoding_map_root(&self) -> &ContentHash {
        &self.encoding_map_root
    }

    #[must_use]
    pub const fn representation_generation(&self) -> RepresentationGeneration {
        self.representation_generation
    }

    #[must_use]
    pub const fn block_replica_set_root(&self) -> &ContentHash {
        &self.block_replica_set_root
    }

    #[must_use]
    pub const fn representation_manifest(&self) -> Option<&ContentHash> {
        self.representation_manifest.as_ref()
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("committed-state-publication");
        writer.u64(self.state.get());
        writer.u64(self.expected_version.get());
        writer.u64(self.published_version.get());
        writer.u64(self.writer_epoch.get());
        writer.digest(self.numerical_lineage_root.hash());
        writer.u64(self.error_contract.get());
        writer.digest(&self.encoding_map_root);
        writer.u64(self.representation_generation.get());
        writer.digest(&self.block_replica_set_root);
        match &self.representation_manifest {
            Some(manifest) => {
                writer.text("present");
                writer.digest(manifest);
            }
            None => writer.text("absent"),
        }
    }
}

/// Everything a deterministic replay needs, and nothing that stops working when a process does.
///
/// Chapter 21.2 lists what has to be here and the list is the type: a content-addressed snapshot of
/// the model and the adapters, the step's inputs, the previous durable checkpoint, the execution
/// fingerprint, and the deterministic numerical plan and RNG. A field left unset is a refusal at
/// construction, and a device handle is not a field at all — there is nowhere to put one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayDescriptor {
    model_snapshot: ContentHash,
    adapter_set: ContentHash,
    step_inputs: ContentHash,
    previous_durable_checkpoint: ContentHash,
    execution_fingerprint: ContentHash,
    numerical_plan: ContentHash,
    rng_plan: ContentHash,
}

impl ReplayDescriptor {
    #[must_use]
    pub const fn new(
        model_snapshot: ContentHash,
        adapter_set: ContentHash,
        step_inputs: ContentHash,
        previous_durable_checkpoint: ContentHash,
        execution_fingerprint: ContentHash,
        numerical_plan: ContentHash,
        rng_plan: ContentHash,
    ) -> Self {
        Self {
            model_snapshot,
            adapter_set,
            step_inputs,
            previous_durable_checkpoint,
            execution_fingerprint,
            numerical_plan,
            rng_plan,
        }
    }

    /// Every input, in a fixed order, so a caller can enumerate them without knowing the fields.
    #[must_use]
    pub fn inputs(&self) -> [(&'static str, &ContentHash); 7] {
        [
            ("model snapshot", &self.model_snapshot),
            ("adapter set", &self.adapter_set),
            ("step inputs", &self.step_inputs),
            (
                "previous durable checkpoint",
                &self.previous_durable_checkpoint,
            ),
            ("execution fingerprint", &self.execution_fingerprint),
            ("numerical plan", &self.numerical_plan),
            ("rng plan", &self.rng_plan),
        ]
    }
}

impl AddressedBody for ReplayDescriptor {
    const DOMAIN: &'static str = "replay-descriptor";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for ReplayDescriptor {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("replay-descriptor");
        for (label, hash) in self.inputs() {
            writer.text(label);
            writer.digest(hash);
        }
    }
}

/// How a published state could be got back.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateRecoveryRecord {
    /// The bytes are there, under a manifest.
    DurableCheckpoint {
        state: StateId,
        checkpoint: ContentHash,
        manifest: ContentHash,
    },
    /// A delta from a named base to a named result.
    DurableDelta {
        state: StateId,
        delta: ContentHash,
        base: ContentHash,
        result: ContentHash,
    },
    /// It can be computed again, exactly, from things that are all content-addressed.
    DeterministicReplay {
        state: StateId,
        descriptor: ContentAddress<ReplayDescriptor>,
    },
}

impl StateRecoveryRecord {
    #[must_use]
    pub const fn state(&self) -> StateId {
        match self {
            Self::DurableCheckpoint { state, .. }
            | Self::DurableDelta { state, .. }
            | Self::DeterministicReplay { state, .. } => *state,
        }
    }

    /// Which variant this is, for a refusal and for the report.
    #[must_use]
    pub const fn kind(&self) -> RecoveryRecordKind {
        match self {
            Self::DurableCheckpoint { .. } => RecoveryRecordKind::DurableCheckpoint,
            Self::DurableDelta { .. } => RecoveryRecordKind::DurableDelta,
            Self::DeterministicReplay { .. } => RecoveryRecordKind::DeterministicReplay,
        }
    }

    /// A replay record, built from the descriptor rather than from an address a caller chose.
    ///
    /// This is the only constructor of the replay variant, and taking the body is what makes
    /// `replay_descriptor_rejects_ephemeral_device_handle` a fact about the type rather than a
    /// check somebody has to remember to run: an address computed from a body cannot be an address
    /// of something that was never assembled.
    pub fn deterministic_replay(
        state: StateId,
        descriptor: &ReplayDescriptor,
    ) -> StepCommitResult<Self> {
        for (label, hash) in descriptor.inputs() {
            // A zero digest is what an unset field looks like once somebody has written it down.
            if hash.digest().iter().all(|byte| *byte == 0) {
                return Err(StepCommitRefusal::ReplayDescriptorIncomplete { field: label });
            }
        }
        Ok(Self::DeterministicReplay {
            state,
            descriptor: address_of(descriptor)?,
        })
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("state-recovery-record");
        writer.u32(self.kind().code());
        writer.u64(self.state().get());
        match self {
            Self::DurableCheckpoint {
                checkpoint,
                manifest,
                ..
            } => {
                writer.digest(checkpoint);
                writer.digest(manifest);
            }
            Self::DurableDelta {
                delta,
                base,
                result,
                ..
            } => {
                writer.digest(delta);
                writer.digest(base);
                writer.digest(result);
            }
            Self::DeterministicReplay { descriptor, .. } => writer.digest(descriptor.hash()),
        }
    }
}

/// Which recovery record a refusal or a report is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RecoveryRecordKind {
    DurableCheckpoint,
    DurableDelta,
    DeterministicReplay,
}

impl RecoveryRecordKind {
    pub const ALL: &'static [Self] = &[
        Self::DurableCheckpoint,
        Self::DurableDelta,
        Self::DeterministicReplay,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DurableCheckpoint => "durable checkpoint",
            Self::DurableDelta => "durable delta",
            Self::DeterministicReplay => "deterministic replay",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::DurableCheckpoint => 0,
            Self::DurableDelta => 1,
            Self::DeterministicReplay => 2,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for RecoveryRecordKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
