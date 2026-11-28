// =============================================================================
// File: binding.rs
// Description: Bind carries the constraint; execute carries the preconditions. The two are separate
//              types here so a caller cannot put one where the other belongs.
// Example: let execute = ExecuteRequest::admit(&info)?;
// =============================================================================

//! Chapter 34 splits bind from execute and the split is the whole point of the section:
//!
//! - **bind** carries a *stable* `StateRepresentationConstraint`. It is what an executable is built
//!   against and it does not move when a tier does.
//! - **execute** carries *new* exact preconditions and expected publication contracts, tied to one
//!   `SubmissionIntentId`. They are per submission, and a plugin that caches them in the executable
//!   is answering this submission with the last one's requirements.
//!
//! Two consequences that are types here rather than rules to remember: a bind carrying an exact
//! requirement is refused, and an exact tier or replica relocation does not change the opaque
//! executable handle — if it did, everything bound to it would need rebinding for a move that, by
//! definition, changed nothing the executable can see.

use crate::plugin::api::{
    BindInfoRepr, ExecuteInfoRepr, ExecuteResultRepr, MaintenanceCommitInfoRepr,
};
use crate::plugin::error::{PluginRefusal, PluginResult, PreconditionField};
use crate::plugin::ffi;
use crate::plugin::groups::GroupFunction;
use crate::plugin::repr::{ExecutableHandle, ExecutionBufferRepr};

/// A bind that has been checked.
///
/// The only constructor is [`BindRequest::admit`], so a value of this type is a bind that carries a
/// constraint and no exact requirement — which is the property the rest of the boundary relies on.
#[derive(Clone, Copy, Debug)]
pub struct BindRequest {
    info: BindInfoRepr,
}

impl BindRequest {
    /// Admits a bind, refusing one that carries an exact requirement or a malformed allocation.
    pub fn admit(info: &BindInfoRepr) -> PluginResult<Self> {
        if info.carries_exact_requirement != 0 {
            return Err(PluginRefusal::BindCarriesExactRequirement);
        }
        for buffer in ffi::read_slice(GroupFunction::Bind, info.allocations)? {
            buffer.admit()?;
        }
        Ok(Self { info: *info })
    }

    #[must_use]
    pub const fn info(&self) -> &BindInfoRepr {
        &self.info
    }
}

/// An execute that has been checked.
#[derive(Clone, Copy, Debug)]
pub struct ExecuteRequest {
    info: ExecuteInfoRepr,
}

impl ExecuteRequest {
    /// Admits an execute, refusing one without the two things that make it this submission's.
    pub fn admit(info: &ExecuteInfoRepr) -> PluginResult<Self> {
        if info.exact_preconditions.len == 0 {
            return Err(PluginRefusal::ExecuteWithoutPreconditions {
                missing: PreconditionField::ExactPreconditions,
            });
        }
        if info.publication_contracts.len == 0 {
            return Err(PluginRefusal::ExecuteWithoutPreconditions {
                missing: PreconditionField::PublicationContracts,
            });
        }
        // The buffers, before anything is dispatched against them. A descriptor with a zero
        // allocation, a zero length, an overflowing range or an unset access mode is refused here
        // rather than at whatever the backend does with it.
        //
        // Borrowed for the check, not copied into a `Vec` for it. `read_slice` and
        // `with_slice_bounded` perform the same null, length, overflow and alignment admission on
        // the descriptor — the first is the second with a `to_vec` on the end — and this is a read
        // that keeps nothing, run twice on the way to one plugin call (once at the typed front and
        // once at the adapter). The two heap blocks it allocated a call were the whole of its
        // lasting effect.
        ffi::with_slice_bounded(GroupFunction::Execute, info.inputs, usize::MAX, |buffers| {
            for buffer in buffers {
                let buffer = buffer.admit()?;
                if !buffer.is_readable() {
                    return Err(PluginRefusal::ExecutionBufferMalformed { buffer });
                }
            }
            Ok(())
        })?;
        ffi::with_slice_bounded(
            GroupFunction::Execute,
            info.outputs,
            usize::MAX,
            |buffers| {
                for buffer in buffers {
                    let buffer = buffer.admit()?;
                    if !buffer.is_writable() {
                        return Err(PluginRefusal::ExecutionBufferMalformed { buffer });
                    }
                }
                Ok(())
            },
        )?;
        Ok(Self { info: *info })
    }

    /// The buffers this execute declared it reads.
    pub fn inputs(&self) -> PluginResult<Vec<ExecutionBufferRepr>> {
        ffi::read_slice(GroupFunction::Execute, self.info.inputs)
    }

    /// The buffers this execute declared it writes.
    pub fn outputs(&self) -> PluginResult<Vec<ExecutionBufferRepr>> {
        ffi::read_slice(GroupFunction::Execute, self.info.outputs)
    }

    #[must_use]
    pub const fn info(&self) -> &ExecuteInfoRepr {
        &self.info
    }

    #[must_use]
    pub const fn submission_intent(&self) -> u64 {
        self.info.identity.submission_intent
    }

    /// Checks what the plugin says it applied against what it was given.
    ///
    /// This is the "does not cache" rule as a comparison rather than as a hope. A plugin that
    /// answered with the previous submission's intent is caught by the first arm; one that kept the
    /// previous preconditions while echoing the right intent is caught by the second. The two arms
    /// raise two different refusals with two different codes, because they fail on two different
    /// values and a single refusal could only name one of them.
    pub fn confirm(
        &self,
        result: &ExecuteResultRepr,
        expected_digest: &crate::plugin::repr::ContentHashRepr,
    ) -> PluginResult<()> {
        if result.observed_submission_intent != self.submission_intent() {
            return Err(PluginRefusal::PreconditionsCached {
                expected: self.submission_intent(),
                observed: result.observed_submission_intent,
            });
        }
        if result.observed_precondition_digest != *expected_digest {
            // The intent matched — the arm above returned otherwise — so reporting the intent on
            // both sides said `expected: 900, observed: 900` for a *digest* mismatch and the value
            // that differed never crossed. Both digests are carried, and the code is its own, so a
            // report can say which half of the rule broke.
            return Err(PluginRefusal::PreconditionDigestCached(Box::new(
                crate::plugin::error::PreconditionDigestMismatch {
                    submission_intent: self.submission_intent(),
                    expected: *expected_digest,
                    observed: result.observed_precondition_digest,
                },
            )));
        }
        Ok(())
    }

    /// Checks that a plugin accounted for the output room it was given.
    ///
    /// The core declared the output ranges, so it knows exactly how many bytes it offered. A plugin
    /// that reports more has reported a write into memory it was not given; a plugin that reports
    /// none for a non-empty output declaration ran and produced nothing, which is a result the core
    /// must not publish as an answer. Neither is a warning and neither is a default — the two are
    /// the reason `output_bytes_written` is on the wire at all.
    pub fn confirm_outputs(&self, result: &ExecuteResultRepr, offered: u64) -> PluginResult<()> {
        if result.output_bytes_written > offered
            || (offered > 0 && result.output_bytes_written == 0)
        {
            return Err(PluginRefusal::ExecutionOutputUnaccounted {
                offered,
                reported: result.output_bytes_written,
            });
        }
        Ok(())
    }
}

/// What the core is asking a backend to run.
///
/// Two variants and no third: a maintenance commit is not a kind of execute, and the reason it is
/// modelled as a sibling rather than as a flag inside `ExecuteInfoRepr` is that a flag can be
/// ignored. A backend reaches [`crate::plugin::groups::GroupFunction::MaintenanceCommit`] or it
/// reaches [`crate::plugin::groups::GroupFunction::Execute`], and the router is what decides.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum BackendWork {
    /// The workload graph.
    Workload(ExecuteInfoRepr),
    /// A transition-only maintenance commit, on the control and state path.
    Maintenance(MaintenanceCommitInfoRepr),
}

impl BackendWork {
    /// Takes the execute half, refusing a maintenance commit sent down this path.
    ///
    /// Invariant 69's shape: a lossy change of representation becomes visible through a
    /// transition-only maintenance commit at a committed safe point, and *not* by being folded into
    /// the execution of a graph that was planned before it.
    pub fn into_execute(self) -> PluginResult<ExecuteInfoRepr> {
        match self {
            Self::Workload(info) => Ok(info),
            Self::Maintenance(_) => Err(PluginRefusal::MaintenanceCommitOnExecutePath),
        }
    }

    /// Takes the maintenance half, refusing workload work sent down the control path.
    pub fn into_maintenance(self) -> PluginResult<MaintenanceCommitInfoRepr> {
        match self {
            Self::Maintenance(info) => Ok(info),
            Self::Workload(_) => Err(PluginRefusal::MaintenanceCommitOnExecutePath),
        }
    }
}

/// An exact relocation of a representation between tiers or replicas.
///
/// Exact means the bytes the executable would read are the same bytes; the move is invisible to it.
/// So the handle is not reissued, and [`ExactRelocation::apply`] is what says so: it takes the
/// handle and gives back the same one, and a backend that answers with a different handle is
/// refused rather than believed.
#[derive(Clone, Copy, Debug)]
pub struct ExactRelocation {
    executable: ExecutableHandle,
}

impl ExactRelocation {
    #[must_use]
    pub const fn of(executable: ExecutableHandle) -> Self {
        Self { executable }
    }

    /// Applies the relocation and checks the handle did not move with the bytes.
    pub fn apply(&self, answered: ExecutableHandle) -> PluginResult<ExecutableHandle> {
        if answered != self.executable {
            return Err(PluginRefusal::RelocationChangedExecutable);
        }
        Ok(self.executable)
    }
}
