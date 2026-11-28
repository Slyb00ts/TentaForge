// =============================================================================
// File: migration.rs
// Description: Chapter 17's migration protocol, in the order it is written, as a value that cannot
//              be advanced out of order.
// Example: let migration = Migration::begin(state, safe_point)?.fence(epoch)?;
// =============================================================================

//! The protocol is eight steps and the order is the whole of it:
//!
//! ```text
//! safe point → fence writers → snapshot expected_version → reserve target
//!   → transfer/convert → verify → publish by CAS → release source
//! ```
//!
//! Fencing precedes the transfer, which is what makes the published target not stale: the old owner
//! cannot modify the source after copying starts. A failed CAS means the source version moved
//! despite the fence — an epoch violation — and it invalidates the target and sends the migration
//! back to the safe point. It never publishes half.
//!
//! [`Migration`] is a typestate in one value: each step takes `self` and gives back a migration one
//! phase further, and a step out of order is [`crate::error::StateRefusal::MigrationOutOfOrder`].
//! It is not a builder — a builder can be finished with fields unset.

use crate::error::{MigrationPhase, StateRefusal, StateResult, VerificationSubject};
use crate::identity::{SafePointId, SecurityScopeId, StateId};
use crate::publisher::PublicationRecord;
use crate::runtime::StateRuntime;
use crate::transcode::TranscodePlan;
use tenta_core_types::{ContentHash, StateVersion, TenantId, WriterEpoch};

/// What the target must satisfy before anything is published.
///
/// Five checks, named separately because they fail for five different reasons and an operator
/// reading "verification failed" learns nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationVerification {
    complete: bool,
    checksum: Option<ContentHash>,
    encoding_matches: bool,
    lineage_matches: bool,
    error_contract_holds: bool,
}

impl MigrationVerification {
    #[must_use]
    pub const fn new(
        complete: bool,
        checksum: Option<ContentHash>,
        encoding_matches: bool,
        lineage_matches: bool,
        error_contract_holds: bool,
    ) -> Self {
        Self {
            complete,
            checksum,
            encoding_matches,
            lineage_matches,
            error_contract_holds,
        }
    }

    /// Refuses a target that failed any of the five, naming which.
    pub fn admit(&self, expected: &ContentHash) -> StateResult<ContentHash> {
        if !self.complete {
            return Err(StateRefusal::MigrationVerificationFailed {
                subject: VerificationSubject::Completeness,
            });
        }
        let checksum = self
            .checksum
            .clone()
            .ok_or(StateRefusal::MigrationVerificationFailed {
                subject: VerificationSubject::Checksum,
            })?;
        if &checksum != expected {
            return Err(StateRefusal::MigrationVerificationFailed {
                subject: VerificationSubject::Checksum,
            });
        }
        if !self.encoding_matches {
            return Err(StateRefusal::MigrationVerificationFailed {
                subject: VerificationSubject::Encoding,
            });
        }
        if !self.lineage_matches {
            return Err(StateRefusal::MigrationVerificationFailed {
                subject: VerificationSubject::Lineage,
            });
        }
        if !self.error_contract_holds {
            return Err(StateRefusal::MigrationVerificationFailed {
                subject: VerificationSubject::ErrorContract,
            });
        }
        Ok(checksum)
    }
}

/// A migration in progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Migration {
    state: StateId,
    safe_point: SafePointId,
    phase: MigrationPhase,
    fenced_epoch: Option<WriterEpoch>,
    expected_version: Option<StateVersion>,
    path: Option<TranscodePlan>,
    transferred: Option<ContentHash>,
    verified: Option<ContentHash>,
}

impl Migration {
    /// Step one: a migration begins at a safe point and nowhere else.
    #[must_use]
    pub const fn begin(state: StateId, safe_point: SafePointId) -> Self {
        Self {
            state,
            safe_point,
            phase: MigrationPhase::SafePoint,
            fenced_epoch: None,
            expected_version: None,
            path: None,
            transferred: None,
            verified: None,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn safe_point(&self) -> SafePointId {
        self.safe_point
    }

    #[must_use]
    pub const fn phase(&self) -> MigrationPhase {
        self.phase
    }

    /// Step two: fence the source's writers. Nothing is copied before this.
    pub fn fence(mut self, epoch: WriterEpoch) -> StateResult<Self> {
        self.advance(MigrationPhase::Fenced)?;
        self.fenced_epoch = Some(epoch);
        Ok(self)
    }

    /// Step three: snapshot the version the target will be published against.
    pub fn snapshot(mut self, expected: StateVersion) -> StateResult<Self> {
        self.advance(MigrationPhase::Snapshotted)?;
        self.expected_version = Some(expected);
        Ok(self)
    }

    /// Step four: reserve the target through a verified conversion path.
    ///
    /// The path is taken here rather than at transfer time because reserving a target means knowing
    /// what it will hold, and "we will work out the conversion later" is how a target gets reserved
    /// for an encoding nothing can produce.
    pub fn reserve_target(mut self, path: TranscodePlan) -> StateResult<Self> {
        self.advance(MigrationPhase::TargetReserved)?;
        self.path = Some(path);
        Ok(self)
    }

    /// Step five: the blocks are transferred and converted.
    pub fn transfer(mut self, content: ContentHash) -> StateResult<Self> {
        self.advance(MigrationPhase::Transferred)?;
        self.transferred = Some(content);
        Ok(self)
    }

    /// Step six: verify completeness, checksum, encoding, lineage and error contract.
    pub fn verify(mut self, verification: &MigrationVerification) -> StateResult<Self> {
        let expected = self
            .transferred
            .clone()
            .ok_or(StateRefusal::MigrationOutOfOrder {
                from: self.phase,
                to: MigrationPhase::Verified,
            })?;
        self.advance(MigrationPhase::Verified)?;
        self.verified = Some(verification.admit(&expected)?);
        Ok(self)
    }

    /// Step seven: publish by compare-and-swap on the snapshotted version.
    ///
    /// A lost CAS is returned as [`MigrationOutcome::Lost`] with the migration reset to its safe
    /// point, and the caller's target is invalidated. That is the difference between "retry the
    /// migration" and "publish anyway": chapter 17 allows only the first.
    ///
    /// [`MigrationOutcome::Lost`]: crate::migration::MigrationOutcome::Lost
    pub fn publish(
        mut self,
        runtime: &StateRuntime,
        record: PublicationRecord,
    ) -> StateResult<MigrationOutcome> {
        let expected = self
            .expected_version
            .ok_or(StateRefusal::MigrationOutOfOrder {
                from: self.phase,
                to: MigrationPhase::Published,
            })?;
        // The epoch collected in step two is what step seven is published under. If the live epoch
        // is no longer that one, someone fenced the source again after this migration fenced it —
        // the migration is not the owner any more and publishing would be publishing under an
        // ownership it lost. This is the check that stops the fence from being write-only.
        //
        // It is handed to `publish` rather than asked here, because asking here is asking in a
        // window that closes before the swap: `runtime.writer_epoch` takes the runtime lock, drops
        // it, and a re-fence between that drop and the swap would still find the snapshotted
        // version current. `publish` compares the epoch inside the same critical section as the
        // compare-and-swap, and answers with the same `FencedWriter`.
        let fenced = self.fenced_epoch.ok_or(StateRefusal::MigrationOutOfOrder {
            from: self.phase,
            to: MigrationPhase::Published,
        })?;
        self.advance(MigrationPhase::Published)?;
        match runtime.publish(self.state, expected, fenced, record) {
            Ok(version) => Ok(MigrationOutcome::Published {
                migration: self,
                version,
            }),
            Err(StateRefusal::LostPublicationRace {
                expected,
                published,
            }) => Ok(MigrationOutcome::Lost {
                migration: Self::begin(self.state, self.safe_point),
                expected,
                published,
            }),
            Err(other) => Err(other),
        }
    }

    /// Step eight: release the source, according to policy.
    ///
    /// The policy is an argument rather than an assumption. [`SourceReleasePolicy::Release`] takes
    /// the source representation out through [`StateRuntime::release_representation`], so the lease
    /// rule applies to it exactly as it applies to any other release: a generation a read lease
    /// still protects is refused here and the migration stays at step eight.
    /// [`SourceReleasePolicy::Retain`] keeps the source registered, which is the policy a rollback
    /// window needs, and the step is still recorded as taken.
    #[allow(clippy::too_many_arguments)]
    pub fn release_source(
        mut self,
        runtime: &StateRuntime,
        backend: &dyn crate::backend::StateRepresentationBackend,
        handle: &crate::handle::LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        source: crate::backend::StateRepresentationHandle,
        policy: SourceReleasePolicy,
    ) -> StateResult<Self> {
        if handle.id() != self.state {
            return Err(StateRefusal::UnknownState { id: handle.id() });
        }
        self.advance(MigrationPhase::SourceReleased)?;
        match policy {
            SourceReleasePolicy::Release => {
                runtime.release_representation(backend, handle, tenant, scope, source)?;
            }
            SourceReleasePolicy::Retain => {}
        }
        Ok(self)
    }

    /// The epoch that fenced the source, once it has been fenced.
    #[must_use]
    pub const fn fenced_epoch(&self) -> Option<WriterEpoch> {
        self.fenced_epoch
    }

    /// The version the target is published against, once it has been snapshotted.
    #[must_use]
    pub const fn expected_version(&self) -> Option<StateVersion> {
        self.expected_version
    }

    /// The conversion path, once the target is reserved.
    #[must_use]
    pub const fn path(&self) -> Option<&TranscodePlan> {
        self.path.as_ref()
    }

    fn advance(&mut self, to: MigrationPhase) -> StateResult<()> {
        match self.phase.next() {
            Some(next) if next == to => {
                self.phase = to;
                Ok(())
            }
            _ => Err(StateRefusal::MigrationOutOfOrder {
                from: self.phase,
                to,
            }),
        }
    }
}

/// What step eight does with the source representation.
///
/// Chapter 17 ends the protocol with "release the source *according to policy*", so the policy is a
/// value the caller supplies rather than a decision this type makes for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceReleasePolicy {
    /// Release the source representation now, through the runtime, under the lease rule.
    Release,
    /// Keep the source registered — a rollback window, or a second reader that has not finished.
    Retain,
}

impl std::fmt::Display for SourceReleasePolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Release => "release",
            Self::Retain => "retain",
        })
    }
}

/// What publishing a migration did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MigrationOutcome {
    /// The target is published and the migration may release the source.
    Published {
        migration: Migration,
        version: StateVersion,
    },
    /// Another publication won. The target is invalidated, the source is still the published state,
    /// and the migration is back at its safe point — the only place chapter 17 lets it retry from.
    Lost {
        migration: Migration,
        expected: StateVersion,
        published: StateVersion,
    },
}

impl MigrationOutcome {
    /// The version, or the refusal that says the CAS was lost.
    pub fn published(self) -> StateResult<(Migration, StateVersion)> {
        match self {
            Self::Published { migration, version } => Ok((migration, version)),
            Self::Lost {
                expected,
                published,
                ..
            } => Err(StateRefusal::LostPublicationRace {
                expected,
                published,
            }),
        }
    }

    #[must_use]
    pub const fn is_published(&self) -> bool {
        matches!(self, Self::Published { .. })
    }
}
