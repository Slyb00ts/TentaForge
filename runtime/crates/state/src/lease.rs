// =============================================================================
// File: lease.rs
// Description: Two leases and one rule: a read lease pins a generation until its event completes,
//              and a writer lease is single and carries the epoch a fence retires.
// Example: let lease = ledger.take_read(representation, generation, event)?;
// =============================================================================

use crate::error::{StateRefusal, StateResult};
use crate::identity::StateId;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{StateVersion, WriterEpoch};
use tenta_memory::{EventId, RepresentationGeneration, RepresentationId};

/// The identity of one read lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateReadLeaseId(u64);

impl StateReadLeaseId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for StateReadLeaseId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "read-lease:{}", self.0)
    }
}

/// One pin on a resolved representation.
///
/// It names the exact generation it was resolved against, and that is what makes it a pin rather
/// than a note: a relocation that advanced the generation produced a different physical placement,
/// and a lease that did not name one could not say which placement it was protecting.
///
/// The fields are private and there is no public constructor: a lease is something the ledger
/// issued, and a value a caller assembled would be a claim that something is protected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateReadLease {
    id: StateReadLeaseId,
    state: StateId,
    representation: RepresentationId,
    generation: RepresentationGeneration,
    version: StateVersion,
    until: EventId,
}

impl StateReadLease {
    #[must_use]
    pub const fn id(&self) -> StateReadLeaseId {
        self.id
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    /// The version that was published when this lease was taken.
    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    /// The event whose completion ends this lease.
    #[must_use]
    pub const fn until(&self) -> EventId {
        self.until
    }
}

/// The single writer of one logical state.
///
/// Single-writer is a property of the ledger, not of good behaviour: [`StateLeaseLedger::take_writer`]
/// refuses while another lease is live, and the epoch it carries is what a fence retires. A writer
/// that lost its epoch still holds a value that looks like a lease — which is exactly why `append`
/// compares the epoch rather than the lease's existence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateWriterLease {
    state: StateId,
    epoch: WriterEpoch,
}

impl StateWriterLease {
    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn epoch(&self) -> WriterEpoch {
        self.epoch
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadRecord {
    state: StateId,
    representation: RepresentationId,
    generation: RepresentationGeneration,
    until: EventId,
    settled: bool,
}

/// Who holds what, and what may therefore not be released.
///
/// This is the state runtime's own ledger and it is deliberately separate from `tenta-memory`'s:
/// that one protects buffers against release, this one protects a *generation of a representation*
/// against release and against being advanced. The two answer different questions and folding them
/// together would make "is this buffer still in use" and "is this placement still the one a submit
/// resolved" one flag.
#[derive(Clone, Debug, Default)]
pub struct StateLeaseLedger {
    reads: BTreeMap<u64, ReadRecord>,
    writers: BTreeMap<u64, WriterRecord>,
    next_read: u64,
}

/// Who owns the write side of one state, and whether the owner has taken its lease.
///
/// The two are not the same question. A fence installs an epoch without handing anybody a lease —
/// the fencer may be a migration, which publishes with the epoch and never appends — so the slot
/// can be owned and unleased. `leased` is what keeps single-writer meaning what it says while that
/// is true: the epoch may be claimed once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WriterRecord {
    epoch: WriterEpoch,
    leased: bool,
}

impl StateLeaseLedger {
    #[must_use]
    pub fn new() -> Self {
        Self {
            reads: BTreeMap::new(),
            writers: BTreeMap::new(),
            next_read: 1,
        }
    }

    /// Pins a representation's generation until an event completes.
    pub fn take_read(
        &mut self,
        state: StateId,
        representation: RepresentationId,
        generation: RepresentationGeneration,
        version: StateVersion,
        until: EventId,
    ) -> StateResult<StateReadLease> {
        let id = StateReadLeaseId(self.next_read);
        self.next_read = self
            .next_read
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: self.next_read })?;
        self.reads.insert(
            id.get(),
            ReadRecord {
                state,
                representation,
                generation,
                until,
                settled: false,
            },
        );
        Ok(StateReadLease {
            id,
            state,
            representation,
            generation,
            version,
            until,
        })
    }

    /// Ends a lease because its event completed.
    pub fn complete_read(&mut self, lease: StateReadLeaseId) -> StateResult<()> {
        let record = self
            .reads
            .get_mut(&lease.get())
            .ok_or(StateRefusal::ReadLeaseNotActive)?;
        if record.settled {
            return Err(StateRefusal::ReadLeaseNotActive);
        }
        record.settled = true;
        Ok(())
    }

    /// How many live leases protect one generation of one representation.
    #[must_use]
    pub fn protecting(
        &self,
        representation: RepresentationId,
        generation: RepresentationGeneration,
    ) -> usize {
        self.reads
            .values()
            .filter(|record| {
                !record.settled
                    && record.representation == representation
                    && record.generation == generation
            })
            .count()
    }

    /// Refuses a release or a generation change while a lease is live.
    ///
    /// The card's rule and invariant 13's: nothing a lease protects is freed before the protected
    /// event completes. It is a method rather than a check at each call site for the reason every
    /// such rule in this tree is: a check a caller has to remember is one a caller eventually
    /// forgets.
    pub fn admit_release(
        &self,
        representation: RepresentationId,
        generation: RepresentationGeneration,
    ) -> StateResult<()> {
        let active = self.protecting(representation, generation);
        if active > 0 {
            return Err(StateRefusal::GenerationProtectedByLease { active });
        }
        Ok(())
    }

    /// Takes the single writer lease of a state, refusing a second one.
    pub fn take_writer(
        &mut self,
        state: StateId,
        epoch: WriterEpoch,
    ) -> StateResult<StateWriterLease> {
        if let Some(holder) = self.writers.get(&state.get()) {
            return Err(StateRefusal::WriterAlreadyLeased {
                holder: holder.epoch,
            });
        }
        self.writers.insert(
            state.get(),
            WriterRecord {
                epoch,
                leased: true,
            },
        );
        Ok(StateWriterLease { state, epoch })
    }

    /// Issues the lease of an epoch that is already the live one, once.
    ///
    /// This is the other half of [`Self::fence_writer`]. A fence replaces the owner and hands back
    /// an epoch; whoever is meant to write next turns that epoch into a lease here. The epoch has
    /// to match the live one — a claim on a stale epoch is [`StateRefusal::FencedWriter`], the same
    /// refusal an append gets — and an epoch that has already been leased is
    /// [`StateRefusal::WriterAlreadyLeased`], because two lease values over one epoch would be two
    /// writers.
    pub fn claim_writer(
        &mut self,
        state: StateId,
        epoch: WriterEpoch,
    ) -> StateResult<StateWriterLease> {
        let record = self
            .writers
            .get_mut(&state.get())
            .ok_or(StateRefusal::WriterLeaseNotActive)?;
        if record.epoch != epoch {
            return Err(StateRefusal::FencedWriter {
                held: epoch,
                current: record.epoch,
            });
        }
        if record.leased {
            return Err(StateRefusal::WriterAlreadyLeased {
                holder: record.epoch,
            });
        }
        record.leased = true;
        Ok(StateWriterLease { state, epoch })
    }

    /// Whether a writer lease is the live one for its state and carries the live epoch.
    pub fn writer_is_active(&self, lease: &StateWriterLease) -> StateResult<()> {
        self.epoch_is_live(lease.state(), lease.epoch())
    }

    /// Whether an epoch is still the live writer epoch of a state.
    ///
    /// The lease-less half of [`Self::writer_is_active`], and the one publication uses. A caller
    /// that is about to publish holds an epoch rather than a lease — a migration fenced the source
    /// and owns the epoch the fence installed, never a `StateWriterLease` — and the question at
    /// publication time is only ever "is this still the owner", asked under the lock that a fence
    /// takes to stop being the answer.
    pub fn epoch_is_live(&self, state: StateId, epoch: WriterEpoch) -> StateResult<()> {
        match self.writers.get(&state.get()) {
            Some(live) if live.epoch == epoch => Ok(()),
            Some(live) => Err(StateRefusal::FencedWriter {
                held: epoch,
                current: live.epoch,
            }),
            None => Err(StateRefusal::WriterLeaseNotActive),
        }
    }

    /// Fences the current writer and installs the next epoch.
    ///
    /// The old lease value survives in the old writer's hands — it has to, because a fence is
    /// something that happens *to* a writer rather than something it agrees to. What it no longer
    /// does is pass [`Self::writer_is_active`].
    ///
    /// The slot is left owned and unleased, so [`Self::claim_writer`] can hand the write side to
    /// whoever the fence was for.
    pub fn fence_writer(&mut self, state: StateId, next: WriterEpoch) -> StateResult<WriterEpoch> {
        let previous = self.writers.insert(
            state.get(),
            WriterRecord {
                epoch: next,
                leased: false,
            },
        );
        Ok(previous.map_or(next, |record| record.epoch))
    }

    /// Releases the writer lease of a state.
    pub fn release_writer(&mut self, lease: &StateWriterLease) -> StateResult<()> {
        self.writer_is_active(lease)?;
        self.writers.remove(&lease.state().get());
        Ok(())
    }

    /// The live writer epoch of a state, if there is one.
    #[must_use]
    pub fn writer_epoch(&self, state: StateId) -> Option<WriterEpoch> {
        self.writers.get(&state.get()).map(|record| record.epoch)
    }

    #[must_use]
    pub fn live_reads(&self) -> usize {
        self.reads.values().filter(|record| !record.settled).count()
    }
}
