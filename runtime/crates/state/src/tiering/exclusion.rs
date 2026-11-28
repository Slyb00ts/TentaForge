// =============================================================================
// File: exclusion.rs
// Description: The compare half of a journal's generation CAS, taken on the medium instead of in a
//              process, and the boundary that exclusion actually covers.
// Example: journal.advance(&mut store, &bytes)?
// =============================================================================

//! An exclusion that lives in one process's memory excludes one process.
//!
//! `TF-P02-014` shipped a key ring and a nonce registry that persist by republishing their whole
//! in-memory snapshot under one fixed name. Two holders of one directory were excluded by nothing
//! at all: the second one's publish is a temporary write plus a `rename`, and a `rename` replaces
//! whatever it lands on. Reproduced twice — a cryptographically erased key came back `Active`, and
//! two openers issued `Nonce(1)` for one key version, which is nonce reuse under one key and
//! breaks an AEAD outright rather than merely losing a write.
//!
//! `TF-P02-027`'s owner CAS solved the same *shape* one crate over
//! (`tenta_distributed::exclusion`) and its mechanism is reused here: complete the content, `fsync`
//! it, then `link(2)`, where `EEXIST` means somebody else got there first and says so atomically
//! with respect to every other process on the medium. What is **not** reused is its data model. An
//! owner record is written once and never again; a key ring and a nonce registry are mutated for as
//! long as the tier lives, so "install if the name is free" alone would refuse the second mutation
//! rather than the second holder.
//!
//! ## The mechanism: a generation per mutation, and the CAS is the install
//!
//! A journal is a *sequence* of names, `keys.journal.1`, `keys.journal.2`, … Reading it means
//! taking the highest generation the directory holds. Mutating it means:
//!
//! 1. re-read the highest generation **from the medium** — not from what this process remembers,
//!    because the snapshot a mutation applies to is what is there now;
//! 2. apply the mutation to that;
//! 3. install generation *n+1* with [`ExclusiveNameMedium::install_if_absent`].
//!
//! Exactly one holder can install *n+1*. Every other one is told
//! [`StateRefusal::JournalGenerationRaceLost`] and has published nothing, changed nothing and — for
//! the nonce registry — handed out nothing. A retry re-reads and starts from the winner's state, so
//! an erased key is seen as `Destroyed` and the lifecycle refuses the resurrection on its own
//! rules; a nonce is allocated one past the winner's.
//!
//! Two alternatives were considered and rejected here, for reasons that are properties of this data
//! rather than matters of taste:
//!
//! - **A lock file held for the mutation.** It would work, and a holder that dies leaves the key
//!   ring unusable until an operator breaks the lock — and breaking a lock honestly needs either
//!   synchronized clocks or a fencing authority, neither of which P02 has. A generation CAS has no
//!   stuck mode: a dead holder installed a generation or it did not.
//! - **Read the fixed name, compare, then write it.** The compare and the write are two operations
//!   and two holders can both pass the compare. That is the defect being fixed, restated.
//!
//! ## Failure modes of the mechanism, written down
//!
//! - **A crash between the staging write and the link** leaves a `…​.staging-<pid>-<n>` file. It is
//!   under a name no reader parses as a generation, so it is garbage that costs bytes and never
//!   correctness.
//! - **A crash between the link and the directory sync** can lose the name on a filesystem that has
//!   not made the directory entry durable. What survives is the *previous* generation, never a
//!   half-installed one: the content was whole and synced before the name existed.
//! - **A crash after the install and before the sweep** leaves a superseded generation behind.
//!   Readers take the highest, so it is garbage too; the sweep is best effort and its failure
//!   cannot change an outcome that is already installed.
//! - **A reader whose chosen generation is swept between the listing and the read** re-lists, up to
//!   [`GenerationJournal::READ_ATTEMPTS`] times, and then refuses. It never falls back to a lower
//!   generation, because a lower generation is a stale key ring.
//! - **The boundary is one directory.** See [`ExclusionBoundary`]: this excludes holders of one
//!   directory on one filesystem whose `link(2)` is atomic and reports `EEXIST`. It says nothing
//!   about two nodes with two copies of the store, and nothing about NFS has been run.

use crate::error::{StateRefusal, StateResult};
use crate::tiering::persistent::BlockStore;

/// What a medium's exclusion actually covers.
///
/// It is a value rather than a paragraph because an invariant stated without its boundary is how
/// this campaign's three exclusion defects were written: the property held, inside one process, and
/// the card claimed it unconditionally. A caller can read this, print it into an evidence artifact
/// and assert on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExclusionBoundary {
    /// Holders inside **one process**, and nothing else. Two processes on one such medium are not
    /// excluded, because the medium is a data structure one of them owns.
    OneProcess,
    /// Every holder of **one directory on one filesystem** whose `link(2)` is atomic and reports
    /// `EEXIST` — every local Linux filesystem. Not established for NFS: `link` is the primitive
    /// the NFS lock recipes were built on, and nothing here has been run on NFS. Two directories,
    /// or two nodes with two copies, are two authorities and are not covered.
    OneDirectoryOnOneFilesystem,
}

impl ExclusionBoundary {
    /// One line for an evidence artifact.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneProcess => "one process; two processes on this medium are not excluded",
            Self::OneDirectoryOnOneFilesystem => {
                "one directory on one filesystem where link(2) is atomic and reports EEXIST; \
                 not established for NFS; two directories are two authorities"
            }
        }
    }
}

impl std::fmt::Display for ExclusionBoundary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A medium that can install a name **only if the name is free**.
///
/// The trait is separate from [`BlockStore`] because `BlockStore::publish` is unconditional by
/// design — the manifest publication wants to replace what is there — and a journal that is
/// mutated by several holders wants the opposite. A medium that implemented this by reading and
/// then writing would not satisfy it: the read and the install are required to be one operation
/// with respect to every other holder inside [`Self::exclusion_boundary`].
pub trait ExclusiveNameMedium: BlockStore {
    /// Installs `bytes` under `name` if and only if the name is free, atomically with respect to
    /// every other holder inside the boundary, and durably before it answers `Ok`.
    ///
    /// # Errors
    ///
    /// [`StateRefusal::NameAlreadyHeld`] when the name is taken — a *lost* install, not a broken
    /// one, and nothing was written. It is a refusal rather than a status enum because that is
    /// already this crate's vocabulary for a lost compare-and-swap:
    /// `StateVersionStore::compare_and_publish` answers a lost CAS the same way, and a caller that
    /// matched on `is_err()` here would be unable to tell a loss from an I/O failure — which is the
    /// distinction this whole mechanism exists to make. `tenta_distributed::exclusion` states the
    /// same outcome as an `ExclusiveInstall` enum because its loser needs the *bytes* the winner
    /// installed, to answer `owner_of`; no caller here does, and a second definition of one concept
    /// is what this campaign has spent two days removing.
    fn install_if_absent(&mut self, name: &str, bytes: &[u8]) -> StateResult<()>;

    /// Every name on the medium that starts with `prefix`, read from the medium rather than from
    /// anything this process remembers.
    fn names_with_prefix(&self, prefix: &str) -> StateResult<Vec<String>>;

    /// What this medium's exclusion covers. Nothing outside it is excluded by anything here.
    fn exclusion_boundary(&self) -> ExclusionBoundary;
}

/// A journal published as `<name>.<generation>` and advanced by a compare-and-swap on the medium.
///
/// It holds no contents: decoding them is the owner's, and this type owns only which generation is
/// current and how the next one is installed. That split is deliberate — the key ring and the nonce
/// registry have nothing in common except the way they reach the medium, and it is that way that
/// was broken in both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationJournal {
    name: &'static str,
    generation: u64,
}

impl GenerationJournal {
    /// How many times a read re-lists when the generation it chose is swept under it.
    ///
    /// A sweep only ever removes generations *below* the highest, so a re-listing sees a higher one
    /// each time; this bound exists so a pathological medium ends in a refusal rather than a loop.
    pub const READ_ATTEMPTS: usize = 8;

    /// The current generation's contents, and the journal positioned at it.
    ///
    /// A directory with no generation of this name answers generation 0 and no contents, which is
    /// what an empty ring is.
    pub fn open<S: ExclusiveNameMedium>(
        store: &S,
        name: &'static str,
    ) -> StateResult<(Self, Option<Vec<u8>>)> {
        let prefix = format!("{name}.");
        for _ in 0..Self::READ_ATTEMPTS {
            let Some(generation) = Self::highest(store, &prefix)? else {
                return Ok((
                    Self {
                        name,
                        generation: 0,
                    },
                    None,
                ));
            };
            if let Some(bytes) = store.read(&format!("{name}.{generation}"))? {
                return Ok((Self { name, generation }, Some(bytes)));
            }
            // The generation was swept between the listing and the read. Re-list: the sweep removes
            // only generations below the highest, so the next listing sees a higher one.
        }
        Err(StateRefusal::JournalGenerationUnstable { journal: name })
    }

    /// Which generation these contents came from.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Installs the next generation, or refuses because another holder installed it first.
    ///
    /// # Errors
    ///
    /// [`StateRefusal::JournalGenerationRaceLost`] when the next generation is already on the
    /// medium. Nothing was written and this journal is unchanged; a caller re-opens and re-applies.
    pub fn advance<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        bytes: &[u8],
    ) -> StateResult<()> {
        let next = self
            .generation
            .checked_add(1)
            .ok_or(StateRefusal::JournalGenerationExhausted { journal: self.name })?;
        match store.install_if_absent(&format!("{}.{next}", self.name), bytes) {
            Err(StateRefusal::NameAlreadyHeld { .. }) => {
                Err(StateRefusal::JournalGenerationRaceLost {
                    journal: self.name,
                    generation: next,
                })
            }
            Err(other) => Err(other),
            Ok(()) => {
                self.generation = next;
                self.sweep(store, next);
                Ok(())
            }
        }
    }

    /// Removes generations the install has superseded.
    ///
    /// Best effort by construction: the outcome is already installed and durable, and turning a
    /// failed removal into a refusal would be a lie about a journal that is there. What is left
    /// behind is a file under a name every reader skips.
    fn sweep<S: ExclusiveNameMedium>(&self, store: &mut S, current: u64) {
        let prefix = format!("{}.", self.name);
        let Ok(names) = store.names_with_prefix(&prefix) else {
            return;
        };
        for name in names {
            let Some(generation) = Self::generation_of(&name, &prefix) else {
                continue;
            };
            if generation < current {
                drop(store.remove(&name));
            }
        }
    }

    fn highest<S: ExclusiveNameMedium>(store: &S, prefix: &str) -> StateResult<Option<u64>> {
        let mut highest = None;
        for name in store.names_with_prefix(prefix)? {
            let Some(generation) = Self::generation_of(&name, prefix) else {
                continue;
            };
            if highest.is_none_or(|current| generation > current) {
                highest = Some(generation);
            }
        }
        Ok(highest)
    }

    /// The generation a name carries, or `None` when the name is not one of this journal's.
    ///
    /// A staging file left by a crashed install is exactly this case: `keys.journal.7.staging-91-0`
    /// does not parse as a number and is therefore never a generation, never read and never swept.
    fn generation_of(name: &str, prefix: &str) -> Option<u64> {
        name.strip_prefix(prefix)?.parse::<u64>().ok()
    }
}
