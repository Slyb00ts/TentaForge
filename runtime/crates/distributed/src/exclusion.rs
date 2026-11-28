// =============================================================================
// File: exclusion.rs
// Description: The compare half of the owner CAS, taken on the medium instead of in a process.
// Example: match medium.install_exclusive(&name, &bytes)? { ExclusiveInstall::Installed => .. };
// =============================================================================

//! An exclusion that lives in one process's memory excludes one process.
//!
//! `TF-P02-027` shipped an owner compare-and-swap whose compare half read a `BTreeMap` seeded when
//! the store was opened. Two threads sharing one store were excluded by it, because they shared the
//! map; **two stores opened on one directory were not**, and both published — the second overwriting
//! the first, silently, because the publication underneath is a temporary write plus a rename and a
//! rename replaces whatever it lands on. Two processes racing for ownership of one request is the
//! exact scenario a distributed handoff exists to prevent, so the compare has to happen where both
//! processes can see it: on the medium.
//!
//! ## The mechanism: complete content, then `link(2)`
//!
//! [`DirectoryRecords::install_exclusive`] writes the record to a staging name unique to this
//! process and this attempt, `fsync`s it, and then hard-links the staging name to the record's
//! name. `link(2)` fails with `EEXIST` when the destination exists and it does so atomically, so of
//! any number of processes offering a record for one request exactly one link succeeds and every
//! other one is told, by the kernel, that somebody else got there first. The directory is `fsync`ed
//! after a successful link, so the name is durable before the caller is told it owns the request.
//!
//! Three alternatives were considered and rejected for reasons that are properties of this
//! protocol rather than matters of taste:
//!
//! - **`O_EXCL` create, then write.** The name appears before the content does, so a reader between
//!   the create and the write sees an owner record of zero bytes. Chapter 29 has readers — every
//!   `owner_of` — and a record that decodes to nothing is worse than no record.
//! - **`rename` that refuses to replace** (`renameat2` with `RENAME_NOREPLACE`). Equivalent
//!   semantics, and it would also delete the staging name for free, but it is a Linux-specific
//!   syscall with no `std` wrapper and unsupported on some filesystems, where it fails with
//!   `EINVAL` — a refusal that would have to be told apart from a real one. `link(2)` is POSIX and
//!   has one meaning everywhere it works.
//! - **A lock file with a durable fence.** A holder that dies leaves the request unclaimable until
//!   somebody breaks the lock, and breaking it needs either synchronized clocks — which this card
//!   forbids in as many words, leases must not assume them — or a fencing authority, which is the
//!   replicated control plane P02 does not have. It trades a *lost* invariant for a *stuck*
//!   request, and there is no honest rule here for unsticking it.
//!
//! ## Failure modes of the mechanism, written down
//!
//! - **A crash between the staging write and the link** leaves a `…​.staging-<pid>-<n>` file. It is
//!   garbage under a name nothing reads and nothing decodes; it is never a record. It costs bytes
//!   until the directory is swept, and it never costs correctness.
//! - **A crash between the link and the directory `fsync`** can lose the name on a filesystem that
//!   has not yet made the directory entry durable. What survives is *no* owner, never a second one:
//!   the walk in `crash_between_import_commit_and_owner_cas_leaves_exactly_one_owner` is the same
//!   answer as its fault point 14.
//! - **A loser of a genuine simultaneous race has already spent its `HandoffPublish` token** by the
//!   time the link refuses, because the token is consumed before the record is offered — that order
//!   is the card's contract and is not negotiable. What it leaves is the orphan chapter 29 names: a
//!   consumed admission, an immutable intent, and no publication. A loser refused at the earlier
//!   read spends nothing at all; see [`crate::ownership::OwnershipStore::publish`].
//! - **A filesystem where `link(2)` is not atomic, or does not report `EEXIST`, breaks the
//!   exclusion.** Every local Linux filesystem does both. NFS is the case with a history — `link`
//!   is the primitive NFS lock recipes were built on precisely because `O_EXCL` was unreliable on
//!   NFSv2, but nothing in this card has been run on NFS and the evidence says so rather than
//!   implying coverage.
//! - **Two directories are two authorities.** This excludes writers on one directory. It says
//!   nothing about two nodes with two copies of the store, which is the replicated control plane
//!   chapter 28 asks for and this card does not build.

use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tenta_state::StateRefusal;
use tenta_state::tiering::persistent::{BlockStore, FileBlockStore};

/// Makes every staging name unique within a process, so two attempts in one process cannot write
/// over each other's half-built record before either is linked.
static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// What one attempt to install a record under a name found.
#[derive(Debug, PartialEq, Eq)]
pub enum ExclusiveInstall {
    /// This caller installed the record, and no other caller did.
    Installed,
    /// Somebody else installed one first. These are the bytes that are there.
    AlreadyHeld(Vec<u8>),
}

/// A medium that can install a record **only if its name is free**.
///
/// The trait exists so the ownership store cannot reach an unconditional write: the only way it has
/// to put an owner record on a medium is one that refuses when a record is already there. A medium
/// that implemented this by checking and then writing would not satisfy it — the check and the
/// install are required to be one operation against every other process on the same medium.
pub trait ExclusiveRecordMedium {
    /// Installs `bytes` under `name` if and only if nothing is installed under it, atomically with
    /// respect to every other process on the same medium, and durably before it answers
    /// [`ExclusiveInstall::Installed`].
    fn install_exclusive(&mut self, name: &str, bytes: &[u8]) -> HandoffResult<ExclusiveInstall>;

    /// The record under one name, read from the medium rather than from anything remembered.
    fn read_record(&self, name: &str) -> HandoffResult<Option<Vec<u8>>>;

    /// What the medium is, for the evidence artifact: the filesystem and how it is mounted.
    fn description(&self) -> String;
}

fn medium_failure(error: &std::io::Error) -> HandoffError {
    HandoffError::from(StateRefusal::StoreIo { kind: error.kind() })
}

/// Records as files under one directory, excluded by `link(2)`.
#[derive(Debug)]
pub struct DirectoryRecords {
    root: PathBuf,
    /// Only for reads and for the mount description, so this crate does not carry a second copy of
    /// either. Nothing here ever calls its unconditional `publish`.
    files: FileBlockStore,
}

impl DirectoryRecords {
    /// Opens the directory, creating it.
    pub fn open(root: &Path) -> HandoffResult<Self> {
        let files = FileBlockStore::open(root)?;
        Ok(Self {
            root: root.to_path_buf(),
            files,
        })
    }

    /// The name a record is offered under before it is linked into place.
    fn staging_name(name: &str) -> String {
        format!(
            "{name}.staging-{}-{}",
            std::process::id(),
            STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        )
    }

    /// Makes the directory's own entries durable. A linked name that the directory has not recorded
    /// is a name a crash can still take.
    ///
    /// Windows has no directory flush: a directory cannot be opened as a file there (the open is
    /// refused), and NTFS journals the link itself, so the step is empty on that platform.
    #[cfg(windows)]
    fn sync_directory(&self) -> HandoffResult<()> {
        Ok(())
    }

    /// Makes the directory's own entries durable (see the Windows arm above for that platform).
    #[cfg(not(windows))]
    fn sync_directory(&self) -> HandoffResult<()> {
        let directory = fs::File::open(&self.root).map_err(|error| medium_failure(&error))?;
        directory
            .sync_all()
            .map_err(|error| medium_failure(&error))?;
        Ok(())
    }

    /// Deletes a staging name once the outcome is already decided.
    ///
    /// Its failure cannot change that outcome: what is left behind is a file under a name nothing
    /// reads and nothing decodes, and turning it into a refusal would be a lie about a record that
    /// is installed. So it is dropped deliberately here, and nowhere else.
    fn discard_staging(path: &Path) {
        drop(fs::remove_file(path));
    }
}

impl ExclusiveRecordMedium for DirectoryRecords {
    fn install_exclusive(&mut self, name: &str, bytes: &[u8]) -> HandoffResult<ExclusiveInstall> {
        let target = self.root.join(name);
        let staging = self.root.join(Self::staging_name(name));

        // The content is complete and durable before the name exists. `link` is the only step that
        // makes it visible, and it makes it visible whole.
        let mut file = fs::File::create(&staging).map_err(|error| medium_failure(&error))?;
        if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
            drop(file);
            Self::discard_staging(&staging);
            return Err(medium_failure(&error));
        }
        drop(file);

        match fs::hard_link(&staging, &target) {
            Ok(()) => {
                let synced = self.sync_directory();
                Self::discard_staging(&staging);
                synced?;
                Ok(ExclusiveInstall::Installed)
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                Self::discard_staging(&staging);
                // `EEXIST` says a record is there; a record that is there is readable, because it
                // was whole before its name existed. If it is not, that is a corruption to refuse,
                // not an absence to publish over.
                match self.read_record(name)? {
                    Some(held) => Ok(ExclusiveInstall::AlreadyHeld(held)),
                    None => Err(HandoffError::new(HandoffErrorKind::RecordNotFound {
                        name: name.to_owned(),
                    })),
                }
            }
            Err(error) => {
                Self::discard_staging(&staging);
                Err(medium_failure(&error))
            }
        }
    }

    fn read_record(&self, name: &str) -> HandoffResult<Option<Vec<u8>>> {
        Ok(self.files.read(name)?)
    }

    fn description(&self) -> String {
        self.files.description()
    }
}
