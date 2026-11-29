// =============================================================================
// File: hub_cache.rs
// Description: The Hugging Face hub caches of this machine: where a pinned hub file may already lie, and where a file this process fetched is left for the hub's own tools.
// Example: let caches = HubCaches::from_environment(); let held = caches.held("owner/repo", revision, "model.bin", bytes, &sha256_hex);
// =============================================================================

//! **One copy of a hub file a machine.** The hub's own tools (and every engine built on them) keep what they download in a cache of one layout:
//! `<cache>/models--<owner>--<name>/blobs/<etag>` holds the bytes and `snapshots/<commit>/<path>` is a link to them; the etag of a large file is its SHA-256.
//! A pinned file of this catalogue is a hub file at an exact commit with a known SHA-256, so it can be **taken** from such a cache instead of downloaded, and
//! **left** there once fetched, as a hard link that costs no bytes. The engine's own cache keeps its layout: a file it took or left is one more name of the same
//! bytes. A file from a hub cache is trusted exactly as a downloaded one is: by its length and SHA-256, hashed here.
//!
//! **Whose bytes a shared name is.** The engine's marker vouches for a verified file without hashing it again, so a name is shared only where nobody but the
//! owner of the engine's cache can write the bytes afterwards ([`bring`]): another user's file, and one its group or everybody may write, is copied. The owner
//! who rewrites a hub cache's file in place rewrites the engine's too; `tenta models verify` hashes again.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The hub caches of a machine, as its environment names them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HubCaches {
    /// Where a hub file may already lie, in the order they are asked.
    pub read: Vec<PathBuf>,
    /// Where a file this process fetched is left: the cache the environment names (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`). An environment
    /// that names none is left alone: nothing is written into a cache nobody pointed at.
    pub publish: Option<PathBuf>,
}

impl HubCaches {
    /// The caches of this process's environment.
    #[must_use]
    pub fn from_environment() -> Self {
        Self::of(|name| {
            std::env::var_os(name)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        })
    }

    /// **The caches a set of variables names**, a pure function of them. The hub's own order decides the named cache: `HF_HUB_CACHE`, else its older name
    /// `HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`. A file is looked for there first, then under `$HF_HOME/hub` (tools that read `HF_HOME` alone write
    /// there whatever the other two say), then in the hub's default places, `$XDG_CACHE_HOME/huggingface/hub` and `~/.cache/huggingface/hub`.
    #[must_use]
    pub fn of(variable: impl Fn(&str) -> Option<PathBuf>) -> Self {
        let home_hub = variable("HF_HOME").map(|home| home.join("hub"));
        let publish = variable("HF_HUB_CACHE")
            .or_else(|| variable("HUGGINGFACE_HUB_CACHE"))
            .or_else(|| home_hub.clone());
        let default_of = |base: PathBuf| base.join("huggingface").join("hub");
        let places = [
            publish.clone(),
            home_hub,
            variable("XDG_CACHE_HOME").map(default_of),
            variable("HOME")
                .or_else(|| variable("USERPROFILE"))
                .map(|home| default_of(home.join(".cache"))),
        ];
        let mut read: Vec<PathBuf> = Vec::new();
        for place in places.into_iter().flatten() {
            if !read.contains(&place) {
                read.push(place);
            }
        }
        Self { read, publish }
    }

    /// **The file a cache holds for a pinned path**: the snapshot of `revision` under `path`, else the blob named by the file's SHA-256, in the first cache that
    /// has one of the pinned length. The answer is the real file behind the hub's links; its digest is the caller's to check.
    #[must_use]
    pub fn held(
        &self,
        repository: &str,
        revision: &str,
        path: &str,
        bytes: u64,
        sha256_hex: &str,
    ) -> Option<PathBuf> {
        self.read.iter().find_map(|cache| {
            let repository = repository_directory(cache, repository);
            [
                repository.join("snapshots").join(revision).join(path),
                repository.join("blobs").join(sha256_hex),
            ]
            .into_iter()
            .find_map(|candidate| {
                let real = fs::canonicalize(candidate).ok()?;
                let meta = fs::metadata(&real).ok()?;
                (meta.is_file() && meta.len() == bytes).then_some(real)
            })
        })
    }

    /// **Leaves a verified file in the named cache**: `blobs/<sha256>` as a hard link of `file` and `snapshots/<revision>/<path>` as the hub's relative link to
    /// it. A snapshot path that is there already (the hub's own tools wrote it, behind a blob of whatever name) is kept and nothing is added. A cache on
    /// another volume takes no link, and no copy is made in its place: the answer is the error, and a pull does not depend on it.
    ///
    /// # Errors
    /// The I/O error of the directory, the hard link or the link.
    #[cfg(unix)]
    pub fn leave(
        &self,
        repository: &str,
        revision: &str,
        path: &str,
        sha256_hex: &str,
        file: &Path,
    ) -> io::Result<()> {
        let Some(cache) = &self.publish else {
            return Ok(());
        };
        let repository = repository_directory(cache, repository);
        let pointer = repository.join("snapshots").join(revision).join(path);
        if fs::symlink_metadata(&pointer).is_ok() {
            return Ok(());
        }
        let blobs = repository.join("blobs");
        fs::create_dir_all(&blobs)?;
        let blob = blobs.join(sha256_hex);
        if fs::symlink_metadata(&blob).is_err() {
            fs::hard_link(file, &blob)?;
        }
        if let Some(parent) = pointer.parent() {
            fs::create_dir_all(parent)?;
        }
        // from `snapshots/<revision>/<path's directories>` up to the repository's directory
        let up = "../".repeat(2 + path.matches('/').count());
        std::os::unix::fs::symlink(format!("{up}blobs/{sha256_hex}"), &pointer)
    }

    /// A system without the hub's links leaves nothing.
    ///
    /// # Errors
    /// None.
    #[cfg(not(unix))]
    pub fn leave(
        &self,
        _repository: &str,
        _revision: &str,
        _path: &str,
        _sha256_hex: &str,
        _file: &Path,
    ) -> io::Result<()> {
        Ok(())
    }
}

/// **Brings a hub cache's file to `to`**: as one more name of its bytes where nobody but the owner of `to`'s directory can change them afterwards, else as a
/// copy.
///
/// # Errors
/// The copy's I/O error (a file this process cannot read).
pub(crate) fn bring(held: &Path, to: &Path) -> io::Result<()> {
    if only_the_owner_writes(held, to) && fs::hard_link(held, to).is_ok() {
        return Ok(());
    }
    fs::copy(held, to).map(drop)
}

/// Whether `held` belongs to the owner of `to`'s directory and neither its group nor everybody may write it.
#[cfg(unix)]
fn only_the_owner_writes(held: &Path, to: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let (Ok(theirs), Some(Ok(ours))) = (fs::metadata(held), to.parent().map(fs::metadata)) else {
        return false;
    };
    theirs.uid() == ours.uid() && theirs.mode() & 0o022 == 0
}

/// A system without owners and modes shares the name.
#[cfg(not(unix))]
fn only_the_owner_writes(_held: &Path, _to: &Path) -> bool {
    true
}

/// `<cache>/models--<owner>--<name>`, the hub's directory of a model repository.
fn repository_directory(cache: &Path, repository: &str) -> PathBuf {
    cache.join(format!("models--{}", repository.replace('/', "--")))
}
