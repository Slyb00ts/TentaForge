// =============================================================================
// File: drafter_cache.rs
// Description: Where a pinned DFlash drafter lives on this machine, and the one fetch that puts it
//              there the first time a model that has one is served (TF-P02-021).
// Example: let directory = drafter_cache::ensure(entry)?;
// =============================================================================

//! **The cache is a directory a fetch made, or nothing.** The directory `--drafter-cache <dir>` names,
//! else `$XDG_CACHE_HOME/tentaforge/drafters`, else `$HOME/.cache/tentaforge/drafters`; each entry in a
//! directory of its own named by the catalogue id. A directory that is there is used as it is —
//! every file it holds is verified against its pin in the read that converts it — and one that is
//! not is fetched once, into a directory the fetch creates (mode 0700), each file checked by length
//! and SHA-256 before it takes its final name. Nothing a download contains is executed.

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;

use tenta_serving::dflash::{CurlTransport, DrafterEntry, PinCheck, fetch};

/// The directory drafters are cached under.
fn root() -> io::Result<PathBuf> {
    root_of(
        named(std::env::args_os()),
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
    )
}

/// **The directory `--drafter-cache <dir>` names among `words`**, the operator's choice of where
/// drafters are kept (read where a drafter is looked up, as `--no-download` is; the parsers of
/// `tenta` and `tenta models` admit the flag and its value).
pub(crate) fn named(words: impl IntoIterator<Item = OsString>) -> Option<PathBuf> {
    let mut words = words.into_iter();
    while let Some(word) = words.next() {
        if word == "--drafter-cache" {
            return words
                .next()
                .filter(|value| !value.is_empty())
                .map(PathBuf::from);
        }
    }
    None
}

/// **The cache's root**: the named directory, else the user's cache directory.
fn root_of(
    named: Option<PathBuf>,
    xdg_cache: Option<OsString>,
    home: Option<OsString>,
) -> io::Result<PathBuf> {
    if let Some(named) = named {
        return Ok(named);
    }
    if let Some(cache) = xdg_cache.filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(cache).join("tentaforge").join("drafters"));
    }
    let home = home.ok_or_else(|| {
        io::Error::other("no --drafter-cache, XDG_CACHE_HOME or HOME names a drafter cache")
    })?;
    Ok(PathBuf::from(home)
        .join(".cache")
        .join("tentaforge")
        .join("drafters"))
}

/// The directory `entry` is (or would be) kept in, for listings.
pub(crate) fn directory(entry: &DrafterEntry) -> Option<PathBuf> {
    root().ok().map(|root| root.join(entry.source_id()))
}

/// The file a cache directory holds once every pinned file in it was verified.
const COMPLETE: &str = ".tenta-verified";

/// **The directory `entry` is in when it is already complete** (the marker [`COMPLETE`] is there),
/// found without fetching, verifying or locking anything: `None` for any other state, which
/// [`ensure`] then settles.
pub(crate) fn cached(entry: &DrafterEntry) -> Option<PathBuf> {
    let directory = root().ok()?.join(entry.source_id());
    directory.join(COMPLETE).is_file().then_some(directory)
}

/// **The directory `entry` is in, fetched first if it is not there yet.** Prints one line when it
/// fetches, so a start that went to the network says so.
///
/// A directory is trusted only once every pinned file in it was verified, which the marker
/// [`COMPLETE`] records. One without it — a fetch killed part-way, or files put there by hand — is
/// verified now: it is marked when every pin holds, and otherwise set aside under a name of its
/// own (never deleted: the operator decides) and the drafter fetched again into a fresh
/// directory. The marker only saves the next start the hashing; the conversion verifies every file
/// it reads again in the same read.
///
/// One process at a time does this for an entry: an exclusive lock on `<id>.lock` beside the
/// directory is held while it verifies, fetches and marks. A directory that cannot be read now is
/// an error, so the command runs without a drafter and the directory is kept.
pub(crate) fn ensure(entry: &DrafterEntry) -> io::Result<PathBuf> {
    ensure_in(
        entry,
        &root()?,
        !crate::models_cmd::downloads_allowed(),
        &mut CurlTransport,
    )
}

/// [`ensure`] over `root`, with downloads switched off or not and the transport to fetch with.
fn ensure_in(
    entry: &DrafterEntry,
    root: &std::path::Path,
    downloads_off: bool,
    transport: &mut dyn tenta_serving::dflash::Transport,
) -> io::Result<PathBuf> {
    std::fs::create_dir_all(root)?;
    // **One process at a time fetches, verifies and marks an entry**: a second waits here, then
    // finds the directory the first left marked.
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(format!("{}.lock", entry.source_id())))?;
    lock.lock()?;
    let directory = root.join(entry.source_id());
    if directory.is_dir() {
        if directory.join(COMPLETE).is_file() {
            return Ok(directory);
        }
        // A directory that cannot be read now is an error (the command runs without a drafter),
        // not a reason to set a possibly good cache aside.
        match tenta_serving::dflash::verify_pinned(entry, &directory).map_err(|refusal| {
            io::Error::other(format!("verifying the drafter cache: {refusal}"))
        })? {
            PinCheck::Verified => {
                mark(&directory)?;
                return Ok(directory);
            }
            PinCheck::Differs(reason) => {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |elapsed| elapsed.as_nanos());
                let aside =
                    directory.with_file_name(format!("{}.unverified-{nanos}", entry.source_id()));
                println!(
                    "tenta drafter_cache={} unverified=true reason=\"{reason}\" set_aside={}",
                    directory.display(),
                    aside.display()
                );
                std::fs::rename(&directory, &aside)?;
            }
        }
    }
    let started = std::time::Instant::now();
    println!(
        "tenta drafter_fetch={} repository={} revision={} into={}",
        entry.id,
        entry.repository,
        entry.revision,
        directory.display()
    );
    fetch(entry, &directory, transport, downloads_off).map_err(|error| {
        io::Error::other(format!("fetching the pinned drafter {}: {error}", entry.id))
    })?;
    mark(&directory)?;
    println!(
        "tenta drafter_fetched={} seconds={:.1}",
        entry.id,
        started.elapsed().as_secs_f64()
    );
    Ok(directory)
}

/// Records that every pinned file in `directory` was verified.
fn mark(directory: &std::path::Path) -> io::Result<()> {
    std::fs::write(directory.join(COMPLETE), b"every pinned file verified\n")
}

#[cfg(test)]
mod tests {
    use super::{COMPLETE, mark};

    /// **`--no-download` stops the pinned-drafter auto-fetch** (the start that found no cached
    /// drafter used to go to the network whatever the switch said): with downloads off and an
    /// empty cache, `ensure` refuses by name, the fake transport is never called and no drafter
    /// directory exists.
    ///
    /// **Mutation.** Pass `false` for `downloads_off` in `ensure`: the transport is called.
    #[test]
    fn a_drafter_start_with_downloads_off_fetches_nothing() {
        struct Counting(usize);
        impl tenta_serving::dflash::Transport for Counting {
            fn fetch(
                &mut self,
                _url: &str,
                _sink: &mut std::fs::File,
                _max: u64,
            ) -> std::io::Result<()> {
                self.0 += 1;
                Ok(())
            }
        }
        let entry = tenta_serving::dflash::CATALOGUE
            .iter()
            .find(|entry| entry.pins_files())
            .expect("a catalogue drafter that pins files");
        let root = std::env::temp_dir().join(format!("tenta-no-download-{}", std::process::id()));
        let _cleared = std::fs::remove_dir_all(&root);
        let mut transport = Counting(0);
        let refused = super::ensure_in(entry, &root, true, &mut transport)
            .expect_err("downloads are off")
            .to_string();
        assert_eq!(transport.0, 0, "the transport was called");
        assert!(
            refused.contains("download refused by --no-download: "),
            "{refused}"
        );
        assert!(!root.join(entry.id).exists(), "a drafter directory exists");
        let _cleared = std::fs::remove_dir_all(&root);
    }

    /// **A directory a killed fetch left does not verify, and a verified one is trusted by its
    /// marker.** The rest of `ensure` needs the network or the real pinned files.
    #[test]
    fn the_marker_is_written_into_the_directory() {
        let directory =
            std::env::temp_dir().join(format!("tenta-drafter-cache-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a scratch directory");
        assert!(!directory.join(COMPLETE).is_file());
        // What a killed fetch leaves: the configuration and a partial weights file. It does not
        // verify, so `ensure` sets it aside rather than trusting it.
        let entry = tenta_serving::dflash::CATALOGUE
            .first()
            .expect("one pinned drafter");
        let config = entry
            .files
            .iter()
            .find(|file| file.path.ends_with("config.json"))
            .expect("a pinned configuration");
        let nested = directory.join(config.path);
        std::fs::create_dir_all(nested.parent().expect("a parent")).expect("nested");
        std::fs::write(&nested, b"{}").expect("a configuration");
        assert!(matches!(
            tenta_serving::dflash::verify_pinned(entry, &directory),
            Ok(tenta_serving::dflash::PinCheck::Differs(_))
        ));
        mark(&directory).expect("marked");
        assert!(directory.join(COMPLETE).is_file());
        std::fs::remove_dir_all(&directory).expect("cleaned");
    }
}
