// =============================================================================
// File: lib.rs
// Description: Where a test finds a model file and keeps the dumps it compares: one directory a machine, named in one place, so no test, example or comment carries a machine's own path.
// Example: let gguf = tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf");
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **Why this is here.** A card test needs a real model, gigabytes that are in no repository. Each
//! test used to name the file where the machine it was written on kept it, so the tree carried one
//! machine's directories (and a user's name) in hundreds of places and ran nowhere else unchanged.
//! Every such test now names its file relative to one directory, [`root`], and this crate is the
//! only place that says where that directory is.
//!
//! **The directory**, the first of these that is set:
//!
//! 1. the variable [`ROOT_VARIABLE`], a test instrument (the engine reads no such variable);
//! 2. `$XDG_CACHE_HOME/tentaforge/test-models`;
//! 3. `%LOCALAPPDATA%\tentaforge\test-models` on Windows, `~/Library/Caches/tentaforge/test-models`
//!    on macOS, `~/.cache/tentaforge/test-models` elsewhere.
//!
//! A test that keeps a dump for a later run to compare (a reference's rows, an oracle's logits)
//! keeps it under the same directory, in a directory of its own name: it is what the next run
//! reads, as a model is.
//!
//! A machine that keeps its models somewhere else links that place there once. A file a test names
//! and the machine lacks fails that test at its open, by the file's whole path.
//!
//! **A model the engine itself downloaded** (`tenta models pull`) is named under the engine's own
//! cache, [`cache_root`], by the rule `tenta-fetch` states: [`CACHE_VARIABLE`], else
//! `tentaforge/models` beside the directory above.
//!
//! This is a development edge only: no shipped binary holds a line of it.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

/// The variable that names the directory, for a machine that does not use the default.
pub const ROOT_VARIABLE: &str = "TENTA_TEST_MODELS";

/// The variable that names the engine's model cache (`tenta-fetch`'s own rule).
pub const CACHE_VARIABLE: &str = "TENTA_MODEL_CACHE";

/// What the directory is read from, so the rule can be tested without the process's own variables.
#[derive(Clone, Debug, Default)]
pub struct Places {
    /// [`ROOT_VARIABLE`].
    pub named: Option<OsString>,
    /// [`CACHE_VARIABLE`].
    pub named_cache: Option<OsString>,
    /// `XDG_CACHE_HOME`.
    pub cache: Option<OsString>,
    /// `LOCALAPPDATA` (read on Windows).
    pub local_data: Option<OsString>,
    /// The home directory.
    pub home: Option<PathBuf>,
}

/// Which of the per-system defaults applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum System {
    Windows,
    MacOs,
    Other,
}

impl System {
    /// The system this was built for.
    #[must_use]
    pub const fn built_for() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Other
        }
    }
}

fn set(value: &Option<OsString>) -> Option<&OsString> {
    value.as_ref().filter(|v| !v.is_empty())
}

/// The system's cache directory with `tentaforge/<leaf>` under it; with nothing to go by (no
/// variable and no home) the relative `<leaf>`, so a test fails at its open and names a path.
fn under_the_cache(places: &Places, system: System, leaf: &str) -> PathBuf {
    if let Some(cache) = set(&places.cache) {
        return Path::new(cache).join("tentaforge").join(leaf);
    }
    let base = match system {
        System::Windows => set(&places.local_data).map(PathBuf::from),
        System::MacOs => places
            .home
            .as_ref()
            .map(|h| h.join("Library").join("Caches")),
        System::Other => places.home.as_ref().map(|h| h.join(".cache")),
    };
    match base {
        Some(base) => base.join("tentaforge").join(leaf),
        None => PathBuf::from(leaf),
    }
}

/// **The test models' directory under the rule of the crate's doc.**
#[must_use]
pub fn root_of(places: &Places, system: System) -> PathBuf {
    match set(&places.named) {
        Some(named) => PathBuf::from(named),
        None => under_the_cache(places, system, "test-models"),
    }
}

/// **The engine's model cache under the rule of the crate's doc.**
#[must_use]
pub fn cache_root_of(places: &Places, system: System) -> PathBuf {
    match set(&places.named_cache) {
        Some(named) => PathBuf::from(named),
        None => under_the_cache(places, system, "models"),
    }
}

fn places_of_the_process() -> Places {
    Places {
        named: std::env::var_os(ROOT_VARIABLE),
        named_cache: std::env::var_os(CACHE_VARIABLE),
        cache: std::env::var_os("XDG_CACHE_HOME"),
        local_data: std::env::var_os("LOCALAPPDATA"),
        home: std::env::home_dir(),
    }
}

/// The directory this process's tests read their models from.
#[must_use]
pub fn root() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| root_of(&places_of_the_process(), System::built_for()))
        .clone()
}

/// The engine's model cache as this process's tests read it.
#[must_use]
pub fn cache_root() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| cache_root_of(&places_of_the_process(), System::built_for()))
        .clone()
}

/// A path's text for as long as the process lives, one text a path, so a test can hold it where it
/// held a literal.
fn kept(whole: PathBuf) -> &'static str {
    static GIVEN: OnceLock<Mutex<BTreeMap<PathBuf, &'static str>>> = OnceLock::new();
    let mut given = GIVEN
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(known) = given.get(&whole) {
        return known;
    }
    let text: &'static str = Box::leak(whole.to_string_lossy().into_owned().into_boxed_str());
    given.insert(whole, text);
    text
}

fn joined(root: PathBuf, relative: &str) -> PathBuf {
    if relative.is_empty() {
        root
    } else {
        root.join(relative)
    }
}

/// **The file a test names**, `relative` under [`root`] (the directory itself for an empty name).
#[must_use]
pub fn path(relative: &str) -> &'static str {
    kept(joined(root(), relative))
}

/// **A file of a model the engine downloaded**, `relative` under [`cache_root`].
#[must_use]
pub fn cached(relative: &str) -> &'static str {
    kept(joined(cache_root(), relative))
}

/// **Whether a file has large holes**: less than half of its length lies on the disk, as in a copy that keeps the first layers of
/// a model and its whole length. A test that reads such a model whole computes with zeros and proves nothing, so it asks this
/// first. A file that is not there has none, and neither has any on a system that does not say.
#[must_use]
pub fn has_holes(file: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        file.metadata()
            .is_ok_and(|found| found.blocks().saturating_mul(512) < found.len() / 2)
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn places(named: &str, cache: &str, local: &str, home: &str) -> Places {
        let some = |text: &str| (!text.is_empty()).then(|| OsString::from(text));
        Places {
            named: some(named),
            named_cache: None,
            cache: some(cache),
            local_data: some(local),
            home: (!home.is_empty()).then(|| PathBuf::from(home)),
        }
    }

    /// **The directory is the first place that is set, and no place is a machine's own.**
    ///
    /// **Mutations (run):** the named variable read only where no cache directory is set: the
    /// first case answers the cache's directory. An empty variable taken as set: the case of an
    /// empty name answers an empty path.
    #[test]
    fn the_directory_is_the_first_place_that_is_set() {
        let all = places("/named", "/cache", "/local", "/home/someone");
        assert_eq!(root_of(&all, System::Other), PathBuf::from("/named"));
        let unnamed = places("", "/cache", "/local", "/home/someone");
        assert_eq!(
            root_of(&unnamed, System::Other),
            PathBuf::from("/cache/tentaforge/test-models")
        );
        let home_only = places("", "", "/local", "/home/someone");
        assert_eq!(
            root_of(&home_only, System::Other),
            PathBuf::from("/home/someone/.cache/tentaforge/test-models")
        );
        assert_eq!(
            root_of(&home_only, System::MacOs),
            PathBuf::from("/home/someone/Library/Caches/tentaforge/test-models")
        );
        assert_eq!(
            root_of(&home_only, System::Windows),
            Path::new("/local").join("tentaforge").join("test-models")
        );
        assert_eq!(
            root_of(&places("", "", "", ""), System::Other),
            PathBuf::from("test-models")
        );
        // a variable set to nothing names nothing
        let empty = Places {
            named: Some(OsString::new()),
            ..home_only.clone()
        };
        assert_eq!(
            root_of(&empty, System::Other),
            PathBuf::from("/home/someone/.cache/tentaforge/test-models")
        );
        // the engine's own cache: its variable, else `models` beside the test models
        assert_eq!(
            cache_root_of(&home_only, System::Other),
            PathBuf::from("/home/someone/.cache/tentaforge/models")
        );
        let named_cache = Places {
            named_cache: Some(OsString::from("/elsewhere")),
            ..all
        };
        assert_eq!(
            cache_root_of(&named_cache, System::Other),
            PathBuf::from("/elsewhere")
        );
    }

    #[test]
    fn a_file_is_under_the_directory_and_given_once() {
        let file = path("bench/some-model.gguf");
        assert!(Path::new(file).ends_with("bench/some-model.gguf"));
        assert!(Path::new(file).starts_with(root()));
        assert!(std::ptr::eq(file, path("bench/some-model.gguf")));
        assert_eq!(Path::new(path("")), root());
        assert!(Path::new(cached("some-model/file.gguf")).starts_with(cache_root()));
    }

    /// A length without content is a hole, and written bytes are none.
    #[cfg(unix)]
    #[test]
    fn a_file_of_holes_is_known_from_a_whole_one() {
        let place = std::env::temp_dir().join(format!("tenta-holes-{}", std::process::id()));
        std::fs::File::create(&place)
            .and_then(|file| file.set_len(64 << 20))
            .unwrap();
        assert!(has_holes(&place));
        let bytes: Vec<u8> = (0..1u32 << 18)
            .flat_map(|i| i.wrapping_mul(0x9E37_79B9).to_le_bytes())
            .collect();
        std::fs::write(&place, bytes).unwrap();
        std::fs::File::open(&place).unwrap().sync_all().unwrap();
        assert!(!has_holes(&place));
        std::fs::remove_file(&place).unwrap();
        assert!(!has_holes(&place));
    }
}
