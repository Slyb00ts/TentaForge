// =============================================================================
// File: download.rs
// Description: The one switch that forbids every download the runtime can make.
// Example: if download::forbidden() { return Err(download::refusal("the pinned drafter x")); }
// =============================================================================

//! `--no-download` on the command line forbids every fetch the runtime makes: a model, a drafter, a
//! tokenizer, anything that opens a network connection to put a file on this machine. The binary
//! reads its command line and calls [`forbid`] before anything else runs; each fetch path asks
//! [`forbidden`] before its first byte and refuses with [`refusal`]; nothing here fetches. (It was the
//! environment variable `TENTA_NO_DOWNLOAD` before 2026-11-09: the owner's rule is no settings through
//! the environment.)

use std::sync::atomic::{AtomicBool, Ordering};

/// The flag that switches downloads off.
pub const FLAG: &str = "--no-download";

static FORBIDDEN: AtomicBool = AtomicBool::new(false);

/// **Forbids every download of this process from here on** (the binary's `--no-download`).
pub fn forbid() {
    FORBIDDEN.store(true, Ordering::Relaxed);
}

/// Whether this process forbids downloads.
#[must_use]
pub fn forbidden() -> bool {
    FORBIDDEN.load(Ordering::Relaxed)
}

/// **Whether `words` (a command line) forbid downloads**: [`FLAG`] anywhere among them.
#[must_use]
pub fn named_in<W: AsRef<std::ffi::OsStr>>(words: impl IntoIterator<Item = W>) -> bool {
    words.into_iter().any(|word| word.as_ref() == FLAG)
}

/// The refusal text of a download of `what`.
#[must_use]
pub fn refusal(what: &str) -> String {
    format!("download refused by {FLAG}: {what}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_anywhere_on_the_command_line_forbids_downloads() {
        assert!(named_in([
            "tenta",
            "--model",
            "m",
            "serve",
            "--no-download"
        ]));
        assert!(named_in(["tenta", "models", "--no-download", "pull", "x"]));
        assert!(!named_in(["tenta", "--model", "m", "serve"]));
        assert!(!named_in(["tenta", "--no-downloads"]));
    }

    #[test]
    fn the_refusal_names_the_flag_and_the_file() {
        assert_eq!(
            refusal("drafter x"),
            "download refused by --no-download: drafter x"
        );
    }
}
