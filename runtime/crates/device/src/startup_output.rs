//! Select the process's presentation before opening a device.
//!
//! A text CLI attached to a terminal prints a single model summary. The
//! server later routes standard output through pipes, so a backend cannot
//! tell whether to print routine load details by inspecting its own file
//! descriptors. This setting affects only informational startup messages.
//! It must never silence a warning, refusal, failed check or diagnostic.

use std::sync::atomic::{AtomicBool, Ordering};

static COMPACT: AtomicBool = AtomicBool::new(false);

/// Select the concise presentation for this invocation. Library callers
/// and redirected programs retain the detailed output by default.
pub fn use_compact_status() {
    COMPACT.store(true, Ordering::Relaxed);
}

/// Whether the caller will supply a concise startup summary.
#[must_use]
pub fn compact() -> bool {
    COMPACT.load(Ordering::Relaxed)
}
