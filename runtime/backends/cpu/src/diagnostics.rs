// =============================================================================
// File: diagnostics.rs
// Description: The CPU backend's diagnostic instruments a host turns on by name (`tenta serve --diagnostics stage-times`), before any model loads: the hybrid engine's host time of each stage of every pass. Diagnostic only: no instrument changes an answer.
// Example: tenta_backend_cpu::diagnostics::stage_times();
// =============================================================================

use std::sync::atomic::{AtomicBool, Ordering};

/// Set by [`stage_times`].
static STAGE_TIMES: AtomicBool = AtomicBool::new(false);

/// **Turns on the hybrid engine's stage times** (`--diagnostics stage-times`): every pass of a hybrid
/// step clocks its stages around their loops (the products by kind, the attention, the convolution, the
/// delta rule, the norms, the residuals and the head) and prints one `stage times, ...` line on stderr.
pub fn stage_times() {
    STAGE_TIMES.store(true, Ordering::Relaxed);
}

/// Whether [`stage_times`] was asked: read once a pass, never inside a loop.
pub(crate) fn stage_times_on() -> bool {
    STAGE_TIMES.load(Ordering::Relaxed)
}
