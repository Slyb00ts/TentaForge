// =============================================================================
// File: diagnostics.rs
// Description: The backend's diagnostic instruments a host turns on by name (`tenta serve --diagnostics
//              nvidia-kernel-profile,...`), before the backend opens a card: the per-kernel profile, the tensor graph's
//              launch trace and run profile, the encoder's pass timing, the snapshot pool trace, the encode trace, the kernels a graph
//              run skips, a tensor group's injected fault, the Whisper engine's timing and the streamed steps' copy
//              clock. No environment variable is read (owner rule).
// Example: tenta_backend_nvidia::diagnostics::kernel_profile();
// =============================================================================

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static KERNEL_PROFILE: AtomicBool = AtomicBool::new(false);
static MEMORY_AUDIT: AtomicBool = AtomicBool::new(false);
static LAUNCH_TRACE: AtomicBool = AtomicBool::new(false);
static GRAPH_PROFILE: AtomicBool = AtomicBool::new(false);
static ENCODER_TIMING: AtomicBool = AtomicBool::new(false);
static SNAPSHOT_POOL_TRACE: AtomicBool = AtomicBool::new(false);
static ENCODE_TRACE: AtomicBool = AtomicBool::new(false);
static WHISPER_TIMING: AtomicBool = AtomicBool::new(false);
static COPY_CLOCK: AtomicBool = AtomicBool::new(false);
static TP_OVERLAP_PROBE: AtomicBool = AtomicBool::new(false);
static DRAFTER_TRACE: AtomicBool = AtomicBool::new(false);
static SKIP_KERNELS: OnceLock<Vec<String>> = OnceLock::new();
static TP_FAULT: OnceLock<(usize, u32)> = OnceLock::new();

/// **Turns on the per-kernel profile** (`driver::profile`): every launch is bracketed by two events on its stream and
/// the times are summed by kernel name; a tensor graph's run and an encoder's pass print their tables (a graph's run also prints each launch in
/// the order it was queued, `graph launch <n> <kernel> <us>`: the n-th launch of a kind is the n-th step of that kind `nvidia-launch-trace`
/// prints), and the profile
/// examples print theirs (a served text or voice model's launches are summed and not printed). Decode graphs are not recorded, a
/// tensor graph is not replayed and the decode side lane is off while it is on, so every launch is seen and a run's pool
/// and slots are not production's. Diagnostic: the events cost time.
pub fn kernel_profile() {
    KERNEL_PROFILE.store(true, Ordering::Relaxed);
}

/// Whether [`kernel_profile`] was asked.
#[must_use]
pub fn kernel_profile_on() -> bool {
    KERNEL_PROFILE.load(Ordering::Relaxed)
}

/// **Turns on the memory audit** (`driver::audit`): every card allocation by its caller with the bytes asked and the
/// card's fall it made, every growable map by its reservation's owner, each module load, each recorded graph and the
/// context's own fall (NVML, before and after it), printed as a table at every seat's release, whose running total reaches
/// what the process holds of the card. Diagnostic: each allocation reads the card's free memory twice.
pub fn memory_audit() {
    MEMORY_AUDIT.store(true, Ordering::Relaxed);
}

/// Whether [`memory_audit`] was asked.
#[must_use]
pub fn memory_audit_on() -> bool {
    MEMORY_AUDIT.load(Ordering::Relaxed)
}

/// **Prints every launch a tensor graph's load plans** (kernel, words, reads and writes) on stderr.
pub fn launch_trace() {
    LAUNCH_TRACE.store(true, Ordering::Relaxed);
}

/// Whether [`launch_trace`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn launch_trace_on() -> bool {
    LAUNCH_TRACE.load(Ordering::Relaxed)
}

/// **Prints one line a tensor graph's run** on stderr: the dispatches the run replays, the host's time staging the
/// inputs, preparing, queueing and reading the outputs, the wait for the seat's stream and the device time between two
/// events on that stream around the run (`beyond_device_us` is the queueing and the wait less that device time). The run
/// stays the replayed graph of production (unlike [`kernel_profile`]); a run that records its seat's graph first says
/// `captured=true` and its times are the capture's too. Only a call of one request prints: several requests of one call
/// run at once on their seats and are not timed. Beside [`kernel_profile`] nothing is replayed and the line names no
/// device time. Diagnostic, never a gate figure: the two events cost time.
pub fn graph_profile() {
    GRAPH_PROFILE.store(true, Ordering::Relaxed);
}

/// Whether [`graph_profile`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn graph_profile_on() -> bool {
    GRAPH_PROFILE.load(Ordering::Relaxed)
}

/// **Prints each encoder pass's stage times** on stderr.
pub fn encoder_timing() {
    ENCODER_TIMING.store(true, Ordering::Relaxed);
}

/// Whether [`encoder_timing`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn encoder_timing_on() -> bool {
    ENCODER_TIMING.load(Ordering::Relaxed)
}

/// **Prints one line a snapshot page copied out of the cards or back into them** (how, and the call's time); the
/// pool's fill prints its own `snapshot_pool` line without it.
pub fn snapshot_pool_trace() {
    SNAPSHOT_POOL_TRACE.store(true, Ordering::Relaxed);
}

/// Whether [`snapshot_pool_trace`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn snapshot_pool_trace_on() -> bool {
    SNAPSHOT_POOL_TRACE.load(Ordering::Relaxed)
}

/// **Prints every encode word's inputs** (destination, token count, first tokens) on stderr.
pub fn encode_trace() {
    ENCODE_TRACE.store(true, Ordering::Relaxed);
}

/// Whether [`encode_trace`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn encode_trace_on() -> bool {
    ENCODE_TRACE.load(Ordering::Relaxed)
}

/// **Prints the Whisper engine's wall time a window** on stderr (encode, decode steps with their input and launch parts,
/// logits rows and their copies), at the start of each window after the first.
pub fn whisper_timing() {
    WHISPER_TIMING.store(true, Ordering::Relaxed);
}

/// Whether [`whisper_timing`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn whisper_timing_on() -> bool {
    WHISPER_TIMING.load(Ordering::Relaxed)
}

/// **Prints the streamed steps' copy clock** on stderr: every 16 streamed steps of an engine, the bytes a step's copy
/// stream moved by where they came from and went, the copies it queued, its busy time (the loads' copies, the waits
/// between them left out), the step's device span and wall, and once the rate of a plain host-to-card copy over the
/// host store's own pages. Diagnostic, never a gate figure: the copies are bracketed by events and a line waits for the
/// step's last copy.
pub fn copy_clock() {
    COPY_CLOCK.store(true, Ordering::Relaxed);
}

/// Whether [`copy_clock`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn copy_clock_on() -> bool {
    COPY_CLOCK.load(Ordering::Relaxed)
}

/// **Times a tensor group's prompt passes by rows for an overlap of the exchange with the next product** on stderr,
/// one line a pass and rank: each layer kind's products and exchanges summed over its layers, and once a pass a shadow
/// on dead buffers of the down product alone, an exchange alone on a side stream, and the two at once. Diagnostic,
/// never a gate figure: the shadow adds its own time to its pass, and a line waits for its pass's last event.
pub fn tp_overlap_probe() {
    TP_OVERLAP_PROBE.store(true, Ordering::Relaxed);
}

/// Whether [`tp_overlap_probe`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn tp_overlap_probe_on() -> bool {
    TP_OVERLAP_PROBE.load(Ordering::Relaxed)
}

/// **Traces Gemma 4's DFlash drafter** on stderr: for each prompt pass that captures its six taps in half precision,
/// each tap's largest magnitude and how many of its values lie past half precision's 65,504 or are not numbers
/// (`tenta drafter_taps ...`), read back from the `f32` residual before it is halved; and for each draft pass every
/// seat's position, anchor and proposals (`tenta drafter_draft ...`), so a round's acceptance is the next draft's position
/// less this one's, less one. Diagnostic, never a gate figure: the tap lines wait for their pass.
pub fn drafter_trace() {
    DRAFTER_TRACE.store(true, Ordering::Relaxed);
}

/// Whether [`drafter_trace`] was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn drafter_trace_on() -> bool {
    DRAFTER_TRACE.load(Ordering::Relaxed)
}

/// **A tensor graph's run launches none of the named kernel kinds** (`Name+Name`, the plan's kernel names): what the
/// rest costs, read with the profile. Diagnostic and **wrong answers**: the skipped dispatches write nothing.
///
/// # Errors
/// An empty list, or a second call.
pub fn skip_kernels(list: &str) -> Result<(), String> {
    let names: Vec<String> = list
        .split('+')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect();
    if names.is_empty() {
        return Err("name at least one kernel kind (Name+Name)".to_owned());
    }
    SKIP_KERNELS
        .set(names)
        .map_err(|_| "the skipped kernels were named already".to_owned())
}

/// The kernel kinds [`skip_kernels`] named (empty: none).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn skipped_kernels() -> &'static [String] {
    SKIP_KERNELS.get().map_or(&[], Vec::as_slice)
}

/// **Rank `rank` of every tensor group built after it runs no exchange from all-reduce epoch `epoch` on**
/// (`rank:epoch`; the first all-reduce is epoch 1, a decode step of the 64-layer model is 128 of them): its kernels end
/// at once, as a rank that stopped would, so the others time out and the group fences. Diagnostic and **wrong
/// answers**: fault injection.
///
/// # Errors
/// Anything but `rank:epoch` in whole numbers, or a second call.
pub fn tp_fault(fault: &str) -> Result<(), String> {
    let parsed = fault
        .trim()
        .split_once(':')
        .and_then(|(rank, epoch)| Some((rank.trim().parse().ok()?, epoch.trim().parse().ok()?)))
        .ok_or_else(|| format!("{fault}: write rank:epoch in whole numbers"))?;
    TP_FAULT
        .set(parsed)
        .map_err(|_| "the fault was named already".to_owned())
}

/// The rank and epoch [`tp_fault`] named, if it was asked.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn tp_fault_at() -> Option<(usize, u32)> {
    TP_FAULT.get().copied()
}
