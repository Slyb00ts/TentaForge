// =============================================================================
// File: host.rs
// Description: Everything this backend can do that the Plugin ABI has no function for. Every entry
//              here is a gap in the ABI, and each one says which.
// =============================================================================

//! This module exists because the card forbids working around a gap in the ABI and requires
//! reporting one. Reporting it is what this is: each function below is something a backend has to
//! be able to do and that `TF-P02-011`'s ABI defines no function for, gathered in one place with
//! the gap named, instead of scattered through `plugin.rs` as a special case nobody would find.
//!
//! Nothing here crosses a process boundary and nothing here is reachable through
//! `BackendAdapter`. That is precisely the finding: in worker-process hosting none of it exists,
//! so every rule that depends on one of these is a rule the core cannot exercise on a plugin it
//! isolated. The full list, with what each one would need, is
//! `evidence/TF-P02-028/abi-gaps.md`.

use crate::error::CpuResult;
#[cfg(feature = "fault-injection")]
use crate::executor::CpuFault;
use crate::executor::{self};
use crate::region::{CpuRegionOutput, CpuRowInputs};
use std::sync::{Mutex, MutexGuard, OnceLock};
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::ExecutableHandle;

/// The lock a test takes before configuring the process-global plugin.
///
/// A C plugin's context is a process-global, so two tests configuring one at once would each see
/// the other's backend. This is the same serialisation a C library's tests need, for the same
/// reason.
pub fn plugin_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let cell = LOCK.get_or_init(|| Mutex::new(()));
    match cell.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Clears everything the plugin remembers.
///
/// **ABI gap: there is no reset.** A backend that has to be brought back to a known state has only
/// `destroy` and a new `create`, and `destroy` cannot clear what an earlier incarnation leaked.
pub fn reset() {
    executor::reset();
    crate::plugin::forget_graph_tickets();
}

/// Where the backend is in its life.
pub fn phase() -> LifecyclePhase {
    executor::backend().phase()
}

/// Whether the library may be unloaded now.
pub fn may_unload() -> bool {
    executor::backend().may_unload()
}

/// How many resources of one kind are outstanding.
pub fn held(kind: ActiveResource) -> usize {
    executor::backend().held(kind)
}

/// Registers the core's completion callback.
///
/// **ABI gap: `register_callback` lives in a group this backend may not offer.** Chapter 34 puts
/// `register_callback`, `query_event`, `wait_event` and `cancel_event` in the queues/events group
/// and gates that group on `MemoryAndCopy` *and* event capabilities, which
/// `tenta_device::plugin::registry::predicates_of` reads as `async_copy || interop`. This backend
/// finishes every operation inside its own call, so it declares neither and may not offer the
/// group. It still *produces* events — `execute`, `copy` and `residency` all answer with an
/// `EventHandle` — and chapter 34 still refuses an unload while a callback is registered. So the
/// events exist, the callback lifecycle exists, and nothing this backend is allowed to offer can
/// reach either. That is the gap, and this is where it is reported.
pub fn register_callback(
    device: tenta_device::plugin::repr::DeviceHandle,
    callback: executor::CoreCompletionCallback,
    context: u64,
) -> CpuResult<()> {
    executor::backend().register_callback(device, callback, context)
}

/// Takes the completion callback back.
///
/// **ABI gap: `register_callback` has no counterpart.** Chapter 34 refuses an unload while a
/// callback is registered, so a registered callback is a thing that has to be retired for an unload
/// ever to become legal — and the ABI has no function that retires one.
pub fn unregister_callback() {
    executor::backend().unregister_callback();
}

/// Whether an event has completed.
///
/// **ABI gap: same as [`register_callback`].**
pub fn query_event(event: tenta_device::plugin::repr::EventHandle) -> CpuResult<u32> {
    executor::backend().query_event(event)
}

/// Waits for an event and retires the request it belonged to.
///
/// **ABI gap: same as [`register_callback`].**
pub fn wait_event(event: tenta_device::plugin::repr::EventHandle) -> CpuResult<()> {
    executor::backend().wait_event(event)
}

/// Cancels an event.
///
/// **ABI gap: same as [`register_callback`].**
pub fn cancel_event(event: tenta_device::plugin::repr::EventHandle) -> CpuResult<()> {
    executor::backend().cancel_event(event)
}

/// How many completion callbacks the backend has delivered.
///
/// **ABI gap: completions are not observable through the adapter contract.** `BackendAdapter` has
/// no `register_callback`, so the callback lifecycle cannot be exercised in worker-process hosting
/// at all.
pub fn deliveries() -> usize {
    executor::backend().deliveries()
}

/// What the core's completion handler answered to the last delivery.
///
/// **ABI gap: completions are not observable through the adapter contract.** See [`deliveries`].
pub fn last_callback_status() -> Option<tenta_device::plugin::status::Status> {
    executor::backend().last_callback_status()
}

/// The rows an executable actually read.
///
/// **Narrowed 2026-08-21, and no longer a gap in the ABI.** `TF-P02-011` added `copy_from_host`,
/// `copy_to_host` and `ExecutionBufferRepr` on `ExecuteInfoRepr`, so bytes now cross in both
/// directions — `tests::the_execution_io_channel_carries_bytes_both_ways` is the round trip. What
/// remains here is narrower and is a property of *this backend*: its regions are content-addressed
/// and generate their own inputs from the address, so the rows a kernel read are a fact about the
/// region rather than something a caller supplied. The differential comparison reads them here for
/// that reason and not because the boundary cannot carry them.
pub fn region_inputs(executable: ExecutableHandle) -> CpuResult<Vec<CpuRowInputs>> {
    executor::backend().inputs_of(executable)
}

/// What an executable produced.
///
/// **Same as [`region_inputs`]:** the outputs also reach a caller through a declared output buffer
/// now; this is the in-process reading the differential comparison uses so it compares numbers
/// rather than bytes.
pub fn region_outputs(executable: ExecutableHandle) -> CpuResult<Vec<CpuRegionOutput>> {
    executor::backend().outputs_of(executable)
}

/// The bytes of one allocation.
///
/// **ABI gap: a freed allocation cannot be read through the ABI, and that is the point.**
/// `copy_to_host` refuses an allocation that has been freed — correctly — so the zeroization rule
/// cannot be checked through the boundary at all. It has to be checked by looking at the bytes the
/// freed allocation held, which is what this is for.
pub fn allocation_bytes(allocation: u64) -> CpuResult<Vec<u8>> {
    executor::backend().allocation_bytes(allocation)
}

/// The actual pre-drop zeroization witness of a freed allocation; it contains no backing bytes.
#[cfg(feature = "matrix")]
pub(crate) fn allocation_release_witness(
    allocation: u64,
) -> CpuResult<executor::CpuAllocationReleaseWitness> {
    executor::backend().allocation_release_witness(allocation)
}

/// The bytes of one state block.
///
/// **ABI gap: no function of the ABI reads state content.** `checkpoint_state` answers with a
/// content address and `export_state` with an event and its leases; neither carries a byte.
pub fn state_block(
    state: tenta_device::plugin::repr::StateHandle,
    block: usize,
) -> CpuResult<Vec<u8>> {
    executor::backend().state_block(state, block)
}

/// The generation of a state representation.
pub fn state_generation(state: tenta_device::plugin::repr::StateHandle) -> CpuResult<u64> {
    executor::backend().state_generation(state)
}

/// Switches on one deliberate misbehaviour.
///
/// Only compiled with the `fault-injection` feature, and the checks that read it are written so a
/// build without the feature has no path to them. A probe that calls this is declaring that it
/// corrupts the answer on purpose; a run that reports a result never calls it.
#[cfg(feature = "fault-injection")]
pub fn inject_fault(fault: CpuFault) {
    executor::backend().inject(fault);
}

/// Clears every deliberate misbehaviour.
#[cfg(feature = "fault-injection")]
pub fn clear_faults() {
    executor::backend().inject(CpuFault::default());
}
