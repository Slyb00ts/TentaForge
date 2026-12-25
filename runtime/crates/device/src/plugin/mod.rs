// =============================================================================
// File: mod.rs
// Description: The plugin boundary: a versioned C ABI, the table of function groups, the registry
//              that admits a plugin, the lifecycle that lets it go, and the two ways to host it.
// Example: let adapter = InProcessAdapter::load(&table, &declaration)?;
// =============================================================================

//! A second backend has to be able to arrive without the core being rebuilt around it, and a Rust
//! trait object cannot cross a dynamic library boundary. So the boundary is C: `#[repr(C)]` tables
//! of `extern "C"` function pointers, opaque handles, and a version both sides compare.
//!
//! ## The contract, in the eight points chapter 34 asks for
//!
//! **Ownership.** Every handle is issued by the plugin and freed by the plugin, through the
//! function named for it; the core holds [`repr::OpaqueHandle`] values and never interprets their
//! `raw` field. Every buffer a plugin returns stays valid until the matching `free_*` call, and the
//! core copies out of it before that call rather than keeping the pointer. Every buffer the core
//! passes in is valid for the duration of the call and no longer, which is why nothing in the ABI
//! takes a buffer without also taking its length.
//!
//! **Threading and reentrancy.** Function tables are `Send + Sync` to the core, and the core may
//! call any function from any thread. A plugin may not call back into the core from inside a core
//! call — a callback is delivered on the plugin's own thread through the registered callback, and
//! the core's callback handler takes no lock it holds while calling in. Lifecycle transitions are
//! serialised by the registry.
//!
//! **Errors.** Every function returns [`status::Status`]. A panic does not cross, and the two
//! directions are not the same rule. Every table entry is a plain `extern "C"` function pointer, so
//! a plugin may not unwind *out of* one: on this target that aborts the process before any catch
//! runs. A plugin wraps its own body — [`ffi::guard`] is what the fixture uses — and returns
//! [`status::Status::PANIC`]. The `catch_unwind` in [`ffi::call`] is the core's own side: it catches
//! a panic raised while marshalling a call, or in a callback body the core runs on the plugin's
//! thread, and turns it into a refusal naming the function. A status this build does not define is a
//! refusal rather than a default, which is the whole reason `Status` is a `#[repr(transparent)]`
//! integer and not an enum.
//!
//! **Layout.** Every ABI type is `#[repr(C)]` or `#[repr(transparent)]`, every field is a fixed-width
//! integer, a fixed-size array or another such type, and the sizes and alignments are pinned by a
//! test. Byte order is the platform's: this ABI crosses a library boundary and a socket on one
//! machine, never a network, and declaring a byte order it does not convert would be a claim
//! nothing checks. The ABI contract artifact records the platform the sizes were pinned on.
//!
//! **Capability negotiation.** A plugin declares its capabilities and its groups; the registry
//! refuses a capability whose group is absent, a capability whose required function is null, and a
//! group no declared capability admits. That is [`registry`], and it happens once, at registration.
//!
//! **Extensions.** [`version::PLUGIN_EXTENSIONS`] is the list this build implements. An extension
//! with a version this build does not implement is refused and the rest of the ABI keeps working.
//!
//! **Events and callbacks.** A callback is registered against a generation and delivered with it;
//! a callback carrying a generation that is no longer live is fenced by
//! [`repr::OpaqueHandle::fenced`] and never delivered. Unregistering is what retires it.
//!
//! **Unload.** Refused while any request, lease or callback is outstanding. [`lifecycle`] is the
//! only path: draining, then quiesced, then released, then detached.
//!
//! ## Where the `unsafe` is
//!
//! This crate is `deny(unsafe_code)` with one exception, [`ffi`], which is the module that calls
//! through a function pointer and reads an out-parameter. Everything else here — the table, the
//! registry, the lifecycle, the negotiation, the bridge and the conformance suite — is safe Rust
//! operating on values that module produced.

//! ## Three type rules, each with a compilation that must fail
//!
//! An execute that was never checked cannot be assembled. The fields are private, so there is no
//! literal that skips [`binding::ExecuteRequest::admit`]:
//!
//! ```compile_fail
//! use tenta_device::plugin::binding::ExecuteRequest;
//! use tenta_device::plugin::api::ExecuteInfoRepr;
//!
//! fn unchecked(info: ExecuteInfoRepr) -> ExecuteRequest {
//!     ExecuteRequest { info }
//! }
//! ```
//!
//! A status is not a boolean and does not come from one. There is no `From<bool>`, so a plugin
//! whose author reaches for the obvious spelling does not compile:
//!
//! ```compile_fail
//! use tenta_device::plugin::status::Status;
//!
//! fn ok(success: bool) -> Status {
//!     Status::from(success)
//! }
//! ```
//!
//! A lifecycle cannot be started at a phase of the caller's choosing. The only constructor is
//! [`lifecycle::BackendLifecycle::active`], and the phase moves one step at a time from there:
//!
//! ```compile_fail
//! use tenta_device::plugin::lifecycle::{BackendLifecycle, LifecyclePhase};
//!
//! fn already_gone() -> BackendLifecycle {
//!     BackendLifecycle {
//!         phase: LifecyclePhase::Detached,
//!         held: Default::default(),
//!     }
//! }
//! ```

pub mod api;
pub mod binding;
pub mod bridge;
pub mod conformance;
pub mod contract;
pub mod error;
mod event_registry;
pub mod exchange_link;
pub mod ffi;
pub mod graph;
pub mod groups;
mod handle_hash;
pub mod hosting;
pub mod in_call;
pub mod layout;
pub mod lifecycle;
pub mod negotiation;
pub mod overlap;
pub mod refusal;
pub mod registry;
pub mod repr;
mod retained_panic;
pub mod session;
mod source_parent;
mod source_parent_gate;
pub mod status;
pub mod version;

#[cfg(any(test, feature = "fixture"))]
pub mod fixture;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod opened_identity_tests;

#[cfg(test)]
mod hot_path_admission_tests;

#[cfg(test)]
mod placement_capabilities_tests;

#[cfg(test)]
mod weight_streaming_tests;

#[cfg(test)]
mod disk_directory_tests;

#[cfg(test)]
mod darwin_profile_tests;

pub use error::{PluginRefusal, PluginResult};
pub use groups::{
    CapabilityPredicate, FunctionGroup, GroupEntry, GroupFunction, GroupPresence,
    PLUGIN_FUNCTION_GROUPS,
};
pub use lifecycle::{ActiveResources, BackendLifecycle, LifecyclePhase};
pub use retained_panic::{RetainedPanic, RetainedPanicView};
pub use source_parent::{
    OriginalDirectoryCensusCause, OriginalDirectoryCensusObservation, ProcessEntryChannelCause,
    ProcessEntryChannelOutcome, observe_original_launch_directory, open_original_launch_child,
};
pub use source_parent::{
    OriginalParentConstructionCause, OriginalSourceControlRequestClass,
    OriginalSourceControlRequestRefusal, OriginalSourceControlRequests, OriginalSourceParent,
    OriginalSourceParentConstruction, RowCause as SourceRowCause, SourceOperationLoan,
    SourceOperationRefusal, StartupAcquisitionCause, StartupConstruction,
};
pub use source_parent_gate::{CurrentSourceOperation, SourceGateRefusal, SourceThreadObservation};
pub use status::Status;
pub use version::{AbiVersion, PLUGIN_ABI_VERSION, PLUGIN_EXTENSIONS};

pub use source_parent::{
    OriginalExecutableLoadCause, OriginalExecutableLoadObservation, OriginalExecutableLoadSpan,
    OriginalExecutableRead, observe_original_executable_loads,
};
