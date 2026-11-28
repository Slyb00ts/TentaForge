// =============================================================================
// File: hosting.rs
// Description: Registering this backend and hosting it: in this process, or in a worker one over
//              the bridge. The same tables either way.
// Example: let mut original = HostedBackendConstruction::prepare();
//          hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================

//! Chapter 34 says the choice of hosting mode is policy and not a change of contract. This module is
//! what makes that true for this backend: both modes are built from [`crate::plugin::tables::tables`]
//! and the worker hosts the plugin through the very same [`InProcessAdapter`] the core would use,
//! with only the socket in between.
//!
//! The card's open question — in-process or worker process for a trusted backend — is answered here
//! and the answer is recorded rather than assumed: **in-process is the default path**, because this
//! backend is the project's own KFD/AQL code rather than a third-party library, and because the
//! address space it acquires is the process's. Both constructors exist, and the conformance suite
//! runs over `&mut dyn BackendAdapter` without asking which it has.

use crate::plugin::capability;
use crate::plugin::tables;
use std::io::{Read, Write};
use tenta_device::plugin::api::PluginTables;
use tenta_device::plugin::bridge::WorkerServeBody;
use tenta_device::plugin::bridge::{WorkerExit, serve};
use tenta_device::plugin::error::PluginResult;
use tenta_device::plugin::hosting::InProcessAdapter;
use tenta_device::plugin::registry::{AdapterRegistry, PluginDeclaration, RegisteredPlugin};
use tenta_device::plugin::session::EventRetentionPolicy;

/// The name this backend is known by in a conformance matrix.
pub const AMD_BACKEND_NAME: &str = "tenta-backend-amd";

/// What this backend declares, beside the tables it offers.
///
/// The declaration comes from [`crate::plugin::capability::declared_predicates`], which reads the
/// ABI's own presence rule off what this device can do — not off the tables. That is what makes the
/// registry's check a check.
#[must_use]
pub fn declaration(tables: &PluginTables) -> PluginDeclaration<'_> {
    PluginDeclaration::new(tables, capability::declared_predicates(), &[])
        .with_scopes(capability::amd_scopes().flags())
}

/// Registers this backend with a registry and hands back what the registry admitted.
pub fn register(
    registry: &mut AdapterRegistry,
    tables: &PluginTables,
) -> PluginResult<RegisteredPlugin> {
    registry.register(&declaration(tables))
}

/// One registration of this backend in a registry the **caller** owns, and its typed host.
///
/// The registry is a parameter rather than something built here: whoever owns the registry owns the
/// generation sequence, and a helper that built a fresh registry per call would answer `1` for every
/// incarnation — a generation that came back would un-fence every handle of the incarnation that
/// held it.
pub fn hosted(
    registry: &mut AdapterRegistry,
    retention_policy: EventRetentionPolicy,
    original: &mut tenta_device::plugin::registry::HostedBackendConstruction,
) {
    let tables = tables::tables();
    original.register(registry, &declaration(&tables));
    original.host(retention_policy);
}

/// This backend, hosted in this process behind the adapter contract, with no lifecycle.
///
/// The worker's constructor. The worker hosts the plugin for a core that owns the lifecycle, and a
/// second lifecycle on this side would be a second opinion about draining.
pub fn in_process_adapter(generation: u64) -> PluginResult<InProcessAdapter> {
    InProcessAdapter::new(tables::tables(), generation)
}

/// Serves this backend to a core on the other end of a stream, until the stream closes.
///
/// The generation is assigned by the core-owned registry that launched this worker. Nothing about
/// the plugin travels; only the calls do.
pub fn serve_worker<S: Read + Write + Unpin>(
    mut original: std::pin::Pin<&mut WorkerServeBody<InProcessAdapter, S>>,
) -> WorkerExit<'_, InProcessAdapter, S> {
    let generation = original.as_ref().get_ref().generation();
    original
        .as_mut()
        .get_mut()
        .construct(|| in_process_adapter(generation));
    serve(original)
}
