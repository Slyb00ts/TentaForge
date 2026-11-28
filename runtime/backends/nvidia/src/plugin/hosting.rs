// =============================================================================
// File: hosting.rs
// Description: Registering the NVIDIA plugin and hosting it: in this process, or in a worker one
//              over the bridge. The same tables either way.
// Example: let mut original = HostedBackendConstruction::prepare();
//          hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================

//! Chapter 34 says the hosting mode is policy and not a change of contract: both modes are built
//! from [`crate::plugin::tables::tables`], and the worker hosts the plugin through the same
//! [`InProcessAdapter`] the core would use, with only the socket in between.

use crate::plugin::capability;
use crate::plugin::tables;
use std::io::{Read, Write};
use tenta_device::plugin::api::PluginTables;
use tenta_device::plugin::bridge::{WorkerExit, WorkerServeBody, serve};
use tenta_device::plugin::error::PluginResult;
use tenta_device::plugin::hosting::InProcessAdapter;
use tenta_device::plugin::registry::{
    AdapterRegistry, HostedBackendConstruction, PluginDeclaration, RegisteredPlugin,
};
use tenta_device::plugin::session::EventRetentionPolicy;

/// The name this backend is known by in a conformance matrix.
pub const NVIDIA_BACKEND_NAME: &str = "tenta-backend-nvidia";

/// What this backend declares beside the tables it offers: the predicates
/// [`capability::declared_predicates`] reads off what the backend does, and its confirmed scopes.
#[must_use]
pub fn declaration(tables: &PluginTables) -> PluginDeclaration<'_> {
    PluginDeclaration::new(tables, capability::declared_predicates(), &[])
        .with_scopes(capability::nvidia_scopes().flags())
}

/// Registers this backend with a registry and hands back what the registry admitted.
pub fn register(
    registry: &mut AdapterRegistry,
    tables: &PluginTables,
) -> PluginResult<RegisteredPlugin> {
    registry.register(&declaration(tables))
}

/// One registration of this backend in a registry the caller owns, and its typed host. Whoever
/// owns the registry owns the generation sequence.
pub fn hosted(
    registry: &mut AdapterRegistry,
    retention_policy: EventRetentionPolicy,
    original: &mut HostedBackendConstruction,
) {
    let tables = tables::tables();
    original.register(registry, &declaration(&tables));
    original.host(retention_policy);
}

/// This backend, hosted in this process behind the adapter contract, with no lifecycle: the
/// worker's constructor.
pub fn in_process_adapter(generation: u64) -> PluginResult<InProcessAdapter> {
    InProcessAdapter::new(tables::tables(), generation)
}

/// Serves this backend to a core on the other end of a stream, until the stream closes.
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
