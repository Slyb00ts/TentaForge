// =============================================================================
// File: hosting.rs
// Description: Registering the Apple GPU plugin and hosting it: in this process, or in a worker
//              process over the bridge. The same tables either way.
// Example: let mut original = HostedBackendConstruction::prepare();
//          hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================

//! Chapter 34: the hosting mode is policy, not a change of contract. Both modes are built from
//! [`crate::plugin::tables`], and the worker hosts the plugin through the same [`InProcessAdapter`]
//! the core would use, with only the stream in between.
//!
//! **The declaration is the device's.** [`declaration`] reads the system default Metal device's
//! facts at registration and hands them to the ABI's own presence rule. Where there is no device
//! this backend serves, nothing is declared and the registry refuses the offered tables.

use crate::capability::{self, DeviceFacts};
use crate::platform;
use crate::plugin;
use std::io::{Read, Write};
use tenta_device::plugin::api::PluginTables;
use tenta_device::plugin::bridge::{WorkerExit, WorkerServeBody, serve};
use tenta_device::plugin::error::PluginResult;
use tenta_device::plugin::hosting::InProcessAdapter;
use tenta_device::plugin::registry::{
    AdapterRegistry, HostedBackendConstruction, PluginDeclaration, RegisteredPlugin,
};
use tenta_device::plugin::session::EventRetentionPolicy;

/// The name this backend is known by.
pub const APPLE_GPU_BACKEND_NAME: &str = "tenta-backend-apple-gpu";

/// What a device with `facts` declares beside the tables offered: the presence predicates and the
/// confirmed scopes, both read off the facts.
#[must_use]
pub fn declaration_for<'tables>(
    tables: &'tables PluginTables,
    facts: Option<&DeviceFacts>,
) -> PluginDeclaration<'tables> {
    PluginDeclaration::new(tables, capability::declared_predicates(facts), &[])
        .with_scopes(capability::apple_scopes(facts).flags())
}

/// What this machine's system default Metal device declares beside the tables.
#[must_use]
pub fn declaration(tables: &PluginTables) -> PluginDeclaration<'_> {
    declaration_for(tables, platform::default_device_facts().as_ref())
}

/// Registers this backend with a registry and hands back what the registry admitted.
///
/// # Errors
///
/// The registry's refusal: on a machine with no device this backend serves, the offered memory,
/// queue and placement groups have no capability behind them (`GROUP_WITHOUT_CAPABILITY`).
pub fn register(
    registry: &mut AdapterRegistry,
    tables: &PluginTables,
) -> PluginResult<RegisteredPlugin> {
    registry.register(&declaration(tables))
}

/// One registration of this backend in a registry the caller owns, and its typed host. The
/// registry is the caller's because it owns the generation sequence.
pub fn hosted(
    registry: &mut AdapterRegistry,
    retention_policy: EventRetentionPolicy,
    original: &mut HostedBackendConstruction,
) {
    let tables = plugin::tables();
    original.register(registry, &declaration(&tables));
    original.host(retention_policy);
}

/// The physical device a host asks this backend to open: the system default Metal device, named
/// by its `registryID` — read now, not remembered.
///
/// # Errors
///
/// Why there is no such device: no Metal in this build, no device, or one below family 7.
pub fn default_physical_device() -> Result<u64, String> {
    platform::PlatformDevice::open_default()
        .map(|device| device.facts().registry_id)
        .map_err(|error| error.to_string())
}

/// This backend in this process behind the adapter contract, with no lifecycle: the worker's
/// constructor.
///
/// # Errors
///
/// The adapter's refusal of the tables.
pub fn in_process_adapter(generation: u64) -> PluginResult<InProcessAdapter> {
    InProcessAdapter::new(plugin::tables(), generation)
}

/// Serves this backend to a core on the other end of a stream, until the stream closes.
///
/// The original worker body already holds the stream and the generation the core-owned registry
/// that launched this worker assigned; the adapter is constructed into it, and a refused or
/// panicking construction stays retained in that same body (ADR-0035 worker whole-body lifecycle).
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
