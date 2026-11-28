// =============================================================================
// File: hosting.rs
// Description: Registering this backend and hosting it: in this process, or in a worker one over
//              the bridge. The same tables either way.
// Example: let mut original = HostedBackendConstruction::prepare();
//          hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================

//! Chapter 34 says the choice of hosting mode is policy and not a change of contract. This module
//! is what makes that true for this backend: both modes are built from [`crate::plugin::tables`],
//! and the worker hosts the plugin through the very same [`InProcessAdapter`] the core would use,
//! with only the socket in between.

use crate::capability;
use crate::plugin;
use std::io::{Read, Write};
use tenta_device::plugin::api::PluginTables;
use tenta_device::plugin::bridge::WorkerServeBody;
use tenta_device::plugin::bridge::{WorkerExit, serve};
use tenta_device::plugin::error::PluginResult;
use tenta_device::plugin::hosting::InProcessAdapter;
use tenta_device::plugin::registry::{AdapterRegistry, PluginDeclaration, RegisteredPlugin};
use tenta_device::plugin::session::EventRetentionPolicy;

/// The name this backend is known by in a conformance matrix.
pub const CPU_BACKEND_NAME: &str = "tenta-backend-cpu";

/// What this backend declares, beside the tables it offers.
///
/// The declaration comes from [`crate::capability::declared_predicates`], which reads the ABI's own
/// presence rule off what this device can actually do — not off the tables. That is what makes the
/// registry's check a check: a table offered without a capability behind it, or a capability
/// declared without its table, is refused here rather than agreeing with itself.
/// `registration_refuses_the_queues_group_nothing_admits` is the test that the refusal is real on
/// this backend's own tables.
#[must_use]
pub fn declaration(tables: &PluginTables) -> PluginDeclaration<'_> {
    // The confirmed scopes travel with the declaration. `CapabilityBlobRepr` has carried a field
    // for them since the ABI existed and this backend wrote a literal zero into it, so a planner
    // asking what this device is compliant *for* learned nothing — which `abi-gaps.md` G10 blamed
    // on the ABI after `registry::PluginDeclaration::with_scopes` had already been added for it.
    PluginDeclaration::new(tables, capability::declared_predicates(), &[])
        .with_scopes(capability::cpu_scopes().flags())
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
/// The registry is a parameter rather than something built here, and that is the fix for a real
/// defect: this module used to offer a `generation()` that built a fresh `AdapterRegistry` per
/// call, so it answered `1` for every incarnation — while `registry.rs` requires a generation to be
/// "monotonic and never reused: a generation that came back would un-fence every handle of the
/// incarnation that held it". A helper that cannot be monotonic by construction cannot be the
/// source of a fence. Whoever owns the registry owns the sequence, and
/// `two_registrations_of_one_registry_never_share_a_generation` is what says so.
pub fn hosted(
    registry: &mut AdapterRegistry,
    retention_policy: EventRetentionPolicy,
    original: &mut tenta_device::plugin::registry::HostedBackendConstruction,
) {
    let tables = plugin::tables();
    original.register(registry, &declaration(&tables));
    original.host(retention_policy);
}

/// This backend, hosted in this process behind the adapter contract, with no lifecycle.
///
/// The worker's constructor. The worker hosts the plugin for a core that owns the lifecycle, and a
/// second lifecycle on this side would be a second opinion about draining. A core in this process
/// wants [`hosted`] or [`RegisteredPlugin::host`] instead.
pub fn in_process_adapter(generation: u64) -> PluginResult<InProcessAdapter> {
    InProcessAdapter::new(plugin::tables(), generation)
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
