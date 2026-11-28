// =============================================================================
// File: abi_improper_ctypes_probe.rs
// Description: ADR-0013 validation item 1 as a compile check: the plugin tables, the ABI 10
//              opened-device identity types and the ABI 12 serving-support types are FFI-safe
//              `extern "C"` definitions.
// Example: cargo test -p tenta-device --features fixture --test abi_improper_ctypes_probe
// =============================================================================

#![deny(improper_ctypes_definitions)]
use tenta_device::plugin::api::{
    OpenedDeviceIdentityApi, OpenedDeviceIdentityReport, OptionalApiTable, PluginTables,
    ServingSupportApi,
};
use tenta_device::plugin::repr::{DeviceHandle, PlacementLedgerRepr, SeatContextRepr};
use tenta_device::plugin::status::Status;

extern "C" fn plugin_tables_by_value(_: PluginTables) {}
extern "C" fn identity_table_by_value(_: OpenedDeviceIdentityApi) {}
extern "C" fn identity_wrapper_by_value(_: OptionalApiTable<OpenedDeviceIdentityApi>) {}
extern "C" fn identity_report_by_value(_: OpenedDeviceIdentityReport) {}
extern "C" fn identity_callback_shape(
    _: DeviceHandle,
    _: *mut OpenedDeviceIdentityReport,
) -> Status {
    Status::OK
}
extern "C" fn serving_table_by_value(_: ServingSupportApi) {}
extern "C" fn serving_wrapper_by_value(_: OptionalApiTable<ServingSupportApi>) {}
extern "C" fn ledger_by_value(_: PlacementLedgerRepr) {}
extern "C" fn ledger_callback_shape(
    _: *const SeatContextRepr,
    _: *mut PlacementLedgerRepr,
) -> Status {
    Status::OK
}

#[test]
fn the_plugin_abi_types_are_ffi_safe_extern_c_definitions() {
    // Referencing each probe keeps it from being dead code under `clippy --all-targets -D warnings`
    // (an empty body leaves every probe unused); compiling this file is the check. Every probe
    // function defined above is listed here with its exact `extern "C" fn` type.
    let _ = plugin_tables_by_value as extern "C" fn(PluginTables);
    let _ = identity_table_by_value as extern "C" fn(OpenedDeviceIdentityApi);
    let _ = identity_wrapper_by_value as extern "C" fn(OptionalApiTable<OpenedDeviceIdentityApi>);
    let _ = identity_report_by_value as extern "C" fn(OpenedDeviceIdentityReport);
    let _ = identity_callback_shape
        as extern "C" fn(DeviceHandle, *mut OpenedDeviceIdentityReport) -> Status;
    let _ = serving_table_by_value as extern "C" fn(ServingSupportApi);
    let _ = serving_wrapper_by_value as extern "C" fn(OptionalApiTable<ServingSupportApi>);
    let _ = ledger_by_value as extern "C" fn(PlacementLedgerRepr);
    let _ = ledger_callback_shape
        as extern "C" fn(*const SeatContextRepr, *mut PlacementLedgerRepr) -> Status;
}
