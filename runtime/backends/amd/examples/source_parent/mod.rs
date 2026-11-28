// =============================================================================
// File: mod.rs
// Description: Builds the unenforced local source parent the plugin model calls borrow, for the
//              plugin examples that drive the model group by hand.
// Example: let parent = source_parent::publish(&port, &[&device])?;
// =============================================================================

use tenta_device::plugin::session::{DeviceFront, ModelPort};
use tenta_device::plugin::{
    OriginalSourceParent, OriginalSourceParentConstruction, StartupConstruction,
};

/// Completes one local source parent over `devices`, installs it on each device, publishes it and
/// admits row `i` on `devices[i]`: the same sequence the device crate's own fixture performs for an
/// in-process session. Every device must be distinct.
pub fn publish(
    port: &ModelPort,
    devices: &[&DeviceFront],
) -> Result<OriginalSourceParent<()>, String> {
    let mut startup = StartupConstruction::holding();
    startup.acquire_process_entry_channel();
    if !startup.launch_profile_absent() {
        return Err("the example image carries a launch profile".into());
    }
    let parent = OriginalSourceParentConstruction::holding(startup, vec![(); devices.len()])
        .complete_unenforced(port)
        .map_err(|refused| {
            format!(
                "source parent: {:?} {:?} {:?}",
                refused.cause(),
                refused.gate_cause(),
                refused.row_cause()
            )
        })?;
    for device in devices {
        parent
            .install_device(port, device)
            .map_err(|refusal| format!("install: {refusal}"))?;
    }
    parent
        .publish(port, devices)
        .map_err(|refusal| format!("publish: {refusal}"))?;
    for (row, device) in devices.iter().enumerate() {
        parent
            .admit_row(row, port, device, device.security())
            .map_err(|refusal| format!("admit row {row}: {refusal}"))?;
    }
    Ok(parent)
}
