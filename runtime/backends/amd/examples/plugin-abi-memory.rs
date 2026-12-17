// =============================================================================
// File: plugin-abi-memory.rs
// Description: Drives this backend's Plugin ABI surface on the real card: register, create, probe,
//              open, allocate, move bytes both ways, copy device-to-device, and give it all back.
// Example: cargo run -p tenta-backend-amd --example plugin-abi-memory
// =============================================================================

//! A probe, and it says so: nothing it prints is a gate number, and it measures nothing. What it
//! establishes is that the three groups `runtime/backends/amd/src/plugin` declares are reachable
//! through the explicit lower trusted `InProcessAdapter` fixture, and that the bytes that come back
//! out of KFD memory are the bytes that went in.
//!
//! It refuses rather than reports when anything disagrees, so a run that prints a verdict is a run
//! in which every comparison held.

use std::io;
use tenta_backend_amd::plugin::{capability, hosting};
use tenta_backend_amd::submit::NativeContext;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::hosting::BackendAdapter;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::SecurityEnvelope;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

const PAYLOAD_BYTES: usize = 4096;

fn main() -> io::Result<()> {
    let generation = 1;
    let mut adapter = hosting::in_process_adapter(generation)
        .map_err(|refusal| io::Error::other(format!("{refusal:?}")))?;
    println!(
        "plugin-abi-memory backend={} hosting={} generation={generation}",
        hosting::AMD_BACKEND_NAME,
        adapter.hosting()
    );

    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(generation).unwrap_or(u32::MAX),
            security,
        })
        .map_err(|refusal| io::Error::other(format!("create: {refusal:?}")))?;

    // Which card this process runs work on is the environment's answer, not this probe's, and the
    // ABI refuses a caller that asks for the other one.
    let device = tenta_backend_amd::discovery::Device::selected();
    let profile = tenta_backend_amd::discovery::probe(device)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    println!(
        "device bdf={} gpu_id={} physical={}",
        profile.bdf, profile.gpu_id, profile.gpu_id
    );

    let opened = adapter
        .open_device(backend, u64::from(profile.gpu_id), security)
        .map_err(|refusal| io::Error::other(format!("open_device: {refusal:?}")))?;

    // The card this process did not acquire is refused rather than quietly served by the one it
    // did. `ADR-0003` records that the first R9700 of this host faults; a fallback here would be a
    // measurement on silicon nobody chose.
    let other = u64::from(
        tenta_backend_amd::discovery::locate(device.other())
            .map_err(|error| io::Error::other(error.to_string()))?
            .gpu_id,
    );
    match adapter.open_device(backend, other, security) {
        Ok(_) => {
            return Err(io::Error::other(
                "the ABI opened a physical device this process does not run work on",
            ));
        }
        Err(refusal) => println!("wrong_physical_device asked={other} verdict=refused ({refusal})"),
    }

    let blob = adapter
        .capabilities(opened)
        .map_err(|refusal| io::Error::other(format!("get_capabilities: {refusal:?}")))?;
    if blob.predicate_bits() != capability::declared_predicates().bits() {
        return Err(io::Error::other(
            "the capability blob the device answered with is not the declaration",
        ));
    }
    println!(
        "capabilities predicates={:#x} scopes={:#x}",
        blob.predicate_bits(),
        blob.compliance_scopes
    );

    let health = adapter
        .health(opened)
        .map_err(|refusal| io::Error::other(format!("health: {refusal:?}")))?;
    println!(
        "health healthy={} incarnation={} resets={}",
        health.healthy, health.incarnation, health.reset_count
    );

    // The declaration this probe exists to make reachable through the ABI: what this backend was
    // told to do to its own answers. `none` is the ordinary answer and the only one a result may
    // have, and it is printed either way so a run that carried a probe cannot be quiet about it.
    let declaration = adapter
        .wrong_answer_declaration(opened)
        .map_err(|refusal| io::Error::other(format!("wrong_answer_declaration: {refusal:?}")))?;
    println!(
        "wrong_answers declared={} probes={}",
        declaration.declared(),
        if declaration.probes().is_empty() {
            "none".to_owned()
        } else {
            declaration.probes().join(",")
        }
    );

    let source = adapter
        .alloc(opened, PAYLOAD_BYTES as u64)
        .map_err(|refusal| io::Error::other(format!("alloc source: {refusal:?}")))?;
    let target = adapter
        .alloc(opened, PAYLOAD_BYTES as u64)
        .map_err(|refusal| io::Error::other(format!("alloc target: {refusal:?}")))?;
    // The ABI has opened this card's cached context by now, so this read opens nothing new.
    let before = NativeContext::open(device)?.retention_report();
    println!(
        "retention before_release retired_units={}",
        before.retired_units()
    );

    let payload: Vec<u8> = (0..PAYLOAD_BYTES)
        .map(|index| (index % 251) as u8)
        .collect();
    // Every copy answers with the event that settles it, and an allocation cannot be freed while
    // an unsettled event still depends on it (ADR-0018), so each one is waited on here.
    let written = adapter
        .copy_from_host(opened, source, 0, &payload)
        .map_err(|refusal| io::Error::other(format!("copy_from_host: {refusal:?}")))?;
    adapter
        .wait_event(written, u64::MAX)
        .map_err(|refusal| io::Error::other(format!("wait copy_from_host: {refusal:?}")))?;

    let mut readback = vec![0_u8; PAYLOAD_BYTES];
    let read = adapter
        .copy_to_host(opened, source, 0, &mut readback)
        .map_err(|refusal| io::Error::other(format!("copy_to_host: {refusal:?}")))?;
    adapter
        .wait_event(read, u64::MAX)
        .map_err(|refusal| io::Error::other(format!("wait copy_to_host: {refusal:?}")))?;
    if readback != payload {
        return Err(io::Error::other(
            "the bytes read back from device memory are not the bytes written",
        ));
    }
    println!("host_round_trip bytes={PAYLOAD_BYTES} verdict=exact");

    // Device-to-device, through the memory group's own `copy`, then read the target back.
    let tables = tenta_backend_amd::plugin::tables::tables();
    let memory = tables
        .memory
        .as_ref()
        .map_err(|error| io::Error::other(format!("invalid memory table: {error:?}")))?
        .ok_or_else(|| io::Error::other("the memory group is not offered"))?;
    let copy = memory
        .copy
        .ok_or_else(|| io::Error::other("the memory group offers no copy"))?;
    let mut event = tenta_device::plugin::repr::EventHandle::NULL;
    let status = copy(opened, source, target, PAYLOAD_BYTES as u64, &mut event);
    if !status.is_ok() {
        return Err(io::Error::other(format!("copy: {status}")));
    }
    let mut copied = vec![0_u8; PAYLOAD_BYTES];
    let read_target = adapter
        .copy_to_host(opened, target, 0, &mut copied)
        .map_err(|refusal| io::Error::other(format!("copy_to_host target: {refusal:?}")))?;
    adapter
        .wait_event(read_target, u64::MAX)
        .map_err(|refusal| io::Error::other(format!("wait copy_to_host target: {refusal:?}")))?;
    if copied != payload {
        return Err(io::Error::other(
            "the device-to-device copy did not reproduce the source",
        ));
    }
    println!("device_to_device bytes={PAYLOAD_BYTES} verdict=exact");

    // ADR-0031: the identity of the card this device handle's retained context really opened, as
    // the plugin reports it through the ABI, compared with the address the card was selected by.
    let report = adapter
        .opened_device_identity(opened)
        .map_err(|refusal| io::Error::other(format!("opened_device_identity: {refusal:?}")))?;
    let [domain_low, domain_high, bus, slot, function, ..] = report.identity;
    let reported = format!(
        "{:04x}:{bus:02x}:{slot:02x}.{function:x}",
        u16::from_le_bytes([domain_low, domain_high])
    );
    if reported != profile.bdf {
        return Err(io::Error::other(format!(
            "the opened device reports {reported}, and this process selected {}",
            profile.bdf
        )));
    }
    println!("opened_identity pci={reported} verdict=matches_selection");

    adapter
        .free(opened, target)
        .map_err(|refusal| io::Error::other(format!("free target: {refusal:?}")))?;
    adapter
        .free(opened, source)
        .map_err(|refusal| io::Error::other(format!("free source: {refusal:?}")))?;
    // And the way down, in the order chapter 34 requires: the device gives its memory back before
    // it is closed, and the backend holds no device when it is destroyed. The close goes through the
    // adapter, whose own registry has to see the device go before it admits the destroy.
    adapter
        .close_device(opened)
        .map_err(|refusal| io::Error::other(format!("close_device: {refusal:?}")))?;
    // Chapter 34's way down: the device's memory is released with the backend's devices, and only
    // then is the backend destroyed.
    for phase in [
        LifecyclePhase::Draining,
        LifecyclePhase::Quiesced,
        LifecyclePhase::Released,
    ] {
        adapter
            .set_lifecycle_phase(backend, phase)
            .map_err(|refusal| {
                io::Error::other(format!("set_lifecycle_phase {phase}: {refusal:?}"))
            })?;
    }
    // The cached context of the card this process runs work on: `release_devices` dropped the
    // backend's clone, not the process's.
    let after = NativeContext::open(device)?.retention_report();
    println!(
        "retention after_release parked_units={} parked_card={} parked_host={} quarantined_units={} \
         blocking_queues={} frozen_queues={} frozen={} retired_units={}",
        after.parked_units(),
        after.parked_on_the_card(),
        after.parked_in_host_memory(),
        after.quarantined_units(),
        after.blocking_queues(),
        after.frozen_queues(),
        after.frozen(),
        after.retired_units(),
    );
    if after.parked_units() != 0
        || after.parked_on_the_card() != 0
        || after.parked_in_host_memory() != 0
        || after.quarantined_units() != 0
        || after.blocking_queues() != 0
        || after.frozen_queues() != 0
        || after.frozen()
        || after.retired_units() < before.retired_units().saturating_add(2)
    {
        return Err(io::Error::other(format!(
            "release_devices did not retire this probe's allocations: before={before:?} after={after:?}"
        )));
    }
    println!("retention verdict=drained");
    // Released → Detached, as `plugin/matrix.rs`'s draining row does, before the backend handle is
    // given back (ADR-0032, L2).
    adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Detached)
        .map_err(|refusal| {
            io::Error::other(format!(
                "set_lifecycle_phase {}: {refusal:?}",
                LifecyclePhase::Detached
            ))
        })?;
    // The adapter admits `destroy` only while Active or Draining, so past Released the core table is
    // called directly, as `plugin/matrix.rs`'s draining row does.
    let destroy = tables
        .core
        .destroy
        .ok_or_else(|| io::Error::other("the core table offers no destroy"))?;
    let status = destroy(backend);
    if !status.is_ok() {
        return Err(io::Error::other(format!("destroy: {status}")));
    }
    println!("verdict=plugin_abi_memory_round_trip_holds");
    Ok(())
}
