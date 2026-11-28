// =============================================================================
// File: attest.rs
// Description: The one place this backend says which card it executed on, read off the open KFD
//              context rather than taken as an argument.
// Example: let attested = tenta_backend_amd::attest::attested_primary_device()?;
// =============================================================================

//! `ADR-0005` §4a admits a number into the P02 gate matrix only when its production label was
//! struck on a device that attested itself. Until 2026-08-25 the composition root of
//! `runtime/tools/tenta` did the reading and the honesty was that one root's virtue: the serving
//! entry asked its runtime for an `Option<PhysicalDeviceId>`, a default method of a public trait,
//! and the critic panel answered `Some` from a newtype around the shipped fixture and obtained a
//! fully admitted `GateResult` over `StubBackend`, with no device on the seat.
//!
//! [`tenta_core_types::DeviceAttestation`] moved that from virtue to type. The mint is a macro that
//! const-asserts the crate it expands in is a backend crate, so this file is one of the few places
//! in the workspace where it compiles at all — and the identity it is handed is **read**, not
//! supplied. There is no function here taking a `PhysicalDeviceId` and answering an attestation: a
//! caller free to name the card is a caller free to name one that never ran the request, which is
//! the argument [`crate::plugin`]'s declarations already make for themselves.

use std::io;
use tenta_core_types::{DeviceAttestation, PhysicalDeviceId};

/// The card this process's native context is open on, attested.
///
/// [`crate::submit::NativeContext::open_primary`] is the same cached open of the selected card
/// ([`crate::discovery::Device::selected`]) that the engine already took, so this is not a second open, and its `gpu_id` is the
/// identity the KFD acquire, the queue and every allocation were made against. On a host with no
/// device the open fails and there is no attestation to be had, which is what keeps a run on a bare
/// seat off the production measured path.
///
/// **What makes it the card the kernels ran on is now a convention, and it was a property.** While
/// the process could hold one open card there was nothing else to attest. Since
/// [`crate::submit::NativeContext::open`] a process can hold both, and this function reads
/// the selected card again rather than asking the engine which card it took. They agree because the
/// serving path opens exactly one card and opens it through `open_primary`. A caller that opened
/// the other card and ran kernels on it would be attested against this one — the type cannot yet
/// refuse that, and saying so here is the alternative to pretending it can.
pub fn attested_primary_device() -> io::Result<DeviceAttestation> {
    let context = crate::submit::NativeContext::open_primary()?;
    let device = physical_device_of(context.gpu_id())?;
    Ok(tenta_core_types::attest_executing_device!(device))
}

/// **The card a replica of a served model runs on, attested** (ADR-0061 prerequisite P1).
///
/// A replica's load begins on the card its device names, and its engine opens its runner on that
/// card's context ([`crate::submit::NativeContext::open`], one cached open per card), so the
/// context opened here for the card whose topology `gpu_id` is `physical` is the one its kernels
/// ran on, and the identity minted is the one **read** off that context, not `physical` itself. A
/// `physical` that names no card of this machine is refused. The same convention as
/// [`attested_primary_device`]'s holds: the caller names the card the session was loaded on, and
/// the type cannot refuse a caller that names another.
pub fn attested_device_on(physical: u64) -> io::Result<DeviceAttestation> {
    attested_card(card_of(physical)?, physical)
}

/// **The card of this machine whose topology `gpu_id` is `physical`**, read once (a replica's
/// attestation provider resolves its card when it is built, not for every answer).
pub fn card_of(physical: u64) -> io::Result<crate::discovery::Device> {
    crate::discovery::Device::ALL
        .into_iter()
        .find(|device| {
            crate::discovery::locate(*device).is_ok_and(|node| u64::from(node.gpu_id) == physical)
        })
        .ok_or_else(|| io::Error::other(format!("gpu_id {physical} is no card of this machine")))
}

/// [`attested_device_on`] over a card already resolved by [`card_of`]: its cached context is
/// opened and its `gpu_id` read and held to `physical`.
pub fn attested_card(
    device: crate::discovery::Device,
    physical: u64,
) -> io::Result<DeviceAttestation> {
    let context = crate::submit::NativeContext::open(device)?;
    if u64::from(context.gpu_id()) != physical {
        return Err(io::Error::other(format!(
            "the card opened for gpu_id {physical} reports gpu_id {}",
            context.gpu_id()
        )));
    }
    let device = physical_device_of(context.gpu_id())?;
    Ok(tenta_core_types::attest_executing_device!(device))
}

/// One KFD `gpu_id` as the identity telemetry accounts a number against.
///
/// Separated from the open so the mapping is exercised without a device. Zero is refused rather
/// than mapped: `PhysicalDeviceId` has no zero, and a card that reported one would be a card whose
/// identity was never read.
fn physical_device_of(gpu_id: u32) -> io::Result<PhysicalDeviceId> {
    PhysicalDeviceId::new(u64::from(gpu_id)).map_err(|error| {
        io::Error::other(format!(
            "gpu_id {gpu_id} is not a hardware identity this record can carry: {error}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `gpu_id` of zero is not an identity, and one that is becomes the attested card.
    ///
    /// The mapping is the half of [`attested_primary_device`] that can run on a seat with no GPU
    /// lease. That the other half reads rather than accepts the identity is a property of the
    /// signature: there is no argument to pass.
    #[test]
    fn a_gpu_id_of_zero_is_not_a_hardware_identity() {
        assert!(physical_device_of(0).is_err());
        let mapped = physical_device_of(0x2f2f).expect("a card identity");
        assert_eq!(mapped.get(), 0x2f2f);
    }

    /// This crate can mint an attestation and the mint carries the identity it was given.
    ///
    /// The positive control for `tenta_core_types::attest_executing_device`: the same expansion is
    /// a compilation error in `tenta-core-types`' own doctest, in `tenta-serving` and in `tenta`,
    /// and the difference is only which crate it is written in.
    #[test]
    fn this_backend_may_attest_a_card() {
        let card = physical_device_of(0x2f2f).expect("a card identity");
        let attested = tenta_core_types::attest_executing_device!(card);
        assert_eq!(attested.device(), card);
    }
}
