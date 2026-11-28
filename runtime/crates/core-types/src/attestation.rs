// =============================================================================
// File: attestation.rs
// Description: The proof that a piece of hardware was read, not named: a device identity whose
//              macro mint compiles only inside a backend crate, whose `pub` constructor checks the
//              same thing at run time on an argument, and whose real guard is the workspace sweep
//              in tenta-telemetry. The note on `__attested_by_backend_crate` says why.
// Example: let attested = tenta_core_types::attest_executing_device!(physical);
// =============================================================================

//! `ADR-0005` §4a admits a number into the P02 gate matrix only when its `MeasuredPath` is
//! `ProductionServing` **and that label was struck on a device that attested itself**. Until
//! 2026-08-25 the second half of that sentence had no type behind it: the serving entry asked its
//! flow runtime for an `Option<PhysicalDeviceId>`, the method was a default of a public trait
//! answering `None`, and any implementation the caller wrote could answer `Some`. The critic panel
//! wrapped the shipped fixture in a newtype that overrode exactly that one method and produced a
//! fully admitted `GateResult` — `path=production-serving`, `138.8371 tokens/s` — over
//! `StubBackend`, on a seat with no device. It changed not one line of shipped code.
//!
//! The repair is the shape [`crate::hash::ContentHash`] and `MeasuredPathToken` already use in this
//! tree: **the permission stops being a value a caller writes by accident.** [`DeviceAttestation`]
//! has no `Default`, no `Clone` and no `Copy`, and the door meant for callers is
//! [`crate::attest_executing_device`], whose expansion const-asserts that the crate it is expanding
//! in is a backend crate, so it is a compilation error in `tenta-serving`, in `tenta`, in an
//! example, in a benchmark harness and in any crate outside this workspace.
//!
//! ## What the type promises, and what it deliberately does not
//!
//! It promises that the identity inside it came out of a backend crate. That crate's one mint reads
//! the identity off an open device — `NativeContext::open_primary()?.gpu_id()` for
//! `tenta-backend-amd` — so on a host with no device there is no attestation to be had at all, and
//! every cell taken there reduces as a diagnostic harness whatever the caller writes.
//!
//! It does **not** promise that this device executed these particular steps. Nothing short of a
//! signature from the device itself could, and the KFD offers none. What is closed is the gap the
//! panel walked through: a run with no hardware under it can no longer carry the production label,
//! and a crate that is not a backend can no longer say that it can.
//!
//! ## Why it is not `Clone`
//!
//! A cloneable attestation would be a permission that can be taken once and then reused: obtain one
//! from a real card, keep it in a field, and hand it back from a runtime that runs a script. Every
//! answer that carries an attestation therefore has to mint a fresh one, which means going through
//! the backend's live read again. `NativeContext::open_primary` caches one open per card, so the
//! repeat costs a clone of two file handles; the point is that it costs a device.

use crate::identity::PhysicalDeviceId;

/// The prefix of every crate entitled to attest a device it executed on.
///
/// One string, in one place, and a prefix rather than a list: a backend crate is exactly the thing
/// that owns a device, and `runtime/backends/*` is where they live. `tenta-serving` is not one,
/// `tenta` is not one, and neither is a harness.
///
/// **A prefix is satisfiable by choosing a name — written down 2026-08-25, and it is a boundary
/// rather than a defect.** `MeasuredPathToken`'s mint compares against *one exact* crate name, so
/// its `const`-assert binds outside this workspace too: a foreign crate would have to impersonate
/// the core. This one compares a *prefix*, and any crate at all may be named
/// `tenta-backend-anything`. So for a device attestation the macro is a second lock **only inside
/// the workspace**, where the source sweep in `tenta-telemetry` is the lock that actually holds.
///
/// What the guarantee therefore is: **strong inside the trusted composition** — the set of backend
/// crates this binary itself links — and nothing beyond it. A backend loaded at run time is a
/// different trust domain, which no workspace rule can reach; it is covered by the artefact trust
/// contract (trust store, provenance, allowlist, SBOM, expiry, revocation) owned by `TF-P02-040`,
/// and recorded as a boundary in `ADR-0005` §4a. Today the two sets coincide, because nothing in
/// `runtime/` loads a backend dynamically.
pub const ATTESTING_CRATE_PREFIX: &str = "tenta_backend_";

/// One piece of hardware, as read by the backend crate that executed on it.
///
/// Not constructible outside a backend crate **through the macro**; the `#[doc(hidden)]`
/// constructor below is `pub` and checks the crate name it is handed, which is a run-time check on
/// an argument and not a compile-time one on a call site. See that constructor's own note, and the
/// module's, for the whole shape of the guarantee and its limits — the guard that holds outside the
/// macro is `tenta-telemetry`'s workspace sweep.
///
/// It is neither `Clone` nor `Copy`, so an attestation taken once cannot be kept and handed back
/// from a runtime that ran a script instead:
///
/// ```compile_fail
/// # fn probe(attested: &tenta_core_types::attestation::DeviceAttestation)
/// # -> tenta_core_types::attestation::DeviceAttestation {
/// attested.clone()
/// # }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct DeviceAttestation {
    device: PhysicalDeviceId,
}

impl DeviceAttestation {
    /// The hardware this attestation is of.
    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    /// Not API. [`crate::attest_executing_device`] is the API.
    ///
    /// It takes the calling crate's name because the macro hands it `env!("CARGO_CRATE_NAME")`,
    /// which Cargo sets for the crate being compiled — so the check runs at the call site, in a
    /// `const` block, and a crate that is not a backend is a compilation error rather than a panic
    /// at run time.
    ///
    /// **The argument is an argument, and a caller can pass a literal.** That is not a defect this
    /// function can fix: a `macro_rules!` mint expands in the calling crate, so whatever it expands
    /// to is writable by hand there — the same limit `MeasuredPathToken::__production_for_crate`
    /// carries and states. What stands guard is `only_a_backend_crate_attests_an_executing_device`
    /// in `tenta-telemetry`, which reads every `.rs` file under the workspace and fails when this
    /// name appears outside the files entitled to it.
    #[doc(hidden)]
    #[must_use]
    pub const fn __attested_by_backend_crate(crate_name: &str, device: PhysicalDeviceId) -> Self {
        assert!(
            is_attesting_crate(crate_name),
            "only a tenta-backend-* crate may attest an executing device (ADR-0005 §4a)"
        );
        Self { device }
    }
}

/// Whether `name` is the `CARGO_CRATE_NAME` of a backend crate.
///
/// A `const fn` because the check has to run while the constant in the macro's expansion is being
/// evaluated, or the refusal would be a run-time panic instead of a compilation error. The indexing
/// is bounded by the loop's own condition and `<[u8]>::get` is not `const` on this toolchain, so
/// there is no checked form of the read available here.
///
/// **What answering `true` does and does not establish — written down 2026-08-25.** It establishes
/// that the name begins with [`ATTESTING_CRATE_PREFIX`]. That is a property of a *name*, and a name
/// is chosen by whoever writes the manifest, so this predicate is **satisfiable by choosing a
/// name**: `tenta-backend-anything` passes. It is a real lock for the crates of this workspace,
/// whose names are fixed here and swept by
/// `only_a_backend_crate_attests_an_executing_device` in `tenta-telemetry`; it is not a lock on a
/// crate outside it. The guarantee this predicate carries holds **within the trusted composition**
/// — the backend crates the measured binary links — and a backend composed at run time is a
/// different trust domain, owned by `TF-P02-040` and recorded as a boundary in `ADR-0005` §4a.
#[must_use]
#[allow(clippy::indexing_slicing)]
pub const fn is_attesting_crate(name: &str) -> bool {
    let name = name.as_bytes();
    let prefix = ATTESTING_CRATE_PREFIX.as_bytes();
    if name.len() <= prefix.len() {
        return false;
    }
    let mut index = 0;
    while index < prefix.len() {
        if name[index] != prefix[index] {
            return false;
        }
        index += 1;
    }
    true
}

/// The macro road to a [`DeviceAttestation`], const-asserted to a backend crate.
///
/// **Not "the one door", and this file says so ten lines above [`DeviceAttestation::
/// __attested_by_backend_crate`]:** that constructor is `pub`, takes the crate name as an
/// argument, and outside a `const` context checks it with an ordinary `assert!`. The const-assert
/// below belongs to this macro, not to the type. What refuses the other road is the workspace
/// source sweep in `tenta-telemetry`, which is a convention rather than a closure. Withdrawn
/// 2026-09-08, in the file that had the correct answer beside the constructor all along.
///
/// ```compile_fail
/// // `tenta-core-types` is not a backend crate, so its own doctest cannot expand this either.
/// let card = tenta_core_types::PhysicalDeviceId::new(1).expect("a card identity");
/// let _ = tenta_core_types::attest_executing_device!(card);
/// ```
///
/// A backend crate calls it with the identity it just read off the open device. Nothing else
/// compiles: the `const` block below is evaluated in the crate the macro expands in, and a crate
/// whose name does not begin with [`ATTESTING_CRATE_PREFIX`] fails to compile at that block.
#[macro_export]
macro_rules! attest_executing_device {
    ($device:expr) => {{
        const _: () = assert!(
            $crate::attestation::is_attesting_crate(env!("CARGO_CRATE_NAME")),
            "only a tenta-backend-* crate may attest an executing device (ADR-0005 §4a)"
        );
        $crate::attestation::DeviceAttestation::__attested_by_backend_crate(
            env!("CARGO_CRATE_NAME"),
            $device,
        )
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prefix decides, and it decides on whole names rather than on a substring.
    #[test]
    fn only_a_backend_crate_name_is_an_attesting_one() {
        assert!(is_attesting_crate("tenta_backend_amd"));
        assert!(is_attesting_crate("tenta_backend_cpu"));
        assert!(!is_attesting_crate("tenta_backend_"));
        assert!(!is_attesting_crate("tenta_serving"));
        assert!(!is_attesting_crate("tenta"));
        assert!(!is_attesting_crate(""));
        assert!(!is_attesting_crate("not_tenta_backend_amd"));
    }

    /// The attestation carries the identity it was minted with, and nothing else.
    ///
    /// Minted here, inside the defining crate, only to show what the type holds. No crate but a
    /// backend can reach this constructor through the macro, and the `compile_fail` doctest on the
    /// macro is where that is proven.
    #[test]
    fn an_attestation_carries_the_card_it_was_read_from() {
        let card = PhysicalDeviceId::new(0x2f2f).expect("a card identity");
        let attested = DeviceAttestation::__attested_by_backend_crate("tenta_backend_amd", card);
        assert_eq!(attested.device(), card);
    }

    /// It is not `Clone` and not `Copy`, so a permission taken once cannot be handed back twice.
    ///
    /// The statement itself is the `compile_fail` doctest on [`DeviceAttestation`] — a doctest on a
    /// `#[cfg(test)]` item is never collected, so it has to live on the type. This pins the other
    /// half: the value moves, so a field holding one cannot answer `&self` twice.
    #[test]
    fn an_attestation_is_not_reusable() {
        let card = PhysicalDeviceId::new(1).expect("a card identity");
        let attested = DeviceAttestation::__attested_by_backend_crate("tenta_backend_amd", card);
        let moved = attested;
        assert_eq!(moved.device(), card);
    }
}
