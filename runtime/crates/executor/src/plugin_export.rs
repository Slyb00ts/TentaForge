// =============================================================================
// File: plugin_export.rs
// Description: This crate's contract, in the shape it crosses the plugin boundary. One list of
//              operation kinds, one list of recovery functions, and the conversions between the
//              typed values here and the `#[repr(C)]` values there.
// Example: plugin_export::operation_kind_wire(BackendOperationKindTag::Copy)
// =============================================================================

//! TF-P02-009 defines the execution contract in Rust types, and a Rust type does not cross a
//! dynamic library boundary. TF-P02-011 defines the C ABI. This module is where the two meet, and
//! it exists so that they meet in exactly one place.
//!
//! What it owns is small and load-bearing:
//!
//! - the wire code of each [`BackendOperationKind`], which is its index in
//!   [`crate::abi::BACKEND_OPERATION_KINDS`] — so the code and the replay-safety table are the same
//!   list, and adding a kind cannot give it a code that another kind already answers to;
//! - the mapping from [`crate::abi::RecoveryFunction`] to the ABI's
//!   [`tenta_device::plugin::groups::GroupFunction`], which is what makes "a level requires these
//!   functions" and "the plugin must have these pointers" one statement;
//! - the conversions from this crate's identities to the ABI's reprs.
//!
//! It does *not* own a second copy of anything. The tests at the bottom read both lists and fail if
//! they stop being the same set — this tree has paid five times for two lists that were supposed to
//! agree.

use crate::abi::{
    BACKEND_OPERATION_KINDS, BackendOperationKindTag, EXECUTION_CONTRACT_VERSION, RecoveryFunction,
};
use crate::error::{ExecutorRefusal, ExecutorResult, VariantSubject};
use crate::identity::SubmissionIntentId;
use crate::recovery::{
    AttemptRecoveryLevel, AttemptRecoveryOperationCapability, AttemptTakeoverSemantics,
    BackendAttemptStatus, OperationAttemptKey, RecoveryDomainPosition,
};
use tenta_core_types::ContentHash;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    AttemptRecoveryOperationCapabilityRepr, BackendAttemptStatusRepr, ContentHashRepr,
    OperationAttemptKeyRepr, RecoveryDomainPositionRepr,
};

/// The wire code of an operation kind: its position in the one table.
///
/// Derived rather than written. A code written beside the table is a second list, and the failure
/// mode is the one this tree keeps paying for: the table gains a row, the codes do not, and two
/// kinds answer to one number.
pub fn operation_kind_wire(tag: BackendOperationKindTag) -> ExecutorResult<u32> {
    for (index, entry) in BACKEND_OPERATION_KINDS.iter().enumerate() {
        if entry.tag() == tag {
            return u32::try_from(index).map_err(|_| ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::BackendOperationKind,
            });
        }
    }
    Err(ExecutorRefusal::UnknownVariant {
        subject: VariantSubject::BackendOperationKind,
    })
}

/// Reads an operation kind back off the wire, refusing a code the table has no row for.
pub fn operation_kind_from_wire(code: u32) -> ExecutorResult<BackendOperationKindTag> {
    let index = usize::try_from(code).map_err(|_| ExecutorRefusal::UnknownVariant {
        subject: VariantSubject::BackendOperationKind,
    })?;
    BACKEND_OPERATION_KINDS
        .get(index)
        .map(crate::abi::OperationKindEntry::tag)
        .ok_or(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::BackendOperationKind,
        })
}

/// The ABI function a recovery function is.
///
/// Three functions, three pointers. The reason this is a total function rather than a lookup by
/// name is that a name comparison would still compile when one side renames something.
#[must_use]
pub const fn recovery_function_abi(function: RecoveryFunction) -> GroupFunction {
    match function {
        RecoveryFunction::RecoveryPosition => GroupFunction::GetRecoveryPosition,
        RecoveryFunction::QueryAttempt => GroupFunction::QueryAttemptStatus,
        RecoveryFunction::DispatchDeduplicated => GroupFunction::DispatchDeduplicated,
    }
}

/// The wire code of a recovery level, in the order the levels are declared.
///
/// `DedupeAdmission::DEDUPE_LEVEL` on the other side is this same number for the same level, which
/// is why the dedupe gate can be written against a code that crossed a socket.
#[must_use]
pub const fn recovery_level_wire(level: AttemptRecoveryLevel) -> u32 {
    match level {
        AttemptRecoveryLevel::None => 0,
        AttemptRecoveryLevel::DurableAttemptQuery => 1,
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe => 2,
        // No wildcard. `AttemptRecoveryLevel` is `#[non_exhaustive]` for other crates, but inside
        // this one the match is exhaustive — so a level added later stops this function compiling
        // rather than silently taking a code. Which is the outcome to want: the permissive code
        // would admit a dedupe nobody declared, and the cautious one would silently disable a
        // level somebody did.
    }
}

/// A content hash in the shape it crosses.
pub fn hash_repr(hash: &ContentHash) -> ExecutorResult<ContentHashRepr> {
    ContentHashRepr::of(hash).map_err(|_| ExecutorRefusal::UnknownVariant {
        subject: VariantSubject::BackendOperationKind,
    })
}

/// A submission intent as the ABI carries it.
#[must_use]
pub const fn submission_intent_wire(intent: SubmissionIntentId) -> u64 {
    intent.get()
}

/// An attempt key in the shape it crosses.
///
/// The portable identity crosses as its own field, because that is what a durable store is keyed
/// by: the whole key names one incarnation's attempt, and the portable half names the operation
/// across the restarts of the thing that ran it.
pub fn attempt_key_repr(key: &OperationAttemptKey) -> ExecutorResult<OperationAttemptKeyRepr> {
    Ok(OperationAttemptKeyRepr {
        operation_kind: operation_kind_wire(key.operation().tag())?,
        // Refused, not clamped. Two attempts past `u32::MAX` would otherwise cross as the same
        // wire sequence, and this value is what a dedupe and a recovery lookup identify one attempt
        // by: an identity that collides silently is worse than a dispatch that does not happen.
        sequence: u32::try_from(key.attempt().get()).map_err(|_| {
            ExecutorRefusal::AttemptSequenceNotRepresentable {
                attempt: key.attempt().get(),
            }
        })?,
        incarnation: key.backend_incarnation().get(),
        recovery_domain: key.recovery_domain().get(),
        portable_identity: hash_repr(&key.portable_identity()?)?,
    })
}

/// What a backend promises about one kind, in the shape it crosses.
pub fn operation_capability_repr(
    capability: &AttemptRecoveryOperationCapability,
) -> ExecutorResult<AttemptRecoveryOperationCapabilityRepr> {
    let lease = capability.in_flight_lease();
    let resolution = capability.max_resolution_time();
    Ok(AttemptRecoveryOperationCapabilityRepr {
        operation_kind: operation_kind_wire(capability.operation().tag())?,
        level: recovery_level_wire(capability.level()),
        in_flight_lease_millis: lease
            .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0),
        max_resolution_millis: resolution
            .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0),
        has_in_flight_lease: u32::from(lease.is_some()),
        has_max_resolution: u32::from(resolution.is_some()),
    })
}

/// A recovery domain position in the shape it crosses.
///
/// `is_attested` is set because a position built from a [`RecoveryDomainPosition`] carries a
/// certificate a store issued. The far side refuses one without it, which is how "a process clock
/// does not cross as a time" survives a socket that carries only numbers.
///
/// The takeover semantics is a parameter rather than a field of the position, because a position is
/// where the domain is and the semantics is what its provider promises. It used to cross as a
/// hardcoded zero, which is the far side's *unset* code — a declared value crossing as no value.
pub fn position_repr(
    position: &RecoveryDomainPosition,
    takeover: AttemptTakeoverSemantics,
) -> ExecutorResult<RecoveryDomainPositionRepr> {
    Ok(RecoveryDomainPositionRepr {
        domain: position.domain().get(),
        sequence: position.sequence().get(),
        micros_since_domain_epoch: position.observed_at().micros_since_domain_epoch(),
        attestation: hash_repr(position.certificate().attestation())?,
        is_attested: 1,
        takeover_semantics: takeover_semantics_wire(takeover),
    })
}

/// The takeover semantics as the ABI carries it.
///
/// Exhaustive, with no wildcard, for the reason [`recovery_level_wire`] gives: a semantics added
/// later stops this function compiling rather than crossing as a code that means something else.
/// Zero is deliberately not used — it is the unset field on the far side, and it is refused there.
#[must_use]
pub const fn takeover_semantics_wire(takeover: AttemptTakeoverSemantics) -> u32 {
    match takeover {
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain => {
            RecoveryDomainPositionRepr::TAKEOVER_PORTABLE_WITHIN_RECOVERY_DOMAIN
        }
        AttemptTakeoverSemantics::AmbiguousOnProviderTakeover => {
            RecoveryDomainPositionRepr::TAKEOVER_AMBIGUOUS_ON_PROVIDER_TAKEOVER
        }
    }
}

/// An attempt status in the shape it crosses.
pub fn attempt_status_repr(
    status: &BackendAttemptStatus,
) -> ExecutorResult<BackendAttemptStatusRepr> {
    let (tag, result_hash) = match status {
        BackendAttemptStatus::Unknown => (BackendAttemptStatusRepr::UNKNOWN, None),
        BackendAttemptStatus::InFlight(_) => (BackendAttemptStatusRepr::IN_FLIGHT, None),
        BackendAttemptStatus::Succeeded(hash) => {
            (BackendAttemptStatusRepr::SUCCEEDED, Some(hash.clone()))
        }
        BackendAttemptStatus::Failed(_) => (BackendAttemptStatusRepr::FAILED, None),
        BackendAttemptStatus::Ambiguous => (BackendAttemptStatusRepr::AMBIGUOUS, None),
        // No wildcard, for the reason above: a status added later must be given a tag on purpose.
        // Defaulting one to `Unknown` would have it cross as "the domain has no record", which is a
        // claim about durability rather than an absence of information.
    };
    // No wildcard here either, and the reason is the same one written six lines above: the
    // wildcard that used to be here answered `(ContentHashRepr::ZERO, 0)` for every status but
    // `InFlight`, so a status added later that *did* carry a start record and a deadline would have
    // crossed with a zeroed durable start record — a claim about durability, made by a default.
    let (start_record, deadline) = match status {
        BackendAttemptStatus::InFlight(lease) => (
            hash_repr(lease.start_record().hash())?,
            lease
                .resolution_deadline()
                .timestamp()
                .micros_since_domain_epoch(),
        ),
        // These four genuinely have neither: `Unknown` and `Ambiguous` carry nothing, and a
        // terminal status carries its result rather than a start record and a deadline.
        BackendAttemptStatus::Unknown
        | BackendAttemptStatus::Succeeded(_)
        | BackendAttemptStatus::Failed(_)
        | BackendAttemptStatus::Ambiguous => (ContentHashRepr::ZERO, 0),
    };
    Ok(BackendAttemptStatusRepr {
        tag,
        result_hash: match result_hash {
            Some(hash) => hash_repr(&hash)?,
            None => ContentHashRepr::ZERO,
        },
        start_record,
        resolution_deadline_micros: deadline,
    })
}

/// The version pair a backend is checked against.
///
/// Two numbers, deliberately: the execution contract of TF-P02-009 and the ABI of TF-P02-011 move
/// for different reasons, and collapsing them would make a change to a `#[repr(C)]` struct look
/// like a change to what an executor promises.
#[must_use]
pub const fn contract_versions() -> (u32, u32) {
    (
        EXECUTION_CONTRACT_VERSION,
        tenta_device::plugin::PLUGIN_ABI_VERSION,
    )
}

/// Which functions a level obliges a plugin to offer, as ABI functions.
pub fn required_abi_functions(level: AttemptRecoveryLevel) -> ExecutorResult<Vec<GroupFunction>> {
    Ok(level
        .required_functions()?
        .iter()
        .copied()
        .map(recovery_function_abi)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::RECOVERY_FUNCTIONS;
    use tenta_device::plugin::groups::{FunctionGroup, PLUGIN_FUNCTION_GROUPS};

    #[test]
    fn operation_kinds_are_one_list() {
        // Every kind has a code, every code reads back as the kind it came from, and no two kinds
        // share one. The list is the table's, so a row added there gains a code here for free —
        // and a code written by hand somewhere else would fail the round trip.
        let mut codes = Vec::new();
        for entry in BACKEND_OPERATION_KINDS {
            let code = operation_kind_wire(entry.tag()).expect("a code");
            assert!(!codes.contains(&code), "{} shares a code", entry.name());
            assert_eq!(operation_kind_from_wire(code), Ok(entry.tag()));
            codes.push(code);
        }
        assert_eq!(codes.len(), BACKEND_OPERATION_KINDS.len());

        // A code past the table is refused, never defaulted.
        let past = u32::try_from(BACKEND_OPERATION_KINDS.len()).expect("a small table");
        assert!(operation_kind_from_wire(past).is_err());
        assert!(operation_kind_from_wire(u32::MAX).is_err());
    }

    #[test]
    fn recovery_functions_are_the_abi_functions() {
        // The level table of TF-P02-009 and the attempt-recovery group of TF-P02-011 are the same
        // statement. Every function a level requires is a function of that group, and the ABI has a
        // pointer for it.
        let group = PLUGIN_FUNCTION_GROUPS
            .iter()
            .find(|entry| entry.group() == FunctionGroup::AttemptRecovery)
            .expect("the group exists");
        for level in RECOVERY_FUNCTIONS {
            for function in level.required() {
                let abi = recovery_function_abi(*function);
                assert!(
                    group.functions().contains(&abi),
                    "{} requires {abi}, which the attempt-recovery group does not have",
                    level.name()
                );
            }
        }

        // And the level that names dedupe is the only one that requires the dedupe function, which
        // is the asymmetry chapter 15 states and the reason the gate on the other side exists.
        let dedupe = RECOVERY_FUNCTIONS
            .iter()
            .find(|level| level.name() == "DurableAttemptQueryAndDedupe")
            .expect("the level exists");
        assert!(
            dedupe
                .required()
                .contains(&RecoveryFunction::DispatchDeduplicated)
        );
        let query_only = RECOVERY_FUNCTIONS
            .iter()
            .find(|level| level.name() == "DurableAttemptQuery")
            .expect("the level exists");
        assert!(
            !query_only
                .required()
                .contains(&RecoveryFunction::DispatchDeduplicated)
        );

        // The wire code of the level that names dedupe is the one the ABI's gate admits.
        assert_eq!(
            recovery_level_wire(AttemptRecoveryLevel::DurableAttemptQueryAndDedupe),
            tenta_device::plugin::hosting::DedupeAdmission::DEDUPE_LEVEL
        );
        assert!(
            recovery_level_wire(AttemptRecoveryLevel::DurableAttemptQuery)
                < tenta_device::plugin::hosting::DedupeAdmission::DEDUPE_LEVEL
        );
    }

    #[test]
    fn the_two_contract_versions_are_separate_numbers() {
        let (execution, abi) = contract_versions();
        assert_eq!(execution, EXECUTION_CONTRACT_VERSION);
        assert_eq!(abi, tenta_device::plugin::PLUGIN_ABI_VERSION);
    }

    #[test]
    fn required_functions_of_each_level_are_the_abi_pointers() {
        assert!(
            required_abi_functions(AttemptRecoveryLevel::None)
                .expect("a list")
                .is_empty()
        );
        assert_eq!(
            required_abi_functions(AttemptRecoveryLevel::DurableAttemptQuery).expect("a list"),
            vec![
                GroupFunction::GetRecoveryPosition,
                GroupFunction::QueryAttemptStatus
            ]
        );
        assert_eq!(
            required_abi_functions(AttemptRecoveryLevel::DurableAttemptQueryAndDedupe)
                .expect("a list"),
            vec![
                GroupFunction::GetRecoveryPosition,
                GroupFunction::QueryAttemptStatus,
                GroupFunction::DispatchDeduplicated
            ]
        );
    }
}
