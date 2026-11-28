// =============================================================================
// File: hot_path_admission_tests.rs
// Description: Witnesses of the ADR-0034 Stage 3 H1 per-call bookkeeping removals: the retained
//              table admission, the one draining classification, and the handle hasher.
// Example: cargo test -p tenta-device --lib hot_path_admission
// =============================================================================

//! **What H1 removed, and what still has to refuse.**
//!
//! A hosted call used to admit the plugin's tables three times (`InProcessAdapter::require` →
//! `PluginTables::require` → `PluginTables::present`) and classify its function for draining twice.
//! H1 keeps one admission, taken where the table enters the adapter and carried by
//! [`AdmittedTables`], one lookup and one classification. These tests say that the answers did not
//! move: the lookup a caller holding an admission gets is the lookup everyone else gets, for every
//! function of every group and for a table that offers a group as well as one that does not; the
//! draining decision a classified caller gets is the one the function-shaped call gets, in every
//! phase; and a malformed table is still refused where it enters, which is the only place ADR-0025
//! leaves for it.

use super::api::{AdmittedTables, PluginTables};
use super::error::PluginRefusal;
use super::fixture;
use super::groups::{DrainingAdmission, FunctionGroup, GroupFunction, PLUGIN_FUNCTION_GROUPS};
use super::hosting::InProcessAdapter;
use super::lifecycle::{LifecycleHandle, LifecyclePhase};

/// Every function this ABI has, in one list, so no arm of the lookup is left unasked.
fn every_function() -> Vec<GroupFunction> {
    PLUGIN_FUNCTION_GROUPS
        .iter()
        .flat_map(|entry| entry.functions().iter().copied())
        .collect()
}

/// The conforming table, and the same table with three optional groups withdrawn, so the `None`
/// arm of the lookup — a group that is not offered at all — is asked as often as the `Some` one.
fn tables_offered_and_withdrawn() -> [PluginTables; 2] {
    let conforming = fixture::conforming_tables();
    let mut withdrawn = conforming;
    // Canonically absent: the tag is cleared *and* the payload is emptied, which is what admission
    // requires of a group a plugin does not offer.
    withdrawn.state_tiering =
        super::api::OptionalApiTable::absent(super::api::StateTieringApi::empty());
    withdrawn.persistent_state =
        super::api::OptionalApiTable::absent(super::api::PersistentStateApi::empty());
    withdrawn.opened_device_identity =
        super::api::OptionalApiTable::absent(super::api::OpenedDeviceIdentityApi::empty());
    assert!(
        withdrawn.admit().is_ok(),
        "the withdrawn table is still valid"
    );
    [conforming, withdrawn]
}

/// **The lookup that skips the admission answers what the lookup that re-admits answers**, for
/// every function of every group, on a table that offers the group and on one that does not.
///
/// **Mutation.** Make one arm of `present_admitted` answer `None` where its wrapper is present, or
/// read the wrong wrapper: this fails on that group's functions. Make `require_admitted` return
/// `Ok` for `Some(false)`: the refusal comparison fails.
#[test]
fn the_admitted_lookup_answers_what_the_admitting_lookup_answers() {
    let functions = every_function();
    assert!(
        functions.len() > 100,
        "the function list is the coverage: {} is too few",
        functions.len()
    );
    for tables in tables_offered_and_withdrawn() {
        let admitted = AdmittedTables::admit(tables).expect("the fixture tables are admitted");
        let mut offered = 0_usize;
        let mut withheld = 0_usize;
        for function in &functions {
            let admitting = tables.present(*function).expect("valid tables");
            assert_eq!(
                admitting,
                tables.present_admitted(*function),
                "{function} answered differently with and without the re-admission"
            );
            match admitting {
                Some(true) => offered += 1,
                Some(false) | None => withheld += 1,
            }
            assert_eq!(
                tables.require(*function),
                tables.require_admitted(*function),
                "{function} was refused differently with and without the re-admission"
            );
            assert_eq!(
                tables.require(*function),
                admitted.require(*function),
                "{function} was refused differently through the admitted wrapper"
            );
        }
        assert!(offered > 0 && offered + withheld == functions.len());
    }
    // The withdrawn table is the one that exercises the `None` arm, and it has to differ from the
    // conforming one somewhere, or the loop above proved nothing about it.
    let [conforming, withdrawn] = tables_offered_and_withdrawn();
    assert_eq!(
        conforming.present_admitted(GroupFunction::PrefetchBlocks),
        Some(true)
    );
    assert_eq!(
        withdrawn.present_admitted(GroupFunction::PrefetchBlocks),
        None
    );
    assert!(
        conforming
            .offers(FunctionGroup::StateTiering)
            .expect("valid")
    );
    assert!(
        !withdrawn
            .offers(FunctionGroup::StateTiering)
            .expect("valid")
    );
}

/// **A malformed table is refused where it enters, and there is no way past that refusal.**
///
/// The admission moved from every call to the one place a table arrives, so this is the witness
/// that the place still refuses. [`AdmittedTables`] has one constructor and it admits; a table that
/// does not pass it cannot become an adapter, and an adapter that exists was built from one that
/// did.
///
/// **Mutation.** Drop the `tables.admit()?` line from `AdmittedTables::admit`: every arm of this
/// test fails, and so does the hosted call that used to catch the same table on its way through.
#[test]
fn a_malformed_table_is_refused_where_it_enters_and_never_becomes_an_adapter() {
    let malformed: Vec<(&'static str, PluginTables)> = vec![
        ("the top-level size", {
            let mut tables = fixture::conforming_tables();
            tables.struct_size += 8;
            tables
        }),
        ("the ABI version", {
            let mut tables = fixture::conforming_tables();
            tables.abi_version = super::version::AbiVersion(super::version::PLUGIN_ABI_VERSION - 1);
            tables
        }),
        ("a wrapper tag that is neither present nor absent", {
            let mut tables = fixture::conforming_tables();
            tables.memory.present = 2;
            tables
        }),
        ("a wrapper's reserved word", {
            let mut tables = fixture::conforming_tables();
            tables.memory.reserved = 1;
            tables
        }),
        ("a nested table's declared size", {
            let mut tables = fixture::conforming_tables();
            tables.memory.table.struct_size += 8;
            tables
        }),
        ("an absent wrapper that is not empty", {
            let mut tables = fixture::conforming_tables();
            tables.state_tiering.present = 0;
            tables
        }),
    ];
    for (what, tables) in malformed {
        let direct = tables.admit().expect_err(what);
        let wrapped = AdmittedTables::admit(tables).expect_err(what);
        assert_eq!(direct, wrapped, "{what} was refused differently");
        assert!(
            InProcessAdapter::new(tables, 1).is_err(),
            "{what} reached an adapter"
        );
        assert!(
            InProcessAdapter::registered(tables, 1, LifecycleHandle::active()).is_err(),
            "{what} reached a registered adapter"
        );
    }
    // The control: a conforming table passes every door.
    let conforming = fixture::conforming_tables();
    assert!(conforming.admit().is_ok());
    assert!(AdmittedTables::admit(conforming).is_ok());
    assert!(InProcessAdapter::new(conforming, 1).is_ok());
}

/// A fresh lifecycle advanced to `phase`, which is the only way to reach one: the phases are a
/// one-way walk and nothing here holds a resource that could hold the walk up.
fn lifecycle_in(phase: LifecyclePhase) -> LifecycleHandle {
    let lifecycle = LifecycleHandle::active();
    if phase >= LifecyclePhase::Draining {
        lifecycle.begin_draining().expect("draining");
    }
    if phase >= LifecyclePhase::Quiesced {
        lifecycle.quiesce().expect("quiesced");
    }
    if phase >= LifecyclePhase::Released {
        lifecycle.release_devices().expect("released");
    }
    if phase >= LifecyclePhase::Detached {
        lifecycle.detach().expect("detached");
    }
    assert_eq!(lifecycle.phase().expect("phase"), phase);
    lifecycle
}

/// **The classified draining decision is the function-shaped one**, for every function and every
/// phase.
///
/// `InProcessAdapter::require` used to call `GroupFunction::draining_admission` twice — once for
/// the post-callback fence and once for the phase — and `LifecycleHandle::admit_function` a third
/// time. It asks once and passes the answer; this is the witness that passing it is the same
/// answer.
///
/// **Mutation.** Have `admit_draining` answer `Ok` for `DrainingAdmission::NewWork` in
/// `Draining`, or have `admit_function` classify a different function: this fails.
#[test]
fn one_draining_classification_answers_what_three_answered() {
    let phases = [
        LifecyclePhase::Active,
        LifecyclePhase::Draining,
        LifecyclePhase::Quiesced,
        LifecyclePhase::Released,
        LifecyclePhase::Detached,
    ];
    let mut refusals = 0_usize;
    for phase in phases {
        let lifecycle = lifecycle_in(phase);
        for function in every_function() {
            let admission = function.draining_admission();
            let by_function = lifecycle.admit_function(function);
            let by_admission = lifecycle.admit_draining(admission);
            assert_eq!(
                by_function, by_admission,
                "{function} in {phase:?} was admitted differently once it was classified"
            );
            assert_eq!(phase.admits(admission), by_function.is_ok());
            if by_function.is_err() {
                refusals += 1;
            }
        }
    }
    assert!(
        refusals > 0,
        "no phase refused anything, so the comparison compared nothing"
    );
    // The classification itself is a function of the function alone, which is what makes passing
    // it around sound. Nothing about the adapter, the phase or the call order enters it.
    for function in every_function() {
        assert_eq!(function.draining_admission(), function.draining_admission());
    }
    assert_eq!(
        GroupFunction::Execute.draining_admission(),
        DrainingAdmission::NewWork
    );
    assert_eq!(
        GroupFunction::Destroy.draining_admission(),
        DrainingAdmission::Drain
    );
}

/// **The hosted call still refuses what it refused**, with the admission taken once.
///
/// The capability refusal comes before the phase refusal, in every phase — the order
/// `InProcessAdapter::require` documents and the one a caller reads when a table does not declare a
/// function at all.
///
/// **Mutation.** Swap the two lines in `require` so the phase is asked first: the draining arm of
/// this test reports `NotAcceptingWork` for a function the capability never declared.
#[test]
fn a_hosted_call_refuses_an_undeclared_function_as_undeclared_in_every_phase() {
    let mut tables = fixture::conforming_tables();
    // Offered as a group, withheld as a function: the shape `CapabilityWithoutFunction` names.
    tables.state_tiering.table.prefetch_blocks = None;
    let lifecycle = LifecycleHandle::active();
    let adapter = InProcessAdapter::registered(tables, 1, lifecycle.clone())
        .expect("the table is otherwise conforming");
    assert!(adapter.test_require(GroupFunction::Execute).is_ok());
    for phase in [LifecyclePhase::Active, LifecyclePhase::Draining] {
        if phase == LifecyclePhase::Draining {
            lifecycle.begin_draining().expect("draining");
        }
        let refusal = adapter
            .test_require(GroupFunction::PrefetchBlocks)
            .expect_err("an undeclared function is refused");
        assert!(
            matches!(
                refusal,
                PluginRefusal::CapabilityWithoutFunction {
                    function: GroupFunction::PrefetchBlocks,
                    ..
                }
            ),
            "{phase:?}: {refusal:?}"
        );
    }
    // And a declared one is refused by the phase in `Draining`, while it was admitted in `Active`
    // — the phase half still works, so the arm above is not passing because nothing is checked.
    assert!(matches!(
        adapter.test_require(GroupFunction::Execute),
        Err(PluginRefusal::NotAcceptingWork {
            phase: LifecyclePhase::Draining
        })
    ));
}

/// **Every buffer an execute declares is still admitted, and admitting them allocates nothing.**
///
/// `ExecuteRequest::admit` used to copy both descriptor slices into `Vec`s to walk them. H1 walks
/// them in place, through the same bounded borrow (`ffi::with_slice_bounded`) that `read_slice` is
/// built on. The checks are the point of the call, so they are the thing to witness: an input that
/// is not readable, an output that is not writable, an unset access mode, a zero allocation and a
/// zero length are each refused, and a well-formed pair is admitted.
///
/// **Mutation.** Drop the `is_writable` arm from the borrowed walk, or the `buffer.admit()?` that
/// precedes it: the matching row below stops being refused.
#[test]
fn a_borrowed_execute_admission_still_refuses_every_malformed_buffer() {
    use super::api::ExecuteInfoRepr;
    use super::binding::ExecuteRequest;
    use super::conformance::{self, ConformanceWorld};
    use super::repr::{ContentHashRepr, ExecutionBufferRepr, SliceRepr};

    let world = ConformanceWorld::fixed();
    let preconditions = vec![conformance::requirement_for(2)];
    let contracts = vec![ContentHashRepr::ZERO];
    let readable = ExecutionBufferRepr::new(7, 0, 64, 0, ExecutionBufferRepr::ACCESS_READ);
    let writable = ExecutionBufferRepr::new(9, 0, 64, 1, ExecutionBufferRepr::ACCESS_WRITE);
    let info_for =
        |inputs: &[ExecutionBufferRepr], outputs: &[ExecutionBufferRepr]| ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: conformance::identity_for(&world, 1),
            exact_preconditions: SliceRepr::of(&preconditions),
            publication_contracts: SliceRepr::of(&contracts),
            inputs: SliceRepr::of(inputs),
            outputs: SliceRepr::of(outputs),
        };
    // The control: a readable input and a writable output are admitted.
    assert!(ExecuteRequest::admit(&info_for(&[readable], &[writable])).is_ok());

    let malformed: Vec<(
        &'static str,
        Vec<ExecutionBufferRepr>,
        Vec<ExecutionBufferRepr>,
    )> = vec![
        (
            "an input declared write-only",
            vec![writable],
            vec![writable],
        ),
        (
            "an output declared read-only",
            vec![readable],
            vec![readable],
        ),
        (
            "an input with no access mode",
            vec![ExecutionBufferRepr::new(
                7,
                0,
                64,
                0,
                ExecutionBufferRepr::ACCESS_UNSET,
            )],
            vec![writable],
        ),
        (
            "an output with no allocation",
            vec![readable],
            vec![ExecutionBufferRepr::new(
                0,
                0,
                64,
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            )],
        ),
        (
            "an output of no length",
            vec![readable],
            vec![ExecutionBufferRepr::new(
                9,
                0,
                0,
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            )],
        ),
        (
            "an output whose range overflows",
            vec![readable],
            vec![ExecutionBufferRepr::new(
                9,
                u64::MAX,
                64,
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            )],
        ),
    ];
    for (what, inputs, outputs) in malformed {
        let refusal = ExecuteRequest::admit(&info_for(&inputs, &outputs)).err();
        assert!(refusal.is_some(), "{what} was admitted");
    }
    // And the two preconditions the same call guards, which is why it exists at all.
    let mut without_preconditions = info_for(&[readable], &[writable]);
    without_preconditions.exact_preconditions = SliceRepr::empty();
    assert!(matches!(
        ExecuteRequest::admit(&without_preconditions),
        Err(PluginRefusal::ExecuteWithoutPreconditions { .. })
    ));
    let mut without_contracts = info_for(&[readable], &[writable]);
    without_contracts.publication_contracts = SliceRepr::empty();
    assert!(matches!(
        ExecuteRequest::admit(&without_contracts),
        Err(PluginRefusal::ExecuteWithoutPreconditions { .. })
    ));
}
