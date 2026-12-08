// =============================================================================
// File: refusal_routing_tests.rs
// Description: Every refused word that names a device sets the device's group 39 record (ABI 42):
//              the table words' routing, held by a walk of the tables' source, and the records a
//              refused word, an exhausted acquire and a ticket's refusal leave, on a host with no
//              card.
// Example: cargo test -p tenta-backend-amd refusal_routing
// =============================================================================

//! The rule (the coordinator's, 2026-11-19, on top of 07a3f2654's shared `note`): the device's
//! record is always the last refused word's, its own record or none. A word reaches it through
//! [`super::executor::AmdBackend::word_noted`] (the tables' `on_model` and `on_state`), through a
//! note of its own (`noted`, `noted_graph`, `noted_import`, `note_refusal`, `note_unsupported`),
//! or through the step family's [`super::executor`] functions, which note under the lock they
//! answer with. A trim a successful word asked for is stderr only.

use super::error::AmdPluginRefusal;
use super::executor::{self, DeviceNamedBy};
use super::tables;
use tenta_device::plugin::repr::{
    CommitVerifiedRepr, DeviceHandle, ExecutableHandle, ModelHandle, MutSliceRepr, PrefixShareRepr,
    RefusalReasonRepr, SeatAcquireRepr, SeatContextRepr, SecurityEnvelope, SliceRepr,
    WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};

/// The model raw the test workspace names; never made resident.
const MODEL: u64 = 0x7a7a;

/// A backend of incarnation one with one open device (no card), and a workspace on it naming
/// [`MODEL`], which is not resident: every seat word resolves the device through the workspace and
/// is refused `NoResidentModel` (a caller's error, no record of its own).
fn a_device_and_a_workspace() -> (DeviceHandle, WorkspaceHandle) {
    executor::reset();
    executor::backend()
        .create(&tenta_device::plugin::api::BackendCreateInfo {
            struct_size: std::mem::size_of::<tenta_device::plugin::api::BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 1,
            security: SECURITY,
        })
        .expect("a backend");
    let mut backend = executor::backend();
    let device = backend.opened_for_a_test(1, SECURITY);
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: 0,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: 0,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 4,
        seats_reserved: 0,
        selected_context: 0,
        prefill_chunk_tokens: 0,
    };
    let workspace = backend.workspace_for_a_test(device, MODEL, SECURITY, policy);
    (device, workspace)
}

/// One table word's call, answering its status.
type Word<'a> = Box<dyn Fn() -> Status + 'a>;

fn seat(device: DeviceHandle, workspace: WorkspaceHandle) -> SeatContextRepr {
    SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::new(MODEL, workspace.generation()),
        workspace,
        slot: 0,
        reserved: 0,
    }
}

fn share(device: DeviceHandle, workspace: WorkspaceHandle) -> PrefixShareRepr {
    PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::new(MODEL, workspace.generation()),
        workspace,
        slot: 0,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle: 1,
        positions: 0,
        owner_tenant: 1,
        owner_context: 1,
    }
}

/// A standing `MEMORY` record, as an older word's `records-short` would leave it.
fn a_stale_record(device: DeviceHandle) {
    let mut backend = executor::backend();
    let raw = backend.open_device_raw(device);
    backend.note_unsupported(
        raw,
        RefusalReasonRepr::MEMORY,
        &"records-short bytes=83886080 need=state",
    );
    assert_eq!(
        backend.last_refusal_for_a_test(device).code,
        RefusalReasonRepr::MEMORY
    );
}

fn record(device: DeviceHandle) -> RefusalReasonRepr {
    executor::backend().last_refusal_for_a_test(device)
}

/// **A refused seat, prefix or image word sets its device's record**: after a standing `MEMORY`
/// record, each of the words the coordinator listed (they answered a status without a note before)
/// is refused through its C table and leaves none, a caller's error having no record of its own.
#[test]
fn every_refused_seat_and_prefix_word_sets_the_devices_record() {
    let _lock = executor::plugin_lock();
    let (device, workspace) = a_device_and_a_workspace();
    let seat = seat(device, workspace);
    let share = share(device, workspace);
    let lifecycle = tables::seat_lifecycle_table();
    let state = tables::model_execution_state_table();
    let sharing = tables::cache_sharing_table();
    let verify = tables::speculative_verify_table();
    let speech = tables::speech_window_table();
    let snapshots = tables::recurrent_snapshots_table();
    let serving = tables::serving_support_table();
    let images = tables::seat_image_table();
    let image = tenta_device::plugin::repr::SeatImageRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatImageRepr>(),
        seat,
        start: 0,
        len: 0,
        offset: 0,
        image_bytes: 0,
        flags: 0,
        reserved: 0,
    };
    let commits = [CommitVerifiedRepr::new(0, 1)];
    let mut reservation = tenta_device::plugin::repr::SeatReservationRepr {
        struct_size: 0,
        granted: 0,
        prompt_word: 0,
        blocks_wanted: 0,
        blocks_available: 0,
    };
    let mut cross = tenta_device::plugin::repr::CrossRegionRepr::UNWRITTEN;
    let words: Vec<(&str, Word<'_>)> = vec![
        (
            "retire_seat",
            Box::new(|| (lifecycle.retire_seat.expect("word"))(&seat)),
        ),
        (
            "pin_seat",
            Box::new(|| (lifecycle.pin_seat.expect("word"))(&seat, 1)),
        ),
        (
            "spill_seat",
            Box::new(|| {
                let mut moved = 0_u64;
                (lifecycle.spill_seat.expect("word"))(&seat, 4, &mut moved)
            }),
        ),
        (
            "release_seat",
            Box::new(|| (state.release_seat.expect("word"))(&seat)),
        ),
        (
            "truncate_seat",
            Box::new(|| {
                let mut kept = 0_u64;
                (state.truncate_seat.expect("word"))(&seat, 0, &mut kept)
            }),
        ),
        (
            "publish_prefix",
            Box::new(|| {
                let mut published = 0_u32;
                (sharing.publish_prefix.expect("word"))(&share, &mut published)
            }),
        ),
        (
            "drop_prefix",
            Box::new(|| {
                let mut dropped = 0_u32;
                (sharing.drop_prefix.expect("word"))(&share, &mut dropped)
            }),
        ),
        (
            "spill_prefix",
            Box::new(|| {
                let mut planned = 0_u64;
                (sharing.spill_prefix.expect("word"))(&share, 4, &mut planned)
            }),
        ),
        (
            "commit_verified",
            Box::new(|| {
                let mut kept = 0_u64;
                (verify.commit_verified.expect("word"))(&seat, SliceRepr::of(&commits), &mut kept)
            }),
        ),
        (
            "drop_cross",
            Box::new(|| (speech.drop_cross.expect("word"))(&seat)),
        ),
        (
            "set_snapshot_budget",
            Box::new(|| (snapshots.set_snapshot_budget.expect("word"))(&seat, 1 << 20)),
        ),
        (
            "set_prefix_store_budget",
            Box::new(|| (serving.set_prefix_store_budget.expect("word"))(&seat, 1 << 20)),
        ),
        (
            "export_seat",
            Box::new(|| {
                let mut length = 0_u64;
                (images.export_seat.expect("word"))(&image, MutSliceRepr::empty(), &mut length)
            }),
        ),
    ];
    for (name, word) in &words {
        a_stale_record(device);
        let status = word();
        assert_ne!(status, Status::OK, "{name} is refused");
        assert_eq!(
            record(device).code,
            RefusalReasonRepr::NONE,
            "{name}'s refusal sets the record to none ({status:?})"
        );
    }
    // the words whose out-parameter is a structure, refused the same way
    a_stale_record(device);
    let status = (state.reserve_seat.expect("word"))(&seat, 16, &mut reservation);
    assert_ne!(status, Status::OK);
    assert_eq!(record(device).code, RefusalReasonRepr::NONE, "reserve_seat");
    a_stale_record(device);
    let status = (speech.get_cross_region.expect("word"))(&seat, &mut cross);
    assert_ne!(status, Status::OK);
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::NONE,
        "get_cross_region"
    );
}

/// **A refusal that keeps the standing record keeps it through the routing, and a word that chose
/// its own record keeps that one**: `word_noted` notes only a refusal the word noted nothing for.
/// A `BUSY` with no record of its own (`SeatInUse`) clears a standing `MEMORY` record, and a wait
/// on a step replaces it by its own sentence under `OTHER`; a succeeding word leaves the record
/// as it was.
#[test]
fn the_routing_notes_what_the_word_did_not_and_keeps_what_it_chose() {
    let _lock = executor::plugin_lock();
    let (device, _) = a_device_and_a_workspace();
    let names = DeviceNamedBy::Device(device);

    a_stale_record(device);
    let busy = executor::backend().word_noted(names, |_| {
        Err::<(), _>(AmdPluginRefusal::SeatInUse("busy".to_owned()))
    });
    assert_eq!(busy.expect_err("refused").status(), Status::BUSY);
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::NONE,
        "a BUSY that is not for room is never read through an older MEMORY record"
    );

    // a wait on a step is the word's own record: the contract's whole sentence, never memory
    a_stale_record(device);
    let waits = executor::backend().word_noted(names, |_| {
        Err::<(), _>(AmdPluginRefusal::StepInFlight("a-transfer-in-flight"))
    });
    assert_eq!(waits.expect_err("refused").status(), Status::BUSY);
    let said = record(device);
    assert_eq!(
        (said.code, said.text()),
        (
            RefusalReasonRepr::OTHER,
            Some("a step is in flight: a-transfer-in-flight")
        )
    );

    a_stale_record(device);
    let poisoned = executor::backend()
        .word_noted(names, |_| Err::<(), _>(AmdPluginRefusal::ModelLoadPoisoned));
    assert!(poisoned.is_err());
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::MEMORY,
        "a poisoned load keeps the record of the refusal that poisoned it"
    );

    a_stale_record(device);
    let chose = executor::backend().word_noted(names, |backend| {
        let raw = backend.open_device_raw(device);
        backend.note_unsupported(raw, RefusalReasonRepr::UNSUPPORTED_ENCODING, &"fp8 heads");
        Err::<(), _>(AmdPluginRefusal::StepInFlight("the word's own"))
    });
    assert!(chose.is_err());
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::UNSUPPORTED_ENCODING,
        "a word's own record is not overwritten by its returned refusal"
    );

    a_stale_record(device);
    let answered = executor::backend().word_noted(names, |_| Ok::<u32, AmdPluginRefusal>(7));
    assert_eq!(answered, Ok(7));
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::MEMORY,
        "an answer notes nothing"
    );
}

/// **An exhausted acquire sets its own record, never none** (the coordinator's contract of
/// 2026-11-20: a `NONE` after an exhausted acquire sent the host to its bytes fallback, which gave
/// cached prefixes for what no room buys): the explicit acquire answers each of its three shorts with
/// the record `resident::LoadedModel::acquire_seat` builds for it, noted on the device: an id range
/// all acquired `seat-ids: every id of the range is acquired` (`OTHER`), a state pool whose every
/// slot an acquired seat holds `state-pages: every slot of the pool is held by an acquired seat`
/// (`OTHER`), a state record the budget could not back `records-short bytes=<N> need=state`
/// (`MEMORY`); a seat taken leaves the record as it was.
///
/// **Mutation.** Answer the id range or the slot shortfall with no record (the road before), or
/// spell either otherwise: this fails.
#[test]
fn an_exhausted_acquire_sets_its_own_record() {
    use crate::kernels::schedule::StatePageTake;
    let resident = include_str!("resident.rs");
    let acquire = &resident[resident
        .find("    pub fn acquire_seat(")
        .expect("the acquire")..];
    let acquire = &acquire[..acquire.find("\n    }\n").expect("its end")];
    assert!(
        acquire.contains("Some(AmdPluginRefusal::SeatIdsFull)"),
        "{acquire}"
    );
    assert!(
        acquire.contains("Some(short.acquire_record())"),
        "{acquire}"
    );
    let _lock = executor::plugin_lock();
    let (device, _) = a_device_and_a_workspace();
    let raw = executor::backend().open_device_raw(device);
    let answer = |exhausted: u32| SeatAcquireRepr {
        struct_size: std::mem::size_of::<SeatAcquireRepr>(),
        seat: if exhausted == SeatAcquireRepr::EXHAUSTED_NONE {
            0
        } else {
            SeatAcquireRepr::NO_SEAT
        },
        exhausted,
    };
    let short = |take| super::resident::SeatShort::of_state_pages(take).acquire_record();
    for (exhausted, refusal, code, text) in [
        (
            SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
            AmdPluginRefusal::SeatIdsFull,
            RefusalReasonRepr::OTHER,
            "seat-ids: every id of the range is acquired",
        ),
        (
            SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
            short(StatePageTake::NoSlot),
            RefusalReasonRepr::OTHER,
            "state-pages: every slot of the pool is held by an acquired seat",
        ),
        (
            SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
            short(StatePageTake::RecordDry { bytes: 1 << 20 }),
            RefusalReasonRepr::MEMORY,
            "records-short bytes=1048576 need=state",
        ),
    ] {
        a_stale_record(device);
        executor::backend().note_acquired(raw, &answer(exhausted), Some(&refusal));
        let noted = record(device);
        assert_eq!(
            (noted.code, noted.text()),
            (code, Some(text)),
            "{refusal:?}"
        );
    }
    let noted = record(device);
    executor::backend().note_acquired(raw, &answer(SeatAcquireRepr::EXHAUSTED_NONE), None);
    assert_eq!(record(device), noted, "a seat taken leaves the record");
}

/// **A ticket's refusal sets its executable's device's record**: `poll_step` and `collect_step`
/// of a ticket the book does not hold, and `collect_step_greedy` of one that is not a chained
/// round's, each leave none after a standing `MEMORY` record.
#[test]
fn a_tickets_refusal_sets_the_record_of_its_executables_device() {
    let _lock = executor::plugin_lock();
    let (device, _) = a_device_and_a_workspace();
    let executable: ExecutableHandle = executor::backend()
        .compile_region(device, &tenta_device::plugin::repr::ArtifactRepr::NULL)
        .expect("an executable on the device");
    a_stale_record(device);
    assert_eq!(
        executor::poll_step_async(executable, 9).err(),
        Some(Status::INVALID)
    );
    assert_eq!(record(device).code, RefusalReasonRepr::NONE, "poll_step");
    a_stale_record(device);
    assert_eq!(
        executor::collect_step_async(executable, 9, &mut [], &mut []).err(),
        Some(Status::INVALID)
    );
    assert_eq!(record(device).code, RefusalReasonRepr::NONE, "collect_step");
    a_stale_record(device);
    assert_eq!(
        executor::collect_chained_async(
            executable,
            9,
            tenta_pool_runtime::ChainedWord::Greedy,
            &mut [],
            &mut [],
        )
        .err(),
        Some(Status::INVALID)
    );
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::NONE,
        "collect_step_greedy"
    );
}

/// **A draft refused for a verify shadow sets its `MEMORY` record on a fresh device** (the review of
/// the host's commit: both draft words run the pass inside an `Ok`, so `step_unlocked`'s note never
/// saw it): the settle of the draft notes the refusal, its sentence the one the host matches by
/// `contains("pool_room_short:")`.
#[test]
fn a_draft_refused_for_a_shadow_sets_its_memory_record() {
    let _lock = executor::plugin_lock();
    let (device, _) = a_device_and_a_workspace();
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::NONE,
        "a fresh device"
    );
    let detail = crate::kernels::schedule::verify_shadow_short_detail(3, 83_886_080, 0, 1);
    let settled =
        executor::backend().settle_draft(MODEL, Err(AmdPluginRefusal::PoolRoomShort(detail)));
    assert_eq!(settled.expect_err("refused").status(), Status::BUSY);
    let noted = record(device);
    assert_eq!(noted.code, RefusalReasonRepr::MEMORY);
    let text = noted.text().expect("utf-8");
    assert!(text.contains("pool_room_short:"), "{text}");
    assert!(
        text.ends_with("bytes_short=83886080 shadows_short=1"),
        "{text}"
    );
}

// ---- the structural guard ------------------------------------------------------------------------

/// The top-level functions of a source file, by name, each with its body: from its `fn` line to
/// the first `}` at column zero after it.
fn functions(source: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = source.lines().collect();
    let mut found = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        let name = [
            "extern \"C\" fn ",
            "fn ",
            "pub fn ",
            "pub(crate) fn ",
            "unsafe extern \"C\" fn ",
        ]
        .iter()
        .find_map(|start| line.strip_prefix(start))
        .and_then(|rest| rest.split(['(', '<']).next())
        .map(str::to_owned);
        let Some(name) = name else {
            index += 1;
            continue;
        };
        let end = (index + 1..lines.len())
            .find(|&at| lines[at] == "}")
            .unwrap_or(lines.len() - 1);
        found.push((name, lines[index..=end].join("\n")));
        index = end + 1;
    }
    found
}

/// What sets the record inside a function's body: the tables' routing helpers, the executor's
/// noting helpers, or a voice's `refused`.
const ROUTES: [&str; 9] = [
    "on_model(",
    "on_state(",
    ".word_noted(",
    ".noted(",
    ".noted_graph(",
    "note_refusal(",
    "note_unsupported(",
    "note_no_record(",
    "refused(",
];

/// **The table functions that reach the executor and name no device whose record they could set**,
/// each with why. Anything else that reaches the executor must route its refusal.
const NAMES_NO_DEVICE: [(&str, &str); 13] = [
    ("on_model", "the routing helper itself (word_noted)"),
    (
        "deliver",
        "not a word: records the core's completion handler's answer after a submit",
    ),
    ("on_state", "the routing helper itself (word_noted)"),
    ("create", "names a backend; no device is open"),
    ("destroy", "names a backend"),
    ("probe", "names a backend; lists cards, opens none"),
    ("free_device_list", "names a backend's probe list"),
    (
        "open_device",
        "names a backend and a card; no device is open until it answers",
    ),
    ("set_lifecycle_phase", "names a backend"),
    ("query_event", "an event's ledger keeps no device"),
    ("wait_event", "an event's ledger keeps no device"),
    ("cancel_event", "an event's ledger keeps no device"),
    (
        "get_refusal_reason",
        "the record's read, which by the rule sets nothing",
    ),
];

/// **Every table word that reaches the executor and names a device notes its refusal** (the
/// coordinator's guard, so the list of routed words cannot rot): a walk of every top-level function
/// of `tables.rs` and `voice.rs` that reaches the executor (`executor::` or `graph::`), each of
/// which routes through a helper that notes, notes in place, calls a step-family function of the
/// executor that notes under its own lock, or is named in [`NAMES_NO_DEVICE`] with why. A word
/// naming a model reaches the state only through `on_model` (`backend_naming` appears once, in
/// it), and every whole-state lock is taken by `on_state`, followed by `word_noted`, used as a
/// graph dispatch probe, or held by a function that notes.
#[test]
fn every_table_word_that_names_a_device_notes_its_refusal() {
    let executor_source = include_str!("executor.rs");
    let executor_functions = functions(executor_source);
    let notes_under_its_lock = |name: &str| {
        executor_functions
            .iter()
            .find(|(found, _)| found == name)
            .is_some_and(|(_, body)| {
                body.contains("step_unlocked(")
                    || body.contains("note_refusal(")
                    || body.contains("note_no_record(")
            })
    };
    let mut unrouted = Vec::new();
    let mut walked = 0;
    for (file, source) in [
        ("tables.rs", include_str!("tables.rs")),
        ("voice.rs", include_str!("voice.rs")),
    ] {
        let test_start = source.find("#[cfg(test)]").unwrap_or(source.len());
        for (name, body) in functions(&source[..test_start]) {
            if !body.contains("executor::") && !body.contains("graph::") {
                continue;
            }
            walked += 1;
            if NAMES_NO_DEVICE.iter().any(|(allowed, _)| *allowed == name) {
                continue;
            }
            let routed = ROUTES.iter().any(|route| body.contains(route));
            // a step-family function of the executor, each checked to note under its own lock
            let step_family: Vec<&str> = body
                .match_indices("executor::")
                .filter_map(|(at, _)| {
                    let rest = &body[at + "executor::".len()..];
                    let called = rest.split('(').next()?;
                    (called.ends_with("_unlocked") || called.ends_with("_async")).then_some(called)
                })
                .collect();
            for called in &step_family {
                assert!(
                    notes_under_its_lock(called),
                    "{file} {name} calls executor::{called}, which notes no refusal"
                );
            }
            if !routed && step_family.is_empty() {
                unrouted.push(format!("{file} {name}"));
            }
            if name != "on_state" {
                for (at, _) in body.match_indices("executor::backend()") {
                    let after = &body[at + "executor::backend()".len()..];
                    let after = after.trim_start();
                    assert!(
                        after.starts_with(".word_noted(")
                            || after.starts_with(".graphs()")
                            || after.starts_with(".record_callback_status(")
                            || (after.starts_with(';') && routed)
                            || (after.starts_with(',') && routed)
                            || NAMES_NO_DEVICE.iter().any(|(allowed, _)| *allowed == name),
                        "{file} {name} takes the whole state's lock without routing its refusal"
                    );
                }
            }
        }
    }
    assert!(walked > 100, "the walk found the table words ({walked})");
    assert!(
        unrouted.is_empty(),
        "table words that reach the executor and leave a refusal unnoted: {unrouted:?}"
    );
    // a pass the executor runs inside an `Ok` (so a failed draft can give its drafter back) is
    // settled by a function that notes: a step-family word's inner refusal never skips the note
    for (name, body) in &executor_functions {
        // `Ok(model.word(..)?)` propagates the refusal; `Ok(model.word(..))` keeps it inside
        let wrapped = body.match_indices("|model| Ok(model.").any(|(at, _)| {
            let line = body[at..].lines().next().unwrap_or("");
            !line.contains('?')
        });
        if wrapped {
            assert!(
                body.contains("settle_draft("),
                "executor.rs {name} answers an inner refusal unnoted"
            );
        }
    }
    let settle = &executor_source[executor_source
        .find("fn settle_draft(")
        .expect("the settle")..];
    let settle = &settle[..settle.find("\n    }\n").expect("its end")];
    assert!(
        settle.contains("note_refusal("),
        "the draft's settle notes its refusal"
    );
    let tables_source = include_str!("tables.rs");
    assert_eq!(
        tables_source.matches("executor::backend_naming(").count(),
        1,
        "a word naming a model reaches the state only through on_model"
    );
    let on_model = functions(tables_source)
        .into_iter()
        .find(|(name, _)| name == "on_model")
        .expect("the helper");
    assert!(
        on_model
            .1
            .contains("executor::backend_naming(raw).word_noted(")
    );
}

/// **A trim a successful word asked for writes no record** (the coordinator's form of 2026-11-19):
/// the pool's tail trim names its refusal on stderr only, and none of the words that trim (release,
/// truncate, retire, drop a prefix) notes after it, so a successful word never overwrites a record
/// the host has yet to read.
#[test]
fn a_trim_refusal_is_stderr_only() {
    let resident = include_str!("resident.rs");
    let trim = &resident[resident.find("fn trim_shared_tails(").expect("the trim")..];
    let trim = &trim[..trim.find("\n    }\n").expect("its end")];
    assert!(trim.contains("eprintln!(\"tenta-backend-amd one_budget trim_refused="));
    assert!(
        !trim.contains("refusal ="),
        "a trim keeps no refusal for a record"
    );
    assert!(!resident.contains("take_trim_refusal"));
    let executor_source = include_str!("executor.rs");
    assert!(!executor_source.contains("note_trim_refusal"));
    for word in [
        "pub fn release_seat(",
        "pub fn truncate_seat(",
        "pub fn retire_seat(",
        "pub fn drop_prefix(",
    ] {
        let body = &executor_source[executor_source.find(word).expect(word)..];
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(
            !body.contains("note_"),
            "{word} notes nothing past its own outcome"
        );
    }
}

/// **A copy queue lost uncertainly under a spill the trim landed fences the model** (the review of
/// 2026-11-26): the trim lands the pool's spills first, a failed job is taken off the list there,
/// and no later settle would meet it, so the trim itself reads the card's copy queue after a
/// refusal and fences by name, as the settle's commit does; it lands only with nothing of the
/// model in flight, and the handles' lists are renamed before the word ends.
///
/// **Mutation (run).** Take the fence out of the trim: this fails.
#[test]
fn a_trim_that_lost_its_copy_queue_fences_the_model() {
    let resident = include_str!("resident.rs");
    let trim = &resident[resident
        .find("    fn trim_shared_tails(")
        .expect("the trim")..];
    let trim = &trim[..trim.find("\n    }\n").expect("its end")];
    let flat = trim.split_whitespace().collect::<Vec<_>>().join(" ");
    let order = [
        "let land = !(self.in_flight.is_live() || self.chained.is_live());",
        "ResidentEngine::Mixed(engine) => engine.trim_shared_tail(land),",
        "ResidentEngine::Dense(engine) => engine.trim_shared_tail(land),",
        "if let Err(error) = trimmed { let queue_lost = engine .store_card_mut() .is_some_and(|card| \
         card.copy_queue_uncertain()); if trim_refusal_fences(&error, queue_lost) { \
         lost.get_or_insert(error.to_string()); }",
        "if let Some(cause) = lost && self.fenced.is_none() { self.fenced = Some(cause); }",
        "let _ = self.rename_shared_blocks();",
    ];
    let mut from = 0;
    for step in order {
        let at = flat[from..]
            .find(step)
            .unwrap_or_else(|| panic!("`{step}` is not in the trim, in order: {flat}"));
        from += at + step.len();
    }
}

/// **A trim the card itself refused fences the model, a refusal that moved nothing does not** (the
/// trim moves blocks, rewrites rows and unmaps, and AMD's error for a cut torn after the table
/// moved is the card's own): a card's error is the class a word answers `DEVICE_LOST` for and
/// fences; a pool short of room, a block table's refusal and a group's ordinary `BUSY` do not; a
/// copy queue lost uncertainly fences whatever the error says.
///
/// **Named limit:** a cut torn by a refusal the pool itself built after the table moved (a table
/// refusal, a pool fault: invariant breaches) keeps that refusal's class on AMD, whose torn error
/// is the error unchanged, and is still only named; fencing it needs a typed torn marker.
///
/// **Mutations caught (2026-11-26):** the class dropped from the rule (only a lost queue fences,
/// as before); every refusal fencing.
#[test]
fn a_trim_the_card_refused_fences_and_a_refusal_that_moved_nothing_does_not() {
    use super::resident::trim_refusal_fences;
    use std::io;
    // what the card answered an unmap, a row write, a wait
    let card = io::Error::from_raw_os_error(5);
    assert!(trim_refusal_fences(&card, false));
    let named = io::Error::other("the card refused the unmap of extent 7");
    assert!(trim_refusal_fences(&named, false));
    // refusals that moved nothing
    let short = io::Error::new(
        io::ErrorKind::OutOfMemory,
        crate::kernels::schedule::PoolRoomShort {
            detail: "pool_room_short: seat 0 landing=0 bytes_short=4096".to_owned(),
        },
    );
    assert!(!trim_refusal_fences(&short, false));
    let busy = io::Error::other(AmdPluginRefusal::PoolRoomShort(
        "a rank of the group is short".to_owned(),
    ));
    assert!(!trim_refusal_fences(&busy, false));
    let table = io::Error::other(tenta_cache::CapacityRefusal::RegionOutsideCache {
        region: 9,
        regions: 4,
    });
    assert!(!trim_refusal_fences(&table, false));
    // a queue lost without a certain retirement fences under any error
    assert!(trim_refusal_fences(&short, true));
}

/// The body of `pub fn <name>(` in `source`, to its first closing brace at four columns.
fn method_body<'a>(source: &'a str, start: &str) -> &'a str {
    let body = &source[source.find(start).expect(start)..];
    &body[..body.find("\n    }\n").expect("its end")]
}

/// **A zero-size seat-image query writes its own record** (ABI 49 group 43 `export_seat` answering
/// length 0, 2026-11-20): the model's word answers its zero beside a `seat-image-none: <reason>`
/// refusal for every road that answers none (no image parts, a range, an image past the bound),
/// and the executor notes it through `noted_import`, so an earlier word's record is never read for
/// the query's zero; the record is code `OTHER` with the reason's text. (The card road is
/// `seat_image_card_tests`' round trip: a range and a seat holding no position.)
///
/// **Mutation.** Answer the executor's `export_seat` without `noted_import`, or a query's zero with
/// no refusal beside it: this fails.
#[test]
fn a_zero_seat_image_query_writes_its_own_record() {
    let executor_source = include_str!("executor.rs");
    let word = method_body(executor_source, "pub fn export_seat(");
    assert!(
        word.contains("self.noted_import(raw, answered)"),
        "the query's answer is noted: {word}"
    );
    let images = include_str!("seat_images.rs");
    let export = method_body(images, "pub fn export_seat(");
    let query = &export[..export.find("let asked =").expect("the read")];
    assert!(!query.contains("return Ok((0, None))"), "{query}");
    assert_eq!(query.matches("return none(").count(), 3, "{query}");
    let _lock = executor::plugin_lock();
    let (device, _) = a_device_and_a_workspace();
    a_stale_record(device);
    let raw = executor::backend().open_device_raw(device);
    executor::backend().note_refusal(raw, &AmdPluginRefusal::SeatImageNone("no-positions"));
    let noted = record(device);
    assert_eq!(noted.code, RefusalReasonRepr::OTHER);
    assert_eq!(noted.text(), Some("seat-image-none: no-positions"));
}

/// **A refused `synthesize` writes its own group 39 record or none** (the long-owed half of the
/// routing guard): the admission runs through `word_noted`, and every refusal past it (a request
/// its description refuses, ids past the voice, a destination below the bound, the voice's own
/// refusal) goes through `refused`, which notes the refusal's record or none; the only bare
/// `INVALID`s are the pointer guards before the admission, which no word of any table notes, and a
/// write of the answer the host's pointer refused. On the host with no card, a `synthesize` naming a
/// model no voice holds clears a standing `MEMORY` record.
///
/// **Mutation.** Return a refused request's `INVALID` without `refused(`, or let `refused` skip the
/// none case: this fails.
#[test]
fn a_refused_synthesize_writes_its_own_record_or_none() {
    let voice = include_str!("voice.rs");
    let word = &voice[voice.find("extern \"C\" fn synthesize(").expect("the word")..];
    let word = &word[..word.find("\n}\n").expect("its end")];
    let admitted = &word[word.find(".word_noted(").expect("the admission")..];
    for line in admitted.lines() {
        let line = line.trim();
        if line.contains("Status::INVALID") || line.contains(".status()") {
            assert!(
                line.contains("refused(")
                    || line == "Err(refusal) => return refusal.status(),"
                    || line == "Some(Ok(_)) => Status::INVALID,",
                "a refusal past the admission is noted: {line}"
            );
        }
    }
    let helper = &voice[voice.find("fn refused(").expect("the helper")..];
    let helper = &helper[..helper.find("\n}\n").expect("its end")];
    assert!(helper.contains("note_refusal(device, refusal)"));
    assert!(helper.contains("note_no_record(device)"));
    let _lock = executor::plugin_lock();
    let (device, workspace) = a_device_and_a_workspace();
    a_stale_record(device);
    let table = super::voice::speech_synthesis_table();
    let context = tenta_device::plugin::repr::ModelLoadContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: tenta_device::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceOperationContext>()
                as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    };
    let ids = [1_u32, 2, 3];
    let request = tenta_device::plugin::repr::SynthesisRequestRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SynthesisRequestRepr>(),
        ids: SliceRepr::of(&ids),
        noise_scale: 0.667,
        length_scale: 1.0,
        noise_w: 0.8,
        reserved: 0,
        seed: 1,
    };
    let mut written = 0_u64;
    let status = (table.synthesize.expect("word"))(
        ModelHandle::new(MODEL, workspace.generation()),
        &context,
        &request,
        MutSliceRepr::empty(),
        &mut written,
    );
    assert_ne!(status, Status::OK);
    assert_eq!(
        record(device).code,
        RefusalReasonRepr::NONE,
        "the refused synthesize set the record to none ({status:?})"
    );
}
