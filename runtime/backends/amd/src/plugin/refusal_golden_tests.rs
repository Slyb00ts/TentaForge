// =============================================================================
// File: refusal_golden_tests.rs
// Description: The status and the group 39 record (code and detail) of every refusal this backend
//              answers, and of every classifier road that builds one, pinned to a golden table
//              (ADR-0069 step 1: the refusal layer moved into tenta-device with no change on AMD).
// Example: cargo test -p tenta-backend-amd --lib refusal_golden
// =============================================================================

//! The table [`GOLDEN`] was captured from the code **before** the refusal layer moved
//! into `tenta_device::plugin::refusal`, and every line must stay as it is: a moved status, a
//! moved code or a single changed byte of a detail fails here. One line a case:
//! `label<TAB>status<TAB>code<TAB>detail` (`-` for a refusal that records nothing; the detail is
//! the record's text, `{:?}`-quoted).
//!
//! [`every_variant`] holds one refusal of every [`AmdPluginRefusal`] variant through an exhaustive
//! match, so a variant added without a row here does not compile.
//! A refusal added since has its rows from the day it was added (`VerifyRowsShort`, 2026-12-26).

use super::error::{
    AmdHandleKind, AmdPluginRefusal, IdentityInconsistency, IdentityUnavailable, SubmissionDefect,
    allocation_refusal, device_refusal, load_refusal, prefix_bytes_refusal, verify_refusal,
};
use super::graph::CardGraphError;
use super::reason::{record_of, record_of_graph, record_of_text};
use super::resident::{prefill_rows_failure, refused_before_moving};
use std::io;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;

/// A label for each variant: the exhaustive match that keeps [`every_variant`] whole.
fn label(refusal: &AmdPluginRefusal) -> &'static str {
    use AmdPluginRefusal as R;
    match refusal {
        R::NotAcceptingWork(_) => "NotAcceptingWork",
        R::MalformedStruct(_) => "MalformedStruct",
        R::MissingIdentity => "MissingIdentity",
        R::NothingToCancel => "NothingToCancel",
        R::SubmissionIdentity(_) => "SubmissionIdentity",
        R::CrossContext { .. } => "CrossContext",
        R::StaleGeneration { .. } => "StaleGeneration",
        R::UnknownHandle(_) => "UnknownHandle",
        R::StillHeld(_) => "StillHeld",
        R::LifecycleOutOfOrder => "LifecycleOutOfOrder",
        R::WrongPhysicalDevice { .. } => "WrongPhysicalDevice",
        R::BeyondDeclaredLimit { .. } => "BeyondDeclaredLimit",
        R::RangeOutsideAllocation { .. } => "RangeOutsideAllocation",
        R::UnknownRequestKind { .. } => "UnknownRequestKind",
        R::ArtifactHashMismatch => "ArtifactHashMismatch",
        R::BindCarriesExactRequirement => "BindCarriesExactRequirement",
        R::ExecutableNotBound => "ExecutableNotBound",
        R::ExecuteWithoutPreconditions => "ExecuteWithoutPreconditions",
        R::ExecutionAlreadyObserved { .. } => "ExecutionAlreadyObserved",
        R::Device(_) => "Device",
        R::OpenedIdentityUnavailable(_) => "OpenedIdentityUnavailable",
        R::PlacementUnanswered(_) => "PlacementUnanswered",
        R::OpenedIdentityInconsistent(_) => "OpenedIdentityInconsistent",
        R::MalformedStepPayload(_) => "MalformedStepPayload",
        R::PositionOutsideWindow { .. } => "PositionOutsideWindow",
        R::StepRefused(_) => "StepRefused",
        R::NoResidentModel(_) => "NoResidentModel",
        R::RecurrentSeatCannotRewind { .. } => "RecurrentSeatCannotRewind",
        R::ModelOnAnotherCard { .. } => "ModelOnAnotherCard",
        R::EventPageOnAnotherCard { .. } => "EventPageOnAnotherCard",
        R::ModelManifest(_) => "ModelManifest",
        R::ModelLoadPoisoned => "ModelLoadPoisoned",
        R::ModelChunkMismatch { .. } => "ModelChunkMismatch",
        R::WeightTiers(_) => "WeightTiers",
        R::DiskDirectory(_) => "DiskDirectory",
        R::LoadDoesNotFit(_) => "LoadDoesNotFit",
        R::PrefixesParked { .. } => "PrefixesParked",
        R::SnapshotsHeld { .. } => "SnapshotsHeld",
        R::EncodeSeatHeld { .. } => "EncodeSeatHeld",
        R::EncodeRoomShort(_) => "EncodeRoomShort",
        R::ImportRoomShort(_) => "ImportRoomShort",
        R::ImportMissed(_) => "ImportMissed",
        R::ImportNeverFits(_) => "ImportNeverFits",
        R::SeatImageNone(_) => "SeatImageNone",
        R::ImportIntoHeldSeat(_) => "ImportIntoHeldSeat",
        R::TransferTicket(_) => "TransferTicket",
        R::PoolRoomShort(_) => "PoolRoomShort",
        R::PoolFault(_) => "PoolFault",
        R::RecordsShort { .. } => "RecordsShort",
        R::DrafterSeatsHeld => "DrafterSeatsHeld",
        R::DrafterSplitStaysWithItsGroup => "DrafterSplitStaysWithItsGroup",
        R::DrafterImageGivenBack => "DrafterImageGivenBack",
        R::EncodeRefused(_) => "EncodeRefused",
        R::TransferPending(_) => "TransferPending",
        R::VerifyPending { .. } => "VerifyPending",
        R::StatePagesDry(_) => "StatePagesDry",
        R::StateSlotsHeld => "StateSlotsHeld",
        R::SeatIdsFull => "SeatIdsFull",
        R::SeatInUse(_) => "SeatInUse",
        R::VerifyRoomHeld(_) => "VerifyRoomHeld",
        R::VerifyUndrafted { .. } => "VerifyUndrafted",
        R::VerifyRowsShort { .. } => "VerifyRowsShort",
        R::CacheRefused(_) => "CacheRefused",
        R::VerifyRefused(_) => "VerifyRefused",
        R::DraftPassFailed(_) => "DraftPassFailed",
        R::PrefillRowsPartial(_) => "PrefillRowsPartial",
        R::PromptPartial(_) => "PromptPartial",
        R::SpanRefused(_) => "SpanRefused",
        R::SpannedModelFenced(_) => "SpannedModelFenced",
        R::PrecisionRefused(_) => "PrecisionRefused",
        R::SpeechRefused(_) => "SpeechRefused",
        R::SpeechInputRefused(_) => "SpeechInputRefused",
        R::SpeechSeatHeld(_) => "SpeechSeatHeld",
        R::StepInFlight(_) => "StepInFlight",
        R::ChainedRoundBusy(_) => "ChainedRoundBusy",
        R::ChainedPicksAbsent => "ChainedPicksAbsent",
    }
}

/// One refusal of every variant, the worded ones in sentences whose words name each code.
fn every_variant() -> Vec<AmdPluginRefusal> {
    use AmdPluginRefusal as R;
    let text = |words: &str| words.to_owned();
    vec![
        R::NotAcceptingWork(LifecyclePhase::Draining),
        R::MalformedStruct("ModelShapeRepr"),
        R::MissingIdentity,
        R::NothingToCancel,
        R::SubmissionIdentity(SubmissionDefect::StructSize),
        R::SubmissionIdentity(SubmissionDefect::MissingIntent),
        R::SubmissionIdentity(SubmissionDefect::SecurityContext),
        R::SubmissionIdentity(SubmissionDefect::Tenant),
        R::CrossContext { open: 3, asked: 4 },
        R::StaleGeneration {
            expected: 1,
            observed: 2,
        },
        R::UnknownHandle(AmdHandleKind::Backend),
        R::UnknownHandle(AmdHandleKind::Device),
        R::UnknownHandle(AmdHandleKind::Allocation),
        R::UnknownHandle(AmdHandleKind::Queue),
        R::UnknownHandle(AmdHandleKind::Event),
        R::UnknownHandle(AmdHandleKind::Executable),
        R::StillHeld(AmdHandleKind::Allocation),
        R::LifecycleOutOfOrder,
        R::WrongPhysicalDevice {
            asked: 5,
            running: 6,
        },
        R::BeyondDeclaredLimit { asked: 9, limit: 8 },
        R::RangeOutsideAllocation {
            offset: 1,
            length: 2,
            size: 3,
        },
        R::UnknownRequestKind {
            subject: "residency",
            raw: 7,
        },
        R::ArtifactHashMismatch,
        R::BindCarriesExactRequirement,
        R::ExecutableNotBound,
        R::ExecuteWithoutPreconditions,
        R::ExecutionAlreadyObserved { intent: 11 },
        R::Device(text("a queue fault")),
        R::Device(text("Cannot allocate memory (os error 12)")),
        R::OpenedIdentityUnavailable(IdentityUnavailable::NoRetainedContext),
        R::OpenedIdentityUnavailable(IdentityUnavailable::DomainNotRepresentable),
        R::PlacementUnanswered(text(
            "no reader of this backend reads the encoding pair 7/9",
        )),
        R::PlacementUnanswered(text("a prefill chunk it does not cut")),
        R::OpenedIdentityInconsistent(IdentityInconsistency::ContextIsNotTheOpenedDevice {
            opened: 1,
            context: 2,
        }),
        R::OpenedIdentityInconsistent(IdentityInconsistency::RenderNodeNotBdf),
        R::OpenedIdentityInconsistent(IdentityInconsistency::MalformedRetainedBdf),
        R::OpenedIdentityInconsistent(IdentityInconsistency::TopologyAddressDisagreesWithBdf {
            domain: 1,
            location: 2,
        }),
        R::MalformedStepPayload("magic"),
        R::PositionOutsideWindow {
            first: 10,
            count: 4,
            window: 12,
        },
        R::StepRefused("a Gemma 4 run starting past what its seat holds".to_owned()),
        R::NoResidentModel("two models"),
        R::RecurrentSeatCannotRewind {
            seat: 2,
            asked: 3,
            holds: 9,
        },
        R::ModelOnAnotherCard {
            asked: 1,
            opened: 2,
            opened_bdf: text("0000:03:00.0"),
        },
        R::EventPageOnAnotherCard {
            page: text("card 0"),
            model: text("card 1"),
        },
        R::ModelManifest(text("the AMD backend runs no hybrid of these widths yet")),
        R::ModelManifest(text("a head width of 96 is not served")),
        R::ModelManifest(text("a head dimension of 96")),
        R::ModelManifest(text("head_dim 96")),
        R::ModelManifest(text("the tensor is encoded as Q2")),
        R::ModelManifest(text("a quantization this backend does not read")),
        R::ModelManifest(text("a weight format this backend does not read")),
        R::ModelManifest(text("the plan's budget is spent")),
        R::ModelManifest(text("the cut does not fit")),
        R::ModelManifest(text("a pool that would EXCEED the card")),
        R::ModelManifest(text("an RMS epsilon of NaN is not finite and positive")),
        R::ModelManifest(format!("x{}", "é".repeat(300))),
        R::ModelManifest(format!("{} memory", "a".repeat(260))),
        R::ModelLoadPoisoned,
        R::ModelChunkMismatch {
            tensor: text("blk.0.attn_q.weight"),
            leaf: 7,
        },
        R::ModelChunkMismatch {
            tensor: "ü".repeat(200),
            leaf: 7,
        },
        R::WeightTiers(text("the spill directory refused its file")),
        R::WeightTiers(text("the model does not fit the tiers")),
        R::DiskDirectory(text("the directory of this load was already set")),
        R::LoadDoesNotFit(text("the pool of 1024 seats")),
        R::PrefixesParked { bytes: 4096 },
        R::SnapshotsHeld { pages: 3 },
        R::EncodeSeatHeld { blocks: 2 },
        R::EncodeRoomShort(text("24 blocks asked, 3 free")),
        R::ImportRoomShort(text("bytes_short=4096")),
        R::ImportMissed(text("an image that does not fit and exceeds no memory")),
        R::ImportNeverFits(text(
            "image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0",
        )),
        R::ImportIntoHeldSeat(text("a seat that holds positions does not fit an image")),
        R::TransferTicket(text("transfer-unknown-ticket: ticket=7")),
        R::SeatImageNone("holds-store-blocks"),
        R::PoolRoomShort(text("pool_room_short: bytes_short=1024")),
        R::PoolFault(text("recut_jobs: 1 copy jobs are still pending")),
        R::RecordsShort {
            bytes: 83_886_080,
            need: "state",
        },
        R::DrafterSeatsHeld,
        R::DrafterSplitStaysWithItsGroup,
        R::DrafterImageGivenBack,
        R::EncodeRefused(text("an input past what one pass holds")),
        R::EncodeRefused(text("a selection of width 3 the head cannot answer")),
        R::TransferPending(text("seat 3 is held by a transfer")),
        R::VerifyPending { slot: 5 },
        R::StatePagesDry(text("every page is held")),
        R::StateSlotsHeld,
        R::SeatIdsFull,
        R::SeatInUse(text("slot 5 still holds 3 blocks")),
        R::VerifyRoomHeld(text("another seat's verify holds the room")),
        R::VerifyUndrafted { seat: 3 },
        R::VerifyRowsShort {
            runs: 6,
            bytes: 4096,
        },
        R::CacheRefused(text("a write into frozen block 56 of region 0")),
        R::CacheRefused(text(
            "the pool has no free block: 2 wanted, 0 free; its memory",
        )),
        R::VerifyRefused(text(
            "a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head \
             encoding is Q4",
        )),
        R::VerifyRefused(text("a commit with nothing to commit")),
        R::DraftPassFailed(text("the drafter's pass did not run")),
        R::PrefillRowsPartial(text("a chunk failed after a group ran")),
        R::PromptPartial(text("after 1 passes of the prompt were written: x")),
        R::SpanRefused(text("no span")),
        R::SpannedModelFenced(text("rank 1 broke")),
        R::PrecisionRefused(text("a second plan")),
        R::PrecisionRefused(text("the key encoding 77 is not computed")),
        R::SpeechRefused(text("a window of another shape than the model's")),
        R::SpeechInputRefused(text("piper voice: 4294967296 does not fit a kernel word")),
        R::SpeechInputRefused(text(
            "image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds",
        )),
        R::SpeechSeatHeld(text("a seat that holds a cross region")),
        R::StepInFlight("a plain step is in flight"),
        R::ChainedRoundBusy(text("card 1: a seat that cannot chain")),
        R::ChainedPicksAbsent,
    ]
}

/// The engine errors every classifier of this backend reads.
/// **The engine errors whose rows are Linux's alone**: a raw OS number names another error on
/// another OS (12 is `ERROR_INVALID_ACCESS` on Windows) and its sentence is the OS's own, so a row
/// asked of one ([`OS_ROWS`] in its label) or carrying an OS sentence ("(os error N)") is compared
/// on Linux only, and left out of both the table answered and the golden elsewhere. Every other
/// row (the kinds, the variants, the words) is every OS's.
const OS_ROWS: [&str; 5] = ["enomem", "eio", "einval", "ebusy", "eagain"];

/// Whether a line is one of the Linux-only OS-error rows.
fn is_os_row(line: &str) -> bool {
    line.contains("(os error ")
        || line
            .split('\t')
            .next()
            .is_some_and(|label| label.split(':').any(|part| OS_ROWS.contains(&part)))
}

fn engine_errors() -> Vec<(&'static str, io::Error)> {
    use crate::kernels::schedule::{
        ImportRoomShort, PoolNeverHolds, PoolRoomShort, PromptPassesWritten,
    };
    use crate::kernels::whisper::AmdWhisperRefusal;
    use tenta_cache::CapacityRefusal;
    let room = || {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            PoolRoomShort {
                detail: "pool_room_short: seat 3's step needs 4 blocks bytes_short=1024".to_owned(),
            },
        )
    };
    let mut errors = vec![("other", io::Error::other("a queue fault"))];
    // an undrafted seat's verify run of more than one token waits by name (the shared `SeatPool::store_promise_drafts`)
    errors.push((
        "verify-undrafted",
        io::Error::new(
            io::ErrorKind::WouldBlock,
            crate::kernels::schedule::VerifyUndrafted { seat: 3 },
        ),
    ));
    errors.extend([
        ("enomem", io::Error::from_raw_os_error(12)),
        ("eio", io::Error::from_raw_os_error(5)),
        ("einval", io::Error::from_raw_os_error(22)),
        ("ebusy", io::Error::from_raw_os_error(16)),
        ("eagain", io::Error::from_raw_os_error(11)),
    ]);
    errors.extend([
        (
            "kind-oom",
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                "state pages: every page is held",
            ),
        ),
        (
            "kind-invalid-input",
            io::Error::new(io::ErrorKind::InvalidInput, "a width no kernel serves"),
        ),
        (
            "kind-invalid-data",
            io::Error::new(io::ErrorKind::InvalidData, "an offset off the plan"),
        ),
        (
            "kind-unsupported",
            io::Error::new(
                io::ErrorKind::Unsupported,
                "a road the engine has no part for",
            ),
        ),
        (
            "kind-would-block",
            io::Error::new(
                io::ErrorKind::WouldBlock,
                "another seat's verify holds the room",
            ),
        ),
        (
            "kind-resource-busy",
            io::Error::new(io::ErrorKind::ResourceBusy, "a seat is busy"),
        ),
        (
            "staged-leaf",
            io::Error::other(tenta_spill::StagedLeafMismatch {
                tensor: "blk.1.ffn_up.weight".to_owned(),
                leaf: 3,
            }),
        ),
        (
            "tier",
            io::Error::new(
                io::ErrorKind::InvalidInput,
                tenta_placement::TierRefusal("the tiers hold 3 bytes too few".to_owned()),
            ),
        ),
        (
            "streaming",
            io::Error::other(tenta_spill::StreamingRefused(
                "the stream refused its range".to_owned(),
            )),
        ),
        (
            "capacity-frozen",
            io::Error::other(CapacityRefusal::FrozenBlock {
                region: 0,
                block: 56,
            }),
        ),
        (
            "capacity-exhausted",
            io::Error::other(CapacityRefusal::PoolExhausted { wanted: 2, free: 0 }),
        ),
        (
            "capacity-holds",
            io::Error::other(CapacityRefusal::RegionHoldsBlocks { region: 1, held: 3 }),
        ),
        (
            "import-room",
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                ImportRoomShort {
                    detail: "import_room_short bytes_short=8192".to_owned(),
                },
            ),
        ),
        ("pool-room", room()),
        (
            "seat-image-held",
            crate::kernels::schedule::seat_image::SeatImageRefusal::error(
                true,
                "seat 3 takes an image only empty, with no verify waiting".to_owned(),
            ),
        ),
        (
            "seat-image-none",
            crate::kernels::schedule::seat_image::SeatImageRefusal::error(
                false,
                "seat 3 takes no image of 0 positions on this model".to_owned(),
            ),
        ),
        (
            "pool-never",
            io::Error::new(
                io::ErrorKind::InvalidInput,
                PoolNeverHolds {
                    detail: "a claim of 9 blocks past the pool's 8".to_owned(),
                },
            ),
        ),
        (
            "carried-busy",
            io::Error::other(AmdPluginRefusal::PoolRoomShort("bytes_short=7".to_owned())),
        ),
        (
            "carried-lost",
            io::Error::other(AmdPluginRefusal::SpannedModelFenced(
                "rank 1 broke".to_owned(),
            )),
        ),
        (
            "written-busy",
            io::Error::other(PromptPassesWritten {
                passes: 1,
                cause: room(),
            }),
        ),
        (
            "written-lost",
            io::Error::other(PromptPassesWritten {
                passes: 2,
                cause: io::Error::from_raw_os_error(5),
            }),
        ),
        (
            "written-invalid",
            io::Error::other(PromptPassesWritten {
                passes: 3,
                cause: io::Error::other(CapacityRefusal::PoolExhausted { wanted: 2, free: 0 }),
            }),
        ),
        (
            "whisper-busy",
            AmdWhisperRefusal::Busy("a seat that holds a cross region").into_io(),
        ),
        (
            "whisper-invalid",
            AmdWhisperRefusal::Invalid("a window of another shape than the model's").into_io(),
        ),
        (
            "whisper-unsupported",
            AmdWhisperRefusal::Unsupported("a Whisper model has no span".to_owned()).into_io(),
        ),
        (
            "whisper-device",
            AmdWhisperRefusal::Device(io::Error::other("a queue fault")).into_io(),
        ),
    ]);
    errors
}

/// The graph errors `record_of_graph` reads.
fn graph_errors() -> Vec<CardGraphError> {
    use tenta_schedule::graph::GraphRefusal as G;
    vec![
        CardGraphError::Invalid("content hash"),
        CardGraphError::Unsupported("profile version"),
        CardGraphError::Unsupported("a Cast between these types"),
        CardGraphError::Unsupported("the graph class can never hold this load"),
        CardGraphError::Unsupported("a graph past the dispatches one batch carries"),
        CardGraphError::Busy("the card's free memory is held"),
        CardGraphError::Busy("a run holds the load"),
        CardGraphError::Busy("the queue waited past its deadline"),
        CardGraphError::Denied,
        CardGraphError::AlreadyReleased,
        CardGraphError::Admission(G::WeightEncoding { weight: 3 }),
        CardGraphError::Admission(G::DtypeNotRealized { node: 2 }),
        CardGraphError::Admission(G::DtypeMismatch { node: 2 }),
        CardGraphError::Admission(G::NodeArity { node: 4 }),
        CardGraphError::Leaf(tenta_execution_artifact::LeafRefusal::LeafMismatch),
        CardGraphError::Backend(AmdPluginRefusal::Device(
            "Cannot allocate memory (os error 12)".to_owned(),
        )),
        CardGraphError::Backend(AmdPluginRefusal::StaleGeneration {
            expected: 1,
            observed: 2,
        }),
        CardGraphError::Device("the card did not complete the run".to_owned()),
        CardGraphError::Device("a width the graph program does not serve".to_owned()),
        CardGraphError::QueueHeld(1),
    ]
}

fn status_name(status: Status) -> String {
    status
        .name()
        .map_or_else(|_| format!("{}", status.0), str::to_owned)
}

fn record_line(record: Option<Reason>) -> String {
    match record {
        None => "-\t-".to_owned(),
        Some(record) => {
            assert!(record.admit().is_ok(), "{record:?}");
            format!(
                "{}\t{:?}",
                Reason::code_name(record.code).unwrap_or("?"),
                record.text().unwrap_or("<not text>")
            )
        }
    }
}

fn refusal_line(label: &str, refusal: &AmdPluginRefusal) -> String {
    format!(
        "{label}\t{}\t{}\t{:?}",
        status_name(refusal.status()),
        record_line(record_of(refusal)),
        refusal.to_string()
    )
}

/// Every line of the table, in a fixed order.
fn golden_lines() -> Vec<String> {
    let mut lines = Vec::new();
    for refusal in every_variant() {
        lines.push(refusal_line(
            &format!("variant:{}", label(&refusal)),
            &refusal,
        ));
    }
    for (name, error) in engine_errors() {
        lines.push(refusal_line(
            &format!("device_refusal:{name}"),
            &device_refusal(&error),
        ));
        lines.push(refusal_line(
            &format!("load_refusal:{name}"),
            &load_refusal(&error),
        ));
        lines.push(refusal_line(
            &format!("verify_refusal:{name}"),
            &verify_refusal(&error),
        ));
        lines.push(refusal_line(
            &format!("prefix_bytes_refusal:{name}"),
            &prefix_bytes_refusal(&error),
        ));
        lines.push(refusal_line(
            &format!("allocation_refusal:{name}"),
            &allocation_refusal(&error, 100, 28),
        ));
        lines.push(format!(
            "refused_before_moving:{name}\t{}",
            refused_before_moving(&error)
        ));
    }
    for refusal in every_variant() {
        for ran in [false, true] {
            lines.push(refusal_line(
                &format!("prefill_rows_failure:{}:{ran}", label(&refusal)),
                &prefill_rows_failure(ran, refusal.clone()),
            ));
        }
    }
    for error in graph_errors() {
        lines.push(format!(
            "graph:{error:?}\t{}\t{}",
            status_name(error.status()),
            record_line(record_of_graph(&error))
        ));
    }
    for (fallback, text) in [
        (Reason::OTHER, "the key encoding 77 is not computed"),
        (Reason::UNSUPPORTED_ENCODING, "role 9 is not computed"),
        (
            Reason::OTHER,
            "a tensor group of 3 cards has no memory for it",
        ),
        (Reason::UNSUPPORTED_FORMAT, "role 2 of width 3"),
    ] {
        lines.push(format!(
            "record_of_text:{fallback}\t{}",
            record_line(Some(record_of_text(fallback, &text)))
        ));
    }
    for (name, error) in synthesis_errors() {
        let refusal = super::voice::synthesis_refusal(&error);
        lines.push(refusal_line(
            &format!("synthesis_refusal:{name}:{}", label(&refusal)),
            &refusal,
        ));
    }
    for (name, refusal) in vision_word_refusals() {
        let refusal = super::resident::vision_word_refusal(refusal);
        lines.push(refusal_line(
            &format!("vision_word_refusal:{name}:{}", label(&refusal)),
            &refusal,
        ));
    }
    for (name, take) in [
        (
            "record-dry",
            crate::kernels::schedule::StatePageTake::RecordDry { bytes: 83_886_080 },
        ),
        ("no-slot", crate::kernels::schedule::StatePageTake::NoSlot),
    ] {
        let short = super::resident::SeatShort::of_state_pages(take);
        let record = short.acquire_record();
        lines.push(format!(
            "acquire_record:{name}\t{}\t{}",
            short.exhausted,
            refusal_line(label(&record), &record)
        ));
    }
    lines.push(format!(
        "acquire_record:seat-ids\t{}\t{}",
        tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
        refusal_line("SeatIdsFull", &AmdPluginRefusal::SeatIdsFull)
    ));
    for reason in [
        "holds-store-blocks",
        "no-state-page",
        "verify-pending",
        "rows-not-plain",
        "blocks-short",
        "no-positions",
        "member",
        "cards-past-limit",
        "cards-differ",
        "range",
        "past-max-image-bytes",
    ] {
        lines.push(refusal_line(
            &format!("seat_image_none:{reason}"),
            &AmdPluginRefusal::SeatImageNone(reason),
        ));
    }
    for (name, refusal) in import_misses() {
        lines.push(refusal_line(
            &format!("import_miss:{name}:{}", label(&refusal)),
            &refusal,
        ));
    }
    for (name, short) in seat_image_shorts() {
        let short = super::seat_images::ImageShort::of(short);
        let enqueue = short.clone().enqueue_refusal();
        lines.push(format!(
            "seat_image_short:{name}\t{}\t{}\t{}",
            short.exhausted,
            refusal_line(label(&short.record), &short.record),
            refusal_line(&format!("enqueue:{}", label(&enqueue)), &enqueue)
        ));
    }
    lines
}

/// **Every import road's miss as its raise site builds it** ([`super::import_miss`]): groups 30 and 44
/// (an image of no layout for its positions, a header, a length, an engine that takes none, a card that
/// refused, the card's room and its spill landing), group 28 (a handle, a tower seat), group 43 (a range,
/// a header), group 44's pools and a move's copies, and a seat that is not empty.
fn import_misses() -> Vec<(&'static str, AmdPluginRefusal)> {
    use super::import_miss as miss;
    vec![
        ("no-layout", miss::no_layout(2_000)),
        ("header", miss::header(2_048)),
        ("length", miss::length(4_096, Some(8_192), 2_048)),
        ("length-none", miss::length(4_096, None, 2_048)),
        ("no-sharing", miss::no_sharing()),
        (
            "card-refused",
            miss::card_refused(
                "the import's queue or pages",
                &io::Error::from(io::ErrorKind::OutOfMemory),
            ),
        ),
        ("card-room", miss::card_room(14_080, 1 << 30)),
        (
            "spill-landing",
            AmdPluginRefusal::ImportRoomShort(
                tenta_pool_runtime::PoolRefusal::Landing {
                    landing: 9_728,
                    blocks: 14_080,
                    bytes_short: 1 << 29,
                }
                .to_string(),
            ),
        ),
        ("handle", miss::handle(7, 2_048)),
        ("tower-rows", miss::tower_rows(3)),
        (
            "seat-range",
            miss::seat_range(tenta_pool_runtime::transfer::SeatImageRange::NotWhole { start: 16 }),
        ),
        ("seat-header", miss::seat_header(2_051)),
        (
            "pools-short",
            miss::pools_short(
                tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_BLOCKS,
                1 << 26,
            ),
        ),
        ("never-fits", miss::never_fits(&never_fits())),
        (
            "never-fits-cut",
            miss::never_fits(&crate::kernels::schedule::ImportFit {
                budget: None,
                fixed: 0,
                ..never_fits()
            }),
        ),
        ("copies-failed", miss::copies_failed(19)),
        ("not-landed", miss::not_landed(19)),
        (
            "seat-held",
            miss::seat_held("an image is imported into a seat that holds positions"),
        ),
        ("unknown-ticket", miss::unknown_ticket(7)),
        (
            "window-out-of-order",
            miss::window_out_of_order(9, 3, 67_108_864, Some((8, Some(33_554_432)))),
        ),
    ]
}

/// **An image a 27B card can never hold** (one of 14,080 blocks under a 4 GiB budget, 80 MiB of it
/// the seat's state record, with a store of 1,000 slots and a keep tail of 129 blocks).
fn never_fits() -> crate::kernels::schedule::ImportFit {
    crate::kernels::schedule::ImportFit {
        image_blocks: 14_080,
        card_blocks: 8_000,
        store_blocks: 1_000,
        keep_blocks: 129,
        budget: Some(4 << 30),
        fixed: 83_886_080,
        block_bytes: 524_288,
    }
}

/// **A seat image's take a pool could not give** (groups 43 and 44, [`super::seat_images::ImageShort`]):
/// blocks the card's account cannot back, a state record the one byte budget could not back, a state
/// pool with no free slot.
fn seat_image_shorts() -> Vec<(
    &'static str,
    crate::kernels::schedule::seat_image::SeatImageShort,
)> {
    use crate::kernels::schedule::StatePageTake;
    use crate::kernels::schedule::seat_image::SeatImageShort;
    vec![
        (
            "blocks",
            SeatImageShort::Blocks {
                bytes_short: 1 << 26,
            },
        ),
        (
            "record-dry",
            SeatImageShort::StatePages(StatePageTake::RecordDry { bytes: 83_886_080 }),
        ),
        ("no-slot", SeatImageShort::StatePages(StatePageTake::NoSlot)),
    ]
}

/// **A voice's errors as its raise sites build them** ([`super::voice::synthesis_refusal`]): the
/// request's value no kernel word holds (`KernelWordPast`, what `piper::word` raises), two of the
/// engine's program-building refusals (`admit_dispatch`'s grid width, `block`'s argument block), a
/// plain invalid input, and a driver's `EINVAL` (Linux only).
fn synthesis_errors() -> Vec<(&'static str, io::Error)> {
    use crate::emitter::vits_program::VitsKernel;
    use crate::kernels::piper::{KernelWordPast, admit_dispatch, block};
    let args = vec![0_u8; usize::from(VitsKernel::Conv.kernarg_bytes())];
    vec![
        ("kernel-word", KernelWordPast::error(4_294_967_296)),
        (
            "grid-width",
            admit_dispatch(VitsKernel::Conv, u32::MAX, &args).expect_err("past the grid's width"),
        ),
        (
            "argument-block",
            block(VitsKernel::Conv, &[0; 64], &[]).expect_err("past the block's bytes"),
        ),
        (
            "invalid-input",
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "piper voice: a phoneme sequence this voice does not run",
            ),
        ),
        ("einval", io::Error::from_raw_os_error(22)),
    ]
}

/// **A vision tower word's refusals as `admit_window` raises them**: an image's rows past the
/// region, and a grid the tower does not take.
fn vision_word_refusals() -> Vec<(
    &'static str,
    crate::kernels::vision_model::VisionWordRefusal,
)> {
    use crate::kernels::vision_model::{ImageWindow, VisionSeat, WindowFrame, admit_window};
    use tenta_device::plugin::repr::FEATURE_WINDOW_FLAG_IMAGE_PATCHES;
    let window = |w: u16, h: u16| ImageWindow {
        flags: FEATURE_WINDOW_FLAG_IMAGE_PATCHES,
        cut_ms: 0,
        bins: 768,
        frames: u32::from(w) * u32::from(h),
        grid_width: w,
        grid_height: h,
    };
    let refused = |image: ImageWindow, rows: usize| {
        let seat = VisionSeat {
            rows,
            windows: Vec::new(),
            consumed: 0,
        };
        admit_window(
            &image,
            image.frames as usize * image.bins as usize,
            &WindowFrame::of_qwen(768, 4096),
            &seat,
        )
        .expect_err("refused")
    };
    vec![
        ("rows-past-region", refused(window(8, 6), 8181)),
        ("odd-grid", refused(window(7, 6), 0)),
        (
            "stopped",
            crate::kernels::vision_model::VisionWordRefusal::Stopped,
        ),
    ]
}

/// **Every refusal of this backend answers the status and the group 39 record it answered before
/// the refusal layer moved into `tenta-device`** (ADR-0069 step 1): every variant's status, code
/// and detail; every classifier road (`device_refusal`, `load_refusal`, `verify_refusal`,
/// `prefix_bytes_refusal`, `allocation_refusal`, `prefill_rows_failure`, `refused_before_moving`)
/// over every engine error kind; every graph error's status and record; the text records; the
/// voice's and the vision tower's raise sites and the acquire's record.
///
/// **Mutation.** Move one variant to another status arm, read one more word as a code, cut the
/// detail at another byte, or drop a downcast of `device_refusal`: a line differs.
#[test]
fn every_refusal_answers_its_golden_status_and_record() {
    // the Linux-only OS-error rows are compared on Linux alone, on both sides
    let kept = |line: &&str| cfg!(target_os = "linux") || !is_os_row(line);
    let golden: String = GOLDEN
        .lines()
        .filter(kept)
        .map(|line| format!("{line}\n"))
        .collect();
    let golden = golden.as_str();
    let answered: String = golden_lines()
        .iter()
        .map(String::as_str)
        .flat_map(str::lines)
        .filter(kept)
        .map(|line| format!("{line}\n"))
        .collect();
    if answered != golden {
        let wanted: Vec<&str> = golden.lines().collect();
        for (at, line) in answered.lines().enumerate() {
            if wanted.get(at) != Some(&line) {
                eprintln!(
                    "line {at}:\n  answered {line}\n  golden   {:?}",
                    wanted.get(at)
                );
            }
        }
        eprintln!("---- answered table ----\n{answered}---- end ----");
        panic!(
            "the refusal table moved: {} lines answered, {} golden",
            answered.lines().count(),
            wanted.len()
        );
    }
}

/// The table, captured at fa73c3683 before the move (`label`, status, code, detail). Moved
/// deliberately once since (2026-11-19, the CPU's follow-up: a worded code is read off the whole
/// sentence, not the 256 bytes the record keeps): the three rows of the `ModelManifest` whose
/// `memory` lies past byte 256 (`variant:ModelManifest` and its two `prefill_rows_failure` wraps)
/// read `memory` where they read `other`; no status and no kept detail moved. Rows added since
/// (2026-11-19, every existing row unchanged): the `RecordsShort` variant and its two wraps; the
/// raise sites' rows (`synthesis_refusal:`, `vision_word_refusal:`, labelled by the variant they
/// raise, so a site reverted to another variant fails even where the code is the same) and the
/// acquire's record (`acquire_record:`, the exhausted code and the record or `-`). Rows added on
/// 2026-11-19 by the import-miss records (every existing row unchanged, 495 -> 532): the
/// `ImportMissed` and `ImportIntoHeldSeat` variants and their four `prefill_rows_failure` wraps; the
/// engine errors `seat-image-held` and `seat-image-none` (a seat image the seat cannot take) through
/// every classifier; every import road's miss as its raise site builds it (`import_miss:`); and a seat
/// image's pool short with group 44's refusal of it (`seat_image_short:`). Rows added on 2026-11-20 by
/// the split drafter's detach that keeps its ranks in the target (every existing row unchanged, 532 ->
/// 538): the `DrafterSplitStaysWithItsGroup` and `DrafterImageGivenBack` variants and their four
/// `prefill_rows_failure` wraps. Rows added on 2026-11-20 by the import that never fits (every existing
/// row unchanged, 538 -> 543): the `ImportNeverFits` variant and its two `prefill_rows_failure` wraps,
/// and its raise site under a budget and under a pool cut at its size (`import_miss:never-fits`,
/// `import_miss:never-fits-cut`). Rows added on 2026-11-20 by the group 43 query's own record and
/// the exhausted acquire's own record (543 -> 564): the `SeatImageNone` variant and its two
/// `prefill_rows_failure` wraps, every reason a zero query names (`seat_image_none:`), the
/// `StateSlotsHeld` and `SeatIdsFull` variants and their four wraps, and the id range's record
/// (`acquire_record:seat-ids`); one existing row moved deliberately, `acquire_record:no-slot`, which
/// reads the `StateSlotsHeld` record (code `other`) where it read `-` (the coordinator's contract: no
/// exhausted acquire leaves none). The implicit acquire answers the same record, `BUSY`. Rows added
/// on 2026-11-20 by group 44's ticket records (every existing row unchanged, 564 -> 569): the
/// `TransferTicket` variant and its two `prefill_rows_failure` wraps (captured from the running
/// test), and its two raise sites, an unknown ticket (`import_miss:unknown-ticket`) and an import
/// window collected before its chain's first (`import_miss:window-out-of-order`).
const GOLDEN: &str = r##"variant:NotAcceptingWork	draining	-	-	"backend is draining and takes no work of this kind"
variant:MalformedStruct	version-mismatch	-	-	"ModelShapeRepr crossed with a size or version this build does not define"
variant:MissingIdentity	denied	-	-	"the security envelope carried no context and no tenant"
variant:NothingToCancel	invalid	-	-	"the event names work that finished inside the call that started it"
variant:SubmissionIdentity	denied	-	-	"the submission's identity is not one this device runs: its struct size is not this build's"
variant:SubmissionIdentity	denied	-	-	"the submission's identity is not one this device runs: it names no submission intent"
variant:SubmissionIdentity	denied	-	-	"the submission's identity is not one this device runs: another security context"
variant:SubmissionIdentity	denied	-	-	"the submission's identity is not one this device runs: another tenant"
variant:CrossContext	denied	-	-	"security context 4 asked for a device this process holds for 3"
variant:StaleGeneration	stale-generation	-	-	"handle of generation 2 is fenced; 1 is live"
variant:UnknownHandle	invalid	-	-	"no such backend handle in this incarnation"
variant:UnknownHandle	invalid	-	-	"no such device handle in this incarnation"
variant:UnknownHandle	invalid	-	-	"no such allocation handle in this incarnation"
variant:UnknownHandle	invalid	-	-	"no such queue handle in this incarnation"
variant:UnknownHandle	invalid	-	-	"no such event handle in this incarnation"
variant:UnknownHandle	invalid	-	-	"no such executable handle in this incarnation"
variant:StillHeld	busy	-	-	"a allocation is still outstanding"
variant:LifecycleOutOfOrder	invalid	-	-	"the lifecycle cannot move there from here"
variant:WrongPhysicalDevice	invalid	-	-	"physical device 5 was asked for; this process runs work on 6"
variant:BeyondDeclaredLimit	invalid	memory	"9 bytes asked for, 8 declared"	"9 bytes asked for, 8 declared"
variant:RangeOutsideAllocation	invalid	-	-	"range 1..+2 does not lie inside 3 bytes"
variant:UnknownRequestKind	invalid	-	-	"residency does not define the code 7"
variant:ArtifactHashMismatch	invalid	other	"the artifact digest or schema does not match the content address"	"the artifact digest or schema does not match the content address"
variant:BindCarriesExactRequirement	invalid	-	-	"a bind may not carry an exact requirement"
variant:ExecutableNotBound	invalid	-	-	"the executable has not been bound to a constraint"
variant:ExecuteWithoutPreconditions	invalid	-	-	"an execute requires exact preconditions and publication contracts"
variant:ExecutionAlreadyObserved	busy	-	-	"submission intent 11 is at or below one whose completion was already waited on, so it would run a second time"
variant:Device	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
variant:Device	device-lost	memory	"device refused: Cannot allocate memory (os error 12)"	"device refused: Cannot allocate memory (os error 12)"
variant:OpenedIdentityUnavailable	invalid	-	-	"no opened identity to report: no native context is retained for this process"
variant:OpenedIdentityUnavailable	invalid	-	-	"no opened identity to report: the retained PCI domain is wider than the version 1 report encodes"
variant:PlacementUnanswered	invalid	unsupported-encoding	"no placement figure: no reader of this backend reads the encoding pair 7/9"	"no placement figure: no reader of this backend reads the encoding pair 7/9"
variant:PlacementUnanswered	invalid	other	"no placement figure: a prefill chunk it does not cut"	"no placement figure: a prefill chunk it does not cut"
variant:OpenedIdentityInconsistent	device-lost	-	-	"the retained context is inconsistent: the retained context has gpu_id 2, and the handle was opened on 1"
variant:OpenedIdentityInconsistent	device-lost	-	-	"the retained context is inconsistent: the retained render node does not belong to its BDF"
variant:OpenedIdentityInconsistent	device-lost	-	-	"the retained context is inconsistent: the retained BDF is not a canonical PCI address"
variant:OpenedIdentityInconsistent	device-lost	-	-	"the retained context is inconsistent: the topology reports domain 1 and location 2, which is not the retained BDF"
variant:MalformedStepPayload	invalid	-	-	"the step payload's magic is not the framing this ABI names"
variant:PositionOutsideWindow	invalid	-	-	"a step of 4 tokens at position 10 reaches past the 12-position window this model was cut for"
variant:StepRefused	invalid	-	-	"the step was refused: a Gemma 4 run starting past what its seat holds"
variant:NoResidentModel	invalid	-	-	"no model to run this step on: two models"
variant:RecurrentSeatCannotRewind	invalid	-	-	"seat 2 of a recurrent model holds 9 positions and cannot be truncated                  to 3: its recurrent state folds the positions above it; truncate to zero or                  to 9"
variant:ModelOnAnotherCard	invalid	other	"the load names card 1 and the retained context opened card 2 (0000:03:00.0)"	"the load names card 1 and the retained context opened card 2 (0000:03:00.0)"
variant:EventPageOnAnotherCard	invalid	other	"this process's KFD event page is on card 0 and could not be mapped into card 1, where the model would run"	"this process's KFD event page is on card 0 and could not be mapped into card 1, where the model would run"
variant:ModelManifest	invalid	unsupported-width	"the model manifest: the AMD backend runs no hybrid of these widths yet"	"the model manifest: the AMD backend runs no hybrid of these widths yet"
variant:ModelManifest	invalid	head-width	"the model manifest: a head width of 96 is not served"	"the model manifest: a head width of 96 is not served"
variant:ModelManifest	invalid	head-width	"the model manifest: a head dimension of 96"	"the model manifest: a head dimension of 96"
variant:ModelManifest	invalid	head-width	"the model manifest: head_dim 96"	"the model manifest: head_dim 96"
variant:ModelManifest	invalid	unsupported-encoding	"the model manifest: the tensor is encoded as Q2"	"the model manifest: the tensor is encoded as Q2"
variant:ModelManifest	invalid	unsupported-format	"the model manifest: a quantization this backend does not read"	"the model manifest: a quantization this backend does not read"
variant:ModelManifest	invalid	unsupported-format	"the model manifest: a weight format this backend does not read"	"the model manifest: a weight format this backend does not read"
variant:ModelManifest	invalid	memory	"the model manifest: the plan's budget is spent"	"the model manifest: the plan's budget is spent"
variant:ModelManifest	invalid	memory	"the model manifest: the cut does not fit"	"the model manifest: the cut does not fit"
variant:ModelManifest	invalid	memory	"the model manifest: a pool that would EXCEED the card"	"the model manifest: a pool that would EXCEED the card"
variant:ModelManifest	invalid	other	"the model manifest: an RMS epsilon of NaN is not finite and positive"	"the model manifest: an RMS epsilon of NaN is not finite and positive"
variant:ModelManifest	invalid	other	"the model manifest: xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"	"the model manifest: xéééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
variant:ModelManifest	invalid	memory	"the model manifest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"the model manifest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
variant:ModelLoadPoisoned	invalid	-	-	"this load session was refused earlier and can only be aborted"
variant:ModelChunkMismatch	invalid	other	"weights leaf 7 of tensor blk.0.attn_q.weight does not match the manifest"	"weights leaf 7 of tensor blk.0.attn_q.weight does not match the manifest"
variant:ModelChunkMismatch	invalid	other	"weights leaf 7 of tensor üüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüü"	"weights leaf 7 of tensor üüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüü does not match the manifest"
variant:WeightTiers	invalid	memory	"weight tiers: the spill directory refused its file"	"weight tiers: the spill directory refused its file"
variant:WeightTiers	invalid	memory	"weight tiers: the model does not fit the tiers"	"weight tiers: the model does not fit the tiers"
variant:DiskDirectory	invalid	other	"the disk directory: the directory of this load was already set"	"the disk directory: the directory of this load was already set"
variant:LoadDoesNotFit	invalid	memory	"the load does not fit the card: the pool of 1024 seats"	"the load does not fit the card: the pool of 1024 seats"
variant:PrefixesParked	busy	-	-	"the prefix store holds 4096 parked bytes; its budget changes only while it is empty"
variant:SnapshotsHeld	busy	-	-	"the snapshot store holds 3 pages of live prefix handles; its budget changes only while it is empty"
variant:EncodeSeatHeld	busy	-	-	"the encode word's seat holds 2 blocks of positions; it runs on an empty seat only"
variant:EncodeRoomShort	busy	memory	"the encode word waits: 24 blocks asked, 3 free"	"the encode word waits: 24 blocks asked, 3 free"
variant:ImportRoomShort	busy	memory	"the import waits: bytes_short=4096"	"the import waits: bytes_short=4096"
variant:ImportMissed	invalid	other	"the import missed: an image that does not fit and exceeds no memory"	"the import missed: an image that does not fit and exceeds no memory"
variant:ImportNeverFits	invalid	other	"import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0"	"import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0"
variant:ImportIntoHeldSeat	invalid	other	"the import was refused: a seat that holds positions does not fit an image"	"the import was refused: a seat that holds positions does not fit an image"
variant:TransferTicket	invalid	other	"transfer-unknown-ticket: ticket=7"	"transfer-unknown-ticket: ticket=7"
variant:SeatImageNone	invalid	other	"seat-image-none: holds-store-blocks"	"seat-image-none: holds-store-blocks"
variant:PoolRoomShort	busy	memory	"the step waits: pool_room_short: bytes_short=1024"	"the step waits: pool_room_short: bytes_short=1024"
variant:PoolFault	invalid	other	"the pool manager's fault: recut_jobs: 1 copy jobs are still pending"	"the pool manager's fault: recut_jobs: 1 copy jobs are still pending"
variant:RecordsShort	busy	memory	"records-short bytes=83886080 need=state"	"records-short bytes=83886080 need=state"
variant:DrafterSeatsHeld	busy	-	-	"a drafter attaches while every seat of its target holds no positions"
variant:DrafterSplitStaysWithItsGroup	invalid	other	"drafter-split-stays-with-its-group: the drafter was split over the cards of the target it was detached from and is kept there; it attaches again to that target alone"	"drafter-split-stays-with-its-group: the drafter was split over the cards of the target it was detached from and is kept there; it attaches again to that target alone"
variant:DrafterImageGivenBack	invalid	other	"drafter-image-given-back: the drafter's image was given back with the target that held it; release the drafter and load it again to attach it"	"drafter-image-given-back: the drafter's image was given back with the target that held it; release the drafter and load it again to attach it"
variant:EncodeRefused	invalid	other	"the encode was refused before it ran: an input past what one pass holds"	"the encode was refused before it ran: an input past what one pass holds"
variant:EncodeRefused	invalid	unsupported-width	"the encode was refused before it ran: a selection of width 3 the head cannot answer"	"the encode was refused before it ran: a selection of width 3 the head cannot answer"
variant:TransferPending	busy	other	"a transfer in flight: seat 3 is held by a transfer"	"a transfer in flight: seat 3 is held by a transfer"
variant:VerifyPending	busy	-	-	"slot 5 has a verify waiting for its commit; only commit_verified or its release names it until then"
variant:StatePagesDry	busy	memory	"state pages: every page is held"	"state pages: every page is held"
variant:StateSlotsHeld	busy	other	"state-pages: every slot of the pool is held by an acquired seat"	"state-pages: every slot of the pool is held by an acquired seat"
variant:SeatIdsFull	busy	other	"seat-ids: every id of the range is acquired"	"seat-ids: every id of the range is acquired"
variant:SeatInUse	busy	-	-	"the seat is in use: slot 5 still holds 3 blocks"
variant:VerifyRoomHeld	busy	memory	"the verify word waits: another seat's verify holds the room"	"the verify word waits: another seat's verify holds the room"
variant:VerifyUndrafted	busy	other	"the verify word waits: seat 3 is promised undrafted and verifies no run"	"the verify word waits: seat 3 is promised undrafted and verifies no run"
variant:VerifyRowsShort	busy	memory	"records-short bytes=4096 need=shadow shadows_short=6"	"records-short bytes=4096 need=shadow shadows_short=6"
variant:CacheRefused	invalid	memory	"the block table refused: a write into frozen block 56 of region 0"	"the block table refused: a write into frozen block 56 of region 0"
variant:CacheRefused	invalid	memory	"the block table refused: the pool has no free block: 2 wanted, 0 free; its memory"	"the block table refused: the pool has no free block: 2 wanted, 0 free; its memory"
variant:VerifyRefused	invalid	unsupported-encoding	"the verify word refused: a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head encoding is Q4"	"the verify word refused: a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head encoding is Q4"
variant:VerifyRefused	invalid	other	"the verify word refused: a commit with nothing to commit"	"the verify word refused: a commit with nothing to commit"
variant:DraftPassFailed	invalid	other	"the drafter's pass failed and the drafter was given back: the drafter's pass did not run"	"the drafter's pass failed and the drafter was given back: the drafter's pass did not run"
variant:PrefillRowsPartial	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a chunk failed after a group ran"	"a batched prefill failed after it began to run and its seats are abandoned: a chunk failed after a group ran"
variant:PromptPartial	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: x"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: x"
variant:SpanRefused	invalid	other	"the device span refused: no span"	"the device span refused: no span"
variant:SpannedModelFenced	device-lost	other	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
variant:PrecisionRefused	invalid	other	"the precision plan refused: a second plan"	"the precision plan refused: a second plan"
variant:PrecisionRefused	invalid	unsupported-encoding	"the precision plan refused: the key encoding 77 is not computed"	"the precision plan refused: the key encoding 77 is not computed"
variant:SpeechRefused	invalid	other	"the speech word refused: a window of another shape than the model's"	"the speech word refused: a window of another shape than the model's"
variant:SpeechInputRefused	invalid	other	"the speech word refused: piper voice: 4294967296 does not fit a kernel word"	"the speech word refused: piper voice: 4294967296 does not fit a kernel word"
variant:SpeechInputRefused	invalid	other	"the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"	"the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"
variant:SpeechSeatHeld	busy	-	-	"the speech seat is held: a seat that holds a cross region"
variant:StepInFlight	busy	other	"a step is in flight: a plain step is in flight"	"a step is in flight: a plain step is in flight"
variant:ChainedRoundBusy	busy	other	"a chained greedy round cannot be queued now: card 1: a seat that cannot chain"	"a chained greedy round cannot be queued now: card 1: a seat that cannot chain"
variant:ChainedPicksAbsent	busy	other	"chained-picks-absent: this model's engine draws no chained sampled pick"	"chained-picks-absent: this model's engine draws no chained sampled pick"
device_refusal:other	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
load_refusal:other	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
verify_refusal:other	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
prefix_bytes_refusal:other	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
allocation_refusal:other	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
refused_before_moving:other	false
device_refusal:verify-undrafted	device-lost	other	"device refused: seat 3 is promised undrafted and verifies no run"	"device refused: seat 3 is promised undrafted and verifies no run"
load_refusal:verify-undrafted	device-lost	other	"device refused: seat 3 is promised undrafted and verifies no run"	"device refused: seat 3 is promised undrafted and verifies no run"
verify_refusal:verify-undrafted	busy	other	"the verify word waits: seat 3 is promised undrafted and verifies no run"	"the verify word waits: seat 3 is promised undrafted and verifies no run"
prefix_bytes_refusal:verify-undrafted	device-lost	other	"device refused: seat 3 is promised undrafted and verifies no run"	"device refused: seat 3 is promised undrafted and verifies no run"
allocation_refusal:verify-undrafted	device-lost	other	"device refused: seat 3 is promised undrafted and verifies no run"	"device refused: seat 3 is promised undrafted and verifies no run"
refused_before_moving:verify-undrafted	true
device_refusal:enomem	device-lost	memory	"device refused: Cannot allocate memory (os error 12)"	"device refused: Cannot allocate memory (os error 12)"
load_refusal:enomem	invalid	memory	"the load does not fit the card: Cannot allocate memory (os error 12)"	"the load does not fit the card: Cannot allocate memory (os error 12)"
verify_refusal:enomem	device-lost	memory	"device refused: Cannot allocate memory (os error 12)"	"device refused: Cannot allocate memory (os error 12)"
prefix_bytes_refusal:enomem	device-lost	memory	"device refused: Cannot allocate memory (os error 12)"	"device refused: Cannot allocate memory (os error 12)"
allocation_refusal:enomem	invalid	memory	"128 bytes asked for, 100 declared"	"128 bytes asked for, 100 declared"
refused_before_moving:enomem	false
device_refusal:eio	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
load_refusal:eio	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
verify_refusal:eio	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
prefix_bytes_refusal:eio	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
allocation_refusal:eio	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
refused_before_moving:eio	false
device_refusal:einval	device-lost	other	"device refused: Invalid argument (os error 22)"	"device refused: Invalid argument (os error 22)"
load_refusal:einval	device-lost	other	"device refused: Invalid argument (os error 22)"	"device refused: Invalid argument (os error 22)"
verify_refusal:einval	invalid	other	"the verify word refused: Invalid argument (os error 22)"	"the verify word refused: Invalid argument (os error 22)"
prefix_bytes_refusal:einval	device-lost	other	"device refused: Invalid argument (os error 22)"	"device refused: Invalid argument (os error 22)"
allocation_refusal:einval	device-lost	other	"device refused: Invalid argument (os error 22)"	"device refused: Invalid argument (os error 22)"
refused_before_moving:einval	false
device_refusal:ebusy	device-lost	other	"device refused: Device or resource busy (os error 16)"	"device refused: Device or resource busy (os error 16)"
load_refusal:ebusy	device-lost	other	"device refused: Device or resource busy (os error 16)"	"device refused: Device or resource busy (os error 16)"
verify_refusal:ebusy	device-lost	other	"device refused: Device or resource busy (os error 16)"	"device refused: Device or resource busy (os error 16)"
prefix_bytes_refusal:ebusy	device-lost	other	"device refused: Device or resource busy (os error 16)"	"device refused: Device or resource busy (os error 16)"
allocation_refusal:ebusy	device-lost	other	"device refused: Device or resource busy (os error 16)"	"device refused: Device or resource busy (os error 16)"
refused_before_moving:ebusy	false
device_refusal:eagain	device-lost	other	"device refused: Resource temporarily unavailable (os error 11)"	"device refused: Resource temporarily unavailable (os error 11)"
load_refusal:eagain	device-lost	other	"device refused: Resource temporarily unavailable (os error 11)"	"device refused: Resource temporarily unavailable (os error 11)"
verify_refusal:eagain	busy	memory	"the verify word waits: Resource temporarily unavailable (os error 11)"	"the verify word waits: Resource temporarily unavailable (os error 11)"
prefix_bytes_refusal:eagain	device-lost	other	"device refused: Resource temporarily unavailable (os error 11)"	"device refused: Resource temporarily unavailable (os error 11)"
allocation_refusal:eagain	device-lost	other	"device refused: Resource temporarily unavailable (os error 11)"	"device refused: Resource temporarily unavailable (os error 11)"
refused_before_moving:eagain	false
device_refusal:kind-oom	device-lost	other	"device refused: state pages: every page is held"	"device refused: state pages: every page is held"
load_refusal:kind-oom	invalid	memory	"the load does not fit the card: state pages: every page is held"	"the load does not fit the card: state pages: every page is held"
verify_refusal:kind-oom	device-lost	other	"device refused: state pages: every page is held"	"device refused: state pages: every page is held"
prefix_bytes_refusal:kind-oom	device-lost	other	"device refused: state pages: every page is held"	"device refused: state pages: every page is held"
allocation_refusal:kind-oom	invalid	memory	"128 bytes asked for, 100 declared"	"128 bytes asked for, 100 declared"
refused_before_moving:kind-oom	false
device_refusal:kind-invalid-input	device-lost	unsupported-width	"device refused: a width no kernel serves"	"device refused: a width no kernel serves"
load_refusal:kind-invalid-input	invalid	unsupported-width	"the model manifest: the engine refused this load: a width no kernel serves"	"the model manifest: the engine refused this load: a width no kernel serves"
verify_refusal:kind-invalid-input	invalid	unsupported-width	"the verify word refused: a width no kernel serves"	"the verify word refused: a width no kernel serves"
prefix_bytes_refusal:kind-invalid-input	invalid	-	-	"the step payload's prefix bytes the engine refuses: not the size a prefix of these positions is is not the framing this ABI names"
allocation_refusal:kind-invalid-input	device-lost	unsupported-width	"device refused: a width no kernel serves"	"device refused: a width no kernel serves"
refused_before_moving:kind-invalid-input	true
device_refusal:kind-invalid-data	device-lost	other	"device refused: an offset off the plan"	"device refused: an offset off the plan"
load_refusal:kind-invalid-data	invalid	other	"the model manifest: the engine refused this load: an offset off the plan"	"the model manifest: the engine refused this load: an offset off the plan"
verify_refusal:kind-invalid-data	device-lost	other	"device refused: an offset off the plan"	"device refused: an offset off the plan"
prefix_bytes_refusal:kind-invalid-data	invalid	-	-	"the step payload's prefix bytes the engine refuses: not the size a prefix of these positions is is not the framing this ABI names"
allocation_refusal:kind-invalid-data	device-lost	other	"device refused: an offset off the plan"	"device refused: an offset off the plan"
refused_before_moving:kind-invalid-data	true
device_refusal:kind-unsupported	device-lost	other	"device refused: a road the engine has no part for"	"device refused: a road the engine has no part for"
load_refusal:kind-unsupported	invalid	other	"the model manifest: the engine refused this load: a road the engine has no part for"	"the model manifest: the engine refused this load: a road the engine has no part for"
verify_refusal:kind-unsupported	invalid	other	"the verify word refused: a road the engine has no part for"	"the verify word refused: a road the engine has no part for"
prefix_bytes_refusal:kind-unsupported	invalid	-	-	"the step payload's prefix bytes the engine refuses: not the size a prefix of these positions is is not the framing this ABI names"
allocation_refusal:kind-unsupported	device-lost	other	"device refused: a road the engine has no part for"	"device refused: a road the engine has no part for"
refused_before_moving:kind-unsupported	true
device_refusal:kind-would-block	device-lost	other	"device refused: another seat's verify holds the room"	"device refused: another seat's verify holds the room"
load_refusal:kind-would-block	device-lost	other	"device refused: another seat's verify holds the room"	"device refused: another seat's verify holds the room"
verify_refusal:kind-would-block	busy	memory	"the verify word waits: another seat's verify holds the room"	"the verify word waits: another seat's verify holds the room"
prefix_bytes_refusal:kind-would-block	device-lost	other	"device refused: another seat's verify holds the room"	"device refused: another seat's verify holds the room"
allocation_refusal:kind-would-block	device-lost	other	"device refused: another seat's verify holds the room"	"device refused: another seat's verify holds the room"
refused_before_moving:kind-would-block	true
device_refusal:kind-resource-busy	device-lost	other	"device refused: a seat is busy"	"device refused: a seat is busy"
load_refusal:kind-resource-busy	device-lost	other	"device refused: a seat is busy"	"device refused: a seat is busy"
verify_refusal:kind-resource-busy	device-lost	other	"device refused: a seat is busy"	"device refused: a seat is busy"
prefix_bytes_refusal:kind-resource-busy	device-lost	other	"device refused: a seat is busy"	"device refused: a seat is busy"
allocation_refusal:kind-resource-busy	device-lost	other	"device refused: a seat is busy"	"device refused: a seat is busy"
refused_before_moving:kind-resource-busy	true
device_refusal:staged-leaf	invalid	other	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"
load_refusal:staged-leaf	invalid	other	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"
verify_refusal:staged-leaf	invalid	other	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"
prefix_bytes_refusal:staged-leaf	invalid	other	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"
allocation_refusal:staged-leaf	invalid	other	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"	"weights leaf 3 of tensor blk.1.ffn_up.weight does not match the manifest"
refused_before_moving:staged-leaf	false
device_refusal:tier	invalid	memory	"weight tiers: the tiers hold 3 bytes too few"	"weight tiers: the tiers hold 3 bytes too few"
load_refusal:tier	invalid	memory	"weight tiers: the tiers hold 3 bytes too few"	"weight tiers: the tiers hold 3 bytes too few"
verify_refusal:tier	invalid	other	"the verify word refused: the tiers hold 3 bytes too few"	"the verify word refused: the tiers hold 3 bytes too few"
prefix_bytes_refusal:tier	invalid	memory	"weight tiers: the tiers hold 3 bytes too few"	"weight tiers: the tiers hold 3 bytes too few"
allocation_refusal:tier	invalid	memory	"weight tiers: the tiers hold 3 bytes too few"	"weight tiers: the tiers hold 3 bytes too few"
refused_before_moving:tier	true
device_refusal:streaming	invalid	memory	"weight tiers: the stream refused its range"	"weight tiers: the stream refused its range"
load_refusal:streaming	invalid	memory	"weight tiers: the stream refused its range"	"weight tiers: the stream refused its range"
verify_refusal:streaming	invalid	memory	"weight tiers: the stream refused its range"	"weight tiers: the stream refused its range"
prefix_bytes_refusal:streaming	invalid	memory	"weight tiers: the stream refused its range"	"weight tiers: the stream refused its range"
allocation_refusal:streaming	invalid	memory	"weight tiers: the stream refused its range"	"weight tiers: the stream refused its range"
refused_before_moving:streaming	false
device_refusal:capacity-frozen	invalid	memory	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"
load_refusal:capacity-frozen	invalid	memory	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"
verify_refusal:capacity-frozen	invalid	memory	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"
prefix_bytes_refusal:capacity-frozen	invalid	memory	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"
allocation_refusal:capacity-frozen	invalid	memory	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"	"the block table refused: block 56 of region 0 is shared and frozen; it can be released whole and never written"
refused_before_moving:capacity-frozen	false
device_refusal:capacity-exhausted	invalid	memory	"the block table refused: the block pool has 0 free blocks and this claim needs 2"	"the block table refused: the block pool has 0 free blocks and this claim needs 2"
load_refusal:capacity-exhausted	invalid	memory	"the block table refused: the block pool has 0 free blocks and this claim needs 2"	"the block table refused: the block pool has 0 free blocks and this claim needs 2"
verify_refusal:capacity-exhausted	invalid	memory	"the block table refused: the block pool has 0 free blocks and this claim needs 2"	"the block table refused: the block pool has 0 free blocks and this claim needs 2"
prefix_bytes_refusal:capacity-exhausted	invalid	memory	"the block table refused: the block pool has 0 free blocks and this claim needs 2"	"the block table refused: the block pool has 0 free blocks and this claim needs 2"
allocation_refusal:capacity-exhausted	invalid	memory	"the block table refused: the block pool has 0 free blocks and this claim needs 2"	"the block table refused: the block pool has 0 free blocks and this claim needs 2"
refused_before_moving:capacity-exhausted	false
device_refusal:capacity-holds	invalid	memory	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"
load_refusal:capacity-holds	invalid	memory	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"
verify_refusal:capacity-holds	invalid	memory	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"
prefix_bytes_refusal:capacity-holds	invalid	memory	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"
allocation_refusal:capacity-holds	invalid	memory	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"	"the block table refused: region 1 holds 3 blocks; a prefix is attached to an empty region only"
refused_before_moving:capacity-holds	false
device_refusal:import-room	busy	memory	"the import waits: import_room_short bytes_short=8192"	"the import waits: import_room_short bytes_short=8192"
load_refusal:import-room	busy	memory	"the import waits: import_room_short bytes_short=8192"	"the import waits: import_room_short bytes_short=8192"
verify_refusal:import-room	busy	memory	"the import waits: import_room_short bytes_short=8192"	"the import waits: import_room_short bytes_short=8192"
prefix_bytes_refusal:import-room	busy	memory	"the import waits: import_room_short bytes_short=8192"	"the import waits: import_room_short bytes_short=8192"
allocation_refusal:import-room	invalid	memory	"128 bytes asked for, 100 declared"	"128 bytes asked for, 100 declared"
refused_before_moving:import-room	false
device_refusal:pool-room	busy	memory	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
load_refusal:pool-room	busy	memory	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
verify_refusal:pool-room	busy	memory	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
prefix_bytes_refusal:pool-room	busy	memory	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"the step waits: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
allocation_refusal:pool-room	invalid	memory	"128 bytes asked for, 100 declared"	"128 bytes asked for, 100 declared"
refused_before_moving:pool-room	false
device_refusal:seat-image-held	invalid	other	"the import was refused: seat 3 takes an image only empty, with no verify waiting"	"the import was refused: seat 3 takes an image only empty, with no verify waiting"
load_refusal:seat-image-held	invalid	other	"the import was refused: seat 3 takes an image only empty, with no verify waiting"	"the import was refused: seat 3 takes an image only empty, with no verify waiting"
verify_refusal:seat-image-held	invalid	other	"the verify word refused: seat 3 takes an image only empty, with no verify waiting"	"the verify word refused: seat 3 takes an image only empty, with no verify waiting"
prefix_bytes_refusal:seat-image-held	invalid	other	"the import was refused: seat 3 takes an image only empty, with no verify waiting"	"the import was refused: seat 3 takes an image only empty, with no verify waiting"
allocation_refusal:seat-image-held	invalid	other	"the import was refused: seat 3 takes an image only empty, with no verify waiting"	"the import was refused: seat 3 takes an image only empty, with no verify waiting"
refused_before_moving:seat-image-held	true
device_refusal:seat-image-none	invalid	other	"the import missed: seat 3 takes no image of 0 positions on this model"	"the import missed: seat 3 takes no image of 0 positions on this model"
load_refusal:seat-image-none	invalid	other	"the import missed: seat 3 takes no image of 0 positions on this model"	"the import missed: seat 3 takes no image of 0 positions on this model"
verify_refusal:seat-image-none	invalid	other	"the verify word refused: seat 3 takes no image of 0 positions on this model"	"the verify word refused: seat 3 takes no image of 0 positions on this model"
prefix_bytes_refusal:seat-image-none	invalid	other	"the import missed: seat 3 takes no image of 0 positions on this model"	"the import missed: seat 3 takes no image of 0 positions on this model"
allocation_refusal:seat-image-none	invalid	other	"the import missed: seat 3 takes no image of 0 positions on this model"	"the import missed: seat 3 takes no image of 0 positions on this model"
refused_before_moving:seat-image-none	true
device_refusal:pool-never	invalid	memory	"the block table refused: a claim of 9 blocks past the pool's 8"	"the block table refused: a claim of 9 blocks past the pool's 8"
load_refusal:pool-never	invalid	memory	"the block table refused: a claim of 9 blocks past the pool's 8"	"the block table refused: a claim of 9 blocks past the pool's 8"
verify_refusal:pool-never	invalid	other	"the verify word refused: a claim of 9 blocks past the pool's 8"	"the verify word refused: a claim of 9 blocks past the pool's 8"
prefix_bytes_refusal:pool-never	invalid	memory	"the block table refused: a claim of 9 blocks past the pool's 8"	"the block table refused: a claim of 9 blocks past the pool's 8"
allocation_refusal:pool-never	invalid	memory	"the block table refused: a claim of 9 blocks past the pool's 8"	"the block table refused: a claim of 9 blocks past the pool's 8"
refused_before_moving:pool-never	true
device_refusal:carried-busy	busy	memory	"the step waits: bytes_short=7"	"the step waits: bytes_short=7"
load_refusal:carried-busy	busy	memory	"the step waits: bytes_short=7"	"the step waits: bytes_short=7"
verify_refusal:carried-busy	busy	memory	"the step waits: bytes_short=7"	"the step waits: bytes_short=7"
prefix_bytes_refusal:carried-busy	busy	memory	"the step waits: bytes_short=7"	"the step waits: bytes_short=7"
allocation_refusal:carried-busy	busy	memory	"the step waits: bytes_short=7"	"the step waits: bytes_short=7"
refused_before_moving:carried-busy	false
device_refusal:carried-lost	device-lost	other	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
load_refusal:carried-lost	device-lost	other	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
verify_refusal:carried-lost	device-lost	other	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
prefix_bytes_refusal:carried-lost	device-lost	other	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
allocation_refusal:carried-lost	device-lost	other	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
refused_before_moving:carried-lost	false
device_refusal:written-busy	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
load_refusal:written-busy	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
verify_refusal:written-busy	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
prefix_bytes_refusal:written-busy	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
allocation_refusal:written-busy	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: pool_room_short: seat 3's step needs 4 blocks bytes_short=1024"
refused_before_moving:written-busy	false
device_refusal:written-lost	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
load_refusal:written-lost	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
verify_refusal:written-lost	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
prefix_bytes_refusal:written-lost	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
allocation_refusal:written-lost	device-lost	other	"device refused: Input/output error (os error 5)"	"device refused: Input/output error (os error 5)"
refused_before_moving:written-lost	false
device_refusal:written-invalid	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"
load_refusal:written-invalid	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"
verify_refusal:written-invalid	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"
prefix_bytes_refusal:written-invalid	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"
allocation_refusal:written-invalid	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"	"a prompt failed after a pass of it was written and its seat is abandoned: after 3 passes of the prompt were written: the block pool has 0 free blocks and this claim needs 2"
refused_before_moving:written-invalid	false
device_refusal:whisper-busy	busy	-	-	"the speech seat is held: a seat that holds a cross region"
load_refusal:whisper-busy	busy	-	-	"the speech seat is held: a seat that holds a cross region"
verify_refusal:whisper-busy	invalid	other	"the verify word refused: a seat that holds a cross region"	"the verify word refused: a seat that holds a cross region"
prefix_bytes_refusal:whisper-busy	busy	-	-	"the speech seat is held: a seat that holds a cross region"
allocation_refusal:whisper-busy	busy	-	-	"the speech seat is held: a seat that holds a cross region"
refused_before_moving:whisper-busy	true
device_refusal:whisper-invalid	invalid	other	"the speech word refused: a window of another shape than the model's"	"the speech word refused: a window of another shape than the model's"
load_refusal:whisper-invalid	invalid	other	"the speech word refused: a window of another shape than the model's"	"the speech word refused: a window of another shape than the model's"
verify_refusal:whisper-invalid	invalid	other	"the verify word refused: a window of another shape than the model's"	"the verify word refused: a window of another shape than the model's"
prefix_bytes_refusal:whisper-invalid	invalid	other	"the speech word refused: a window of another shape than the model's"	"the speech word refused: a window of another shape than the model's"
allocation_refusal:whisper-invalid	invalid	other	"the speech word refused: a window of another shape than the model's"	"the speech word refused: a window of another shape than the model's"
refused_before_moving:whisper-invalid	true
device_refusal:whisper-unsupported	invalid	other	"the speech word refused: a Whisper model has no span"	"the speech word refused: a Whisper model has no span"
load_refusal:whisper-unsupported	invalid	other	"the speech word refused: a Whisper model has no span"	"the speech word refused: a Whisper model has no span"
verify_refusal:whisper-unsupported	invalid	other	"the verify word refused: a Whisper model has no span"	"the verify word refused: a Whisper model has no span"
prefix_bytes_refusal:whisper-unsupported	invalid	other	"the speech word refused: a Whisper model has no span"	"the speech word refused: a Whisper model has no span"
allocation_refusal:whisper-unsupported	invalid	other	"the speech word refused: a Whisper model has no span"	"the speech word refused: a Whisper model has no span"
refused_before_moving:whisper-unsupported	true
device_refusal:whisper-device	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
load_refusal:whisper-device	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
verify_refusal:whisper-device	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
prefix_bytes_refusal:whisper-device	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
allocation_refusal:whisper-device	device-lost	other	"device refused: a queue fault"	"device refused: a queue fault"
refused_before_moving:whisper-device	false
prefill_rows_failure:NotAcceptingWork:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: backend is draining and takes no work of this kind"	"a batched prefill failed after it began to run and its seats are abandoned: backend is draining and takes no work of this kind"
prefill_rows_failure:NotAcceptingWork:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: backend is draining and takes no work of this kind"	"a batched prefill failed after it began to run and its seats are abandoned: backend is draining and takes no work of this kind"
prefill_rows_failure:MalformedStruct:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: ModelShapeRepr crossed with a size or version this build does not define"	"a batched prefill failed after it began to run and its seats are abandoned: ModelShapeRepr crossed with a size or version this build does not define"
prefill_rows_failure:MalformedStruct:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: ModelShapeRepr crossed with a size or version this build does not define"	"a batched prefill failed after it began to run and its seats are abandoned: ModelShapeRepr crossed with a size or version this build does not define"
prefill_rows_failure:MissingIdentity:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the security envelope carried no context and no tenant"	"a batched prefill failed after it began to run and its seats are abandoned: the security envelope carried no context and no tenant"
prefill_rows_failure:MissingIdentity:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the security envelope carried no context and no tenant"	"a batched prefill failed after it began to run and its seats are abandoned: the security envelope carried no context and no tenant"
prefill_rows_failure:NothingToCancel:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the event names work that finished inside the call that started it"	"a batched prefill failed after it began to run and its seats are abandoned: the event names work that finished inside the call that started it"
prefill_rows_failure:NothingToCancel:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the event names work that finished inside the call that started it"	"a batched prefill failed after it began to run and its seats are abandoned: the event names work that finished inside the call that started it"
prefill_rows_failure:SubmissionIdentity:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: its struct size is not this build's"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: its struct size is not this build's"
prefill_rows_failure:SubmissionIdentity:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: its struct size is not this build's"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: its struct size is not this build's"
prefill_rows_failure:SubmissionIdentity:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: it names no submission intent"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: it names no submission intent"
prefill_rows_failure:SubmissionIdentity:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: it names no submission intent"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: it names no submission intent"
prefill_rows_failure:SubmissionIdentity:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another security context"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another security context"
prefill_rows_failure:SubmissionIdentity:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another security context"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another security context"
prefill_rows_failure:SubmissionIdentity:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another tenant"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another tenant"
prefill_rows_failure:SubmissionIdentity:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another tenant"	"a batched prefill failed after it began to run and its seats are abandoned: the submission's identity is not one this device runs: another tenant"
prefill_rows_failure:CrossContext:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: security context 4 asked for a device this process holds for 3"	"a batched prefill failed after it began to run and its seats are abandoned: security context 4 asked for a device this process holds for 3"
prefill_rows_failure:CrossContext:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: security context 4 asked for a device this process holds for 3"	"a batched prefill failed after it began to run and its seats are abandoned: security context 4 asked for a device this process holds for 3"
prefill_rows_failure:StaleGeneration:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: handle of generation 2 is fenced; 1 is live"	"a batched prefill failed after it began to run and its seats are abandoned: handle of generation 2 is fenced; 1 is live"
prefill_rows_failure:StaleGeneration:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: handle of generation 2 is fenced; 1 is live"	"a batched prefill failed after it began to run and its seats are abandoned: handle of generation 2 is fenced; 1 is live"
prefill_rows_failure:UnknownHandle:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such backend handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such backend handle in this incarnation"
prefill_rows_failure:UnknownHandle:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such backend handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such backend handle in this incarnation"
prefill_rows_failure:UnknownHandle:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such device handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such device handle in this incarnation"
prefill_rows_failure:UnknownHandle:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such device handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such device handle in this incarnation"
prefill_rows_failure:UnknownHandle:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such allocation handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such allocation handle in this incarnation"
prefill_rows_failure:UnknownHandle:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such allocation handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such allocation handle in this incarnation"
prefill_rows_failure:UnknownHandle:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such queue handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such queue handle in this incarnation"
prefill_rows_failure:UnknownHandle:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such queue handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such queue handle in this incarnation"
prefill_rows_failure:UnknownHandle:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such event handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such event handle in this incarnation"
prefill_rows_failure:UnknownHandle:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such event handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such event handle in this incarnation"
prefill_rows_failure:UnknownHandle:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such executable handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such executable handle in this incarnation"
prefill_rows_failure:UnknownHandle:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no such executable handle in this incarnation"	"a batched prefill failed after it began to run and its seats are abandoned: no such executable handle in this incarnation"
prefill_rows_failure:StillHeld:false	busy	-	-	"a allocation is still outstanding"
prefill_rows_failure:StillHeld:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a allocation is still outstanding"	"a batched prefill failed after it began to run and its seats are abandoned: a allocation is still outstanding"
prefill_rows_failure:LifecycleOutOfOrder:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the lifecycle cannot move there from here"	"a batched prefill failed after it began to run and its seats are abandoned: the lifecycle cannot move there from here"
prefill_rows_failure:LifecycleOutOfOrder:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the lifecycle cannot move there from here"	"a batched prefill failed after it began to run and its seats are abandoned: the lifecycle cannot move there from here"
prefill_rows_failure:WrongPhysicalDevice:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: physical device 5 was asked for; this process runs work on 6"	"a batched prefill failed after it began to run and its seats are abandoned: physical device 5 was asked for; this process runs work on 6"
prefill_rows_failure:WrongPhysicalDevice:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: physical device 5 was asked for; this process runs work on 6"	"a batched prefill failed after it began to run and its seats are abandoned: physical device 5 was asked for; this process runs work on 6"
prefill_rows_failure:BeyondDeclaredLimit:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: 9 bytes asked for, 8 declared"	"a batched prefill failed after it began to run and its seats are abandoned: 9 bytes asked for, 8 declared"
prefill_rows_failure:BeyondDeclaredLimit:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: 9 bytes asked for, 8 declared"	"a batched prefill failed after it began to run and its seats are abandoned: 9 bytes asked for, 8 declared"
prefill_rows_failure:RangeOutsideAllocation:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: range 1..+2 does not lie inside 3 bytes"	"a batched prefill failed after it began to run and its seats are abandoned: range 1..+2 does not lie inside 3 bytes"
prefill_rows_failure:RangeOutsideAllocation:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: range 1..+2 does not lie inside 3 bytes"	"a batched prefill failed after it began to run and its seats are abandoned: range 1..+2 does not lie inside 3 bytes"
prefill_rows_failure:UnknownRequestKind:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: residency does not define the code 7"	"a batched prefill failed after it began to run and its seats are abandoned: residency does not define the code 7"
prefill_rows_failure:UnknownRequestKind:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: residency does not define the code 7"	"a batched prefill failed after it began to run and its seats are abandoned: residency does not define the code 7"
prefill_rows_failure:ArtifactHashMismatch:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the artifact digest or schema does not match the content address"	"a batched prefill failed after it began to run and its seats are abandoned: the artifact digest or schema does not match the content address"
prefill_rows_failure:ArtifactHashMismatch:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the artifact digest or schema does not match the content address"	"a batched prefill failed after it began to run and its seats are abandoned: the artifact digest or schema does not match the content address"
prefill_rows_failure:BindCarriesExactRequirement:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a bind may not carry an exact requirement"	"a batched prefill failed after it began to run and its seats are abandoned: a bind may not carry an exact requirement"
prefill_rows_failure:BindCarriesExactRequirement:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a bind may not carry an exact requirement"	"a batched prefill failed after it began to run and its seats are abandoned: a bind may not carry an exact requirement"
prefill_rows_failure:ExecutableNotBound:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the executable has not been bound to a constraint"	"a batched prefill failed after it began to run and its seats are abandoned: the executable has not been bound to a constraint"
prefill_rows_failure:ExecutableNotBound:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the executable has not been bound to a constraint"	"a batched prefill failed after it began to run and its seats are abandoned: the executable has not been bound to a constraint"
prefill_rows_failure:ExecuteWithoutPreconditions:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: an execute requires exact preconditions and publication contracts"	"a batched prefill failed after it began to run and its seats are abandoned: an execute requires exact preconditions and publication contracts"
prefill_rows_failure:ExecuteWithoutPreconditions:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: an execute requires exact preconditions and publication contracts"	"a batched prefill failed after it began to run and its seats are abandoned: an execute requires exact preconditions and publication contracts"
prefill_rows_failure:ExecutionAlreadyObserved:false	busy	-	-	"submission intent 11 is at or below one whose completion was already waited on, so it would run a second time"
prefill_rows_failure:ExecutionAlreadyObserved:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: submission intent 11 is at or below one whose completion was already waited on, so it would run a second time"	"a batched prefill failed after it began to run and its seats are abandoned: submission intent 11 is at or below one whose completion was already waited on, so it would run a second time"
prefill_rows_failure:Device:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: device refused: a queue fault"	"a batched prefill failed after it began to run and its seats are abandoned: device refused: a queue fault"
prefill_rows_failure:Device:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: device refused: a queue fault"	"a batched prefill failed after it began to run and its seats are abandoned: device refused: a queue fault"
prefill_rows_failure:Device:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: device refused: Cannot allocate memory (os error 12)"	"a batched prefill failed after it began to run and its seats are abandoned: device refused: Cannot allocate memory (os error 12)"
prefill_rows_failure:Device:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: device refused: Cannot allocate memory (os error 12)"	"a batched prefill failed after it began to run and its seats are abandoned: device refused: Cannot allocate memory (os error 12)"
prefill_rows_failure:OpenedIdentityUnavailable:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: no native context is retained for this process"	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: no native context is retained for this process"
prefill_rows_failure:OpenedIdentityUnavailable:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: no native context is retained for this process"	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: no native context is retained for this process"
prefill_rows_failure:OpenedIdentityUnavailable:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: the retained PCI domain is wider than the version 1 report encodes"	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: the retained PCI domain is wider than the version 1 report encodes"
prefill_rows_failure:OpenedIdentityUnavailable:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: the retained PCI domain is wider than the version 1 report encodes"	"a batched prefill failed after it began to run and its seats are abandoned: no opened identity to report: the retained PCI domain is wider than the version 1 report encodes"
prefill_rows_failure:PlacementUnanswered:false	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: no reader of this backend reads the encoding pair 7/9"	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: no reader of this backend reads the encoding pair 7/9"
prefill_rows_failure:PlacementUnanswered:true	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: no reader of this backend reads the encoding pair 7/9"	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: no reader of this backend reads the encoding pair 7/9"
prefill_rows_failure:PlacementUnanswered:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: a prefill chunk it does not cut"	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: a prefill chunk it does not cut"
prefill_rows_failure:PlacementUnanswered:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: a prefill chunk it does not cut"	"a batched prefill failed after it began to run and its seats are abandoned: no placement figure: a prefill chunk it does not cut"
prefill_rows_failure:OpenedIdentityInconsistent:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained context has gpu_id 2, and the handle was opened on 1"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained context has gpu_id 2, and the handle was opened on 1"
prefill_rows_failure:OpenedIdentityInconsistent:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained context has gpu_id 2, and the handle was opened on 1"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained context has gpu_id 2, and the handle was opened on 1"
prefill_rows_failure:OpenedIdentityInconsistent:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained render node does not belong to its BDF"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained render node does not belong to its BDF"
prefill_rows_failure:OpenedIdentityInconsistent:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained render node does not belong to its BDF"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained render node does not belong to its BDF"
prefill_rows_failure:OpenedIdentityInconsistent:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained BDF is not a canonical PCI address"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained BDF is not a canonical PCI address"
prefill_rows_failure:OpenedIdentityInconsistent:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained BDF is not a canonical PCI address"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the retained BDF is not a canonical PCI address"
prefill_rows_failure:OpenedIdentityInconsistent:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the topology reports domain 1 and location 2, which is not the retained BDF"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the topology reports domain 1 and location 2, which is not the retained BDF"
prefill_rows_failure:OpenedIdentityInconsistent:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the topology reports domain 1 and location 2, which is not the retained BDF"	"a batched prefill failed after it began to run and its seats are abandoned: the retained context is inconsistent: the topology reports domain 1 and location 2, which is not the retained BDF"
prefill_rows_failure:MalformedStepPayload:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the step payload's magic is not the framing this ABI names"	"a batched prefill failed after it began to run and its seats are abandoned: the step payload's magic is not the framing this ABI names"
prefill_rows_failure:MalformedStepPayload:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the step payload's magic is not the framing this ABI names"	"a batched prefill failed after it began to run and its seats are abandoned: the step payload's magic is not the framing this ABI names"
prefill_rows_failure:PositionOutsideWindow:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a step of 4 tokens at position 10 reaches past the 12-position window this model was cut for"	"a batched prefill failed after it began to run and its seats are abandoned: a step of 4 tokens at position 10 reaches past the 12-position window this model was cut for"
prefill_rows_failure:PositionOutsideWindow:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a step of 4 tokens at position 10 reaches past the 12-position window this model was cut for"	"a batched prefill failed after it began to run and its seats are abandoned: a step of 4 tokens at position 10 reaches past the 12-position window this model was cut for"
prefill_rows_failure:StepRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the step was refused: a Gemma 4 run starting past what its seat holds"	"a batched prefill failed after it began to run and its seats are abandoned: the step was refused: a Gemma 4 run starting past what its seat holds"
prefill_rows_failure:StepRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the step was refused: a Gemma 4 run starting past what its seat holds"	"a batched prefill failed after it began to run and its seats are abandoned: the step was refused: a Gemma 4 run starting past what its seat holds"
prefill_rows_failure:NoResidentModel:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no model to run this step on: two models"	"a batched prefill failed after it began to run and its seats are abandoned: no model to run this step on: two models"
prefill_rows_failure:NoResidentModel:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: no model to run this step on: two models"	"a batched prefill failed after it began to run and its seats are abandoned: no model to run this step on: two models"
prefill_rows_failure:RecurrentSeatCannotRewind:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: seat 2 of a recurrent model holds 9 positions and cannot be truncated                  to 3: its recurrent state folds the positions above it; truncate to zero or                  "	"a batched prefill failed after it began to run and its seats are abandoned: seat 2 of a recurrent model holds 9 positions and cannot be truncated                  to 3: its recurrent state folds the positions above it; truncate to zero or                  to 9"
prefill_rows_failure:RecurrentSeatCannotRewind:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: seat 2 of a recurrent model holds 9 positions and cannot be truncated                  to 3: its recurrent state folds the positions above it; truncate to zero or                  "	"a batched prefill failed after it began to run and its seats are abandoned: seat 2 of a recurrent model holds 9 positions and cannot be truncated                  to 3: its recurrent state folds the positions above it; truncate to zero or                  to 9"
prefill_rows_failure:ModelOnAnotherCard:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the load names card 1 and the retained context opened card 2 (0000:03:00.0)"	"a batched prefill failed after it began to run and its seats are abandoned: the load names card 1 and the retained context opened card 2 (0000:03:00.0)"
prefill_rows_failure:ModelOnAnotherCard:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the load names card 1 and the retained context opened card 2 (0000:03:00.0)"	"a batched prefill failed after it began to run and its seats are abandoned: the load names card 1 and the retained context opened card 2 (0000:03:00.0)"
prefill_rows_failure:EventPageOnAnotherCard:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: this process's KFD event page is on card 0 and could not be mapped into card 1, where the model would run"	"a batched prefill failed after it began to run and its seats are abandoned: this process's KFD event page is on card 0 and could not be mapped into card 1, where the model would run"
prefill_rows_failure:EventPageOnAnotherCard:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: this process's KFD event page is on card 0 and could not be mapped into card 1, where the model would run"	"a batched prefill failed after it began to run and its seats are abandoned: this process's KFD event page is on card 0 and could not be mapped into card 1, where the model would run"
prefill_rows_failure:ModelManifest:false	partial	unsupported-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the AMD backend runs no hybrid of these widths yet"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the AMD backend runs no hybrid of these widths yet"
prefill_rows_failure:ModelManifest:true	partial	unsupported-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the AMD backend runs no hybrid of these widths yet"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the AMD backend runs no hybrid of these widths yet"
prefill_rows_failure:ModelManifest:false	partial	head-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head width of 96 is not served"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head width of 96 is not served"
prefill_rows_failure:ModelManifest:true	partial	head-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head width of 96 is not served"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head width of 96 is not served"
prefill_rows_failure:ModelManifest:false	partial	head-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head dimension of 96"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head dimension of 96"
prefill_rows_failure:ModelManifest:true	partial	head-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head dimension of 96"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a head dimension of 96"
prefill_rows_failure:ModelManifest:false	partial	head-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: head_dim 96"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: head_dim 96"
prefill_rows_failure:ModelManifest:true	partial	head-width	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: head_dim 96"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: head_dim 96"
prefill_rows_failure:ModelManifest:false	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the tensor is encoded as Q2"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the tensor is encoded as Q2"
prefill_rows_failure:ModelManifest:true	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the tensor is encoded as Q2"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the tensor is encoded as Q2"
prefill_rows_failure:ModelManifest:false	partial	unsupported-format	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a quantization this backend does not read"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a quantization this backend does not read"
prefill_rows_failure:ModelManifest:true	partial	unsupported-format	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a quantization this backend does not read"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a quantization this backend does not read"
prefill_rows_failure:ModelManifest:false	partial	unsupported-format	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a weight format this backend does not read"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a weight format this backend does not read"
prefill_rows_failure:ModelManifest:true	partial	unsupported-format	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a weight format this backend does not read"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a weight format this backend does not read"
prefill_rows_failure:ModelManifest:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the plan's budget is spent"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the plan's budget is spent"
prefill_rows_failure:ModelManifest:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the plan's budget is spent"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the plan's budget is spent"
prefill_rows_failure:ModelManifest:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the cut does not fit"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the cut does not fit"
prefill_rows_failure:ModelManifest:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the cut does not fit"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: the cut does not fit"
prefill_rows_failure:ModelManifest:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a pool that would EXCEED the card"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a pool that would EXCEED the card"
prefill_rows_failure:ModelManifest:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a pool that would EXCEED the card"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: a pool that would EXCEED the card"
prefill_rows_failure:ModelManifest:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: an RMS epsilon of NaN is not finite and positive"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: an RMS epsilon of NaN is not finite and positive"
prefill_rows_failure:ModelManifest:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: an RMS epsilon of NaN is not finite and positive"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: an RMS epsilon of NaN is not finite and positive"
prefill_rows_failure:ModelManifest:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: xéééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
prefill_rows_failure:ModelManifest:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: xéééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
prefill_rows_failure:ModelManifest:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
prefill_rows_failure:ModelManifest:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"a batched prefill failed after it began to run and its seats are abandoned: the model manifest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
prefill_rows_failure:ModelLoadPoisoned:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: this load session was refused earlier and can only be aborted"	"a batched prefill failed after it began to run and its seats are abandoned: this load session was refused earlier and can only be aborted"
prefill_rows_failure:ModelLoadPoisoned:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: this load session was refused earlier and can only be aborted"	"a batched prefill failed after it began to run and its seats are abandoned: this load session was refused earlier and can only be aborted"
prefill_rows_failure:ModelChunkMismatch:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor blk.0.attn_q.weight does not match the manifest"	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor blk.0.attn_q.weight does not match the manifest"
prefill_rows_failure:ModelChunkMismatch:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor blk.0.attn_q.weight does not match the manifest"	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor blk.0.attn_q.weight does not match the manifest"
prefill_rows_failure:ModelChunkMismatch:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor üüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüü"	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor üüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüü does not match the manifest"
prefill_rows_failure:ModelChunkMismatch:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor üüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüü"	"a batched prefill failed after it began to run and its seats are abandoned: weights leaf 7 of tensor üüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüüü does not match the manifest"
prefill_rows_failure:WeightTiers:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the spill directory refused its file"	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the spill directory refused its file"
prefill_rows_failure:WeightTiers:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the spill directory refused its file"	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the spill directory refused its file"
prefill_rows_failure:WeightTiers:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the model does not fit the tiers"	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the model does not fit the tiers"
prefill_rows_failure:WeightTiers:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the model does not fit the tiers"	"a batched prefill failed after it began to run and its seats are abandoned: weight tiers: the model does not fit the tiers"
prefill_rows_failure:DiskDirectory:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the disk directory: the directory of this load was already set"	"a batched prefill failed after it began to run and its seats are abandoned: the disk directory: the directory of this load was already set"
prefill_rows_failure:DiskDirectory:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the disk directory: the directory of this load was already set"	"a batched prefill failed after it began to run and its seats are abandoned: the disk directory: the directory of this load was already set"
prefill_rows_failure:LoadDoesNotFit:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the load does not fit the card: the pool of 1024 seats"	"a batched prefill failed after it began to run and its seats are abandoned: the load does not fit the card: the pool of 1024 seats"
prefill_rows_failure:LoadDoesNotFit:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the load does not fit the card: the pool of 1024 seats"	"a batched prefill failed after it began to run and its seats are abandoned: the load does not fit the card: the pool of 1024 seats"
prefill_rows_failure:PrefixesParked:false	busy	-	-	"the prefix store holds 4096 parked bytes; its budget changes only while it is empty"
prefill_rows_failure:PrefixesParked:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the prefix store holds 4096 parked bytes; its budget changes only while it is empty"	"a batched prefill failed after it began to run and its seats are abandoned: the prefix store holds 4096 parked bytes; its budget changes only while it is empty"
prefill_rows_failure:SnapshotsHeld:false	busy	-	-	"the snapshot store holds 3 pages of live prefix handles; its budget changes only while it is empty"
prefill_rows_failure:SnapshotsHeld:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the snapshot store holds 3 pages of live prefix handles; its budget changes only while it is empty"	"a batched prefill failed after it began to run and its seats are abandoned: the snapshot store holds 3 pages of live prefix handles; its budget changes only while it is empty"
prefill_rows_failure:EncodeSeatHeld:false	busy	-	-	"the encode word's seat holds 2 blocks of positions; it runs on an empty seat only"
prefill_rows_failure:EncodeSeatHeld:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the encode word's seat holds 2 blocks of positions; it runs on an empty seat only"	"a batched prefill failed after it began to run and its seats are abandoned: the encode word's seat holds 2 blocks of positions; it runs on an empty seat only"
prefill_rows_failure:EncodeRoomShort:false	busy	memory	"the encode word waits: 24 blocks asked, 3 free"	"the encode word waits: 24 blocks asked, 3 free"
prefill_rows_failure:EncodeRoomShort:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the encode word waits: 24 blocks asked, 3 free"	"a batched prefill failed after it began to run and its seats are abandoned: the encode word waits: 24 blocks asked, 3 free"
prefill_rows_failure:ImportRoomShort:false	busy	memory	"the import waits: bytes_short=4096"	"the import waits: bytes_short=4096"
prefill_rows_failure:ImportRoomShort:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the import waits: bytes_short=4096"	"a batched prefill failed after it began to run and its seats are abandoned: the import waits: bytes_short=4096"
prefill_rows_failure:ImportMissed:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the import missed: an image that does not fit and exceeds no memory"	"a batched prefill failed after it began to run and its seats are abandoned: the import missed: an image that does not fit and exceeds no memory"
prefill_rows_failure:ImportMissed:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the import missed: an image that does not fit and exceeds no memory"	"a batched prefill failed after it began to run and its seats are abandoned: the import missed: an image that does not fit and exceeds no memory"
prefill_rows_failure:ImportNeverFits:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0"	"a batched prefill failed after it began to run and its seats are abandoned: import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0"
prefill_rows_failure:ImportNeverFits:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0"	"a batched prefill failed after it began to run and its seats are abandoned: import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=0"
prefill_rows_failure:ImportIntoHeldSeat:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the import was refused: a seat that holds positions does not fit an image"	"a batched prefill failed after it began to run and its seats are abandoned: the import was refused: a seat that holds positions does not fit an image"
prefill_rows_failure:ImportIntoHeldSeat:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the import was refused: a seat that holds positions does not fit an image"	"a batched prefill failed after it began to run and its seats are abandoned: the import was refused: a seat that holds positions does not fit an image"
prefill_rows_failure:TransferTicket:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: transfer-unknown-ticket: ticket=7"	"a batched prefill failed after it began to run and its seats are abandoned: transfer-unknown-ticket: ticket=7"
prefill_rows_failure:TransferTicket:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: transfer-unknown-ticket: ticket=7"	"a batched prefill failed after it began to run and its seats are abandoned: transfer-unknown-ticket: ticket=7"
prefill_rows_failure:SeatImageNone:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: seat-image-none: holds-store-blocks"	"a batched prefill failed after it began to run and its seats are abandoned: seat-image-none: holds-store-blocks"
prefill_rows_failure:SeatImageNone:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: seat-image-none: holds-store-blocks"	"a batched prefill failed after it began to run and its seats are abandoned: seat-image-none: holds-store-blocks"
prefill_rows_failure:PoolRoomShort:false	busy	memory	"the step waits: pool_room_short: bytes_short=1024"	"the step waits: pool_room_short: bytes_short=1024"
prefill_rows_failure:PoolRoomShort:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the step waits: pool_room_short: bytes_short=1024"	"a batched prefill failed after it began to run and its seats are abandoned: the step waits: pool_room_short: bytes_short=1024"
prefill_rows_failure:PoolFault:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the pool manager's fault: recut_jobs: 1 copy jobs are still pending"	"a batched prefill failed after it began to run and its seats are abandoned: the pool manager's fault: recut_jobs: 1 copy jobs are still pending"
prefill_rows_failure:PoolFault:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the pool manager's fault: recut_jobs: 1 copy jobs are still pending"	"a batched prefill failed after it began to run and its seats are abandoned: the pool manager's fault: recut_jobs: 1 copy jobs are still pending"
prefill_rows_failure:RecordsShort:false	busy	memory	"records-short bytes=83886080 need=state"	"records-short bytes=83886080 need=state"
prefill_rows_failure:RecordsShort:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: records-short bytes=83886080 need=state"	"a batched prefill failed after it began to run and its seats are abandoned: records-short bytes=83886080 need=state"
prefill_rows_failure:DrafterSeatsHeld:false	busy	-	-	"a drafter attaches while every seat of its target holds no positions"
prefill_rows_failure:DrafterSeatsHeld:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a drafter attaches while every seat of its target holds no positions"	"a batched prefill failed after it began to run and its seats are abandoned: a drafter attaches while every seat of its target holds no positions"
prefill_rows_failure:DrafterSplitStaysWithItsGroup:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: drafter-split-stays-with-its-group: the drafter was split over the cards of the target it was detached from and is kept there; it attaches again to that target alone"	"a batched prefill failed after it began to run and its seats are abandoned: drafter-split-stays-with-its-group: the drafter was split over the cards of the target it was detached from and is kept there; it attaches again to that target alone"
prefill_rows_failure:DrafterSplitStaysWithItsGroup:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: drafter-split-stays-with-its-group: the drafter was split over the cards of the target it was detached from and is kept there; it attaches again to that target alone"	"a batched prefill failed after it began to run and its seats are abandoned: drafter-split-stays-with-its-group: the drafter was split over the cards of the target it was detached from and is kept there; it attaches again to that target alone"
prefill_rows_failure:DrafterImageGivenBack:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: drafter-image-given-back: the drafter's image was given back with the target that held it; release the drafter and load it again to attach it"	"a batched prefill failed after it began to run and its seats are abandoned: drafter-image-given-back: the drafter's image was given back with the target that held it; release the drafter and load it again to attach it"
prefill_rows_failure:DrafterImageGivenBack:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: drafter-image-given-back: the drafter's image was given back with the target that held it; release the drafter and load it again to attach it"	"a batched prefill failed after it began to run and its seats are abandoned: drafter-image-given-back: the drafter's image was given back with the target that held it; release the drafter and load it again to attach it"
prefill_rows_failure:EncodeRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: an input past what one pass holds"	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: an input past what one pass holds"
prefill_rows_failure:EncodeRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: an input past what one pass holds"	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: an input past what one pass holds"
prefill_rows_failure:EncodeRefused:false	partial	unsupported-width	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: a selection of width 3 the head cannot answer"	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: a selection of width 3 the head cannot answer"
prefill_rows_failure:EncodeRefused:true	partial	unsupported-width	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: a selection of width 3 the head cannot answer"	"a batched prefill failed after it began to run and its seats are abandoned: the encode was refused before it ran: a selection of width 3 the head cannot answer"
prefill_rows_failure:TransferPending:false	busy	other	"a transfer in flight: seat 3 is held by a transfer"	"a transfer in flight: seat 3 is held by a transfer"
prefill_rows_failure:TransferPending:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a transfer in flight: seat 3 is held by a transfer"	"a batched prefill failed after it began to run and its seats are abandoned: a transfer in flight: seat 3 is held by a transfer"
prefill_rows_failure:VerifyPending:false	busy	-	-	"slot 5 has a verify waiting for its commit; only commit_verified or its release names it until then"
prefill_rows_failure:VerifyPending:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: slot 5 has a verify waiting for its commit; only commit_verified or its release names it until then"	"a batched prefill failed after it began to run and its seats are abandoned: slot 5 has a verify waiting for its commit; only commit_verified or its release names it until then"
prefill_rows_failure:StatePagesDry:false	busy	memory	"state pages: every page is held"	"state pages: every page is held"
prefill_rows_failure:StatePagesDry:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: state pages: every page is held"	"a batched prefill failed after it began to run and its seats are abandoned: state pages: every page is held"
prefill_rows_failure:StateSlotsHeld:false	busy	other	"state-pages: every slot of the pool is held by an acquired seat"	"state-pages: every slot of the pool is held by an acquired seat"
prefill_rows_failure:StateSlotsHeld:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: state-pages: every slot of the pool is held by an acquired seat"	"a batched prefill failed after it began to run and its seats are abandoned: state-pages: every slot of the pool is held by an acquired seat"
prefill_rows_failure:SeatIdsFull:false	busy	other	"seat-ids: every id of the range is acquired"	"seat-ids: every id of the range is acquired"
prefill_rows_failure:SeatIdsFull:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: seat-ids: every id of the range is acquired"	"a batched prefill failed after it began to run and its seats are abandoned: seat-ids: every id of the range is acquired"
prefill_rows_failure:SeatInUse:false	busy	-	-	"the seat is in use: slot 5 still holds 3 blocks"
prefill_rows_failure:SeatInUse:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the seat is in use: slot 5 still holds 3 blocks"	"a batched prefill failed after it began to run and its seats are abandoned: the seat is in use: slot 5 still holds 3 blocks"
prefill_rows_failure:VerifyRoomHeld:false	busy	memory	"the verify word waits: another seat's verify holds the room"	"the verify word waits: another seat's verify holds the room"
prefill_rows_failure:VerifyRoomHeld:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the verify word waits: another seat's verify holds the room"	"a batched prefill failed after it began to run and its seats are abandoned: the verify word waits: another seat's verify holds the room"
prefill_rows_failure:VerifyUndrafted:false	busy	other	"the verify word waits: seat 3 is promised undrafted and verifies no run"	"the verify word waits: seat 3 is promised undrafted and verifies no run"
prefill_rows_failure:VerifyUndrafted:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the verify word waits: seat 3 is promised undrafted and verifies no run"	"a batched prefill failed after it began to run and its seats are abandoned: the verify word waits: seat 3 is promised undrafted and verifies no run"
prefill_rows_failure:VerifyRowsShort:false	busy	memory	"records-short bytes=4096 need=shadow shadows_short=6"	"records-short bytes=4096 need=shadow shadows_short=6"
prefill_rows_failure:VerifyRowsShort:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: records-short bytes=4096 need=shadow shadows_short=6"	"a batched prefill failed after it began to run and its seats are abandoned: records-short bytes=4096 need=shadow shadows_short=6"
prefill_rows_failure:CacheRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: a write into frozen block 56 of region 0"	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: a write into frozen block 56 of region 0"
prefill_rows_failure:CacheRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: a write into frozen block 56 of region 0"	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: a write into frozen block 56 of region 0"
prefill_rows_failure:CacheRefused:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: the pool has no free block: 2 wanted, 0 free; its memory"	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: the pool has no free block: 2 wanted, 0 free; its memory"
prefill_rows_failure:CacheRefused:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: the pool has no free block: 2 wanted, 0 free; its memory"	"a batched prefill failed after it began to run and its seats are abandoned: the block table refused: the pool has no free block: 2 wanted, 0 free; its memory"
prefill_rows_failure:VerifyRefused:false	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head encoding is Q4"	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head encoding is Q4"
prefill_rows_failure:VerifyRefused:true	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head encoding is Q4"	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's head encoding is Q4"
prefill_rows_failure:VerifyRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a commit with nothing to commit"	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a commit with nothing to commit"
prefill_rows_failure:VerifyRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a commit with nothing to commit"	"a batched prefill failed after it began to run and its seats are abandoned: the verify word refused: a commit with nothing to commit"
prefill_rows_failure:DraftPassFailed:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the drafter's pass failed and the drafter was given back: the drafter's pass did not run"	"a batched prefill failed after it began to run and its seats are abandoned: the drafter's pass failed and the drafter was given back: the drafter's pass did not run"
prefill_rows_failure:DraftPassFailed:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the drafter's pass failed and the drafter was given back: the drafter's pass did not run"	"a batched prefill failed after it began to run and its seats are abandoned: the drafter's pass failed and the drafter was given back: the drafter's pass did not run"
prefill_rows_failure:PrefillRowsPartial:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a chunk failed after a group ran"	"a batched prefill failed after it began to run and its seats are abandoned: a chunk failed after a group ran"
prefill_rows_failure:PrefillRowsPartial:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a chunk failed after a group ran"	"a batched prefill failed after it began to run and its seats are abandoned: a chunk failed after a group ran"
prefill_rows_failure:PromptPartial:false	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: x"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: x"
prefill_rows_failure:PromptPartial:true	partial	other	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: x"	"a prompt failed after a pass of it was written and its seat is abandoned: after 1 passes of the prompt were written: x"
prefill_rows_failure:SpanRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the device span refused: no span"	"a batched prefill failed after it began to run and its seats are abandoned: the device span refused: no span"
prefill_rows_failure:SpanRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the device span refused: no span"	"a batched prefill failed after it began to run and its seats are abandoned: the device span refused: no span"
prefill_rows_failure:SpannedModelFenced:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a batched prefill failed after it began to run and its seats are abandoned: a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
prefill_rows_failure:SpannedModelFenced:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"	"a batched prefill failed after it began to run and its seats are abandoned: a stage of this spanned model failed part way through a word and the model is fenced: rank 1 broke"
prefill_rows_failure:PrecisionRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: a second plan"	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: a second plan"
prefill_rows_failure:PrecisionRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: a second plan"	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: a second plan"
prefill_rows_failure:PrecisionRefused:false	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: the key encoding 77 is not computed"	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: the key encoding 77 is not computed"
prefill_rows_failure:PrecisionRefused:true	partial	unsupported-encoding	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: the key encoding 77 is not computed"	"a batched prefill failed after it began to run and its seats are abandoned: the precision plan refused: the key encoding 77 is not computed"
prefill_rows_failure:SpeechRefused:false	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: a window of another shape than the model's"	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: a window of another shape than the model's"
prefill_rows_failure:SpeechRefused:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: a window of another shape than the model's"	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: a window of another shape than the model's"
prefill_rows_failure:SpeechInputRefused:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: piper voice: 4294967296 does not fit a kernel word"	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: piper voice: 4294967296 does not fit a kernel word"
prefill_rows_failure:SpeechInputRefused:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: piper voice: 4294967296 does not fit a kernel word"	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: piper voice: 4294967296 does not fit a kernel word"
prefill_rows_failure:SpeechInputRefused:false	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"
prefill_rows_failure:SpeechInputRefused:true	partial	memory	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"	"a batched prefill failed after it began to run and its seats are abandoned: the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"
prefill_rows_failure:SpeechSeatHeld:false	busy	-	-	"the speech seat is held: a seat that holds a cross region"
prefill_rows_failure:SpeechSeatHeld:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: the speech seat is held: a seat that holds a cross region"	"a batched prefill failed after it began to run and its seats are abandoned: the speech seat is held: a seat that holds a cross region"
prefill_rows_failure:StepInFlight:false	busy	other	"a step is in flight: a plain step is in flight"	"a step is in flight: a plain step is in flight"
prefill_rows_failure:StepInFlight:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a step is in flight: a plain step is in flight"	"a batched prefill failed after it began to run and its seats are abandoned: a step is in flight: a plain step is in flight"
prefill_rows_failure:ChainedRoundBusy:false	busy	other	"a chained greedy round cannot be queued now: card 1: a seat that cannot chain"	"a chained greedy round cannot be queued now: card 1: a seat that cannot chain"
prefill_rows_failure:ChainedRoundBusy:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: a chained greedy round cannot be queued now: card 1: a seat that cannot chain"	"a batched prefill failed after it began to run and its seats are abandoned: a chained greedy round cannot be queued now: card 1: a seat that cannot chain"
prefill_rows_failure:ChainedPicksAbsent:false	busy	other	"chained-picks-absent: this model's engine draws no chained sampled pick"	"chained-picks-absent: this model's engine draws no chained sampled pick"
prefill_rows_failure:ChainedPicksAbsent:true	partial	other	"a batched prefill failed after it began to run and its seats are abandoned: chained-picks-absent: this model's engine draws no chained sampled pick"	"a batched prefill failed after it began to run and its seats are abandoned: chained-picks-absent: this model's engine draws no chained sampled pick"
graph:Invalid("content hash")	invalid	other	"the graph call is malformed: content hash"
graph:Unsupported("profile version")	unsupported	other	"the graph load is not run here: profile version"
graph:Unsupported("a Cast between these types")	unsupported	unsupported-format	"the graph load is not run here: a Cast between these types"
graph:Unsupported("the graph class can never hold this load")	unsupported	memory	"the graph load is not run here: the graph class can never hold this load"
graph:Unsupported("a graph past the dispatches one batch carries")	unsupported	other	"the graph load is not run here: a graph past the dispatches one batch carries"
graph:Busy("the card's free memory is held")	busy	memory	"the graph load has no room: the card's free memory is held"
graph:Busy("a run holds the load")	busy	-	-
graph:Busy("the queue waited past its deadline")	busy	-	-
graph:Denied	denied	-	-
graph:AlreadyReleased	already-released	-	-
graph:Admission(WeightEncoding { weight: 3 })	unsupported	unsupported-encoding	"the graph's admission refused it: WeightEncoding { weight: 3 }"
graph:Admission(DtypeNotRealized { node: 2 })	unsupported	unsupported-format	"the graph's admission refused it: DtypeNotRealized { node: 2 }"
graph:Admission(DtypeMismatch { node: 2 })	invalid	unsupported-format	"the graph's admission refused it: DtypeMismatch { node: 2 }"
graph:Admission(NodeArity { node: 4 })	invalid	other	"the graph's admission refused it: NodeArity { node: 4 }"
graph:Leaf(LeafMismatch)	invalid	other	"the graph's weights write was refused: LeafMismatch"
graph:Backend(Device("Cannot allocate memory (os error 12)"))	device-lost	memory	"device refused: Cannot allocate memory (os error 12)"
graph:Backend(StaleGeneration { expected: 1, observed: 2 })	stale-generation	-	-
graph:Device("the card did not complete the run")	device-lost	other	"the card refused the graph: the card did not complete the run"
graph:Device("a width the graph program does not serve")	device-lost	unsupported-width	"the card refused the graph: a width the graph program does not serve"
graph:QueueHeld(1)	busy	-	-
record_of_text:8	unsupported-encoding	"the key encoding 77 is not computed"
record_of_text:4	unsupported-encoding	"role 9 is not computed"
record_of_text:8	memory	"a tensor group of 3 cards has no memory for it"
record_of_text:2	unsupported-width	"role 2 of width 3"
synthesis_refusal:kernel-word:SpeechInputRefused	invalid	other	"the speech word refused: piper voice: 4294967296 does not fit a kernel word"	"the speech word refused: piper voice: 4294967296 does not fit a kernel word"
synthesis_refusal:grid-width:SpeechRefused	invalid	unsupported-width	"the speech word refused: piper voice: a VITS dispatch past the grid's width"	"the speech word refused: piper voice: a VITS dispatch past the grid's width"
synthesis_refusal:argument-block:SpeechRefused	invalid	other	"the speech word refused: piper voice: Conv: an argument block past its bytes"	"the speech word refused: piper voice: Conv: an argument block past its bytes"
synthesis_refusal:invalid-input:SpeechRefused	invalid	other	"the speech word refused: piper voice: a phoneme sequence this voice does not run"	"the speech word refused: piper voice: a phoneme sequence this voice does not run"
synthesis_refusal:einval:Device	device-lost	other	"device refused: Invalid argument (os error 22)"	"device refused: Invalid argument (os error 22)"
vision_word_refusal:rows-past-region:SpeechInputRefused	invalid	other	"the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"	"the speech word refused: image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"
vision_word_refusal:odd-grid:SpeechRefused	invalid	other	"the speech word refused: a 7 x 6 grid: both sides are even"	"the speech word refused: a 7 x 6 grid: both sides are even"
vision_word_refusal:stopped:StepInFlight	busy	other	"a step is in flight: a-tower-pass-cut"	"a step is in flight: a-tower-pass-cut"
acquire_record:record-dry	3	RecordsShort	busy	memory	"records-short bytes=83886080 need=state"	"records-short bytes=83886080 need=state"
acquire_record:no-slot	3	StateSlotsHeld	busy	other	"state-pages: every slot of the pool is held by an acquired seat"	"state-pages: every slot of the pool is held by an acquired seat"
acquire_record:seat-ids	1	SeatIdsFull	busy	other	"seat-ids: every id of the range is acquired"	"seat-ids: every id of the range is acquired"
seat_image_none:holds-store-blocks	invalid	other	"seat-image-none: holds-store-blocks"	"seat-image-none: holds-store-blocks"
seat_image_none:no-state-page	invalid	other	"seat-image-none: no-state-page"	"seat-image-none: no-state-page"
seat_image_none:verify-pending	invalid	other	"seat-image-none: verify-pending"	"seat-image-none: verify-pending"
seat_image_none:rows-not-plain	invalid	other	"seat-image-none: rows-not-plain"	"seat-image-none: rows-not-plain"
seat_image_none:blocks-short	invalid	other	"seat-image-none: blocks-short"	"seat-image-none: blocks-short"
seat_image_none:no-positions	invalid	other	"seat-image-none: no-positions"	"seat-image-none: no-positions"
seat_image_none:member	invalid	other	"seat-image-none: member"	"seat-image-none: member"
seat_image_none:cards-past-limit	invalid	other	"seat-image-none: cards-past-limit"	"seat-image-none: cards-past-limit"
seat_image_none:cards-differ	invalid	other	"seat-image-none: cards-differ"	"seat-image-none: cards-differ"
seat_image_none:range	invalid	other	"seat-image-none: range"	"seat-image-none: range"
seat_image_none:past-max-image-bytes	invalid	other	"seat-image-none: past-max-image-bytes"	"seat-image-none: past-max-image-bytes"
import_miss:no-layout:ImportMissed	invalid	other	"the import missed: this model has no transfer image for 2000 positions"	"the import missed: this model has no transfer image for 2000 positions"
import_miss:header:ImportMissed	invalid	other	"the import missed: the image's header is not this model's layout for 2048 positions"	"the import missed: the image's header is not this model's layout for 2048 positions"
import_miss:length:ImportMissed	invalid	other	"the import missed: an image of 4096 bytes where this model's for 2048 positions is 8192 bytes"	"the import missed: an image of 4096 bytes where this model's for 2048 positions is 8192 bytes"
import_miss:length-none:ImportMissed	invalid	other	"the import missed: an image of 4096 bytes where this model's for 2048 positions is no number of bytes"	"the import missed: an image of 4096 bytes where this model's for 2048 positions is no number of bytes"
import_miss:no-sharing:ImportMissed	invalid	other	"the import missed: this model's engine takes no prefix image of this kind"	"the import missed: this model's engine takes no prefix image of this kind"
import_miss:card-refused:ImportMissed	invalid	other	"the import missed: a card refused the import's queue or pages: out of memory"	"the import missed: a card refused the import's queue or pages: out of memory"
import_miss:card-room:ImportRoomShort	busy	memory	"the import waits: the card cannot place an image of 14080 blocks now beside its other workspaces bytes_short=1073741824"	"the import waits: the card cannot place an image of 14080 blocks now beside its other workspaces bytes_short=1073741824"
import_miss:spill-landing:ImportRoomShort	busy	memory	"the import waits: spill_landing: 9728 blocks of idle seats are moving to the host store for an image of 14080 blocks bytes_short=536870912"	"the import waits: spill_landing: 9728 blocks of idle seats are moving to the host store for an image of 14080 blocks bytes_short=536870912"
import_miss:handle:ImportMissed	invalid	other	"the import missed: no prefix this request may attach is held under handle 7 for 2048 positions"	"the import missed: no prefix this request may attach is held under handle 7 for 2048 positions"
import_miss:tower-rows:ImportMissed	invalid	other	"the import missed: seat 3's tower seat holds image rows, and no prefix attaches into such a seat"	"the import missed: seat 3's tower seat holds image rows, and no prefix attaches into such a seat"
import_miss:seat-range:ImportMissed	invalid	other	"the import missed: seat-image-range: a seat that cannot rewind is imported only whole, not from 16"	"the import missed: seat-image-range: a seat that cannot rewind is imported only whole, not from 16"
import_miss:seat-header:ImportMissed	invalid	other	"the import missed: the seat image's header is not this model's for [0, 2051)"	"the import missed: the seat image's header is not this model's for [0, 2051)"
import_miss:pools-short:ImportRoomShort	busy	memory	"the import waits: the seat's pools cannot give its image now (seat-lifecycle pool code 2) bytes_short=67108864"	"the import waits: the seat's pools cannot give its image now (seat-lifecycle pool code 2) bytes_short=67108864"
import_miss:never-fits:ImportNeverFits	invalid	other	"import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=1000 card=8000 keep=129 block_bytes=524288 over_bytes=2663383040"	"import-never-fits: image_blocks=14080 can_hold=9000 budget=4294967296 fixed=83886080 store=1000 card=8000 keep=129 block_bytes=524288 over_bytes=2663383040"
import_miss:never-fits-cut:ImportNeverFits	invalid	other	"import-never-fits: image_blocks=14080 can_hold=9000 budget=none fixed=0 store=1000 card=8000 keep=129 block_bytes=524288 over_bytes=2663383040"	"import-never-fits: image_blocks=14080 can_hold=9000 budget=none fixed=0 store=1000 card=8000 keep=129 block_bytes=524288 over_bytes=2663383040"
import_miss:copies-failed:ImportMissed	invalid	other	"the import missed: transfer 19's copies failed on a card"	"the import missed: transfer 19's copies failed on a card"
import_miss:not-landed:ImportMissed	invalid	other	"the import missed: transfer 19's copies landed and the cards could not stand the seat at its image"	"the import missed: transfer 19's copies landed and the cards could not stand the seat at its image"
import_miss:seat-held:ImportIntoHeldSeat	invalid	other	"the import was refused: an image is imported into a seat that holds positions"	"the import was refused: an image is imported into a seat that holds positions"
import_miss:unknown-ticket:TransferTicket	invalid	other	"transfer-unknown-ticket: ticket=7"	"transfer-unknown-ticket: ticket=7"
import_miss:window-out-of-order:TransferTicket	invalid	other	"transfer-window-out-of-order: ticket=9 seat=3 offset=67108864 expected_ticket=8 expected_offset=33554432"	"transfer-window-out-of-order: ticket=9 seat=3 offset=67108864 expected_ticket=8 expected_offset=33554432"
seat_image_short:blocks	2	ImportRoomShort	busy	memory	"the import waits: the seat's pools cannot give its image now (seat-lifecycle pool code 2) bytes_short=67108864"	"the import waits: the seat's pools cannot give its image now (seat-lifecycle pool code 2) bytes_short=67108864"	enqueue:ImportRoomShort	busy	memory	"the import waits: the seat's pools cannot give its image now (seat-lifecycle pool code 2) bytes_short=67108864"	"the import waits: the seat's pools cannot give its image now (seat-lifecycle pool code 2) bytes_short=67108864"
seat_image_short:record-dry	3	RecordsShort	busy	memory	"records-short bytes=83886080 need=state"	"records-short bytes=83886080 need=state"	enqueue:RecordsShort	busy	memory	"records-short bytes=83886080 need=state"	"records-short bytes=83886080 need=state"
seat_image_short:no-slot	3	ImportMissed	invalid	other	"the import missed: the seat's pools cannot give its image now (seat-lifecycle pool code 3): the state pool has no free slot"	"the import missed: the seat's pools cannot give its image now (seat-lifecycle pool code 3): the state pool has no free slot"	enqueue:TransferPending	busy	other	"a transfer in flight: the seat's pools cannot give its image now (seat-lifecycle pool code 3)"	"a transfer in flight: the seat's pools cannot give its image now (seat-lifecycle pool code 3)"
"##;
