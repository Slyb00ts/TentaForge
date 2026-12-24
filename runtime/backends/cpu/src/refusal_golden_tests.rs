// =============================================================================
// File: refusal_golden_tests.rs
// Description: The status and the group 39 record (code and detail) of every refusal this backend
//              answers, and of every classifier road that builds one, pinned to a golden table
//              (ADR-0069 step 1: the CPU answers its refusals through tenta-device's layer).
// Example: cargo test -p tenta-backend-cpu --lib refusal_golden
// =============================================================================

//! The table was first captured from the code **before** the CPU moved onto
//! `tenta_device::plugin::refusal` (base c37fb8604, 265 lines, SHA-256 `b53e374f…a87377`); [`GOLDEN`]
//! is the table the adopted code answers (273 lines, SHA-256 `0c376a33…a692e177`; `c980feab…baaf9d83` and 271
//! lines before the voice word's two rows, never-fits and room-short, of 2026-11-19; `eb154561…89e45a1c`
//! and 265 lines before `fit_pool`'s two room refusals, the begin's two `records_short` and the tower's two refusals got their rows, `a3100f6d…ba6a18` before
//! two rows moved on 2026-11-19, see [`GOLDEN`]): every status the same, the moved codes listed with
//! the change. One line a case:
//! `label<TAB>status<TAB>code<TAB>detail<TAB>display` (`-` for a refusal that records nothing; the
//! detail is the record's text and the display the error's `Display`, both `{:?}`-quoted; a
//! `variant:` line is a refusal's status and `Display`, a `seat_no_memory:` line the seat road's
//! answer). A moved status, a moved code or a single changed byte of a detail fails here.
//!
//! [`label`] names every [`CpuRefusal`] variant through an exhaustive match, so a variant added
//! without a label does not compile; its row is added to the shapes the table walks by hand.

use crate::encoder_load::{self, CpuResidentError};
use crate::error::CpuRefusal;
use std::io;
use tenta_device::plugin::refusal::{DeviceRefusalRecord, RefusalClass};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;

/// A label for each variant: the exhaustive match that keeps the rows whole.
fn label(refusal: &CpuRefusal) -> &'static str {
    use CpuRefusal as R;
    match refusal {
        R::UnknownHandle(_) => "UnknownHandle",
        R::StaleGeneration { .. } => "StaleGeneration",
        R::Identity(_) => "Identity",
        R::NotAcceptingWork(_) => "NotAcceptingWork",
        R::LifecycleOutOfOrder => "LifecycleOutOfOrder",
        R::StillHeld(_) => "StillHeld",
        R::StillHeldResource(_) => "StillHeldResource",
        R::MalformedStruct(_) => "MalformedStruct",
        R::UnknownRegion => "UnknownRegion",
        R::ArtifactHashMismatch => "ArtifactHashMismatch",
        R::Shape(_) => "Shape",
        R::OutOfDeviceMemory => "OutOfDeviceMemory",
        R::NonFiniteInput => "NonFiniteInput",
        R::NonFiniteOutput => "NonFiniteOutput",
        R::BindCarriesExactRequirement => "BindCarriesExactRequirement",
        R::ExecuteWithoutPreconditions => "ExecuteWithoutPreconditions",
        R::ExecutableNotBound => "ExecutableNotBound",
        R::Numeric(_) => "Numeric",
        R::UnaddressableAnswer(_) => "UnaddressableAnswer",
        R::PlacementUnanswered(_) => "PlacementUnanswered",
    }
}

/// Sentences whose words name each code (and two that name none), for the worded constructors.
const SENTENCES: [(&str, &str); 19] = [
    ("plain", "the load names a seat that is not there"),
    ("budget", "the plan's budget is spent"),
    ("exceed", "the pool would EXCEED the device"),
    ("out-of-memory", "a scratch found the host out of memory"),
    ("memory", "the memory of a speech seat is not there"),
    ("does-not-fit", "the cut does not fit"),
    ("head-width", "a head width of 96 is not served"),
    ("head-dimension", "a head dimension of 96"),
    ("head_dim", "head_dim 96"),
    ("encoding", "the key encoding 77 is not computed"),
    ("encoded", "the tensor is encoded as Q2"),
    ("width", "a selection of width 3 the head cannot answer"),
    ("format", "a weight format this backend does not read"),
    ("quantization", "a quantization this backend does not read"),
    (
        "alloc-error",
        "memory allocation failed because the memory allocator returned an error",
    ),
    (
        "capacity-overflow",
        "memory allocation failed because the computed capacity exceeded the collection's maximum",
    ),
    ("ascii-case", "A Weight FORMAT and an ENCODING"),
    ("long-budget-past-256", LONG_BUDGET),
    ("multibyte-cut", MULTIBYTE),
];

/// A sentence whose only memory word lies past the record's 256th byte.
const LONG_BUDGET: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa budget";

/// A sentence cut inside a two-byte character at the record's 256th byte.
const MULTIBYTE: &str = "xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé";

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
    let mut errors = Vec::new();
    errors.extend([
        ("enomem", io::Error::from_raw_os_error(12)),
        ("eio", io::Error::from_raw_os_error(5)),
        ("einval", io::Error::from_raw_os_error(22)),
        ("ebusy", io::Error::from_raw_os_error(16)),
        ("eagain", io::Error::from_raw_os_error(11)),
    ]);
    errors.insert(0, ("other", io::Error::other("a fault")));
    errors.extend([
        (
            "kind-oom",
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                "memory allocation failed because the memory allocator returned an error",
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
    ]);
    errors
}

// ---- the roads, through the shared refusal layer -------------------------------------------------

fn status_of(error: &CpuResidentError) -> Status {
    error.status()
}

/// The record a resident refusal leaves on the device, `None` where it leaves it as it was.
fn record_of_resident(error: &CpuResidentError) -> Option<Reason> {
    let mut record = DeviceRefusalRecord::new();
    error.note_on(&mut record).then(|| record.last())
}

/// The record `note_refusal` writes for `sentence`.
fn record_of_note(sentence: &str) -> Reason {
    let mut record = DeviceRefusalRecord::new();
    record.note_code(Reason::MEMORY, &sentence);
    record.last()
}

fn unsupported(reason: String) -> CpuResidentError {
    CpuResidentError::unsupported(reason)
}

fn busy_literal(reason: String) -> CpuResidentError {
    CpuResidentError::busy(reason)
}

fn panicked(reason: &str) -> CpuResidentError {
    CpuResidentError::panicked(reason)
}

/// `whisper_resident`'s prefill of a later chunk: the refusal of a chunk past the first is `PARTIAL`.
fn partial(error: CpuResidentError) -> CpuResidentError {
    error.after_a_part_ran()
}

/// The seat road's "no memory" rule, the shared one.
fn seat_no_memory(error: &io::Error) -> bool {
    tenta_device::plugin::refusal::out_of_memory(error)
}

const INVALID_IN_MOVED: RefusalClass = RefusalClass::Invalid;
const PARTIAL_IN_MOVED: RefusalClass = RefusalClass::Partial;

// ---- the table ----------------------------------------------------------------------------------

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

fn resident_line(label: &str, error: &CpuResidentError) -> String {
    format!(
        "{label}\t{}\t{}\t{:?}",
        status_name(status_of(error)),
        record_line(record_of_resident(error)),
        error.to_string()
    )
}

/// The rows the literal constructions of the crate answer, with representative figures.
fn literal_roads() -> Vec<(&'static str, CpuResidentError)> {
    vec![
        ("stream_refusal", encoder_load::stream_refusal()),
        ("already_released", encoder_load::already_released()),
        (
            "unsupported:profile-kind",
            unsupported(
                "CPU resident consumer computes only kind0, kind3, kind4, kind5, kind6, kind8, kind9 and kind10, not the profile amd-qwen38-mxfp4"
                    .to_owned(),
            ),
        ),
        (
            "unsupported:memory-figures-absent",
            unsupported(
                "a model on the CPU: the operating system does not give MemTotal, MemAvailable and \
                 vm.min_free_kbytes, which its resident budget is measured from"
                    .to_owned(),
            ),
        ),
        (
            "unsupported:precision-plan",
            unsupported(
                "the plan requires prompt-activation in encoding 82 with parameters [0, 0, 0, 0], which this backend does not compute"
                    .to_owned(),
            ),
        ),
        (
            "unsupported:post-seal-attach",
            unsupported(
                "CPU resident profile opens one atomic workspace; post-seal attachment is unsupported"
                    .to_owned(),
            ),
        ),
        (
            "unsupported:hybrid-past-budget",
            unsupported(format!(
                "{} on the CPU: {} bytes of model (weights, constants, bookkeeping) \
                 and {} bytes of seats (key/value cache, recurrent state, working set) \
                 exceed its resident budget: {} bytes left of {} (MemAvailable {} less the OS \
                 reserve {} = max(vm.min_free_kbytes {}, MemTotal {} / 16, 2 GiB)); nothing was \
                 loaded",
                "amd-qwen35-hybrid", 900, 300, 1000, 1100, 1200, 100, 50, 1600
            )),
        ),
        (
            "unsupported:seat-record-past-p",
            unsupported(format!(
                "{} on the CPU: one seat's record, {} bytes, exceeds the one byte budget P = {} bytes \
                 ({} in whole pages) every seat is drawn from, so no request could be served; nothing was loaded",
                "amd-qwen35-hybrid", 4096, 1000, 0
            )),
        ),
        (
            "unsupported:account-cap",
            unsupported(format!(
                "the model's @budget caps its account of the CPU device's one byte budget at {} bytes ({} in \
                 whole pages), and it holds {} bytes of records from its begin and one seat's record is {} \
                 bytes, so no request could be served under it; nothing was changed",
                5000, 4096, 2048, 4096
            )),
        ),
        (
            "busy:reserve-past-begin",
            busy_literal(format!(
                "the encoder's program allocates {} bytes past what its begin reserved, and the budget does not hold \
                 them: {:?}",
                4096,
                CpuRefusal::OutOfDeviceMemory
            )),
        ),
        // a tower's refusal of the caller's rows: `OTHER` by rule, though its sentence says "exceed"
        (
            "invalid:vision-rows-past-the-region",
            crate::vision_resident::refused(crate::vision_engine::VisionRefusal::RowsPastTheRegion(
                "image-rows-past-the-region: 4 rows held and 8 more exceed the 8 a seat holds".to_owned(),
            )),
        ),
        // a tower stopped at a block's end: the whole sentence the host matches
        (
            "busy:vision-stopped",
            crate::vision_resident::refused(crate::vision_engine::VisionRefusal::Stopped),
        ),
        // every other `Invalid` of the tower keeps the code its words name (a manifest mismatch at the seal: encoding)
        (
            "invalid:vision-tensor-encoding",
            crate::vision_resident::refused(crate::vision_engine::VisionRefusal::Invalid(
                "`v.patch_embd.weight` is not 4 values of encoding 0 in span 0".to_owned(),
            )),
        ),
        // `fit_pool`'s two room refusals, which `name_the_window_limit` words on (their code is read off the words)
        (
            "busy:fit-pool-no-block",
            busy_literal(crate::encoder_sizing::FITS_NO_BLOCK.to_owned()),
        ),
        (
            "busy:fit-pool-resident",
            busy_literal(crate::encoder_sizing::RESIDENT_EXCEEDS.to_owned()),
        ),
        // the fixed records a begin is refused for want of: the device's room, and the one byte budget
        (
            "busy:records-short-room",
            crate::seat_lifecycle::records_short(&tenta_cache::one_budget::Shortfall {
                asked: 8192,
                free: 4096,
                why: tenta_cache::one_budget::ShortOf::Room,
            }),
        ),
        (
            "busy:records-short-budget",
            crate::seat_lifecycle::records_short(&tenta_cache::one_budget::Shortfall {
                asked: 8192,
                free: 4096,
                why: tenta_cache::one_budget::ShortOf::Budget,
            }),
        ),
        (
            "panic:hybrid",
            panicked("the qwen35-hybrid engine panicked; every seat it named stands at zero"),
        ),
        (
            "panic:dense",
            panicked("the dense-native engine panicked; every seat it named stands at zero"),
        ),
        (
            "panic:vision",
            panicked("the vision tower panicked; the seat holds nothing"),
        ),
        (
            "panic:speech",
            panicked("the speech engine panicked; the seat holds nothing"),
        ),
        (
            "partial:speech-busy",
            partial(CpuResidentError::busy(
                "the memory of a speech seat is not there",
            )),
        ),
        (
            "partial:speech-invalid",
            partial(CpuResidentError::invalid("a chunk past the window")),
        ),
        ("denied", CpuResidentError::from(CpuRefusal::Identity(
            crate::error::IdentityDefect::Tenant,
        ))),
    ]
}

/// A classifier road from an engine error to a resident refusal.
type Road = fn(io::Error) -> CpuResidentError;

fn golden_lines() -> Vec<String> {
    let mut lines = Vec::new();
    for refusal in CpuRefusal::all_shapes() {
        lines.push(format!(
            "variant:{}\t{}\t{:?}",
            label(&refusal),
            status_name(refusal.status()),
            refusal.to_string()
        ));
        let label = format!("from:{}", label(&refusal));
        lines.push(resident_line(&label, &CpuResidentError::from(refusal)));
    }
    for (name, sentence) in SENTENCES {
        lines.push(resident_line(
            &format!("invalid:{name}"),
            &CpuResidentError::invalid(sentence),
        ));
        lines.push(resident_line(
            &format!("busy:{name}"),
            &CpuResidentError::busy(sentence),
        ));
        lines.push(format!(
            "note_refusal:{name}\t{}",
            record_line(Some(record_of_note(sentence)))
        ));
    }
    lines.push(format!(
        "note_refusal:seat-shrunk\t{}",
        record_line(Some(record_of_note(
            "the CPU could not allocate a seat its device's one byte budget had granted: \
             p=1073741824 p_effective=536870912 pool_shrunk=536870912 mapped=268435456 \
             pending=0 accounts=2 held_ahead=0 device_free=536870912"
        )))
    ));
    lines.push(format!(
        "note_refusal:seat-unmeasured\t{}",
        record_line(Some(record_of_note(
            "the CPU could not allocate a seat; the operating system does not say what the device can \
             still give, so the device's one byte budget is not shrunk"
        )))
    ));
    lines.push(resident_line("denied()", &denied()));
    for (name, error) in literal_roads() {
        lines.push(resident_line(name, &error));
    }
    let roads: [(&str, Road); 6] = [
        ("moved:dense:invalid", |error| {
            crate::dense_words::moved(&error, INVALID_IN_MOVED)
        }),
        ("moved:dense:partial", |error| {
            crate::dense_words::moved(&error, PARTIAL_IN_MOVED)
        }),
        ("moved:hybrid:invalid", |error| {
            crate::hybrid_words::moved(&error, INVALID_IN_MOVED)
        }),
        ("moved:hybrid:partial", |error| {
            crate::hybrid_words::moved(&error, PARTIAL_IN_MOVED)
        }),
        ("voice_load_refusal", encoder_load::voice_load_refusal),
        ("program_load_refusal", encoder_load::program_load_refusal),
    ];
    for (road, refused) in roads {
        for (name, error) in engine_errors() {
            lines.push(resident_line(&format!("{road}:{name}"), &refused(error)));
        }
    }
    for (name, error) in engine_errors() {
        lines.push(resident_line(
            &format!("encoder_sizing_io:{name}"),
            &crate::encoder_sizing::io(error),
        ));
    }
    for (name, error) in engine_errors() {
        lines.push(format!("seat_no_memory:{name}\t{}", seat_no_memory(&error)));
    }
    // the voice's own sentences through its word's road (`plugin::engine_word_refusal`, shared with the encode
    // word): the status, and the record the device then answers
    let voice = [
        (
            "never-fits",
            crate::piper_voice::WorkingBudget::new(805_306_368)
                .claim(1_085_669_376)
                .map(|_| ())
                .expect_err("past the working set"),
        ),
        (
            "room-short",
            crate::piper_voice::probe_room(u64::MAX).expect_err("no system holds it"),
        ),
    ];
    for (name, error) in voice {
        let status = crate::plugin::engine_word_refusal(&error);
        let record = crate::plugin::last_record();
        lines.push(format!(
            "voice_word:{name}\t{}\t{}\t{:?}",
            status_name(status),
            record_line((record.code != Reason::NONE).then_some(record)),
            error.to_string()
        ));
    }
    lines
}

/// `CpuResidentError::denied`, the one constructor of the caller's denied error the tests reach.
fn denied() -> CpuResidentError {
    CpuResidentError::denied()
}

/// **Every refusal of this backend answers the status and the group 39 record pinned here**
/// (ADR-0069 step 1): every [`CpuRefusal`] variant's status and `Display`, and the status, record
/// and `Display` it answers as a resident refusal; every resident constructor over sentences that
/// name each code; every literal construction road; the seat road's records; every `io::Error`
/// road over every engine error kind.
///
/// **Mutation.** Move one variant to another status arm, read one more word as a code, cut the
/// detail at another byte, or record a caller's error: a line differs.
#[test]
fn every_refusal_answers_its_golden_status_and_record() {
    // the voice's rows read the device's one record
    let _lock = crate::host::plugin_lock();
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
                    "line {at}:\n  answered {line}\n  wanted   {:?}",
                    wanted.get(at)
                );
            }
        }
        eprintln!("---- answered table ----\n{answered}---- end ----");
        panic!(
            "the refusal table moved: {} lines answered, {} wanted",
            answered.lines().count(),
            wanted.len()
        );
    }
}

/// The table the CPU answers through the shared layer (`label`, status, code, detail, display).
/// Moved deliberately once since (2026-11-19, the shared layer's follow-up: a worded code is read
/// off the whole sentence, not the 256 bytes the record keeps): `invalid:long-budget-past-256` and
/// `busy:long-budget-past-256`, whose `budget` lies past byte 256, read `memory` where they read
/// `other`; no status and no kept detail moved.
const GOLDEN: &str = r##"variant:UnknownHandle	invalid	"unknown backend handle"
from:UnknownHandle	invalid	-	-	"unknown backend handle"
variant:StillHeld	busy	"backend is still held"
from:StillHeld	busy	-	-	"backend is still held"
variant:UnknownHandle	invalid	"unknown device handle"
from:UnknownHandle	invalid	-	-	"unknown device handle"
variant:StillHeld	busy	"device is still held"
from:StillHeld	busy	-	-	"device is still held"
variant:UnknownHandle	invalid	"unknown queue handle"
from:UnknownHandle	invalid	-	-	"unknown queue handle"
variant:StillHeld	busy	"queue is still held"
from:StillHeld	busy	-	-	"queue is still held"
variant:UnknownHandle	invalid	"unknown event handle"
from:UnknownHandle	invalid	-	-	"unknown event handle"
variant:StillHeld	busy	"event is still held"
from:StillHeld	busy	-	-	"event is still held"
variant:UnknownHandle	invalid	"unknown executable handle"
from:UnknownHandle	invalid	-	-	"unknown executable handle"
variant:StillHeld	busy	"executable is still held"
from:StillHeld	busy	-	-	"executable is still held"
variant:UnknownHandle	invalid	"unknown state handle"
from:UnknownHandle	invalid	-	-	"unknown state handle"
variant:StillHeld	busy	"state is still held"
from:StillHeld	busy	-	-	"state is still held"
variant:UnknownHandle	invalid	"unknown allocation handle"
from:UnknownHandle	invalid	-	-	"unknown allocation handle"
variant:StillHeld	busy	"allocation is still held"
from:StillHeld	busy	-	-	"allocation is still held"
variant:StaleGeneration	stale-generation	"handle of generation 1, live generation is 2"
from:StaleGeneration	stale-generation	-	-	"handle of generation 1, live generation is 2"
variant:Identity	invalid	"submit identity: struct-size"
from:Identity	invalid	-	-	"submit identity: struct-size"
variant:Identity	invalid	"submit identity: missing-intent"
from:Identity	invalid	-	-	"submit identity: missing-intent"
variant:Identity	denied	"submit identity: security-context"
from:Identity	denied	-	-	"submit identity: security-context"
variant:Identity	denied	"submit identity: tenant"
from:Identity	denied	-	-	"submit identity: tenant"
variant:NotAcceptingWork	draining	"not accepting work in active"
from:NotAcceptingWork	draining	-	-	"not accepting work in active"
variant:NotAcceptingWork	draining	"not accepting work in draining"
from:NotAcceptingWork	draining	-	-	"not accepting work in draining"
variant:NotAcceptingWork	draining	"not accepting work in quiesced"
from:NotAcceptingWork	draining	-	-	"not accepting work in quiesced"
variant:NotAcceptingWork	draining	"not accepting work in released"
from:NotAcceptingWork	draining	-	-	"not accepting work in released"
variant:NotAcceptingWork	draining	"not accepting work in detached"
from:NotAcceptingWork	draining	-	-	"not accepting work in detached"
variant:StillHeldResource	busy	"a Request is still outstanding"
from:StillHeldResource	busy	-	-	"a Request is still outstanding"
variant:StillHeldResource	busy	"a Lease is still outstanding"
from:StillHeldResource	busy	-	-	"a Lease is still outstanding"
variant:StillHeldResource	busy	"a Callback is still outstanding"
from:StillHeldResource	busy	-	-	"a Callback is still outstanding"
variant:LifecycleOutOfOrder	invalid	"lifecycle transition out of order"
from:LifecycleOutOfOrder	invalid	-	-	"lifecycle transition out of order"
variant:MalformedStruct	invalid	"malformed struct: probe"
from:MalformedStruct	invalid	-	-	"malformed struct: probe"
variant:UnknownRegion	invalid	"no region has that content address"
from:UnknownRegion	invalid	other	"no region has that content address"	"no region has that content address"
variant:ArtifactHashMismatch	invalid	"artifact hash does not match the content address"
from:ArtifactHashMismatch	invalid	other	"artifact hash does not match the content address"	"artifact hash does not match the content address"
variant:Shape	invalid	"shape: empty"
from:Shape	invalid	other	"shape: empty"	"shape: empty"
variant:Shape	invalid	"shape: too-large"
from:Shape	invalid	other	"shape: too-large"	"shape: too-large"
variant:Shape	invalid	"shape: zero-stride"
from:Shape	invalid	other	"shape: zero-stride"	"shape: zero-stride"
variant:Shape	invalid	"shape: odd-rotary-dimension"
from:Shape	invalid	other	"shape: odd-rotary-dimension"	"shape: odd-rotary-dimension"
variant:Shape	invalid	"shape: partial-quant-block"
from:Shape	invalid	other	"shape: partial-quant-block"	"shape: partial-quant-block"
variant:Shape	invalid	"shape: ragged-step-past-row"
from:Shape	invalid	other	"shape: ragged-step-past-row"	"shape: ragged-step-past-row"
variant:OutOfDeviceMemory	busy	"the allocation would leave the machine less than the CPU's resident reserve (MemAvailable less max(vm.min_free_kbytes, MemTotal / 16, 2 GiB) and every unbacked promise)"
from:OutOfDeviceMemory	busy	memory	"the allocation would leave the machine less than the CPU's resident reserve (MemAvailable less max(vm.min_free_kbytes, MemTotal / 16, 2 GiB) and every unbacked promise)"	"the allocation would leave the machine less than the CPU's resident reserve (MemAvailable less max(vm.min_free_kbytes, MemTotal / 16, 2 GiB) and every unbacked promise)"
variant:NonFiniteInput	invalid	"an input is not a number"
from:NonFiniteInput	invalid	other	"an input is not a number"	"an input is not a number"
variant:NonFiniteOutput	invalid	"an output is not a number"
from:NonFiniteOutput	invalid	other	"an output is not a number"	"an output is not a number"
variant:BindCarriesExactRequirement	invalid	"bind carries an exact requirement"
from:BindCarriesExactRequirement	invalid	-	-	"bind carries an exact requirement"
variant:ExecuteWithoutPreconditions	invalid	"execute without preconditions or publication contracts"
from:ExecuteWithoutPreconditions	invalid	-	-	"execute without preconditions or publication contracts"
variant:ExecutableNotBound	invalid	"the executable was never bound"
from:ExecutableNotBound	invalid	-	-	"the executable was never bound"
variant:Numeric	invalid	"numeric: block decode refused: InvalidReferenceAssociation"
from:Numeric	invalid	other	"numeric: block decode refused: InvalidReferenceAssociation"	"numeric: block decode refused: InvalidReferenceAssociation"
variant:UnaddressableAnswer	invalid	"the ABI has no field for this answer: probe"
from:UnaddressableAnswer	invalid	other	"the ABI has no field for this answer: probe"	"the ABI has no field for this answer: probe"
variant:PlacementUnanswered	invalid	"placement unanswered: probe"
from:PlacementUnanswered	invalid	other	"placement unanswered: probe"	"placement unanswered: probe"
invalid:plain	invalid	other	"the load names a seat that is not there"	"the load names a seat that is not there"
busy:plain	busy	other	"the load names a seat that is not there"	"the load names a seat that is not there"
note_refusal:plain	memory	"the load names a seat that is not there"
invalid:budget	invalid	memory	"the plan's budget is spent"	"the plan's budget is spent"
busy:budget	busy	memory	"the plan's budget is spent"	"the plan's budget is spent"
note_refusal:budget	memory	"the plan's budget is spent"
invalid:exceed	invalid	memory	"the pool would EXCEED the device"	"the pool would EXCEED the device"
busy:exceed	busy	memory	"the pool would EXCEED the device"	"the pool would EXCEED the device"
note_refusal:exceed	memory	"the pool would EXCEED the device"
invalid:out-of-memory	invalid	memory	"a scratch found the host out of memory"	"a scratch found the host out of memory"
busy:out-of-memory	busy	memory	"a scratch found the host out of memory"	"a scratch found the host out of memory"
note_refusal:out-of-memory	memory	"a scratch found the host out of memory"
invalid:memory	invalid	memory	"the memory of a speech seat is not there"	"the memory of a speech seat is not there"
busy:memory	busy	memory	"the memory of a speech seat is not there"	"the memory of a speech seat is not there"
note_refusal:memory	memory	"the memory of a speech seat is not there"
invalid:does-not-fit	invalid	memory	"the cut does not fit"	"the cut does not fit"
busy:does-not-fit	busy	memory	"the cut does not fit"	"the cut does not fit"
note_refusal:does-not-fit	memory	"the cut does not fit"
invalid:head-width	invalid	head-width	"a head width of 96 is not served"	"a head width of 96 is not served"
busy:head-width	busy	head-width	"a head width of 96 is not served"	"a head width of 96 is not served"
note_refusal:head-width	memory	"a head width of 96 is not served"
invalid:head-dimension	invalid	head-width	"a head dimension of 96"	"a head dimension of 96"
busy:head-dimension	busy	head-width	"a head dimension of 96"	"a head dimension of 96"
note_refusal:head-dimension	memory	"a head dimension of 96"
invalid:head_dim	invalid	head-width	"head_dim 96"	"head_dim 96"
busy:head_dim	busy	head-width	"head_dim 96"	"head_dim 96"
note_refusal:head_dim	memory	"head_dim 96"
invalid:encoding	invalid	unsupported-encoding	"the key encoding 77 is not computed"	"the key encoding 77 is not computed"
busy:encoding	busy	unsupported-encoding	"the key encoding 77 is not computed"	"the key encoding 77 is not computed"
note_refusal:encoding	memory	"the key encoding 77 is not computed"
invalid:encoded	invalid	unsupported-encoding	"the tensor is encoded as Q2"	"the tensor is encoded as Q2"
busy:encoded	busy	unsupported-encoding	"the tensor is encoded as Q2"	"the tensor is encoded as Q2"
note_refusal:encoded	memory	"the tensor is encoded as Q2"
invalid:width	invalid	unsupported-width	"a selection of width 3 the head cannot answer"	"a selection of width 3 the head cannot answer"
busy:width	busy	unsupported-width	"a selection of width 3 the head cannot answer"	"a selection of width 3 the head cannot answer"
note_refusal:width	memory	"a selection of width 3 the head cannot answer"
invalid:format	invalid	unsupported-format	"a weight format this backend does not read"	"a weight format this backend does not read"
busy:format	busy	unsupported-format	"a weight format this backend does not read"	"a weight format this backend does not read"
note_refusal:format	memory	"a weight format this backend does not read"
invalid:quantization	invalid	unsupported-format	"a quantization this backend does not read"	"a quantization this backend does not read"
busy:quantization	busy	unsupported-format	"a quantization this backend does not read"	"a quantization this backend does not read"
note_refusal:quantization	memory	"a quantization this backend does not read"
invalid:alloc-error	invalid	memory	"memory allocation failed because the memory allocator returned an error"	"memory allocation failed because the memory allocator returned an error"
busy:alloc-error	busy	memory	"memory allocation failed because the memory allocator returned an error"	"memory allocation failed because the memory allocator returned an error"
note_refusal:alloc-error	memory	"memory allocation failed because the memory allocator returned an error"
invalid:capacity-overflow	invalid	memory	"memory allocation failed because the computed capacity exceeded the collection's maximum"	"memory allocation failed because the computed capacity exceeded the collection's maximum"
busy:capacity-overflow	busy	memory	"memory allocation failed because the computed capacity exceeded the collection's maximum"	"memory allocation failed because the computed capacity exceeded the collection's maximum"
note_refusal:capacity-overflow	memory	"memory allocation failed because the computed capacity exceeded the collection's maximum"
invalid:ascii-case	invalid	unsupported-encoding	"A Weight FORMAT and an ENCODING"	"A Weight FORMAT and an ENCODING"
busy:ascii-case	busy	unsupported-encoding	"A Weight FORMAT and an ENCODING"	"A Weight FORMAT and an ENCODING"
note_refusal:ascii-case	memory	"A Weight FORMAT and an ENCODING"
invalid:long-budget-past-256	invalid	memory	"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa budge"	"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa budget"
busy:long-budget-past-256	busy	memory	"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa budge"	"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa budget"
note_refusal:long-budget-past-256	memory	"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa budge"
invalid:multibyte-cut	invalid	other	"xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"	"xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
busy:multibyte-cut	busy	other	"xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"	"xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
note_refusal:multibyte-cut	memory	"xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
note_refusal:seat-shrunk	memory	"the CPU could not allocate a seat its device's one byte budget had granted: p=1073741824 p_effective=536870912 pool_shrunk=536870912 mapped=268435456 pending=0 accounts=2 held_ahead=0 device_free=536870912"
note_refusal:seat-unmeasured	memory	"the CPU could not allocate a seat; the operating system does not say what the device can still give, so the device's one byte budget is not shrunk"
denied()	denied	-	-	"CPU resident association or security"
stream_refusal	unsupported	other	"the qwen4-exp profile (resident profile kind 14, schedule class 5, a shape with a residual-stream block; ADR-0068) has no engine in the CPU backend yet"	"the qwen4-exp profile (resident profile kind 14, schedule class 5, a shape with a residual-stream block; ADR-0068) has no engine in the CPU backend yet"
already_released	already-released	-	-	"CPU resident already released"
unsupported:profile-kind	unsupported	other	"CPU resident consumer computes only kind0, kind3, kind4, kind5, kind6, kind8, kind9 and kind10, not the profile amd-qwen38-mxfp4"	"CPU resident consumer computes only kind0, kind3, kind4, kind5, kind6, kind8, kind9 and kind10, not the profile amd-qwen38-mxfp4"
unsupported:memory-figures-absent	unsupported	memory	"a model on the CPU: the operating system does not give MemTotal, MemAvailable and vm.min_free_kbytes, which its resident budget is measured from"	"a model on the CPU: the operating system does not give MemTotal, MemAvailable and vm.min_free_kbytes, which its resident budget is measured from"
unsupported:precision-plan	unsupported	unsupported-encoding	"the plan requires prompt-activation in encoding 82 with parameters [0, 0, 0, 0], which this backend does not compute"	"the plan requires prompt-activation in encoding 82 with parameters [0, 0, 0, 0], which this backend does not compute"
unsupported:post-seal-attach	unsupported	other	"CPU resident profile opens one atomic workspace; post-seal attachment is unsupported"	"CPU resident profile opens one atomic workspace; post-seal attachment is unsupported"
unsupported:hybrid-past-budget	unsupported	memory	"amd-qwen35-hybrid on the CPU: 900 bytes of model (weights, constants, bookkeeping) and 300 bytes of seats (key/value cache, recurrent state, working set) exceed its resident budget: 1000 bytes left of 1100 (MemAvailable 1200 less the OS reserve 100 = max(v"	"amd-qwen35-hybrid on the CPU: 900 bytes of model (weights, constants, bookkeeping) and 300 bytes of seats (key/value cache, recurrent state, working set) exceed its resident budget: 1000 bytes left of 1100 (MemAvailable 1200 less the OS reserve 100 = max(vm.min_free_kbytes 50, MemTotal 1600 / 16, 2 GiB)); nothing was loaded"
unsupported:seat-record-past-p	unsupported	memory	"amd-qwen35-hybrid on the CPU: one seat's record, 4096 bytes, exceeds the one byte budget P = 1000 bytes (0 in whole pages) every seat is drawn from, so no request could be served; nothing was loaded"	"amd-qwen35-hybrid on the CPU: one seat's record, 4096 bytes, exceeds the one byte budget P = 1000 bytes (0 in whole pages) every seat is drawn from, so no request could be served; nothing was loaded"
unsupported:account-cap	unsupported	memory	"the model's @budget caps its account of the CPU device's one byte budget at 5000 bytes (4096 in whole pages), and it holds 2048 bytes of records from its begin and one seat's record is 4096 bytes, so no request could be served under it; nothing was changed"	"the model's @budget caps its account of the CPU device's one byte budget at 5000 bytes (4096 in whole pages), and it holds 2048 bytes of records from its begin and one seat's record is 4096 bytes, so no request could be served under it; nothing was changed"
busy:reserve-past-begin	busy	memory	"the encoder's program allocates 4096 bytes past what its begin reserved, and the budget does not hold them: OutOfDeviceMemory"	"the encoder's program allocates 4096 bytes past what its begin reserved, and the budget does not hold them: OutOfDeviceMemory"
invalid:vision-rows-past-the-region	invalid	other	"image-rows-past-the-region: 4 rows held and 8 more exceed the 8 a seat holds"	"image-rows-past-the-region: 4 rows held and 8 more exceed the 8 a seat holds"
busy:vision-stopped	busy	other	"a step is in flight: a-tower-pass-cut"	"a step is in flight: a-tower-pass-cut"
invalid:vision-tensor-encoding	invalid	unsupported-encoding	"`v.patch_embd.weight` is not 4 values of encoding 0 in span 0"	"`v.patch_embd.weight` is not 4 values of encoding 0 in span 0"
busy:fit-pool-no-block	busy	memory	"CPU full workspace fits no KV block in the memory it is given"	"CPU full workspace fits no KV block in the memory it is given"
busy:fit-pool-resident	busy	memory	"CPU complete resident exceeds available budget"	"CPU complete resident exceeds available budget"
busy:records-short-room	busy	memory	"the CPU device's room in memory (MemAvailable less the resident reserve) leaves 4096 bytes beside every unbacked promise and this workspace's records need 8192"	"the CPU device's room in memory (MemAvailable less the resident reserve) leaves 4096 bytes beside every unbacked promise and this workspace's records need 8192"
busy:records-short-budget	busy	memory	"the CPU device's one byte budget leaves 4096 bytes beside its other workspaces and this workspace's records need 8192"	"the CPU device's one byte budget leaves 4096 bytes beside its other workspaces and this workspace's records need 8192"
panic:hybrid	panic	other	"the qwen35-hybrid engine panicked; every seat it named stands at zero"	"the qwen35-hybrid engine panicked; every seat it named stands at zero"
panic:dense	panic	other	"the dense-native engine panicked; every seat it named stands at zero"	"the dense-native engine panicked; every seat it named stands at zero"
panic:vision	panic	other	"the vision tower panicked; the seat holds nothing"	"the vision tower panicked; the seat holds nothing"
panic:speech	panic	other	"the speech engine panicked; the seat holds nothing"	"the speech engine panicked; the seat holds nothing"
partial:speech-busy	partial	memory	"the memory of a speech seat is not there"	"the memory of a speech seat is not there"
partial:speech-invalid	partial	other	"a chunk past the window"	"a chunk past the window"
denied	denied	-	-	"submit identity: tenant"
moved:dense:invalid:other	invalid	other	"the dense-native step failed after it began (a fault); every seat it named stands at position zero"	"the dense-native step failed after it began (a fault); every seat it named stands at position zero"
moved:dense:invalid:enomem	invalid	memory	"the dense-native step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"	"the dense-native step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"
moved:dense:invalid:eio	invalid	other	"the dense-native step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"	"the dense-native step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"
moved:dense:invalid:einval	invalid	other	"the dense-native step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"	"the dense-native step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"
moved:dense:invalid:ebusy	invalid	other	"the dense-native step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"	"the dense-native step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"
moved:dense:invalid:eagain	invalid	other	"the dense-native step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"	"the dense-native step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"
moved:dense:invalid:kind-oom	invalid	memory	"the dense-native step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"	"the dense-native step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"
moved:dense:invalid:kind-invalid-input	invalid	unsupported-width	"the dense-native step failed after it began (a width no kernel serves); every seat it named stands at position zero"	"the dense-native step failed after it began (a width no kernel serves); every seat it named stands at position zero"
moved:dense:invalid:kind-invalid-data	invalid	other	"the dense-native step failed after it began (an offset off the plan); every seat it named stands at position zero"	"the dense-native step failed after it began (an offset off the plan); every seat it named stands at position zero"
moved:dense:invalid:kind-unsupported	invalid	other	"the dense-native step failed after it began (a road the engine has no part for); every seat it named stands at position zero"	"the dense-native step failed after it began (a road the engine has no part for); every seat it named stands at position zero"
moved:dense:invalid:kind-would-block	invalid	other	"the dense-native step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"	"the dense-native step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"
moved:dense:invalid:kind-resource-busy	invalid	other	"the dense-native step failed after it began (a seat is busy); every seat it named stands at position zero"	"the dense-native step failed after it began (a seat is busy); every seat it named stands at position zero"
moved:dense:partial:other	partial	other	"the dense-native step failed after it began (a fault); every seat it named stands at position zero"	"the dense-native step failed after it began (a fault); every seat it named stands at position zero"
moved:dense:partial:enomem	partial	memory	"the dense-native step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"	"the dense-native step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"
moved:dense:partial:eio	partial	other	"the dense-native step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"	"the dense-native step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"
moved:dense:partial:einval	partial	other	"the dense-native step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"	"the dense-native step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"
moved:dense:partial:ebusy	partial	other	"the dense-native step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"	"the dense-native step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"
moved:dense:partial:eagain	partial	other	"the dense-native step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"	"the dense-native step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"
moved:dense:partial:kind-oom	partial	memory	"the dense-native step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"	"the dense-native step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"
moved:dense:partial:kind-invalid-input	partial	unsupported-width	"the dense-native step failed after it began (a width no kernel serves); every seat it named stands at position zero"	"the dense-native step failed after it began (a width no kernel serves); every seat it named stands at position zero"
moved:dense:partial:kind-invalid-data	partial	other	"the dense-native step failed after it began (an offset off the plan); every seat it named stands at position zero"	"the dense-native step failed after it began (an offset off the plan); every seat it named stands at position zero"
moved:dense:partial:kind-unsupported	partial	other	"the dense-native step failed after it began (a road the engine has no part for); every seat it named stands at position zero"	"the dense-native step failed after it began (a road the engine has no part for); every seat it named stands at position zero"
moved:dense:partial:kind-would-block	partial	other	"the dense-native step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"	"the dense-native step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"
moved:dense:partial:kind-resource-busy	partial	other	"the dense-native step failed after it began (a seat is busy); every seat it named stands at position zero"	"the dense-native step failed after it began (a seat is busy); every seat it named stands at position zero"
moved:hybrid:invalid:other	invalid	other	"the qwen35-hybrid step failed after it began (a fault); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a fault); every seat it named stands at position zero"
moved:hybrid:invalid:enomem	invalid	memory	"the qwen35-hybrid step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"
moved:hybrid:invalid:eio	invalid	other	"the qwen35-hybrid step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"
moved:hybrid:invalid:einval	invalid	other	"the qwen35-hybrid step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"
moved:hybrid:invalid:ebusy	invalid	other	"the qwen35-hybrid step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"
moved:hybrid:invalid:eagain	invalid	other	"the qwen35-hybrid step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"
moved:hybrid:invalid:kind-oom	invalid	memory	"the qwen35-hybrid step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"
moved:hybrid:invalid:kind-invalid-input	invalid	unsupported-width	"the qwen35-hybrid step failed after it began (a width no kernel serves); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a width no kernel serves); every seat it named stands at position zero"
moved:hybrid:invalid:kind-invalid-data	invalid	other	"the qwen35-hybrid step failed after it began (an offset off the plan); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (an offset off the plan); every seat it named stands at position zero"
moved:hybrid:invalid:kind-unsupported	invalid	other	"the qwen35-hybrid step failed after it began (a road the engine has no part for); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a road the engine has no part for); every seat it named stands at position zero"
moved:hybrid:invalid:kind-would-block	invalid	other	"the qwen35-hybrid step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"
moved:hybrid:invalid:kind-resource-busy	invalid	other	"the qwen35-hybrid step failed after it began (a seat is busy); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a seat is busy); every seat it named stands at position zero"
moved:hybrid:partial:other	partial	other	"the qwen35-hybrid step failed after it began (a fault); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a fault); every seat it named stands at position zero"
moved:hybrid:partial:enomem	partial	memory	"the qwen35-hybrid step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Cannot allocate memory (os error 12)); every seat it named stands at position zero"
moved:hybrid:partial:eio	partial	other	"the qwen35-hybrid step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Input/output error (os error 5)); every seat it named stands at position zero"
moved:hybrid:partial:einval	partial	other	"the qwen35-hybrid step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Invalid argument (os error 22)); every seat it named stands at position zero"
moved:hybrid:partial:ebusy	partial	other	"the qwen35-hybrid step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Device or resource busy (os error 16)); every seat it named stands at position zero"
moved:hybrid:partial:eagain	partial	other	"the qwen35-hybrid step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (Resource temporarily unavailable (os error 11)); every seat it named stands at position zero"
moved:hybrid:partial:kind-oom	partial	memory	"the qwen35-hybrid step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (memory allocation failed because the memory allocator returned an error); every seat it named stands at position zero"
moved:hybrid:partial:kind-invalid-input	partial	unsupported-width	"the qwen35-hybrid step failed after it began (a width no kernel serves); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a width no kernel serves); every seat it named stands at position zero"
moved:hybrid:partial:kind-invalid-data	partial	other	"the qwen35-hybrid step failed after it began (an offset off the plan); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (an offset off the plan); every seat it named stands at position zero"
moved:hybrid:partial:kind-unsupported	partial	other	"the qwen35-hybrid step failed after it began (a road the engine has no part for); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a road the engine has no part for); every seat it named stands at position zero"
moved:hybrid:partial:kind-would-block	partial	other	"the qwen35-hybrid step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (another seat's verify holds the room); every seat it named stands at position zero"
moved:hybrid:partial:kind-resource-busy	partial	other	"the qwen35-hybrid step failed after it began (a seat is busy); every seat it named stands at position zero"	"the qwen35-hybrid step failed after it began (a seat is busy); every seat it named stands at position zero"
voice_load_refusal:other	busy	other	"a fault"	"a fault"
voice_load_refusal:enomem	busy	memory	"Cannot allocate memory (os error 12)"	"Cannot allocate memory (os error 12)"
voice_load_refusal:eio	busy	other	"Input/output error (os error 5)"	"Input/output error (os error 5)"
voice_load_refusal:einval	invalid	other	"Invalid argument (os error 22)"	"Invalid argument (os error 22)"
voice_load_refusal:ebusy	busy	other	"Device or resource busy (os error 16)"	"Device or resource busy (os error 16)"
voice_load_refusal:eagain	busy	other	"Resource temporarily unavailable (os error 11)"	"Resource temporarily unavailable (os error 11)"
voice_load_refusal:kind-oom	busy	memory	"memory allocation failed because the memory allocator returned an error"	"memory allocation failed because the memory allocator returned an error"
voice_load_refusal:kind-invalid-input	invalid	unsupported-width	"a width no kernel serves"	"a width no kernel serves"
voice_load_refusal:kind-invalid-data	busy	other	"an offset off the plan"	"an offset off the plan"
voice_load_refusal:kind-unsupported	busy	other	"a road the engine has no part for"	"a road the engine has no part for"
voice_load_refusal:kind-would-block	busy	other	"another seat's verify holds the room"	"another seat's verify holds the room"
voice_load_refusal:kind-resource-busy	busy	other	"a seat is busy"	"a seat is busy"
program_load_refusal:other	busy	other	"a fault"	"a fault"
program_load_refusal:enomem	busy	memory	"Cannot allocate memory (os error 12)"	"Cannot allocate memory (os error 12)"
program_load_refusal:eio	busy	other	"Input/output error (os error 5)"	"Input/output error (os error 5)"
program_load_refusal:einval	invalid	other	"Invalid argument (os error 22)"	"Invalid argument (os error 22)"
program_load_refusal:ebusy	busy	other	"Device or resource busy (os error 16)"	"Device or resource busy (os error 16)"
program_load_refusal:eagain	busy	other	"Resource temporarily unavailable (os error 11)"	"Resource temporarily unavailable (os error 11)"
program_load_refusal:kind-oom	busy	memory	"memory allocation failed because the memory allocator returned an error"	"memory allocation failed because the memory allocator returned an error"
program_load_refusal:kind-invalid-input	invalid	unsupported-width	"a width no kernel serves"	"a width no kernel serves"
program_load_refusal:kind-invalid-data	invalid	other	"an offset off the plan"	"an offset off the plan"
program_load_refusal:kind-unsupported	busy	other	"a road the engine has no part for"	"a road the engine has no part for"
program_load_refusal:kind-would-block	busy	other	"another seat's verify holds the room"	"another seat's verify holds the room"
program_load_refusal:kind-resource-busy	busy	other	"a seat is busy"	"a seat is busy"
encoder_sizing_io:other	invalid	other	"a fault"	"a fault"
encoder_sizing_io:enomem	invalid	memory	"Cannot allocate memory (os error 12)"	"Cannot allocate memory (os error 12)"
encoder_sizing_io:eio	invalid	other	"Input/output error (os error 5)"	"Input/output error (os error 5)"
encoder_sizing_io:einval	invalid	other	"Invalid argument (os error 22)"	"Invalid argument (os error 22)"
encoder_sizing_io:ebusy	invalid	other	"Device or resource busy (os error 16)"	"Device or resource busy (os error 16)"
encoder_sizing_io:eagain	invalid	other	"Resource temporarily unavailable (os error 11)"	"Resource temporarily unavailable (os error 11)"
encoder_sizing_io:kind-oom	invalid	memory	"memory allocation failed because the memory allocator returned an error"	"memory allocation failed because the memory allocator returned an error"
encoder_sizing_io:kind-invalid-input	invalid	unsupported-width	"a width no kernel serves"	"a width no kernel serves"
encoder_sizing_io:kind-invalid-data	invalid	other	"an offset off the plan"	"an offset off the plan"
encoder_sizing_io:kind-unsupported	invalid	other	"a road the engine has no part for"	"a road the engine has no part for"
encoder_sizing_io:kind-would-block	invalid	other	"another seat's verify holds the room"	"another seat's verify holds the room"
encoder_sizing_io:kind-resource-busy	invalid	other	"a seat is busy"	"a seat is busy"
seat_no_memory:other	false
seat_no_memory:enomem	true
seat_no_memory:eio	false
seat_no_memory:einval	false
seat_no_memory:ebusy	false
seat_no_memory:eagain	false
seat_no_memory:kind-oom	true
seat_no_memory:kind-invalid-input	false
seat_no_memory:kind-invalid-data	false
seat_no_memory:kind-unsupported	false
seat_no_memory:kind-would-block	false
seat_no_memory:kind-resource-busy	false
voice_word:never-fits	invalid	other	"voice_request_past_the_working_set: the request's frames need 1085669376 working bytes and the voice's working set is 805306368 bytes: no retry serves it"	"voice_request_past_the_working_set: the request's frames need 1085669376 working bytes and the voice's working set is 805306368 bytes: no retry serves it"
voice_word:room-short	busy	memory	"voice_room_short: the system refused the request's 18446744073709551615 working bytes"	"voice_room_short: the system refused the request's 18446744073709551615 working bytes"
"##;
