// =============================================================================
// File: reason.rs
// Description: Why the last load, open or execution of the device was refused (ABI 42, group 39 `RefusalReason`): one record in a fixed buffer, written where a refusal crosses the C boundary, read by `get_refusal_reason`.
// Example: let status = refusal.refused(); // records the reason, answers the status
// =============================================================================

use crate::graph_host::MetalGraphError;
use std::fmt;
use std::sync::Mutex;
use tenta_device::plugin::refusal::{
    BackendRefusal, DeviceRefusalRecord, ReasonRule, RefusalClass,
};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;

/// **How many devices keep a record of their own.** A process opens one Metal device, sometimes a second front of it;
/// a device opened past this many at once keeps none (its record is dropped and it reads `NONE`).
const DEVICE_RECORDS: usize = 16;

/// **A record a device** (group 39 asks why the last word of *the device* was refused): each open device handle has
/// its own, in a fixed table so the refusal path allocates nothing. Before this a process kept one, so two devices, or
/// two models on two fronts of one, read each other's sentences.
struct Records {
    /// `(device handle, its record)`; a handle of zero is a free slot.
    slots: [(u64, DeviceRefusalRecord); DEVICE_RECORDS],
}

impl Records {
    /// The slot of `device`, taking a free one where it has none yet; `None` where the table is full of other open
    /// devices (its record is then dropped, never written over another device's).
    fn slot(&mut self, device: u64) -> Option<&mut DeviceRefusalRecord> {
        let index = self
            .slots
            .iter()
            .position(|(raw, _)| *raw == device)
            .or_else(|| self.slots.iter().position(|(raw, _)| *raw == 0))?;
        let slot = &mut self.slots[index];
        if slot.0 != device {
            *slot = (device, DeviceRefusalRecord::new());
        }
        Some(&mut slot.1)
    }

    /// Applies `write` to the record of the word's device, or, where the word resolved none (a handle nobody holds, a
    /// pointer refused before any lookup), to **every open device's**: each then reads `NONE` (or the refusal's own
    /// record), never an older word's sentence. That is safe under the layer's rule because the host reads a record
    /// right after its word on the one plugin thread, so no other device has an unread record standing.
    fn write(&mut self, device: Option<u64>, write: impl Fn(&mut DeviceRefusalRecord)) {
        match device {
            Some(device) => {
                if let Some(record) = self.slot(device) {
                    write(record);
                }
            }
            None => {
                for (_, record) in self.slots.iter_mut().filter(|(raw, _)| *raw != 0) {
                    write(record);
                }
            }
        }
    }
}

static RECORDS: Mutex<Records> = Mutex::new(Records {
    slots: [const { (0, DeviceRefusalRecord::new()) }; DEVICE_RECORDS],
});

thread_local! {
    /// **The device of the word this thread is in**: noted by the executor where it resolves the word's handle (a
    /// device, a load, a model, a seat), cleared when the next word begins. A word runs on one thread, under the
    /// backend's lock.
    static WORD_DEVICE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// **Whether the word this thread is in has said what its record is**: set wherever a record is written (a
    /// refusal crossing, a named miss) and where a word hands over a record another thread wrote for it
    /// ([`keep_standing`]); cleared when the next word begins. [`end_word`] reads it.
    static WORD_RECORDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A word begins: its device is not known yet and it has recorded nothing.
pub(crate) fn begin_word() {
    WORD_DEVICE.with(|device| device.set(None));
    WORD_RECORDED.with(|recorded| recorded.set(false));
}

/// **A word ends with `status`: a refusal that wrote no record of its own sets the record to none** (the rule every
/// backend holds since 2026-11-20: a refusal that leaves an older record standing is read as the newer word's). The
/// plugin's entries answer a bare status where a pointer cannot be read, a handle is nobody's or an argument is
/// inadmissible before any typed refusal exists; this is where those set their device's record to `NONE` (every
/// open device's where the word resolved none, the store's rule). A word that recorded anything, early or late,
/// keeps what it wrote, and a word that answers `OK` touches nothing (an exhausted `acquire_seat` and a named miss
/// write their own records).
pub(crate) fn end_word(status: Status) {
    if status != Status::OK && !WORD_RECORDED.with(std::cell::Cell::get) {
        records(DeviceRefusalRecord::clear);
    }
}

/// **The record standing is this word's**: a word that delivers what another thread ran for it (a collected step
/// whose pass failed on the worker, which wrote the record under [`carry_word`]) answers the stored status and
/// keeps that record.
pub(crate) fn keep_standing() {
    WORD_RECORDED.with(|recorded| recorded.set(true));
}

/// The word in flight is `device`'s (its handle's raw value): its refusal is written to that device's record.
pub(crate) fn word_device(device: u64) {
    WORD_DEVICE.with(|word| word.set(Some(device)));
}

/// The device of the word in flight, where the executor has resolved it: what a word hands the worker thread that
/// finishes it ([`carry_word`]).
pub(crate) fn word() -> Option<u64> {
    WORD_DEVICE.with(std::cell::Cell::get)
}

/// **A word continues on this thread** (the asynchronous step's worker): its device is the one its enqueue resolved,
/// so a refusal of the pass is written to that device's record and not to every open device's.
pub(crate) fn carry_word(device: Option<u64>) {
    WORD_DEVICE.with(|word| word.set(device));
}

fn records(write: impl Fn(&mut DeviceRefusalRecord)) {
    WORD_RECORDED.with(|recorded| recorded.set(true));
    if let Ok(mut records) = RECORDS.lock() {
        records.write(WORD_DEVICE.with(std::cell::Cell::get), write);
    }
}

/// The record `device` answers: `NONE` when its last word was not refused for a reason.
pub(crate) fn last(device: u64) -> Reason {
    RECORDS.lock().map_or_else(
        |_| DeviceRefusalRecord::new().last(),
        |mut records| {
            records
                .slot(device)
                .map_or_else(|| DeviceRefusalRecord::new().last(), |record| record.last())
        },
    )
}

/// Tests: the record of the first open device (a test opens one).
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn of_the_open_device() -> Reason {
    RECORDS.lock().map_or_else(
        |_| DeviceRefusalRecord::new().last(),
        |records| {
            records.slots.iter().find(|(raw, _)| *raw != 0).map_or_else(
                || DeviceRefusalRecord::new().last(),
                |(_, record)| record.last(),
            )
        },
    )
}

/// A device that has just opened has refused nothing: its record is `NONE`.
pub(crate) fn opened(device: u64) {
    if let Ok(mut records) = RECORDS.lock()
        && let Some(record) = records.slot(device)
    {
        record.clear();
    }
}

/// The backend was made anew (`executor::reset`, tests): no device is open and none keeps a record.
pub(crate) fn reset() {
    if let Ok(mut records) = RECORDS.lock() {
        records.slots = [const { (0, DeviceRefusalRecord::new()) }; DEVICE_RECORDS];
    }
}

/// A device that closed keeps no record, and its slot is free for the next.
pub(crate) fn closed(device: u64) {
    if let Ok(mut records) = RECORDS.lock()
        && let Some(slot) = records.slots.iter_mut().find(|(raw, _)| *raw == device)
    {
        *slot = (0, DeviceRefusalRecord::new());
    }
}

/// **Names a miss that is an answer, not a refusal** (a seat image's range the seat cannot move,
/// `seat-image-range`; a pool that shrank; an import that did not land), so the host can say why the word answered
/// nothing.
pub(crate) fn note(code: u32, detail: &str) {
    records(|record| record.note_code(code, &detail));
}

/// Where a refusal crosses the boundary: the reason is recorded in the word's device's record (a refusal of a load, an
/// open or an execution; a stale handle, a call out of order or a draining phase is the caller's and sets the record
/// to none), and the status is the one the refusal always crossed as.
pub(crate) trait Refused {
    fn refused(&self) -> Status;
}

impl<R: BackendRefusal> Refused for R {
    fn refused(&self) -> Status {
        records(|record| {
            record.note(self);
        });
        self.class().status()
    }
}

/// A refusal crossing beside the record `device` keeps: its reason recorded, none for a caller's error (a poisoned load keeps the
/// standing record), its status answered. (Tests: the rule over one record.)
#[cfg(test)]
fn crossing<R: BackendRefusal>(device: &Mutex<DeviceRefusalRecord>, refusal: &R) -> Status {
    if let Ok(mut last) = device.lock() {
        last.note(refusal);
    }
    refusal.class().status()
}

impl BackendRefusal for MetalGraphError {
    fn class(&self) -> RefusalClass {
        match self {
            Self::Invalid(_) | Self::Leaf(_) => RefusalClass::Invalid,
            Self::Unsupported(_) => RefusalClass::Unsupported,
            Self::Busy(_) => RefusalClass::Busy,
            Self::Denied => RefusalClass::Denied,
            Self::AlreadyReleased => RefusalClass::AlreadyReleased,
            Self::Admission(refusal) => {
                if refusal.is_unsupported() {
                    RefusalClass::Unsupported
                } else {
                    RefusalClass::Invalid
                }
            }
            Self::Backend(refusal) => refusal.refusal_class(),
        }
    }

    /// A graph `BUSY` for room (the class held by other loads, a span or an arena the device refused) names `MEMORY`
    /// itself; one that is not room (a poisoned span, a size no `usize` holds) names `OTHER`
    /// ([`graph_busy_is_room`]); a refusal of the backend's own checks is read as that refusal is
    /// ([`AppleRefusal::group_39_rule`]).
    fn reason_rule(&self) -> ReasonRule {
        match self {
            Self::Unsupported(_) | Self::Admission(_) => ReasonRule::Worded(Reason::OTHER),
            Self::Busy(why) if graph_busy_is_room(why) => ReasonRule::Fixed(Reason::MEMORY),
            Self::Busy(_) => ReasonRule::Fixed(Reason::OTHER),
            Self::Invalid(_) | Self::Leaf(_) => ReasonRule::Fixed(Reason::OTHER),
            Self::Denied | Self::AlreadyReleased => ReasonRule::NoRecord,
            Self::Backend(refusal) => refusal.group_39_rule(),
        }
    }

    fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
        match self {
            Self::Backend(refusal) => write!(out, "{refusal}"),
            _ => write!(out, "{self:?}"),
        }
    }
}

/// Whether a graph's `BUSY` is room: every one is but a poisoned span, a size that is no `usize`, and a run that
/// holds the slot.
fn graph_busy_is_room(why: &str) -> bool {
    !(why == "span"
        || why == "arena"
        || tenta_device::plugin::refusal::names_word(why, "poisoned")
        // a run that holds the graph's slot clears when it ends, not when memory comes free
        || tenta_device::plugin::refusal::names_word(why, "slot"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::MetalError;
    use crate::refusal::AppleRefusal;
    use tenta_device::plugin::refusal::record_of;

    /// **A refusal records the rule that refused, a caller's error records nothing**, and a long sentence is cut to the
    /// record's buffer. Every row is in `refusal_golden_tests`.
    #[test]
    fn a_refusal_names_its_rule_and_a_callers_error_names_none() {
        let shape = |reason: &str| {
            AppleRefusal::Device(MetalError::InvalidShape {
                kernel: "k",
                reason: reason.to_owned(),
            })
        };
        let code = |refusal: &AppleRefusal| record_of(refusal).map(|record| record.code);
        assert_eq!(
            code(&AppleRefusal::Device(MetalError::KernelSelfTest {
                device: "d".into(),
                kernel: "pick_rows_f32",
                detail: "x".into()
            })),
            Some(Reason::SELF_TEST)
        );
        assert_eq!(
            code(&shape("a width of 7 is not served")),
            Some(Reason::UNSUPPORTED_WIDTH)
        );
        assert_eq!(
            code(&AppleRefusal::Device(MetalError::AllocationFailed {
                bytes: 1
            })),
            Some(Reason::MEMORY)
        );
        assert_eq!(code(&AppleRefusal::LifecycleOutOfOrder), None);
        let long = record_of(&shape(&"w".repeat(1000))).expect("a reason");
        assert_eq!(long.detail_len as usize, Reason::DETAIL_BYTES);
    }

    /// **Each device keeps its own record** (group 39 asks why the last word of *the device* was refused): a word whose
    /// device the executor resolved writes that device's record alone; a word that resolved none (a handle nobody
    /// holds) writes every open device's, so none keeps an older word's sentence; a closed device's slot is free and a
    /// device that opens reads `NONE`.
    ///
    /// **Mutation.** Keep one record for the process (write every slot whatever the word's device): the second
    /// device reads the first one's memory.
    #[test]
    fn each_device_keeps_its_own_record() {
        let mut records = Records {
            slots: [const { (0, DeviceRefusalRecord::new()) }; DEVICE_RECORDS],
        };
        let code = |records: &mut Records, device: u64| {
            records
                .slot(device)
                .map_or(Reason::NONE, |record| record.last().code)
        };
        let (first, second) = (11_u64, 12_u64);
        assert_eq!(code(&mut records, first), Reason::NONE);
        assert_eq!(code(&mut records, second), Reason::NONE);
        let short = AppleRefusal::BudgetShort { asked: 2, free: 1 };
        records.write(Some(first), |record| {
            record.note(&short);
        });
        assert_eq!(code(&mut records, first), Reason::MEMORY);
        assert_eq!(
            code(&mut records, second),
            Reason::NONE,
            "the other device reads nothing of it"
        );
        let held = AppleRefusal::StillHeld(crate::refusal::AppleHandleKind::Model);
        records.write(Some(second), |record| {
            record.note(&held);
        });
        assert_eq!(code(&mut records, first), Reason::MEMORY);
        assert_eq!(code(&mut records, second), Reason::OTHER);
        // a word that resolved no device: a caller's error sets NONE on every open device
        records.write(None, |record| {
            record.note(&AppleRefusal::LifecycleOutOfOrder);
        });
        assert_eq!(code(&mut records, first), Reason::NONE);
        assert_eq!(code(&mut records, second), Reason::NONE);
        // a slot is the device's until it closes; past the table a device's record is dropped, never written over
        // another device's
        for device in 100..100 + 2 * DEVICE_RECORDS as u64 {
            records.write(Some(device), |record| {
                record.note(&short);
            });
        }
        assert_eq!(
            code(&mut records, first),
            Reason::NONE,
            "an open device's slot is not taken"
        );
        assert_eq!(code(&mut records, 100), Reason::MEMORY);
        assert_eq!(
            code(&mut records, 100 + 2 * DEVICE_RECORDS as u64 - 1),
            Reason::NONE,
            "a device past the table keeps no record"
        );
        assert_eq!(
            code(&mut records, second),
            Reason::NONE,
            "and wrote over nobody's"
        );
    }

    /// **A word that ends refused and recorded nothing sets its device's record to none; one that recorded keeps
    /// what it wrote, whichever came first** (the rule at the plugin's wrapper, [`end_word`]): an older `MEMORY`
    /// record stands; a word that ends `INVALID` with no record clears it; a word that wrote a record early and
    /// then failed with a bare status keeps the record; a word that answers `OK` touches nothing; and a word that
    /// hands over a worker's record keeps it. The store is the process's, so the test holds the plugin's lock.
    ///
    /// **Mutation.** Drop the per-word mark (clear on every refused status): the early record is wiped.
    #[test]
    fn a_refused_word_that_recorded_nothing_sets_none() {
        let _plugin = crate::executor::plugin_lock();
        let device = 0x7e57_0001_u64;
        let code = || last(device).code;
        let older = || {
            begin_word();
            word_device(device);
            note(Reason::MEMORY, "an older word's shortage");
            end_word(Status::BUSY);
            assert_eq!(code(), Reason::MEMORY);
        };
        // refused, nothing recorded
        older();
        begin_word();
        word_device(device);
        end_word(Status::INVALID);
        assert_eq!(code(), Reason::NONE, "a bare refusal left the older record");
        // recorded early, failed later with a bare status
        older();
        begin_word();
        word_device(device);
        note(Reason::OTHER, "this word's own");
        end_word(Status::INVALID);
        assert_eq!(code(), Reason::OTHER, "the word's early record was wiped");
        // a word that answers OK
        older();
        begin_word();
        word_device(device);
        end_word(Status::OK);
        assert_eq!(code(), Reason::MEMORY, "an OK word touched the record");
        // a worker's record handed over
        begin_word();
        word_device(device);
        keep_standing();
        end_word(Status::BUSY);
        assert_eq!(code(), Reason::MEMORY, "a delivered record was wiped");
        // the next word starts unmarked
        begin_word();
        word_device(device);
        end_word(Status::DENIED);
        assert_eq!(code(), Reason::NONE);
        closed(device);
    }

    /// **A device's record, through the road a refusal crosses by**: the status is answered and the record written, a
    /// caller's error sets it to `NONE` (so no earlier word's sentence stands for it), a poisoned load keeps the record
    /// of the refusal that poisoned it, and a `BUSY` that is not room replaces an earlier word's memory.
    #[test]
    fn a_devices_record_is_written_where_a_refusal_crosses() {
        let device = Mutex::new(DeviceRefusalRecord::new());
        let code = || device.lock().expect("a lock").last().code;
        assert_eq!(code(), Reason::NONE);
        let short = AppleRefusal::BudgetShort { asked: 2, free: 1 };
        assert_eq!(crossing(&device, &short), Status::BUSY);
        assert_eq!(code(), Reason::MEMORY);
        assert_eq!(
            crossing(&device, &AppleRefusal::ModelLoadPoisoned),
            Status::INVALID
        );
        assert_eq!(
            code(),
            Reason::MEMORY,
            "a poisoned load keeps the record of the refusal that poisoned it"
        );
        assert_eq!(
            crossing(&device, &AppleRefusal::LifecycleOutOfOrder),
            Status::INVALID
        );
        assert_eq!(code(), Reason::NONE, "a caller's error sets NONE");
        assert_eq!(crossing(&device, &short), Status::BUSY);
        assert_eq!(code(), Reason::MEMORY);
        let held = AppleRefusal::StillHeld(crate::refusal::AppleHandleKind::Model);
        assert_eq!(crossing(&device, &held), Status::BUSY);
        assert_eq!(
            code(),
            Reason::OTHER,
            "a held seat's BUSY is not an earlier word's memory"
        );
        assert_eq!(crossing(&device, &short), Status::BUSY);
        assert_eq!(
            crossing(&device, &MetalGraphError::Busy("the span is poisoned")),
            Status::BUSY
        );
        assert_eq!(code(), Reason::OTHER);
    }
}
