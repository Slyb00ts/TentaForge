// =============================================================================
// File: reason.rs
// Description: Why the last load, open or execution of a device was refused (ABI 42, group 39
//              `RefusalReason`): the closed code and the bounded detail a refusal of this backend
//              records, one fixed record a device, written with no allocation.
// Example: reason::note(&refusal); let record = reason::last(device);
// =============================================================================

//! The record is one [`RefusalReasonRepr`] a device, held in a fixed table of
//! [`DEVICE_SLOTS`] entries keyed by the device's raw handle and overwritten by the next refusal.
//! Building one allocates nothing: the refusal's own sentence is formatted straight into the
//! record's 256-byte buffer and cut at the last whole character that fits, and the code is read off
//! the variant, or off the words of that sentence where the variant carries an engine's text.
//!
//! The device a refusal belongs to is the one the word resolved on this thread (`set_current`,
//! called wherever a word turns a handle into its device); a word that resolved none records
//! nothing. A refusal that is the caller's (a stale or unknown handle, a call out of order, a
//! draining phase, a malformed struct, a seat still held) records nothing: it says nothing about
//! the device or the model, and it must not overwrite the reason a load was refused for.

use crate::plugin::error::{AfterEffect, NvidiaRefusal};
use crate::plugin::graph::NvidiaGraphError;
use std::cell::Cell;
use std::sync::Mutex;
use tenta_device::plugin::refusal::{
    BackendRefusal, DeviceRefusalRecord, ReasonRule, RefusalClass,
};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;

/// The devices that keep a record at once: the most cards one process drives (a tensor group's
/// 32 ranks).
const DEVICE_SLOTS: usize = 32;

thread_local! {
    /// The raw handle of the device the word running on this thread resolved, or zero.
    static CURRENT: Cell<u64> = const { Cell::new(0) };
}

/// The raw handle of the device the running word resolved, zero when it resolved none.
#[cfg(test)]
pub(crate) fn current() -> u64 {
    CURRENT.with(Cell::get)
}

/// A word ends: its refusals have crossed.
pub(crate) fn forget_current() {
    CURRENT.with(|current| current.set(0));
}

thread_local! {
    /// How deep this thread is in [`word`] (a word may answer through another word), whether the outermost one has
    /// noted a refusal, and the FIRST device it named (its subject's).
    static WORD_DEPTH: Cell<u32> = const { Cell::new(0) };
    static WORD_NOTED: Cell<bool> = const { Cell::new(false) };
    static WORD_DEVICE: Cell<u64> = const { Cell::new(0) };
}

/// **A word's place on its thread**: taken at the word's entry and given back when it drops, by any road (an early
/// return, a panic the boundary caught), so the depth can never be left raised and a later word taken for a nested
/// one. The outermost word starts with no device and leaves none.
struct WordPlace {
    outermost: bool,
}

impl WordPlace {
    fn enter() -> Self {
        let outermost = WORD_DEPTH.with(|depth| {
            let was = depth.get();
            depth.set(was + 1);
            was == 0
        });
        if outermost {
            forget_current();
            WORD_NOTED.with(|noted| noted.set(false));
            WORD_DEVICE.with(|device| device.set(0));
        }
        Self { outermost }
    }
}

impl Drop for WordPlace {
    fn drop(&mut self) {
        WORD_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        if self.outermost {
            forget_current();
            WORD_DEVICE.with(|device| device.set(0));
        }
    }
}

/// **A plugin word: its body, and the shared rule held for it** (ADR-0069 step 1; group 39: a refused word always
/// sets the device's record, its own or `NONE`). The body runs behind the boundary's panic guard. Where it answers a
/// refusal (anything but `OK` and `PARTIAL`) after it named its device and noted nothing itself (a bare status: an
/// answer that cannot be written, a field its own admission refuses), the device's record is set to `NONE`, so the
/// record after a refused word is that word's and never an earlier word's sentence. A word that noted its refusal
/// keeps what it wrote, and one whose refusal keeps the standing record keeps that. A word that refused **before** it
/// named a device sets nothing: no device is known, and the host's adapter admits those calls first.
///
/// **The device is the first one the word named**: its subject's, the one whose handle the host passed and whose
/// record it reads after a refusal (`attach_drafter` and `attach_tower` name the target's model first and the lent
/// model's after). A refusal the word **notes** lands on the device named last before it ([`note`], the thread's
/// current device): the device whose resource refused, which for a word of two devices on two cards may be the lent
/// model's, so its sentence is read on that card and the subject's record is left as it was by this word.
///
/// The word's device is the thread's while it runs and is forgotten when it ends, by any road, a panic included; it
/// starts with none, so no word inherits another's. Every word of this backend runs through it but
/// `get_refusal_reason`, which reads the record and sets nothing
/// (`plugin::tests::every_word_runs_behind_the_record_guard`).
pub(crate) fn word(body: impl FnOnce() -> Status) -> Status {
    let place = WordPlace::enter();
    let status = tenta_device::plugin::ffi::guard(body);
    if place.outermost {
        let device = WORD_DEVICE.with(Cell::get);
        let noted = WORD_NOTED.with(Cell::take);
        if device != 0
            && !noted
            && status != Status::OK
            && status != Status::PARTIAL
            && let Ok(mut records) = RECORDS.lock()
        {
            records.set_none(device);
        }
    }
    status
}

/// The word has resolved device `raw`: its refusals are that device's.
pub(crate) fn set_current(raw: u64) {
    CURRENT.with(|current| current.set(raw));
    // the first device a word names is its subject's ([`word`])
    WORD_DEVICE.with(|device| {
        if device.get() == 0 {
            device.set(raw);
        }
    });
}

/// The records of the devices, in a fixed table: nothing is allocated to keep or to replace one.
struct Table([Option<(u64, DeviceRefusalRecord)>; DEVICE_SLOTS]);

impl Table {
    const fn new() -> Self {
        Self([None; DEVICE_SLOTS])
    }

    /// **Notes `refusal` on the device's record by the shared rule** (`DeviceRefusalRecord::note`: a refused word
    /// always sets the device's record, its own or `NONE`): in the device's slot, else a free one. A refusal that
    /// keeps the standing record ([`ReasonRule::KeepsStandingRecord`]) moves nothing. A refusal with no record of its
    /// own ([`ReasonRule::NoRecord`]) sets `NONE` where the device has a slot and takes none where it has not (there
    /// is nothing standing to clear). Answers `false` where a record that had to be written found no slot: **a
    /// device never takes another's slot**, so with every slot held by other devices the record is dropped and said
    /// ([`note`]), where it used to overwrite the device its handle fell on.
    fn note(&mut self, device: u64, refusal: &(impl BackendRefusal + ?Sized)) -> bool {
        let rule = refusal.reason_rule();
        if rule == ReasonRule::KeepsStandingRecord {
            return true;
        }
        let held = self
            .0
            .iter()
            .position(|entry| entry.is_some_and(|(raw, _)| raw == device));
        let slot = match (held, rule) {
            (Some(slot), _) => slot,
            (None, ReasonRule::NoRecord) => return true,
            (None, _) => match self.0.iter().position(Option::is_none) {
                Some(free) => free,
                None => return false,
            },
        };
        if let Some(entry) = self.0.get_mut(slot) {
            // the slot is the device's own or empty, by how it was chosen: never another device's
            debug_assert!(entry.is_none_or(|(raw, _)| raw == device));
            let mut record = match entry {
                Some((_, record)) => *record,
                None => DeviceRefusalRecord::new(),
            };
            record.note(refusal);
            *entry = Some((device, record));
        }
        true
    }

    /// Sets the device's record to `NONE` where it holds one: a refused word that noted nothing ([`word`]).
    fn set_none(&mut self, device: u64) {
        if let Some((_, record)) = self.0.iter_mut().flatten().find(|(raw, _)| *raw == device) {
            record.clear();
        }
    }

    /// The device's record, `NONE` when it has none.
    fn last(&self, device: u64) -> Reason {
        self.0
            .iter()
            .flatten()
            .find(|(raw, _)| *raw == device)
            .map_or_else(Reason::none, |(_, record)| record.last())
    }

    /// Forgets the device's record and gives its slot back.
    fn clear(&mut self, device: u64) {
        for entry in &mut self.0 {
            if entry.is_some_and(|(raw, _)| raw == device) {
                *entry = None;
            }
        }
    }
}

static RECORDS: Mutex<Table> = Mutex::new(Table::new());

/// The record device `device` answers: `NONE` when it has refused nothing since it opened.
pub(crate) fn last(device: u64) -> Reason {
    RECORDS
        .lock()
        .map_or_else(|_| Reason::none(), |records| records.last(device))
}

/// Forgets the record of device `device`: a device that has just opened or closed has refused nothing.
pub(crate) fn clear(device: u64) {
    if let Ok(mut records) = RECORDS.lock() {
        records.clear(device);
    }
}

/// The refusals that carried a record and were dropped because their word had named no device ([`note`]).
static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// The records [`note`] dropped on this thread: a test's own words, whatever other tests cross meanwhile.
    static DROPPED_HERE: Cell<u64> = const { Cell::new(0) };
}

/// How many records [`note`] has dropped on this thread: a card test reads it before and after its words.
#[cfg(test)]
pub(crate) fn dropped() -> u64 {
    DROPPED_HERE.with(Cell::get)
}

/// The kinds of dropped sentences said on stderr: at most this many, then silence.
const DROPPED_SAID: usize = 16;

/// The bytes of a dropped sentence that name its kind: up to its first `:` (`scratch_short: .. bytes=..` is one kind
/// whatever its figures), at most this many.
const KIND_BYTES: usize = 48;

/// A sentence's first bytes, kept on the stack: what [`say_dropped`] reads of a refusal without allocating.
struct Kind {
    bytes: [u8; KIND_BYTES],
    length: usize,
    ended: bool,
}

impl std::fmt::Write for Kind {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        for byte in text.bytes() {
            if self.ended || self.length == KIND_BYTES {
                break;
            }
            if byte == b':' {
                self.ended = true;
                break;
            }
            self.bytes[self.length] = byte;
            self.length += 1;
        }
        Ok(())
    }
}

/// **Says a dropped record on stderr the first time its kind is seen** (the path of a defect, never a serving one),
/// with the count of records dropped so far in the process. Nothing is allocated and no lock is taken: a kind is its
/// sentence up to the first `:`, hashed into one of [`DROPPED_SAID`] slots, so a defect whose sentences differ only in
/// their figures takes one slot and cannot silence the others.
fn say_dropped(refusal: &(impl BackendRefusal + ?Sized)) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAID: [AtomicU64; DROPPED_SAID] = [const { AtomicU64::new(0) }; DROPPED_SAID];
    let mut kind = Kind {
        bytes: [0; KIND_BYTES],
        length: 0,
        ended: false,
    };
    let _ = refusal.write_detail(&mut kind);
    // FNV-1a over the kind's bytes, never zero (zero is a free slot)
    let hash = kind.bytes[..kind.length]
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        })
        .max(1);
    for slot in &SAID {
        match slot.compare_exchange(0, hash, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                eprintln!(
                    "tenta-backend-nvidia refusal-record-dropped: a word refused \"{}\" before it named its device \
                     (dropped so far: {})",
                    String::from_utf8_lossy(&kind.bytes[..kind.length]),
                    DROPPED.load(Ordering::Relaxed)
                );
                return;
            }
            Err(held) if held == hash => return,
            Err(_) => {}
        }
    }
}

/// **The running word answers its device's record as none**: a word whose answer is a grant leaves no earlier word's
/// refusal standing for the host to read as its own (a reserve answered `OK` reads the record whatever it granted).
pub(crate) fn note_none() {
    let device = CURRENT.with(Cell::get);
    if device == 0 {
        return;
    }
    WORD_NOTED.with(|noted| noted.set(true));
    if let Ok(mut records) = RECORDS.lock() {
        records.set_none(device);
    }
}

/// Records `refusal` (this backend's or a graph's) on the device the running word resolved, if it is a reason.
pub(crate) fn note(refusal: &(impl BackendRefusal + ?Sized)) {
    let device = CURRENT.with(Cell::get);
    if device == 0 {
        // a refusal that carries a record, from a word that named no device: the record is lost, and the device's
        // last one stands for it. A word's defect (every word resolves its device before it can refuse this way),
        // counted and said once a distinct sentence (a few of them), so one benign case never hides the rest. Not an
        // assertion: a unit test crosses a refusal outside any word
        // a refusal that keeps the standing record carries none of its own, so it drops nothing
        if !matches!(
            refusal.reason_rule(),
            ReasonRule::NoRecord | ReasonRule::KeepsStandingRecord
        ) {
            DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            #[cfg(test)]
            DROPPED_HERE.with(|here| here.set(here.get() + 1));
            say_dropped(refusal);
        }
        return;
    }
    // the running word has dealt with its device's record (written it, set NONE, or deliberately kept it)
    WORD_NOTED.with(|noted| noted.set(true));
    let noted = RECORDS
        .lock()
        .map_or(true, |mut records| records.note(device, refusal));
    if !noted {
        // every slot is held by another device (more devices open at once than a process drives): the record is
        // dropped, not written over another device's
        DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        DROPPED_HERE.with(|here| here.set(here.get() + 1));
        say_dropped(refusal);
    }
}

impl BackendRefusal for NvidiaRefusal {
    fn class(&self) -> RefusalClass {
        self.refusal_class()
    }

    fn reason_rule(&self) -> ReasonRule {
        use NvidiaRefusal as R;
        match self {
            // The caller's: a handle, an order, a phase, a struct or a range it got wrong.
            R::UnknownHandle(_)
            | R::StaleGeneration { .. }
            | R::Identity(_)
            | R::NotAcceptingWork(_)
            | R::LifecycleOutOfOrder
            | R::MalformedStruct(_)
            | R::InvalidCall(_)
            | R::Empty
            | R::NothingInFlight
            | R::IdentityUnrepresentable(_)
            | R::OutOfRange
            // a range or a count the caller got wrong, not a limit of the device
            | R::TooLarge
            | R::TicketCancelled(_) => ReasonRule::NoRecord,
            // a poisoned load keeps the record of the refusal that poisoned it
            R::ModelLoadPoisoned => ReasonRule::KeepsStandingRecord,
            // A `BUSY` that is not room: what the caller or a step still holds, the verify lanes, a pass still pending. It
            // records OTHER, so the host's reading of the last record after a `BUSY` never finds an earlier word's MEMORY
            // there and waits for room that is not what stands in the way.
            R::StillHeld(_)
            | R::StillHeldResource(_)
            | R::DeviceAllocationLive { .. }
            | R::DrafterLent { .. }
            | R::StepInFlight(_)
            | R::ChainedPicksAbsent
            | R::SeatInUse(_)
            | R::VerifyLanesFull { .. }
            | R::VerifyPassesPending { .. }
            | R::VerifyStaged { .. }
            | R::VerifyUndrafted { .. } => ReasonRule::Fixed(Reason::OTHER),
            // Memory the card or the pool does not have.
            R::AllocationBeyondCard
            | R::OutOfDeviceMemory
            | R::LoadPeakShort { .. }
            | R::HostArenaShort { .. }
            | R::ScratchShort { .. }
            // the detail carries `bytes_short=<N>`, which the host's room road reads
            | R::PoolBlocksShort { .. }
            | R::AllocationRowsFull
            // a record of `P` a seat needs: the detail is `records-short bytes=<N> need=ring|state`, which the host's room
            // road reads
            | R::RecordsShort { .. }
            | R::TowerRegionExhausted { .. }
            // the shared pool manager's room, its sentence naming what is short
            | R::PoolShort { .. }
            // a shortage met inside a step's body, after its seats moved: the room or records road's own record (`PARTIAL`)
            | R::BusyAfterEffect(AfterEffect::Room { .. } | AfterEffect::Records { .. })
            | R::PoolNeverHolds(_) => ReasonRule::Fixed(Reason::MEMORY),
            // A rule of this backend's drafters: its sentence says the drafter must be loaded again.
            R::DrafterImageGivenBack => ReasonRule::Fixed(Reason::OTHER),
            // A seat a compaction left inconsistent: its sentence says to release it, and it is never read as memory.
            R::SeatPoisoned => ReasonRule::Fixed(Reason::OTHER),
            // Ids no room cures: a seat that ends gives one back, so it is never read as memory.
            R::SeatIdsExhausted => ReasonRule::Fixed(Reason::OTHER),
            // Every state page held by a seat (the acquire contract's wait on a slot): a seat's retire or a request's end
            // frees one, no room cures it, so it is never read as memory.
            // a wait on a slot met inside a step's body keeps the acquire contract's record
            R::StatePagesDry | R::BusyAfterEffect(AfterEffect::StatePages) => ReasonRule::Fixed(Reason::OTHER),
            // The staged request holding the room a state page lacks (the acquire contract's wait on a slot, decision 9):
            // nothing idle gives it, so it is never read as memory; inside a body it keeps the same record
            R::StagedRequestHolds | R::BusyAfterEffect(AfterEffect::StagedRequest) => {
                ReasonRule::Fixed(Reason::OTHER)
            }
            // A limit of the pool's geometry: no room cures it, so it is never read as memory.
            R::PoolPastTheAddressable { .. } => ReasonRule::Fixed(Reason::OTHER),
            // The caller's voice input: OTHER whatever its sentence says.
            R::SpeechInputRefused(_) => ReasonRule::Fixed(Reason::OTHER),
            // An image no room lands: its sentence says why, and it is never read as memory.
            R::ImportMissed(_) => ReasonRule::Fixed(Reason::OTHER),
            // A rule of the manifest, the engine, the card or the call's content: its sentence says which.
            R::PlacementUnanswered(_)
            | R::NotComputed(_)
            | R::ModelManifest(_)
            | R::ArtifactHashMismatch
            | R::ModelChunkMismatch { .. }
            | R::VerifyNotPlanned
            | R::PrefillRowsPartial(_)
            | R::BusyAfterEffect(AfterEffect::Busy)
            | R::CardHeldElsewhere
            | R::Driver { .. } => ReasonRule::Worded(Reason::OTHER),
        }
    }

    fn write_detail(&self, out: &mut dyn std::fmt::Write) -> std::fmt::Result {
        write!(out, "{self}")
    }
}

/// A graph refusal's facts. A graph load that the backend's own state refused (`Backend`) was recorded where that
/// refusal crossed, so it records nothing here; a `BUSY` that a run of the load holds is the caller's timing, every other
/// `BUSY` is room the card did not have.
impl BackendRefusal for NvidiaGraphError {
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
            Self::Backend(class) => *class,
            Self::Device(_) => RefusalClass::DeviceLost,
        }
    }

    fn reason_rule(&self) -> ReasonRule {
        match self {
            Self::Invalid(_) | Self::Denied | Self::AlreadyReleased => ReasonRule::NoRecord,
            // the backend's refusal it wraps was recorded where it crossed (`NvidiaGraphError::backend`): this one
            // only repeats it, so it keeps that record (a room `BUSY`'s memory record among them) and never clears it
            Self::Backend(_) => ReasonRule::KeepsStandingRecord,
            Self::Busy(why) if why.starts_with("a run holds") => ReasonRule::NoRecord,
            Self::Busy(_) => ReasonRule::Fixed(Reason::MEMORY),
            Self::Unsupported(_) => ReasonRule::Worded(Reason::OTHER),
            Self::Admission(_) | Self::Leaf(_) | Self::Device(_) => {
                ReasonRule::Fixed(Reason::OTHER)
            }
        }
    }

    fn write_detail(&self, out: &mut dyn std::fmt::Write) -> std::fmt::Result {
        match self {
            Self::Unsupported(why) => out.write_str(why),
            Self::Busy(why) => write!(out, "the graph load has no room: {why}"),
            Self::Admission(_) | Self::Leaf(_) | Self::Device(_) => write!(out, "{self:?}"),
            // a caller's error records nothing, so its sentence is never asked for
            Self::Invalid(_) | Self::Denied | Self::AlreadyReleased | Self::Backend(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::refusal::record_of;

    /// **A refusal of the backend records its rule and its own sentence; a caller's error records nothing.** A card
    /// that has no room, a range past what an allocation holds and a pool of state pages that is dry are memory; a
    /// profile no kernel reads is named by its words (an encoding); a stale handle, an unknown handle and a draining
    /// phase are not reasons.
    ///
    /// **Mutation.** Record a caller's error, or read every worded variant as `OTHER`: a row fails.
    #[test]
    fn a_refusal_names_its_rule_and_a_callers_error_names_none() {
        let code = |refusal: NvidiaRefusal| record_of(&refusal).map(|record| record.code);
        assert_eq!(code(NvidiaRefusal::OutOfDeviceMemory), Some(Reason::MEMORY));
        assert_eq!(
            code(NvidiaRefusal::AllocationBeyondCard),
            Some(Reason::MEMORY)
        );
        assert_eq!(code(NvidiaRefusal::TooLarge), None);
        assert_eq!(code(NvidiaRefusal::StatePagesDry), Some(Reason::OTHER));
        assert_eq!(
            code(NvidiaRefusal::NotComputed(
                "the destination encoding 77 is not read by any kernel".to_owned()
            )),
            Some(Reason::UNSUPPORTED_ENCODING)
        );
        assert_eq!(
            code(NvidiaRefusal::ModelManifest(
                "the layer width 7 is not a multiple of the group".to_owned()
            )),
            Some(Reason::UNSUPPORTED_WIDTH)
        );
        assert_eq!(
            code(NvidiaRefusal::ModelManifest(
                "an RMS epsilon of NaN is not finite and positive".to_owned()
            )),
            Some(Reason::OTHER)
        );
        assert_eq!(
            code(NvidiaRefusal::Driver {
                call: "launch",
                code: 700
            }),
            Some(Reason::OTHER)
        );
        assert_eq!(
            code(NvidiaRefusal::StaleGeneration {
                expected: 1,
                observed: 2
            }),
            None
        );
        assert_eq!(
            code(NvidiaRefusal::UnknownHandle(
                crate::plugin::error::NvidiaHandleKind::Device
            )),
            None
        );
        assert_eq!(code(NvidiaRefusal::LifecycleOutOfOrder), None);
        assert_eq!(code(NvidiaRefusal::ModelLoadPoisoned), None);
        // a `BUSY` that is not room records OTHER, never nothing: the host reads the last record after a `BUSY`
        assert_eq!(
            code(NvidiaRefusal::SeatInUse("holds positions")),
            Some(Reason::OTHER)
        );
        assert_eq!(
            code(NvidiaRefusal::StepInFlight("one plain step")),
            Some(Reason::OTHER)
        );
        // (ABI 70: the host latches the model on this whole sentence, so it crosses uncut)
        assert_eq!(code(NvidiaRefusal::ChainedPicksAbsent), Some(Reason::OTHER));
        assert_eq!(
            NvidiaRefusal::ChainedPicksAbsent.to_string(),
            tenta_device::plugin::repr::CHAINED_PICKS_ABSENT
        );
        assert_eq!(
            code(NvidiaRefusal::VerifyLanesFull { lanes: 3 }),
            Some(Reason::OTHER)
        );
        // an attach after a detach, of a drafter whose image was given back at its first attach: `INVALID`, and a
        // record whose whole sentence (uncut) says the drafter must be loaded again
        let given_back = NvidiaRefusal::DrafterImageGivenBack;
        assert_eq!(
            given_back.status(),
            tenta_device::plugin::status::Status::INVALID
        );
        let sentence = given_back.to_string();
        assert!(
            sentence.starts_with("drafter-image-given-back")
                && sentence.contains("released and loaded again"),
            "{sentence}"
        );
        let record = record_of(&given_back).expect("a reason");
        assert_eq!(record.code, Reason::OTHER);
        assert_eq!(
            &record.detail[..record.detail_len as usize],
            sentence.as_bytes(),
            "the whole sentence, uncut"
        );
    }

    /// **The detail is the refusal's own sentence, cut at a character boundary at 256 bytes, zero after, and the
    /// record is one the host admits.** A sentence of two-byte characters whose 256th byte falls inside a character
    /// keeps 255 bytes; a short sentence is whole.
    ///
    /// **Mutation.** Cut at 256 bytes regardless of the boundary, or copy past the text: `admit` refuses the record,
    /// or the length is 256.
    #[test]
    fn the_detail_is_cut_at_a_character_boundary_and_admitted() {
        let refusal = NvidiaRefusal::ModelManifest(format!("x{}", "é".repeat(300)));
        let sentence = refusal.to_string();
        assert!(!sentence.is_char_boundary(Reason::DETAIL_BYTES));
        let kept = Reason::DETAIL_BYTES - 1;
        let record = record_of(&refusal).expect("a manifest refusal is a reason");
        assert_eq!(record.detail_len as usize, kept);
        assert_eq!(record.text(), sentence.get(..kept));
        assert!(
            record
                .detail
                .get(kept..)
                .is_some_and(|tail| tail.iter().all(|&byte| byte == 0))
        );
        assert!(record.admit().is_ok(), "{:?}", record.admit());
        let short = record_of(&NvidiaRefusal::OutOfDeviceMemory).expect("a reason");
        assert_eq!(short.text(), Some("the card has no room for it"));
        assert!(short.admit().is_ok());
    }

    /// **A device keeps its own record: a refusal on one card does not touch another's, a clear forgets it, and
    /// the table never grows past its slots.**
    ///
    /// **Mutation.** Key the record by anything but the device, or skip the clear: a row fails.
    #[test]
    fn each_device_keeps_its_own_last_refusal() {
        let (a, b) = (0x7001_u64, 0x7002_u64);
        clear(a);
        clear(b);
        assert_eq!(last(a).code, Reason::NONE);
        set_current(a);
        note(&NvidiaRefusal::OutOfDeviceMemory);
        set_current(b);
        note(&NvidiaRefusal::NotComputed("an encoding".to_owned()));
        assert_eq!(last(a).code, Reason::MEMORY);
        assert_eq!(last(b).code, Reason::UNSUPPORTED_ENCODING);
        // a refusal that keeps the standing record moves nothing; a caller's error sets its own device's to NONE
        // and no other's
        note(&NvidiaRefusal::ModelLoadPoisoned);
        assert_eq!(last(b).code, Reason::UNSUPPORTED_ENCODING);
        note(&NvidiaRefusal::LifecycleOutOfOrder);
        assert_eq!(last(b).code, Reason::NONE);
        assert_eq!(last(a).code, Reason::MEMORY);
        note(&NvidiaRefusal::NotComputed("an encoding".to_owned()));
        forget_current();
        note(&NvidiaRefusal::AllocationBeyondCard);
        assert_eq!(last(a).text(), Some("the card has no room for it"));
        set_current(a);
        note(&NvidiaRefusal::NotComputed("an encoding".to_owned()));
        assert_eq!(
            last(a).code,
            Reason::UNSUPPORTED_ENCODING,
            "the next refusal replaces the device's record"
        );
        clear(a);
        assert_eq!(last(a).code, Reason::NONE);
        assert_eq!(last(b).code, Reason::UNSUPPORTED_ENCODING);
        clear(b);
    }

    /// **A device that is cleared gives its slot back, so the table holds every device that is live at once**: with
    /// every slot taken, a cleared device's slot takes the next device and no other device loses its record.
    ///
    /// **Mutation.** Leave the cleared slot taken, or let a full table overwrite the first slot: a record is lost.
    #[test]
    fn a_cleared_device_gives_its_slot_back() {
        let mut table = Table::new();
        let devices: Vec<u64> = (0..DEVICE_SLOTS as u64)
            .map(|index| 0x7100 + index)
            .collect();
        let memory = NvidiaRefusal::OutOfDeviceMemory;
        for device in &devices {
            table.note(*device, &memory);
        }
        let leaving = devices[5];
        table.clear(leaving);
        let joining = 0x7200_u64;
        table.note(joining, &memory);
        for device in devices.iter().filter(|device| **device != leaving) {
            assert_eq!(
                table.last(*device).code,
                Reason::MEMORY,
                "device {device:#x}"
            );
        }
        assert_eq!(table.last(joining).code, Reason::MEMORY);
        assert_eq!(table.last(leaving).code, Reason::NONE);
    }

    /// **A refused word that named its device and noted nothing sets the device's record to `NONE`** ([`word`]): a
    /// bare refusal status after the handle is resolved no longer leaves an earlier word's sentence standing. A word
    /// that noted its refusal keeps its record; one whose refusal keeps the standing record keeps that; an answer
    /// (`OK`, `PARTIAL`) and a word that refused before it named a device set nothing; a word starts with no device
    /// and leaves none, a panic included; and a word answered through another word is one word.
    ///
    /// **Mutation.** Drop the `set_none` in `word`: the first assertion reads the earlier word's memory record.
    #[test]
    fn a_refused_word_that_named_its_device_sets_its_record() {
        let device = 0x7501_u64;
        let stale = || {
            clear(device);
            set_current(device);
            note(&NvidiaRefusal::OutOfDeviceMemory);
            forget_current();
            assert_eq!(last(device).code, Reason::MEMORY);
        };
        for bare in [Status::INVALID, Status::BUSY, Status::UNSUPPORTED] {
            stale();
            let answered = word(|| {
                set_current(device);
                bare
            });
            assert_eq!(answered, bare);
            assert_eq!(last(device).code, Reason::NONE, "{bare:?} sets NONE");
            assert_eq!(current(), 0, "the word's device is forgotten");
        }
        // a word that noted its refusal keeps what it wrote
        stale();
        word(|| {
            set_current(device);
            NvidiaRefusal::NotComputed("an encoding".to_owned()).cross()
        });
        assert_eq!(last(device).code, Reason::UNSUPPORTED_ENCODING);
        // a refusal that keeps the standing record keeps it
        stale();
        word(|| {
            set_current(device);
            NvidiaRefusal::ModelLoadPoisoned.cross()
        });
        assert_eq!(last(device).code, Reason::MEMORY);
        // an answer sets nothing
        for answered in [Status::OK, Status::PARTIAL] {
            stale();
            word(|| {
                set_current(device);
                answered
            });
            assert_eq!(
                last(device).code,
                Reason::MEMORY,
                "{answered:?} is no refusal"
            );
        }
        // a word that refused before it named a device sets nothing, and inherits no device from the thread
        stale();
        set_current(device);
        assert_eq!(word(|| Status::INVALID), Status::INVALID);
        assert_eq!(
            last(device).code,
            Reason::MEMORY,
            "no device was named by this word"
        );
        // a panic after the device is named is a refused word, and the device is forgotten
        stale();
        let panicked = word(|| {
            set_current(device);
            std::panic::resume_unwind(Box::new("a word's panic"))
        });
        assert_eq!(panicked, Status::PANIC);
        assert_eq!(last(device).code, Reason::NONE);
        assert_eq!(current(), 0);
        // **a word of two devices sets NONE on the first it named**, its subject's, whose record the host reads
        let lent = 0x7502_u64;
        stale();
        clear(lent);
        set_current(lent);
        note(&NvidiaRefusal::OutOfDeviceMemory);
        forget_current();
        word(|| {
            set_current(device);
            set_current(lent);
            Status::INVALID
        });
        assert_eq!(last(device).code, Reason::NONE, "the subject's record");
        assert_eq!(
            last(lent).code,
            Reason::MEMORY,
            "the lent model's record is not this word's to clear"
        );
        // and a refusal it NOTES lands on the device named last before it, the one whose resource refused
        stale();
        word(|| {
            set_current(device);
            set_current(lent);
            NvidiaRefusal::NotComputed("an encoding".to_owned()).cross()
        });
        assert_eq!(last(lent).code, Reason::UNSUPPORTED_ENCODING);
        assert_eq!(
            last(device).code,
            Reason::MEMORY,
            "left as it was by a word that noted"
        );
        clear(lent);
        // a word answered through another word is one word: the inner one does not forget the outer's device
        stale();
        word(|| {
            set_current(device);
            assert_eq!(word(|| Status::OK), Status::OK);
            assert_eq!(current(), device, "the inner word left the outer's device");
            Status::INVALID
        });
        assert_eq!(last(device).code, Reason::NONE);
        clear(device);
    }

    /// **A device never takes another's slot, and a caller's error takes none.** With every slot held, a further
    /// device's record is not written (the note answers `false`, which the word says on stderr) and every other
    /// device keeps its own, where the record used to be written over the device its handle fell on. A caller's
    /// error on a device with no slot takes none (there is nothing standing to clear), so it cannot fill the table.
    ///
    /// **Mutation.** Let a full table write on `device % DEVICE_SLOTS`: device `0x7100 + 0x7300 % 32` reads the
    /// newcomer's record.
    #[test]
    fn a_full_table_drops_a_record_and_never_overwrites_another_devices() {
        let mut table = Table::new();
        let devices: Vec<u64> = (0..DEVICE_SLOTS as u64)
            .map(|index| 0x7100 + index)
            .collect();
        // a caller's error on a device with no slot takes none: the table stays empty
        assert!(table.note(0x7400, &NvidiaRefusal::LifecycleOutOfOrder));
        assert!(table.0.iter().all(Option::is_none));
        let memory = NvidiaRefusal::OutOfDeviceMemory;
        for device in &devices {
            assert!(table.note(*device, &memory));
        }
        let late = 0x7300_u64;
        assert!(
            !table.note(late, &NvidiaRefusal::NotComputed("an encoding".to_owned())),
            "no slot: the record is dropped"
        );
        assert_eq!(table.last(late).code, Reason::NONE);
        for device in &devices {
            assert_eq!(
                table.last(*device).code,
                Reason::MEMORY,
                "device {device:#x}"
            );
        }
        // a caller's error and a kept record on the slotless device change nothing either
        assert!(table.note(late, &NvidiaRefusal::LifecycleOutOfOrder));
        assert!(table.note(late, &NvidiaRefusal::ModelLoadPoisoned));
        for device in &devices {
            assert_eq!(
                table.last(*device).code,
                Reason::MEMORY,
                "device {device:#x}"
            );
        }
    }
}
