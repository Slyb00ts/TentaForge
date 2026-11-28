// =============================================================================
// File: refusal.rs
// Description: The one refusal layer every backend answers through (ADR-0069 step 1): the
//              refusal classes and the status each crosses as, the classifier rules over an
//              engine's `io::Error`, and the group 39 record (ABI 42 `RefusalReason`) a device
//              keeps of its last refusal, written into a fixed buffer with nothing allocated.
// Example: let status = refusal.class().status(); record.note(&refusal);
// =============================================================================

//! A backend supplies the **facts** of its own refusals and nothing else: for each of its typed
//! refusals, its [`RefusalClass`], its [`ReasonRule`] and its sentence ([`BackendRefusal`]). What
//! a class crosses as, what an engine's `io::Error` says by its kind and operating-system error,
//! which words of a sentence name which group 39 code, how a detail is cut to the record's buffer,
//! and the record a device keeps ([`DeviceRefusalRecord`]) are written here, once.
//!
//! The rules were AMD's (`backends/amd/src/plugin/error.rs` and `reason.rs` as of 2026-11-18) and
//! moved with no change on AMD: its status and group 39 record of every refusal are pinned by its
//! golden table (`refusal_golden_tests`). The other backends adopt this layer in their own
//! sessions; their own classes ([`RefusalClass::Unsupported`], [`RefusalClass::AlreadyReleased`],
//! [`RefusalClass::Cancelled`]) are here already.

use crate::plugin::repr::RefusalReasonRepr as Reason;
use crate::plugin::status::Status;
use std::fmt;
use std::io;

/// **The class of a refusal**: what it promises the host, and the one status it crosses as
/// ([`Self::status`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefusalClass {
    /// **The ordinary `BUSY` (ADR-0023): done with no effect.** The host asks the same word again
    /// (at the next round boundary, after a swap, or until its drain bound), and the retried word
    /// answers what a first roomy try answers, bit for bit. So before one:
    ///
    /// * **nothing of any row is written**: no key, value or recurrent state, no fold settled, no
    ///   seat's position advanced, no drafter ring taken or appended to, no seat left
    ///   verify-pending, no ticket minted, no seat's state cleared;
    /// * **what may stay done moves no bit of any row**: earlier words' work settled, room made
    ///   (extents backed, blocks copied to a host store with the copies finished before any table
    ///   row is rewritten), blocks mapped for rows a retry maps again as nothing new, resources
    ///   taken zeroed for earlier seats of the word, idempotent notes;
    /// * **a word that cannot keep that answers otherwise**: [`Self::Partial`] once a part of it
    ///   was written ([`Self::after_a_written_part`], [`Self::of_a_word_over_parts`]).
    ///
    /// A backend's own list of what it leaves is on its refusal type (AMD's: the `status` of its
    /// refusal enum, `backends/amd/src/plugin/error.rs`). A lease still outstanding, which clears by waiting, is this
    /// class too.
    Busy,
    /// **A terminal `BUSY`**: a repeated execution whose completion was already observed
    /// (ADR-0023). It crosses as `BUSY` and is never retried.
    TerminalBusy,
    /// **`INVALID`, by name**: the call is the caller's to change, nothing was submitted and
    /// nothing is fenced.
    Invalid,
    /// **`PARTIAL`**: a word that wrote something (a pass of a prompt, a group or chunk of a
    /// batched prefill) and then failed; the host abandons every seat it named. It is never read
    /// as the ordinary `BUSY` that moved nothing, whatever the pool holds. **Its group 39 record
    /// says why the request is answered**: a shortage (`MEMORY`) or one of `acquire_seat`'s waits
    /// that last as long as a request (`OTHER`, the whole sentence: a slot of a pool, the staged
    /// request) makes the cut one for room, answered "not now" (the request is given up and fits
    /// when asked again); any other record, or none, is the backend's refusal in its own words.
    Partial,
    /// **`DEVICE_LOST`**: the device, or a model whose parts no longer hold one state, is fenced.
    DeviceLost,
    /// **`DRAINING`**: the phase takes no work of this kind.
    Draining,
    /// **`VERSION_MISMATCH`**: a struct crossed with a size or version this build does not define.
    VersionMismatch,
    /// **`DENIED`**: a security context or tenant that is not the device's.
    Denied,
    /// **`STALE_GENERATION`**: a handle of an incarnation that is gone.
    StaleGeneration,
    /// **`UNSUPPORTED`**: only where a word may answer it (a graph load the backend does not run,
    /// a required plan role it does not compute); chapter 34 refuses it for an activated path.
    Unsupported,
    /// **`ALREADY_RELEASED`**: a handle released twice.
    AlreadyReleased,
    /// **`CANCELLED`**: the operation was cancelled.
    Cancelled,
}

/// **What a word over several parts answers for a refusal** ([`RefusalClass::after_a_written_part`],
/// [`RefusalClass::of_a_word_over_parts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartAnswer {
    /// The refusal crosses as it is.
    AsRefused,
    /// The word answers `PARTIAL`, naming the refusal in its sentence.
    Partial,
}

impl RefusalClass {
    /// Every class, in a fixed order.
    pub const ALL: [Self; 12] = [
        Self::Busy,
        Self::TerminalBusy,
        Self::Invalid,
        Self::Partial,
        Self::DeviceLost,
        Self::Draining,
        Self::VersionMismatch,
        Self::Denied,
        Self::StaleGeneration,
        Self::Unsupported,
        Self::AlreadyReleased,
        Self::Cancelled,
    ];

    /// **The one status map**: the status a refusal of this class crosses as.
    #[must_use]
    pub const fn status(self) -> Status {
        match self {
            Self::Busy | Self::TerminalBusy => Status::BUSY,
            Self::Invalid => Status::INVALID,
            Self::Partial => Status::PARTIAL,
            Self::DeviceLost => Status::DEVICE_LOST,
            Self::Draining => Status::DRAINING,
            Self::VersionMismatch => Status::VERSION_MISMATCH,
            Self::Denied => Status::DENIED,
            Self::StaleGeneration => Status::STALE_GENERATION,
            Self::Unsupported => Status::UNSUPPORTED,
            Self::AlreadyReleased => Status::ALREADY_RELEASED,
            Self::Cancelled => Status::CANCELLED,
        }
    }

    /// **A refusal met after a part of the word was written** (a prompt of several passes whose
    /// later pass refused): the word moved its seat, so it answers `PARTIAL` whatever the refusal
    /// was, never the ordinary `BUSY` that promises nothing moved; a lost device stays one.
    #[must_use]
    pub const fn after_a_written_part(self) -> PartAnswer {
        match self {
            Self::DeviceLost => PartAnswer::AsRefused,
            _ => PartAnswer::Partial,
        }
    }

    /// **A refusal of one part of a word over several seats' parts** (a batched prefill's group or
    /// chunk, ADR-0058 amendment): before any part `ran`, a `BUSY` crosses as it is (nothing
    /// moved); a refusal already `PARTIAL` is kept; anything else, a fault inside a dispatch
    /// included, or any refusal once a part ran, makes the word `PARTIAL`.
    #[must_use]
    pub const fn of_a_word_over_parts(self, ran: bool) -> PartAnswer {
        match self {
            Self::Busy | Self::TerminalBusy if !ran => PartAnswer::AsRefused,
            Self::Partial => PartAnswer::AsRefused,
            _ => PartAnswer::Partial,
        }
    }
}

/// **How a refusal's group 39 code is found.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasonRule {
    /// The caller's error (a handle, an order, a phase, a struct, a seat it still holds): it says
    /// nothing about the device or the model, so it has no record of its own and **sets the
    /// device's record to `NONE`** ([`DeviceRefusalRecord::note`]): the record is always the last
    /// refused word's, never an older word's sentence standing for this one.
    NoRecord,
    /// **The layer's one exemption: a refusal that keeps the standing record.** It has no record of
    /// its own and only repeats a refusal the device already recorded (a poisoned load, refused for
    /// every word after the refusal that poisoned it), so noting it leaves the device's record as
    /// it was: the record keeps naming the refusal that is still the reason.
    KeepsStandingRecord,
    /// The refusal names its rule itself: this code.
    Fixed(u32),
    /// The refusal carries an engine's, a manifest's or a card's sentence: the code its words name
    /// ([`code_of_words`], over the **whole** sentence, not only the 256 bytes the record keeps of
    /// it), else this fallback.
    Worded(u32),
}

/// **The facts a backend supplies about one of its refusals.** Everything else (the status, the
/// record, the detail's cut) is this module's.
pub trait BackendRefusal {
    /// The refusal's class, and so its status.
    fn class(&self) -> RefusalClass;
    /// How its group 39 code is found.
    fn reason_rule(&self) -> ReasonRule;
    /// Its sentence, written piece by piece into `out`: the record's fixed buffer beside the word
    /// scanner, which reads the whole sentence while the buffer keeps what fits.
    ///
    /// # Errors
    /// What `out` answers.
    fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result;
}

/// **The refusal's own record**, or `None` for a refusal that has none: a caller's error
/// ([`ReasonRule::NoRecord`]) or one that keeps the standing record
/// ([`ReasonRule::KeepsStandingRecord`]). Nothing is allocated.
#[must_use]
pub fn record_of<R: BackendRefusal + ?Sized>(refusal: &R) -> Option<Reason> {
    let rule = refusal.reason_rule();
    if matches!(rule, ReasonRule::NoRecord | ReasonRule::KeepsStandingRecord) {
        return None;
    }
    let mut written = Written::new();
    // The writer answers `Ok` to the end of the sentence, so the words are read whole; the
    // buffer keeps what fits of it.
    let _ = refusal.write_detail(&mut written);
    let code = match rule {
        ReasonRule::Fixed(code) => code,
        ReasonRule::Worded(fallback) => written.words.code(fallback),
        ReasonRule::NoRecord | ReasonRule::KeepsStandingRecord => return None,
    };
    Some(written.detail.into_record(code))
}

/// **A record of `code` with `sentence`**, for a refusal whose code is known (a backend's own
/// rule for a sentence it builds).
#[must_use]
pub fn record_with(code: u32, sentence: &dyn fmt::Display) -> Reason {
    Detail::of(sentence).into_record(code)
}

/// **A record of the code `sentence`'s words name, else `fallback`**, for a refusal that is not
/// a typed one (a precision plan's or a tensor placement's `UNSUPPORTED` answer).
#[must_use]
pub fn record_of_text(fallback: u32, sentence: &dyn fmt::Display) -> Reason {
    use fmt::Write as _;
    let mut written = Written::new();
    let _ = write!(written, "{sentence}");
    let code = written.words.code(fallback);
    written.detail.into_record(code)
}

/// **The closed code the words of a sentence name**, or `fallback`. Memory first (a driver's
/// `ENOMEM` reads "Cannot allocate memory"), then a head width, an encoding, a width and a format
/// ([`WORD_RULES`]). The matrix-unit self-test and the layout probe are never read off words: a
/// backend that runs them records them with [`ReasonRule::Fixed`].
#[must_use]
pub fn code_of_words(text: &str, fallback: u32) -> u32 {
    let mut words = Words::new();
    words.read(text.as_bytes());
    words.code(fallback)
}

/// **The words a code is read off, in the order the codes are tried**: the first rule with a word
/// in the sentence names its code.
const WORD_RULES: [(&[&str], u32); 5] = [
    (
        &["memory", "budget", "does not fit", "exceed"],
        Reason::MEMORY,
    ),
    (
        &["head width", "head dimension", "head_dim"],
        Reason::HEAD_WIDTH,
    ),
    (&["encoding", "encoded"], Reason::UNSUPPORTED_ENCODING),
    (&["width"], Reason::UNSUPPORTED_WIDTH),
    (&["format", "quantization"], Reason::UNSUPPORTED_FORMAT),
];

/// The longest word of [`WORD_RULES`], in bytes: what the scanner keeps of the stream behind it.
const LONGEST_WORD: usize = 14;

/// **The words of a sentence read as it is written**, piece by piece and past any buffer's cut:
/// the last [`LONGEST_WORD`] bytes of the stream and which rules' words were seen (ASCII letters
/// compared without case, a word found across two pieces too); nothing allocated.
struct Words {
    tail: [u8; LONGEST_WORD],
    filled: usize,
    seen: [bool; WORD_RULES.len()],
}

impl Words {
    const fn new() -> Self {
        Self {
            tail: [0; LONGEST_WORD],
            filled: 0,
            seen: [false; WORD_RULES.len()],
        }
    }

    fn read(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.tail.rotate_left(1);
            if let Some(last) = self.tail.last_mut() {
                *last = byte;
            }
            self.filled = (self.filled + 1).min(LONGEST_WORD);
            let (tail, filled) = (&self.tail, self.filled);
            for (seen, (words, _)) in self.seen.iter_mut().zip(WORD_RULES.iter()) {
                if *seen {
                    continue;
                }
                *seen = words.iter().any(|word| {
                    let word = word.as_bytes();
                    word.len() <= filled
                        && LONGEST_WORD
                            .checked_sub(word.len())
                            .and_then(|start| tail.get(start..))
                            .is_some_and(|ending| ending.eq_ignore_ascii_case(word))
                });
            }
        }
    }

    fn code(&self, fallback: u32) -> u32 {
        WORD_RULES
            .iter()
            .zip(self.seen)
            .find_map(|((_, code), seen)| seen.then_some(*code))
            .unwrap_or(fallback)
    }
}

/// **A sentence written into the record's buffer and read by the word scanner at once**: the
/// buffer keeps what fits and takes nothing after its first cut piece, the scanner reads every
/// piece, and the writer answers `Ok` to the end of the sentence.
struct Written {
    detail: Detail,
    detail_closed: bool,
    words: Words,
}

impl Written {
    const fn new() -> Self {
        Self {
            detail: Detail::empty(),
            detail_closed: false,
            words: Words::new(),
        }
    }
}

impl fmt::Write for Written {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.words.read(text.as_bytes());
        if !self.detail_closed && self.detail.write_str(text).is_err() {
            // a piece cut short ends the kept detail: a later piece must not follow a
            // character that was left out
            self.detail_closed = true;
        }
        Ok(())
    }
}

/// Whether `word` occurs in `text`, ASCII letters compared without case; nothing allocated.
#[must_use]
pub fn names_word(text: &str, word: &str) -> bool {
    let (haystack, needle) = (text.as_bytes(), word.as_bytes());
    needle.is_empty()
        || haystack
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
}

/// **A device's group 39 record** (ABI 42): one fixed [`Reason`], `NONE` from the device's open,
/// set by every refused word noted on it: the refusal's own record, or `NONE` for a refusal that
/// has none, but for a refusal that keeps the standing record
/// ([`ReasonRule::KeepsStandingRecord`]). Noting a refusal allocates nothing: the sentence is
/// written straight into the record's buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRefusalRecord {
    last: Reason,
}

impl Default for DeviceRefusalRecord {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceRefusalRecord {
    /// The record of a device that refused nothing (`NONE`, no detail).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last: Reason {
                struct_size: std::mem::size_of::<Reason>(),
                code: Reason::NONE,
                detail_len: 0,
                detail: [0; Reason::DETAIL_BYTES],
            },
        }
    }

    /// What `get_refusal_reason` answers: the last refusal's record, or `NONE`.
    #[must_use]
    pub const fn last(&self) -> Reason {
        self.last
    }

    /// **Sets the record for a refused word**, whatever its class: the refusal's own record
    /// ([`record_of`]), or `NONE` for a caller's error ([`ReasonRule::NoRecord`]), so the record is
    /// always the last refused word's and nothing stale is read or relayed after it. A refusal that
    /// keeps the standing record ([`ReasonRule::KeepsStandingRecord`]) leaves it as it was.
    /// Answers whether the refusal's own record was written (`false` where it set `NONE` or kept
    /// the standing record).
    pub fn note<R: BackendRefusal + ?Sized>(&mut self, refusal: &R) -> bool {
        if refusal.reason_rule() == ReasonRule::KeepsStandingRecord {
            return false;
        }
        match record_of(refusal) {
            Some(record) => {
                self.last = record;
                true
            }
            None => {
                self.clear();
                false
            }
        }
    }

    /// Records a refusal that is not a typed one by its words ([`record_of_text`]).
    pub fn note_text(&mut self, fallback: u32, sentence: &dyn fmt::Display) {
        self.last = record_of_text(fallback, sentence);
    }

    /// Records `code` with `sentence` ([`record_with`]), for an answer that is not a refusal of
    /// a word (a pool that shrank under the card).
    pub fn note_code(&mut self, code: u32, sentence: &dyn fmt::Display) {
        self.last = record_with(code, sentence);
    }

    /// Back to `NONE`, as at the device's open.
    pub fn clear(&mut self) {
        *self = Self::new();
    }
}

// ---- what an engine's `io::Error` says by its kind and its OS error -----------------------------

/// **The OS's own "no memory" codes**: `ENOMEM` (12) on every Unix (Linux and Darwin alike); on
/// Windows `ERROR_NOT_ENOUGH_MEMORY` (8) and `ERROR_OUTOFMEMORY` (14), where 12 is
/// `ERROR_INVALID_ACCESS`. A raw number means nothing without its platform.
#[cfg(unix)]
const OUT_OF_MEMORY_CODES: &[i32] = &[12];
#[cfg(windows)]
const OUT_OF_MEMORY_CODES: &[i32] = &[8, 14];
#[cfg(not(any(unix, windows)))]
const OUT_OF_MEMORY_CODES: &[i32] = &[];

/// **Whether the driver or the OS answered "no memory"**: the kind first (an engine's own
/// sentence kept it, or the standard library mapped the OS's code to it), then the platform's own
/// raw codes ([`OUT_OF_MEMORY_CODES`]).
#[must_use]
pub fn out_of_memory(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::OutOfMemory
        || error
            .raw_os_error()
            .is_some_and(|code| OUT_OF_MEMORY_CODES.contains(&code))
}

/// **Whether an engine built this error itself**, about its input, rather than passing on what
/// the driver answered: kind invalid-input, invalid-data or unsupported, with no OS error behind
/// it. A driver's `EINVAL` is invalid-input too, and carries its errno, so it stays the device's.
#[must_use]
pub fn built_by_the_engine(error: &io::Error) -> bool {
    error.raw_os_error().is_none()
        && matches!(
            error.kind(),
            io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData | io::ErrorKind::Unsupported
        )
}

/// **Whether an engine's error is a refusal made before the word moved anything**: the kinds a
/// refusal crosses with (invalid input or data, unsupported, busy, would block), built by the
/// engine itself, with no OS error behind it. A driver's `EINVAL`/`EBUSY`/`EAGAIN` carries an OS
/// error and is a fault part way through a submission. "No memory" is never read as such a
/// refusal here: a room shortfall is the backend's typed refusal, not a kind.
#[must_use]
pub fn refused_before_moving(error: &io::Error) -> bool {
    error.raw_os_error().is_none()
        && matches!(
            error.kind(),
            io::ErrorKind::InvalidInput
                | io::ErrorKind::Unsupported
                | io::ErrorKind::ResourceBusy
                | io::ErrorKind::WouldBlock
                | io::ErrorKind::InvalidData
        )
}

/// **The class a verify or commit's engine error crosses as, by its kind**, or `None` where it is
/// the device's: a run the seat cannot continue (invalid input, unsupported) is the caller's
/// `INVALID`; room another seat's waiting verify holds (would block) is the ordinary `BUSY`, gone
/// once that seat commits.
#[must_use]
pub fn verify_error_class(error: &io::Error) -> Option<RefusalClass> {
    match error.kind() {
        io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported => Some(RefusalClass::Invalid),
        io::ErrorKind::WouldBlock => Some(RefusalClass::Busy),
        _ => None,
    }
}

/// **Which kinds of an engine's error name the caller's own input** on a word whose every other
/// failure is the room it found ([`room_word_class`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKinds {
    /// Invalid input alone (a voice's load, a synthesis, an encode).
    InvalidInput,
    /// Invalid input or invalid data (a program the load builds from the artifact's bytes).
    InvalidInputOrData,
}

impl InputKinds {
    /// Whether an error of `kind` is the caller's input.
    #[must_use]
    pub const fn names(self, kind: io::ErrorKind) -> bool {
        match self {
            Self::InvalidInput => matches!(kind, io::ErrorKind::InvalidInput),
            Self::InvalidInputOrData => {
                matches!(
                    kind,
                    io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData
                )
            }
        }
    }
}

/// **The class of a load's or a synthesis's error on a backend with no device to lose** (host
/// memory alone, the CPU): read by its kind alone, an OS error behind it or not. A kind that names
/// the caller's input is `INVALID`; **every other error is the room the word found, the ordinary
/// `BUSY`**, an engine-built error of another kind included (an unsupported or invalid-data one
/// that [`built_by_the_engine`] would read as the engine's refusal of its input). A backend whose
/// other failures are a card's answer reads only the input half ([`InputKinds::names`]) and
/// classifies the rest as the device's.
#[must_use]
pub fn room_word_class(error: &io::Error, input: InputKinds) -> RefusalClass {
    if input.names(error.kind()) {
        RefusalClass::Invalid
    } else {
        RefusalClass::Busy
    }
}

// ---- the detail, written into the record's own buffer -------------------------------------------

/// **A refusal's sentence, written into the record's own buffer**: at most
/// [`Reason::DETAIL_BYTES`] bytes, cut at the last whole character that fits, zero after.
struct Detail {
    bytes: [u8; Reason::DETAIL_BYTES],
    length: usize,
}

impl Detail {
    const fn empty() -> Self {
        Self {
            bytes: [0; Reason::DETAIL_BYTES],
            length: 0,
        }
    }

    fn of(sentence: &(impl fmt::Display + ?Sized)) -> Self {
        use fmt::Write as _;
        let mut detail = Self::empty();
        // A full buffer answers `fmt::Error`, which ends the formatting there: what fits is kept.
        let _ = write!(detail, "{sentence}");
        detail
    }

    #[cfg(test)]
    fn text(&self) -> &str {
        // Only whole characters of a `&str` were ever copied in, so the prefix is UTF-8.
        self.bytes
            .get(..self.length)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or("")
    }

    fn into_record(self, code: u32) -> Reason {
        Reason {
            struct_size: std::mem::size_of::<Reason>(),
            code,
            detail_len: self.length as u32,
            detail: self.bytes,
        }
    }
}

impl fmt::Write for Detail {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let room = Reason::DETAIL_BYTES - self.length;
        let mut end = text.len().min(room);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let (Some(target), Some(source)) = (
            self.bytes.get_mut(self.length..self.length + end),
            text.as_bytes().get(..end),
        ) else {
            return Err(fmt::Error);
        };
        target.copy_from_slice(source);
        self.length += end;
        // A piece cut short ends the sentence: a later piece must not follow a character that
        // was left out.
        if end < text.len() {
            Err(fmt::Error)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
