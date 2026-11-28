// =============================================================================
// File: refusal/tests.rs
// Description: The shared refusal layer's host tests: the status map of every class, the rules of
//              a word over parts, the classifier over an engine's `io::Error`, the words a code is
//              read off, and the group 39 record's bounds.
// Example: cargo test -p tenta-device --lib plugin::refusal
// =============================================================================

use super::*;
use std::fmt::Write as _;

/// A refusal of a test backend: its facts are its fields.
struct Facts {
    class: RefusalClass,
    rule: ReasonRule,
    sentence: String,
}

impl BackendRefusal for Facts {
    fn class(&self) -> RefusalClass {
        self.class
    }
    fn reason_rule(&self) -> ReasonRule {
        self.rule
    }
    fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
        out.write_str(&self.sentence)
    }
}

fn facts(class: RefusalClass, rule: ReasonRule, sentence: &str) -> Facts {
    Facts {
        class,
        rule,
        sentence: sentence.to_owned(),
    }
}

/// **Every class crosses as its one status**, both `BUSY` classes as `BUSY`, and every status a
/// refusal may answer (all but `OK` and `PANIC`, which are the boundary's) is some class's.
///
/// **Mutation.** Map any class to another status, or drop a class from `ALL`: a row fails.
#[test]
fn every_class_crosses_as_its_one_status() {
    let table = [
        (RefusalClass::Busy, Status::BUSY),
        (RefusalClass::TerminalBusy, Status::BUSY),
        (RefusalClass::Invalid, Status::INVALID),
        (RefusalClass::Partial, Status::PARTIAL),
        (RefusalClass::DeviceLost, Status::DEVICE_LOST),
        (RefusalClass::Draining, Status::DRAINING),
        (RefusalClass::VersionMismatch, Status::VERSION_MISMATCH),
        (RefusalClass::Denied, Status::DENIED),
        (RefusalClass::StaleGeneration, Status::STALE_GENERATION),
        (RefusalClass::Unsupported, Status::UNSUPPORTED),
        (RefusalClass::AlreadyReleased, Status::ALREADY_RELEASED),
        (RefusalClass::Cancelled, Status::CANCELLED),
    ];
    assert_eq!(table.len(), RefusalClass::ALL.len());
    for ((class, status), listed) in table.into_iter().zip(RefusalClass::ALL) {
        assert_eq!(class, listed);
        assert_eq!(class.status(), status, "{class:?}");
    }
    for (status, name) in Status::ALL {
        let answered = RefusalClass::ALL
            .iter()
            .any(|class| class.status() == status);
        assert_eq!(
            answered,
            status != Status::OK && status != Status::PANIC,
            "{name}"
        );
    }
}

/// **A word over parts answers `PARTIAL` once a part was written**: after a written pass every
/// refusal but a lost device is `PARTIAL`; a batched word keeps a `BUSY` only before any part ran,
/// keeps a `PARTIAL`, and makes everything else `PARTIAL`, a lost device included.
///
/// **Mutation.** Keep a `BUSY` after a part ran, or let a lost device stay one in a batched word:
/// a row fails.
#[test]
fn a_word_over_parts_answers_partial_once_a_part_was_written() {
    for class in RefusalClass::ALL {
        let written = class.after_a_written_part();
        assert_eq!(
            written == PartAnswer::AsRefused,
            class == RefusalClass::DeviceLost,
            "{class:?}"
        );
        let busy = matches!(class, RefusalClass::Busy | RefusalClass::TerminalBusy);
        assert_eq!(
            class.of_a_word_over_parts(false) == PartAnswer::AsRefused,
            busy || class == RefusalClass::Partial,
            "{class:?} before a part ran"
        );
        assert_eq!(
            class.of_a_word_over_parts(true) == PartAnswer::AsRefused,
            class == RefusalClass::Partial,
            "{class:?} after a part ran"
        );
    }
}

/// **An engine's error says by its kind and OS error alone what it is**: "no memory" is the kind,
/// or the platform's own code (`ENOMEM` on Unix, 8 or 14 on Windows); an engine-built refusal has no OS error; a driver's `EINVAL`, `EBUSY` or `EAGAIN`
/// is never a refusal that moved nothing; "no memory" is never one either; a verify reads invalid
/// input and unsupported as `INVALID` and would-block as `BUSY`.
///
/// **Mutation.** Drop the OS-error condition of either predicate, add `OutOfMemory` to
/// `refused_before_moving`, or swap a verify arm: a row fails.
#[test]
fn an_engine_error_is_read_by_its_kind_and_its_os_error() {
    use io::ErrorKind as K;
    let built = |kind| io::Error::new(kind, "the engine refused");
    for (kind, engine, before, verify) in [
        (K::InvalidInput, true, true, Some(RefusalClass::Invalid)),
        (K::InvalidData, true, true, None),
        (K::Unsupported, true, true, Some(RefusalClass::Invalid)),
        (K::ResourceBusy, false, true, None),
        (K::WouldBlock, false, true, Some(RefusalClass::Busy)),
        (K::OutOfMemory, false, false, None),
        (K::Other, false, false, None),
    ] {
        let error = built(kind);
        assert_eq!(built_by_the_engine(&error), engine, "{kind:?}");
        assert_eq!(refused_before_moving(&error), before, "{kind:?}");
        assert_eq!(verify_error_class(&error), verify, "{kind:?}");
        assert_eq!(out_of_memory(&error), kind == K::OutOfMemory, "{kind:?}");
    }
    // the OS's own "no memory" is a platform's code: ENOMEM 12 on Unix, ERROR_NOT_ENOUGH_MEMORY 8
    // and ERROR_OUTOFMEMORY 14 on Windows (where 12 is ERROR_INVALID_ACCESS, and on Unix 8 and 14
    // are ENOEXEC and EFAULT)
    #[cfg(unix)]
    let no_memory: &[i32] = &[12];
    #[cfg(windows)]
    let no_memory: &[i32] = &[8, 14];
    #[cfg(not(any(unix, windows)))]
    let no_memory: &[i32] = &[];
    for errno in [22, 16, 11, 5, 12, 8, 14] {
        let driver = io::Error::from_raw_os_error(errno);
        assert!(!built_by_the_engine(&driver), "errno {errno}");
        assert!(!refused_before_moving(&driver), "errno {errno}");
        assert_eq!(
            out_of_memory(&driver),
            no_memory.contains(&errno),
            "errno {errno}"
        );
    }
}

/// **The words of a sentence name a code in one order**: memory first, then a head width, an
/// encoding, a width and a format, else the fallback; ASCII case is ignored.
///
/// **Mutation.** Reorder two arms, or compare with case: a row fails.
#[test]
fn the_words_of_a_sentence_name_a_code_in_one_order() {
    for (text, code) in [
        ("Cannot allocate memory (os error 12)", Reason::MEMORY),
        ("the plan's BUDGET is spent", Reason::MEMORY),
        ("the cut does not fit", Reason::MEMORY),
        ("a pool that would exceed the card", Reason::MEMORY),
        ("a head width of 96 and its memory", Reason::MEMORY),
        ("a head width of 96", Reason::HEAD_WIDTH),
        ("a head dimension of 96 encoding", Reason::HEAD_WIDTH),
        ("head_dim 96", Reason::HEAD_WIDTH),
        ("the key encoding of width 3", Reason::UNSUPPORTED_ENCODING),
        ("encoded as Q2", Reason::UNSUPPORTED_ENCODING),
        (
            "a width no kernel serves, any format",
            Reason::UNSUPPORTED_WIDTH,
        ),
        (
            "a format this backend does not read",
            Reason::UNSUPPORTED_FORMAT,
        ),
        ("a quantization", Reason::UNSUPPORTED_FORMAT),
        ("an RMS epsilon of NaN", Reason::OTHER),
    ] {
        assert_eq!(code_of_words(text, Reason::OTHER), code, "{text}");
    }
    assert_eq!(
        code_of_words("role 9", Reason::LAYOUT_PROBE),
        Reason::LAYOUT_PROBE
    );
    assert!(names_word("abc", ""));
    assert!(!names_word("ab", "abc"));
}

/// **A caller's error records nothing; a fixed rule records its code; a worded one its words'
/// code, read off the whole sentence** (a word past the 256th byte names its code, while the
/// record keeps only the first 256 bytes; the CPU's follow-up of 2026-11-18).
///
/// **Mutation.** Record a `NoRecord` refusal, read a fixed code off words, or read the words of
/// the kept detail rather than of the whole sentence: a row fails.
#[test]
fn a_record_takes_its_rule_and_its_whole_sentences_words() {
    assert_eq!(
        record_of(&facts(
            RefusalClass::StaleGeneration,
            ReasonRule::NoRecord,
            "memory"
        )),
        None
    );
    let fixed = record_of(&facts(
        RefusalClass::Busy,
        ReasonRule::Fixed(Reason::MEMORY),
        "the step waits: a width",
    ))
    .expect("a fixed rule records");
    assert_eq!(fixed.code, Reason::MEMORY);
    assert_eq!(fixed.text(), Some("the step waits: a width"));
    let worded = record_of(&facts(
        RefusalClass::Invalid,
        ReasonRule::Worded(Reason::OTHER),
        "a head width of 96",
    ))
    .expect("a worded rule records");
    assert_eq!(worded.code, Reason::HEAD_WIDTH);
    let past = format!("{} memory", "a".repeat(260));
    let cut = record_of(&facts(
        RefusalClass::Invalid,
        ReasonRule::Worded(Reason::OTHER),
        &past,
    ))
    .expect("a worded rule records");
    assert_eq!(
        cut.code,
        Reason::MEMORY,
        "the word past the buffer names its code"
    );
    assert_eq!(cut.detail_len as usize, Reason::DETAIL_BYTES);
    assert!(
        cut.text().is_some_and(|text| !text.contains("memory")),
        "the record keeps only what fits"
    );
    assert_eq!(
        record_of_text(
            Reason::OTHER,
            &format_args!("{} encoding 9", "b".repeat(300))
        )
        .code,
        Reason::UNSUPPORTED_ENCODING,
        "a text record reads its whole sentence too"
    );
    assert_eq!(
        record_of_text(Reason::UNSUPPORTED_ENCODING, &"role 9 is not computed").code,
        Reason::UNSUPPORTED_ENCODING
    );
    assert_eq!(
        record_of_text(Reason::OTHER, &"the key encoding 77").code,
        Reason::UNSUPPORTED_ENCODING
    );
    assert_eq!(
        record_with(Reason::SELF_TEST, &"memory").code,
        Reason::SELF_TEST
    );
}

/// **The detail is cut at the last whole character within 256 bytes, zero after, and every record
/// is one the host admits**; a sentence written in pieces stops at the first piece that does not
/// fit whole.
///
/// **Mutation.** Cut at 256 bytes regardless of the boundary, keep writing after a cut piece, or
/// copy past the text: `admit` refuses the record, or a length or text differs.
#[test]
fn the_detail_is_cut_at_a_character_boundary_and_admitted() {
    let sentence = format!("x{}", "é".repeat(300));
    assert!(!sentence.is_char_boundary(Reason::DETAIL_BYTES));
    let record = record_with(Reason::OTHER, &sentence);
    let kept = Reason::DETAIL_BYTES - 1;
    assert_eq!(record.detail_len as usize, kept);
    assert_eq!(record.text(), sentence.get(..kept));
    assert!(record.detail[kept..].iter().all(|&byte| byte == 0));
    assert!(record.admit().is_ok(), "{:?}", record.admit());

    struct Pieces;
    impl BackendRefusal for Pieces {
        fn class(&self) -> RefusalClass {
            RefusalClass::Invalid
        }
        fn reason_rule(&self) -> ReasonRule {
            ReasonRule::Fixed(Reason::OTHER)
        }
        fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
            out.write_str(&"a".repeat(250))?;
            out.write_str("ü".repeat(10).as_str())?;
            out.write_str("tail")
        }
    }
    let pieces = record_of(&Pieces).expect("a fixed rule records");
    // 250 bytes, then three whole two-byte characters of the cut piece, nothing of the tail
    assert_eq!(pieces.detail_len, 256);
    assert!(pieces.text().is_some_and(|text| text.ends_with("üüü")));
    assert!(pieces.admit().is_ok());

    for length in [0_usize, 1, 255, 256, 257, 10_000] {
        let record = record_with(Reason::OTHER, &"z".repeat(length));
        assert_eq!(record.detail_len as usize, length.min(Reason::DETAIL_BYTES));
        assert!(record.admit().is_ok(), "{length}");
    }
}

/// **A device's record is `NONE` from its open, set by the next refusal (its own record, or
/// `NONE` for a caller's error), and back to `NONE` when cleared**; every state of it is admitted
/// by the host.
///
/// **Mutation.** Keep the record through a caller's error, start from another code, or leave
/// `clear` a no-op: a row fails.
#[test]
fn a_device_record_keeps_the_last_reason() {
    let mut record = DeviceRefusalRecord::new();
    assert_eq!(record.last(), Reason::none());
    assert_eq!(DeviceRefusalRecord::default(), record);
    assert!(record.last().admit().is_ok());

    assert!(record.note(&facts(
        RefusalClass::Busy,
        ReasonRule::Fixed(Reason::MEMORY),
        "state pages: every page is held"
    )));
    let memory = record.last();
    assert_eq!(memory.code, Reason::MEMORY);
    assert!(!record.note(&facts(
        RefusalClass::StaleGeneration,
        ReasonRule::NoRecord,
        "a stale handle"
    )));
    assert_eq!(record.last(), Reason::none(), "a caller's error sets NONE");
    assert!(record.note(&facts(
        RefusalClass::Busy,
        ReasonRule::Fixed(Reason::MEMORY),
        "state pages: every page is held"
    )));
    assert_eq!(record.last(), memory);

    record.note_text(Reason::OTHER, &"the key encoding 77 is not computed");
    assert_eq!(record.last().code, Reason::UNSUPPORTED_ENCODING);
    record.note_code(Reason::MEMORY, &format_args!("pool_shrunk={}", 7));
    assert_eq!(record.last().text(), Some("pool_shrunk=7"));
    assert!(record.last().admit().is_ok());
    record.clear();
    assert_eq!(record.last(), Reason::none());
}

/// **Every refused word sets the device's record, whatever its class** (the coordinator's ruling
/// of 2026-11-19): a refusal with no record of its own ([`ReasonRule::NoRecord`]) clears an
/// earlier word's `MEMORY` record to `NONE` in every class, so the host never reads or relays an
/// older word's sentence after it; **a refusal that keeps the standing record**
/// ([`ReasonRule::KeepsStandingRecord`], a poisoned load) leaves that record as it was in every
/// class, and has no record of its own ([`record_of`] answers `None`).
///
/// **Mutation.** Keep the record through a `NoRecord` refusal of any class, clear it through a
/// `KeepsStandingRecord` one, or give the exemption a record of its own: a row fails.
#[test]
fn every_refused_word_sets_the_record_but_one_that_keeps_the_standing_record() {
    let memory = facts(
        RefusalClass::Busy,
        ReasonRule::Fixed(Reason::MEMORY),
        "the pool has no block: bytes_short=4096",
    );
    for class in RefusalClass::ALL {
        let mut record = DeviceRefusalRecord::new();
        assert!(record.note(&memory));
        let standing = record.last();
        assert_eq!(standing.code, Reason::MEMORY);

        let keeps = facts(
            class,
            ReasonRule::KeepsStandingRecord,
            "this load session was refused earlier and can only be aborted",
        );
        assert_eq!(
            record_of(&keeps),
            None,
            "{class:?}: the exemption has no record"
        );
        assert!(!record.note(&keeps), "{class:?}");
        assert_eq!(
            record.last(),
            standing,
            "{class:?}: a refusal that keeps the standing record keeps it"
        );

        let callers = facts(class, ReasonRule::NoRecord, "memory");
        assert!(!record.note(&callers), "{class:?}");
        assert_eq!(
            record.last(),
            Reason::none(),
            "{class:?}: a refusal with no record of its own sets NONE"
        );
        assert!(record.last().admit().is_ok());

        // the exemption keeps whatever stands, NONE included
        assert!(!record.note(&keeps));
        assert_eq!(record.last(), Reason::none(), "{class:?}");
    }
}

/// The test backend's writer is the record's: a `Detail` of an exactly full buffer still answers
/// `Ok`, and one more byte answers `fmt::Error`.
#[test]
fn a_full_detail_refuses_one_more_byte() {
    let mut detail = Detail::empty();
    assert!(detail.write_str(&"q".repeat(Reason::DETAIL_BYTES)).is_ok());
    assert!(detail.write_str("q").is_err());
    assert_eq!(detail.text().len(), Reason::DETAIL_BYTES);
}

/// **The words are read across the pieces a sentence is written in and past the record's cut, and
/// the kept detail takes nothing after its first cut piece**: a word split over two and over three
/// pieces names its code, a word written after the buffer filled names it too, and a short piece
/// after a cut piece is not appended to the kept detail.
///
/// **Mutation.** Read each piece alone (no tail across pieces), stop the scanner when the buffer
/// fills, or keep writing the detail after a cut piece: a row fails.
#[test]
fn the_words_are_read_across_pieces_and_past_the_cut() {
    struct Pieces(&'static [&'static str]);
    impl BackendRefusal for Pieces {
        fn class(&self) -> RefusalClass {
            RefusalClass::Invalid
        }
        fn reason_rule(&self) -> ReasonRule {
            ReasonRule::Worded(Reason::OTHER)
        }
        fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
            self.0.iter().try_for_each(|piece| out.write_str(piece))
        }
    }
    let code = |pieces: &'static [&'static str]| record_of(&Pieces(pieces)).map(|r| r.code);
    assert_eq!(code(&["a head wi", "dth of 96"]), Some(Reason::HEAD_WIDTH));
    assert_eq!(
        code(&["the en", "co", "ding 7"]),
        Some(Reason::UNSUPPORTED_ENCODING)
    );
    assert_eq!(code(&["MEM", "ORY"]), Some(Reason::MEMORY));
    assert_eq!(code(&["me", " mory"]), Some(Reason::OTHER));

    const FILL: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    // 4 x 64 = 256 bytes fill the buffer exactly; the next piece is past it
    let full = record_of(&Pieces(&[FILL, FILL, FILL, FILL, "budget"])).expect("worded");
    assert_eq!(full.code, Reason::MEMORY);
    assert_eq!(full.detail_len as usize, Reason::DETAIL_BYTES);

    // a two-byte character cut at byte 256, then a short ASCII piece that would fit the byte left
    const ODD: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde";
    let cut = record_of(&Pieces(&[FILL, FILL, FILL, ODD, "é", "x", " format"])).expect("worded");
    assert_eq!(cut.detail_len, 255, "the cut piece ends the kept detail");
    assert!(cut.text().is_some_and(|text| !text.ends_with('x')));
    assert!(cut.admit().is_ok());
    assert_eq!(cut.code, Reason::UNSUPPORTED_FORMAT);
}

/// **The scanner keeps enough of the stream for its longest word**, so no word of the rules can be
/// missed across pieces.
#[test]
fn the_scanner_keeps_its_longest_word() {
    let longest = WORD_RULES
        .iter()
        .flat_map(|(words, _)| words.iter())
        .map(|word| word.len())
        .max();
    assert_eq!(longest, Some(LONGEST_WORD));
}

/// **A load's or a synthesis's error on a backend with no device to lose is the caller's by its
/// input kinds alone and the room it found otherwise** (the CPU's voice and program loads, Piper's
/// synthesis and the encode word): invalid input (and, for a program, invalid data) is `INVALID`
/// with or without an OS error behind it; every other kind, an engine-built unsupported or
/// invalid-data error and an OS error included, is the ordinary `BUSY`.
///
/// **Mutation.** Read the engine-built kinds as `INVALID` (`built_by_the_engine`), require no OS
/// error for the input kinds, or let `InvalidInput` read invalid data: a row fails.
#[test]
fn a_room_words_error_is_the_callers_input_or_the_room_it_found() {
    use io::ErrorKind as K;
    let built = |kind| io::Error::new(kind, "the engine refused");
    for (kind, input, input_or_data) in [
        (
            K::InvalidInput,
            RefusalClass::Invalid,
            RefusalClass::Invalid,
        ),
        (K::InvalidData, RefusalClass::Busy, RefusalClass::Invalid),
        (K::Unsupported, RefusalClass::Busy, RefusalClass::Busy),
        (K::OutOfMemory, RefusalClass::Busy, RefusalClass::Busy),
        (K::WouldBlock, RefusalClass::Busy, RefusalClass::Busy),
        (K::Other, RefusalClass::Busy, RefusalClass::Busy),
    ] {
        let error = built(kind);
        assert_eq!(
            room_word_class(&error, InputKinds::InvalidInput),
            input,
            "{kind:?}"
        );
        assert_eq!(
            room_word_class(&error, InputKinds::InvalidInputOrData),
            input_or_data,
            "{kind:?}"
        );
    }
    // the input kinds are read by kind alone: a raw invalid argument is the caller's too
    let einval = io::Error::from_raw_os_error(22);
    if einval.kind() == K::InvalidInput {
        assert_eq!(
            room_word_class(&einval, InputKinds::InvalidInput),
            RefusalClass::Invalid
        );
    }
    for errno in [5, 11, 12, 16] {
        let driver = io::Error::from_raw_os_error(errno);
        if driver.kind() != K::InvalidInput {
            assert_eq!(
                room_word_class(&driver, InputKinds::InvalidInputOrData),
                RefusalClass::Busy,
                "errno {errno}"
            );
        }
    }
    assert_eq!(RefusalClass::Busy.status(), Status::BUSY);
}
