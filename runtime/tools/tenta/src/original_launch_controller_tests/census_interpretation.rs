// =============================================================================
// File: census_interpretation.rs
// Description: Checks pinned directory-record syntax and original component-name custody without fabricating a kernel census or authority.
// Example: these controls exercise malformed byte loans and pre-open name refusal while real descriptor syscall controls remain separate.
// =============================================================================

use crate::original_launch_controller::*;
use std::ffi::CString;

const CHILD_RECORD: [u8; 32] = [
    42, 0, 0, 0, 0, 0, 0, 0, 239, 255, 255, 255, 255, 255, 255, 255, 32, 0, 4, b'c', b'h', b'i',
    b'l', b'd', 0, 0, 0, 0, 0, 0, 0, 0,
];

#[test]
fn raw_component_validation_precedes_any_open_and_preserves_original_input() {
    for (bytes, expected) in [
        (b"".as_slice(), OriginalChildNameCause::Empty),
        (b"/tmp", OriginalChildNameCause::Slash),
        (b"../escape", OriginalChildNameCause::Slash),
        (b"a/b", OriginalChildNameCause::Slash),
        (b".", OriginalChildNameCause::Dot),
        (b"..", OriginalChildNameCause::DotDot),
    ] {
        let input = CString::new(bytes).expect("original terminated input");
        let mut owner = OriginalDescendantOpenConstruction::holding(input);
        assert_eq!(owner.validate_before_open(), Err(expected));
        assert_eq!(owner.original_name().to_bytes(), bytes);
        assert_eq!(owner.first_name_cause(), Some(expected));
        assert!(!owner.open_entered());
        assert!(owner.original_directory().is_none());
        assert!(owner.original_directory_metadata().is_none());
        assert!(owner.original_limit().original_file().is_none());
        assert_eq!(owner.validate_before_open(), Err(expected));
    }
}

#[test]
fn valid_nonutf8_component_is_not_reinterpreted_as_a_path_or_string() {
    let bytes = b"a\xff";
    let mut owner = OriginalDescendantOpenConstruction::holding(
        CString::new(bytes).expect("raw original name"),
    );
    assert_eq!(owner.validate_before_open(), Ok(()));
    assert_eq!(owner.original_name().to_bytes(), bytes);
    assert!(owner.name_checked());
    assert!(!owner.open_entered());
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn pinned_record_interpretation_borrows_the_same_original_bytes() {
    let record = interpret_original_directory_record(&CHILD_RECORD, 0)
        .expect("pinned complete record syntax");
    assert_eq!(record.original_bytes().as_ptr(), CHILD_RECORD.as_ptr());
    assert_eq!(record.name(), c"child");
    assert_eq!(record.inode(), 42);
    assert_eq!(record.cursor_cookie(), -17);
    assert_eq!(record.kind(), 4);
    assert_eq!(record.next_offset(), 32);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn truncated_header_and_record_extent_cannot_be_validated_from_a_prefix() {
    for count in 0..19 {
        assert!(matches!(
            interpret_original_directory_record(&CHILD_RECORD[..count], 0),
            Err(OriginalDirectoryParseCause::TruncatedHeader)
        ));
    }
    for count in 19..32 {
        assert!(matches!(
            interpret_original_directory_record(&CHILD_RECORD[..count], 0),
            Err(OriginalDirectoryParseCause::RecordExtent)
        ));
    }
    assert!(matches!(
        interpret_original_directory_record(&CHILD_RECORD, 33),
        Err(OriginalDirectoryParseCause::OffsetOutsidePrefix)
    ));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn malformed_record_length_alignment_and_missing_nul_remain_syntax_errors() {
    let mut raw = CHILD_RECORD;
    raw[16] = 0;
    assert!(matches!(
        interpret_original_directory_record(&raw, 0),
        Err(OriginalDirectoryParseCause::RecordExtent)
    ));
    raw = CHILD_RECORD;
    raw[16] = 31;
    assert!(matches!(
        interpret_original_directory_record(&raw, 0),
        Err(OriginalDirectoryParseCause::RecordAlignment)
    ));
    raw = CHILD_RECORD;
    raw[19..].fill(b'x');
    assert!(matches!(
        interpret_original_directory_record(&raw, 0),
        Err(OriginalDirectoryParseCause::MissingTerminator)
    ));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn empty_or_slash_record_name_is_not_a_safe_component() {
    let mut raw = CHILD_RECORD;
    raw[19] = 0;
    assert!(matches!(
        interpret_original_directory_record(&raw, 0),
        Err(OriginalDirectoryParseCause::EmptyName)
    ));
    raw = CHILD_RECORD;
    raw[19] = b'/';
    assert!(matches!(
        interpret_original_directory_record(&raw, 0),
        Err(OriginalDirectoryParseCause::InvalidComponent(
            OriginalChildNameCause::Slash
        ))
    ));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn directory_dot_entries_are_classified_for_skipping_without_child_open() {
    let mut raw = CHILD_RECORD;
    raw[19] = b'.';
    raw[20] = 0;
    let record =
        interpret_original_directory_record(&raw, 0).expect("actual directory dot record syntax");
    assert!(record.is_directory_dot_entry());
    assert_eq!(record.name(), c".");
    let mut owner = OriginalDescendantOpenConstruction::holding(
        CString::new(record.name().to_bytes()).expect("retained original policy name"),
    );
    assert_eq!(
        owner.validate_before_open(),
        Err(OriginalChildNameCause::Dot)
    );
    assert!(!owner.open_entered());
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn kernel_cookie_and_unknown_dtype_are_observations_without_coverage_permission() {
    let mut raw = CHILD_RECORD;
    raw[8..16].copy_from_slice(&i64::MIN.to_le_bytes());
    raw[18] = 0;
    let record =
        interpret_original_directory_record(&raw, 0).expect("opaque cookie and dtype syntax");
    assert_eq!(record.cursor_cookie(), i64::MIN);
    assert_eq!(record.kind(), 0);
    assert!(!record.is_directory_dot_entry());
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn zero_inode_and_misaligned_record_start_remain_unsupported_observations() {
    let mut raw = CHILD_RECORD;
    raw[..8].fill(0);
    assert!(matches!(
        interpret_original_directory_record(&raw, 0),
        Err(OriginalDirectoryParseCause::MissingIdentity)
    ));
    let mut prefixed = [0_u8; 33];
    prefixed[1..].copy_from_slice(&CHILD_RECORD);
    assert!(matches!(
        interpret_original_directory_record(&prefixed, 1),
        Err(OriginalDirectoryParseCause::RecordAlignment)
    ));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_endian = "little"))]
#[test]
fn dot_names_with_non_directory_type_are_not_skipped_as_valid_directory_records() {
    for kind in [0, 8] {
        let mut raw = CHILD_RECORD;
        raw[19] = b'.';
        raw[20] = 0;
        raw[18] = kind;
        assert!(matches!(
            interpret_original_directory_record(&raw, 0),
            Err(OriginalDirectoryParseCause::UnsupportedDotKind)
        ));
    }
}

/// **Off Linux x86_64 every record is refused before its syntax is read** (TF-P02-077 review round
/// 3): the record layout is Linux's `linux_dirent64` on a little-endian 64-bit target, so another
/// platform gets `UnsupportedPlatform` — for a well-formed record and for each malformed one the
/// Linux tests above classify — and never a parse of bytes it does not define.
///
/// **Mutation.** Let the platform check fall through to the syntax: the malformed records answer
/// their syntax causes and the well-formed one parses, and this fails.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_endian = "little")))]
#[test]
fn every_record_is_refused_unsupported_off_linux_x86_64() {
    let mut empty_name = CHILD_RECORD;
    empty_name[19] = 0;
    let mut long = CHILD_RECORD;
    long[16] = 200;
    for (record, offset) in [
        (CHILD_RECORD.as_slice(), 0),
        (&CHILD_RECORD[..10], 0),
        (empty_name.as_slice(), 0),
        (long.as_slice(), 0),
        (CHILD_RECORD.as_slice(), 3),
    ] {
        assert!(matches!(
            interpret_original_directory_record(record, offset),
            Err(OriginalDirectoryParseCause::UnsupportedPlatform)
        ));
    }
}
