// =============================================================================
// File: cursor_tests.rs
// Description: Host tests of the shared window cursor (ADR-0069 step 3, slice 3d's crate half): a window read across an image's parts and written back byte for byte (moved from AMD's plugin/transfer_image.rs with the functions), the texts of a window past its image, and the in-order receive of an import's windows.
// Example: cargo test -p tenta-pool-runtime transfer::cursor_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::cursor::*;

/// **A window crosses part boundaries and lands byte for byte**; one past the end is refused.
///
/// **Mutation.** Read every part from its start (`at = 0`): the crossing window moves.
#[test]
fn a_window_crosses_parts_byte_for_byte() {
    let parts: Vec<Vec<u8>> = vec![vec![1, 2, 3], vec![4, 5], vec![6, 7, 8, 9]];
    let sizes: Vec<usize> = parts.iter().map(Vec::len).collect();
    let read = |part: usize, at: usize, into: &mut [u8]| {
        into.copy_from_slice(&parts[part][at..at + into.len()]);
        Ok(())
    };
    let mut window = [0_u8; 5];
    copy_window(&sizes, 2, &mut window, read).unwrap();
    assert_eq!(window, [3, 4, 5, 6, 7]);
    let mut all = [0_u8; 9];
    copy_window(&sizes, 0, &mut all, read).unwrap();
    assert_eq!(all, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let mut past = [0_u8; 2];
    assert!(copy_window(&sizes, 8, &mut past, read).is_err());
    let mut empty = [0_u8; 0];
    copy_window(&sizes, 9, &mut empty, read).unwrap();
    // The inverse lands every piece where it came from.
    let mut back: Vec<Vec<u8>> = sizes.iter().map(|size| vec![0; *size]).collect();
    for (offset, window) in [(0_u64, &all[..4]), (4, &all[4..])] {
        write_window(&sizes, offset, window, |part, at, from| {
            back[part][at..at + from.len()].copy_from_slice(from);
            Ok(())
        })
        .unwrap();
    }
    assert_eq!(back, parts);
    assert!(write_window(&sizes, 8, &[1, 2], |_, _, _| Ok(())).is_err());
}

/// **A window past its image, out of its buffer or not filled keeps AMD's texts.**
#[test]
fn a_window_past_its_image_keeps_its_text() {
    let mut past = [0_u8; 2];
    let error = copy_window(&[3, 4], 6, &mut past, |_, _, _| Ok(())).unwrap_err();
    assert_eq!(error.to_string(), "a transfer window runs past its image");
    let error = write_window(&[3, 4], 6, &[1, 2], |_, _, _| Ok(())).unwrap_err();
    assert_eq!(error.to_string(), "a transfer window runs past its image");
    let error = copy_window(&[3, 4], 0, &mut [0; 2], |_, _, _| {
        Err(std::io::Error::other("a bank refused"))
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "a bank refused");
}

/// **An import takes its windows in order**: the same key and image, each starting where the last
/// ended, none past the image; a window that does not follow takes nothing; the cursor completes at
/// the image's last byte.
///
/// **Mutation.** Drop any of the five comparisons: a row fails.
#[test]
fn an_import_takes_its_windows_in_order() {
    let key = (3_u32, 2048_u64);
    let mut cursor = ImportWindows::open(key, 100);
    assert!(!cursor.complete());
    assert_eq!(cursor.take(&key, 100, 0, 40), Some(0));
    assert!(!cursor.follows(&key, 100, 0, 40), "a window again");
    assert!(!cursor.follows(&key, 100, 60, 40), "a gap");
    assert!(!cursor.follows(&(4, 2048), 100, 40, 40), "another seat");
    assert!(!cursor.follows(&(3, 2049), 100, 40, 40), "another prefix");
    assert!(!cursor.follows(&key, 101, 40, 40), "another image");
    assert!(!cursor.follows(&key, 100, 40, 61), "past the image");
    assert!(!cursor.follows(&key, 100, u64::MAX, 2), "an end past a u64");
    assert_eq!(cursor.take(&key, 100, 60, 40), None, "nothing taken");
    assert_eq!(cursor.received, 40);
    assert_eq!(cursor.take(&key, 100, 40, 60), Some(40));
    assert!(cursor.complete());
}
