// =============================================================================
// File: startup_directory_census.rs
// Description: Exercises original kernel directory observations and confined relative opens without launch authority.
// Example: a retained observation keeps its first directory prefix through EOF and inert reentry.
// =============================================================================

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::ffi::CString;
use std::fs::{self, File};
use tenta_device::plugin::{
    OriginalDirectoryCensusCause, OriginalDirectoryCensusObservation,
    observe_original_launch_directory, open_original_launch_child,
};

#[test]
fn actual_directory_prefix_eof_and_reentry_keep_original_observations() {
    let path = std::env::temp_dir().join(format!("tenta-census-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    File::create(path.join("original-child")).unwrap();
    let directory = File::open(&path).unwrap();
    let mut original = OriginalDirectoryCensusObservation::holding();
    observe_original_launch_directory(&directory, &mut original);
    assert!(original.returned());
    assert!(original.observed_eof());
    assert_eq!(original.cause(), None);
    assert_eq!(original.offset_before(0), Some(0));
    assert!(original.raw_result(0).unwrap() > 0);
    assert_eq!(original.raw_result(1), Some(0));
    let bytes = original.initialized_bytes(0).unwrap().to_vec();
    assert!(
        bytes
            .windows(b"original-child".len())
            .any(|w| w == b"original-child")
    );
    observe_original_launch_directory(&directory, &mut original);
    assert_eq!(original.initialized_bytes(0), Some(bytes.as_slice()));
    let mut advanced = OriginalDirectoryCensusObservation::holding();
    observe_original_launch_directory(&directory, &mut advanced);
    assert_eq!(
        advanced.cause(),
        Some(OriginalDirectoryCensusCause::InitialOffset)
    );
    assert_eq!(advanced.raw_result(0), None);
    drop(directory);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn relative_open_rejects_escape_components_and_keeps_original_child() {
    let directory = File::open(".").unwrap();
    for raw in ["", ".", "..", "../Cargo.toml", "crates/device"] {
        let name = CString::new(raw).unwrap();
        assert_eq!(
            open_original_launch_child(&directory, &name, false)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::InvalidInput
        );
    }
    let name = CString::new("Cargo.toml").unwrap();
    let original = open_original_launch_child(&directory, &name, false).unwrap();
    assert!(original.metadata().unwrap().is_file());
}

#[test]
fn actual_regular_file_directory_error_is_retained_and_inert() {
    let file = File::open("Cargo.toml").unwrap();
    let mut original = OriginalDirectoryCensusObservation::holding();
    observe_original_launch_directory(&file, &mut original);
    assert_eq!(original.cause(), Some(OriginalDirectoryCensusCause::Io));
    assert_eq!(original.raw_result(0), Some(-1));
    assert_eq!(original.original_io().unwrap().raw_os_error(), Some(20));
    let pointer = std::ptr::from_ref(original.original_io().unwrap());
    observe_original_launch_directory(&file, &mut original);
    assert_eq!(std::ptr::from_ref(original.original_io().unwrap()), pointer);
    assert!(file.metadata().unwrap().is_file());
}

#[test]
fn new_dense_directory_retains_both_positive_reads_as_overflow() {
    let path = std::env::temp_dir().join(format!("tenta-census-dense-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    for index in 0..500 {
        File::create(path.join(format!("original-child-{index:08}"))).unwrap();
    }
    let directory = File::open(&path).unwrap();
    let mut original = OriginalDirectoryCensusObservation::holding();
    observe_original_launch_directory(&directory, &mut original);
    assert_eq!(
        original.cause(),
        Some(OriginalDirectoryCensusCause::Overflow)
    );
    assert!(!original.observed_eof());
    assert!(original.raw_result(0).unwrap() > 0);
    assert!(original.raw_result(1).unwrap() > 0);
    assert_eq!(original.offset_before(0), Some(0));
    assert_eq!(original.offset_before(1), original.offset_after(0));
    let first = original.initialized_bytes(0).unwrap().to_vec();
    let second = original.initialized_bytes(1).unwrap().to_vec();
    let after = original.offset_after(1);
    observe_original_launch_directory(&directory, &mut original);
    assert_eq!(original.initialized_bytes(0), Some(first.as_slice()));
    assert_eq!(original.initialized_bytes(1), Some(second.as_slice()));
    assert_eq!(original.offset_after(1), after);
    assert_eq!(
        original.cause(),
        Some(OriginalDirectoryCensusCause::Overflow)
    );
    drop(directory);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn new_final_symlink_and_absolute_component_are_refused() {
    use std::os::unix::fs::{MetadataExt, symlink};
    let path = std::env::temp_dir().join(format!("tenta-census-link-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let target = File::create(path.join("original-target")).unwrap();
    let identity = (
        target.metadata().unwrap().dev(),
        target.metadata().unwrap().ino(),
    );
    symlink("original-target", path.join("link")).unwrap();
    let directory = File::open(&path).unwrap();
    let link = CString::new("link").unwrap();
    assert_eq!(
        open_original_launch_child(&directory, &link, false)
            .unwrap_err()
            .raw_os_error(),
        Some(40)
    );
    let absolute =
        CString::new(path.join("original-target").as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(
        open_original_launch_child(&directory, &absolute, false)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidInput
    );
    assert_eq!(
        (
            target.metadata().unwrap().dev(),
            target.metadata().unwrap().ino()
        ),
        identity
    );
    drop(target);
    drop(directory);
    fs::remove_dir_all(path).unwrap();
}
