// =============================================================================
// File: startup_entry_retention.rs
// Description: Verifies unsupported-profile extraction keeps original startup refusals and supplied resource owners.
// Example: cargo test -p tenta-device --test startup_entry_retention -- --test-threads=1.
// =============================================================================

#![cfg(all(target_os = "linux", not(feature = "original-static-entry")))]

use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use tenta_device::plugin::{
    ProcessEntryChannelCause, StartupAcquisitionCause, StartupConstruction,
};

#[test]
fn prior_refusal_retains_whole_unsupported_entry_outcome_and_stays_first() {
    let mut original = StartupConstruction::holding();
    original.retain_original_channel(&mut None);
    assert_eq!(
        original.acquisition_cause(),
        Some(StartupAcquisitionCause::MissingChannel)
    );
    original.acquire_process_entry_channel();
    let entry = original
        .process_entry_outcome()
        .expect("whole original entry outcome");
    let identity = entry as *const _;
    assert_eq!(entry.cause(), Some(ProcessEntryChannelCause::Unsupported));
    assert!(!entry.entered());
    assert!(!entry.returned());
    assert_eq!(entry.raw_result(), None);
    assert_eq!(
        original.acquisition_cause(),
        Some(StartupAcquisitionCause::MissingChannel)
    );
    original.acquire_process_entry_channel();
    assert_eq!(
        original.process_entry_outcome().expect("same outcome") as *const _,
        identity
    );
    assert_eq!(
        original.acquisition_cause(),
        Some(StartupAcquisitionCause::MissingChannel)
    );
}

#[test]
fn unsupported_entry_keeps_supplied_original_resource_until_whole_owner_drops() {
    let (writer, mut peer) = UnixStream::pair().expect("actual resource pair");
    peer.set_nonblocking(true)
        .expect("nonblocking original peer");
    let descriptor: OwnedFd = writer.into();
    let mut supplied = Some(File::from(descriptor));
    let mut original = StartupConstruction::holding();
    original.retain_original_channel(&mut supplied);
    assert!(supplied.is_none());
    original.acquire_process_entry_channel();
    assert_eq!(
        original
            .process_entry_outcome()
            .expect("retained unsupported outcome")
            .cause(),
        Some(ProcessEntryChannelCause::Unsupported)
    );
    let mut byte = [0_u8; 1];
    assert_eq!(
        peer.read(&mut byte)
            .expect_err("original File remains owned")
            .kind(),
        ErrorKind::WouldBlock
    );
    original.acquire_process_entry_channel();
    assert_eq!(
        peer.read(&mut byte)
            .expect_err("reentry keeps same owner")
            .kind(),
        ErrorKind::WouldBlock
    );
    drop(original);
    assert_eq!(
        peer.read(&mut byte).expect("EOF after whole owner drops"),
        0
    );
}
