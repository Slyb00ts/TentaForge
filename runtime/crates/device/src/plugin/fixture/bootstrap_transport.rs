// =============================================================================
// File: bootstrap_transport.rs
// Description: Exercises the original bootstrap receive custody with real kernel sockets and descriptors.
// Example: an isolated integration target calls complete_packet without constructing a source parent.
// =============================================================================

// A fixture's panic is its failure report: expect and indexing name the broken premise.
#![allow(clippy::expect_used, clippy::indexing_slicing)]

use crate::plugin::ffi;
use crate::plugin::source_parent::startup::OriginalLaunchBootstrapReply;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::fd::OwnedFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;

pub fn complete_packet() {
    let (sender, receiver) =
        ffi::original_launch_fixture_socketpair().expect("real seqpacket pair");
    let payload = [0x5a_u8; 768];
    assert_eq!(
        ffi::send_original_launch_packet(&sender, &payload, &[]).expect("sent packet"),
        768
    );
    let mut original = OriginalLaunchBootstrapReply::holding();
    ffi::receive_original_launch_reply(&receiver, &mut original);
    assert!(original.returned);
    assert!(!original.framing_refused());
    assert_eq!(original.payload_bytes, payload.len());
    assert_eq!(original.payload, payload);
    assert_eq!(original.descriptor_count, 0);
    assert!(original.first_io.is_none());
}

pub fn empty_socket_keeps_actual_io() {
    let (_sender, receiver) =
        ffi::original_launch_fixture_socketpair().expect("real seqpacket pair");
    let mut original = OriginalLaunchBootstrapReply::holding();
    ffi::receive_original_launch_reply(&receiver, &mut original);
    let cause = original.first_io.as_ref().expect("actual EAGAIN error");
    let identity = cause as *const _;
    assert_eq!(cause.kind(), ErrorKind::WouldBlock);
    assert!(original.entered);
    assert!(!original.returned);
    assert_eq!(original.payload_bytes, 0);
    assert_eq!(original.descriptor_count, 0);
    assert_eq!(
        original.first_io.as_ref().expect("same retained error") as *const _,
        identity
    );
}

pub fn truncated_packet_keeps_initialized_prefix() {
    let (sender, receiver) =
        ffi::original_launch_fixture_socketpair().expect("real seqpacket pair");
    let payload = [0x71_u8; 1024];
    assert_eq!(
        ffi::send_original_launch_packet(&sender, &payload, &[]).expect("sent packet"),
        payload.len()
    );
    let mut original = OriginalLaunchBootstrapReply::holding();
    ffi::receive_original_launch_reply(&receiver, &mut original);
    assert!(original.returned);
    assert!(original.framing_refused());
    assert_ne!(original.flags & 32, 0);
    assert_eq!(original.payload_bytes, 768);
    assert_eq!(&original.payload[..], &payload[..768]);
    assert!(original.first_io.is_none());
}

pub fn three_rights_keep_actual_resource_identity() {
    let (sender, receiver) =
        ffi::original_launch_fixture_socketpair().expect("real seqpacket pair");
    let (writer, _peer) = UnixStream::pair().expect("actual resource pair");
    let descriptor: OwnedFd = writer.into();
    let writer = File::from(descriptor);
    let identity = writer.metadata().expect("original resource identity");
    let payload = [0x32_u8; 768];
    ffi::send_original_launch_packet(&sender, &payload, &[&writer, &writer, &writer])
        .expect("sent three rights");
    let mut original = OriginalLaunchBootstrapReply::holding();
    ffi::receive_original_launch_reply(&receiver, &mut original);
    assert!(!original.framing_refused());
    assert_eq!(original.descriptor_count, 3);
    for descriptor in original.descriptors.iter().flatten() {
        let observed = descriptor.metadata().expect("retained resource identity");
        assert_eq!(
            (observed.dev(), observed.ino()),
            (identity.dev(), identity.ino())
        );
    }
}

pub fn fourth_right_survives_refusal_until_whole_reply_drop() {
    let (sender, receiver) =
        ffi::original_launch_fixture_socketpair().expect("real seqpacket pair");
    let (writer, mut peer) = UnixStream::pair().expect("actual resource pair");
    peer.set_nonblocking(true)
        .expect("nonblocking resource peer");
    let descriptor: OwnedFd = writer.into();
    let writer = File::from(descriptor);
    let identity = writer.metadata().expect("original resource identity");
    let payload = [0x49_u8; 1024];
    ffi::send_original_launch_packet(&sender, &payload, &[&writer, &writer, &writer, &writer])
        .expect("sent four rights");
    let mut original = OriginalLaunchBootstrapReply::holding();
    ffi::receive_original_launch_reply(&receiver, &mut original);
    assert!(original.framing_refused());
    assert_eq!(original.descriptor_count, 4);
    assert_eq!(original.descriptors.iter().flatten().count(), 4);
    for descriptor in original.descriptors.iter().flatten() {
        let observed = descriptor.metadata().expect("retained resource identity");
        assert_eq!(
            (observed.dev(), observed.ino()),
            (identity.dev(), identity.ino())
        );
    }
    drop(writer);
    let mut byte = [0_u8; 1];
    assert_eq!(
        peer.read(&mut byte)
            .expect_err("all four received owners remain live")
            .kind(),
        ErrorKind::WouldBlock
    );
    drop(original);
    assert_eq!(
        peer.read(&mut byte)
            .expect("EOF after whole raw reply drops"),
        0
    );
}

pub fn hello_observations_keep_raw_owners_without_granting_authority() {
    let (sender, receiver) =
        ffi::original_launch_fixture_socketpair().expect("real seqpacket pair");
    let (writer, _peer) = UnixStream::pair().expect("actual descriptor source");
    let writer = File::from(OwnedFd::from(writer));
    let build = [0x47_u8; 32];
    let mut payload = [0_u8; 768];
    payload[..8].copy_from_slice(b"TFLCH001");
    payload[8..10].copy_from_slice(&1_u16.to_le_bytes());
    payload[10..12].copy_from_slice(&1_u16.to_le_bytes());
    payload[12..16].copy_from_slice(&4_u32.to_le_bytes());
    payload[16..24].copy_from_slice(&19_u64.to_le_bytes());
    payload[24..32].copy_from_slice(&1_u64.to_le_bytes());
    payload[48..56].copy_from_slice(&8_u64.to_le_bytes());
    payload[56..64].copy_from_slice(&3_u64.to_le_bytes());
    payload[64..96].copy_from_slice(&build);
    for (kind, record) in (1_u16..=8).zip(payload[128..].as_chunks_mut::<80>().0.iter_mut()) {
        record[..2].copy_from_slice(&kind.to_le_bytes());
    }
    ffi::send_original_launch_packet(&sender, &payload, &[&writer, &writer, &writer])
        .expect("sent original observation packet");
    let mut original = OriginalLaunchBootstrapReply::holding();
    ffi::receive_original_launch_reply(&receiver, &mut original);
    assert!(original.original_hello_observations_match(&build));
    let owners: Vec<_> = original
        .descriptors
        .iter()
        .flatten()
        .map(|file| {
            let metadata = file.metadata().expect("same received resource");
            (metadata.dev(), metadata.ino())
        })
        .collect();
    for offset in [0, 8, 10, 12, 24, 32, 40, 48, 56, 64, 96, 128, 130, 767] {
        let saved = original.payload[offset];
        original.payload[offset] ^= 0x80;
        assert!(!original.original_hello_observations_match(&build));
        original.payload[offset] = saved;
    }
    original.payload[16..24].fill(0);
    assert!(!original.original_hello_observations_match(&build));
    original.payload[16..24].copy_from_slice(&payload[16..24]);
    assert!(original.original_hello_observations_match(&build));
    for (file, identity) in original.descriptors.iter().flatten().zip(owners) {
        let metadata = file.metadata().expect("retained received resource");
        assert_eq!((metadata.dev(), metadata.ino()), identity);
    }
    assert_eq!(original.payload, payload);
}

pub fn namespace_kind_observation_uses_actual_kernel_handles() {
    for (path, expected) in [
        ("/proc/self/ns/user", 0x10000000),
        ("/proc/self/ns/cgroup", 0x02000000),
        ("/proc/self/ns/mnt", 0x00020000),
    ] {
        let file = File::open(path).expect("actual own namespace handle");
        let before = file.metadata().expect("original namespace identity");
        assert_eq!(
            ffi::observe_original_namespace_kind(&file).expect("actual kernel namespace type"),
            expected
        );
        let after = file.metadata().expect("same namespace retained");
        assert_eq!((before.dev(), before.ino()), (after.dev(), after.ino()));
    }
    let (writer, _peer) = UnixStream::pair().expect("actual nonnamespace handle");
    let file = File::from(OwnedFd::from(writer));
    let before = file.metadata().expect("original nonnamespace identity");
    let cause = ffi::observe_original_namespace_kind(&file)
        .expect_err("nonnamespace cannot impersonate a namespace");
    assert_eq!(cause.raw_os_error(), Some(25));
    let after = file.metadata().expect("refused handle remains owned");
    assert_eq!((before.dev(), before.ino()), (after.dev(), after.ino()));
}
