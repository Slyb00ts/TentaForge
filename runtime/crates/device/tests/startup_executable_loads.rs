// =============================================================================
// File: startup_executable_loads.rs
// Description: Exercises retained executable observations on original files without launch authority.
// Example: cargo test -p tenta-device --test startup_executable_loads
// =============================================================================

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use tenta_device::plugin::{
    OriginalExecutableLoadCause as Cause, OriginalExecutableLoadObservation,
    observe_original_executable_loads,
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct OriginalFile {
    path: std::path::PathBuf,
    file: File,
}

impl OriginalFile {
    fn holding(bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!(
            "tenta-original-load-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.write_all(bytes).unwrap();
        Self { path, file }
    }
}

impl Drop for OriginalFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).unwrap();
    }
}

const GOOD: &[u8] = include_bytes!("fixtures/startup_executable_loads/one-load-geometry.bin");

#[test]
fn original_literal_corpus_preserves_first_frontier_and_inert_owner() {
    let cases: &[(&[u8], Option<Cause>)] = &[
        (GOOD, None),
        (
            include_bytes!("fixtures/startup_executable_loads/header-short.bin"),
            Some(Cause::HeaderEof),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/phnum-zero.bin"),
            Some(Cause::Count),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/phnum-over-proposed-budget.bin"),
            Some(Cause::Count),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/table-offset-overflow.bin"),
            Some(Cause::Arithmetic),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/filesz-over-memsz.bin"),
            Some(Cause::LoadTruncated),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/file-range-overflow.bin"),
            Some(Cause::Arithmetic),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/memory-range-overflow.bin"),
            Some(Cause::Arithmetic),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/alignment-non-power.bin"),
            Some(Cause::SourceAlignment),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/alignment-incongruent.bin"),
            Some(Cause::SourceAlignment),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/interpreter-header.bin"),
            Some(Cause::StaticProfile),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/dynamic-header.bin"),
            Some(Cause::StaticProfile),
        ),
        (
            include_bytes!("fixtures/startup_executable_loads/table-prefix-truncated.bin"),
            Some(Cause::TableTruncated),
        ),
    ];
    for &(bytes, cause) in cases {
        let original = OriginalFile::holding(bytes);
        let mut body = OriginalExecutableLoadObservation::<16>::holding();
        observe_original_executable_loads(&original.file, &mut body);
        assert_eq!(body.cause(), cause);
        assert!(body.entered() && body.returned());
        let prefix = body.header().initialized_bytes().to_vec();
        let pointer = body.header().initialized_bytes().as_ptr();
        if cause == Some(Cause::TableTruncated) {
            assert!(!body.program_header(0).unwrap().entered());
            assert!(
                body.program_header(0)
                    .unwrap()
                    .initialized_bytes()
                    .is_empty()
            );
        }
        original.file.set_len(0).unwrap();
        observe_original_executable_loads(&original.file, &mut body);
        assert_eq!(body.cause(), cause);
        assert_eq!(body.header().initialized_bytes(), prefix);
        assert_eq!(body.header().initialized_bytes().as_ptr(), pointer);
    }
}

#[test]
fn actual_page_congruence_is_independent_of_zero_or_one_source_alignment() {
    for alignment in [0u64, 1] {
        let mut bytes = GOOD.to_vec();
        bytes[80..88].copy_from_slice(&1u64.to_le_bytes());
        bytes[96..104].copy_from_slice(&0u64.to_le_bytes());
        bytes[104..112].copy_from_slice(&0u64.to_le_bytes());
        bytes[112..120].copy_from_slice(&alignment.to_le_bytes());
        let original = OriginalFile::holding(&bytes);
        let mut body = OriginalExecutableLoadObservation::<1>::holding();
        observe_original_executable_loads(&original.file, &mut body);
        assert_eq!(body.cause(), Some(Cause::PageAlignment));
        assert!(body.page_size().unwrap() > 1);
        assert_eq!(
            body.program_header(0).unwrap().initialized_bytes(),
            &bytes[64..120]
        );
    }
}

#[test]
fn nonaligned_zero_memory_load_contributes_no_page() {
    let mut bytes = GOOD.to_vec();
    bytes[72..80].copy_from_slice(&17u64.to_le_bytes());
    bytes[80..88].copy_from_slice(&17u64.to_le_bytes());
    bytes[96..104].copy_from_slice(&0u64.to_le_bytes());
    bytes[104..112].copy_from_slice(&0u64.to_le_bytes());
    bytes[112..120].copy_from_slice(&0u64.to_le_bytes());
    let original = OriginalFile::holding(&bytes);
    let mut body = OriginalExecutableLoadObservation::<1>::holding();
    observe_original_executable_loads(&original.file, &mut body);
    assert_eq!(body.cause(), None);
    assert_eq!(body.page_union_bytes(), Some(0));
    assert_eq!(body.load(0).unwrap().memory_size, 0);
}

#[test]
fn exact_capacity_and_extended_count_do_not_enter_truncated_iteration() {
    for count in [0u16, 2, 0xffff] {
        let mut bytes = GOOD.to_vec();
        bytes[56..58].copy_from_slice(&count.to_le_bytes());
        let original = OriginalFile::holding(&bytes);
        let mut body = OriginalExecutableLoadObservation::<1>::holding();
        observe_original_executable_loads(&original.file, &mut body);
        assert_eq!(body.cause(), Some(Cause::Count));
        assert!(!body.program_header(0).unwrap().entered());
    }
    let original = OriginalFile::holding(GOOD);
    let mut zero = OriginalExecutableLoadObservation::<0>::holding();
    observe_original_executable_loads(&original.file, &mut zero);
    assert_eq!(zero.cause(), Some(Cause::Count));
    let mut exact = OriginalExecutableLoadObservation::<1>::holding();
    observe_original_executable_loads(&original.file, &mut exact);
    assert_eq!(exact.cause(), None);
    assert_eq!(
        exact.program_header(0).unwrap().initialized_bytes().len(),
        56
    );
}

#[test]
fn raw_directory_read_error_stays_in_original_header_after_inert_retry() {
    let directory = File::open(std::env::temp_dir()).unwrap();
    let mut body = OriginalExecutableLoadObservation::<1>::holding();
    observe_original_executable_loads(&directory, &mut body);
    assert_eq!(body.cause(), Some(Cause::Io));
    let original = body.header().original_io().unwrap() as *const std::io::Error;
    assert!(body.header().initialized_bytes().is_empty());
    observe_original_executable_loads(&directory, &mut body);
    assert_eq!(
        body.header().original_io().unwrap() as *const std::io::Error,
        original
    );
    assert!(body.original_metadata().unwrap().is_dir());
}

#[test]
fn in_file_memory_refusal_stops_before_later_interpreter_record() {
    for bytes in [
        &include_bytes!("fixtures/startup_executable_loads/in-file-memory-geometry.bin")[..],
        &include_bytes!(
            "fixtures/startup_executable_loads/source-order-memory-before-interpreter.bin"
        )[..],
    ] {
        let original = OriginalFile::holding(bytes);
        let mut body = OriginalExecutableLoadObservation::<3>::holding();
        observe_original_executable_loads(&original.file, &mut body);
        assert_eq!(body.cause(), Some(Cause::MemoryGeometry));
        assert_eq!(body.page_size(), None);
        assert!(!body.program_header(2).unwrap().entered());
        if body.program_header_count() == Some(3) {
            assert_eq!(
                body.program_header(1).unwrap().initialized_bytes(),
                &bytes[120..176]
            );
        }
    }
}

#[test]
fn overlapping_original_loads_count_the_actual_page_once() {
    let bytes = include_bytes!("fixtures/startup_executable_loads/overlapping-loads.bin");
    let original = OriginalFile::holding(bytes);
    let mut body = OriginalExecutableLoadObservation::<2>::holding();
    observe_original_executable_loads(&original.file, &mut body);
    assert_eq!(body.cause(), None);
    assert_eq!(
        body.page_union_bytes(),
        Some(body.page_size().unwrap() as u64)
    );
    assert_eq!(
        body.program_header(0).unwrap().initialized_bytes(),
        &bytes[64..120]
    );
    assert_eq!(
        body.program_header(1).unwrap().initialized_bytes(),
        &bytes[120..176]
    );
}

#[test]
fn additional_header_geometry_retains_each_original_bad_field_before_table_entry() {
    for bytes in [
        &include_bytes!("fixtures/startup_executable_loads/header-magic.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-class.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-endian.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-identity-version.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-type.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-machine.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-version.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-header-width.bin")[..],
        &include_bytes!("fixtures/startup_executable_loads/header-program-header-width.bin")[..],
    ] {
        let original = OriginalFile::holding(bytes);
        let mut body = OriginalExecutableLoadObservation::<1>::holding();
        observe_original_executable_loads(&original.file, &mut body);
        assert_eq!(body.cause(), Some(Cause::HeaderGeometry));
        assert_eq!(body.header().initialized_bytes(), &bytes[..64]);
        assert!(!body.program_header(0).unwrap().entered());
        assert_eq!(body.program_header_count(), None);
        assert_eq!(body.page_size(), None);
    }
}

#[test]
fn additional_original_file_identity_survives_path_replacement() {
    use std::os::unix::fs::MetadataExt;
    let original = OriginalFile::holding(GOOD);
    let original_inode = original.file.metadata().unwrap().ino();
    std::fs::remove_file(&original.path).unwrap();
    std::fs::write(
        &original.path,
        b"replaced path is not the original executable",
    )
    .unwrap();
    let replacement_inode = std::fs::metadata(&original.path).unwrap().ino();
    assert_ne!(original_inode, replacement_inode);
    let mut body = OriginalExecutableLoadObservation::<1>::holding();
    observe_original_executable_loads(&original.file, &mut body);
    assert_eq!(body.cause(), None);
    assert_eq!(body.original_metadata().unwrap().ino(), original_inode);
    assert_eq!(body.header().initialized_bytes(), &GOOD[..64]);
    assert_eq!(
        body.program_header(0).unwrap().initialized_bytes(),
        &GOOD[64..120]
    );
}

#[cfg(feature = "fixture")]
#[test]
fn coordinated_actual_eof_keeps_partial_header_after_original_preflight() {
    use tenta_device::plugin::fixture::executable_loads::{
        Continue, Coordination, Stage, with_coordination,
    };
    let original = OriginalFile::holding(GOOD);
    let mut body = OriginalExecutableLoadObservation::<1>::holding();
    let pointer = body.header().initialized_bytes().as_ptr();
    let (reached, receiver) = std::sync::mpsc::channel();
    let (resume, acknowledgement) = std::sync::mpsc::channel();
    let file = &original.file;
    std::thread::scope(|scope| {
        scope.spawn(move || {
            assert_eq!(
                receiver
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap(),
                Stage::AfterTablePreflight
            );
            file.set_len(80).unwrap();
            resume.send(Continue::Read).unwrap();
        });
        with_coordination(
            Coordination::holding(Stage::AfterTablePreflight, reached, acknowledgement),
            || {
                observe_original_executable_loads(&original.file, &mut body);
            },
        );
    });
    assert_eq!(body.cause(), Some(Cause::ProgramHeaderEof));
    assert_eq!(body.original_metadata().unwrap().len(), GOOD.len() as u64);
    assert_eq!(original.file.metadata().unwrap().len(), 80);
    assert_eq!(body.header().initialized_bytes().as_ptr(), pointer);
    assert_eq!(body.header().initialized_bytes(), &GOOD[..64]);
    assert_eq!(
        body.program_header(0).unwrap().initialized_bytes(),
        &GOOD[64..80]
    );
    assert_eq!(body.program_header(0).unwrap().last_count(), Some(0));
    assert!(body.program_header(0).unwrap().returned());
    assert_eq!(body.page_size(), None);
    original.file.set_len(GOOD.len() as u64).unwrap();
    observe_original_executable_loads(&original.file, &mut body);
    assert_eq!(body.cause(), Some(Cause::ProgramHeaderEof));
    assert_eq!(
        body.program_header(0).unwrap().initialized_bytes(),
        &GOOD[64..80]
    );
}

#[cfg(feature = "fixture")]
#[test]
fn coordinated_later_eof_preserves_completed_earlier_program_header() {
    use tenta_device::plugin::fixture::executable_loads::{
        Continue, Coordination, Stage, with_coordination,
    };
    let bytes = include_bytes!("fixtures/startup_executable_loads/overlapping-loads.bin");
    let original = OriginalFile::holding(bytes);
    let mut body = OriginalExecutableLoadObservation::<2>::holding();
    let (reached, receiver) = std::sync::mpsc::channel();
    let (resume, acknowledgement) = std::sync::mpsc::channel();
    let file = &original.file;
    std::thread::scope(|scope| {
        scope.spawn(move || {
            assert_eq!(
                receiver
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap(),
                Stage::BeforeProgramHeader(1)
            );
            file.set_len(160).unwrap();
            resume.send(Continue::Read).unwrap();
        });
        with_coordination(
            Coordination::holding(Stage::BeforeProgramHeader(1), reached, acknowledgement),
            || {
                observe_original_executable_loads(&original.file, &mut body);
            },
        );
    });
    assert_eq!(body.cause(), Some(Cause::ProgramHeaderEof));
    assert_eq!(body.original_metadata().unwrap().len(), bytes.len() as u64);
    assert_eq!(
        body.program_header(0).unwrap().initialized_bytes(),
        &bytes[64..120]
    );
    assert_eq!(
        body.program_header(1).unwrap().initialized_bytes(),
        &bytes[120..160]
    );
    assert_eq!(body.program_header(1).unwrap().last_count(), Some(0));
    assert_eq!(body.load(0).unwrap().memory_size, 1);
    assert_eq!(body.page_size(), None);
}

#[cfg(feature = "fixture")]
#[test]
fn coordinated_scheduling_panic_keeps_original_payload_and_inert_body() {
    use tenta_device::plugin::fixture::executable_loads::{
        Continue, Coordination, InjectedPanic, Stage, with_coordination,
    };
    let original = OriginalFile::holding(GOOD);
    let mut body = OriginalExecutableLoadObservation::<1>::holding();
    let payload = Box::new(InjectedPanic(0x5641));
    let identity = &*payload as *const InjectedPanic;
    let (reached, receiver) = std::sync::mpsc::channel();
    let (resume, acknowledgement) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            assert_eq!(
                receiver
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap(),
                Stage::AfterTablePreflight
            );
            resume.send(Continue::Panic(payload)).unwrap();
        });
        with_coordination(
            Coordination::holding(Stage::AfterTablePreflight, reached, acknowledgement),
            || {
                observe_original_executable_loads(&original.file, &mut body);
            },
        );
    });
    assert_eq!(body.cause(), Some(Cause::Panic));
    // The payload is lent out opaquely (TF-P02-042), so the test proves it is the injected
    // allocation by address rather than by downcasting it.
    assert_eq!(
        body.original_panic().unwrap().address(),
        identity.cast::<()>()
    );
    assert!(!body.program_header(0).unwrap().entered());
    let (reached, receiver) = std::sync::mpsc::channel();
    let (_resume, acknowledgement) = std::sync::mpsc::channel();
    with_coordination(
        Coordination::holding(Stage::AfterTablePreflight, reached, acknowledgement),
        || observe_original_executable_loads(&original.file, &mut body),
    );
    assert!(receiver.try_recv().is_err());
    assert_eq!(
        body.original_panic().unwrap().address(),
        identity.cast::<()>()
    );
}

#[cfg(feature = "fixture")]
#[test]
fn coordinated_hook_never_precedes_an_earlier_count_refusal() {
    use tenta_device::plugin::fixture::executable_loads::{Coordination, Stage, with_coordination};
    let mut bytes = GOOD.to_vec();
    bytes[56..58].copy_from_slice(&2u16.to_le_bytes());
    let original = OriginalFile::holding(&bytes);
    let mut body = OriginalExecutableLoadObservation::<1>::holding();
    let (reached, receiver) = std::sync::mpsc::channel();
    let (_resume, acknowledgement) = std::sync::mpsc::channel();
    with_coordination(
        Coordination::holding(Stage::AfterTablePreflight, reached, acknowledgement),
        || {
            observe_original_executable_loads(&original.file, &mut body);
        },
    );
    assert_eq!(body.cause(), Some(Cause::Count));
    assert!(receiver.try_recv().is_err());
    assert!(!body.program_header(0).unwrap().entered());
}

#[cfg(feature = "fixture")]
#[test]
fn coordinated_disconnect_closes_fixture_state_before_same_thread_reuse() {
    use tenta_device::plugin::fixture::executable_loads::{
        Continue, Coordination, Stage, with_coordination,
    };
    let original = OriginalFile::holding(GOOD);
    let mut failed = OriginalExecutableLoadObservation::<1>::holding();
    let (reached, receiver) = std::sync::mpsc::channel();
    let (resume, acknowledgement) = std::sync::mpsc::channel();
    drop(resume);
    with_coordination(
        Coordination::holding(Stage::AfterTablePreflight, reached, acknowledgement),
        || {
            observe_original_executable_loads(&original.file, &mut failed);
        },
    );
    assert_eq!(receiver.recv().unwrap(), Stage::AfterTablePreflight);
    assert_eq!(failed.cause(), Some(Cause::Panic));
    let original_panic = failed.original_panic().unwrap();
    assert!(!failed.program_header(0).unwrap().entered());
    let clear_original = OriginalFile::holding(GOOD);
    let mut clear = OriginalExecutableLoadObservation::<1>::holding();
    let (reached, receiver) = std::sync::mpsc::channel();
    let (resume, acknowledgement) = std::sync::mpsc::channel();
    resume.send(Continue::Read).unwrap();
    with_coordination(
        Coordination::holding(Stage::AfterTablePreflight, reached, acknowledgement),
        || {
            observe_original_executable_loads(&clear_original.file, &mut clear);
        },
    );
    assert_eq!(receiver.recv().unwrap(), Stage::AfterTablePreflight);
    assert_eq!(clear.cause(), None);
    assert_eq!(failed.cause(), Some(Cause::Panic));
    assert!(original_panic.is_same(failed.original_panic().unwrap()));
    assert_eq!(failed.header().initialized_bytes(), &GOOD[..64]);
}
