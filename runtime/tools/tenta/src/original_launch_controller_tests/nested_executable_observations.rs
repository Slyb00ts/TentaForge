// =============================================================================
// File: nested_executable_observations.rs
// Description: Exercises original installation phase fences and retained typed executable frames without manufacturing protected installation ownership.
// Example: actual ordinary-owned ELF Files preserve WrongOwner and never enter nested metadata or program-header reads.
// =============================================================================

use crate::original_launch_controller::*;
use std::alloc::Layout;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use tenta_serving::plugin::OriginalExecutableLoadCause;

// The two independently authored ELF fixtures are read at test time from outside `src`, so no
// non-Rust file is compiled into the binary (`this_binary_has_one_road_to_an_attestation`).
static ONE_BYTES: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| fixture("single-load.elf"));
static TWO_BYTES: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| fixture("two-loads.elf"));

fn fixture(name: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/original_launch_controller")
            .join(name),
    )
    .expect("the independently authored ELF fixture")
}

fn inputs() -> super::TestDirectory {
    super::TestDirectory::create("nested-executable")
}

fn original_file(root: &Path, name: &str, bytes: &[u8]) -> File {
    let mut file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(root.join(name))
        .expect("hold actual original File");
    file.write_all(bytes).expect("initialize actual File bytes");
    super::ordinary_owner(&root.join(name));
    file
}

fn deployment<const PH_CAPACITY: usize>(
    root: &Path,
    bytes: &[u8],
) -> OriginalInstalledDeployment<PH_CAPACITY> {
    let image = original_file(root, "image", bytes);
    assert_ne!(image.metadata().expect("actual fixture ownership").uid(), 0);
    let policy = original_file(root, "policy", b"actual unapproved installed policy\n");
    OriginalInstalledDeployment::holding(
        image,
        policy,
        vec![OriginalInstalledDirectoryObservation::holding(
            File::open(root).expect("hold original directory"),
        )],
    )
}

fn assert_inert<const PH_CAPACITY: usize>(owner: &OriginalInstalledDeployment<PH_CAPACITY>) {
    let frame = owner.original_executable_loads();
    assert!(!frame.entered());
    assert!(!frame.returned());
    assert!(frame.cause().is_none());
    assert!(frame.original_metadata().is_none());
    assert!(frame.original_io().is_none());
    assert!(frame.original_panic().is_none());
    assert!(frame.program_header_count().is_none());
    assert!(frame.page_size().is_none());
    assert!(frame.page_union_bytes().is_none());
    assert!(!frame.header().entered());
    assert!(!frame.header().returned());
    assert!(frame.header().initialized_bytes().is_empty());
    for index in 0..PH_CAPACITY {
        let header = frame.program_header(index).expect("initialized typed slot");
        assert!(!header.entered());
        assert!(!header.returned());
        assert!(header.initialized_bytes().is_empty());
        assert!(header.last_count().is_none());
        assert!(header.original_io().is_none());
        assert!(header.original_interrupted().is_none());
        assert!(frame.load(index).is_none());
    }
}

#[test]
fn typed_nonoptional_frame_is_held_before_any_installation_effect() {
    let path = inputs();
    let owner = deployment::<1>(&path, ONE_BYTES.as_slice());
    assert_eq!(
        owner.observation_outcome(),
        Err(OriginalInstallationObservationCause::NotObserved)
    );
    assert!(owner.original_image_metadata().is_none());
    assert_inert(&owner);
    let whole = Layout::for_value(&owner);
    let frame = Layout::for_value(owner.original_executable_loads());
    assert!(whole.size() >= frame.size());
    assert!(whole.align() >= frame.align());
    let initialized_ph = Layout::for_value(
        owner
            .original_executable_loads()
            .program_header(0)
            .expect("actual complete initialized slot"),
    );
    assert!(
        Layout::new::<OriginalInstalledDeployment<1>>().size()
            >= Layout::new::<OriginalInstalledDeployment<0>>().size() + initialized_ph.size()
    );
    assert!(
        Layout::new::<OriginalLaunchControllerConstruction<1>>().size()
            >= Layout::new::<OriginalInstalledDeployment<1>>().size()
    );
}

#[test]
fn explicit_executable_phase_before_installation_is_inert() {
    let path = inputs();
    let mut owner = deployment::<1>(&path, ONE_BYTES.as_slice());
    let frame_pointer = owner.original_executable_loads() as *const _;
    owner.observe_original_executable_loads();
    owner.observe_original_executable_loads();
    assert_eq!(
        owner.observation_outcome(),
        Err(OriginalInstallationObservationCause::NotObserved)
    );
    assert!(std::ptr::eq(
        frame_pointer,
        owner.original_executable_loads()
    ));
    assert!(owner.original_image_metadata().is_none());
    assert_inert(&owner);
}

#[test]
fn actual_wrong_owner_fences_both_literal_profiles_before_nested_reads() {
    for bytes in [ONE_BYTES.as_slice(), TWO_BYTES.as_slice()] {
        let path = inputs();
        let mut owner = deployment::<1>(&path, bytes);
        let frame_pointer = owner.original_executable_loads() as *const _;
        owner.observe_original_inputs();
        let metadata_pointer = owner
            .original_image_metadata()
            .expect("first actual installation metadata")
            as *const _;
        let image_inode = owner
            .original_image_metadata()
            .expect("first metadata")
            .ino();
        owner.observe_original_executable_loads();
        owner.observe_original_executable_loads();
        owner.observe_original_inputs();
        assert_eq!(
            owner.observation_outcome(),
            Err(OriginalInstallationObservationCause::WrongOwner)
        );
        assert!(std::ptr::eq(
            frame_pointer,
            owner.original_executable_loads()
        ));
        assert!(std::ptr::eq(
            metadata_pointer,
            owner.original_image_metadata().expect("original metadata")
        ));
        assert_eq!(
            owner
                .executable()
                .expect("same held image File")
                .metadata()
                .expect("actual held identity")
                .ino(),
            image_inode
        );
        assert_inert(&owner);
    }
}

#[test]
fn original_policy_ebadf_remains_owned_behind_wrong_owner_phase_fence() {
    let path = inputs();
    let image = original_file(&path, "image", ONE_BYTES.as_slice());
    let policy = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path.join("policy"))
        .expect("hold actual write-only policy File");
    let mut owner = OriginalInstalledDeployment::<1>::holding(
        image,
        policy,
        vec![OriginalInstalledDirectoryObservation::holding(
            File::open(&path).expect("hold actual directory"),
        )],
    );
    owner.observe_original_inputs();
    let error = owner
        .original_policy_input()
        .first_io()
        .expect("original kernel read error") as *const _;
    owner.observe_original_executable_loads();
    assert_eq!(
        owner.observation_outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    assert_eq!(
        owner.original_policy_input().first_cause(),
        Some(OriginalReadCause::Io)
    );
    let retained = owner
        .original_policy_input()
        .first_io()
        .expect("same original read error");
    assert_eq!(retained.raw_os_error(), Some(9));
    assert!(std::ptr::eq(error, retained));
    assert_inert(&owner);
}

#[test]
fn actual_path_replacement_never_reopens_the_original_executable_owner() {
    let path = inputs();
    let mut owner = deployment::<1>(&path, ONE_BYTES.as_slice());
    let original_inode = owner
        .executable()
        .expect("held original image")
        .metadata()
        .expect("original actual identity")
        .ino();
    fs::rename(path.join("image"), path.join("original-image"))
        .expect("move actual path while File remains owned");
    let replacement = original_file(&path, "image", TWO_BYTES.as_slice());
    assert_ne!(
        replacement.metadata().expect("replacement identity").ino(),
        original_inode
    );
    owner.observe_original_inputs();
    owner.observe_original_executable_loads();
    assert_eq!(
        owner.observation_outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    assert_eq!(
        owner
            .original_image_metadata()
            .expect("actual original metadata")
            .ino(),
        original_inode
    );
    let mut original_header = [0_u8; 64];
    let count = owner
        .executable()
        .expect("same original File")
        .read_at(&mut original_header, 0)
        .expect("independent actual held File identity read");
    assert_eq!(count, 64);
    assert_eq!(original_header, ONE_BYTES.as_slice()[..64]);
    assert_inert(&owner);
}

#[cfg(target_os = "linux")]
#[test]
fn actual_mapped_system_file_is_not_inferred_to_be_root_installed() {
    // The expectation is derived from the actual file this host has, never from a sandbox's uid
    // mapping (manager checkpoint 6 review, M1): a system file that is not root-owned is refused
    // as `WrongOwner` with no nested read; a root-owned one passes or fails the installation phase
    // on this host's real policy and directory, and a position-independent image is then refused
    // by the nested observer at its header, before any program header is read.
    let image = File::open("/usr/bin/readelf").expect("hold actual mapped system File");
    let metadata = image.metadata().expect("actual mapping");
    let mut header = [0_u8; 18];
    let header_read = image
        .read_at(&mut header, 0)
        .expect("actual ELF header prefix");
    let position_independent = header_read == header.len() && header[16..18] == [3, 0];
    let mut owner = OriginalInstalledDeployment::<16>::holding(
        image,
        File::open("/etc/os-release").expect("actual mapped policy input"),
        vec![OriginalInstalledDirectoryObservation::holding(
            File::open("/usr/bin").expect("actual mapped directory"),
        )],
    );
    owner.observe_original_inputs();
    let installation = owner.observation_outcome();
    owner.observe_original_executable_loads();
    if metadata.uid() != 0 || metadata.gid() != 0 {
        assert_eq!(
            installation,
            Err(OriginalInstallationObservationCause::WrongOwner)
        );
        assert_eq!(
            owner.observation_outcome(),
            Err(OriginalInstallationObservationCause::WrongOwner)
        );
        assert_eq!(
            owner
                .original_image_metadata()
                .expect("retained metadata")
                .uid(),
            metadata.uid()
        );
        assert_inert(&owner);
    } else if installation.is_err() {
        assert_eq!(owner.observation_outcome(), installation);
        assert_inert(&owner);
    } else if position_independent {
        assert_eq!(
            owner.observation_outcome(),
            Err(OriginalInstallationObservationCause::ExecutableLoads(
                OriginalExecutableLoadCause::HeaderGeometry
            ))
        );
    }
}

#[test]
fn whole_controller_preserves_failed_installation_and_reentry_fence() {
    let path = inputs();
    let installation = deployment::<2>(&path, TWO_BYTES.as_slice());
    let enforcement = OriginalEnforcementConstruction::holding(
        Vec::new(),
        OriginalRootCapacityInputs::holding(None, None, None),
    );
    let initial = OriginalInitialControlConstruction::holding(
        enforcement,
        std::array::from_fn(|_| Vec::new()),
    );
    let mut controller = OriginalLaunchControllerConstruction::holding(
        installation,
        OriginalInvocation::holding(vec![OsString::from("unapproved-fixture")], Vec::new()),
        initial,
    );
    controller.observe_original_executable_loads();
    assert_eq!(
        controller.installation().observation_outcome(),
        Err(OriginalInstallationObservationCause::NotObserved)
    );
    assert_inert(controller.installation());
    controller.observe_installation_inputs();
    controller.observe_original_executable_loads();
    assert_eq!(
        controller.installation().observation_outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    assert!(controller.first_cause().is_none());
    assert_inert(controller.installation());
    controller.observe_installation_inputs();
    controller.observe_original_executable_loads();
    assert_eq!(
        controller.first_cause(),
        Some(OriginalControllerCause::Reentry)
    );
    assert_eq!(
        controller.installation().observation_outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    assert_inert(controller.installation());
    assert_eq!(controller.missing_deployment_producers().len(), 6);
    assert_eq!(controller.initial_controls().missing_basis().len(), 8);
}
