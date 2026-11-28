// =============================================================================
// File: installation_observations.rs
// Description: Exercises retained actual installation File metadata, bounded policy input and refusal custody without authenticating administrator policy.
// Example: ordinary sandbox-owned inputs remain failed deployment prerequisites even though their original bodies can be observed.
// =============================================================================

use crate::original_launch_controller::*;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

fn inputs() -> super::TestDirectory {
    super::TestDirectory::create("installation")
}

fn original_file(root: &Path, name: &str, bytes: &[u8]) -> File {
    let mut file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(root.join(name))
        .expect("open original ordinary input File");
    file.write_all(bytes)
        .expect("initialize actual original File bytes");
    super::ordinary_owner(&root.join(name));
    file
}

#[test]
fn ordinary_owned_directory_is_not_an_administrator_installation_directory() {
    let path = inputs();
    let original = File::open(&path).expect("original directory");
    let inode = original.metadata().expect("actual original metadata").ino();
    let mut owner = OriginalInstalledDirectoryObservation::holding(original);
    owner.observe();
    assert_eq!(
        owner.outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    assert_eq!(
        owner
            .original_file()
            .metadata()
            .expect("same held File")
            .ino(),
        inode
    );
    assert_eq!(
        owner
            .original_metadata()
            .expect("retained actual metadata")
            .ino(),
        inode
    );
    assert!(owner.first_io().is_none());
}

#[test]
fn actual_regular_file_is_not_an_installation_directory() {
    let path = inputs();
    let original = original_file(&path, "file", b"actual bytes");
    let inode = original.metadata().expect("actual original metadata").ino();
    let mut owner = OriginalInstalledDirectoryObservation::holding(original);
    owner.observe();
    assert_eq!(
        owner.outcome(),
        Err(OriginalInstallationObservationCause::WrongFileType)
    );
    assert_eq!(
        owner
            .original_file()
            .metadata()
            .expect("held original file")
            .ino(),
        inode
    );
}

#[test]
fn whole_deployment_keeps_policy_input_and_original_metadata_despite_wrong_owner() {
    let path = inputs();
    let image = original_file(&path, "image", b"original unapproved image input");
    let image_inode = image.metadata().expect("original image metadata").ino();
    let policy = original_file(&path, "policy", b"original unapproved policy body\n");
    let policy_inode = policy.metadata().expect("original policy metadata").ino();
    let directory =
        OriginalInstalledDirectoryObservation::holding(File::open(&path).expect("directory owner"));
    let mut owner = OriginalInstalledDeployment::<0>::holding(image, policy, vec![directory]);
    owner.observe_original_inputs();
    assert_eq!(
        owner.observation_outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    assert_eq!(
        owner
            .original_image_metadata()
            .expect("retained image metadata")
            .ino(),
        image_inode
    );
    assert_eq!(
        owner.original_policy_input().initialized_prefix(),
        b"original unapproved policy body\n"
    );
    assert_eq!(
        owner
            .policy()
            .expect("retained original policy")
            .metadata()
            .expect("held original policy File")
            .ino(),
        policy_inode
    );
    assert_eq!(
        owner.installation_directories()[0].outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
}

#[test]
fn original_policy_io_error_remains_owned_when_a_different_component_refuses() {
    let path = inputs();
    let image = original_file(&path, "image", b"original image");
    let policy = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path.join("policy"))
        .expect("retain write-only original policy File");
    let policy_inode = policy.metadata().expect("actual original metadata").ino();
    let directory =
        OriginalInstalledDirectoryObservation::holding(File::open(&path).expect("directory owner"));
    let mut owner = OriginalInstalledDeployment::<0>::holding(image, policy, vec![directory]);
    owner.observe_original_inputs();
    assert_eq!(
        owner.observation_outcome(),
        Err(OriginalInstallationObservationCause::WrongOwner)
    );
    let original = owner.original_policy_input();
    assert_eq!(
        original
            .first_io()
            .expect("retain actual policy read error")
            .raw_os_error(),
        Some(9)
    );
    assert_eq!(original.first_cause(), Some(OriginalReadCause::Io));
    assert_eq!(
        original
            .original_file()
            .expect("retained original policy File")
            .metadata()
            .expect("same held failed File")
            .ino(),
        policy_inode
    );
}
