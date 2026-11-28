// =============================================================================
// File: partition_controls.rs
// Description: Uses real retained files to test every-ancestor partition arithmetic and incomplete deployment boundaries.
// Example: cargo test -p tenta partition_controls checks the frozen component corpus without launching a child.
// =============================================================================

use crate::original_launch_controller::*;
use std::alloc::Layout;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;

struct Inputs {
    root: super::TestDirectory,
    next_file: usize,
}

impl Inputs {
    fn new() -> Self {
        let root = super::TestDirectory::create("controls");
        Self { root, next_file: 0 }
    }

    fn file(&mut self, bytes: &[u8]) -> File {
        let path = self.root.join(format!("input-{}", self.next_file));
        self.next_file += 1;
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(path)
            .expect("open original control file");
        file.write_all(bytes).expect("write actual original input");
        file
    }

    fn capacity(&mut self, bytes: u64) -> File {
        self.file(format!("{bytes}\n").as_bytes())
    }

    fn ancestor(&mut self, limit: u64, child: u64, sibling: &[u64]) -> OriginalAncestorSources {
        let directory = File::open(&self.root).expect("retain original directory handle");
        let limit = self.capacity(limit);
        let child_limit = self.capacity(child);
        let service_limit = Some(self.capacity(100));
        let siblings = sibling
            .iter()
            .map(|&limit| OriginalControlInput::holding(self.capacity(limit)))
            .collect();
        let direct_charges = Some(self.capacity(20));
        let other_promises = Some(self.capacity(10));
        let charge_coverage = Some(self.capacity(30));
        let membership = self.file(b"10\n11\n");
        OriginalAncestorSources {
            directory,
            limit,
            child_limit,
            service_limit,
            siblings,
            direct_charges,
            other_promises,
            charge_coverage,
            membership,
        }
    }

    fn root_capacity(&mut self) -> OriginalRootCapacityInputs {
        let capacity = self.capacity(5000);
        let other = self.capacity(1000);
        let coverage = self.capacity(50);
        OriginalRootCapacityInputs::holding(Some(capacity), Some(other), Some(coverage))
    }

    fn enforcement(
        &mut self,
        sources: Vec<OriginalAncestorSources>,
    ) -> OriginalEnforcementConstruction {
        let root = self.root_capacity();
        let ancestors = sources
            .into_iter()
            .map(OriginalAncestorInputs::holding)
            .collect();
        OriginalEnforcementConstruction::holding(ancestors, root)
    }
}

fn observe_and_check(owner: &mut OriginalEnforcementConstruction) {
    owner.observe();
    owner.observe_continuity();
    owner.check_partition();
}

#[test]
fn every_ancestor_is_checked_against_retained_nonchild_demands() {
    let mut files = Inputs::new();
    let outer = files.ancestor(1000, 200, &[200, 50]);
    let inner = files.ancestor(800, 200, &[400]);
    let mut owner = files.enforcement(vec![outer, inner]);
    observe_and_check(&mut owner);
    assert_eq!(
        owner.outcome(),
        Ok(&PartitionArithmeticObservation {
            child_limit: 200,
            minimum_remaining: 240,
            ancestor_count: 2,
        })
    );
    assert_eq!(
        owner.ancestors()[0]
            .outcome()
            .expect("outer arithmetic")
            .available,
        590
    );
    assert_eq!(
        owner.ancestors()[1]
            .outcome()
            .expect("inner arithmetic")
            .available,
        240
    );
}

#[test]
fn second_ancestor_refuses_overcommit_even_when_leaf_limit_is_finite() {
    let mut files = Inputs::new();
    let outer = files.ancestor(1000, 250, &[200, 50]);
    let inner = files.ancestor(800, 250, &[400]);
    let mut owner = files.enforcement(vec![outer, inner]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::InsufficientCapacity));
    assert!(owner.ancestors()[0].outcome().is_ok());
    assert_eq!(
        owner.ancestors()[1].outcome(),
        Err(PartitionIssue::InsufficientCapacity)
    );
}

#[test]
fn root_physical_partition_also_counts_outermost_service_and_siblings() {
    let mut files = Inputs::new();
    let ancestor = OriginalAncestorInputs::holding(files.ancestor(1000, 200, &[200, 50]));
    let capacity = files.capacity(1500);
    let other = files.capacity(1000);
    let coverage = files.capacity(50);
    let root = OriginalRootCapacityInputs::holding(Some(capacity), Some(other), Some(coverage));
    let mut owner = OriginalEnforcementConstruction::holding(vec![ancestor], root);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::InsufficientCapacity));
}

#[test]
fn unlimited_sibling_never_becomes_zero() {
    let mut files = Inputs::new();
    let mut ancestor = files.ancestor(1000, 200, &[]);
    ancestor
        .siblings
        .push(OriginalControlInput::holding(files.file(b"max\n")));
    let mut owner = files.enforcement(vec![ancestor]);
    observe_and_check(&mut owner);
    assert_eq!(
        owner.outcome(),
        Err(PartitionIssue::Unlimited(PartitionField::Sibling(0)))
    );
}

#[test]
fn absent_direct_charge_or_coverage_bound_remains_unknown() {
    for field in [
        PartitionField::DirectCharges,
        PartitionField::ChargeCoverage,
    ] {
        let mut files = Inputs::new();
        let mut ancestor = files.ancestor(1000, 200, &[200]);
        if field == PartitionField::DirectCharges {
            ancestor.direct_charges = None;
        } else {
            ancestor.charge_coverage = None;
        }
        let mut owner = files.enforcement(vec![ancestor]);
        observe_and_check(&mut owner);
        assert_eq!(owner.outcome(), Err(PartitionIssue::Unknown(field)));
    }
}

#[test]
fn absent_root_physical_partition_remains_unknown() {
    let mut files = Inputs::new();
    let ancestor = OriginalAncestorInputs::holding(files.ancestor(1000, 200, &[]));
    let root =
        OriginalRootCapacityInputs::holding(None, Some(files.capacity(0)), Some(files.capacity(0)));
    let mut owner = OriginalEnforcementConstruction::holding(vec![ancestor], root);
    observe_and_check(&mut owner);
    assert_eq!(
        owner.outcome(),
        Err(PartitionIssue::Unknown(
            PartitionField::RootPhysicalCapacity
        ))
    );
}

#[test]
fn simultaneous_nonchild_sum_overflow_is_retained() {
    let mut files = Inputs::new();
    let mut ancestor = files.ancestor(u64::MAX, 200, &[1]);
    ancestor.service_limit = Some(files.capacity(u64::MAX));
    let mut owner = files.enforcement(vec![ancestor]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::Overflow));
}

#[test]
fn numeric_input_overflow_is_distinct_from_unknown_or_unlimited() {
    let mut files = Inputs::new();
    let mut ancestor = files.ancestor(1000, 200, &[]);
    ancestor.limit = files.file(b"18446744073709551616\n");
    let mut owner = files.enforcement(vec![ancestor]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::Overflow));
}

#[test]
fn malformed_bound_is_not_a_decimal_prefix() {
    for bytes in [
        b"1000 trailing\n".as_slice(),
        b"+1000\n",
        b"1000\n\n",
        b"",
        b"1000\0",
    ] {
        let mut files = Inputs::new();
        let mut ancestor = files.ancestor(1000, 200, &[]);
        ancestor.limit = files.file(bytes);
        let mut owner = files.enforcement(vec![ancestor]);
        observe_and_check(&mut owner);
        assert_eq!(owner.outcome(), Err(PartitionIssue::MalformedBound));
    }
}

#[test]
fn changed_membership_keeps_both_original_file_observations() {
    let mut files = Inputs::new();
    let ancestor = files.ancestor(1000, 200, &[]);
    let membership_inode = ancestor
        .membership
        .metadata()
        .expect("membership metadata")
        .ino();
    let changed_path = files.root.join(format!("input-{}", files.next_file - 1));
    let mut owner = files.enforcement(vec![ancestor]);
    owner.observe();
    fs::write(&changed_path, b"10\n12\n").expect("mutate actual same file");
    owner.observe_continuity();
    owner.check_partition();
    assert_eq!(owner.outcome(), Err(PartitionIssue::ChangedMembership));
    assert_eq!(
        File::open(changed_path)
            .expect("same original control file")
            .metadata()
            .expect("metadata")
            .ino(),
        membership_inode
    );
}

#[test]
fn changed_limit_fences_new_partition_calculation() {
    let mut files = Inputs::new();
    let ancestor = files.ancestor(1000, 200, &[]);
    let limit_path = files.root.join("input-0");
    let mut owner = files.enforcement(vec![ancestor]);
    owner.observe();
    fs::write(limit_path, b"900\n").expect("mutate retained original limit file");
    owner.observe_continuity();
    owner.check_partition();
    assert_eq!(owner.outcome(), Err(PartitionIssue::ChangedControl));
}

#[test]
fn duplicate_or_malformed_membership_does_not_complete() {
    for (bytes, expected) in [
        (b"10\n10\n".as_slice(), PartitionIssue::DuplicateMembership),
        (b"10\n\n", PartitionIssue::MalformedMembership),
        (b"0\n", PartitionIssue::MalformedMembership),
        (b"2147483648\n", PartitionIssue::MalformedMembership),
        (b"10", PartitionIssue::MalformedMembership),
    ] {
        let mut files = Inputs::new();
        let mut ancestor = files.ancestor(1000, 200, &[]);
        ancestor.membership = files.file(bytes);
        let mut owner = files.enforcement(vec![ancestor]);
        observe_and_check(&mut owner);
        assert_eq!(owner.outcome(), Err(expected));
    }
}

#[test]
fn mismatched_child_limits_are_not_combined_into_a_ready_domain() {
    let mut files = Inputs::new();
    let outer = files.ancestor(1000, 200, &[]);
    let inner = files.ancestor(800, 201, &[]);
    let mut owner = files.enforcement(vec![outer, inner]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::ChildLimitMismatch));
}

#[test]
fn empty_ancestor_chain_cannot_complete_from_root_capacity_alone() {
    let mut files = Inputs::new();
    let mut owner = files.enforcement(vec![]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::MissingAncestor));
}

#[test]
fn read_failure_retains_actual_file_and_original_os_error() {
    let mut files = Inputs::new();
    let mut ancestor = files.ancestor(1000, 200, &[]);
    let failed = files.root.join("unreadable-original");
    let original = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&failed)
        .expect("write-only file");
    let inode = original.metadata().expect("original metadata").ino();
    let custody = OriginalControlInput::holding(original);
    assert_eq!(
        custody
            .original_file()
            .expect("retained original File")
            .metadata()
            .expect("held original")
            .ino(),
        inode
    );
    ancestor.siblings.push(custody);
    let mut owner = files.enforcement(vec![ancestor]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::InputObservation));
    let retained = &owner.ancestors()[0].sibling_inputs()[0];
    assert_eq!(
        retained
            .original_file()
            .expect("retained original File")
            .metadata()
            .expect("held original failed file")
            .ino(),
        inode
    );
    assert_eq!(
        retained
            .first_io()
            .expect("actual original syscall error")
            .raw_os_error(),
        Some(9)
    );
    assert_eq!(retained.first_cause(), Some(OriginalReadCause::Io));
}

#[test]
fn excessive_file_input_is_retained_without_accepting_a_finite_prefix() {
    let mut files = Inputs::new();
    let mut ancestor = files.ancestor(1000, 200, &[]);
    let mut bytes = vec![b'0'; 4096];
    bytes.push(b'1');
    ancestor.limit = files.file(&bytes);
    let mut owner = files.enforcement(vec![ancestor]);
    observe_and_check(&mut owner);
    assert_eq!(owner.outcome(), Err(PartitionIssue::InputObservation));
    assert_eq!(
        owner.ancestors()[0]
            .limit_input()
            .initialized_prefix()
            .len(),
        4096
    );
    assert_eq!(
        owner.ancestors()[0].limit_input().first_cause(),
        Some(OriginalReadCause::InputTooLong)
    );
}

#[test]
fn reentry_is_sticky_and_does_not_reobserve_a_mutated_control() {
    let mut files = Inputs::new();
    let ancestor = files.ancestor(1000, 200, &[]);
    let mut owner = files.enforcement(vec![ancestor]);
    owner.observe_continuity();
    owner.observe();
    owner.observe_continuity();
    owner.check_partition();
    assert_eq!(owner.outcome(), Err(PartitionIssue::Reentry));
}

#[test]
fn original_whole_controller_retains_inputs_and_all_eight_missing_basis_groups() {
    let mut files = Inputs::new();
    let ancestor = files.ancestor(1000, 200, &[]);
    let enforcement = files.enforcement(vec![ancestor]);
    let sites = std::array::from_fn(|index| {
        if index == 2 {
            vec![OriginalRequestedSite::holding(
                "original parser input",
                Layout::from_size_align(17, 8).expect("layout"),
            )]
        } else {
            Vec::new()
        }
    });
    let initial = OriginalInitialControlConstruction::holding(enforcement, sites);
    let executable = files.file(b"actual retained test-image input, not approved deployment");
    let executable_inode = executable.metadata().expect("image metadata").ino();
    let installation = OriginalInstalledDeployment::<0>::holding(
        executable,
        files.file(b"actual retained policy input"),
        vec![OriginalInstalledDirectoryObservation::holding(
            File::open(&files.root).expect("directory"),
        )],
    );
    let invocation = OriginalInvocation::holding(
        vec![OsString::from("tenta"), OsString::from("serve")],
        vec![(OsString::from("LANG"), OsString::from("C"))],
    );
    let mut controller =
        OriginalLaunchControllerConstruction::holding(installation, invocation, initial);
    controller.observe_enforcement();
    controller.plan_initial_controls();
    assert!(
        controller
            .initial_controls()
            .enforcement()
            .outcome()
            .is_ok()
    );
    assert_eq!(
        controller
            .installation()
            .executable()
            .expect("retained original executable")
            .metadata()
            .expect("retained image")
            .ino(),
        executable_inode
    );
    assert_eq!(controller.invocation().argv()[1], "serve");
    assert_eq!(controller.invocation().environment()[0].1, "C");
    assert_eq!(controller.initial_controls().requested_extents()[2], Ok(17));
    assert_eq!(controller.initial_controls().missing_basis().len(), 8);
    assert_eq!(controller.missing_deployment_producers().len(), 6);
    controller.plan_initial_controls();
    assert_eq!(
        controller.first_cause(),
        Some(OriginalControllerCause::Reentry)
    );
    assert_eq!(controller.initial_controls().missing_basis().len(), 8);
}

#[cfg(target_os = "linux")]
#[test]
fn actual_live_leaf_limit_is_an_observation_not_a_guaranteed_partition() {
    let cgroup = File::open("/proc/self/cgroup").expect("retain actual process cgroup input");
    let mut cgroup_bytes = [0_u8; 4096];
    let count = cgroup
        .read_at(&mut cgroup_bytes, 0)
        .expect("read actual process cgroup input");
    let path = std::str::from_utf8(&cgroup_bytes[..count])
        .expect("actual UTF-8 Linux cgroup path")
        .strip_prefix("0::")
        .expect("actual unified cgroup v2 membership")
        .strip_suffix('\n')
        .expect("actual membership line");
    assert!(path.starts_with('/'));
    assert!(!path.split('/').any(|component| component == ".."));
    let input = File::open(
        Path::new("/sys/fs/cgroup")
            .join(path.trim_start_matches('/'))
            .join("memory.max"),
    )
    .expect("actual current leaf cgroup v2 limit");
    let original_inode = input.metadata().expect("actual metadata").ino();
    let held = OriginalControlInput::holding(input);
    assert_eq!(
        held.original_file()
            .expect("retained original File")
            .metadata()
            .expect("retained live file")
            .ino(),
        original_inode
    );
    let mut prefix = [0_u8; 32];
    let count = held
        .original_file()
        .expect("retained original File")
        .read_at(&mut prefix, 0)
        .expect("actual retained cgroup read");
    assert!(count > 0);
    assert_eq!(held.initialized_prefix(), b"");
}
