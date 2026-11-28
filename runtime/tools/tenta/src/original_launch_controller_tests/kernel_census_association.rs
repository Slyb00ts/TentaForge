// =============================================================================
// File: kernel_census_association.rs
// Description: Exercises actual Linux directory observations and same opened child File custody without producing installation or reservation authority.
// Example: real temporary directory entries associate with retained original metadata and bounded memory.max input slots.
// =============================================================================

use crate::original_launch_controller::*;
use std::alloc::Layout;
use std::ffi::CString;
use std::fs::{self, File};
use std::os::unix::fs::{MetadataExt, symlink};
use std::path::Path;
use tenta_serving::plugin::{
    OriginalDirectoryCensusCause, OriginalDirectoryCensusObservation,
    OriginalSourceControlRequestClass, OriginalSourceParentConstruction, StartupConstruction,
    observe_original_launch_directory,
};

fn original_parent() -> (super::TestDirectory, File) {
    let path = super::TestDirectory::create("kernel-census");
    let file = File::open(&path).expect("open actual original parent");
    (path, file)
}

fn child(scope: &Path, name: &str, bytes: &[u8]) {
    fs::create_dir(scope.join(name)).expect("create actual descendant");
    fs::write(scope.join(name).join("memory.max"), bytes).expect("initialize actual limit input");
}

fn owner(names: &[&str]) -> OriginalDirectoryCoverageConstruction {
    let mut children = Vec::with_capacity(names.len() + 2);
    for name in names {
        children.push(OriginalDescendantOpenConstruction::holding(
            CString::new(*name).expect("original initialized child name"),
        ));
    }
    OriginalDirectoryCoverageConstruction::holding(c"scope".to_owned(), children)
}

#[cfg(target_os = "linux")]
#[test]
fn actual_records_associate_with_same_opened_children_and_original_limit_slots() {
    let (path, parent) = original_parent();
    let scope = path.join("scope");
    fs::create_dir(&scope).expect("actual scope");
    child(&scope, "service", b"4096\n");
    child(&scope, "child", b"8192\n");
    child(&scope, "other", b"max\n");
    let expected: Vec<_> = ["service", "child", "other"]
        .iter()
        .map(|name| {
            (
                fs::metadata(scope.join(name)).expect("original child metadata"),
                fs::metadata(scope.join(name).join("memory.max")).expect("limit metadata"),
            )
        })
        .collect();
    let mut held = owner(&["service", "child", "other"]);
    let before = held
        .original_service_request_inventory()
        .expect("requested inventory");
    assert_eq!(
        before.whole_owner_layout(),
        Layout::new::<OriginalDirectoryCoverageConstruction>()
    );
    assert_eq!(
        before.child_slots_layout(),
        Layout::array::<OriginalDescendantOpenConstruction>(5)
            .expect("actual initialized capacity")
    );
    assert_eq!(before.initialized_name_bytes(), 26);
    assert_eq!(
        before.missing_allocator_and_kernel_backing(),
        MissingDeploymentProducer::KernelChargeAndAllocatorBacking
    );
    assert!(held.original_census_layout().size() > 8192);
    held.observe_original_children(&parent);
    let result = held.outcome().expect("actual component census association");
    assert_eq!(result.matched_directories(), 3);
    assert_eq!(result.original_child_files(), 6);
    assert!(held.original_census().observed_eof());
    assert!(
        held.original_census()
            .raw_result(0)
            .expect("positive original read")
            > 0
    );
    assert_eq!(held.original_census().raw_result(1), Some(0));
    let raw = held
        .original_census()
        .initialized_bytes(0)
        .expect("retained original raw prefix");
    let mut offset = 0;
    let mut records = 0;
    while offset < raw.len() {
        let record =
            interpret_original_directory_record(raw, offset).expect("actual dirent grammar");
        offset = record.next_offset();
        if record.is_directory_dot_entry() {
            continue;
        }
        let index = [c"service", c"child", c"other"]
            .iter()
            .position(|name| *name == record.name())
            .expect("same actual expected component");
        assert_eq!(record.inode(), expected[index].0.ino());
        assert_eq!(
            held.child_metadata(index)
                .expect("retained original child metadata")
                .ino(),
            record.inode()
        );
        assert_eq!(
            held.child_metadata(index)
                .expect("child original dev")
                .dev(),
            expected[index].0.dev()
        );
        assert_eq!(
            held.child_limit_identity(index)
                .expect("same opened memory.max metadata")
                .ino(),
            expected[index].1.ino()
        );
        records += 1;
    }
    assert_eq!(records, 3);
    assert_eq!(held.child_limit_prefix(0), Some(&b"4096\n"[..]));
    assert_eq!(held.child_limit_prefix(1), Some(&b"8192\n"[..]));
    assert_eq!(held.child_limit_prefix(2), Some(&b"max\n"[..]));
    assert_eq!(held.missing_deployment_producers().len(), 6);
    assert!(
        held.missing_deployment_producers()
            .contains(&MissingDeploymentProducer::ExclusiveOriginalDirectoryCursor)
    );
    assert!(
        held.missing_deployment_producers()
            .contains(&MissingDeploymentProducer::InstalledExclusiveControlPolicy)
    );
    held.observe_original_children(&parent);
    assert_eq!(held.original_census().raw_result(1), Some(0));
    assert_eq!(
        held.outcome()
            .expect("original outcome retained")
            .matched_directories(),
        3
    );
}

#[test]
fn every_invalid_child_component_refuses_before_root_open_or_census() {
    let (path, parent) = original_parent();
    fs::create_dir(path.join("scope")).expect("scope");
    for name in ["", ".", "..", "/scope", "a/b", "../outside"] {
        let mut held = owner(&[name]);
        held.observe_original_children(&parent);
        assert!(matches!(
            held.outcome(),
            Err(OriginalDirectoryCoverageCause::Name(_))
        ));
        assert!(!held.original_census().entered());
        assert!(held.original_directory_metadata().is_none());
        assert!(held.original_directory_io().is_none());
        assert_eq!(
            held.child_name(0)
                .expect("held original invalid name")
                .to_bytes(),
            name.as_bytes()
        );
    }
}

#[test]
fn duplicate_expected_components_refuse_before_actual_directory_effects() {
    let (_path, parent) = original_parent();
    let mut held = owner(&["same", "same"]);
    held.observe_original_children(&parent);
    assert!(matches!(
        held.outcome(),
        Err(OriginalDirectoryCoverageCause::DuplicateExpectedName)
    ));
    assert!(!held.original_census().entered());
    assert!(held.original_directory_metadata().is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn unexpected_actual_directory_retains_eof_and_refuses_membership_match() {
    let (path, parent) = original_parent();
    let scope = path.join("scope");
    fs::create_dir(&scope).expect("scope");
    child(&scope, "unexpected", b"1\n");
    let mut held = owner(&[]);
    held.observe_original_children(&parent);
    assert!(matches!(
        held.outcome(),
        Err(OriginalDirectoryCoverageCause::UnexpectedDirectory)
    ));
    assert!(held.original_census().observed_eof());
    assert!(held.original_directory_metadata().is_some());
    assert_eq!(held.missing_deployment_producers().len(), 6);
}

#[cfg(target_os = "linux")]
#[test]
fn missing_actual_directory_retains_eof_without_manufacturing_child_files() {
    let (path, parent) = original_parent();
    fs::create_dir(path.join("scope")).expect("scope");
    let mut held = owner(&["missing"]);
    held.observe_original_children(&parent);
    assert!(matches!(
        held.outcome(),
        Err(OriginalDirectoryCoverageCause::MissingExpectedDirectory)
    ));
    assert!(held.original_census().observed_eof());
    assert!(held.child_metadata(0).is_none());
    assert!(held.child_limit_identity(0).is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn final_limit_symlink_keeps_opened_child_and_original_kernel_error() {
    let (path, parent) = original_parent();
    let scope = path.join("scope");
    fs::create_dir(&scope).expect("scope");
    fs::create_dir(scope.join("child")).expect("child");
    fs::write(path.join("target"), b"unchanged original target\n").expect("actual target");
    let target = File::open(path.join("target")).expect("retain original symlink target");
    let original = target.metadata().expect("original target identity");
    symlink(path.join("target"), scope.join("child/memory.max")).expect("actual final symlink");
    let mut held = owner(&["child"]);
    held.observe_original_children(&parent);
    assert!(matches!(
        held.outcome(),
        Err(OriginalDirectoryCoverageCause::Io)
    ));
    assert_eq!(
        held.child_io(0)
            .expect("retained actual openat ELOOP")
            .raw_os_error(),
        Some(40)
    );
    assert!(held.child_metadata(0).is_some());
    assert!(held.child_limit_identity(0).is_none());
    assert_eq!(held.child_limit_prefix(0), Some(&[][..]));
    assert_eq!(
        target.metadata().expect("same original target").ino(),
        original.ino()
    );
    assert_eq!(
        target.metadata().expect("same original target dev").dev(),
        original.dev()
    );
    assert_eq!(
        fs::read(path.join("target")).expect("unchanged target bytes"),
        b"unchanged original target\n"
    );
    held.observe_original_children(&parent);
    assert_eq!(
        held.child_io(0)
            .expect("same original error retained")
            .raw_os_error(),
        Some(40)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn actual_two_positive_reads_keep_both_prefixes_and_overflow_without_child_open() {
    let (path, parent) = original_parent();
    let scope = path.join("scope");
    fs::create_dir(&scope).expect("scope");
    for index in 0..500 {
        fs::create_dir(scope.join(format!("dense-{index:04}"))).expect("dense original entry");
    }
    let mut held = owner(&[]);
    held.observe_original_children(&parent);
    assert!(matches!(
        held.outcome(),
        Err(OriginalDirectoryCoverageCause::Census(
            OriginalDirectoryCensusCause::Overflow
        ))
    ));
    for read in 0..2 {
        let raw = held
            .original_census()
            .raw_result(read)
            .expect("actual positive raw result");
        assert!(raw > 0);
        assert_eq!(
            held.original_census()
                .initialized_bytes(read)
                .expect("separate original prefix")
                .len(),
            usize::try_from(raw).expect("bounded positive result")
        );
        assert!(held.original_census().offset_before(read).is_some());
        assert!(held.original_census().offset_after(read).is_some());
    }
    assert!(!held.original_census().observed_eof());
    assert_eq!(held.missing_deployment_producers().len(), 6);
}

#[cfg(target_os = "linux")]
#[test]
fn reused_original_open_file_description_cursor_is_retained_initial_offset_failure() {
    let (_path, parent) = original_parent();
    let mut first = OriginalDirectoryCensusObservation::holding();
    observe_original_launch_directory(&parent, &mut first);
    assert!(first.observed_eof());
    let mut second = OriginalDirectoryCensusObservation::holding();
    observe_original_launch_directory(&parent, &mut second);
    assert_eq!(
        second.cause(),
        Some(OriginalDirectoryCensusCause::InitialOffset)
    );
    assert!(second.offset_before(0).expect("actual reused cursor") != 0);
    assert_eq!(second.raw_result(0), None);
    assert!(!second.observed_eof());
    assert!(first.observed_eof());
}

#[test]
fn existing_held_row_request_consumer_retains_same_original_owner_without_future_backing() {
    let mut original_bodies = Vec::with_capacity(5);
    original_bodies.extend([[1_u8; 32], [2_u8; 32], [3_u8; 32]]);
    let original =
        OriginalSourceParentConstruction::holding(StartupConstruction::holding(), original_bodies);
    let mut held = OriginalFiniteRowControlConstruction::holding(original);
    held.observe_original_sites();
    let requests = held
        .original()
        .original_control_requests()
        .expect("same original request");
    assert_eq!(
        requests.classification(),
        OriginalSourceControlRequestClass::AlreadyHeldBodies
    );
    let held_layout = requests
        .held_body_backing()
        .expect("actual original body vector request");
    let observed = held.outcome().expect("original geometry projection");
    assert_eq!(observed.row_count(), 3);
    assert_eq!(
        observed.held_body_requested_extent(),
        u64::try_from(
            Layout::array::<[u8; 32]>(5)
                .expect("actual original capacity geometry")
                .size()
        )
        .expect("geometry extent")
    );
    assert_eq!(
        observed.planned_requested_extent(),
        requests.requested_bytes()
    );
    assert_eq!(held.original_layouts()[0], Some(held_layout));
    assert_eq!(
        held.original_layouts()[5],
        Some(requests.model_begin_reply_layout())
    );
    assert_eq!(
        held.missing_basis(),
        MissingInitialBasis::RowCoreGateBacking
    );
}

#[test]
fn original_empty_body_plan_refusal_retains_first_outcome_and_empty_projection_slots() {
    let original = OriginalSourceParentConstruction::holding(
        StartupConstruction::holding(),
        Vec::<[u8; 32]>::new(),
    );
    let mut held = OriginalFiniteRowControlConstruction::holding(original);
    held.observe_original_sites();
    assert!(matches!(
        held.outcome(),
        Err(OriginalRowRequestedSiteCause::OriginalPlanIncomplete)
    ));
    assert!(held.original().original_control_requests().is_none());
    assert_eq!(held.original_layouts(), &[None; 6]);
    held.observe_original_sites();
    assert!(matches!(
        held.outcome(),
        Err(OriginalRowRequestedSiteCause::OriginalPlanIncomplete)
    ));
    assert_eq!(held.original_layouts(), &[None; 6]);
    assert_eq!(
        held.missing_basis(),
        MissingInitialBasis::RowCoreGateBacking
    );
}

#[test]
fn actual_original_bodies_remain_owned_until_whole_requested_site_owner_is_dropped() {
    use std::cell::Cell;
    use std::rc::Rc;
    struct OriginalBody(Rc<Cell<usize>>);
    impl Drop for OriginalBody {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    let drops = Rc::new(Cell::new(0));
    let mut bodies = Vec::with_capacity(4);
    for _ in 0..3 {
        bodies.push(OriginalBody(Rc::clone(&drops)));
    }
    let original =
        OriginalSourceParentConstruction::holding(StartupConstruction::holding(), bodies);
    let mut held = OriginalFiniteRowControlConstruction::holding(original);
    held.observe_original_sites();
    assert_eq!(
        held.outcome()
            .expect("actual original body request projection")
            .row_count(),
        3
    );
    let requests = held
        .original()
        .original_control_requests()
        .expect("same original retained request");
    assert_eq!(
        requests.classification(),
        OriginalSourceControlRequestClass::AlreadyHeldBodies
    );
    assert_eq!(
        requests.held_body_backing(),
        Some(Layout::array::<OriginalBody>(4).expect("actual original capacity"))
    );
    assert_eq!(drops.get(), 0);
    held.observe_original_sites();
    assert_eq!(drops.get(), 0);
    assert_eq!(
        held.missing_basis(),
        MissingInitialBasis::RowCoreGateBacking
    );
    drop(held);
    assert_eq!(drops.get(), 3);
}

/// **Off Linux the census associates nothing** (TF-P02-077 review round 3): the same scope the Linux
/// association test builds — three children, each with a `memory.max` — is refused, so no child
/// becomes matched and no coverage is answered on a platform without cgroup v2 directories.
///
/// **Mutation.** Let the census answer `Ok` from an incomplete read: this fails.
#[cfg(not(target_os = "linux"))]
#[test]
fn off_linux_the_same_scope_is_refused_and_associates_nothing() {
    let (path, parent) = original_parent();
    let scope = path.join("scope");
    fs::create_dir(&scope).expect("actual scope");
    child(&scope, "service", b"4096\n");
    child(&scope, "child", b"8192\n");
    child(&scope, "other", b"max\n");
    let mut held = owner(&["service", "child", "other"]);
    held.observe_original_children(&parent);
    assert!(
        held.outcome().is_err(),
        "a census off Linux must refuse, never associate"
    );
    assert!(!held.original_census().observed_eof());
}
