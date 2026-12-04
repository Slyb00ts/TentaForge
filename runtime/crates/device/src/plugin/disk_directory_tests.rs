// =============================================================================
// File: disk_directory_tests.rs
// Description: ABI 66's witnesses at the host: every refusal of a load's disk directory, one broken
//              at a time, the host's refusal of a late directory before the backend is reached, and
//              the fixture's own half of the same rule.
// Example: cargo test -p tenta-device --features fixture disk_directory_tests
// =============================================================================

use super::error::PluginRefusal;
use super::groups::GroupFunction;
use super::repr::DiskDirectoryRepr;

/// **Every rule of a disk directory, one broken at a time** (ABI 66, group 46): the size, the reserved word, a path's
/// bounds and its zero tail, never empty, absolute, UTF-8 and free of NUL. The constructor holds a value to the same
/// rule.
///
/// **Mutation.** Delete any clause of `DiskDirectoryRepr::admit`: its row fails.
#[test]
fn a_disk_directory_is_refused_for_every_value_it_cannot_have() {
    let good = DiskDirectoryRepr::of("/srv/kv").expect("a directory");
    assert_eq!(good.admit(), Ok(()));
    assert_eq!(good.directory(), Ok("/srv/kv"));
    let refused = Err(PluginRefusal::MalformedBuffer {
        function: GroupFunction::SetDiskDirectory,
    });
    let with_path = |path: &[u8]| {
        let mut directory = good;
        directory.directory = [0; DiskDirectoryRepr::DIRECTORY_CAPACITY];
        directory.directory[..path.len()].copy_from_slice(path);
        directory.directory_len = path.len() as u32;
        directory
    };
    let mut trailing = good;
    trailing.directory[DiskDirectoryRepr::DIRECTORY_CAPACITY - 1] = b'x';
    let mut past = good;
    past.directory_len = DiskDirectoryRepr::DIRECTORY_CAPACITY as u32 + 1;
    for (case, directory) in [
        (
            "a wrong size",
            DiskDirectoryRepr {
                struct_size: 1032,
                ..good
            },
        ),
        (
            "a nonzero reserved word",
            DiskDirectoryRepr {
                reserved: 1,
                ..good
            },
        ),
        ("a length past the array", past),
        ("bytes past the length", trailing),
        ("no directory", with_path(b"")),
        ("a relative directory", with_path(b"kv")),
        ("a directory that is not UTF-8", with_path(b"/kv/\xff")),
        ("a directory holding a NUL", with_path(b"/kv\0/x")),
    ] {
        assert_eq!(directory.admit(), refused, "{case}");
        assert_eq!(
            directory.directory(),
            refused.clone().map(|()| ""),
            "{case}"
        );
    }
    assert_eq!(DiskDirectoryRepr::of("").map(|_| ()), refused);
    assert_eq!(DiskDirectoryRepr::of("relative").map(|_| ()), refused);
    assert_eq!(
        DiskDirectoryRepr::of(&"/x".repeat(600)).map(|_| ()),
        refused,
        "a directory longer than the array is refused, not truncated"
    );
}

/// **Group 46 is one row, its word one id and its predicate one bit** (ABI 66): `DiskDirectory` is group 46 (45 is left
/// to `SegmentedPrefill`), `set_disk_directory` is id 620 and new work, `disk-directory` is bit 54, and the row is the
/// last one, present only with `model-artifact-load` beside it.
///
/// **Mutation.** Renumber the group, the id or the bit, or drop `model-artifact-load` from the presence: a row fails.
#[test]
fn the_disk_directory_group_function_and_predicate_are_one_row() {
    use super::groups::{
        CapabilityPredicate, DrainingAdmission, FunctionGroup, PLUGIN_FUNCTION_GROUPS,
    };
    use super::registry::PredicateSet;
    let function = GroupFunction::SetDiskDirectory;
    assert_eq!(function as u32, 620);
    assert_eq!(GroupFunction::from_raw(620), Ok(function));
    assert_eq!(function.group(), FunctionGroup::DiskDirectory);
    assert_eq!(function.name(), "set_disk_directory");
    assert_eq!(function.draining_admission(), DrainingAdmission::NewWork);
    assert_eq!(function.required_when(), None);
    assert_eq!(FunctionGroup::DiskDirectory as u32, 46);
    assert_eq!(CapabilityPredicate::DiskDirectory.bit(), 54);
    assert_eq!(CapabilityPredicate::DiskDirectory.name(), "disk-directory");
    let row = PLUGIN_FUNCTION_GROUPS[PLUGIN_FUNCTION_GROUPS.len() - 3];
    assert_eq!(row.group(), FunctionGroup::DiskDirectory);
    assert_eq!(row.name(), "disk-directory");
    assert_eq!(row.functions(), &[function]);
    let both = PredicateSet::empty()
        .with(CapabilityPredicate::ModelArtifactLoad)
        .with(CapabilityPredicate::DiskDirectory);
    assert!(row.presence().holds_for(|held| both.holds(held)));
    let alone = PredicateSet::empty().with(CapabilityPredicate::DiskDirectory);
    assert!(!row.presence().holds_for(|held| alone.holds(held)));
}

static DIRECTORY_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A directory word that takes whatever it is handed and counts the calls: what a backend that forgot the rule would be.
extern "C" fn counted_set_disk_directory(
    _load: super::repr::ModelLoadHandle,
    _context: *const super::repr::ModelLoadContextRepr,
    _directory: *const DiskDirectoryRepr,
) -> super::status::Status {
    DIRECTORY_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    super::status::Status::OK
}

/// A context for `device` under the conformance world, as the in-process tests build it.
fn load_context(
    world: &super::conformance::ConformanceWorld,
    device: super::repr::DeviceHandle,
) -> super::repr::ModelLoadContextRepr {
    super::repr::ModelLoadContextRepr {
        struct_size: std::mem::size_of::<super::repr::ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: super::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<super::repr::SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    }
}

/// Begins the canonical fixture load on `device`.
fn begin(
    adapter: &mut super::hosting::InProcessAdapter,
    device: super::repr::DeviceHandle,
    context: &super::repr::ModelLoadContextRepr,
) -> super::repr::ModelLoadWorkspacePairRepr {
    use super::fixture;
    use super::hosting::TrustedModelTransport;
    let mut reply = None;
    let manifest = fixture::canonical_fixture_manifest();
    adapter
        .begin_model_load(
            device,
            context,
            &manifest,
            fixture::canonical_fixture_hash(&manifest),
            &fixture::canonical_fixture_snapshot(),
            &fixture::canonical_fixture_policy(),
            &mut reply,
        )
        .expect("began")
}

/// Writes the canonical fixture payload to `load`.
fn write(
    adapter: &mut super::hosting::InProcessAdapter,
    load: super::repr::ModelLoadHandle,
    context: &super::repr::ModelLoadContextRepr,
) {
    use super::fixture;
    use super::hosting::TrustedModelTransport;
    let payload = fixture::canonical_fixture_payload();
    adapter
        .write_model_chunk(
            load,
            context,
            0,
            0,
            &payload,
            fixture::canonical_fixture_chunk_hash(&payload),
        )
        .expect("written");
}

/// **The host refuses a directory after a write, and a second time, before the backend is reached** (ABI 66): against
/// a plugin that would take it, the refusal is the host's own `INVALID` and the plugin is called once, for the first
/// directory of a load nothing was written to.
///
/// **Mutation.** Drop the write's closing of the directory, or the closed check: the plugin is called again and a row
/// answers `Ok`.
#[test]
fn the_host_refuses_a_late_directory_before_the_backend_is_reached() {
    use super::conformance::ConformanceWorld;
    use super::fixture::{self, Behaviour};
    use super::hosting::{BackendAdapter, InProcessAdapter, TrustedModelTransport};
    use super::status::Status;
    use std::sync::atomic::Ordering;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    DIRECTORY_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.disk_directory.table.set_disk_directory = Some(counted_set_disk_directory);
    let mut adapter = InProcessAdapter::new(tables, 1).expect("admitted");
    let world = ConformanceWorld::fixed();
    let backend = adapter.create(world.create_info(1)).expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let context = load_context(&world, device);
    let directory = DiskDirectoryRepr::of("/var/tmp").expect("a directory");
    let late = Err(PluginRefusal::PluginRefused {
        function: GroupFunction::SetDiskDirectory,
        status: Status::INVALID,
    });
    let first = begin(&mut adapter, device, &context);
    assert_eq!(
        adapter.set_disk_directory(first.load, &context, &directory),
        Ok(())
    );
    assert_eq!(
        adapter.set_disk_directory(first.load, &context, &directory),
        late
    );
    let second = begin(&mut adapter, device, &context);
    write(&mut adapter, second.load, &context);
    assert_eq!(
        adapter.set_disk_directory(second.load, &context, &directory),
        late
    );
    assert_eq!(DIRECTORY_CALLS.load(Ordering::SeqCst), 1);
    // A load nobody began is refused as a malformed handle, and reaches nothing either.
    assert_eq!(
        adapter.set_disk_directory(super::repr::ModelLoadHandle::NULL, &context, &directory),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetDiskDirectory
        })
    );
    assert_eq!(DIRECTORY_CALLS.load(Ordering::SeqCst), 1);
    fixture::configure(Behaviour::conforming());
}

/// **The fixture keeps a load's directory and holds its own half of the rule** (ABI 66): the word called straight,
/// past the host, takes a directory on a load before its first write once, and answers `INVALID` to a second one and
/// to one after a write.
///
/// **Mutation.** Drop the fixture's `written` or `directory` clause: a row answers `OK`.
#[test]
fn the_fixture_refuses_a_second_directory_and_one_after_a_write() {
    use super::conformance::ConformanceWorld;
    use super::fixture::{self, Behaviour};
    use super::hosting::{BackendAdapter, InProcessAdapter};
    use super::status::Status;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let mut adapter = InProcessAdapter::new(fixture::conforming_tables(), 1).expect("admitted");
    let world = ConformanceWorld::fixed();
    let backend = adapter.create(world.create_info(1)).expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let context = load_context(&world, device);
    let directory = DiskDirectoryRepr::of("/var/tmp").expect("a directory");
    let set = fixture::disk_directory_table()
        .set_disk_directory
        .expect("the fixture's word");
    let first = begin(&mut adapter, device, &context);
    assert_eq!(set(first.load, &context, &directory), Status::OK);
    assert_eq!(set(first.load, &context, &directory), Status::INVALID);
    let second = begin(&mut adapter, device, &context);
    write(&mut adapter, second.load, &context);
    assert_eq!(set(second.load, &context, &directory), Status::INVALID);
    let mut relative = directory;
    relative.directory[0] = b'v';
    let third = begin(&mut adapter, device, &context);
    assert_eq!(set(third.load, &context, &relative), Status::INVALID);
    assert_eq!(set(third.load, &context, &directory), Status::OK);
    fixture::configure(Behaviour::conforming());
}
