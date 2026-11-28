// =============================================================================
// File: model_fixture_conformance.rs
// Description: Direct ABI conformance tests for the fixture model-load lifecycle.
// Example: cargo test -p tenta-device --features fixture model_fixture_conformance
// =============================================================================

#![allow(unsafe_code)]

use super::*;
use crate::plugin::api::ModelArtifactLoadApi;

fn context(world: &ConformanceWorld, device: DeviceHandle) -> ModelLoadContextRepr {
    ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: crate::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<crate::plugin::repr::SourceOperationContext>() as u64,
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

unsafe fn open_fixture() -> (BackendHandle, DeviceHandle, ModelLoadContextRepr) {
    let world = ConformanceWorld::fixed();
    configure(Behaviour::conforming());
    let table = core_table();
    let mut backend = BackendHandle::NULL;
    assert_eq!(
        (table.create.expect("create"))(&world.create_info(1), &mut backend),
        Status::OK
    );
    let mut device = DeviceHandle::NULL;
    assert_eq!(
        (table.open_device.expect("open"))(
            backend,
            world.physical_device,
            &world.security,
            &mut device
        ),
        Status::OK
    );
    (backend, device, context(&world, device))
}

unsafe fn begin(
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
) -> ModelLoadWorkspacePairRepr {
    let manifest = canonical_fixture_manifest();
    let artifact = ArtifactRepr::of(canonical_fixture_hash(&manifest), &manifest);
    let mut pair = ModelLoadWorkspacePairRepr {
        struct_size: 0,
        load: ModelLoadHandle::NULL,
        workspace: WorkspaceHandle::NULL,
    };
    assert_eq!(
        (model_artifact_load_table().begin_model_load.expect("begin"))(
            device,
            context,
            &artifact,
            &canonical_fixture_snapshot(),
            &canonical_fixture_policy(),
            &mut pair
        ),
        Status::OK
    );
    pair
}

unsafe fn write(
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    offset: u64,
    bytes: &[u8],
) -> Status {
    (model_artifact_load_table()
        .write_model_chunk
        .expect("write"))(
        load,
        context,
        0,
        offset,
        SliceRepr::of(bytes),
        fixture_hash(bytes, b"tentaforge-model-chunk"),
    )
}

unsafe fn seal(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> ModelHandle {
    let mut model = ModelHandle::NULL;
    assert_eq!(
        (model_artifact_load_table().seal_model.expect("seal"))(
            load, workspace, context, &mut model,
        ),
        Status::OK
    );
    model
}

#[test]
fn model_capability_is_observable_only_for_the_frozen_profile_and_device_incarnation() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, _context) = open_fixture();
        let table = model_artifact_load_table();
        let profile = canonical_fixture_profile();
        let mut capability = ModelArtifactLoadCapabilityRepr {
            struct_size: 0,
            profile,
            manifest_version: 0,
            supported_encodings: 0,
            supported_schedule_classes: 0,
            max_chunk_bytes: 0,
            supported_registry_encodings: [0; 8],

            max_in_flight: 0,
            max_in_flight_per_seat: 0,
        };
        assert_eq!(
            (table.get_model_load_capability.expect("capability"))(
                device,
                &profile,
                &_context.source_operation,
                &mut capability,
            ),
            Status::OK
        );
        assert_eq!(capability.profile, profile);
        assert_eq!(capability.supported_encodings, 1);
        assert_eq!(capability.supported_schedule_classes, 1);

        let mutations: [fn(&mut ProfileRefRepr); 4] = [
            |value: &mut ProfileRefRepr| value.name[0] ^= 1,
            |value: &mut ProfileRefRepr| value.version += 1,
            |value: &mut ProfileRefRepr| value.body_hash.digest[0] ^= 1,
            |value: &mut ProfileRefRepr| value.schema_ref.digest[0] ^= 1,
        ];
        for mutate in mutations {
            let mut unknown = profile;
            mutate(&mut unknown);
            assert_eq!(
                (table.get_model_load_capability.expect("capability"))(
                    device,
                    &unknown,
                    &_context.source_operation,
                    &mut capability,
                ),
                Status::INVALID
            );
        }
        let stale = DeviceHandle::new(device.0.raw, device.generation() + 1);
        assert_eq!(
            (table.get_model_load_capability.expect("capability"))(
                stale,
                &profile,
                &_context.source_operation,
                &mut capability,
            ),
            Status::STALE_GENERATION
        );
    }
}

#[test]
fn canonical_manifest_accepts_reverse_upload_and_exact_duplicate() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let started = model_resource_snapshot();
        assert_eq!(
            started.manifest_capacity,
            canonical_fixture_manifest().len()
        );
        assert_eq!(started.arena_capacity, canonical_fixture_payload().len());
        let payload = canonical_fixture_payload();
        assert_eq!(write(load, &context, 4, &payload[4..]), Status::OK);
        assert_eq!(write(load, &context, 0, &payload[..4]), Status::OK);
        assert_eq!(write(load, &context, 0, &payload[..4]), Status::OK);
        let model = seal(load, load_pair.workspace, &context);
        assert_ne!(model, ModelHandle::NULL);
        let snapshot = model_resource_snapshot();
        assert_eq!(snapshot.sealed_sessions, 1);
        assert_eq!(snapshot.arena_capacity, 8);
        assert_eq!(snapshot.range_records, 2);
    }
}

#[test]
fn manifest_integrity_refusals_do_not_create_sessions() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let table = model_artifact_load_table();
        let before = model_resource_snapshot();
        let mut altered = canonical_fixture_manifest();
        altered[100] ^= 1;
        let mut load = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
        };
        assert_eq!(
            (table.begin_model_load.expect("begin"))(
                device,
                &context,
                &ArtifactRepr::of(canonical_fixture_hash(&altered), &altered),
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                &mut load
            ),
            Status::INVALID
        );
        let manifest = canonical_fixture_manifest();
        let mut wrong_hash = canonical_fixture_hash(&manifest);
        wrong_hash.digest[0] ^= 1;
        assert_eq!(
            (table.begin_model_load.expect("begin"))(
                device,
                &context,
                &ArtifactRepr::of(wrong_hash, &manifest),
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                &mut load
            ),
            Status::INVALID
        );
        let mut wrong_schema = canonical_fixture_hash(&manifest);
        wrong_schema.schema_version = 2;
        assert_eq!(
            (table.begin_model_load.expect("begin"))(
                device,
                &context,
                &ArtifactRepr::of(wrong_schema, &manifest),
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                &mut load
            ),
            Status::INVALID
        );
        assert_eq!(
            (table.begin_model_load.expect("begin"))(
                device,
                &context,
                &ArtifactRepr::of(canonical_fixture_hash(&[]), &[]),
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                &mut load
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot(), before);
    }
}

#[test]
fn chunk_integrity_range_and_span_refusals_poison_and_free_storage() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let table = model_artifact_load_table();
        let payload = canonical_fixture_payload();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let mut wrong_hash = fixture_hash(&payload[..4], b"tentaforge-model-chunk");
        wrong_hash.digest[0] ^= 1;
        assert_eq!(
            (table.write_model_chunk.expect("write"))(
                load,
                &context,
                0,
                0,
                SliceRepr::of(&payload[..4]),
                wrong_hash
            ),
            Status::INVALID
        );
        let snapshot = model_resource_snapshot();
        assert!(snapshot.poisoned_sessions >= 1);
        assert_eq!(snapshot.arena_capacity, 0);
        assert_eq!(snapshot.manifest_capacity, 0);
        assert_eq!(snapshot.aborted_sessions, 0);
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        let after_abort = model_resource_snapshot();
        assert_eq!(
            after_abort.poisoned_sessions,
            snapshot.poisoned_sessions - 1
        );
        assert_eq!(after_abort.aborted_sessions, snapshot.aborted_sessions + 1);
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        assert_eq!(model_resource_snapshot(), after_abort);

        for (component, offset, bytes) in [
            (1, 0, &payload[..4]),
            (0, u64::MAX, &payload[..1]),
            (0, 0, &[][..]),
        ] {
            let load_pair = begin(device, &context);
            let load = load_pair.load;
            let hash = fixture_hash(bytes, b"tentaforge-model-chunk");
            assert_eq!(
                (table.write_model_chunk.expect("write"))(
                    load,
                    &context,
                    component,
                    offset,
                    SliceRepr::of(bytes),
                    hash
                ),
                Status::INVALID
            );
            assert_eq!(model_resource_snapshot().arena_capacity, 0);
        }

        let load_pair = begin(device, &context);

        let load = load_pair.load;
        assert_eq!(write(load, &context, 0, &payload[..4]), Status::OK);
        assert_eq!(
            (table.write_model_chunk.expect("write"))(
                load,
                &context,
                0,
                2,
                SliceRepr::of(&payload[2..6]),
                fixture_hash(&payload[2..6], b"tentaforge-model-chunk")
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot().arena_capacity, 0);
    }
}

#[test]
fn unauthorized_and_oversized_chunks_are_refused_before_host_read() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let table = model_artifact_load_table();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let payload = canonical_fixture_payload();
        let before = model_resource_snapshot();
        let oversized = SliceRepr {
            ptr: payload.as_ptr(),
            len: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize + 1,
        };
        let unknown = ModelLoadHandle::new(load.0.raw + 1, load.generation());
        assert_eq!(
            (table.write_model_chunk.expect("write"))(
                unknown,
                &context,
                0,
                0,
                oversized,
                ContentHashRepr::ZERO,
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot(), before);

        let wrong_owner = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: SecurityEnvelope {
                security_context: context.security.security_context + 1,
                tenant: context.security.tenant,
            },
            device_incarnation: context.device_incarnation,
            source_operation: crate::plugin::repr::SourceOperationContext {
                struct_size: std::mem::size_of::<crate::plugin::repr::SourceOperationContext>()
                    as u64,
                revision: 1,
                reserved: 0,
                endpoint_id: 1,
                parent_incarnation: 1,
                row_id: 1,
                row_incarnation: 1,
                transport_incarnation: 1,
                operation_nonce: 1,
            },
        };
        assert_eq!(
            (table.write_model_chunk.expect("write"))(
                load,
                &wrong_owner,
                0,
                0,
                oversized,
                ContentHashRepr::ZERO,
            ),
            Status::DENIED
        );
        assert_eq!(model_resource_snapshot(), before);

        let stale = ModelLoadHandle::new(load.0.raw, load.generation() + 1);
        assert_eq!(write(stale, &context, 0, &payload), Status::INVALID);
        assert_eq!(model_resource_snapshot(), before);

        assert_eq!(
            (table.write_model_chunk.expect("write"))(
                load,
                &context,
                0,
                0,
                oversized,
                ContentHashRepr::ZERO,
            ),
            Status::INVALID
        );
        let after_oversized = model_resource_snapshot();
        assert_eq!(
            after_oversized.poisoned_sessions,
            before.poisoned_sessions + 1
        );
        assert_eq!(after_oversized.arena_capacity, 0);
        assert_eq!(after_oversized.manifest_capacity, 0);

        let malformed_load_pair = begin(device, &context);

        let malformed_load = malformed_load_pair.load;
        let before_malformed = model_resource_snapshot();
        let malformed = SliceRepr {
            ptr: std::ptr::null(),
            len: 1,
        };
        assert_eq!(
            (table.write_model_chunk.expect("write"))(
                malformed_load,
                &context,
                0,
                0,
                malformed,
                ContentHashRepr::ZERO,
            ),
            Status::INVALID
        );
        let after_malformed = model_resource_snapshot();
        assert_eq!(
            after_malformed.poisoned_sessions,
            before_malformed.poisoned_sessions + 1
        );
        assert_eq!(after_malformed.arena_capacity, 0);

        let tiny = [7_u8; 1];
        let unrepresentable = SliceRepr {
            ptr: tiny.as_ptr(),
            len: isize::MAX as usize + 1,
        };
        assert!(ffi::read_slice(GroupFunction::WriteModelChunk, unrepresentable).is_err());
    }
}

#[test]
fn incomplete_and_modified_payloads_fail_seal_and_free_arena() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let payload = canonical_fixture_payload();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        assert_eq!(write(load, &context, 0, &payload[..4]), Status::OK);
        let mut output = ModelHandle::NULL;
        assert_eq!(
            (model_artifact_load_table().seal_model.expect("seal"))(
                load,
                load_pair.workspace,
                &context,
                &mut output
            ),
            Status::INVALID
        );
        assert_eq!(output, ModelHandle::NULL);
        assert_eq!(model_resource_snapshot().poisoned_sessions, 1);
        assert_eq!(model_resource_snapshot().arena_capacity, 0);

        let load_pair = begin(device, &context);

        let load = load_pair.load;
        let altered = b"abcD";
        assert_eq!(write(load, &context, 0, altered), Status::OK);
        assert_eq!(write(load, &context, 4, &payload[4..]), Status::OK);
        assert_eq!(
            (model_artifact_load_table().seal_model.expect("seal"))(
                load,
                load_pair.workspace,
                &context,
                &mut output
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot().models, 0);
        assert_eq!(model_resource_snapshot().arena_capacity, 0);
    }
}

#[test]
fn null_outputs_do_not_publish_and_session_capacity_has_no_sealed_ghost() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let manifest = canonical_fixture_manifest();
        let artifact = ArtifactRepr::of(canonical_fixture_hash(&manifest), &manifest);
        let table = model_artifact_load_table();
        let before = model_resource_snapshot();
        assert_eq!(
            (table.begin_model_load.expect("begin"))(
                device,
                &context,
                &artifact,
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                std::ptr::null_mut()
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot(), before);
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        assert_eq!(
            (table.seal_model.expect("seal"))(
                load,
                load_pair.workspace,
                &context,
                std::ptr::null_mut()
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot().loading_sessions, 1);
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        for _ in 0..63 {
            let _pair = begin(device, &context);
        }
        let before_refusal = model_resource_snapshot();
        let mut refused = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
        };
        assert_eq!(
            (table.begin_model_load.expect("begin"))(
                device,
                &context,
                &artifact,
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                &mut refused
            ),
            Status::DENIED
        );
        assert_eq!(refused.load, ModelLoadHandle::NULL);
        assert_eq!(model_resource_snapshot().sessions, before_refusal.sessions);
        assert_eq!(model_resource_snapshot().models, 0);
    }
}

#[test]
fn device_context_and_incarnation_are_bound_for_every_model_operation() {
    let _lock = behaviour_lock();
    unsafe {
        let world = ConformanceWorld::fixed();
        configure(Behaviour::conforming());
        let table = core_table();
        let mut backend = BackendHandle::NULL;
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), &mut backend),
            Status::OK
        );
        let mut first = DeviceHandle::NULL;
        let mut second = DeviceHandle::NULL;
        let second_security = SecurityEnvelope {
            security_context: 12,
            tenant: 24,
        };
        assert_eq!(
            (table.open_device.expect("open"))(
                backend,
                world.physical_device,
                &world.security,
                &mut first
            ),
            Status::OK
        );
        assert_eq!(
            (table.open_device.expect("open"))(
                backend,
                world.physical_device,
                &second_security,
                &mut second
            ),
            Status::OK
        );
        let first_context = context(&world, first);
        let second_context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: second_security,
            device_incarnation: second.generation(),
            source_operation: crate::plugin::repr::SourceOperationContext {
                struct_size: std::mem::size_of::<crate::plugin::repr::SourceOperationContext>()
                    as u64,
                revision: 1,
                reserved: 0,
                endpoint_id: 1,
                parent_incarnation: 1,
                row_id: 1,
                row_incarnation: 1,
                transport_incarnation: 1,
                operation_nonce: 1,
            },
        };
        let load_pair = begin(first, &first_context);
        let load = load_pair.load;
        let payload = canonical_fixture_payload();
        assert_eq!(
            (table_for_model().write_model_chunk.expect("write"))(
                load,
                &second_context,
                0,
                0,
                SliceRepr::of(&payload),
                fixture_hash(&payload, b"tentaforge-model-chunk")
            ),
            Status::DENIED
        );
        let mut stale = first_context;
        stale.device_incarnation += 1;
        assert_eq!(write(load, &stale, 0, &payload), Status::DENIED);
        assert_eq!(write(load, &first_context, 0, &payload), Status::OK);
        let model = seal(load, load_pair.workspace, &first_context);
        assert_eq!((table.close_device.expect("close"))(first), Status::DENIED);
        let manifest = canonical_fixture_manifest();
        let artifact = ArtifactRepr::of(canonical_fixture_hash(&manifest), &manifest);
        let mut fenced_load = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
        };
        assert_eq!(
            (table_for_model().begin_model_load.expect("begin"))(
                first,
                &first_context,
                &artifact,
                &canonical_fixture_snapshot(),
                &canonical_fixture_policy(),
                &mut fenced_load,
            ),
            Status::DENIED
        );
        assert_eq!(
            (table_for_model().release_model.expect("release"))(model, &second_context),
            Status::DENIED
        );
        assert_eq!(
            (table_for_model().release_model.expect("release"))(model, &first_context),
            Status::OK
        );
        assert_eq!(
            (table_for_model().release_model.expect("release"))(model, &first_context),
            Status::ALREADY_RELEASED
        );
    }
}

#[test]
fn model_capacity_preserves_terminal_seal_replays() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let payload = canonical_fixture_payload();
        let table = table_for_model();
        let mut first_load = ModelLoadHandle::NULL;
        let mut first_workspace = WorkspaceHandle::NULL;
        let mut first_model = ModelHandle::NULL;
        let mut last_load = ModelLoadHandle::NULL;
        let mut last_workspace = WorkspaceHandle::NULL;
        let mut last_model = ModelHandle::NULL;
        for index in 0..MAX_MODELS {
            let load_pair = begin(device, &context);
            let load = load_pair.load;
            assert_eq!(write(load, &context, 0, &payload), Status::OK);
            let model = seal(load, load_pair.workspace, &context);
            if index == 0 {
                first_load = load;
                first_workspace = load_pair.workspace;
                first_model = model;
            }
            last_load = load;
            last_workspace = load_pair.workspace;
            last_model = model;
        }
        assert_eq!(model_resource_snapshot().models, MAX_MODELS);
        assert_eq!(
            (table.release_model.expect("release"))(first_model, &context),
            Status::OK
        );
        let before_replays = model_resource_snapshot();
        let sentinel = ModelHandle::new(900, 900);
        let mut released_output = sentinel;
        assert_eq!(
            (table.seal_model.expect("seal"))(
                first_load,
                first_workspace,
                &context,
                &mut released_output
            ),
            Status::ALREADY_RELEASED
        );
        assert_eq!(released_output, sentinel);
        assert_eq!(model_resource_snapshot(), before_replays);

        let mut live_output = ModelHandle::NULL;
        assert_eq!(
            (table.seal_model.expect("seal"))(
                last_load,
                last_workspace,
                &context,
                &mut live_output
            ),
            Status::OK
        );
        assert_eq!(live_output, last_model);
        assert_eq!(model_resource_snapshot(), before_replays);
    }
}

fn table_for_model() -> ModelArtifactLoadApi {
    model_artifact_load_table()
}

#[test]
fn terminal_replays_and_close_destroy_cleanup_are_deterministic() {
    let _lock = behaviour_lock();
    unsafe {
        let (backend, device, context) = open_fixture();
        let table = table_for_model();
        let payload = canonical_fixture_payload();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        assert_eq!(write(load, &context, 0, &payload), Status::OK);
        let model = seal(load, load_pair.workspace, &context);
        let mut replay = ModelHandle::NULL;
        assert_eq!(
            (table.seal_model.expect("seal"))(load, load_pair.workspace, &context, &mut replay),
            Status::OK
        );
        assert_eq!(replay, model);
        assert_eq!(
            (table.release_model.expect("release"))(model, &context),
            Status::OK
        );
        assert_eq!(
            (core_table().close_device.expect("close"))(device),
            Status::OK
        );
        assert_eq!(model_resource_snapshot().devices, 0);
        assert_eq!(
            (core_table().destroy.expect("destroy"))(backend),
            Status::OK
        );

        let (new_backend, device, context) = open_fixture();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        assert_eq!(
            (core_table().destroy.expect("destroy"))(new_backend),
            Status::BUSY
        );
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        assert_eq!(
            (table.abort_model_load.expect("abort"))(load, load_pair.workspace, &context),
            Status::OK
        );
        assert_eq!(
            (core_table().close_device.expect("close"))(device),
            Status::OK
        );
    }
}

#[test]
fn destroy_requires_the_created_backend_handle() {
    let _lock = behaviour_lock();
    unsafe {
        let (backend, device, context) = open_fixture();
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let before = model_resource_snapshot();
        for candidate in [
            BackendHandle::NULL,
            BackendHandle::new(backend.0.raw + 1, backend.generation()),
            BackendHandle::new(backend.0.raw, backend.generation() + 1),
        ] {
            let status = (core_table().destroy.expect("destroy"))(candidate);
            assert!(matches!(status, Status::INVALID | Status::STALE_GENERATION));
            assert_eq!(model_resource_snapshot(), before);
        }
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        assert_eq!(
            (core_table().close_device.expect("close"))(device),
            Status::OK
        );
        assert_eq!(
            (core_table().destroy.expect("destroy"))(backend),
            Status::OK
        );
        assert_eq!(model_resource_snapshot().devices, 0);
    }
}

#[test]
fn writes_after_seal_and_abort_are_ordinary_refusals() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let payload = canonical_fixture_payload();
        let table = table_for_model();
        let sealed_load_pair = begin(device, &context);
        let sealed_load = sealed_load_pair.load;
        assert_eq!(write(sealed_load, &context, 0, &payload), Status::OK);
        let _model = seal(sealed_load, sealed_load_pair.workspace, &context);
        let before_sealed_write = model_resource_snapshot();
        assert_eq!(write(sealed_load, &context, 0, &payload), Status::INVALID);
        assert_eq!(model_resource_snapshot(), before_sealed_write);

        let aborted_load_pair = begin(device, &context);

        let aborted_load = aborted_load_pair.load;
        assert_eq!(
            (table.abort_model_load.expect("abort"))(
                aborted_load,
                aborted_load_pair.workspace,
                &context
            ),
            Status::OK
        );
        let before_aborted_write = model_resource_snapshot();
        assert_eq!(write(aborted_load, &context, 0, &payload), Status::INVALID);
        assert_eq!(model_resource_snapshot(), before_aborted_write);
    }
}

#[test]
fn repeated_create_preserves_live_backend_and_model_load_ownership() {
    let _lock = behaviour_lock();
    unsafe {
        let world = ConformanceWorld::fixed();
        configure(Behaviour::conforming());
        let table = core_table();
        let mut backend = BackendHandle::NULL;
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), &mut backend),
            Status::OK
        );
        let mut device = DeviceHandle::NULL;
        assert_eq!(
            (table.open_device.expect("open"))(
                backend,
                world.physical_device,
                &world.security,
                &mut device,
            ),
            Status::OK
        );
        let context = context(&world, device);
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let before = model_resource_snapshot();
        let sentinel = BackendHandle::new(900, 900);

        // A second backend of the live generation joins the incarnation (one execution resource
        // bundle per resident model, ADR-0034 Stage 2): it gets its own handle, and neither its
        // create nor its destroy touches what the first backend's device holds.
        let mut same_generation_output = sentinel;
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), &mut same_generation_output),
            Status::OK
        );
        assert_ne!(same_generation_output, sentinel);
        assert_ne!(same_generation_output, backend);
        // One more live backend and nothing else: the second create's own record is the change it
        // is allowed to make.
        assert_eq!(
            model_resource_snapshot(),
            ModelResourceSnapshot {
                backends: before.backends + 1,
                ..before
            }
        );
        assert_eq!(
            (table.destroy.expect("destroy"))(same_generation_output),
            Status::OK
        );
        assert_eq!(model_resource_snapshot(), before);

        let mut different_generation_output = sentinel;
        assert_eq!(
            (table.create.expect("create"))(
                &world.create_info(2),
                &mut different_generation_output
            ),
            Status::BUSY
        );
        assert_eq!(different_generation_output, sentinel);
        assert_eq!(model_resource_snapshot(), before);

        let payload = canonical_fixture_payload();
        assert_eq!(write(load, &context, 0, &payload), Status::OK);
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        assert_eq!((table.close_device.expect("close"))(device), Status::OK);
        assert_eq!((table.destroy.expect("destroy"))(backend), Status::OK);
    }
}

#[test]
fn invalid_create_output_is_transactional_and_recreate_after_destroy_is_allowed() {
    let _lock = behaviour_lock();
    unsafe {
        let world = ConformanceWorld::fixed();
        configure(Behaviour::conforming());
        let table = core_table();
        let before = model_resource_snapshot();
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), std::ptr::null_mut()),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot(), before);

        let mut backend = BackendHandle::NULL;
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), &mut backend),
            Status::OK
        );
        let mut device = DeviceHandle::NULL;
        assert_eq!(
            (table.open_device.expect("open"))(
                backend,
                world.physical_device,
                &world.security,
                &mut device,
            ),
            Status::OK
        );
        let context = context(&world, device);
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let before_active_invalid_output = model_resource_snapshot();
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), std::ptr::null_mut()),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot(), before_active_invalid_output);
        assert_eq!(
            (table_for_model().abort_model_load.expect("abort"))(
                load,
                load_pair.workspace,
                &context
            ),
            Status::OK
        );
        assert_eq!((table.close_device.expect("close"))(device), Status::OK);
        assert_eq!((table.destroy.expect("destroy"))(backend), Status::OK);

        let mut recreated = BackendHandle::NULL;
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(2), &mut recreated),
            Status::OK
        );
        assert_ne!(recreated, BackendHandle::NULL);
        assert_eq!((table.destroy.expect("destroy"))(recreated), Status::OK);
    }
}

#[test]
fn open_device_authenticates_backend_before_allocating_or_writing() {
    let _lock = behaviour_lock();
    unsafe {
        let world = ConformanceWorld::fixed();
        configure(Behaviour::conforming());
        let table = core_table();
        let mut device = DeviceHandle::new(900, 900);
        let before_create = model_resource_snapshot();
        for candidate in [
            BackendHandle::NULL,
            BackendHandle::new(1, 0),
            BackendHandle::new(1, 7),
        ] {
            device = DeviceHandle::new(900, 900);
            assert_eq!(
                (table.open_device.expect("open"))(
                    candidate,
                    world.physical_device,
                    &world.security,
                    &mut device,
                ),
                if candidate.generation() == 0 {
                    Status::INVALID
                } else {
                    Status::STALE_GENERATION
                }
            );
            assert_eq!(device, DeviceHandle::new(900, 900));
            assert_eq!(model_resource_snapshot(), before_create);
        }

        let mut backend = BackendHandle::NULL;
        assert_eq!(
            (table.create.expect("create"))(&world.create_info(1), &mut backend),
            Status::OK
        );
        let before_foreign = model_resource_snapshot();
        for candidate in [
            BackendHandle::new(backend.0.raw + 1, backend.generation()),
            BackendHandle::new(backend.0.raw, backend.generation() + 1),
        ] {
            device = DeviceHandle::new(900, 900);
            assert_eq!(
                (table.open_device.expect("open"))(
                    candidate,
                    world.physical_device,
                    &world.security,
                    &mut device,
                ),
                if candidate.generation() == backend.generation() {
                    Status::INVALID
                } else {
                    Status::STALE_GENERATION
                }
            );
            assert_eq!(device, DeviceHandle::new(900, 900));
            assert_eq!(model_resource_snapshot(), before_foreign);
        }

        assert_eq!(
            (table.open_device.expect("open"))(
                backend,
                world.physical_device,
                &world.security,
                &mut device,
            ),
            Status::OK
        );
        let context = context(&world, device);
        let load_pair = begin(device, &context);
        let load = load_pair.load;
        let payload = canonical_fixture_payload();
        assert_eq!(write(load, &context, 0, &payload), Status::OK);
        let model = seal(load, load_pair.workspace, &context);
        assert_eq!(
            (table_for_model().release_model.expect("release"))(model, &context),
            Status::OK
        );
        assert_eq!((table.close_device.expect("close"))(device), Status::OK);
        assert_eq!((table.destroy.expect("destroy"))(backend), Status::OK);

        let after_destroy = model_resource_snapshot();
        device = DeviceHandle::new(900, 900);
        assert_eq!(
            (table.open_device.expect("open"))(
                backend,
                world.physical_device,
                &world.security,
                &mut device,
            ),
            Status::INVALID
        );
        assert_eq!(device, DeviceHandle::new(900, 900));
        assert_eq!(model_resource_snapshot(), after_destroy);
    }
}

#[test]
fn all_nine_callbacks_observe_a_complete_stateful_lifecycle() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let table: ModelArtifactLoadApi = model_artifact_load_table();
        let profile = canonical_fixture_profile();
        let mut capability = ModelArtifactLoadCapabilityRepr {
            struct_size: 0,
            profile,
            manifest_version: 0,
            supported_encodings: 0,
            supported_schedule_classes: 0,
            max_chunk_bytes: 0,
            supported_registry_encodings: [0; 8],

            max_in_flight: 0,
            max_in_flight_per_seat: 0,
        };
        assert_eq!(
            (table.get_model_load_capability.expect("capability"))(
                device,
                &profile,
                &context.source_operation,
                &mut capability,
            ),
            Status::OK
        );
        assert_eq!(capability.profile, profile);
        let manifest = canonical_fixture_manifest();
        let artifact = ArtifactRepr::of(canonical_fixture_hash(&manifest), &manifest);
        let mut supplied_snapshot = canonical_fixture_snapshot();
        supplied_snapshot.pinned_configuration_hash.digest[0] ^= 1;
        let mut supplied_policy = canonical_fixture_policy();
        supplied_policy.pool_value += 1;
        let mut pair = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
        };
        assert_eq!(
            (model_artifact_load_table().begin_model_load.expect("begin"))(
                device,
                &context,
                &artifact,
                &supplied_snapshot,
                &supplied_policy,
                &mut pair,
            ),
            Status::OK
        );
        assert_eq!(
            model_load_inputs(pair.load),
            Some((supplied_snapshot, supplied_policy))
        );
        let payload = canonical_fixture_payload();
        write(pair.load, &context, 0, &payload[..4]);
        write(pair.load, &context, 4, &payload[4..]);
        let mut model = ModelHandle::NULL;
        assert_eq!(
            (table.seal_model.expect("seal"))(pair.load, pair.workspace, &context, &mut model),
            Status::OK
        );
        assert!(!model.is_null());
        let mut attached = WorkspaceHandle::NULL;
        let requested_policy = canonical_fixture_policy();
        assert_eq!(
            (table.attach_workspace.expect("attach"))(
                model,
                &context,
                &requested_policy,
                &mut attached,
            ),
            Status::OK
        );
        assert_ne!(attached, pair.workspace);
        let mut capacity = WorkspaceCapacityRepr {
            struct_size: 0,
            served_window: 0,
            seats: 0,
            seats_reserved: 0,
            admission_padding: 0,
            pool_blocks: 0,
        };
        assert_eq!(
            (table.get_workspace_capacity.expect("capacity"))(attached, &context, &mut capacity),
            Status::OK
        );
        assert_eq!(
            capacity.struct_size,
            std::mem::size_of::<WorkspaceCapacityRepr>()
        );
        assert_eq!(capacity.served_window, requested_policy.selected_context);
        assert_eq!(capacity.seats, requested_policy.seats);
        assert_eq!(capacity.seats_reserved, 0);
        assert_eq!(capacity.admission_padding, 8);
        assert_eq!(capacity.pool_blocks, 2);
        assert_eq!(
            (table.release_workspace.expect("release"))(attached, &context),
            Status::OK
        );
        assert_eq!(
            (table.release_workspace.expect("release"))(pair.workspace, &context),
            Status::OK
        );
        assert_eq!(
            (table.release_model.expect("release model"))(model, &context),
            Status::OK
        );
    }
}

#[test]
fn pair_and_generation_mismatches_refuse_before_state_changes() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let pair = begin(device, &context);
        let wrong_workspace =
            WorkspaceHandle::new(pair.workspace.0.raw + 1, pair.workspace.generation());
        let mut model = ModelHandle::NULL;
        let table = model_artifact_load_table();
        assert_eq!(
            (table.seal_model.expect("seal"))(pair.load, wrong_workspace, &context, &mut model,),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot().sealed_sessions, 0);
        let stale = ModelLoadContextRepr {
            device_incarnation: context.device_incarnation + 1,
            ..context
        };
        assert_eq!(
            (table.abort_model_load.expect("abort"))(pair.load, pair.workspace, &stale),
            Status::DENIED
        );
        assert_eq!(model_resource_snapshot().loading_sessions, 1);
    }
}

#[test]
fn malformed_pair_output_is_refused_without_publishing() {
    let _lock = behaviour_lock();
    unsafe {
        let (_backend, device, context) = open_fixture();
        let manifest = canonical_fixture_manifest();
        let artifact = ArtifactRepr::of(canonical_fixture_hash(&manifest), &manifest);
        let mut pair = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
        };
        let mut malformed_snapshot = canonical_fixture_snapshot();
        malformed_snapshot.struct_size = 0;
        let policy = canonical_fixture_policy();
        assert_eq!(
            (model_artifact_load_table().begin_model_load.expect("begin"))(
                device,
                &context,
                &artifact,
                &malformed_snapshot,
                &policy,
                &mut pair,
            ),
            Status::INVALID
        );
        assert_eq!(model_resource_snapshot().loading_sessions, 0);
        assert_eq!(model_resource_snapshot().models, 0);
    }
}
