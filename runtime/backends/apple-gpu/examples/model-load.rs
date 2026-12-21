// =============================================================================
// File: model-load.rs
// Description: Loads one real model through this backend's ABI group 13 on the Metal device: the
//              capability row, the arena charged at begin, every chunk verified, the seal, a
//              poisoned load giving its arena back at once, and the release.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example model-load -- --model ~/models/bielik-7b-Q4_K_M.gguf
// =============================================================================

//! **A witness of the load path, and it says so: it runs no model and measures no rate.** Every
//! model call crosses this backend's `extern "C"` tables through `InProcessAdapter`, the adapter
//! the core hosts a plugin with; the manifest and the chunks are the host's own
//! (`tenta_serving::producer::ManifestProducer`), produced from the admitted file exactly as the
//! serving path produces them.
//!
//! What it checks, each against a number read independently of the plugin:
//!
//! 1. The capability row advertises every destination of the manifest; the mixed, NVFP4 and
//!    `qwen3` dense profiles are refused.
//! 2. `begin_model_load` charges the device by the arena, page-rounded, before any chunk: Metal's
//!    own `currentAllocatedSize`, read through a second handle on the device, moves by exactly it.
//! 3. A load whose weights chunk differs from the manifest by one byte is refused at that chunk,
//!    naming the tensor's leaf, and the device counter is back where it was before the load began
//!    — at the refusal, before any abort.
//! 4. A load whose constants chunk differs by one byte (with an honest flat digest of its own
//!    bytes) takes every write and is refused at the seal, which gives the arena back.
//! 5. The faithful load seals; a second security context can neither release nor attach to it;
//!    the workspace capacity is refused (no engine is cut); closing the device is refused while
//!    the model is resident; releasing it gives the arena back.

use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use tenta_backend_apple_gpu::device::MetalDevice;
use tenta_backend_apple_gpu::executor;
use tenta_backend_apple_gpu::hosting;
use tenta_backend_apple_gpu::plugin;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::hosting::{
    BackendAdapter, InProcessAdapter, SourceModelBeginReply, SourceParentInstallReply,
    TrustedModelTransport,
};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope, SourceOperationContext, SourceParentEndpoint,
    SourceParentReply, SourceParentRequest, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_execution_artifact::{
    COMPONENT_CONSTANTS, COMPONENT_WEIGHTS, chunk_hash, write_tree_hash,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

const LOAD_ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            println!("verdict=FAILED");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("model-load: {error}");
            ExitCode::FAILURE
        }
    }
}

fn model_path() -> Result<PathBuf, Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [flag, path] if flag == "--model" => Ok(PathBuf::from(path)),
        _ => Err("usage: model-load --model <path>".into()),
    }
}

/// The wire form of one admitted snapshot, as `tenta`'s plugin session builds it.
fn snapshot_repr(
    snapshot: &tenta_serving::model::AdmittedModelSnapshot,
) -> Result<ModelSnapshotRepr, Box<dyn Error>> {
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    Ok(ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: ContentHashRepr::of(snapshot.source())?,
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            ContentHashRepr::of(&snapshot.profile().body_hash)?,
            ContentHashRepr::of(&snapshot.profile().schema_ref)?,
        )?,
        shape_hash: ContentHashRepr::of(snapshot.shape_hash())?,
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
            recurrence_state: recurrence.map_or(0, |it| it.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| it.full_attention_interval as u64),
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: ContentHashRepr::of(snapshot.model_pin())?,
        pinned_processors_hash: ContentHashRepr::of(snapshot.processors_pin())?,
        pinned_configuration_hash: ContentHashRepr::of(snapshot.configuration_pin())?,
        snapshot_hash: ContentHashRepr::of(snapshot.hash())?,
    })
}

/// The source parent's endpoint. This backend never calls it; the ABI requires a callable one.
extern "C" fn source_parent(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn source_context(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

/// Whether a plugin call was refused `DENIED`, the status of an envelope mismatch.
fn denied<T>(answer: &Result<T, tenta_backend_apple_gpu::refusal::AppleRefusal>) -> bool {
    matches!(answer, Err(refusal) if refusal.status() == Status::DENIED)
}

fn check(passed: &mut bool, label: &str, holds: bool, detail: String) {
    println!(
        "check {label}={} {detail}",
        if holds { "ok" } else { "FAILED" }
    );
    *passed &= holds;
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<bool, Box<dyn Error>> {
    let path = model_path()?;
    println!("model-load model={} (diagnostic)", path.display());
    let mut passed = true;

    // ---- the host half: admission, the manifest, the snapshot ---------------------------------
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    if !AdmittedModel::admit(&mut original, &path) {
        return Err(original
            .refusal()
            .map_or_else(
                || "the admission did not complete".to_owned(),
                |cause| cause.to_string(),
            )
            .into());
    }
    let model = Rc::clone(original.model().ok_or("the admitted model is absent")?);
    let snapshot = model.snapshot()?;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1")?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )?;
    let produced = ManifestProducer::produce(&model, &schema)?;
    let manifest = produced.manifest();
    let manifest_bytes = manifest.encode()?;
    let artifact_hash = ContentHashRepr::of(produced.content_address())?;
    let snapshot_repr = snapshot_repr(&snapshot)?;
    let arena_bytes = manifest
        .spans
        .iter()
        .map(|span| span.arena_offset + span.length)
        .max()
        .ok_or("no span")?;
    println!(
        "manifest profile={} schedule_class={} tensors={} arena_bytes={arena_bytes}",
        manifest.profile.name,
        manifest.schedule_class,
        manifest.tensors.len()
    );

    // ---- the plugin, behind the adapter the core hosts it with --------------------------------
    let admitted = hosting::register(&mut AdapterRegistry::new(), &plugin::tables())?;
    let mut adapter: InProcessAdapter = hosting::in_process_adapter(admitted.generation())?;
    let backend = adapter.create(BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: u32::try_from(adapter.generation())?,
        security: LOAD_ENVELOPE,
    })?;
    let physical = hosting::default_physical_device()?;
    let device: DeviceHandle = adapter.open_device(backend, physical, LOAD_ENVELOPE)?;
    // An independent reading of the device's counter: a second handle on the same MTLDevice.
    let counter = MetalDevice::open_default()?;
    let page = adapter.placement_capabilities(device)?.allocation_granule;
    let charged = arena_bytes.div_ceil(page) * page;

    let mut parent_context = 1_u8;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_mut(&mut parent_context).cast(),
        callback: Some(source_parent),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source_context(1)
    };
    let mut install_reply: Option<SourceParentInstallReply> = None;
    adapter.install_source_parent(device, &endpoint, &installation, &mut install_reply)?;

    // 1. the capability row against the manifest's destinations, and the refused profiles.
    let row =
        adapter.get_model_load_capability(device, snapshot_repr.profile, &source_context(1))?;
    let unadvertised: Vec<u32> = manifest
        .tensors
        .iter()
        .map(|tensor| tensor.encoding)
        .filter(|code| !row.advertises(*code))
        .collect();
    check(
        &mut passed,
        "capability_row",
        unadvertised.is_empty(),
        format!(
            "encodings={:#b} registry={:?} schedule_classes={:#b} unadvertised={unadvertised:?}",
            row.supported_encodings,
            row.supported_registry_encodings,
            row.supported_schedule_classes
        ),
    );
    for profile in tenta_execution_artifact::resident_profiles()?.iter() {
        if profile.name == manifest.profile.name {
            continue;
        }
        let reference = ProfileRefRepr::new(
            profile.name,
            profile.version,
            ContentHashRepr::of(&profile.body_hash)?,
            ContentHashRepr::of(&profile.schema_ref)?,
        )?;
        let refused = adapter.get_model_load_capability(device, reference, &source_context(2));
        check(
            &mut passed,
            "profile_refused",
            refused.is_err(),
            format!("profile={} answer={:?}", profile.name, refused.err()),
        );
    }

    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 4096,
        prefill_chunk_tokens: 512,
    };

    // 3. first, a load whose first weights chunk differs from the manifest by one byte.
    {
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: LOAD_ENVELOPE,
            device_incarnation: device.generation(),
            source_operation: source_context(3),
        };
        let before = counter.device_allocated_bytes() as u64;
        let mut reply: Option<SourceModelBeginReply> = None;
        let pair = adapter.begin_model_load(
            device,
            &context,
            &manifest_bytes,
            artifact_hash,
            &snapshot_repr,
            &policy,
            &mut reply,
        )?;
        let after_begin = counter.device_allocated_bytes() as u64;
        check(
            &mut passed,
            "charged_at_begin",
            after_begin - before == charged,
            format!(
                "device_delta={} arena_bytes={arena_bytes} page={page} charged={charged}",
                after_begin - before
            ),
        );
        let mut refusal = None;
        let mut corrupted = false;
        let outcome = produced.upload(&model, |chunk| -> Result<(), Box<dyn Error>> {
            if chunk.component == COMPONENT_WEIGHTS && !corrupted {
                corrupted = true;
                let mut bytes = chunk.bytes.to_vec();
                let middle = bytes.len() / 2;
                bytes[middle] ^= 0x01;
                let leaves = tenta_execution_artifact::chunk_leaves(&bytes);
                // The transport node is honest about the changed bytes: only the manifest's leaves
                // can tell.
                let node = ContentHashRepr::of(&write_tree_hash(bytes.len() as u64, &leaves)?)?;
                if let Err(error) = adapter.write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    &bytes,
                    node,
                ) {
                    refusal = Some(error.to_string());
                    return Err("stop at the refusal".into());
                }
                return Ok(());
            }
            adapter.write_model_chunk(
                pair.load,
                &context,
                chunk.component,
                chunk.offset,
                chunk.bytes,
                ContentHashRepr::of(&chunk.hash)?,
            )?;
            Ok(())
        });
        let at_refusal = counter.device_allocated_bytes() as u64;
        check(
            &mut passed,
            "changed_byte_refused",
            outcome.is_err() && refusal.is_some(),
            format!("refusal={refusal:?}"),
        );
        check(
            &mut passed,
            "arena_back_at_refusal",
            at_refusal == before,
            format!("device_before={before} device_at_refusal={at_refusal}"),
        );
        adapter.abort_model_load(pair.load, pair.workspace, &context)?;
    }

    // 4. a load whose constants chunk differs from the manifest by one byte, carrying the flat
    // digest of its own changed bytes: every write is accepted, and the seal — which compares the
    // constants tensors with the manifest's leaves — refuses, giving the arena back. Driven at the
    // plugin's executor, below the host: the host keeps a seal reservation on a device whose seal
    // was refused (its fail-closed rule, AMD's too), which would hold the device for the rest of
    // this run.
    {
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: LOAD_ENVELOPE,
            device_incarnation: device.generation(),
            source_operation: source_context(5),
        };
        let before = counter.device_allocated_bytes() as u64;
        let pair = executor::backend()
            .begin_model_load(
                device,
                &context,
                &manifest_bytes,
                artifact_hash,
                &snapshot_repr,
                &policy,
            )
            .map_err(|refusal| format!("begin: {refusal}"))?;
        let mut changed_constants = false;
        produced.upload(&model, |chunk| -> Result<(), Box<dyn Error>> {
            let mut bytes = chunk.bytes.to_vec();
            let mut hash = ContentHashRepr::of(&chunk.hash)?;
            if chunk.component == COMPONENT_CONSTANTS && !changed_constants {
                changed_constants = true;
                bytes[0] ^= 0x01;
                hash = ContentHashRepr::of(&chunk_hash(&bytes)?)?;
            }
            executor::backend()
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    &bytes,
                    hash,
                )
                .map_err(|refusal| format!("write: {refusal}"))?;
            Ok(())
        })?;
        let sealed = executor::backend().seal_model(pair.load, pair.workspace, &context);
        let after = counter.device_allocated_bytes() as u64;
        check(
            &mut passed,
            "changed_constants_refused_at_seal",
            changed_constants
                && matches!(
                    &sealed,
                    Err(tenta_backend_apple_gpu::refusal::AppleRefusal::ModelChunkMismatch {
                        tensor,
                        ..
                    }) if tensor.ends_with("norm.weight")
                )
                && after == before,
            format!(
                "seal={:?} device_before={before} device_after={after}",
                sealed.err().map(|refusal| refusal.to_string())
            ),
        );
        executor::backend()
            .release_workspace(pair.workspace, &context)
            .map_err(|refusal| format!("release: {refusal}"))?;
    }

    // 5. the faithful load.
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: LOAD_ENVELOPE,
        device_incarnation: device.generation(),
        source_operation: source_context(4),
    };
    let before = counter.device_allocated_bytes() as u64;
    let mut reply: Option<SourceModelBeginReply> = None;
    let begun = Instant::now();
    let pair = adapter.begin_model_load(
        device,
        &context,
        &manifest_bytes,
        artifact_hash,
        &snapshot_repr,
        &policy,
        &mut reply,
    )?;
    let report = produced.upload(&model, |chunk| -> Result<(), Box<dyn Error>> {
        adapter.write_model_chunk(
            pair.load,
            &context,
            chunk.component,
            chunk.offset,
            chunk.bytes,
            ContentHashRepr::of(&chunk.hash)?,
        )?;
        Ok(())
    })?;
    let sealed = adapter.seal_model(pair.load, pair.workspace, &context)?;
    let elapsed = begun.elapsed();
    let resident = counter.device_allocated_bytes() as u64;
    check(
        &mut passed,
        "sealed_resident",
        resident - before == charged,
        format!(
            "chunks={} seconds={:.1} device_delta={} charged={charged}",
            report.chunks,
            elapsed.as_secs_f64(),
            resident - before
        ),
    );
    let capacity = adapter.get_workspace_capacity(pair.workspace, &context);
    check(
        &mut passed,
        "no_engine_capacity_refused",
        capacity.is_err(),
        format!("answer={:?}", capacity.err()),
    );
    let close = adapter.close_device(device);
    check(
        &mut passed,
        "close_refused_while_resident",
        close.is_err(),
        format!("answer={:?}", close.err()),
    );
    // A second security context reaches neither the model nor its workspace, at the plugin itself
    // (below the host's own owner records).
    let intruder = ModelLoadContextRepr {
        security: SecurityEnvelope {
            security_context: LOAD_ENVELOPE.security_context + 1,
            tenant: LOAD_ENVELOPE.tenant,
        },
        ..context
    };
    let release = executor::backend().release_model(sealed, &intruder);
    let attach = executor::backend().attach_workspace(sealed, &intruder, &policy);
    check(
        &mut passed,
        "other_context_refused",
        denied(&release) && denied(&attach),
        format!("release={:?} attach={:?}", release.err(), attach.err()),
    );
    adapter.release_workspace(pair.workspace, &context)?;
    adapter.release_model(sealed, &context)?;
    let released = counter.device_allocated_bytes() as u64;
    check(
        &mut passed,
        "released",
        released == before,
        format!("device_before={before} device_after_release={released}"),
    );
    adapter.close_device(device)?;
    adapter.destroy(backend)?;
    println!("verdict={}", if passed { "ok" } else { "FAILED" });
    Ok(passed)
}
