// =============================================================================
// File: hybrid_load_tests.rs
// Description: The CPU's Qwen3.5 hybrid (profile qwen35-hybrid, TF-P02-104 slice 1) loaded from the real Qwen3.5-0.8B and 4B Q4_K_M files through the plugin's model-load words on the in-process adapter: the capability row, begin, every chunk, seal, the sealed program's shape and plane formats, the placement ledger held to the seats' actual allocations and to the shape's figures written out by hand, the step words refused by name, and the release giving every byte back.
// Example: cargo test --release -p tenta-backend-cpu --lib hybrid_load_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Inputs.** `TENTA_QWEN35_08B` (default `<test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf`) and
//! `TENTA_QWEN35_4B` (default `<test models>/bench/Qwen3.5-4B-Q4_K_M.gguf`), the files of the
//! ADR-0016 amendment of 2026-10-06. A missing file fails the test by name: it checks nothing
//! without it.

use crate::dense_kernels::{Layout, Quant};
use crate::hybrid_engine::{Holding, Mixer};
use crate::matrix::CpuWorld;
use crate::{executor, host, hosting};
use std::path::PathBuf;
use std::time::Instant;
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, ExecutionBufferRepr, ModelLoadContextRepr, ModelShapeRepr,
    ModelSnapshotRepr, ProfileRefRepr, SeatContextRepr, SliceRepr, SourceOperationContext,
    SourceParentEndpoint, SourceParentReply, SourceParentRequest, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_serving::model::{AdmittedModel, AdmittedModelSnapshot, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

pub(super) extern "C" fn no_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

pub(super) fn model_path(variable: &str, name: &str) -> PathBuf {
    let path = std::env::var_os(variable).map_or_else(
        || PathBuf::from(tenta_test_models::path("bench")).join(name),
        PathBuf::from,
    );
    assert!(
        path.is_file(),
        "the hybrid load test needs {name} at {} (or {variable}): it checks nothing without it",
        path.display()
    );
    path
}

pub(super) fn snapshot_repr(snapshot: &AdmittedModelSnapshot) -> ModelSnapshotRepr {
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    let hash = |h: &tenta_core_types::ContentHash| ContentHashRepr::of(h).expect("a hash");
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(snapshot.source()),
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            hash(&snapshot.profile().body_hash),
            hash(&snapshot.profile().schema_ref),
        )
        .expect("a profile reference"),
        shape_hash: hash(snapshot.shape_hash()),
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
        pinned_model_hash: hash(snapshot.model_pin()),
        pinned_processors_hash: hash(snapshot.processors_pin()),
        pinned_configuration_hash: hash(snapshot.configuration_pin()),
        snapshot_hash: hash(snapshot.hash()),
    }
}

/// The figures one load is held to: the file, its layer count and the per-quant plane counts are
/// printed, the rest asserted.
struct Expected {
    variable: &'static str,
    file: &'static str,
    layers: usize,
    hidden: usize,
}

/// **Loads one hybrid file through the words, holds the ledger to the seats' allocations and to the
/// shape, refuses the step words by name, and gives everything back.**
#[allow(clippy::too_many_lines)]
fn load_and_seal(expected: &Expected) {
    let _lock = host::plugin_lock();
    host::reset();
    let path = model_path(expected.variable, expected.file);
    let started = Instant::now();
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &path),
        "admitted: {:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
    assert_eq!(snapshot.profile.name(), Ok("qwen35-hybrid"));
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let manifest = produced.manifest();
    let admitted = started.elapsed();

    let world = CpuWorld::fixed();
    let mut adapter = hosting::in_process_adapter(1).expect("an adapter");
    let backend_handle = adapter.create(world.create_info(1)).expect("the backend");
    let device = adapter
        .open_device(backend_handle, world.physical_device, world.security)
        .expect("the device");
    let installation = SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 93,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: adapter.generation(),
        operation_nonce: 0,
    };
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(no_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut installed)
        .expect("installed");
    assert!(matches!(
        installed,
        Some(SourceParentInstallReply::Returned(Status::OK))
    ));
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation
        },
    };

    // the capability row advertises every tensor's destination and the mixed schedule
    let capability = adapter
        .get_model_load_capability(device, snapshot.profile, &context.source_operation)
        .expect("the hybrid's capability row");
    for tensor in &manifest.tensors {
        assert!(
            capability.advertises(tensor.encoding),
            "{} ({})",
            tensor.name,
            tensor.encoding
        );
    }
    assert_eq!(manifest.schedule_class, 1);
    assert_ne!(capability.supported_schedule_classes & (1 << 1), 0);

    let (seats, positions) = (2_u32, 4096_u64);
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats,
        seats_reserved: 0,
        selected_context: positions,
        prefill_chunk_tokens: 256,
    };
    let baseline = executor::backend().resident_memory_observation();
    let address = ContentHashRepr::of(produced.content_address()).expect("an address");
    let mut reply = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &manifest.encode().expect("encoded"),
            address,
            &snapshot,
            &policy,
            &mut reply,
        )
        .expect("begun");
    let uploading = Instant::now();
    produced
        .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )
                .map_err(|refusal| format!("{refusal:?}"))?;
            Ok(())
        })
        .expect("every chunk written");
    let uploaded = uploading.elapsed();
    let model_handle = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    let executable = adapter
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("a resident executable");
    let input = adapter.alloc(device, 4096).expect("an input");
    let output = adapter.alloc(device, 4096).expect("an output");
    let buffers = [
        ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
        ExecutionBufferRepr::new(output, 0, 4096, 1, ExecutionBufferRepr::ACCESS_WRITE),
    ];
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: ProfileRefRepr::new(
            "decoder",
            1,
            ContentHashRepr::ZERO,
            ContentHashRepr::ZERO,
        )
        .expect("the decoder profile"),
        carries_exact_requirement: 0,
        security: world.security,
        allocations: SliceRepr::empty(),
    };
    adapter.bind(executable, &info, &buffers).expect("bound");
    let seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model: model_handle,
        workspace: pair.workspace,
        slot,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat(0))
        .expect("the executable bound to the hybrid");

    // the sealed program: the declared shape, the interval, every plane interleaved, a tied head
    let s = snapshot.shape;
    let page = crate::placement::page_bytes();
    let charge = |bytes: u64| bytes.div_ceil(page) * page;
    // the seal allocates no seat (ADR-0067 step 3): every id is acquired through the group's word before the seats' ledger is read
    for slot in 0..seats {
        let taken = crate::seat_lifecycle::acquire(&mut executor::backend(), &seat(0))
            .expect("acquire_seat answers");
        assert_eq!(
            (taken.seat, taken.exhausted),
            (
                slot,
                tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_NONE
            )
        );
    }
    let (attention, recurrent, formats, model_backed, workspace_backed, allocations) = {
        let backend = executor::backend();
        let load = backend.residents().models[&model_handle.0.raw];
        let row = &backend.residents().loads[&load];
        let program = row.hybrid.as_ref().expect("a hybrid program");
        assert!(row.program.is_none() && row.whisper.is_none() && row.vision.is_none());
        assert_eq!(program.layers.len(), expected.layers);
        assert_eq!(program.widths.hidden, expected.hidden);
        assert_eq!(program.widths.kv(), s.kv_elements as usize);
        assert_eq!(program.widths.vocabulary, s.vocabulary as usize);
        assert_eq!(
            (program.widths.state, program.widths.conv_kernel),
            (
                s.recurrence_state as usize,
                s.recurrence_conv_kernel as usize
            )
        );
        let attention = program.attention_layers();
        assert_eq!(attention, expected.layers / 4);
        for (ordinal, layer) in program.layers.iter().enumerate() {
            assert_eq!(
                matches!(layer.mixer, Mixer::Attention { .. }),
                (ordinal + 1) % 4 == 0,
                "layer {ordinal}"
            );
        }
        assert_eq!(program.head, program.embedding, "the head is the embedding");
        assert_eq!(program.head.layout, Layout::Interleaved);
        let mut formats = std::collections::BTreeMap::<String, usize>::new();
        let mut count = |m: &crate::hybrid_engine::HybridPlane| {
            assert_eq!(m.layout, Layout::Interleaved);
            *formats.entry(format!("{:?}", m.quant)).or_default() += 1;
        };
        for layer in &program.layers {
            match &layer.mixer {
                Mixer::Attention {
                    query,
                    key,
                    value,
                    output,
                    ..
                } => [query, key, value, output].into_iter().for_each(&mut count),
                Mixer::Recurrence {
                    qkv,
                    gate,
                    alpha,
                    beta,
                    output,
                    ..
                } => [qkv, gate, alpha, beta, output]
                    .into_iter()
                    .for_each(&mut count),
            }
            [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down]
                .into_iter()
                .for_each(&mut count);
        }
        count(&program.head);
        assert!(
            formats.contains_key(&format!("{:?}", Quant::Q5K)),
            "{formats:?}"
        );
        // every charge of the load is the device's one ledger's, held to the measured resident budget (ADR-0016
        // amendments of 2026-11-01 and 2026-11-17)
        // and the ledger holds nothing else but this test's own two buffers (since 2026-11-17 an ordinary buffer is
        // charged on the same ledger, by whole pages)
        assert_eq!(
            backend.memory_reserved(),
            row.model_reserved + row.workspace_reserved + 2 * charge(4096)
        );
        // the model's charge: the weights arena and what the seal copied out of the constants, which it then gave back
        // (the memory contract's C1.1 and C5: the constants held once)
        assert!(manifest.spans[1].length > 0);
        assert_eq!(
            (row.constants.capacity(), row.constant_written_capacity()),
            (0, 0)
        );
        assert_eq!(
            row.model_backed,
            charge(manifest.spans[0].length) + charge(program.copied_bytes())
        );
        // and its reservation is the begin's less the span and the coverage map's share of the bookkeeping promise
        let metadata = manifest
            .sections
            .iter()
            .find(|section| section.kind == 1)
            .expect("the metadata section")
            .length;
        let bookkeeping = crate::encoder_load::bookkeeping_bytes(
            manifest.encode().expect("encoded").len() as u64,
            metadata,
            manifest.spans[1].length,
        )
        .expect("the bookkeeping");
        assert_eq!(
            row.model_reserved,
            charge(manifest.spans[0].length) + charge(bookkeeping)
                - crate::encoder_load::coverage_share(
                    manifest.spans[1].length,
                    crate::placement::page_bytes()
                )
        );
        let allocations: Vec<Vec<(Holding, u64)>> = row
            .hybrid_seats
            .iter()
            .map(|seat| seat.as_ref().expect("a seat at home").allocations())
            .collect();
        (
            attention,
            expected.layers - attention,
            formats,
            row.model_backed,
            row.workspace_backed,
            allocations,
        )
    };

    // the ledger: weights the model's backing, cache and working the seats' actual allocations,
    // page by page, and the cache the shape's figures written out by hand
    let ledger = adapter
        .get_placement_ledger(&seat(0))
        .expect("the hybrid's placement ledger");
    let actual = |wanted: Holding| -> u64 {
        allocations
            .iter()
            .flatten()
            .filter(|(holding, _)| *holding == wanted)
            .map(|(_, bytes)| charge(*bytes))
            .sum()
    };
    let (kv, state, value_heads, key_heads, kernel) = (
        s.kv_elements,
        s.recurrence_state,
        s.recurrence_value_heads,
        s.recurrence_key_heads,
        s.recurrence_conv_kernel,
    );
    let channels = (2 * key_heads + value_heads) * state;
    // the record's row of the block table (a block of the window an entry, none without attention; ADR-0069 B3)
    // and the two tables that hold the recurrent layers' states and windows
    let block_row = if attention == 0 || kv == 0 {
        0
    } else {
        charge(positions.div_ceil(crate::placement::CPU_CACHE_BLOCK_POSITIONS as u64) * 4)
    };
    let tables = block_row + 2 * charge(recurrent as u64 * 24);
    let by_hand = u64::from(seats)
        * (2 * attention as u64 * charge(positions * kv * 2)
            + recurrent as u64
                * (charge(value_heads * state * state * 4) + charge((kernel - 1) * channels * 4))
            + tables);
    assert_eq!(ledger.cache, actual(Holding::Cache));
    assert_eq!(
        ledger.cache, by_hand,
        "the shape's caches, states and windows"
    );
    assert_eq!(ledger.working, actual(Holding::Working));
    assert_eq!(ledger.cache + ledger.working, workspace_backed);
    assert_eq!(ledger.weights, model_backed);
    assert_eq!(ledger.on_card_total, model_backed + workspace_backed);
    assert_eq!(ledger.consistent, 1);
    let (capacity, report) = adapter
        .get_seat_capacity(&seat(1))
        .expect("the seat's capacity");
    assert_eq!(report.cache_bytes, ledger.cache);
    assert_eq!(capacity.held_blocks, 0);

    // the words that would step or encode the hybrid are refused by name
    {
        let mut backend = executor::backend();
        let Err(refusal) = crate::encoder_runtime::claim(&mut backend, executable, &seat(0)) else {
            panic!("a hybrid seat is not an encoder's");
        };
        assert_eq!(refusal.status(), Status::INVALID);
        assert!(
            refusal.reason.contains("qwen35-hybrid"),
            "{}",
            refusal.reason
        );
        let refusal = crate::encoder_runtime::generation_refusal(&backend, executable);
        assert!(
            refusal.reason.contains("qwen35-hybrid"),
            "{}",
            refusal.reason
        );
    }

    println!(
        "hybrid-cpu {} layers={} attention={attention} recurrent={recurrent} formats={formats:?} \
         admit+produce={:.1}s upload={:.1}s weights_span={} constants_span={} \
         ledger weights={} cache={} working={} total={} seats={seats} positions={positions}",
        expected.file,
        expected.layers,
        admitted.as_secs_f64(),
        uploaded.as_secs_f64(),
        manifest.spans[0].length,
        manifest.spans[1].length,
        ledger.weights,
        ledger.cache,
        ledger.working,
        ledger.on_card_total,
    );

    // the release gives every reserved and backed byte back (a retained acknowledgement's page
    // aside, as for every resident)
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("the workspace released");
    adapter
        .release_model(model_handle, &context)
        .expect("the model released");
    adapter.unload_region(executable).expect("unloaded");
    adapter.free(device, input).expect("freed");
    adapter.free(device, output).expect("freed");
    let after = executor::backend().resident_memory_observation();
    let retained = charge(std::mem::size_of::<crate::encoder_load::CpuResidentAck>() as u64);
    assert_eq!(after.0, baseline.0 + retained);
    assert_eq!(after.1, baseline.1);
    host::reset();
}

/// **Qwen3.5-0.8B `Q4_K_M` loads and seals on the CPU through the words** (TF-P02-104 slice 1).
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5-0.8B file (TENTA_QWEN35_08B)"]
fn qwen35_0_8b_loads_and_seals_with_a_truthful_ledger() {
    load_and_seal(&Expected {
        variable: "TENTA_QWEN35_08B",
        file: "Qwen3.5-0.8B-Q4_K_M.gguf",
        layers: 24,
        hidden: 1024,
    });
}

/// **Qwen3.5-4B `Q4_K_M` loads and seals on the CPU through the words**, inside the measured resident budget.
#[test]
#[ignore = "reads the 2.6 GB Qwen3.5-4B file (TENTA_QWEN35_4B)"]
fn qwen35_4b_loads_and_seals_with_a_truthful_ledger() {
    load_and_seal(&Expected {
        variable: "TENTA_QWEN35_4B",
        file: "Qwen3.5-4B-Q4_K_M.gguf",
        layers: 32,
        hidden: 2560,
    });
}
