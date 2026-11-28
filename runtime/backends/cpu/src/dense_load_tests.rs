// =============================================================================
// File: dense_load_tests.rs
// Description: The CPU's dense decoder (profile dense-native, kind 0; TF-P02-104 text generation, slice D1) loaded from the real Bielik 7B Q4_K_M file through the plugin's model-load words: capability row, begin, every chunk, seal, the sealed program's shape and the ledger.
// Example: cargo test --release -p tenta-backend-cpu --lib dense_load_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Input.** `TENTA_BIELIK_7B` (default `<test models>/bench/bielik-7b-Q4_K_M.gguf`), the file of the
//! frozen-token cells. A missing file fails the test by name: it checks nothing without it.

use crate::hybrid_load_tests::{model_path, no_source_authority, snapshot_repr};
use crate::matrix::CpuWorld;
use crate::{executor, host, hosting};
use std::time::Instant;
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ArtifactRepr, BatchedStepRepr, ContentHashRepr, ExecutionBufferRepr, ModelLoadContextRepr,
    PrefillChunkInput, ProfileRefRepr, SeatContextRepr, SliceRepr, SourceOperationContext,
    SourceParentEndpoint, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

/// **Bielik 7B `Q4_K_M` loads and seals on the CPU through the words**: the capability row
/// advertises every tensor's destination on the dense schedule, the charges are the resident
/// budget's, the sealed program is the declared shape's, the weights ledger is the model's backing,
/// and the release gives every byte back.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file (TENTA_BIELIK_7B)"]
#[allow(clippy::too_many_lines)]
fn bielik_7b_loads_and_seals_with_a_truthful_ledger() {
    let _lock = host::plugin_lock();
    host::reset();
    let path = model_path("TENTA_BIELIK_7B", "bielik-7b-Q4_K_M.gguf");
    let started = Instant::now();
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &path),
        "admitted: {:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
    assert_eq!(snapshot.profile.name(), Ok("amd-dense-native"));
    assert!(crate::dense_resident::is_dense_shape(&snapshot.shape));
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

    // the capability row advertises every tensor's destination and the dense schedule
    let capability = adapter
        .get_model_load_capability(device, snapshot.profile, &context.source_operation)
        .expect("the dense decoder's capability row");
    for tensor in &manifest.tensors {
        assert!(
            capability.advertises(tensor.encoding),
            "{} ({})",
            tensor.name,
            tensor.encoding
        );
    }
    assert_eq!(manifest.schedule_class, 0);
    assert_ne!(capability.supported_schedule_classes & (1 << 0), 0);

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
    // the mode is the plan's alone: the default is the integer product (owner decision of 2026-11-07); the exact `f32` one when the test is told so (TENTA_DENSE_ACTIVATION=exact), as `--prompt-precision exact` does
    let exact_asked = std::env::var("TENTA_DENSE_ACTIVATION").is_ok_and(|value| value == "exact");
    let q8 = !exact_asked;
    if exact_asked {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let plan = [
            Role::request(
                role::PROMPT_ACTIVATION,
                Role::PREFERRED,
                crate::precision::F32_ROW_MAJOR,
                [0; 4],
            ),
            Role::request(
                role::DECODE_ACTIVATION,
                Role::PREFERRED,
                crate::precision::F32_ROW_MAJOR,
                [0; 4],
            ),
        ];
        let mut answer = plan;
        adapter
            .set_precision_plan(pair.load, &context, &plan, &mut answer)
            .expect("the plan is honoured");
    }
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
    let seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model: model_handle,
        workspace: pair.workspace,
        slot,
        reserved: 0,
    };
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
    adapter
        .bind_model(executable, &seat(0))
        .expect("the executable bound to the dense decoder");

    let page = crate::placement::page_bytes();
    let charge = |bytes: u64| bytes.div_ceil(page) * page;
    {
        let backend = executor::backend();
        let load = backend.residents().models[&model_handle.0.raw];
        let row = &backend.residents().loads[&load];
        let program = row.dense.as_ref().expect("a dense program");
        assert!(
            row.program.is_none()
                && row.whisper.is_none()
                && row.vision.is_none()
                && row.hybrid.is_none()
        );
        assert_eq!(program.layers() as u64, snapshot.shape.layers);
        assert_eq!(program.hidden as u64, snapshot.shape.hidden);
        assert_eq!(program.vocabulary as u64, snapshot.shape.vocabulary);
        assert_eq!(program.kv_elements() as u64, snapshot.shape.kv_elements);
        // no seat is allocated at the seal (ADR-0067 step 3)
        assert!(row.dense_seats.iter().all(Option::is_none));
        // every charge of the load is the device's one ledger's, held to the measured resident budget
        // and the ledger holds nothing else but this test's own two buffers (since 2026-11-17 an ordinary buffer is
        // charged on the same ledger, by whole pages)
        assert_eq!(
            backend.memory_reserved(),
            row.model_reserved + row.workspace_reserved + 2 * charge(4096)
        );
        // the weights arena and the norms and frequencies the seal copied out of the constants, which it then gave back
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
    }
    // the words: two seats acquired through group 38, the frozen record's 512-token prompt on both in
    // one prefill call (two chunks of 256), the first token against the frozen 28708, then five
    // decode rows together; the rows of the two seats are the same bits (the one-path rule), and
    // one seat alone gives them again
    let argmax = |row: &[f32]| -> u32 {
        row.iter()
            .enumerate()
            .fold((0_usize, f32::NEG_INFINITY), |best, (index, value)| {
                if *value > best.1 {
                    (index, *value)
                } else {
                    best
                }
            })
            .0 as u32
    };
    for expected in 0..2 {
        let taken = adapter.acquire_seat(&seat(0)).expect("acquire_seat");
        assert_eq!(taken.seat, expected);
    }
    let width = snapshot.shape.vocabulary as usize;
    let prompt: Vec<u32> = (0..512).map(|index| 1 + (index % 4_096) as u32).collect();
    let (mut rows_a, mut rows_b) = (vec![0.0_f32; width], vec![0.0_f32; width]);
    let prefill = Instant::now();
    for (first, last) in [(0_usize, false), (256, true)] {
        let chunk = &prompt[first..first + 256];
        let chunks = [
            PrefillChunkInput {
                slot: 0,
                decides: last,
                decode_row: false,
                first_position: first as u64,
                tokens: chunk,
                prompt_end: first as u64 + chunk.len() as u64,
            },
            PrefillChunkInput {
                slot: 1,
                decides: last,
                decode_row: false,
                first_position: first as u64,
                tokens: chunk,
                prompt_end: first as u64 + chunk.len() as u64,
            },
        ];
        let mut deciding: Vec<&mut [f32]> = if last {
            vec![rows_a.as_mut_slice(), rows_b.as_mut_slice()]
        } else {
            Vec::new()
        };
        adapter
            .prefill_rows(executable, &seat(0), &chunks, &mut deciding)
            .expect("prefill_rows");
    }
    let prefilled = prefill.elapsed();
    assert_eq!(
        rows_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        rows_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "two seats, one prompt: the same bits"
    );
    let mut token = argmax(&rows_a);
    // the first token is a near tie of this synthetic prompt between 28708 and 28709: the exact product picks 28708, the integer
    // product (Q8 activations, as llama.cpp's) 28709, so each mode keeps its own golden below; the two logits are printed so a
    // moved tie is told apart from a broken product
    {
        let mut ranked: Vec<(usize, f32)> = rows_a.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        println!(
            "dense-cpu bielik-7b first token: top {:?} {:?}, logit[28708]={} logit[28709]={}",
            ranked[0], ranked[1], rows_a[28708], rows_a[28709]
        );
    }
    {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let mut effective =
            vec![Role::request(role::WEIGHT_STORAGE, Role::PREFERRED, Role::NATIVE, [0; 4]); 9];
        let written = adapter
            .get_precision_plan(&seat(0), &mut effective)
            .expect("the effective plan");
        let activation = effective[..written as usize]
            .iter()
            .find(|entry| entry.role == role::DECODE_ACTIVATION)
            .expect("the decode activation role");
        assert_eq!(
            activation.encoding,
            if q8 {
                crate::precision::Q8_BLOCKS
            } else {
                crate::precision::F32_ROW_MAJOR
            },
            "the effective plan states the mode"
        );
    }
    let exact = {
        let backend = executor::backend();
        let load = backend.residents().models[&model_handle.0.raw];
        backend.residents().loads[&load]
            .dense
            .as_ref()
            .is_some_and(|program| program.compute == crate::encoder_int::Compute::Exact)
    };
    assert_eq!(
        token,
        if exact { 28708 } else { 28709 },
        "the frozen first token, exact={exact}"
    );
    let mut produced = vec![token];
    let decoding = Instant::now();
    for step in 0..5_u64 {
        let steps = [
            BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: 0,
                token,
                position: 512 + step,
            },
            BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: 1,
                token,
                position: 512 + step,
            },
        ];
        let mut presence = [0_u8; 2];
        {
            let mut rows: Vec<&mut [f32]> = vec![rows_a.as_mut_slice(), rows_b.as_mut_slice()];
            adapter
                .step_rows(executable, &seat(0), &steps, &mut rows, &mut presence)
                .expect("step_rows");
        }
        assert_eq!(presence, [1, 1]);
        assert_eq!(
            rows_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rows_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "step {step}: two seats, one sequence: the same bits"
        );
        token = argmax(&rows_a);
        produced.push(token);
    }
    let decoded = decoding.elapsed();
    // one seat alone: the same sequence continued on seat 0, five steps
    let alone = Instant::now();
    for step in 0..5_u64 {
        let steps = [BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: 0,
            token,
            position: 517 + step,
        }];
        let mut presence = [0_u8; 1];
        {
            let mut rows: Vec<&mut [f32]> = vec![rows_a.as_mut_slice()];
            adapter
                .step_rows(executable, &seat(0), &steps, &mut rows, &mut presence)
                .expect("step_rows");
        }
        token = argmax(&rows_a);
    }
    let alone = alone.elapsed();
    println!(
        "dense-cpu bielik-7b one seat: decode {:.0} ms a step = {:.1} tok/s; prefill of 2 x 512 tokens = {:.1} tok/s",
        alone.as_secs_f64() * 200.0,
        5.0 / alone.as_secs_f64(),
        1024.0 / prefilled.as_secs_f64(),
    );
    // the goldens of the frozen record's synthetic 512-token prompt: the first token and the five after it, one a mode (the
    // integer product is the default, owner decision of 2026-11-07). Its accumulation is integer-exact, so the integer sequence
    // is the same at every SIMD level (AVX2 and AVX-512 on a 7950X and NEON on the GB10 agree); the 2026-11-07 note's claim that
    // the integer mode answered the exact sequence was wrong (`evidence/TF-P02-104/cpu-dense-bielik-golden-per-mode-20261115.md`)
    assert_eq!(
        produced.iter().map(|t| *t as u64).collect::<Vec<_>>(),
        if exact {
            [28708, 294, 424, 28717, 296, 28721]
        } else {
            [28709, 28705, 28740, 28734, 28734, 28734]
        },
        "the frozen sequence, exact={exact}"
    );
    println!(
        "dense-cpu bielik-7b exact={exact} sequence {produced:?}; prefill of 2 x 512 tokens {:.2} s; five decode steps of 2 seats {:.0} ms each",
        prefilled.as_secs_f64(),
        decoded.as_secs_f64() * 200.0,
    );
    println!(
        "dense-cpu bielik-7b layers={} admit+produce={:.1}s upload={:.1}s weights_span={} constants_span={}",
        snapshot.shape.layers,
        admitted.as_secs_f64(),
        uploaded.as_secs_f64(),
        manifest.spans[0].length,
        manifest.spans[1].length,
    );

    adapter.unload_region(executable).expect("unloaded");
    adapter.free(device, input).expect("freed");
    adapter.free(device, output).expect("freed");
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("the workspace released");
    adapter
        .release_model(model_handle, &context)
        .expect("the model released");
    let after = executor::backend().resident_memory_observation();
    let retained = charge(std::mem::size_of::<crate::encoder_load::CpuResidentAck>() as u64);
    assert_eq!(after.0, baseline.0 + retained);
    assert_eq!(after.1, baseline.1);
    host::reset();
}
