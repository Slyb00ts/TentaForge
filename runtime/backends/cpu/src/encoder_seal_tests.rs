// =============================================================================
// File: encoder_seal_tests.rs
// Description: The CPU's real seals on real files through the plugin's model-load words: the text encoder's on Nemotron embed Q8_0 under the default plan and an exact activation plan (the begin's reservation, the seal's re-cut to the program's allocations, the ledger, the release), the constants span each text encoder and a Piper voice give back at their seal, and the working-set word beside each text encoder's metadata against what its seal reserves.
// Example: cargo test --release -p tenta-backend-cpu --lib encoder_seal_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Input.** `TENTA_NEMOTRON_EMBED` (default `<test models>/bench/llama-nemotron-embed-1b-v2-Q8_0.gguf`), and for the
//! constants tests `TENTA_NEMOTRON_RERANK`, `TENTA_JINA_V5_SMALL`, `TENTA_EMBEDDINGGEMMA2`, `TENTA_QWEN3_RERANKER` and
//! `TENTA_PIPER_VOICE` (a Piper `.onnx` with its `.onnx.json`). A missing file fails an ignored test by name: it checks
//! nothing without it. The working-set word's test is not ignored: it skips, by name, each file that is not here.

use crate::hybrid_load_tests::{model_path, no_source_authority, snapshot_repr};
use crate::matrix::CpuWorld;
use crate::{executor, host, hosting};
use tenta_device::plugin::hosting::{
    BackendAdapter, InProcessAdapter, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, ModelLoadContextRepr, PrecisionRoleRepr as Role,
    SourceOperationContext, SourceParentEndpoint, SynthesisInput, WorkspacePolicyRepr,
    precision_role as role,
};
use tenta_device::plugin::status::Status;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

/// **A fresh CPU backend over the in-process adapter**: its device opened, a source parent installed, and the load context
/// of one load on it.
fn opened() -> (InProcessAdapter, DeviceHandle, ModelLoadContextRepr) {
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
        endpoint_id: 94,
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
    (adapter, device, context)
}

/// **The real encoder seal re-cuts the begin's reservation to the program's allocations** (owner decision of 2026-11-16):
/// Nemotron embed 1B v2 `Q8_0` at 8,192 positions, two running requests, loaded through the words under the default plan
/// (integers) and under an exact activation plan; the begin held the larger of the two paths; the sealed workspace
/// reserves exactly what the program needs (`program_need`), which is the planning word's figure in the plan's mode
/// beside the caches; the ledger fell by exactly what the seal gave back (the surplus, the constants span and its coverage
/// map's share of the promise; the seal raised nothing); the release gives every byte back but the retired load's
/// acknowledgement.
///
/// **Mutation caught:** the seal keeping the begin's reservation, re-cutting to a figure other than the program's,
/// leaving the given-back bytes in the ledger, or keeping the constants span.
#[test]
#[ignore = "reads the 1.3 GB Nemotron embed file (TENTA_NEMOTRON_EMBED)"]
#[allow(clippy::too_many_lines)]
fn nemotron_embed_seals_at_its_programs_allocations() {
    let _lock = host::plugin_lock();
    let path = model_path(
        "TENTA_NEMOTRON_EMBED",
        "llama-nemotron-embed-1b-v2-Q8_0.gguf",
    );
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &path),
        "admitted: {:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let manifest = produced.manifest();
    for compute in [
        crate::encoder_int::Compute::Int,
        crate::encoder_int::Compute::Exact,
    ] {
        host::reset();
        let (mut adapter, device, context) = opened();
        let (seats, positions) = (2_u32, 8192_u64);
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
        if compute == crate::encoder_int::Compute::Exact {
            let plan = [Role::request(
                role::PROMPT_ACTIVATION,
                Role::PREFERRED,
                crate::precision::F32_ROW_MAJOR,
                [0; 4],
            )];
            let mut answer = plan;
            adapter
                .set_precision_plan(pair.load, &context, &plan, &mut answer)
                .expect("the exact plan is honoured");
        }
        let begun = {
            let backend = executor::backend();
            backend.residents().loads[&pair.load.0.raw].workspace_reserved
        };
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
        let before_seal = executor::backend().resident_memory_observation().0;
        let model_handle = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        {
            let backend = executor::backend();
            let load = backend.residents().models[&model_handle.0.raw];
            let row = &backend.residents().loads[&load];
            let program = row.program.as_ref().expect("an encoder program");
            assert_eq!(program.compute, compute);
            let page = crate::placement::page_bytes();
            let (_, need) =
                crate::encoder_load::program_need(program, row, page).expect("the program's need");
            let planned = crate::encoder_sizing::working(
                crate::placement::PoolMode::Seats,
                compute,
                &snapshot.shape,
                u64::from(seats),
                positions,
                256,
                page,
            )
            .expect("the planning word")
            .budgeted;
            let caches = 2 * crate::encoder_sizing::cache_charge(&snapshot.shape, positions, page)
                .expect("a cache");
            assert_eq!(
                row.workspace_reserved, need,
                "{compute:?}: the program's allocations"
            );
            assert_eq!(
                need,
                planned + caches,
                "{compute:?}: the planning word's figure"
            );
            assert!(begun >= need, "{compute:?}: the begin held the larger path");
            let vectors = page_charge(program.plan.vector_values.len() as u64 * 4, page);
            let (span, share) = crate::encoder_load::tests::assert_constants_held_once(
                row,
                vectors,
                "Nemotron embed",
            );
            assert_eq!(
                backend.resident_memory_observation().0,
                before_seal - (begun - need) - span - share,
                "{compute:?}: the ledger gave back exactly the surplus, the constants span and its coverage map's share"
            );
            println!(
                "tenta-cpu nemotron_seal compute={compute:?} begun={begun} need={need} given_back={}",
                begun - need
            );
        }
        adapter
            .release_workspace(pair.workspace, &context)
            .expect("the workspace released");
        adapter
            .release_model(model_handle, &context)
            .expect("the model released");
        let after = executor::backend().resident_memory_observation();
        let page = crate::placement::page_bytes();
        let retained = (std::mem::size_of::<crate::encoder_load::CpuResidentAck>() as u64)
            .div_ceil(page)
            * page;
        assert_eq!(
            after,
            (baseline.0 + retained, baseline.1),
            "{compute:?}: released"
        );
    }
    host::reset();
}

fn page_charge(bytes: u64, page: u64) -> u64 {
    bytes.div_ceil(page) * page
}

/// **Every text encoder's real seal holds its constants once** (the memory contract's C1.1 and C5,
/// `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The encoders, the tower and the voice hold their constants
/// once"): Nemotron embed and rerank (kind 4), Jina v5 small and the Qwen3 reranker (kind 3) and EmbeddingGemma 2 (kind 6),
/// each loaded through the words under its default plan, two running requests at its window (at most 8,192): the program's
/// vector arena is held at its length, and the seal gave the constants span and its coverage map back with the span's
/// charge and the map's share of the promise, the CPU's ledger falling by exactly them beside what the re-cut gave back.
///
/// **Mutation caught:** the encoder seal keeping its span, its charge not given back, or the vector arena held past its
/// length.
#[test]
#[ignore = "reads five encoder files (TENTA_NEMOTRON_EMBED, TENTA_NEMOTRON_RERANK, TENTA_JINA_V5_SMALL, TENTA_QWEN3_RERANKER, TENTA_EMBEDDINGGEMMA2)"]
fn every_text_encoders_seal_holds_its_constants_once() {
    let _lock = host::plugin_lock();
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a schema");
    for (variable, file) in [
        (
            "TENTA_NEMOTRON_EMBED",
            "llama-nemotron-embed-1b-v2-Q8_0.gguf",
        ),
        (
            "TENTA_NEMOTRON_RERANK",
            "llama-nemotron-rerank-1b-v2-Q8_0.gguf",
        ),
        ("TENTA_JINA_V5_SMALL", "jina-v5-small-retrieval-Q8_0.gguf"),
        ("TENTA_QWEN3_RERANKER", "Qwen3-Reranker-0.6B-Q8_0.gguf"),
        (
            "TENTA_EMBEDDINGGEMMA2",
            "embeddinggemma-2-Q8_0-canonical.gguf",
        ),
    ] {
        let path = model_path(variable, file);
        let mut original = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut original, &path),
            "{file} admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let manifest = produced.manifest();
        host::reset();
        let (mut adapter, device, context) = opened();
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 2,
            seats_reserved: 0,
            selected_context: snapshot.shape.context.min(8192),
            prefill_chunk_tokens: 256,
        };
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
        let (begun, prepared_before, before_seal) = {
            let backend = executor::backend();
            let row = &backend.residents().loads[&pair.load.0.raw];
            (
                row.workspace_reserved,
                row.prepared_charge,
                backend.resident_memory_observation(),
            )
        };
        let model_handle = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        {
            let backend = executor::backend();
            let load = backend.residents().models[&model_handle.0.raw];
            let row = &backend.residents().loads[&load];
            let program = row.program.as_ref().expect("an encoder program");
            let values = &program.plan.vector_values;
            assert_eq!(
                values.capacity(),
                values.len(),
                "{file}: the vector arena at its length"
            );
            let page = crate::placement::page_bytes();
            let vectors = page_charge(values.len() as u64 * 4, page);
            let (span, share) =
                crate::encoder_load::tests::assert_constants_held_once(row, vectors, file);
            let (_, need) =
                crate::encoder_load::program_need(program, row, page).expect("the program's need");
            assert_eq!(
                row.workspace_reserved, need,
                "{file}: the program's allocations"
            );
            // the re-cut's surplus past what it moved to the prepared tiles goes back (a shortfall is reserved), and so do the
            // span's charge and the coverage map's share
            let moved = row.prepared_charge - prepared_before;
            let after = backend.resident_memory_observation();
            assert_eq!(
                i128::from(after.0),
                i128::from(before_seal.0) + i128::from(need) + i128::from(moved)
                    - i128::from(begun)
                    - i128::from(span + share),
                "{file}: the ledger's reservation"
            );
            // the seal backs the scratches, the copied vectors and the prepared tiles, and gives the span's backing back
            assert_eq!(
                after.1,
                before_seal.1 + row.workspace_backed + vectors + row.prepared_charge - span,
                "{file}: the ledger's backing"
            );
            println!(
                "tenta-cpu constants_once file={file} span_charged={span} coverage_share={share} vectors={vectors} \
                 model_backed={} (was {}) model_reserved={} (was {}) prepared={} workspace_backed={} ledger={after:?}",
                row.model_backed,
                row.model_backed + span,
                row.model_reserved,
                row.model_reserved + span + share,
                row.prepared_charge,
                row.workspace_backed
            );
        }
        adapter
            .release_workspace(pair.workspace, &context)
            .expect("the workspace released");
        adapter
            .release_model(model_handle, &context)
            .expect("the model released");
    }
    host::reset();
}

/// **A real file, where it is here**: `variable`'s path, else `name` in the readiness directory; `None` (the test prints
/// that it skipped it) where no such file is.
fn present(variable: &str, name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os(variable).map_or_else(
        || std::path::PathBuf::from(tenta_test_models::path("bench")).join(name),
        std::path::PathBuf::from,
    );
    if path.is_file() {
        Some(path)
    } else {
        println!(
            "tenta-cpu SKIPPED {name}: no file at {} (or {variable})",
            path.display()
        );
        None
    }
}

/// **The working-set word beside a real text encoder's metadata answers what its real seal reserves, to the byte** (ABI 57
/// and 58; owner decision of 2026-11-16, a reservation is its allocations): Nemotron embed and rerank (kind 4), Jina v5
/// small and the Qwen3 reranker (kind 3) and EmbeddingGemma 2 (kind 6), each loaded through the words under one budget at
/// its window (at most 8,192) with `P` its two running requests' caches, under the one-budget plan (integers) and, for
/// EmbeddingGemma 2, under an exact activation plan too; the word, asked through the adapter beside the encoded manifest
/// and the metadata the manifest names (the plugin decodes both for pricing), answers the sealed workspace reservation
/// less the caches, all of it `pass_scratch`, and its `device_weight_bytes` the model charge the sealed load holds
/// (`model_reserved` less the prepared tiles). A file that is not here is skipped by name.
///
/// **Mutation caught:** a product, a layer kind or EmbeddingGemma 2's per-layer products priced other than the seal's
/// program holds them, the decoded-plane scratch cut by another rule, the plan's compute mode not read, or the constants
/// span left in the weights.
#[test]
#[ignore = "reads five encoder files (TENTA_NEMOTRON_EMBED, TENTA_NEMOTRON_RERANK, TENTA_JINA_V5_SMALL, TENTA_QWEN3_RERANKER, TENTA_EMBEDDINGGEMMA2)"]
fn every_text_encoders_working_set_word_is_what_its_seal_reserves() {
    let _lock = host::plugin_lock();
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a schema");
    let accounting = Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    );
    let exact = Role::request(
        role::PROMPT_ACTIVATION,
        Role::PREFERRED,
        crate::precision::F32_ROW_MAJOR,
        [0; 4],
    );
    for (variable, file, exact_too) in [
        (
            "TENTA_NEMOTRON_EMBED",
            "llama-nemotron-embed-1b-v2-Q8_0.gguf",
            false,
        ),
        (
            "TENTA_NEMOTRON_RERANK",
            "llama-nemotron-rerank-1b-v2-Q8_0.gguf",
            false,
        ),
        (
            "TENTA_JINA_V5_SMALL",
            "jina-v5-small-retrieval-Q8_0.gguf",
            false,
        ),
        (
            "TENTA_QWEN3_RERANKER",
            "Qwen3-Reranker-0.6B-Q8_0.gguf",
            false,
        ),
        (
            "TENTA_EMBEDDINGGEMMA2",
            "embeddinggemma-2-Q8_0-canonical.gguf",
            true,
        ),
    ] {
        let Some(path) = present(variable, file) else {
            continue;
        };
        let mut original = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut original, &path),
            "{file} admitted: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let encoded = produced.manifest().encode().expect("encoded");
        let address = ContentHashRepr::of(produced.content_address()).expect("an address");
        let metadata = (
            produced.metadata(),
            ContentHashRepr::of(&produced.metadata_address().expect("the metadata's address"))
                .expect("a hash"),
        );
        let page = crate::placement::page_bytes();
        let positions = snapshot.shape.context.min(8192);
        let caches = 2 * crate::encoder_sizing::cache_charge(&snapshot.shape, positions, page)
            .expect("a cache");
        let plans: Vec<Vec<Role>> = if exact_too {
            vec![vec![accounting], vec![exact, accounting]]
        } else {
            vec![vec![accounting]]
        };
        for plan in plans {
            host::reset();
            let (mut adapter, device, context) = opened();
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
                pool_reserved: 0,
                pool_value: caches,
                weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats: 4,
                seats_reserved: 0,
                selected_context: positions,
                prefill_chunk_tokens: 256,
            };
            let priced = adapter
                .plan_working_set(
                    device,
                    &snapshot.shape,
                    Some((&encoded, address)),
                    Some(metadata),
                    u64::from(policy.seats),
                    positions,
                    &plan,
                )
                .expect("the word's answer");
            let mut reply = None;
            let pair = adapter
                .begin_model_load(
                    device, &context, &encoded, address, &snapshot, &policy, &mut reply,
                )
                .expect("begun");
            let mut answer = plan.clone();
            adapter
                .set_precision_plan(pair.load, &context, &plan, &mut answer)
                .expect("the plan is honoured");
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
            let model_handle = adapter
                .seal_model(pair.load, pair.workspace, &context)
                .expect("sealed");
            {
                let backend = executor::backend();
                let load = backend.residents().models[&model_handle.0.raw];
                let row = &backend.residents().loads[&load];
                assert_eq!(row.positions as u64, positions, "{file}: the window whole");
                let held = row.workspace_reserved - caches;
                assert_eq!(
                    (priced.bytes, priced.budgeted, priced.pass_scratch_bytes),
                    (held, held, held),
                    "{file} {plan:?}: the seal's reservation less the caches"
                );
                assert_eq!(
                    priced.device_weight_bytes,
                    row.model_reserved - row.prepared_charge,
                    "{file}: the model charge the sealed load holds"
                );
                let from_shape = crate::encoder_sizing::working(
                    crate::placement::PoolMode::OneBudget,
                    row.program.as_ref().expect("a program").compute,
                    &snapshot.shape,
                    u64::from(policy.seats),
                    positions,
                    256,
                    page,
                )
                .map(|answer| answer.budgeted);
                println!(
                    "tenta-cpu working_set_word file={file} compute={:?} priced={} from_shape={from_shape:?} \
                     device_weight_bytes={} weight_arena={}",
                    row.program.as_ref().expect("a program").compute,
                    priced.budgeted,
                    priced.device_weight_bytes,
                    produced.weight_arena_bytes()
                );
            }
            adapter
                .release_workspace(pair.workspace, &context)
                .expect("the workspace released");
            adapter
                .release_model(model_handle, &context)
                .expect("the model released");
        }
    }
    host::reset();
}

/// **A Piper voice's real seal holds its constants once** (the memory contract's C1.1 and C5,
/// `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The encoders, the tower and the voice hold their constants
/// once"): the voice (`TENTA_PIPER_VOICE`, every tensor in the constants span) loaded through the words; the seal rebuilt
/// its tensors and gave the span and its coverage map back with the span's charge and the map's share of the promise, the
/// CPU's ledger falling by exactly them; the sealed voice speaks (`synthesize`, 120 ids, zero noise and the voice's own
/// noise at seed 7) and its samples are printed as the SHA-256 of their `f32` little-endian bytes, the same before and after
/// the change.
///
/// The voice's charge for its rebuilt tensors (`copied_bytes`, what its weights hold) is the constants' tensor bytes:
/// each tensor held once, no convolution's weight or bias beside its copy in the plain tensors ("The voice holds its
/// convolutions once").
///
/// **Mutation caught:** the voice's seal keeping its span, its charge not given back, the rebuilt tensors not charged, or
/// a convolution's weight or bias held twice.
#[test]
#[ignore = "reads a Piper voice (TENTA_PIPER_VOICE)"]
fn a_piper_voices_seal_holds_its_constants_once() {
    use sha2::Digest;
    let _lock = host::plugin_lock();
    let path = model_path("TENTA_PIPER_VOICE", "en_US-ljspeech-medium.onnx");
    let artifact =
        tenta_serving::piper_artifact::voice_artifact_from_path(&path).expect("the artifact");
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    host::reset();
    let (mut adapter, device, context) = opened();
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
        selected_context: artifact.metadata.shape.context as u64,
        prefill_chunk_tokens: 64,
    };
    let address = ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
        .expect("a hash");
    let mut reply = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &artifact.manifest.encode().expect("encoded"),
            address,
            &snapshot,
            &policy,
            &mut reply,
        )
        .expect("begun");
    artifact
        .for_each_chunk(|component, offset, bytes, hash| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the artifact's chunks");
    let before_seal = executor::backend().resident_memory_observation();
    let model = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    let info = adapter.get_voice(model, &context).expect("the voice");
    let ids: Vec<u32> = (0..120).map(|i| 3 + (i * 7) % 90).collect();
    let mut samples =
        vec![0.0_f32; ids.len() * info.max_frames_per_id as usize * info.hop as usize];
    for (label, noise_scale, noise_w) in [("zero-noise", 0.0, 0.0), ("voice-noise", 0.667, 0.8)] {
        let request = SynthesisInput {
            ids: &ids,
            noise_scale,
            length_scale: 1.0,
            noise_w,
            seed: 7,
        };
        let written = adapter
            .synthesize(model, &context, &request, &mut samples)
            .expect("spoken") as usize;
        assert!(written > 0);
        let bytes: Vec<u8> = samples[..written]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        println!(
            "tenta-cpu piper samples={label} count={written} sha256={}",
            sha2::Sha256::digest(&bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        );
    }
    {
        let backend = executor::backend();
        let load = backend.residents().models[&model.0.raw];
        let row = &backend.residents().loads[&load];
        let page = crate::placement::page_bytes();
        let voice = row.voice.as_ref().expect("a voice");
        let tensor_bytes: u64 = artifact
            .metadata
            .sources
            .iter()
            .map(|source| source.destination_length)
            .sum();
        println!(
            "tenta-cpu piper copied_bytes={} tensor_bytes={tensor_bytes}",
            voice.copied_bytes
        );
        assert_eq!(
            voice.copied_bytes, tensor_bytes,
            "the voice holds each tensor once (its convolutions' weights and biases not beside them), and is charged what it holds"
        );
        let copied = page_charge(voice.copied_bytes, page);
        assert!(
            copied > 0,
            "the voice's tensors are rebuilt out of the span"
        );
        let (span, share) =
            crate::encoder_load::tests::assert_constants_held_once(row, copied, "Piper voice");
        let after = backend.resident_memory_observation();
        assert_eq!(
            after,
            (
                before_seal.0 - span - share,
                before_seal.1 + row.workspace_backed + copied - span
            ),
            "the ledger falls by the span and the map's share, and backs the working set and the rebuilt tensors"
        );
        println!(
            "tenta-cpu constants_once file=piper span_charged={span} coverage_share={share} copied={copied} \
             model_backed={} (was {}) model_reserved={} (was {}) workspace_backed={} ledger={after:?}",
            row.model_backed,
            row.model_backed + span,
            row.model_reserved,
            row.model_reserved + span + share,
            row.workspace_backed
        );
    }
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("the workspace released");
    adapter
        .release_model(model, &context)
        .expect("the model released");
    host::reset();
}
