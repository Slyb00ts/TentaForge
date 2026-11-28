// =============================================================================
// File: release_golden_tests.rs
// Description: The bit pin of a released-format model the backend's own GGUF loader cannot read: the Qwen 3.8 27B
//              NVFP4 + FP8 release, admitted and produced by the host's producer, uploaded and sealed through the
//              in-process adapter as the host loads it, then stepped by the bodies of the words serving uses. Its
//              rows alone against the same rows beside others, and against the golden digests of the card's
//              architecture. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia release_golden_tests -- --ignored --nocapture
// =============================================================================

use crate::driver::Driver;
use crate::plugin::model_load::shape_repr;
use crate::plugin::serving::PrefillChunkIn;
use crate::plugin::{executor, hosting};
use std::path::PathBuf;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceModelBeginReply, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    BatchedStepRepr, ContentHashRepr, ModelLoadContextRepr, ModelSnapshotRepr,
    PrecisionRoleRepr as Role, ProfileRefRepr, SeatContextRepr, SecurityEnvelope,
    SourceOperationContext, SourceParentEndpoint, SourceParentReply, SourceParentRequest,
    WorkspacePolicyRepr, precision_role as role,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
/// The served window, the id bound and the prompt pass of the workspace.
const POSITIONS: u64 = 4_096;
const SEATS: u64 = 8;
const CHUNK: u64 = 256;
/// The one byte budget: far more than the request's few blocks.
const P: u64 = 2 << 30;
/// The prompt of the fixed request, and the decode steps after it.
const PROMPT: usize = 130;
const STEPS: usize = 6;

/// The source parent's endpoint: this backend never calls it; the ABI requires a callable one.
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

/// The admitted snapshot as `begin_model_load` takes it.
fn snapshot_of(model: &AdmittedModel) -> ModelSnapshotRepr {
    let snapshot = model.snapshot().expect("the snapshot");
    let hash = |hash| ContentHashRepr::of(hash).expect("a hash");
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
        .expect("the profile"),
        shape_hash: hash(snapshot.shape_hash()),
        shape: shape_repr(snapshot.shape()),
        pinned_model_hash: hash(snapshot.model_pin()),
        pinned_processors_hash: hash(snapshot.processors_pin()),
        pinned_configuration_hash: hash(snapshot.configuration_pin()),
        snapshot_hash: hash(snapshot.hash()),
    }
}

/// `count` token ids of the fixed request, a function of `seed` alone.
fn tokens(seed: u64, count: usize, vocabulary: u64) -> Vec<u32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (1_000 + (state >> 33) % (vocabulary - 2_000)) as u32
        })
        .collect()
}

/// The digest of a logits row (FNV-1a over its bits); a row that is not finite is refused, so a golden of rows
/// derived from a `NaN` cannot be frozen.
fn fingerprint(row: &[f32], what: &str) -> u64 {
    assert!(
        row.iter().all(|value| value.is_finite()),
        "{what}: the row is not finite"
    );
    row.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
        value
            .to_bits()
            .to_le_bytes()
            .iter()
            .fold(hash, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
    })
}

/// The name the golden files give an architecture.
fn architecture((major, minor): (u32, u32)) -> String {
    if (major, minor) == (12, 1) {
        "sm121a".to_owned()
    } else {
        format!("sm{major}{minor}")
    }
}

/// **The Qwen 3.8 27B NVFP4 + FP8 release answers the same rows alone and beside others, and the rows its golden
/// pins** (`Qwen3827BNvfp4`: NVFP4 feed-forwards in layers 0-55, E4M3 attention, mixer projections and the last
/// eight feed-forwards with a scale a row, BF16 `in_proj_a`/`in_proj_b` and embedding; the layer mix no other golden
/// covers, and a file only the host's producer makes readable).
///
/// The file is admitted and its manifest produced as the host does, uploaded through group 13 and sealed under one
/// byte budget through the in-process adapter; the request is then run by the bodies of the words serving uses
/// (`prefill_rows`, `step_rows`'s `decode_rows`) on seats acquired and reserved as the host's are, the executable's
/// binding apart. The fixed request: a prompt of 130 tokens in one deciding chunk, then six decode steps of given
/// tokens. Seat 0 runs it ALONE. Seats 1 and 2 then run together, in one prefill call and one decode call a step:
/// seat 1 the same request, seat 2 another. **Seat 1's seven rows equal seat 0's bit for bit** (a row's bits are the
/// same alone and in a batch, on this layer mix), and seat 0's and seat 2's digests equal the golden of the card's
/// architecture (`evidence/TF-P02-104/release-digests-nvfp4-fp8-sm<major><minor>.txt`).
///
/// `TENTA_QWEN_NVFP4` names the file (the converter's output for the `qwen38-27b-nvfp4` profile; the frozen
/// identity's pins are `tenta-serving`'s, and the admission refuses any other bytes); `TENTA_WRITE_DIGESTS=1` writes
/// the golden instead of reading it. A machine without the file, or an architecture without a golden, is a named
/// skip.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen 3.8 27B NVFP4 + FP8 file (22 GB)"]
fn the_nvfp4_fp8_release_answers_its_golden_rows_alone_and_in_a_batch() {
    let path = std::env::var_os("TENTA_QWEN_NVFP4").map_or_else(
        || PathBuf::from(tenta_test_models::path("spark/nvfp4-fp8.gguf")),
        PathBuf::from,
    );
    if !path.exists() {
        skipped!("{} is not here", path.display());
        return;
    }
    let capability = Driver::load()
        .expect("the driver")
        .compute_capability(0)
        .expect("the compute capability of card 0");
    let golden = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-104/release-digests-nvfp4-fp8-{}.txt",
        architecture(capability)
    ));
    let writing = std::env::var_os("TENTA_WRITE_DIGESTS").is_some();
    if !writing && !golden.exists() {
        skipped!(
            "no golden digests of the NVFP4 + FP8 release for this architecture ({}); write them with \
             TENTA_WRITE_DIGESTS=1",
            golden.display()
        );
        return;
    }

    let _lock = executor::plugin_lock();
    executor::reset();
    let mut admission = ModelAdmissionBody::prepare();
    assert!(AdmittedModel::admit(&mut admission, &path), "admitted");
    let model = admission.model().expect("the admitted model");
    let schema = ManifestProducer::decoder_binding_schema().expect("the binding schema");
    let produced = ManifestProducer::produce(model, &schema).expect("the manifest");
    let snapshot = snapshot_of(model);
    let vocabulary = snapshot.shape.vocabulary as usize;

    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(adapter.generation()).expect("small"),
            security: SECURITY,
        })
        .expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
    let plan = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let manifest_bytes = produced.manifest().encode().expect("encoded");
    let artifact_hash = ContentHashRepr::of(produced.content_address()).expect("a hash");

    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(source_parent),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source_context(1)
    };
    let mut install_reply: Option<SourceParentInstallReply> = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut install_reply)
        .expect("installed");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: source_context(4),
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
        pool_reserved: 0,
        pool_value: P,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: SEATS as u32,
        seats_reserved: 0,
        selected_context: POSITIONS,
        prefill_chunk_tokens: CHUNK,
    };
    let mut reply: Option<SourceModelBeginReply> = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &manifest_bytes,
            artifact_hash,
            &snapshot,
            &policy,
            &mut reply,
        )
        .expect("begun");
    let mut answer = vec![Role::UNWRITTEN; plan.len()];
    adapter
        .set_precision_plan(pair.load, &context, &plan, &mut answer)
        .expect("the plan");
    produced
        .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the upload");
    let sealed = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: sealed,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };

    // the bodies of the words, on the sealed model
    let served = {
        let mut state = crate::plugin::models::models();
        let dev = state.device_of_model(seat.model).expect("the device");
        state
            .served(&dev, &seat, GroupFunction::PrefillRows)
            .expect("the served model")
    };
    let window = (PROMPT + STEPS) as u64;
    let request = tokens(31_337, PROMPT + STEPS, vocabulary as u64);
    let other = tokens(4_242, PROMPT + STEPS, vocabulary as u64);
    let chunk = |slot: u32, text: &[u32]| PrefillChunkIn {
        slot,
        decides: true,
        decode_row: false,
        first: 0,
        tokens: text[..PROMPT].to_vec(),
        prompt_end: PROMPT as u64,
    };
    let step = |slot: u32, text: &[u32], at: usize| BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token: text[at],
        position: at as u64,
    };
    // runs the request of each `(slot, text)` together and answers each seat's rows: the prompt's, then a step's
    let run = |seats: &[(u32, &[u32])]| -> Vec<Vec<Vec<f32>>> {
        served
            .with(|model| {
                for _ in seats {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, window)?;
                }
                let mut rows = vec![vec![vec![0.0_f32; vocabulary]; 1 + STEPS]; seats.len()];
                let chunks: Vec<PrefillChunkIn> = seats
                    .iter()
                    .map(|(slot, text)| chunk(*slot, text))
                    .collect();
                {
                    let mut into: Vec<&mut [f32]> =
                        rows.iter_mut().map(|seat| seat[0].as_mut_slice()).collect();
                    model.prefill_rows(&chunks, &mut into)?;
                }
                for at in 0..STEPS {
                    let steps: Vec<BatchedStepRepr> = seats
                        .iter()
                        .map(|(slot, text)| step(*slot, text, PROMPT + at))
                        .collect();
                    let mut presence = vec![0_u8; steps.len()];
                    let mut into: Vec<&mut [f32]> = rows
                        .iter_mut()
                        .map(|seat| seat[1 + at].as_mut_slice())
                        .collect();
                    model.decode_rows(&steps, &mut presence, &mut into)?;
                    assert!(presence.iter().all(|mark| *mark == 1), "every row answered");
                }
                Ok(rows)
            })
            .expect("the request runs")
    };
    let alone = run(&[(0, &request)]);
    let together = run(&[(1, &request), (2, &other)]);
    drop(served);

    // a row's bits are the same alone and beside another seat's
    for (row, (solo, batched)) in alone[0].iter().zip(&together[0]).enumerate() {
        let differing = solo
            .iter()
            .zip(batched)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "row {row} of the request differs beside another seat in {differing} of {vocabulary} values"
        );
    }
    let mut lines = Vec::new();
    for (label, rows) in [("request", &alone[0]), ("other", &together[1])] {
        for (row, logits) in rows.iter().enumerate() {
            let what = if row == 0 {
                format!("prompt {PROMPT}")
            } else {
                format!("decode {}", PROMPT + row - 1)
            };
            lines.push(format!(
                "nvfp4-fp8 {label} {what} {:016x}",
                fingerprint(logits, &format!("{label} {what}"))
            ));
        }
    }
    let distinct: std::collections::HashSet<&str> = lines
        .iter()
        .filter_map(|line| line.rsplit(' ').next())
        .collect();
    assert_eq!(distinct.len(), lines.len(), "two rows give the same digest");
    let text = lines.join("\n") + "\n";
    eprintln!("{text}");

    adapter
        .release_workspace(seat.workspace, &context)
        .expect("the workspace released");
    adapter
        .release_model(seat.model, &context)
        .expect("the model released");
    adapter.close_device(device).expect("the device closes");
    adapter.destroy(backend).expect("the backend goes");
    executor::reset();

    if writing {
        std::fs::write(&golden, text).expect("the golden written");
    } else {
        let frozen = std::fs::read_to_string(&golden).expect("the golden");
        assert_eq!(
            text,
            frozen,
            "the release's digests differ from {}",
            golden.display()
        );
    }
}
