// =============================================================================
// File: plugin-greedy-rows-check.rs
// Description: ABI 32/33 group 33 (ADR-0063) against this backend's own tables on the card, for real models, in this
//              process and through a worker process: the greedy words on a seat naming no workspace are refused and
//              fence nothing (conformance checks 39 and 40's rule), and on two seats holding the same prompt every
//              pick `prefill_greedy`, `step_greedy` and `verify_greedy` answer is `GreedyPickRepr::of_row` of the
//              row `prefill_rows`, `step_rows` and `verify_rows` answer the twin, and the twins stay equal.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example plugin-greedy-rows-check -- \
//              <test models>/bench/bielik-7b-Q4_K_M.gguf <test models>/bench/qwen38-27b-Q4_K_M.gguf
// =============================================================================

//! **Both hosting modes are real** (as `plugin-speculative-verify-conformance`): in-process is
//! `hosting::in_process_adapter`; the worker is this binary re-executed, connecting back over TCP and serving the
//! bridge (opcodes 104 to 106) through the same adapter. Bielik is the dense engine, whose picks are its rows'
//! scans on the host; Qwen 3.8 is the mixed engine, whose picks are made on the card. One line per model and
//! hosting mode; the process exits non-zero unless every line is `held`.

use std::env;
use std::error::Error;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_amd::plugin::{hosting, tables};
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::bridge::BridgeClient;
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ArtifactRepr, BatchedStepRepr, CommitVerifiedRepr, ContentHashRepr, DeviceStageRepr,
    ExecutionBufferRepr, GreedyPickRepr, ModelHandle, ModelLoadContextRepr, ModelShapeRepr,
    ModelSnapshotRepr, PrefillChunkInput, ProfileRefRepr, SeatContextRepr, SecurityEnvelope,
    SliceRepr, SourceOperationContext, SourceParentEndpoint, SourceParentReply,
    SourceParentRequest, TensorRankRepr, VerifyRunInput, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::AdmittedModelSnapshot;
use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, ProducedManifest};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The other card's `gpu_id`, when the model is spanned across two cards (ABI 21 group 23).
const SPAN_PEER: &str = "TF_SPAN_PEER";
/// `tensor` runs the two cards as a tensor-parallel pair (ABI 23 group 25); anything else, or
/// nothing, splits the layers between them.
const SPAN_ROAD: &str = "TF_SPAN_ROAD";
/// Set on the re-executed child only: the port it connects back to.
const WORKER_PORT: &str = "TF_GREEDY_WORKER_PORT";
/// The trusted generation the parent's registry assigned the worker.
const WORKER_GENERATION: &str = "TF_GREEDY_WORKER_GENERATION";
/// The source endpoint both modes install and the worker's fixture registration names.
const ENDPOINT: u64 = 91;
const ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
const DEFAULT_MODELS: [&str; 2] = [
    "bench/bielik-7b-Q4_K_M.gguf",
    "bench/qwen38-27b-Q4_K_M.gguf",
];

/// The source parent the plugin is installed with. The model group never calls it for these loads;
/// were it called, it is not an authority.
extern "C" fn not_a_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn installation(generation: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: ENDPOINT,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: generation,
        operation_nonce: 0,
    }
}

fn snapshot_repr(snapshot: &AdmittedModelSnapshot) -> Result<ModelSnapshotRepr> {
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

/// Seals `produced` on the card through `adapter`, binds an executable to it and two seats, asks
/// the greedy rules, and gives every handle back. Answers whether every rule held.
fn check(
    adapter: &mut dyn WorkerTransport,
    production: &OriginalModelProduction,
    physical: u64,
) -> Result<bool> {
    let model = production.model().ok_or("the admitted model is absent")?;
    let produced: &ProducedManifest = production
        .produced()
        .ok_or("the produced manifest is absent")?;
    let admitted = model.snapshot()?;
    let snapshot = snapshot_repr(&admitted)?;
    let width = usize::try_from(snapshot.shape.vocabulary)?;
    let generation = adapter.generation();
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(generation)?,
            security: ENVELOPE,
        })
        .map_err(|refusal| format!("create: {refusal:?}"))?;
    let device = adapter
        .open_device(backend, physical, ENVELOPE)
        .map_err(|refusal| format!("open_device: {refusal:?}"))?;
    let predicates = adapter
        .capabilities(device)
        .map_err(|refusal| format!("capabilities: {refusal:?}"))?
        .predicate_bits();
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(not_a_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation(generation), &mut installed)
        .map_err(|refusal| format!("install_source_parent: {refusal:?}"))?;
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: ENVELOPE,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation(generation)
        },
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        // emulated ranks share one card and take a declared pool (ADR-0049 slice S24-E): the
        // whole of two seats of 512 positions
        pool_kind: if env::var_os("TF_TP_EMULATE").is_some() {
            WorkspacePolicyRepr::POOL_WHOLE
        } else {
            WorkspacePolicyRepr::POOL_FIT_DEVICE
        },
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: 512,
        prefill_chunk_tokens: tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
    };
    let mut begun = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &produced.manifest().encode()?,
            ContentHashRepr::of(produced.content_address())?,
            &snapshot,
            &policy,
            &mut begun,
        )
        .map_err(|refusal| format!("begin_model_load: {refusal:?}"))?;
    let peer = match env::var(SPAN_PEER) {
        Ok(value) => {
            let physical: u64 = value.parse()?;
            let peer = adapter
                .open_device(backend, physical, ENVELOPE)
                .map_err(|refusal| format!("open_device (peer): {refusal:?}"))?;
            let layers = u32::try_from(snapshot.shape.layers)?;
            if env::var(SPAN_ROAD).as_deref() == Ok("tensor") {
                adapter
                    .span_tensor(
                        pair.load,
                        &context,
                        &[TensorRankRepr::new(device), TensorRankRepr::new(peer)],
                    )
                    .map_err(|refusal| format!("span_tensor: {refusal:?}"))?;
            } else {
                adapter
                    .span_model(
                        pair.load,
                        &context,
                        &[
                            DeviceStageRepr::new(device, layers / 2),
                            DeviceStageRepr::new(peer, layers),
                        ],
                    )
                    .map_err(|refusal| format!("span_model: {refusal:?}"))?;
            }
            Some(peer)
        }
        Err(_) => None,
    };
    produced.upload::<Box<dyn Error>>(model, |chunk| {
        adapter
            .write_model_chunk(
                pair.load,
                &context,
                chunk.component,
                chunk.offset,
                chunk.bytes,
                ContentHashRepr::of(&chunk.hash)?,
            )
            .map_err(|refusal| format!("write_model_chunk: {refusal:?}").into())
    })?;
    let resident = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .map_err(|refusal| format!("seal_model: {refusal:?}"))?;
    let executable = adapter
        .compile_region(device, &ArtifactRepr::NULL)
        .map_err(|refusal| format!("compile_region: {refusal:?}"))?;
    let input_bytes = 64 * 1024_u64;
    let output_bytes = (width * 4) as u64;
    let input = adapter
        .alloc(device, input_bytes)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let output = adapter
        .alloc(device, output_bytes)
        .map_err(|refusal| format!("alloc: {refusal:?}"))?;
    let buffers = [
        ExecutionBufferRepr {
            allocation: input,
            offset: 0,
            length: input_bytes,
            slot: 0,
            access: ExecutionBufferRepr::ACCESS_READ,
        },
        ExecutionBufferRepr {
            allocation: output,
            offset: 0,
            length: output_bytes,
            slot: 1,
            access: ExecutionBufferRepr::ACCESS_WRITE,
        },
    ];
    adapter
        .bind(
            executable,
            &BindInfoRepr {
                struct_size: std::mem::size_of::<BindInfoRepr>(),
                constraint_profile: ProfileRefRepr::new(
                    "decoder",
                    1,
                    ContentHashRepr::ZERO,
                    ContentHashRepr::ZERO,
                )?,
                carries_exact_requirement: 0,
                security: ENVELOPE,
                allocations: SliceRepr::empty(),
            },
            &buffers,
        )
        .map_err(|refusal| format!("bind: {refusal:?}"))?;
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: ENVELOPE,
        device_incarnation: device.generation(),
        model: resident,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat)
        .map_err(|refusal| format!("bind_model: {refusal:?}"))?;

    let declared = predicates & (1 << 34) != 0 && predicates & (1 << 35) != 0;
    let outcome = declared && greedy_rules(adapter, executable, &seat, width)?;
    println!("greedy outcome before release: declared={declared} held={outcome}");

    adapter
        .release_workspace(pair.workspace, &context)
        .map_err(|refusal| format!("release_workspace: {refusal:?}"))?;
    adapter
        .release_model(resident, &context)
        .map_err(|refusal| format!("release_model: {refusal:?}"))?;
    adapter
        .unload_region(executable)
        .map_err(|refusal| format!("unload_region: {refusal:?}"))?;
    adapter
        .free(device, input)
        .map_err(|refusal| format!("free: {refusal:?}"))?;
    adapter
        .free(device, output)
        .map_err(|refusal| format!("free: {refusal:?}"))?;
    if let Some(peer) = peer {
        adapter
            .close_device(peer)
            .map_err(|refusal| format!("close_device (peer): {refusal:?}"))?;
    }
    adapter
        .close_device(device)
        .map_err(|refusal| format!("close_device: {refusal:?}"))?;
    adapter
        .destroy(backend)
        .map_err(|refusal| format!("destroy: {refusal:?}"))?;
    Ok(outcome)
}

fn step(slot: u32, token: u32, position: u64) -> BatchedStepRepr {
    BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    }
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// **The greedy rules on a sealed model**: the three words refused on a seat naming no workspace,
/// nothing fenced; then seat 0 answering the ordinary words and seat 1 the greedy ones over the same
/// tokens, every record `of_row` of seat 0's row, through a prompt, twelve rounds of steps and
/// verify passes, and each verify's commit on both.
fn greedy_rules(
    adapter: &mut dyn WorkerTransport,
    executable: tenta_device::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    width: usize,
) -> Result<bool> {
    let empty = SeatContextRepr {
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        ..*seat
    };
    let mut record = [GreedyPickRepr::default(); 2];
    let refused = [
        adapter
            .step_greedy(
                executable,
                &empty,
                &[step(0, 1, 0)],
                &[1],
                &mut [],
                &mut record[..1],
                &mut [0],
            )
            .is_err(),
        adapter
            .prefill_greedy(
                executable,
                &empty,
                &[PrefillChunkInput {
                    slot: 0,
                    decides: true,
                    decode_row: false,
                    first_position: 0,
                    tokens: &[1, 2],
                    prompt_end: 2,
                }],
                &[1],
                &mut [],
                &mut record[..1],
            )
            .is_err(),
        adapter
            .verify_greedy(
                executable,
                &empty,
                &[VerifyRunInput {
                    slot: 0,
                    first_position: 1,
                    tokens: &[1, 2],
                }],
                &[1],
                &mut [],
                &mut record,
            )
            .is_err(),
    ];
    if refused.contains(&false) || adapter.terminally_fenced() {
        println!(
            "greedy refusals={refused:?} fenced={}",
            adapter.terminally_fenced()
        );
        return Ok(false);
    }
    let twins = [
        SeatContextRepr { slot: 0, ..*seat },
        SeatContextRepr { slot: 1, ..*seat },
    ];
    for twin in &twins {
        adapter
            .reserve_seat(twin, 256)
            .map_err(|refusal| format!("reserve_seat: {refusal:?}"))?;
    }
    let prompt: Vec<u32> = (0..48_u32)
        .map(|index| 100 + (index * 37) % 4_000)
        .collect();
    let mut row = vec![0.0_f32; width];
    adapter
        .prefill_rows(
            executable,
            seat,
            &[PrefillChunkInput {
                slot: 0,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompt,
                prompt_end: prompt.len() as u64,
            }],
            &mut [row.as_mut_slice()],
        )
        .map_err(|refusal| format!("prefill_rows: {refusal:?}"))?;
    let mut pick = [GreedyPickRepr::default()];
    adapter
        .prefill_greedy(
            executable,
            seat,
            &[PrefillChunkInput {
                slot: 1,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompt,
                prompt_end: prompt.len() as u64,
            }],
            &[1],
            &mut [],
            &mut pick,
        )
        .map_err(|refusal| format!("prefill_greedy: {refusal:?}"))?;
    if pick[0] != GreedyPickRepr::of_row(&row) {
        println!(
            "greedy prefill record {:?} is not {:?}",
            pick[0],
            GreedyPickRepr::of_row(&row)
        );
        return Ok(false);
    }
    let mut next = pick[0]
        .chosen()
        .ok_or("a row holds no number above negative infinity, so it selects no token")?;
    let mut at = prompt.len() as u64;
    let mut held = 1_usize;
    for round in 0..12_u32 {
        if round % 2 == 0 {
            let mut reference = vec![0.0_f32; width];
            adapter
                .step_rows(
                    executable,
                    seat,
                    &[step(0, next, at)],
                    &mut [reference.as_mut_slice()],
                    &mut [0],
                )
                .map_err(|refusal| format!("step_rows: {refusal:?}"))?;
            // a flag of `0` every fourth round: the row itself, bit for bit
            let flag = u8::from(round % 4 != 2);
            let mut answer = vec![0.0_f32; width];
            let mut pick = [GreedyPickRepr::default()];
            let mut marks = [0_u8];
            {
                let mut rows: Vec<&mut [f32]> = if flag == 0 {
                    vec![answer.as_mut_slice()]
                } else {
                    Vec::new()
                };
                let records = if flag == 1 {
                    &mut pick[..]
                } else {
                    &mut pick[..0]
                };
                adapter
                    .step_greedy(
                        executable,
                        seat,
                        &[step(1, next, at)],
                        &[flag],
                        &mut rows,
                        records,
                        &mut marks,
                    )
                    .map_err(|refusal| format!("step_greedy: {refusal:?}"))?;
            }
            let agrees = if flag == 1 {
                pick[0] == GreedyPickRepr::of_row(&reference)
            } else {
                bits(&answer) == bits(&reference)
            };
            if !agrees || marks[0] != 1 {
                println!("greedy round {round}: the step's answer differs (flag {flag})");
                return Ok(false);
            }
            next = GreedyPickRepr::of_row(&reference)
                .chosen()
                .ok_or("a row holds no number above negative infinity, so it selects no token")?;
            at += 1;
        } else {
            let tokens: Vec<u32> = std::iter::once(next)
                .chain((0..round % 5).map(|index| 200 + index * 13))
                .collect();
            let mut reference = vec![vec![0.0_f32; width]; tokens.len()];
            {
                let mut views: Vec<&mut [f32]> =
                    reference.iter_mut().map(Vec::as_mut_slice).collect();
                adapter
                    .verify_rows(
                        executable,
                        seat,
                        &[VerifyRunInput {
                            slot: 0,
                            first_position: at,
                            tokens: &tokens,
                        }],
                        &mut views,
                    )
                    .map_err(|refusal| format!("verify_rows: {refusal:?}"))?;
            }
            let mut picks = vec![GreedyPickRepr::default(); tokens.len()];
            let answered = adapter
                .verify_greedy(
                    executable,
                    seat,
                    &[VerifyRunInput {
                        slot: 1,
                        first_position: at,
                        tokens: &tokens,
                    }],
                    &[1],
                    &mut [],
                    &mut picks,
                )
                .map_err(|refusal| format!("verify_greedy: {refusal:?}"))?;
            let expected: Vec<GreedyPickRepr> = reference
                .iter()
                .map(|row| GreedyPickRepr::of_row(row))
                .collect();
            if answered != tokens.len() as u64 || picks != expected {
                println!("greedy round {round}: the verify's records differ");
                return Ok(false);
            }
            let mut kept = 0;
            while kept + 1 < tokens.len() && Some(tokens[kept + 1]) == expected[kept].chosen() {
                kept += 1;
            }
            let commits: Vec<CommitVerifiedRepr> = [0_u32, 1]
                .iter()
                .map(|slot| CommitVerifiedRepr {
                    struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                    slot: *slot,
                    reserved: 0,
                    kept: kept as u64 + 1,
                })
                .collect();
            adapter
                .commit_verified(seat, &commits)
                .map_err(|refusal| format!("commit_verified: {refusal:?}"))?;
            next = expected[kept]
                .chosen()
                .ok_or("a row holds no number above negative infinity, so it selects no token")?;
            at += kept as u64 + 1;
        }
        held += 1;
    }
    for twin in &twins {
        adapter
            .truncate_seat(twin, 0)
            .map_err(|refusal| format!("truncate_seat: {refusal:?}"))?;
    }
    println!(
        "greedy answers_held={held} fenced={}",
        adapter.terminally_fenced()
    );
    Ok(!adapter.terminally_fenced())
}

/// Re-executes this binary as a worker and answers it with its connected stream.
fn start_worker(generation: u64) -> Result<(Child, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = Command::new(env::current_exe()?)
        .env(WORKER_PORT, port.to_string())
        .env(WORKER_GENERATION, generation.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()?;
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                return Ok((child, stream));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("the worker did not connect".into());
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// The worker side: serves this backend over the bridge until the parent shuts it down.
fn run_as_worker(port: &str) -> ! {
    let exit = |status: WorkerProcessStatus| -> ! { std::process::exit(status.code()) };
    let Some(generation) = env::var(WORKER_GENERATION)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|generation| *generation != 0)
    else {
        exit(WorkerProcessStatus::ConstructionFailed);
    };
    let Ok(stream) = TcpStream::connect(format!("127.0.0.1:{port}")) else {
        exit(WorkerProcessStatus::ConstructionFailed);
    };
    let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    if original
        .associate_fixture_source_registration(&installation(generation))
        .is_err()
    {
        exit(WorkerProcessStatus::ConstructionFailed);
    }
    let mut original = std::pin::pin!(original);
    let served = hosting::serve_worker(original.as_mut());
    exit(WorkerProcessStatus::of_exit(&served))
}

/// Both hosting modes for one model, in that order.
/// **The hosting modes this run checks** (`GREEDY_HOSTING`: `both`, the default, `in-process` or
/// `worker`): a model too large for the card to hold twice — the in-process run's retained
/// buffers beside the worker's load, as an emulated Qwen 3.8 group is — is checked one mode a
/// process.
fn hosting_modes() -> (bool, bool) {
    match env::var("GREEDY_HOSTING").as_deref() {
        Ok("in-process") => (true, false),
        Ok("worker") => (false, true),
        _ => (true, true),
    }
}

fn both_modes(
    registry: &mut AdapterRegistry,
    production: &OriginalModelProduction,
    physical: u64,
) -> Result<Vec<(&'static str, bool)>> {
    let (in_process, worker) = hosting_modes();
    let mut outcomes = Vec::with_capacity(2);
    if in_process {
        let generation = hosting::register(registry, &tables::tables())
            .map_err(|refusal| format!("register: {refusal:?}"))?
            .generation();
        let mut adapter = hosting::in_process_adapter(generation)
            .map_err(|refusal| format!("in_process_adapter: {refusal:?}"))?;
        outcomes.push(("in-process", check(&mut adapter, production, physical)?));
        drop(adapter);
        tenta_backend_amd::plugin::executor::reset();
    }
    if !worker {
        return Ok(outcomes);
    }

    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let (mut child, stream) = start_worker(generation)?;
    let mut client = BridgeClient::new(stream, generation);
    let there = check(&mut client, production, physical);
    let stopped = client.shutdown();
    drop(client);
    let status = WorkerProcessStatus::of(child.wait()?);
    let there = there?;
    stopped.map_err(|refusal| format!("worker shutdown: {refusal:?}"))?;
    if status != WorkerProcessStatus::CleanShutdown {
        return Err(format!("the worker ended {status:?}").into());
    }
    outcomes.push(("worker", there));
    Ok(outcomes)
}

fn main() -> std::process::ExitCode {
    if let Ok(port) = env::var(WORKER_PORT) {
        run_as_worker(&port);
    }
    let outcome = (|| -> Result<bool> {
        let mut models: Vec<PathBuf> = env::args().skip(1).map(PathBuf::from).collect();
        if models.is_empty() {
            models = DEFAULT_MODELS
                .iter()
                .map(|name| PathBuf::from(tenta_test_models::path(name)))
                .collect();
        }
        let card =
            tenta_backend_amd::discovery::probe(tenta_backend_amd::discovery::Device::selected())
                .map_err(|error| format!("{error:?}"))?;
        println!(
            "plugin-greedy-rows-check device bdf={} gpu_id={}",
            card.bdf, card.gpu_id
        );
        let schema = ManifestProducer::decoder_binding_schema()?;
        let mut registry = AdapterRegistry::new();
        let mut all_held = true;
        for path in &models {
            let mut production = OriginalModelProduction::prepare(
                tenta_serving::moe_artifact::RoutedEngine::Declared,
                tenta_serving::products::ProductTable::of_backend(
                    tenta_serving::graph::AMD_REALIZATION_ID,
                    tenta_serving::producer::WeightBridges::NONE,
                ),
            );
            if !ManifestProducer::admit_and_produce(&mut production, path, &schema) {
                return Err(format!(
                    "{}: production refused: {:?}",
                    path.display(),
                    production.refusal()
                )
                .into());
            }
            let outcomes = both_modes(&mut registry, &production, u64::from(card.gpu_id))?;
            for (mode, outcome) in outcomes {
                all_held &= outcome;
                println!(
                    "greedy model={} hosting={mode} span_peer={} held={outcome}",
                    path.display(),
                    env::var(SPAN_PEER).unwrap_or_else(|_| "none".to_owned())
                );
            }
        }
        Ok(all_held)
    })();
    match outcome {
        Ok(true) => {
            println!("verdict=held");
            std::process::ExitCode::SUCCESS
        }
        Ok(false) => {
            println!("verdict=not-held");
            std::process::ExitCode::FAILURE
        }
        Err(cause) => {
            eprintln!("Error: {cause}");
            std::process::ExitCode::FAILURE
        }
    }
}
