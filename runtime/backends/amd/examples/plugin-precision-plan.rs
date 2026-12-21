// =============================================================================
// File: plugin-precision-plan.rs
// Description: The compute-precision plan (Plugin ABI 22, group 24) asked of this backend's own
//              tables on the card for a real model, in this process and through a worker process.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example plugin-precision-plan -- <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf
// =============================================================================

//! **What this establishes**: that a model's precision plan crosses the process boundary (ADR-0050).
//! The same model is sealed twice, once through the in-process adapter and once through a worker
//! process serving this backend over the bridge; each time the run asks the capability rows, the
//! working set under the exact plan and under the W4A4 model's declared default, a plan with a
//! required part this backend does not compute (refused `UNSUPPORTED`, with no effect), the default
//! plan on the load, and the sealed model's effective plan. The two hosting modes must answer every
//! one of them alike, and the effective plan must name the FP8 parts the model's plan asked for.
//!
//! One line per answer and hosting mode; the process exits non-zero unless both modes agree and
//! the refusal is a refusal. The two runs are sequential, so the card holds one GPU process.

use std::env;
use std::error::Error;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_amd::plugin::{hosting, tables};
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::bridge::BridgeClient;
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr,
    PRECISION_PLAN_MAX_ROLES, PrecisionRoleRepr as Role, ProfileRefRepr, SeatContextRepr,
    SecurityEnvelope, SourceOperationContext, SourceParentEndpoint, SourceParentReply,
    SourceParentRequest, WorkspacePolicyRepr, precision_role as role,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::AdmittedModelSnapshot;
use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, ProducedManifest};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Set on the re-executed child only: the port it connects back to.
const WORKER_PORT: &str = "TF_PRECISION_WORKER_PORT";
/// The trusted generation the parent's registry assigned the worker.
const WORKER_GENERATION: &str = "TF_PRECISION_WORKER_GENERATION";
/// The source endpoint both modes install and the worker's fixture registration names.
const ENDPOINT: u64 = 91;
const ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
fn default_model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}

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

/// The W4A4 model's declared default as `tenta` plans it (ADR-0016 amendment of 2026-10-19):
/// FP8 prompt products and attention, the MXFP4 head, the FP8 cache, 2,048-row passes, preferred.
fn default_plan() -> Vec<Role> {
    let preferred = |id, encoding| Role::request(id, Role::PREFERRED, encoding, [0; 4]);
    vec![
        preferred(role::PROMPT_ACTIVATION, 72),
        preferred(role::VOCABULARY_HEAD, 94),
        preferred(role::ATTENTION_QK, 72),
        preferred(role::ATTENTION_PV, 72),
        preferred(role::KV_CACHE_KEY, 72),
        preferred(role::KV_CACHE_VALUE, 72),
        Role::request(
            role::PROMPT_PASS,
            Role::PREFERRED,
            Role::NATIVE,
            [2_048, 0, 0, 0],
        ),
    ]
}

/// The exact path, required, at 256-row passes.
fn exact_plan() -> Vec<Role> {
    let required = |id, encoding| Role::request(id, Role::REQUIRED, encoding, [0; 4]);
    vec![
        required(role::PROMPT_ACTIVATION, Role::NATIVE),
        required(role::VOCABULARY_HEAD, Role::NATIVE),
        required(role::KV_CACHE_KEY, 2),
        required(role::KV_CACHE_VALUE, 2),
        Role::request(
            role::PROMPT_PASS,
            Role::PREFERRED,
            Role::NATIVE,
            [256, 0, 0, 0],
        ),
    ]
}

/// One line of a plan's entries: `role=encoding:parameter/reason`.
fn line(plan: &[Role]) -> String {
    plan.iter()
        .map(|entry| {
            format!(
                "{}={}:{}/{}",
                role::name(entry.role).unwrap_or("unknown"),
                entry.encoding,
                entry.parameters[0],
                Role::reason_name(entry.reason).unwrap_or("unnamed")
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// What one hosting mode answered, compared between the two.
#[derive(Debug, PartialEq)]
struct Answers {
    rows: usize,
    exact_working: u64,
    default_working: u64,
    refused: String,
    answer: Vec<Role>,
    effective: Vec<Role>,
}

/// Seals `production`'s model under the default plan through `adapter` and answers every plan
/// word's answer; gives every handle back.
fn ask(
    adapter: &mut dyn WorkerTransport,
    production: &OriginalModelProduction,
    physical: u64,
) -> Result<Answers> {
    let model = production.model().ok_or("the admitted model is absent")?;
    let produced: &ProducedManifest = production
        .produced()
        .ok_or("the produced manifest is absent")?;
    let admitted = model.snapshot()?;
    let snapshot = snapshot_repr(&admitted)?;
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
    let rows = adapter
        .precision_capabilities(device)
        .map_err(|refusal| format!("precision_capabilities: {refusal:?}"))?;
    let working = |adapter: &mut dyn WorkerTransport, plan: &[Role]| {
        adapter
            .plan_working_set(device, &snapshot.shape, None, None, 2, 4_096, plan)
            .map(|report| report.bytes)
            .map_err(|refusal| format!("plan_working_set: {refusal:?}"))
    };
    let exact_working = working(adapter, &exact_plan())?;
    let default_working = working(adapter, &default_plan())?;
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
        pool_kind: WorkspacePolicyRepr::POOL_FIT_DEVICE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: 4_096,
        prefill_chunk_tokens: 2_048,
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
    // **The refusal case**: NVFP4 prompt activations, required, which this backend does not
    // compute. Refused before anything changed, so the default plan is taken next.
    let unsupported = [Role::request(
        role::PROMPT_ACTIVATION,
        Role::REQUIRED,
        92,
        [0; 4],
    )];
    let mut refused_answer = [Role::UNWRITTEN];
    let refused =
        match adapter.set_precision_plan(pair.load, &context, &unsupported, &mut refused_answer) {
            Ok(_) => return Err("a required NVFP4 prompt activation was answered".into()),
            Err(refusal) if refusal.status() == Status::UNSUPPORTED => {
                format!("{:?}", refusal.status())
            }
            Err(refusal) => return Err(format!("the required NVFP4 plan: {refusal:?}").into()),
        };
    let plan = default_plan();
    let mut answer = vec![Role::UNWRITTEN; plan.len()];
    adapter
        .set_precision_plan(pair.load, &context, &plan, &mut answer)
        .map_err(|refusal| format!("set_precision_plan: {refusal:?}"))?;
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
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: ENVELOPE,
        device_incarnation: device.generation(),
        model: resident,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    let mut effective = vec![Role::UNWRITTEN; PRECISION_PLAN_MAX_ROLES];
    let written = adapter
        .get_precision_plan(&seat, &mut effective)
        .map_err(|refusal| format!("get_precision_plan: {refusal:?}"))?;
    effective.truncate(usize::try_from(written)?);
    adapter
        .release_workspace(pair.workspace, &context)
        .map_err(|refusal| format!("release_workspace: {refusal:?}"))?;
    adapter
        .release_model(resident, &context)
        .map_err(|refusal| format!("release_model: {refusal:?}"))?;
    adapter
        .close_device(device)
        .map_err(|refusal| format!("close_device: {refusal:?}"))?;
    adapter
        .destroy(backend)
        .map_err(|refusal| format!("destroy: {refusal:?}"))?;
    Ok(Answers {
        rows: rows.len(),
        exact_working,
        default_working,
        refused,
        answer,
        effective,
    })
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
fn both_modes(
    registry: &mut AdapterRegistry,
    production: &OriginalModelProduction,
    physical: u64,
) -> Result<[Option<Answers>; 2]> {
    // **The worker first**: its process ends before the in-process run begins, so the card holds
    // one copy of the model at a time — the in-process adapter's memory is retained by this process
    // until it ends (ADR-0032), and a 17 GiB model twice does not fit one card.
    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let (mut child, stream) = start_worker(generation)?;
    let mut client = BridgeClient::new(stream, generation);
    let there = ask(&mut client, production, physical);
    let stopped = client.shutdown();
    drop(client);
    let status = WorkerProcessStatus::of(child.wait()?);
    let there = there?;
    stopped.map_err(|refusal| format!("worker shutdown: {refusal:?}"))?;
    if status != WorkerProcessStatus::CleanShutdown {
        return Err(format!("the worker ended {status:?}").into());
    }
    // `TF_PRECISION_HOSTING=worker` runs the worker alone, for a diagnosis; both modes are the
    // default and the evidence.
    if env::var("TF_PRECISION_HOSTING").is_ok_and(|mode| mode == "worker") {
        return Ok([None, Some(there)]);
    }
    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let mut adapter = hosting::in_process_adapter(generation)
        .map_err(|refusal| format!("in_process_adapter: {refusal:?}"))?;
    let here = ask(&mut adapter, production, physical)?;
    drop(adapter);
    Ok([Some(here), Some(there)])
}

fn main() -> std::process::ExitCode {
    if let Ok(port) = env::var(WORKER_PORT) {
        run_as_worker(&port);
    }
    let outcome = (|| -> Result<bool> {
        let path = env::args()
            .nth(1)
            .map_or_else(|| PathBuf::from(default_model_file()), PathBuf::from);
        let card =
            tenta_backend_amd::discovery::probe(tenta_backend_amd::discovery::Device::selected())
                .map_err(|error| format!("{error:?}"))?;
        println!(
            "plugin-precision-plan device bdf={} gpu_id={} model={}",
            card.bdf,
            card.gpu_id,
            path.display()
        );
        let schema = ManifestProducer::decoder_binding_schema()?;
        let mut registry = AdapterRegistry::new();
        let mut production = OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::AMD_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        );
        if !ManifestProducer::admit_and_produce(&mut production, &path, &schema) {
            return Err(format!(
                "{}: production refused: {:?}",
                path.display(),
                production.refusal()
            )
            .into());
        }
        let [here, there] = both_modes(&mut registry, &production, u64::from(card.gpu_id))?;
        let Some(there) = there else {
            return Err("the worker answered nothing".into());
        };
        for (mode, answers) in [("in-process", here.as_ref()), ("worker", Some(&there))] {
            let Some(answers) = answers else {
                continue;
            };
            println!(
                "precision hosting={mode} capability_rows={} working_exact={} working_default={} \
                 required_nvfp4_prompt={}",
                answers.rows, answers.exact_working, answers.default_working, answers.refused
            );
            println!("precision hosting={mode} answer {}", line(&answers.answer));
            println!(
                "precision hosting={mode} effective {}",
                line(&answers.effective)
            );
        }
        let fp8_named = |plan: &[Role], id: u32| {
            plan.iter()
                .any(|entry| entry.role == id && entry.encoding == 72)
        };
        let agree = here.as_ref().is_none_or(|here| *here == there);
        let fp8 = fp8_named(&there.effective, role::PROMPT_ACTIVATION)
            && fp8_named(&there.effective, role::KV_CACHE_KEY);
        println!("precision hosting_modes_agree={agree} effective_fp8_prompt_and_cache={fp8}");
        Ok(agree && fp8)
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
