// =============================================================================
// File: plugin-tensor-span.rs
// Description: The tensor-span group (Plugin ABI 23, group 25) and the tensor-composition word
//              (ABI 24, group 26) asked of this backend's own tables on the card for a real model,
//              in this process and through a worker process.
// Example: TF_TP_EMULATE=3 cargo run --release -p tenta-backend-amd \
//              --features amd,conformance --example plugin-tensor-span -- \
//              <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf
// =============================================================================

//! **What this establishes**: that the three words of group 25 answer alike in both hosting modes
//! (ADR-0013 amendment of 2026-10-22; hosting equivalence is measured at `BackendAdapter`). The
//! same model is sealed twice — once through a worker process serving this backend over the
//! bridge, then through the in-process adapter — and each time the run asks:
//!
//! - `get_tensor_placement` for every group of two to thirty-two cards (ABI 24; eight before it),
//!   before the load (a group the model's units cannot split is a refusal, recorded by its status);
//! - the load as a tensor group: `TF_SPAN_PEER=<gpu_id>` declares a real pair with `span_tensor`
//!   (the loading card rank zero, the peer rank one); without it `TF_TP_EMULATE=<N>` runs the load
//!   as `N` emulated rank engines on one card (bug-finding only, no speed claims);
//! - after the seal, `get_tensor_links` — each pair's road and whether the startup measurement gave
//!   it figures (the figures themselves are timings and differ run to run, so they are printed and
//!   not compared) — and every rank's `get_stage_ledger`, whose weights must be what the placement
//!   answered for that rank;
//! - and `get_tensor_composition` (ABI 24 group 26): the group's size, layout, sums, depth, exchange
//!   algorithms and precision, whose layout and grid must be the placement's for the group's size.
//!
//! One line per answer and hosting mode; the process exits non-zero unless both modes agree and
//! every rank's ledger holds its placement's weights. The two runs are sequential, so the card
//! holds one GPU process at a time.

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
    ContentHashRepr, KvBlockBytesRepr as Kv, ModelLoadContextRepr, ModelShapeRepr,
    ModelSnapshotRepr, ProfileRefRepr, SeatContextRepr, SecurityEnvelope, SourceOperationContext,
    SourceParentEndpoint, SourceParentReply, SourceParentRequest, TENSOR_LINKS_MAX,
    TENSOR_SPAN_MAX_RANKS, TensorCompositionRepr, TensorLinkRepr as Link,
    TensorPlacementQueryRepr as Query, TensorPlacementRepr as Rank, TensorRankRepr,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::AdmittedModelSnapshot;
use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, ProducedManifest};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Set on the re-executed child only: the port it connects back to.
const WORKER_PORT: &str = "TF_TENSOR_SPAN_WORKER_PORT";
/// The trusted generation the parent's registry assigned the worker.
const WORKER_GENERATION: &str = "TF_TENSOR_SPAN_WORKER_GENERATION";
/// The other card's `gpu_id`, when the model runs as a real pair.
const SPAN_PEER: &str = "TF_SPAN_PEER";
/// The source endpoint both modes install and the worker's fixture registration names.
const ENDPOINT: u64 = 91;
const ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
fn default_model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}
/// The seats and positions every question and the load are asked at.
const SEATS: u64 = 2;
const POSITIONS: u64 = 512;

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

/// What one hosting mode answered, compared between the two.
#[derive(Debug, PartialEq)]
struct Answers {
    /// For each group of two to thirty-two cards: its ranks, or the refusal's status.
    placements: Vec<std::result::Result<Vec<Rank>, Status>>,
    /// Each link's pair, road and whether it was timed (`u32::MAX` between two ranks of one card,
    /// where it is a timing outcome).
    links: Vec<(u32, u32, u32, u32)>,
    /// Each rank's ledger weights.
    ledgers: Vec<u64>,
    /// What the sealed model is composed as (ABI 24 group 26), every field but the exchange
    /// algorithms, which the startup measurement chooses from timings and are printed alone.
    composition: (u32, u32, u32, u32, u32, u32, u32, u32),
}

/// Asks the placement of every group, seals `production`'s model as a tensor group through
/// `adapter`, and answers its links and rank ledgers; gives every handle back. The links' figures
/// are printed here, one line each.
#[allow(clippy::too_many_lines)]
fn ask(
    adapter: &mut dyn WorkerTransport,
    production: &OriginalModelProduction,
    physical: u64,
    mode: &str,
) -> Result<Answers> {
    let model = production.model().ok_or("the admitted model is absent")?;
    let produced: &ProducedManifest = production
        .produced()
        .ok_or("the produced manifest is absent")?;
    let admitted = model.snapshot()?;
    let snapshot = snapshot_repr(&admitted)?;
    let manifest = produced.manifest().encode()?;
    let address = ContentHashRepr::of(produced.content_address())?;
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
    let mut placements = Vec::new();
    for ranks in 2..=TENSOR_SPAN_MAX_RANKS as u32 {
        let query = Query::new(
            ranks,
            (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
            SEATS,
            POSITIONS,
            tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
        );
        let answer = adapter
            .tensor_placement(
                device,
                &snapshot.shape,
                &manifest,
                address,
                None,
                &query,
                &[],
            )
            .map_err(|refusal| refusal.status());
        match &answer {
            Ok(answer) => println!(
                "tensor-span hosting={mode} placement ranks={ranks} layout={} cached_key_heads={} \
                 slices={} block={} weights={} exchange={} working={}",
                answer
                    .first()
                    .and_then(|rank| Rank::layout_name(rank.layout))
                    .unwrap_or("unknown"),
                answer
                    .iter()
                    .map(|rank| rank.cached_key_heads.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                answer.first().map_or(0, |rank| rank.slices),
                answer
                    .iter()
                    .map(|rank| rank.cache_bytes_per_block.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                answer
                    .iter()
                    .map(|rank| rank.weight_bytes.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                answer.first().map_or(0, |rank| rank.exchange_bytes),
                answer.first().map_or(0, |rank| rank.working_bytes),
            ),
            Err(status) => {
                println!("tensor-span hosting={mode} placement ranks={ranks} refused={status:?}");
            }
        }
        placements.push(answer);
    }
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
    let peer_physical = env::var(SPAN_PEER)
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()?;
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        // emulated ranks share one card and take a declared pool (ADR-0049 slice S24-E): the
        // whole of two seats of 512 positions; a real pair fits the cards
        pool_kind: if peer_physical.is_some() {
            WorkspacePolicyRepr::POOL_FIT_DEVICE
        } else {
            WorkspacePolicyRepr::POOL_WHOLE
        },
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: SEATS as u32,
        seats_reserved: 0,
        selected_context: POSITIONS,
        prefill_chunk_tokens: tenta_backend_amd::kernels::working::CHUNK_TOKENS as u64,
    };
    let mut begun = None;
    let pair = adapter
        .begin_model_load(
            device, &context, &manifest, address, &snapshot, &policy, &mut begun,
        )
        .map_err(|refusal| format!("begin_model_load: {refusal:?}"))?;
    let peer = match peer_physical {
        Some(physical) => {
            let peer = adapter
                .open_device(backend, physical, ENVELOPE)
                .map_err(|refusal| format!("open_device (peer): {refusal:?}"))?;
            adapter
                .span_tensor(
                    pair.load,
                    &context,
                    &[TensorRankRepr::new(device), TensorRankRepr::new(peer)],
                )
                .map_err(|refusal| format!("span_tensor: {refusal:?}"))?;
            Some(peer)
        }
        None => None,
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
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: ENVELOPE,
        device_incarnation: device.generation(),
        model: resident,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    let mut links = vec![Link::UNWRITTEN; TENSOR_LINKS_MAX];
    let written = adapter
        .get_tensor_links(&seat, &mut links)
        .map_err(|refusal| format!("get_tensor_links: {refusal:?}"))?;
    links.truncate(usize::try_from(written)?);
    for link in &links {
        println!(
            "tensor-span hosting={mode} link {}-{} road={} measured={} latency_us={:.1} \
             bytes_per_us={:.1}",
            link.rank_a,
            link.rank_b,
            Link::road_name(link.road).unwrap_or("unknown"),
            link.measured,
            link.latency_ns as f64 / 1e3,
            link.bytes_per_second as f64 / 1e6,
        );
    }
    // the group's ranks: one a link pair's end, or one for a model that is no group
    let ranks = (2..=TENSOR_SPAN_MAX_RANKS)
        .find(|ranks| ranks * (ranks - 1) / 2 == links.len())
        .unwrap_or(1);
    let mut ledgers = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let ledger = adapter
            .get_stage_ledger(&seat, u32::try_from(rank)?)
            .map_err(|refusal| format!("get_stage_ledger({rank}): {refusal:?}"))?;
        println!(
            "tensor-span hosting={mode} rank={rank} weights={} weights_on_card={} cache={}",
            ledger.weights, ledger.weights_on_card, ledger.cache
        );
        ledgers.push(ledger.weights);
    }
    let composition: TensorCompositionRepr = adapter
        .get_tensor_composition(&seat)
        .map_err(|refusal| format!("get_tensor_composition: {refusal:?}"))?;
    println!(
        "tensor-span hosting={mode} composition {}",
        tenta_serving::composition::composition_label(&composition)
    );
    adapter
        .release_workspace(pair.workspace, &context)
        .map_err(|refusal| format!("release_workspace: {refusal:?}"))?;
    adapter
        .release_model(resident, &context)
        .map_err(|refusal| format!("release_model: {refusal:?}"))?;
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
    Ok(Answers {
        placements,
        // whether a link was timed is compared, except between two ranks of one card: there both
        // ping-pongs run at memory speed, and whether the larger one's extra time gives figures
        // (`exchange::link_figures`) is a timing outcome, not an answer of the word (S24-12b: an
        // emulated three gave figures for 0-2 in one mode and not in the other)
        links: links
            .iter()
            .map(|link| {
                let measured = if link.road == Link::ROAD_SAME_CARD {
                    u32::MAX
                } else {
                    link.measured
                };
                (link.rank_a, link.rank_b, link.road, measured)
            })
            .collect(),
        ledgers,
        composition: (
            composition.ranks,
            composition.layout,
            composition.key_groups,
            composition.slices,
            composition.sum_rule,
            composition.canonical_depth,
            composition.exchange_encoding,
            composition.exchange_block,
        ),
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

/// Both hosting modes for one model: **the worker first**, so its process ends before the
/// in-process run begins and the card holds one copy of the model at a time (the in-process
/// adapter's memory is retained by this process until it ends, ADR-0032).
fn both_modes(
    registry: &mut AdapterRegistry,
    production: &OriginalModelProduction,
    physical: u64,
) -> Result<[Answers; 2]> {
    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let (mut child, stream) = start_worker(generation)?;
    let mut client = BridgeClient::new(stream, generation);
    let there = ask(&mut client, production, physical, "worker");
    let stopped = client.shutdown();
    drop(client);
    let status = WorkerProcessStatus::of(child.wait()?);
    let there = there?;
    stopped.map_err(|refusal| format!("worker shutdown: {refusal:?}"))?;
    if status != WorkerProcessStatus::CleanShutdown {
        return Err(format!("the worker ended {status:?}").into());
    }
    let generation = hosting::register(registry, &tables::tables())
        .map_err(|refusal| format!("register: {refusal:?}"))?
        .generation();
    let mut adapter = hosting::in_process_adapter(generation)
        .map_err(|refusal| format!("in_process_adapter: {refusal:?}"))?;
    let here = ask(&mut adapter, production, physical, "in-process")?;
    drop(adapter);
    Ok([here, there])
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
            "plugin-tensor-span device bdf={} gpu_id={} model={} span_peer={} emulate={}",
            card.bdf,
            card.gpu_id,
            path.display(),
            env::var(SPAN_PEER).unwrap_or_else(|_| "none".to_owned()),
            env::var("TF_TP_EMULATE").unwrap_or_else(|_| "none".to_owned()),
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
        let agree = here == there;
        // **Every rank's ledger holds the weights its placement answered** (the host's rule)
        let held = here.ledgers.len() > 1
            && here
                .placements
                .get(here.ledgers.len() - 2)
                .and_then(|answer| answer.as_ref().ok())
                .is_some_and(|answer| {
                    answer
                        .iter()
                        .map(|rank| rank.weight_bytes)
                        .eq(here.ledgers.iter().copied())
                });
        // **The composition is the group's** (ABI 24): its ranks, and the layout and grid its
        // placement answered for that size
        let composed = here.composition.0 as usize == here.ledgers.len()
            && here
                .placements
                .get(here.ledgers.len().saturating_sub(2))
                .and_then(|answer| answer.as_ref().ok())
                .and_then(|answer| answer.first())
                .is_some_and(|first| {
                    (first.layout, first.key_groups, first.slices)
                        == (here.composition.1, here.composition.2, here.composition.3)
                });
        println!(
            "tensor-span hosting_equivalent={agree} rank_ledgers_hold_their_placement={held} \
             composition_is_the_group={composed} links={} ranks={}",
            here.links.len(),
            here.ledgers.len()
        );
        Ok(agree && held && composed)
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
