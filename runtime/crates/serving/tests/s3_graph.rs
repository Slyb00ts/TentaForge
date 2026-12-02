// =============================================================================
// File: s3_graph.rs
// Description: The end-to-end controls of TF-P02-080 S3 (corpus.md §4): the CPU backend, driven
//              through GraphSession and the plugin ABI, in this process and in a worker process,
//              against the independent oracle's goldens: C5, C6, C7, C8, C10–C17.
// Example: cargo test -p tenta-serving --test s3_graph
// =============================================================================

//! Every control runs in both hosting modes where the corpus says so: the CPU plugin in this
//! process (`InProcessAdapter`), and the same plugin in a worker process re-executed from this
//! test binary, reached over the bridge (`BridgeClient`). The fixtures are the byte copies the
//! reference crate pins in its `MANIFEST.sha256` (the oracle's goldens, corpus §5), and the
//! sources are the S1/S2 corpus files the model-runtime crate pins.
//!
//! The graph tests drive `GraphSession` directly, bypassing `ServingEntry` until S4 (decision
//! S3-5); S4 moves C6 and C17 onto the `ServingEntry` path.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_cpu::graph::{SeatBytes, seat_bytes_of_head};
use tenta_backend_cpu::{CpuWorld, host, hosting};
use tenta_device::plugin::bridge::BridgeClient;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::graph::{GraphLoad, graph_signature_hash, graph_snapshot_hash};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, GraphPortRepr, ModelLoadContextRepr, SeatContextRepr,
    SourceOperationContext, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ExecutionManifest, OnnxGraphHead, OnnxGraphParseLimits, ProfileDescriptor, chunk_leaves,
    decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_identity, write_tree_hash,
};
use tenta_model_runtime::{OnnxGraphAllowance, build_onnx_graph, prepare_onnx_graph};
use tenta_serving::graph::{GraphSession, GraphSessionRefusal, GraphStep, HostTensor, LoadedGraph};
use tenta_serving::graph_charges::GraphCharges;

const WORKER_PORT: &str = "TF_S3_GRAPH_WORKER_PORT";
const WORKER_GENERATION: &str = "TF_S3_GRAPH_WORKER_GENERATION";
/// A host tier no test load reaches, for the controls that are not about the tier.
const AMPLE: u64 = 1 << 40;
/// YuNet's shared-plan arena per seat (the golden `arena` of C17).
const YUNET_PLAN_ARENA: u64 = 13_107_200;
/// The packed convolution weights each CPU seat holds beside the arena (TF-P02-092 CG1), derived
/// independently of the backend from the 53 convolutions' shapes by
/// `evidence/TF-P02-092/cg1-20261013/tools/yunet_packed_bytes.py`.
const YUNET_PACKED: u64 = 219_520;
/// One participant's staging scratch: YuNet's largest direct convolution (the stem), from the same
/// script.
const YUNET_SCRATCH_PER_PARTICIPANT: u64 = 72_576;
/// The seat's staging scratch: one slot per participant a run can be granted, eight (TF-P02-092
/// CG2, the pool's `MAX_PARTICIPANTS`, owner decision 2026-10-12).
const YUNET_SCRATCH: u64 = 8 * YUNET_SCRATCH_PER_PARTICIPANT;
/// The output storage one YuNet run answers in and the load keeps a seat of for its next runs: 8,400 anchors (strides 8, 16 and
/// 32 over 640 by 640) of 16 binary32 values (score, objectness, four box and ten landmark values) over its twelve ports, and each
/// port's 8 bytes of alignment. A load keeps its seats of these, charged as host memory.
const YUNET_OUTPUT_STORAGE: u64 = 8_400 * 16 * 4 + 12 * 8;

/// What the CPU backend answers as its seat workspace for an `.onnx` file: the shared plan's arena
/// (the goldens' `arena`) and the packed weights beside it.
fn cpu_seat(bytes: &[u8], bindings: Vec<(String, u64)>, max_requests: u32) -> SeatBytes {
    let mut construction = prepare_onnx_graph(bytes, bindings, &OnnxGraphAllowance::DEFAULT)
        .expect("the source admits");
    build_onnx_graph(&mut construction).expect("B3 builds");
    let artifact = construction.result().expect("the completed artifact");
    seat_bytes_of_head(artifact.head(), max_requests).expect("the CPU plans the head")
}

// ---- fixtures ----------------------------------------------------------------------------------

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../reference/tests/fixtures/s3-onnx")
}

fn sources() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../model-runtime/tests/fixtures")
}

fn read(path: PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn fixture(name: &str) -> Vec<u8> {
    read(fixtures().join(name))
}

fn goldens() -> String {
    String::from_utf8(fixture("s3-goldens.txt")).expect("utf8")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn fields(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .collect()
}

fn yunet() -> Vec<u8> {
    let bytes = read(sources().join("models/face_detection_yunet_2023mar.onnx"));
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
    );
    bytes
}

fn profile() -> ProfileDescriptor {
    let p = tenta_device::plugin::conformance::onnx_graph_profile();
    ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: p.schema_ref.to_hash().expect("schema ref"),
    }
}

fn decode(bytes: &[u8]) -> OnnxGraphHead {
    decode_onnx_graph_head(bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .expect("the oracle's heads parse")
        .0
}

/// SplitMix64, as corpus §2 defines it.
fn splitmix(seed: u64, count: usize) -> Vec<u64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
        .collect()
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn signed(seed: u64, count: usize) -> Vec<u8> {
    splitmix(seed, count)
        .into_iter()
        .map(|z| ((((z >> 40) as f64) - 8_388_608.0) / 65_536.0) as f32)
        .flat_map(f32::to_le_bytes)
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn pixels(seed: u64, count: usize) -> Vec<u8> {
    splitmix(seed, count)
        .into_iter()
        .map(|z| (z >> 56) as f32)
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The oracle's output digest: per output, the rank and dims, then the bytes with every f32 NaN
/// written `0x7FC00000`.
fn digest(outputs: &[HostTensor]) -> String {
    let mut hasher = Sha256::new();
    for tensor in outputs {
        hasher.update((tensor.dims.len() as u32).to_le_bytes());
        for d in &tensor.dims {
            hasher.update(d.to_le_bytes());
        }
        hasher.update(canonical(tensor));
    }
    hex(&hasher.finalize())
}

fn canonical(tensor: &HostTensor) -> Vec<u8> {
    if tensor.dtype != 66 {
        return tensor.bytes.clone();
    }
    tensor
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|w| {
            let v = f32::from_le_bytes(*w);
            if v.is_nan() {
                [0x00, 0x00, 0xc0, 0x7f]
            } else {
                v.to_le_bytes()
            }
        })
        .collect()
}

fn graph_lines(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter(|l| l.starts_with("graph "))
        .map(|l| {
            (
                l.split_whitespace().nth(1).expect("label").to_owned(),
                l.to_owned(),
            )
        })
        .collect()
}

/// The request inputs of a graph run: generator "signed", seed `base + port`, at the ports' max.
fn signed_inputs(graph: &LoadedGraph, base: u64) -> Vec<HostTensor> {
    graph
        .inputs()
        .iter()
        .enumerate()
        .map(|(port, row)| {
            let dims: Vec<u64> = row.max[..row.rank as usize].to_vec();
            let count = dims.iter().product::<u64>() as usize;
            HostTensor {
                dtype: row.dtype,
                dims,
                bytes: signed(base + port as u64, count),
            }
        })
        .collect()
}

// ---- hosting -----------------------------------------------------------------------------------

/// A device opened on the CPU plugin in one hosting mode.
struct RawHosted {
    adapter: Box<dyn WorkerTransport>,
    device: DeviceHandle,
    worker: Option<Child>,
    world: CpuWorld,
}

impl RawHosted {
    fn in_process() -> Self {
        host::reset();
        let adapter = hosting::in_process_adapter(1).expect("the CPU plugin hosts");
        Self::open(Box::new(adapter), None)
    }

    fn worker() -> Self {
        let mut registry = AdapterRegistry::new();
        let generation = hosting::register(&mut registry, &tenta_backend_cpu::plugin::tables())
            .expect("the backend registers")
            .generation();
        let (child, stream) = start_worker(generation).expect("a worker process");
        Self::open(Box::new(BridgeClient::new(stream, generation)), Some(child))
    }

    fn open(mut adapter: Box<dyn WorkerTransport>, worker: Option<Child>) -> Self {
        let world = CpuWorld::fixed();
        let generation = u32::try_from(adapter.generation()).unwrap_or(1);
        let backend = adapter
            .create(world.create_info(generation))
            .expect("created");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("opened");
        Self {
            adapter,
            device,
            worker,
            world,
        }
    }

    fn context(&self, nonce: u64) -> ModelLoadContextRepr {
        ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: self.world.security,
            device_incarnation: self.device.generation(),
            source_operation: SourceOperationContext {
                struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
                revision: 1,
                reserved: 0,
                endpoint_id: 1,
                parent_incarnation: 1,
                row_id: 1,
                row_incarnation: 1,
                transport_incarnation: 1,
                operation_nonce: nonce,
            },
        }
    }

    fn device_free(&mut self) -> u64 {
        self.adapter
            .placement_capabilities(self.device)
            .expect("a report")
            .device_free
    }
}

impl Drop for RawHosted {
    fn drop(&mut self) {
        if let Some(mut child) = self.worker.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Runs `body` once in this process and once through a worker.
fn both_raw_modes(mut body: impl FnMut(&mut RawHosted, &str)) {
    let _lock = host::plugin_lock();
    let mut here = RawHosted::in_process();
    body(&mut here, "in process");
    drop(here);
    host::reset();
    let mut there = RawHosted::worker();
    body(&mut there, "worker");
}

fn start_worker(generation: u64) -> io::Result<(Child, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = Command::new(env::current_exe()?)
        .args(["--exact", "worker_main", "--ignored", "--nocapture"])
        .env(WORKER_PORT, port.to_string())
        .env(WORKER_GENERATION, generation.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                // Small request/answer frames: without this, delayed acknowledgement costs tens of
                // milliseconds per word (measured: 577 ms per load and release through a worker).
                stream.set_nodelay(true)?;
                return Ok((child, stream));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            return Err(io::Error::other("the worker did not connect"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// The worker process: this binary, re-executed, serving the CPU plugin over the bridge.
#[test]
#[ignore = "the worker half of the S3 controls; started by the tests themselves"]
fn worker_main() {
    let (Ok(port), Ok(generation)) = (env::var(WORKER_PORT), env::var(WORKER_GENERATION)) else {
        std::process::exit(WorkerProcessStatus::ConstructionFailed.code());
    };
    let generation: u64 = generation.parse().unwrap_or(0);
    let Ok(stream) = TcpStream::connect(format!("127.0.0.1:{port}")) else {
        std::process::exit(WorkerProcessStatus::ConstructionFailed.code());
    };
    let _ = stream.set_nodelay(true);
    host::reset();
    let original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    let mut original = std::pin::pin!(original);
    let exit = hosting::serve_worker(original.as_mut());
    std::process::exit(WorkerProcessStatus::of_exit(&exit).code());
}

fn plugin_status(refusal: &GraphSessionRefusal) -> Option<Status> {
    match refusal {
        GraphSessionRefusal::Plugin { refusal, .. } => Some(refusal.status()),
        _ => None,
    }
}

// ---- C5: the per-operator cases ----------------------------------------------------------------

#[test]
fn c5_every_case_runs_bit_exact_in_both_modes() {
    let text = goldens();
    let cases: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("case "))
        .map(|l| l.split_whitespace().nth(1).expect("name"))
        .collect();
    assert_eq!(cases.len(), 52);
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        for name in &cases {
            let head = fixture(&format!("cases/{name}.head"));
            let decoded = decode(&head);
            let weights: Vec<Vec<u8>> = (0..decoded.weight_count)
                .map(|k| fixture(&format!("cases/{name}.w{k}")))
                .collect();
            let weight_refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
            let graph = session
                .load_head(&source, &head, &weight_refs, 1, 1)
                .unwrap_or_else(|f| panic!("{mode} {name}: {:?}", f.cause));
            // a graph without a detection profile: no output half gives its storage back, so it keeps none and is charged none
            assert_eq!(graph.kept_output_bytes(), 0, "{mode} {name}");
            let inputs: Vec<HostTensor> = decoded
                .inputs
                .iter()
                .enumerate()
                .map(|(k, row)| HostTensor {
                    dtype: row.dtype,
                    dims: row.max[..row.rank as usize].to_vec(),
                    bytes: fixture(&format!("cases/{name}.in{k}")),
                })
                .collect();
            let outputs = session
                .run_host(&source, &graph, 0, &inputs)
                .unwrap_or_else(|r| panic!("{mode} {name}: {r:?}"));
            for (k, output) in outputs.iter().enumerate() {
                let expected = fixture(&format!("cases/{name}.out{k}"));
                assert_eq!(canonical(output), expected, "{mode} {name} output {k}");
            }
            assert_eq!(graph.kept_outputs(), 0, "{mode} {name}");
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        assert_eq!(charges.charged(), 0, "{mode}: every charge came back");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

#[test]
fn malformed_graph_ports_refuse_before_any_tensor_copy_and_leave_the_graph_usable() {
    let bytes = fixture("cases/identity01_f32.head");
    let head = decode(&bytes);
    let row = &head.inputs[0];
    let valid = HostTensor {
        dtype: row.dtype,
        dims: row.max[..row.rank as usize].to_vec(),
        bytes: fixture("cases/identity01_f32.in0"),
    };
    let mut wrong_dtype = valid.clone();
    wrong_dtype.dtype = 67;
    let mut wrong_rank = valid.clone();
    wrong_rank.dims.push(1);
    let mut wrong_extent = valid.clone();
    wrong_extent.dims[0] = row.max[0] + 1;
    let mut wrong_length = valid.clone();
    wrong_length.bytes.pop();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let free = hosted.device_free();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = session
            .load_head(&source, &bytes, &[], 1, 1)
            .expect("the real identity graph");
        let charged = charges.charged();
        for (inputs, reason) in [
            (&[][..], "input count"),
            (std::slice::from_ref(&wrong_dtype), "input port"),
            (std::slice::from_ref(&wrong_rank), "input port"),
            (std::slice::from_ref(&wrong_extent), "input extent"),
            (std::slice::from_ref(&wrong_length), "input length"),
        ] {
            let (answer, peak, allocations) =
                graph_host::allocation_peak(|| session.run_host(&source, &graph, 0, inputs));
            assert!(
                matches!(answer, Err(GraphSessionRefusal::Request(actual)) if actual == reason),
                "{mode}: {reason}"
            );
            assert_eq!((peak, allocations), (0, 0), "{mode}: {reason}");
            assert_eq!(charges.charged(), charged);
        }
        let (answer, peak, allocations) = graph_host::allocation_peak(|| {
            session.run_host(&source, &graph, 1, std::slice::from_ref(&valid))
        });
        assert!(matches!(answer, Err(GraphSessionRefusal::Request("slot"))));
        assert_eq!((peak, allocations), (0, 0), "{mode}: invalid slot");
        let outputs = session
            .run_host(&source, &graph, 0, std::slice::from_ref(&valid))
            .expect("legal following work");
        assert_eq!(
            canonical(&outputs[0]),
            fixture("cases/identity01_f32.out0"),
            "{mode}"
        );
        session
            .release(&source, graph)
            .map_err(|(_, refusal)| refusal)
            .expect("released");
        assert_eq!(charges.charged(), 0);
        assert_eq!(hosted.device_free(), free);
        let following_head = fixture("cases/identity01_f32.head");
        let following = session
            .load_head(&source, &following_head, &[], 1, 1)
            .expect("the following identity graph");
        let following_input = HostTensor {
            dtype: 66,
            dims: following.inputs()[0].max[..following.inputs()[0].rank as usize].to_vec(),
            bytes: fixture("cases/identity01_f32.in0"),
        };
        let outputs = session
            .run_host(&source, &following, 0, &[following_input])
            .expect("the following legal run");
        assert_eq!(canonical(&outputs[0]), fixture("cases/identity01_f32.out0"));
        session
            .release(&source, following)
            .map_err(|(_, refusal)| refusal)
            .expect("the following graph releases");
        assert_eq!(charges.charged(), 0);
        assert_eq!(hosted.device_free(), free);
        assert!(loan.settle().is_ok());
    });
}

#[test]
fn graph_bridge_envelopes_refuse_before_allocating_aligned_payloads_in_both_modes() {
    use tenta_execution_artifact::{ONNX_GRAPH_TRANSPORT_BOUND, OnnxGraphDimension};
    let mut head = decode(&fixture("cases/identity01_f32.head"));
    let extent = ONNX_GRAPH_TRANSPORT_BOUND / 4;
    for value in &mut head.values {
        value.dimensions = vec![OnnxGraphDimension::Static(extent)];
    }
    for row in head
        .inputs
        .iter_mut()
        .chain(head.outputs.iter_mut().map(|(row, _)| row))
    {
        row.rank = 1;
        row.min = [0; 8];
        row.max = [0; 8];
        row.symbol = [0; 8];
        row.min[0] = extent;
        row.max[0] = extent;
    }
    head.signature = tenta_execution_artifact::onnx_graph_signature(
        &head.inputs,
        &head.outputs.iter().map(|(row, _)| *row).collect::<Vec<_>>(),
    )
    .expect("the modified port signature");
    let mut manifest = ExecutionManifest::decode(&head.manifest).expect("the actual manifest");
    manifest.binding_schema_hash = head.signature.clone();
    head.manifest = manifest.encode().expect("the matching manifest");
    let bytes = head.encode();
    let input = HostTensor {
        dtype: 66,
        dims: vec![extent],
        bytes: vec![0; extent as usize * 4],
    };
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let free = hosted.device_free();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = session
            .load_head(&source, &bytes, &[], 1, 1)
            .expect("the admitted large identity");
        let charged = charges.charged();
        let (answer, peak, allocations) = graph_host::allocation_peak(|| {
            session.run_host(&source, &graph, 0, std::slice::from_ref(&input))
        });
        assert!(
            matches!(
                answer,
                Err(GraphSessionRefusal::Plugin {
                    step: GraphStep::Run,
                    refusal: PluginRefusal::MalformedBuffer {
                        function: GroupFunction::RunGraph
                    },
                })
            ),
            "{mode}: {answer:?}"
        );
        assert!(
            peak < input.bytes.len(),
            "{mode}: a full tensor was allocated ({peak})"
        );
        eprintln!(
            "graph-envelope mode={mode:?} payload={} peak={peak} allocations={allocations}",
            input.bytes.len()
        );
        assert_eq!(charges.charged(), charged);
        session
            .release(&source, graph)
            .map_err(|(_, refusal)| refusal)
            .expect("released");
        assert_eq!(charges.charged(), 0);
        assert_eq!(hosted.device_free(), free);
        assert!(loan.settle().is_ok());
    });
}

// ---- C6: the S1/S2 graphs and the C21 graphs from their sources --------------------------------

#[test]
fn c6_the_source_graphs_run_through_b1_b3_in_both_modes() {
    let golden = graph_lines(&goldens());
    let c21 = graph_lines(&String::from_utf8(fixture("graphs/c21-runs.txt")).expect("utf8"));
    let mut specs: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for file in [
        "s2-onnx/corpus/specialisations.txt",
        "s2-onnx/c21/specialisations.txt",
    ] {
        for line in String::from_utf8(read(sources().join(file)))
            .expect("utf8")
            .lines()
        {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut words = line.split_whitespace();
            let name = words
                .next()
                .expect("name")
                .trim_end_matches(".onnx")
                .to_owned();
            let pairs = words
                .filter_map(|w| w.split_once('='))
                .map(|(s, v)| (s.to_owned(), v.parse().expect("value")))
                .collect();
            specs.insert(name, pairs);
        }
    }
    let mut sources_list: Vec<(String, PathBuf, u64)> = Vec::new();
    for label in golden.keys() {
        let dir = if label.starts_with('a') {
            "s2-onnx/corpus"
        } else {
            "s1-onnx"
        };
        sources_list.push((
            label.clone(),
            sources().join(dir).join(format!("{label}.onnx")),
            200,
        ));
    }
    for label in c21.keys() {
        sources_list.push((
            label.clone(),
            sources().join(format!("s2-onnx/c21/{label}.onnx")),
            300,
        ));
    }
    assert_eq!(sources_list.len(), 39 + 387);
    both_graph_modes(|hosted, mode| {
        for batch in sources_list.chunks(32) {
            let loan = hosted.source();
            let source = loan.current().expect("the original operation");
            let charges = Arc::new(GraphCharges::new(AMPLE));
            let mut session = hosted.session(charges);
            for (label, path, seed) in batch {
                let bytes = read(path.clone());
                let bindings = specs.get(label).cloned().unwrap_or_default();
                let seat = cpu_seat(&bytes, bindings.clone(), 1);
                let graph = session
                    .load_onnx(&source, &bytes, bindings, 1, 1)
                    .unwrap_or_else(|f| panic!("{mode} {label}: {:?}", f.cause));
                let outputs = session
                    .run_host(&source, &graph, 0, &signed_inputs(&graph, *seed))
                    .unwrap_or_else(|r| panic!("{mode} {label}: {r:?}"));
                let line = golden
                    .get(label)
                    .or_else(|| c21.get(label))
                    .expect("a golden line");
                assert_eq!(digest(&outputs), fields(line)["sha256"], "{mode} {label}");
                // The shared plan's arena is the golden one; the CPU's seat adds its
                // its staging scratch.
                assert_eq!(
                    seat.plan_arena.to_string(),
                    fields(line)["arena"],
                    "{mode} {label}"
                );
                assert_eq!(
                    graph.arena_bytes_per_seat(),
                    seat.plan_arena + seat.scratch,
                    "{mode} {label}"
                );
                session
                    .release(&source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
            }
            drop(session);
            assert!(loan.settle().is_ok(), "the original loan settles");
            hosted.reopen();
        }
    });
}

// ---- C17 and C7: YuNet end to end; layer 1 -----------------------------------------------------

#[test]
fn c17_yunet_matches_the_oracle_in_both_modes_and_c7_twice_identically() {
    let text = goldens();
    let seeds: Vec<(u64, String)> = text
        .lines()
        .filter(|l| l.starts_with("yunet seed="))
        .map(|l| {
            let f = fields(l);
            (f["seed"].parse().expect("seed"), f["sha256"].to_owned())
        })
        .collect();
    assert_eq!(seeds.len(), 2);
    let bytes = yunet();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(charges);
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 2, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        assert_eq!(
            cpu_seat(&bytes, Vec::new(), 1),
            SeatBytes {
                plan_arena: YUNET_PLAN_ARENA,
                packed: YUNET_PACKED,
                scratch: YUNET_SCRATCH,
                scratch_per_participant: YUNET_SCRATCH_PER_PARTICIPANT,
            }
        );
        assert_eq!(
            graph.arena_bytes_per_seat(),
            YUNET_PLAN_ARENA + YUNET_SCRATCH
        );
        // Charge table §2: the host's `GraphLoad` events, summed, and `PlanLoad` charged last.
        let golden = text
            .lines()
            .find(|l| l.starts_with("yunet GraphLoad"))
            .expect("the golden line");
        let bundles: Vec<[u64; 4]> = golden
            .split("charge=(")
            .skip(1)
            .map(|part| {
                let inner = part.split(')').next().expect("bundle");
                let values: Vec<u64> = inner
                    .split(',')
                    .map(|v| v.trim().parse().expect("number"))
                    .collect();
                [values[0], values[1], values[2], values[3]]
            })
            .collect();
        let (charged, last) = graph.graph_load_charge().expect("a file load charges");
        assert_eq!(
            [
                charged.objects,
                charged.text_bytes,
                charged.work,
                charged.shape_slots
            ],
            [
                bundles[0][0] + bundles[1][0],
                bundles[0][1] + bundles[1][1],
                bundles[0][2] + bundles[1][2],
                bundles[0][3] + bundles[1][3],
            ],
            "{mode}: the GraphLoad events"
        );
        assert_eq!(
            last,
            Some(tenta_graph::ConstructionChargeSite::new(
                tenta_graph::ConstructionPhase::GraphLoad,
                tenta_graph::ConstructionChargeEvent::PlanLoad,
                0
            )),
            "{mode}: PlanLoad is the last event"
        );
        for (seed, expected) in &seeds {
            let input = HostTensor {
                dtype: 66,
                dims: vec![1, 3, 640, 640],
                bytes: pixels(*seed, 3 * 640 * 640),
            };
            let first = session
                .run_host(&source, &graph, 0, std::slice::from_ref(&input))
                .expect("a run");
            assert_eq!(&digest(&first), expected, "{mode} seed {seed}");
            // Layer 1: the same request again, and on the other seat, is bit-identical.
            let again = session
                .run_host(&source, &graph, 1, &[input])
                .expect("a second run");
            assert_eq!(first, again, "{mode} seed {seed}: layer 1");
        }
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

// ---- C8: the hostile heads, at the plugin -----------------------------------------------------

fn ports(head: &OnnxGraphHead) -> (Vec<GraphPortRepr>, Vec<GraphPortRepr>) {
    let port = |row: &tenta_execution_artifact::OnnxGraphPortRow| GraphPortRepr {
        struct_size: std::mem::size_of::<GraphPortRepr>(),
        role: row.role,
        pair: row.pair,
        dtype: row.dtype,
        rank: row.rank,
        min: row.min,
        max: row.max,
        symbol: row.symbol,
        value_dependent: row.value_dependent,
        reserved: 0,
    };
    (
        head.inputs.iter().map(port).collect(),
        head.outputs.iter().map(|(row, _)| port(row)).collect(),
    )
}

/// Begins a load of `bytes` straight at the plugin (the host registry check skipped).
fn begin_raw(
    hosted: &mut RawHosted,
    bytes: &[u8],
    seats: u32,
    max_requests: u32,
    nonce: u64,
) -> Result<tenta_device::plugin::repr::GraphLoadAnswerRepr, PluginRefusal> {
    let head = decode(bytes);
    let (inputs, outputs) = ports(&head);
    let identity =
        ContentHashRepr::of(&onnx_graph_identity(bytes).expect("identity")).expect("repr");
    let profile = tenta_device::plugin::conformance::onnx_graph_profile();
    let signature = graph_signature_hash(&inputs, &outputs);
    let load = GraphLoad {
        source_artifact_hash: identity,
        source_artifact_length: bytes.len() as u64,
        profile,
        signature_hash: signature,
        snapshot_hash: graph_snapshot_hash(&identity, bytes.len() as u64, &profile, &signature),
        seats,
        max_requests,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        inputs: &inputs,
        outputs: &outputs,
    };
    let context = hosted.context(nonce);
    hosted
        .adapter
        .begin_graph_load(hosted.device, &context, bytes, identity, &load)
}

#[test]
fn c8_every_hostile_head_is_refused_with_its_golden_status_in_both_modes() {
    let text = goldens();
    let hostile: Vec<(String, String)> = text
        .lines()
        .filter(|l| l.starts_with("hostile "))
        .map(|l| {
            (
                l.split_whitespace().nth(1).expect("name").to_owned(),
                l.split(" outcome ").nth(1).expect("outcome").to_owned(),
            )
        })
        .collect();
    assert_eq!(hostile.len(), 47);
    both_raw_modes(|hosted, mode| {
        for (index, (name, outcome)) in hostile.iter().enumerate() {
            let bytes = fixture(&format!("hostile/{name}.head"));
            let answer = begin_raw(hosted, &bytes, 1, 1, index as u64 + 1);
            let context = hosted.context(index as u64 + 1);
            let expected = outcome.split_whitespace().next().expect("status");
            match answer {
                Ok(answer) => {
                    assert_eq!(expected, "Ok", "{mode} {name}");
                    hosted
                        .adapter
                        .abort_model_load(answer.load, answer.workspace, &context)
                        .expect("aborted");
                }
                Err(refusal) => {
                    let status = match expected {
                        "INVALID" => Status::INVALID,
                        "UNSUPPORTED" => Status::UNSUPPORTED,
                        other => panic!("{mode} {name}: expected {other}, got {refusal:?}"),
                    };
                    // `UNSUPPORTED` reaches the host as `LateUnsupported`, whose status it is.
                    assert_eq!(refusal.status(), status, "{mode} {name}: {refusal:?}");
                }
            }
            assert!(!hosted.adapter.terminally_fenced(), "{mode} {name}");
        }
    });
}

// ---- C10: the write protocol and the release during a run -------------------------------------

fn node(bytes: &[u8]) -> ContentHashRepr {
    ContentHashRepr::of(&write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("node"))
        .expect("repr")
}

#[test]
fn c10_the_write_protocol_refuses_and_changes_nothing_in_both_modes() {
    // conv01: two weights, w (576 B) and b (16 B), in one span.
    let head = fixture("cases/conv01_dense_3x3_bias.head");
    let decoded = decode(&head);
    let manifest = ExecutionManifest::decode(&decoded.manifest).expect("manifest");
    let (w, b) = (
        fixture("cases/conv01_dense_3x3_bias.w0"),
        fixture("cases/conv01_dense_3x3_bias.w1"),
    );
    let (w_at, b_at) = (manifest.tensors[0].offset, manifest.tensors[1].offset);
    let span = manifest.spans[0].length;
    let mut wrong = w.clone();
    wrong[0] ^= 1;
    let mut both = w.clone();
    both.resize((b_at - w_at) as usize, 0);
    both.extend_from_slice(&b);
    // Each refused write on its own load: a plugin's refusal poisons the host's Loading session,
    // so a second word on the same load would test the host, not the backend.
    let negatives: Vec<(&str, u32, u64, Vec<u8>, ContentHashRepr)> = vec![
        ("component 1", 1, w_at, w.clone(), node(&w)),
        (
            "an offset off the leaf",
            0,
            w_at + 4,
            w[4..].to_vec(),
            node(&w[4..]),
        ),
        ("a wrong chunk hash", 0, w_at, w.clone(), node(&b)),
        (
            "right hash, wrong leaves",
            0,
            w_at,
            wrong.clone(),
            node(&wrong),
        ),
        ("a range past the span", 0, span, b.clone(), node(&b)),
        (
            "a range over two tensors",
            0,
            w_at,
            both.clone(),
            node(&both),
        ),
    ];
    both_raw_modes(|hosted, mode| {
        let free = hosted.device_free();
        let mut nonce = 0;
        for (what, component, offset, bytes, hash) in &negatives {
            nonce += 1;
            let answer = begin_raw(hosted, &head, 1, 1, nonce).expect("begun");
            let context = hosted.context(nonce);
            let refused = hosted.adapter.write_model_chunk(
                answer.load,
                &context,
                *component,
                *offset,
                bytes,
                *hash,
            );
            assert_eq!(
                refused.as_ref().map_err(PluginRefusal::status),
                Err(Status::INVALID),
                "{mode}: {what}"
            );
            let aborted = hosted
                .adapter
                .abort_model_load(answer.load, answer.workspace, &context);
            assert!(aborted.is_ok(), "{mode}: {what}: abort {aborted:?}");
            assert_eq!(hosted.device_free(), free, "{mode}: {what}: nothing held");
        }
        // A rewrite of a verified leaf.
        nonce += 1;
        let answer = begin_raw(hosted, &head, 1, 1, nonce).expect("begun");
        let context = hosted.context(nonce);
        hosted
            .adapter
            .write_model_chunk(answer.load, &context, 0, w_at, &w, node(&w))
            .expect("w written");
        assert_eq!(
            hosted
                .adapter
                .write_model_chunk(answer.load, &context, 0, w_at, &w, node(&w))
                .map_err(|r| r.status()),
            Err(Status::INVALID),
            "{mode}: a rewrite of a verified leaf"
        );
        let aborted = hosted
            .adapter
            .abort_model_load(answer.load, answer.workspace, &context);
        assert!(
            aborted.is_ok(),
            "{mode}: abort after the rewrite {aborted:?}"
        );
        // A complete load; a write after its seal.
        nonce += 1;
        let answer = begin_raw(hosted, &head, 1, 1, nonce).expect("begun");
        let context = hosted.context(nonce);
        for (at, bytes) in [(w_at, &w), (b_at, &b)] {
            hosted
                .adapter
                .write_model_chunk(answer.load, &context, 0, at, bytes, node(bytes))
                .expect("written");
        }
        let model = hosted
            .adapter
            .seal_model(answer.load, answer.workspace, &context)
            .expect("sealed");
        assert!(
            hosted
                .adapter
                .write_model_chunk(answer.load, &context, 0, w_at, &w, node(&w))
                .is_err(),
            "{mode}: a write after the seal"
        );
        hosted
            .adapter
            .release_workspace(answer.workspace, &context)
            .expect("workspace");
        hosted
            .adapter
            .release_model(model, &context)
            .expect("model");
        assert_eq!(hosted.device_free(), free, "{mode}: released");
        // An abort halfway gives the whole budget back.
        nonce += 1;
        let half = begin_raw(hosted, &head, 1, 1, nonce).expect("begun again");
        let context = hosted.context(nonce);
        assert!(hosted.device_free() < free, "{mode}: the load reserved");
        hosted
            .adapter
            .write_model_chunk(half.load, &context, 0, w_at, &w, node(&w))
            .expect("half written");
        hosted
            .adapter
            .abort_model_load(half.load, half.workspace, &context)
            .expect("aborted");
        assert_eq!(
            hosted.device_free(),
            free,
            "{mode}: the abort gave the budget back"
        );
    });
}

/// Review M-7: a release while a run holds a slot answers `BUSY` and changes nothing.
#[test]
fn c10_a_release_while_a_run_holds_a_slot_is_busy() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let bytes = yunet();
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    let graph = session
        .load_onnx(&source, &bytes, Vec::new(), 2, 1)
        .expect("loaded");
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: CpuWorld::fixed().security,
        device_incarnation: graph.model().retained_owner().device_incarnation(),
        model: graph.model().handle(),
        workspace: graph.workspace().handle(),
        slot: 0,
        reserved: 0,
    };
    // A run held open: the slot claimed as `run_graph` claims it, with the lock released.
    let held = tenta_backend_cpu::graph::claim(&mut tenta_backend_cpu::executor::backend(), &seat)
        .expect("the slot is claimed");
    let reserved = tenta_backend_cpu::graph::budget_reserved();
    let context = raw_context(&graph, &source);
    let workspace = match hosted
        .port
        .try_begin_call(tenta_device::plugin::session::ModelOperation::ReleaseWorkspace)
        .expect("release call")
    {
        tenta_device::plugin::session::ModelCall::ReleaseWorkspace(call) => {
            let mut prepared = call
                .prepare(&source, hosted.world.security, graph.workspace())
                .expect("release prepared");
            prepared
                .check_authenticated_owner()
                .expect("the actual owner");
            prepared.dispatch().settle_with(|answer| answer)
        }
        _ => panic!("the workspace word"),
    };
    let model = match hosted
        .port
        .try_begin_call(tenta_device::plugin::session::ModelOperation::ReleaseModel)
        .expect("release call")
    {
        tenta_device::plugin::session::ModelCall::ReleaseModel(call) => {
            let mut prepared = call
                .prepare(&source, hosted.world.security, graph.model())
                .expect("release prepared");
            prepared
                .check_authenticated_owner()
                .expect("the actual owner");
            prepared.dispatch().settle_with(|answer| answer)
        }
        _ => panic!("the model word"),
    };
    for status in [workspace, model] {
        assert!(
            matches!(
                status,
                Err(PluginRefusal::PluginRefused {
                    status: Status::BUSY,
                    ..
                })
            ),
            "{status:?}"
        );
    }
    assert_eq!(
        tenta_backend_cpu::graph::budget_reserved(),
        reserved,
        "nothing refunded"
    );
    // The host refuses `release_model` while the workspace is held, before any call; the CPU's own
    // second line answers `BUSY` too when called directly while the slot is claimed.
    let tables = tenta_backend_cpu::plugin::tables();
    let loads = tables
        .model_artifact_load
        .as_ref()
        .expect("valid")
        .expect("group 13");
    assert_eq!(
        (loads.release_model.expect("present"))(graph.model().handle(), &context),
        Status::BUSY
    );
    assert_eq!(
        (loads.release_workspace.expect("present"))(graph.workspace().handle(), &context),
        Status::BUSY
    );
    // The same slot is busy for a second run; the other seat is not.
    let input = HostTensor {
        dtype: 66,
        dims: vec![1, 3, 640, 640],
        bytes: pixels(1001, 3 * 640 * 640),
    };
    let busy = session
        .run_host(&source, &graph, 0, std::slice::from_ref(&input))
        .expect_err("busy");
    assert_eq!(plugin_status(&busy), Some(Status::BUSY));
    session
        .run_host(&source, &graph, 1, &[input])
        .expect("the other seat runs");
    tenta_backend_cpu::graph::unclaim(&mut tenta_backend_cpu::executor::backend(), held);
    session
        .release(&source, graph)
        .map_err(|(_, r)| r)
        .expect("released after the run");
    assert_eq!(tenta_backend_cpu::graph::budget_reserved(), 0);
    assert_eq!(charges.charged(), 0);
    assert!(loan.settle().is_ok(), "the original loan settles");
}

// ---- C11: check 27 on the CPU plugin ------------------------------------------------------------

#[test]
fn c11_check_27_holds_on_the_cpu_plugin_in_both_modes() {
    both_raw_modes(|hosted, mode| {
        let context = hosted.context(1);
        let outcome = tenta_device::plugin::conformance::onnx_graph_check(
            hosted.adapter.as_mut(),
            hosted.device,
            &context,
        );
        assert_eq!(
            outcome,
            tenta_device::plugin::conformance::CheckOutcome::Held,
            "{mode}"
        );
    });
}

// ---- C11b: check 58 on the CPU plugin -----------------------------------------------------------

/// **Check 58 on the `onnx-graph` head holds on the CPU plugin in process** (ABI 67): two calls in flight on seats 0 and
/// 1, collected in the other order, answer what the run answers alone. Through a worker the bridge declares group 47
/// absent, so the enqueue is refused and the check does not hold.
///
/// **Mutation.** Collect the other ticket: the collect is refused and the check is `Violated`.
#[test]
fn c11_check_58_holds_on_the_cpu_plugin_in_process() {
    both_raw_modes(|hosted, mode| {
        let context = hosted.context(1);
        let outcome = tenta_device::plugin::conformance::onnx_graph_async_check(
            hosted.adapter.as_mut(),
            hosted.device,
            &context,
        );
        let held = outcome == tenta_device::plugin::conformance::CheckOutcome::Held;
        assert_eq!(held, mode == "in process", "{mode}: {outcome:?}");
    });
}

// ---- C12: the cap head reaches the CPU in both modes -------------------------------------------

#[test]
fn c12_the_cap_head_crosses_and_the_cpu_refuses_its_records_in_both_modes() {
    let head = cap_head(62_511);
    assert_eq!(head.len(), 67_100_032);
    assert_eq!(
        hex(&Sha256::digest(&head)),
        "9c635d8c46f73110f8681e039d1aacb3750029de3fe6e3fb7e8e574157566f59"
    );
    both_raw_modes(|hosted, mode| {
        let refused = begin_raw(hosted, &head, 1, 1, 1);
        assert!(
            matches!(
                refused,
                Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::BeginGraphLoad,
                    status: Status::INVALID,
                })
            ),
            "{mode}: the CPU's own RecordShape refusal, after the whole head arrived: {refused:?}"
        );
        assert!(!hosted.adapter.terminally_fenced());
    });
}

/// The cap head of the packet's recipe (contract 8.3; oracle `cap_head`).
fn cap_head(tail: usize) -> Vec<u8> {
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_execution_artifact::{
        ONNX_GRAPH_PASSES, OnnxGraphClass, OnnxGraphDimension, OnnxGraphField, OnnxGraphNode,
        OnnxGraphOperation, OnnxGraphPortRow, OnnxGraphRecord, OnnxGraphValue,
        onnx_graph_signature, onnx_graph_source_hash,
    };
    let profile = profile();
    let mut bound = [0_u64; 8];
    bound[0] = 1;
    let row = OnnxGraphPortRow {
        role: 1,
        pair: 0,
        dtype: 66,
        rank: 1,
        min: bound,
        max: bound,
        symbol: [0; 8],
        value_dependent: 0,
    };
    let signature = onnx_graph_signature(&[row; 32], &[row; 32]).expect("signature");
    let source_sha256: [u8; 32] = Sha256::digest(b"s3 synthetic source cap").into();
    let manifest = ExecutionManifest {
        profile: profile.clone(),
        model_snapshot_hash: onnx_graph_source_hash(source_sha256).expect("source"),
        binding_schema_id: "onnx-graph-weights".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: signature.clone(),
        schedule_class: 0,
        schedule_hash: ContentHash::new(
            SchemaId::new("tentaforge-execution-schedule", 1).expect("schema"),
            [0; 32],
        ),
        spans: Vec::new(),
        tensors: Vec::new(),
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived")
    .encode()
    .expect("manifest");
    let relu: [u8; 32] = (0..32)
        .map(|i| {
            u8::from_str_radix(
                &"30cbc2c9bff0c2e1a8ec303a2248efe165c0515cdc860f084e77308e747ec812"
                    [2 * i..2 * i + 2],
                16,
            )
            .expect("hex")
        })
        .collect::<Vec<_>>()
        .try_into()
        .expect("32");
    let first = (0..64_i64)
        .map(|k| OnnxGraphField::Ints(vec![k; 65_536]))
        .collect();
    let mut second: Vec<OnnxGraphField> = (0..63_i64)
        .map(|k| OnnxGraphField::Ints(vec![k + 64; 65_536]))
        .collect();
    second.push(OnnxGraphField::Ints(vec![127; tail]));
    OnnxGraphHead {
        variant: 0,
        signature,
        source_sha256,
        source_length: 1,
        operations: vec![OnnxGraphOperation {
            namespace: "onnx".to_owned(),
            name: "Relu".to_owned(),
            version: 6,
            schema: relu,
        }],
        records: vec![
            OnnxGraphRecord {
                operation: 0,
                fields: first,
            },
            OnnxGraphRecord {
                operation: 0,
                fields: second,
            },
        ],
        expressions: Vec::new(),
        values: vec![
            OnnxGraphValue {
                dtype: 66,
                dimensions: vec![OnnxGraphDimension::Static(1)],
            };
            64
        ],
        input_count: 32,
        weight_count: 0,
        nodes: (0..32_u32)
            .map(|k| OnnxGraphNode {
                operation: 0,
                record: u32::from(k != 0),
                operands: vec![k],
                results: vec![32 + k],
            })
            .collect(),
        inputs: vec![row; 32],
        outputs: (0..32).map(|k| (row, 32 + k)).collect(),
        state: Vec::new(),
        classes: vec![OnnxGraphClass::Exact; 32],
        manifest,
        bindings: Vec::new(),
        schema_table: profile.schema_ref.clone(),
        passes: ONNX_GRAPH_PASSES.to_vec(),
        specialisation: Vec::new(),
    }
    .encode()
}

// ---- C13: placement; C14: the host tier; C15: the registry --------------------------------------

#[test]
fn c13_a_two_seat_yunet_load_is_charged_to_the_byte_in_both_modes() {
    let bytes = yunet();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let page = hosted.granule();
        // The weights span, and per seat the plan's arena with the packed weights (CG1) and the
        // eight participants' staging scratch (CG2) beside it:
        // charged at the load, refunded at the release, to the byte.
        let seat = YUNET_PLAN_ARENA + YUNET_SCRATCH;
        let kept = 2 * YUNET_OUTPUT_STORAGE;
        let charged = 213_952_u64.div_ceil(page) * page + 2 * seat.div_ceil(page) * page + kept;
        if page == 4096 {
            assert_eq!(
                charged,
                26_431_488 + 2 * 581_632 + 2 * 537_696,
                "the packet's figure at a 4 KiB page, and two seats' staging scratch (the packed weights are \
                 one region a span since 2026-11-03, not part of a seat's arena)"
            );
        }
        // The process-wide worker pool is not a load's: serving charges it once at start-up
        // (`charge_worker_pool`), so the device ledger holds the load alone.
        let before = hosted.device_free();
        // What the plugin holds: the host's charge with the full span given back and the one packed region taken
        // instead. Every YuNet weight is a vector convolution's weight or bias, so the seal compacts the span to
        // nothing and the region (page-charged) stands in its place. The kept output storage is the host's, never the plugin's.
        let held =
            charged - kept - 213_952_u64.div_ceil(page) * page + YUNET_PACKED.div_ceil(page) * page;
        let charges = Arc::new(GraphCharges::new(AMPLE));
        for round in 0..2 {
            let mut session = hosted.session(Arc::clone(&charges));
            let graph = session
                .load_onnx(&source, &bytes, Vec::new(), 2, 1)
                .expect("loaded");
            assert_eq!(
                graph.kept_output_bytes(),
                kept,
                "{mode}: two seats of output storage kept, priced"
            );
            assert_eq!(graph.charged(), charged, "{mode}: the host's charge");
            assert_eq!(charges.charged(), charged, "{mode}: the account");
            drop(session);
            assert_eq!(
                before - hosted.device_free(),
                held,
                "{mode} round {round}: the CPU's device_free"
            );
            let mut session = hosted.session(Arc::clone(&charges));
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
            drop(session);
            assert_eq!(
                hosted.device_free(),
                before,
                "{mode} round {round}: back after the release"
            );
            assert_eq!(charges.charged(), 0, "{mode}");
        }
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// C14, with S4d's reservations: the construction is reserved before B1–B3 run, the charged span
/// is checked before the call, and the held part with the graph's worst run is checked after the
/// answer. Each limit is one byte below the next step's demand.
#[test]
fn c14_the_host_tier_refuses_before_the_call_and_after_the_answer() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let bytes = yunet();
    let before = hosted.device_free();
    let page = hosted.granule();
    let construction = tenta_serving::graph::construction_transient_bytes(&bytes);
    let span = 213_952_u64.div_ceil(page) * page;
    // Before B1–B3: the construction's reservation does not fit; nothing ran.
    let mut session = hosted.session(Arc::new(GraphCharges::new(construction - 1)));
    let refused = session
        .load_onnx(&source, &bytes, Vec::new(), 2, 1)
        .expect_err("refused");
    assert!(
        matches!(refused.cause, GraphSessionRefusal::HostTier(_)),
        "{:?}",
        refused.cause
    );
    assert!(refused.steps.is_empty(), "B1–B3 did not run");
    assert_eq!(refused.reserved_bytes(), 0);
    drop(refused);
    drop(session);
    // Before the call: the construction fits, the charged span beside it does not.
    let charges = Arc::new(GraphCharges::new(construction + span - 1));
    let mut session = hosted.session(Arc::clone(&charges));
    let refused = session
        .load_onnx(&source, &bytes, Vec::new(), 2, 1)
        .expect_err("refused");
    assert!(
        matches!(refused.cause, GraphSessionRefusal::HostTier(_)),
        "{:?}",
        refused.cause
    );
    assert!(refused.steps.contains(&GraphStep::Build));
    assert!(
        !refused.steps.contains(&GraphStep::Begin),
        "no begin was sent"
    );
    assert!(refused.construction.is_some() && refused.released_for_room.is_none());
    assert_eq!(
        (
            refused.reserved_bytes(),
            charges.retained(),
            charges.transient()
        ),
        (construction, construction, 0),
        "the failure keeps the construction, its reservation retained custody"
    );
    drop(refused);
    assert_eq!(
        (charges.retained(), charges.transient()),
        (0, 0),
        "given back with the construction"
    );
    drop(session);
    assert_eq!(
        hosted.device_free(),
        before,
        "no plugin call reserved anything"
    );
    // After the answer: the pre-call demand fits, the answered arena does not.
    let charges = Arc::new(GraphCharges::new(construction + span));
    let mut session = hosted.session(Arc::clone(&charges));
    let refused = session
        .load_onnx(&source, &bytes, Vec::new(), 2, 1)
        .expect_err("refused");
    assert!(
        matches!(refused.cause, GraphSessionRefusal::HostTier(_)),
        "{:?}",
        refused.cause
    );
    assert!(refused.steps.contains(&GraphStep::Begin));
    assert!(refused.second.is_none(), "the abort succeeded");
    assert!(
        refused.construction.is_some(),
        "the construction is retained"
    );
    drop(refused);
    drop(session);
    assert_eq!(
        (charges.charged(), charges.transient()),
        (0, 0),
        "nothing charged or reserved"
    );
    assert_eq!(hosted.device_free(), before, "the load was aborted");
    assert_eq!(
        tenta_backend_cpu::graph::arena_bytes_allocated(),
        0,
        "no arena was ever allocated"
    );
    assert!(loan.settle().is_ok(), "the original loan settles");
}

#[test]
fn c15_a_backend_without_the_realization_is_refused_before_any_plugin_call() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let before = hosted.device_free();
    let security = hosted.world.security;
    let mut session = GraphSession::open(
        &hosted.execution,
        &hosted.port,
        &hosted.device,
        security,
        "other",
        Arc::new(GraphCharges::new(AMPLE)),
    )
    .expect("a session");
    let bytes = yunet();
    let refused = session
        .load_onnx(&source, &bytes, Vec::new(), 1, 1)
        .expect_err("refused");
    assert!(
        matches!(&refused.cause, GraphSessionRefusal::NoRealization { backend, .. } if backend == "other"),
        "{:?}",
        refused.cause
    );
    assert!(
        !refused.steps.contains(&GraphStep::Capability),
        "no plugin call"
    );
    drop(session);
    assert_eq!(hosted.device_free(), before);
    assert!(loan.settle().is_ok(), "the original loan settles");
}

// ---- C16: the load kind --------------------------------------------------------------------------

#[test]
fn c16_decoder_words_on_a_graph_are_refused_by_the_host_and_by_the_cpu() {
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let head = fixture("cases/relu01_signed.head");
        let mut session = hosted.session(Arc::new(GraphCharges::new(AMPLE)));
        let graph = session
            .load_head(&source, &head, &[], 1, 1)
            .expect("loaded");
        let policy = WorkspacePolicyRepr {
            seats: 1,
            ..tenta_device::plugin::fixture::canonical_fixture_policy()
        };
        let attach = match hosted
            .port
            .try_begin_call(tenta_device::plugin::session::ModelOperation::AttachWorkspace)
            .expect("attach word")
        {
            tenta_device::plugin::session::ModelCall::AttachWorkspace(call) => {
                let mut prepared = call
                    .prepare(&source, hosted.world.security, graph.model(), &policy)
                    .expect("attach prepared");
                prepared
                    .check_authenticated_owner()
                    .expect("the actual owner");
                prepared.dispatch().settle_with(|answer| answer)
            }
            _ => panic!("the attach word"),
        };
        assert!(
            matches!(attach, Err(PluginRefusal::MalformedBuffer { .. })),
            "{mode}: attach_workspace on a graph"
        );
        let capacity = match hosted
            .port
            .try_begin_call(tenta_device::plugin::session::ModelOperation::GetWorkspaceCapacity)
            .expect("capacity word")
        {
            tenta_device::plugin::session::ModelCall::GetWorkspaceCapacity(call) => {
                let mut prepared = call
                    .prepare(&source, hosted.world.security, graph.workspace())
                    .expect("capacity prepared");
                prepared
                    .check_authenticated_owner()
                    .expect("the actual owner");
                prepared.dispatch().settle_with(|answer| answer)
            }
            _ => panic!("the capacity word"),
        };
        assert!(
            matches!(capacity, Err(PluginRefusal::MalformedBuffer { .. })),
            "{mode}: get_workspace_capacity on a graph"
        );
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
    // The CPU's own second line, called directly.
    let tables = tenta_backend_cpu::plugin::tables();
    let loads = tables
        .model_artifact_load
        .as_ref()
        .expect("valid")
        .expect("group 13");
    assert_eq!(
        (loads.attach_workspace.expect("present"))(
            tenta_device::plugin::repr::ModelHandle::NULL,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut()
        ),
        Status::UNSUPPORTED
    );
    assert_eq!(
        (loads.get_workspace_capacity.expect("present"))(
            tenta_device::plugin::repr::WorkspaceHandle::NULL,
            std::ptr::null(),
            std::ptr::null_mut()
        ),
        Status::INVALID
    );
}

// ---- custody of a stopped load (implementation review M-2, M-4; contract §10, §12) -------------

/// conv01's head and its two weights, with the first weight's first byte flipped when `corrupt`
/// is set (the plugin then refuses the write and the session aborts).
fn conv01(corrupt: bool) -> (Vec<u8>, Vec<Vec<u8>>) {
    let head = fixture("cases/conv01_dense_3x3_bias.head");
    let mut w = fixture("cases/conv01_dense_3x3_bias.w0");
    if corrupt {
        w[0] ^= 1;
    }
    (head, vec![w, fixture("cases/conv01_dense_3x3_bias.w1")])
}

/// A write refused by the plugin aborts the load, and the abort refunds the host charge: the
/// account holds nothing afterwards (review mutant M6).
#[test]
fn custody_an_aborted_load_refunds_its_host_charge_in_both_modes() {
    let (head, weights) = conv01(true);
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let free = hosted.device_free();
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let failure = session
            .load_head(&source, &head, &refs, 1, 1)
            .expect_err("refused");
        assert_eq!(
            plugin_status(&failure.cause),
            Some(Status::INVALID),
            "{mode}: {:?}",
            failure.cause
        );
        assert!(
            failure.steps.contains(&GraphStep::Recheck),
            "{mode}: charged first"
        );
        assert!(failure.second.is_none(), "{mode}: the abort succeeded");
        assert!(!failure.holds_a_load(), "{mode}: nothing left to abort");
        assert_eq!(
            charges.charged(),
            0,
            "{mode}: the abort refunded the charge"
        );
        drop(session);
        assert_eq!(
            hosted.device_free(),
            free,
            "{mode}: the backend gave it back"
        );
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// When the abort itself fails, the failure keeps the handles and the charge; a retry releases
/// the backend's reservation and refunds the charge.
#[test]
fn custody_a_failed_abort_keeps_the_handles_and_a_retry_releases_them() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let free = hosted.device_free();
    let (head, weights) = conv01(true);
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    host::inject_fault(tenta_backend_cpu::executor::CpuFault {
        busy_graph_aborts: 1,
        ..tenta_backend_cpu::executor::CpuFault::default()
    });
    let mut failure = session
        .load_head(&source, &head, &refs, 1, 1)
        .expect_err("refused");
    assert_eq!(
        plugin_status(&failure.cause),
        Some(Status::INVALID),
        "{:?}",
        failure.cause
    );
    assert_eq!(
        failure.second.as_ref().and_then(plugin_status),
        Some(Status::BUSY),
        "the abort failed: {:?}",
        failure.second
    );
    assert!(failure.holds_a_load(), "the handles are kept");
    assert!(
        charges.charged() > 0,
        "the charge stays held while the memory may be"
    );
    session
        .retry_abort(&source, &mut failure)
        .expect("the retried abort succeeds");
    assert!(!failure.holds_a_load());
    assert_eq!(charges.charged(), 0, "refunded after the retry");
    assert!(
        session.retry_abort(&source, &mut failure).is_ok(),
        "a second retry has nothing to do"
    );
    drop(session);
    host::clear_faults();
    assert_eq!(hosted.device_free(), free, "the reservation is released");
    assert!(loan.settle().is_ok(), "the original loan settles");
}

/// A panic in a host step after B1–B3 is caught into the failure with its payload; the handles
/// minted before it stay held, and a retry aborts them. The panic hook exists only with the
/// `fixture` feature.
#[cfg(feature = "fixture")]
#[test]
fn custody_a_host_step_panic_is_caught_and_its_load_is_retained() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let free = hosted.device_free();
    let (head, weights) = conv01(false);
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    for (step, charged) in [
        (GraphStep::Begin, false),
        (GraphStep::Recheck, true),
        (GraphStep::Write, true),
    ] {
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        session.panic_after(Some(step));
        let mut failure = session
            .load_head(&source, &head, &refs, 1, 1)
            .expect_err("stopped");
        assert!(
            matches!(failure.cause, GraphSessionRefusal::Panicked { after: Some(s) } if s == step),
            "{step:?}: {:?}",
            failure.cause
        );
        let payload = failure.panic.as_ref().expect("the payload is kept");
        assert_ne!(payload.view().address(), 0, "{step:?}: the raw payload");
        assert!(failure.holds_a_load(), "{step:?}: the handles are kept");
        assert_eq!(charges.charged() > 0, charged, "{step:?}: the charge");
        session.panic_after(None);
        session.retry_abort(&source, &mut failure).expect("aborted");
        assert_eq!(charges.charged(), 0, "{step:?}: refunded");
        drop(session);
        assert_eq!(hosted.device_free(), free, "{step:?}: released");
    }
    // Straight after B3, before any plugin call: the construction is kept, no load is held.
    let bytes = yunet();
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    session.panic_after(Some(GraphStep::Build));
    let failure = session
        .load_onnx(&source, &bytes, Vec::new(), 1, 1)
        .expect_err("stopped");
    assert!(
        matches!(
            failure.cause,
            GraphSessionRefusal::Panicked {
                after: Some(GraphStep::Build)
            }
        ),
        "{:?}",
        failure.cause
    );
    assert!(failure.panic.is_some(), "the payload is kept");
    assert!(failure.construction.is_some(), "the construction is kept");
    assert!(!failure.holds_a_load(), "no plugin call was made");
    assert_eq!(charges.charged(), 0);
    drop(session);
    assert_eq!(hosted.device_free(), free);
    assert!(loan.settle().is_ok(), "the original loan settles");
}

/// A release that stops after the workspace resumes at the model on a second call, and the
/// charge is refunded once.
#[test]
fn custody_a_release_stopped_halfway_resumes() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let free = hosted.device_free();
    let (head, weights) = conv01(false);
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    let graph = session
        .load_head(&source, &head, &refs, 1, 1)
        .expect("loaded");
    host::inject_fault(tenta_backend_cpu::executor::CpuFault {
        busy_graph_model_releases: 1,
        ..tenta_backend_cpu::executor::CpuFault::default()
    });
    let (graph, refusal) = session
        .release(&source, graph)
        .expect_err("the model release is busy");
    assert_eq!(plugin_status(&refusal), Some(Status::BUSY), "{refusal:?}");
    assert!(charges.charged() > 0, "nothing refunded yet");
    session
        .release(&source, *graph)
        .map_err(|(_, r)| r)
        .expect("the release resumes at the model");
    assert_eq!(charges.charged(), 0, "refunded once");
    drop(session);
    host::clear_faults();
    assert_eq!(hosted.device_free(), free, "released");
    assert!(loan.settle().is_ok(), "the original loan settles");
}

// ---- E3-6: copy ports write straight into the caller's buffers -------------------------------

/// relu01 re-signed with three outputs: the Relu result, the same result again (an output-to-output
/// copy) and the input (an input copy).
fn relu_with_copy_ports() -> Vec<u8> {
    use tenta_execution_artifact::{OnnxGraphPortRow, onnx_graph_signature};
    let mut head = decode(&fixture("cases/relu01_signed.head"));
    let (row, value) = head.outputs[0];
    let input_row = OnnxGraphPortRow {
        role: row.role,
        pair: row.pair,
        ..head.inputs[0]
    };
    head.outputs = vec![(row, value), (row, value), (input_row, 0)];
    let rows: Vec<OnnxGraphPortRow> = head.outputs.iter().map(|(r, _)| *r).collect();
    head.signature = onnx_graph_signature(&head.inputs, &rows).expect("signature");
    let mut manifest = ExecutionManifest::decode(&head.manifest).expect("manifest");
    manifest.binding_schema_hash = head.signature.clone();
    head.manifest = manifest
        .with_derived_hashes()
        .expect("derived")
        .encode()
        .expect("encoded");
    head.encode()
}

#[test]
fn copy_ports_write_straight_into_the_callers_buffers_in_both_modes() {
    let head = relu_with_copy_ports();
    let decoded = decode(&head);
    let input = fixture("cases/relu01_signed.in0");
    let expected = fixture("cases/relu01_signed.out0");
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = session
            .load_head(&source, &head, &[], 1, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        let row = decoded.inputs[0];
        let inputs = [HostTensor {
            dtype: row.dtype,
            dims: row.max[..row.rank as usize].to_vec(),
            bytes: input.clone(),
        }];
        let outputs = session.run_host(&source, &graph, 0, &inputs).expect("ran");
        assert_eq!(outputs.len(), 3, "{mode}");
        assert_eq!(canonical(&outputs[0]), expected, "{mode}: the result");
        assert_eq!(canonical(&outputs[1]), expected, "{mode}: the output copy");
        assert_eq!(canonical(&outputs[2]), input, "{mode}: the input copy");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// The CPU's second line checks every output's capacity before it writes anything (review
/// mutant M9): called directly with the third output one byte short, the run is refused and the
/// first two output buffers are untouched.
#[test]
fn a_short_output_is_refused_before_any_output_is_written() {
    use tenta_device::plugin::repr::{
        GraphOutputRepr, GraphRequestRepr, GraphTensorRepr, MutSliceRepr, SliceRepr,
    };
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let security = hosted.world.security;
    let head = relu_with_copy_ports();
    let decoded = decode(&head);
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    let graph = session
        .load_head(&source, &head, &[], 1, 1)
        .expect("loaded");
    let row = decoded.inputs[0];
    let input = fixture("cases/relu01_signed.in0");
    let len = input.len();
    let mut shape = [0_u64; 8];
    shape[..row.rank as usize].copy_from_slice(&row.max[..row.rank as usize]);
    let tensor = GraphTensorRepr {
        struct_size: std::mem::size_of::<GraphTensorRepr>(),
        port: 0,
        dtype: row.dtype,
        rank: row.rank,
        reserved: 0,
        shape,
        bytes: SliceRepr {
            ptr: input.as_ptr(),
            len,
        },
    };
    let mut buffers = [
        vec![0xAB_u8; len],
        vec![0xAB_u8; len],
        vec![0xAB_u8; len - 1],
    ];
    let mut outputs: Vec<GraphOutputRepr> = buffers
        .iter_mut()
        .enumerate()
        .map(|(port, buffer)| GraphOutputRepr {
            struct_size: std::mem::size_of::<GraphOutputRepr>(),
            port: port as u32,
            dtype: row.dtype,
            rank: 0,
            reserved: 0,
            shape: [0; 8],
            bytes: MutSliceRepr {
                ptr: buffer.as_mut_ptr(),
                len: buffer.len(),
            },
            written: 0,
        })
        .collect();
    let request = GraphRequestRepr {
        struct_size: std::mem::size_of::<GraphRequestRepr>(),
        inputs: SliceRepr {
            ptr: &raw const tensor,
            len: 1,
        },
        outputs: MutSliceRepr {
            ptr: outputs.as_mut_ptr(),
            len: outputs.len(),
        },
    };
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security,
        device_incarnation: graph.model().retained_owner().device_incarnation(),
        model: graph.model().handle(),
        workspace: graph.workspace().handle(),
        slot: 0,
        reserved: 0,
    };
    let tables = tenta_backend_cpu::plugin::tables();
    let api = tables
        .tensor_graph
        .as_ref()
        .expect("valid")
        .expect("group 21");
    let mut written = 0_u64;
    let status = (api.run_graph.expect("present"))(
        &raw const seat,
        SliceRepr {
            ptr: &raw const request,
            len: 1,
        },
        &raw mut written,
    );
    assert_eq!(status, Status::INVALID);
    drop(outputs);
    for (port, buffer) in buffers.iter().enumerate() {
        assert!(
            buffer.iter().all(|byte| *byte == 0xAB),
            "output {port} untouched"
        );
    }
    // Review LOW-2: two outputs that overlap are refused before anything is written.
    let mut shared = vec![0xAB_u8; 2 * len];
    let mut third = vec![0xAB_u8; len];
    let base = shared.as_mut_ptr();
    let mut overlapping: Vec<GraphOutputRepr> = [
        (base, len),
        (base.wrapping_add(len / 2), len),
        (third.as_mut_ptr(), len),
    ]
    .into_iter()
    .enumerate()
    .map(|(port, (ptr, len))| GraphOutputRepr {
        struct_size: std::mem::size_of::<GraphOutputRepr>(),
        port: port as u32,
        dtype: row.dtype,
        rank: 0,
        reserved: 0,
        shape: [0; 8],
        bytes: MutSliceRepr { ptr, len },
        written: 0,
    })
    .collect();
    let request = GraphRequestRepr {
        outputs: MutSliceRepr {
            ptr: overlapping.as_mut_ptr(),
            len: overlapping.len(),
        },
        ..request
    };
    let status = (api.run_graph.expect("present"))(
        &raw const seat,
        SliceRepr {
            ptr: &raw const request,
            len: 1,
        },
        &raw mut written,
    );
    assert_eq!(status, Status::INVALID, "overlapping outputs");
    drop(overlapping);
    assert!(shared.iter().chain(&third).all(|byte| *byte == 0xAB));
    session
        .release(&source, graph)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok(), "the original loan settles");
}

/// add02 widened so its one weight is 18,000,000 bytes (`[3, 1, 1_500_000]`): a span past the
/// plugin's 16 MiB chunk cap.
fn add_with_a_wide_weight() -> (Vec<u8>, Vec<u8>) {
    use tenta_execution_artifact::{OnnxGraphDimension, OnnxGraphPortRow, onnx_graph_signature};
    const K: u64 = 1_500_000;
    let mut head = decode(&fixture("cases/add02_channel_weight.head"));
    let wide = |dims: &[u64]| {
        dims.iter()
            .map(|d| OnnxGraphDimension::Static(*d))
            .collect()
    };
    head.values[0].dimensions = wide(&[1, 3, 1, K]);
    head.values[1].dimensions = wide(&[3, 1, K]);
    head.values[2].dimensions = wide(&[1, 3, 1, K]);
    let mut row = head.inputs[0];
    row.min[..4].copy_from_slice(&[1, 3, 1, K]);
    row.max[..4].copy_from_slice(&[1, 3, 1, K]);
    head.inputs[0] = row;
    head.outputs[0].0 = OnnxGraphPortRow {
        role: head.outputs[0].0.role,
        pair: head.outputs[0].0.pair,
        ..row
    };
    let rows = [head.outputs[0].0];
    head.signature = onnx_graph_signature(&head.inputs, &rows).expect("signature");
    let weight: Vec<u8> = (0..3 * K)
        .flat_map(|k| f32::from_bits(0x3f80_0000 | (k as u32 & 0xff)).to_le_bytes())
        .collect();
    let mut manifest = ExecutionManifest::decode(&head.manifest).expect("manifest");
    manifest.binding_schema_hash = head.signature.clone();
    manifest.spans[0].length = weight.len() as u64;
    manifest.tensors[0].dimensions = vec![3, 1, K];
    manifest.tensors[0].length = weight.len() as u64;
    manifest.tensors[0].chunks = chunk_leaves(&weight);
    head.manifest = manifest
        .with_derived_hashes()
        .expect("derived")
        .encode()
        .expect("encoded");
    (head.encode(), weight)
}

/// The plugin's own 16 MiB chunk cap (review mutant M8): the host refuses an oversized chunk
/// first, so the plugin is called directly. A 17 MiB chunk that is otherwise valid is refused;
/// the same bytes in a 16 MiB and a 1 MiB chunk are accepted.
#[test]
fn the_plugin_refuses_a_chunk_past_16_mib_on_its_own() {
    let _lock = host::plugin_lock();
    let mut hosted = RawHosted::in_process();
    let free = hosted.device_free();
    let (head, weight) = add_with_a_wide_weight();
    let answer = begin_raw(&mut hosted, &head, 1, 1, 1).expect("begun");
    let context = hosted.context(1);
    let tables = tenta_backend_cpu::plugin::tables();
    let loads = tables
        .model_artifact_load
        .as_ref()
        .expect("valid")
        .expect("group 13");
    let write = loads.write_model_chunk.expect("present");
    let mib = 1 << 20;
    let call = |offset: usize, bytes: &[u8]| {
        write(
            answer.load,
            &raw const context,
            0,
            offset as u64,
            tenta_device::plugin::repr::SliceRepr {
                ptr: bytes.as_ptr(),
                len: bytes.len(),
            },
            node(bytes),
        )
    };
    assert_eq!(
        call(0, &weight[..17 * mib]),
        Status::INVALID,
        "17 MiB in one chunk"
    );
    assert_eq!(call(0, &weight[..16 * mib]), Status::OK, "16 MiB");
    assert_eq!(
        call(16 * mib, &weight[16 * mib..17 * mib]),
        Status::OK,
        "the next MiB"
    );
    hosted
        .adapter
        .abort_model_load(answer.load, answer.workspace, &context)
        .expect("aborted");
    assert_eq!(hosted.device_free(), free);
}

#[path = "common/graph_host.rs"]
mod graph_host;
use graph_host::{Hosted, RunHost, both_modes as both_graph_modes};

#[test]
#[ignore = "the typed worker half, launched by the graph controls"]
fn typed_worker_main() {
    graph_host::worker_main();
}

fn raw_context(
    graph: &LoadedGraph,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
) -> ModelLoadContextRepr {
    let owner = graph.model().retained_owner();
    ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: owner.security(),
        device_incarnation: owner.device_incarnation(),
        source_operation: *source.context(),
    }
}

impl Hosted {
    fn device_free(&self) -> u64 {
        self.execution
            .placement_capabilities(&self.device)
            .expect("a report")
            .device_free
    }

    fn granule(&self) -> u64 {
        self.execution
            .placement_capabilities(&self.device)
            .expect("a report")
            .allocation_granule
    }

    /// Restarts the actual owner after each finite model-record batch.
    fn reopen(&mut self) {
        let worker =
            self.execution.hosting() == tenta_device::plugin::hosting::HostingMode::WorkerProcess;
        self.close();
        *self = if worker {
            Self::worker()
        } else {
            Self::in_process()
        };
    }
}

// ---- ABI 39: one weights span for several loads of one graph file -------------------------------

/// **The host table of equal span root hashes** (ADR-0013 amendment of 2026-11-01, section 3): a
/// second load of the same file, given the first beside it, calls `share_graph_weights`, writes no
/// chunk, is charged its arenas only, runs to the same bits, and the span is given back once —
/// with its last holder, whichever is released first — in both hosting modes.
#[test]
fn shared_weights_a_second_load_is_charged_its_arenas_only_and_the_span_once_in_both_modes() {
    let bytes = yunet();
    for owner_goes_first in [true, false] {
        both_graph_modes(|hosted, mode| {
            let loan = hosted.source();
            let source = loan.current().expect("the original operation");
            let page = hosted.granule();
            let seat = YUNET_PLAN_ARENA + YUNET_SCRATCH;
            let arenas = 2 * seat.div_ceil(page) * page;
            let span = 213_952_u64.div_ceil(page) * page;
            // each load keeps its own output storage, host memory beside its arenas
            let kept = 2 * YUNET_OUTPUT_STORAGE;
            let before = hosted.device_free();
            let charges = Arc::new(GraphCharges::new(AMPLE));
            let mut session = hosted.session(Arc::clone(&charges));
            let first = session
                .load_onnx(&source, &bytes, Vec::new(), 2, 1)
                .expect("loaded");
            assert!(!first.shares_weights(), "{mode}: nothing to share with yet");
            assert_eq!(first.charged(), span + arenas + kept, "{mode}");
            assert!(first.span_root().is_some(), "{mode}: the root is read");
            let second = session
                .load_onnx_beside(&source, &bytes, Vec::new(), 2, 1, &[&first])
                .expect("loaded beside the first");
            assert!(second.shares_weights(), "{mode}: the span is shared");
            assert_eq!(second.span_root(), first.span_root(), "{mode}");
            assert_eq!(
                second.charged(),
                arenas + kept,
                "{mode}: the arenas and its kept storage only"
            );
            assert_eq!(
                charges.charged(),
                span + 2 * (arenas + kept),
                "{mode}: span once"
            );
            assert_eq!(
                before - hosted.device_free(),
                span + 2 * arenas - span + YUNET_PACKED.div_ceil(page) * page,
                "{mode}: the plugin holds the packed region once (the span compacted away at the seal), not the span"
            );
            // A run on the sharing load answers the first load's bits.
            let inputs = signed_inputs(&first, 7);
            let a = session.run_host(&source, &first, 0, &inputs).expect("ran");
            let b = session
                .run_host(&source, &second, 0, &inputs)
                .expect("ran on the shared span");
            assert_eq!(digest(&a), digest(&b), "{mode}: the same bits");
            let (early, late) = if owner_goes_first {
                (first, second)
            } else {
                (second, first)
            };
            session
                .release(&source, early)
                .map_err(|(_, r)| r)
                .expect("released");
            assert_eq!(
                charges.charged(),
                span + arenas + kept,
                "{mode} owner first = {owner_goes_first}: the span stays charged while a holder lives"
            );
            // The remaining holder still runs on the span.
            let again = session
                .run_host(&source, &late, 0, &inputs)
                .expect("ran after the other holder left");
            assert_eq!(digest(&a), digest(&again), "{mode}");
            session
                .release(&source, late)
                .map_err(|(_, r)| r)
                .expect("released");
            assert_eq!(charges.charged(), 0, "{mode}: the last holder refunds it");
            assert_eq!(charges.fault(), None, "{mode}: no double release");
            drop(session);
            assert_eq!(hosted.device_free(), before, "{mode}: all given back");
            assert!(loan.settle().is_ok(), "the original loan settles");
        });
    }
}

/// A graph with another span root hash, a donor charged by another account and no graph beside
/// all load as before: charged in full, the span not shared.
#[test]
fn shared_weights_only_an_equal_root_on_the_same_account_shares() {
    let bytes = yunet();
    let (head, weights) = conv01(false);
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let yunet_graph = session
            .load_onnx(&source, &bytes, Vec::new(), 1, 1)
            .expect("loaded");
        // Another file: another root.
        let other = session
            .load_head_beside(&source, &head, &refs, 1, 1, &[&yunet_graph])
            .expect("loaded");
        assert!(!other.shares_weights(), "{mode}: another root");
        assert_ne!(other.span_root(), yunet_graph.span_root(), "{mode}");
        // The same file on another account: the donor's span is not this account's.
        let foreign = Arc::new(GraphCharges::new(AMPLE));
        let mut foreign_session = hosted.session(Arc::clone(&foreign));
        let alone = foreign_session
            .load_onnx_beside(&source, &bytes, Vec::new(), 1, 1, &[&yunet_graph])
            .expect("loaded");
        assert!(!alone.shares_weights(), "{mode}: another account");
        assert_eq!(alone.charged(), yunet_graph.charged(), "{mode}: in full");
        // No graph beside: the ordinary load.
        let plain = session
            .load_onnx_beside(&source, &bytes, Vec::new(), 1, 1, &[])
            .expect("loaded");
        assert!(!plain.shares_weights(), "{mode}");
        assert_eq!(plain.charged(), yunet_graph.charged(), "{mode}");
        for graph in [plain, other, yunet_graph] {
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        foreign_session
            .release(&source, alone)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!((charges.charged(), foreign.charged()), (0, 0), "{mode}");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// A sharing load stopped after its charge keeps its handles; the retry aborts it, refunds its
/// arenas only, and the donor still holds the span and runs.
#[cfg(feature = "fixture")]
#[test]
fn shared_weights_a_stopped_sharing_load_refunds_its_arenas_and_leaves_the_donor() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let free = hosted.device_free();
    let bytes = yunet();
    let charges = Arc::new(GraphCharges::new(AMPLE));
    let mut session = hosted.session(Arc::clone(&charges));
    let first = session
        .load_onnx(&source, &bytes, Vec::new(), 1, 1)
        .expect("loaded");
    let held = charges.charged();
    session.panic_after(Some(GraphStep::Recheck));
    let mut failure = session
        .load_onnx_beside(&source, &bytes, Vec::new(), 1, 1, &[&first])
        .expect_err("stopped after the charge");
    assert!(failure.holds_a_load());
    assert!(
        failure.steps.contains(&GraphStep::Share),
        "{:?}",
        failure.steps
    );
    assert!(charges.charged() > held, "the arenas are charged");
    session.panic_after(None);
    session.retry_abort(&source, &mut failure).expect("aborted");
    assert_eq!(charges.charged(), held, "only the donor's charge remains");
    let inputs = signed_inputs(&first, 3);
    session
        .run_host(&source, &first, 0, &inputs)
        .expect("the donor still runs");
    drop(failure);
    session
        .release(&source, first)
        .map_err(|(_, r)| r)
        .expect("released");
    assert_eq!(charges.charged(), 0);
    assert_eq!(charges.fault(), None);
    drop(session);
    assert_eq!(hosted.device_free(), free);
    assert!(loan.settle().is_ok(), "the original loan settles");
}

// ---- ArgMax and ReduceMax: the pick rule on the CPU plugin, the oracle of the device backends -------------------

fn pick_varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn pick_ld(number: u64, payload: &[u8]) -> Vec<u8> {
    [
        pick_varint(number << 3 | 2),
        pick_varint(payload.len() as u64),
        payload.to_vec(),
    ]
    .concat()
}

fn pick_vi(number: u64, value: u64) -> Vec<u8> {
    [pick_varint(number << 3), pick_varint(value)].concat()
}

fn pick_value_info(name: &str, dtype: u64, dims: &[u64]) -> Vec<u8> {
    let shape: Vec<u8> = dims
        .iter()
        .flat_map(|d| pick_ld(1, &pick_vi(1, *d)))
        .collect();
    let tensor_type = [pick_vi(1, dtype), pick_ld(2, &shape)].concat();
    [
        pick_ld(1, name.as_bytes()),
        pick_ld(2, &pick_ld(1, &tensor_type)),
    ]
    .concat()
}

/// An ONNX model (opset 13) with `ArgMax` over the last axis of `x` (`rows` x `last`) as `i`, and `ReduceMax` over it as `v`.
fn pick_model(rows: u64, last: u64) -> Vec<u8> {
    let int_attribute = |name: &str, value: i64| {
        [
            pick_ld(1, name.as_bytes()),
            pick_vi(3, value as u64),
            pick_vi(20, 2),
        ]
        .concat()
    };
    let ints_attribute = |name: &str, value: i64| {
        [
            pick_ld(1, name.as_bytes()),
            pick_vi(8, value as u64),
            pick_vi(20, 7),
        ]
        .concat()
    };
    let node = |op: &str, output: &str, attribute: Vec<u8>| {
        [
            pick_ld(1, b"x"),
            pick_ld(2, output.as_bytes()),
            pick_ld(3, op.as_bytes()),
            pick_ld(4, op.as_bytes()),
            pick_ld(5, &attribute),
        ]
        .concat()
    };
    let graph = [
        pick_ld(1, &node("ArgMax", "i", int_attribute("axis", -1))),
        pick_ld(1, &node("ReduceMax", "v", ints_attribute("axes", -1))),
        pick_ld(2, b"g"),
        pick_ld(11, &pick_value_info("x", 1, &[rows, last])),
        pick_ld(12, &pick_value_info("i", 7, &[rows, 1])),
        pick_ld(12, &pick_value_info("v", 1, &[rows, 1])),
    ]
    .concat();
    [
        pick_vi(1, 6),
        pick_ld(8, &[pick_ld(1, b""), pick_vi(2, 13)].concat()),
        pick_ld(7, &graph),
    ]
    .concat()
}

/// **ArgMax and ReduceMax run on the CPU plugin and answer `GreedyPickRepr::of_row` bit for bit, in both hosting modes**: the conformance
/// rows of each width as one tensor, the index an `int64` and the value an `f32`. This is the oracle the NVIDIA kernels were held to (and
/// the AMD and Apple backends will be): ties give the lowest index, a NaN never wins, a row of nothing but NaN gives 4294967295.
///
/// **Mutation.** Take the last of tied maxima or let a NaN win in the CPU kernel: a row below differs.
#[test]
fn the_picks_answer_the_rule_on_the_cpu_plugin_in_both_modes() {
    use tenta_device::plugin::repr::GreedyPickRepr;
    let rows = GreedyPickRepr::conformance_rows();
    let mut widths: Vec<usize> = rows.iter().map(|(row, _, _)| row.len()).collect();
    widths.sort_unstable();
    widths.dedup();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(charges);
        for width in &widths {
            let group: Vec<&(Vec<f32>, u32, u32)> = rows
                .iter()
                .filter(|(row, _, _)| row.len() == *width)
                .collect();
            let bytes = pick_model(group.len() as u64, *width as u64);
            let graph = session
                .load_onnx(&source, &bytes, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{mode} width {width}: {:?}", f.cause));
            let input: Vec<u8> = group
                .iter()
                .flat_map(|(row, _, _)| row.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            let inputs = [HostTensor {
                dtype: 66,
                dims: vec![group.len() as u64, *width as u64],
                bytes: input,
            }];
            let outputs = session
                .run_host(&source, &graph, 0, &inputs)
                .unwrap_or_else(|r| panic!("{mode} width {width}: {r:?}"));
            assert_eq!((outputs[0].dtype, outputs[1].dtype), (98, 66), "{mode}");
            assert_eq!(outputs[0].dims, [group.len() as u64, 1], "{mode}");
            for (r, (_, token, value)) in group.iter().enumerate() {
                let index =
                    u64::from_le_bytes(outputs[0].bytes[r * 8..r * 8 + 8].try_into().unwrap());
                assert_eq!(index, u64::from(*token), "{mode} width {width} row {r}");
                let bits =
                    u32::from_le_bytes(outputs[1].bytes[r * 4..r * 4 + 4].try_into().unwrap());
                assert_eq!(bits, *value, "{mode} width {width} row {r}");
            }
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

fn port_of<'a>(name: &'a str, tensor: &'a HostTensor) -> tenta_tensor_processors::GraphPort<'a> {
    use tenta_tensor_processors::PortElement;
    tenta_tensor_processors::GraphPort {
        name,
        element: if tensor.dtype == 98 {
            PortElement::I64
        } else {
            PortElement::F32
        },
        dims: &tensor.dims,
    }
}

/// An ONNX model (opset 11) whose only node is a `Softmax` over the last axis of `x` (`1 x steps x classes`), named `fetch_name_0` as the
/// recognizer's output is.
fn softmax_model(steps: u64, classes: u64) -> Vec<u8> {
    let node = [
        pick_ld(1, b"x"),
        pick_ld(2, b"fetch_name_0"),
        pick_ld(3, b"n0"),
        pick_ld(4, b"Softmax"),
        pick_ld(
            5,
            &[pick_ld(1, b"axis"), pick_vi(3, 2), pick_vi(20, 2)].concat(),
        ),
    ]
    .concat();
    let graph = [
        pick_ld(1, &node),
        pick_ld(2, b"g"),
        pick_ld(11, &pick_value_info("x", 1, &[1, steps, classes])),
        pick_ld(
            12,
            &pick_value_info("fetch_name_0", 1, &[1, steps, classes]),
        ),
    ]
    .concat();
    [
        pick_vi(1, 6),
        pick_ld(8, &[pick_ld(1, b""), pick_vi(2, 11)].concat()),
        pick_ld(7, &graph),
    ]
    .concat()
}

/// **A recognizer whose graph ends in the device pick decodes to the line the full softmax decodes to, bit for bit, on the CPU plugin in both
/// hosting modes**: the same model with and without the appended `ArgMax` and `ReduceMax` (`with_device_pick`), the pinned dictionary's 18,385
/// classes, steps of peaked logits with ties; `decode(probabilities)` and `decode_picks(ids, values)` give the same text and the same score bits.
///
/// **Mutation.** Append the pick to another axis, take the last of tied maxima in the CPU kernel, or read the values as the ids: the line differs.
#[test]
fn the_device_pick_decodes_to_the_line_the_probabilities_decode_to_in_both_modes() {
    use tenta_tensor_processors::pick_graph::with_device_pick;
    use tenta_tensor_processors::{
        PICK_IDS_PORT, PICK_VALUES_PORT, PortElement, RecognizerProfile,
    };
    let (steps, classes) = (24_u64, 18385_u64);
    let plain = softmax_model(steps, classes);
    let picked = with_device_pick(&plain, "fetch_name_0").expect("the pick is appended");
    let profile = RecognizerProfile::ppocrv5().expect("the pinned dictionary");
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut logits: Vec<f32> = Vec::new();
    for step in 0..steps {
        let peak = if step % 3 == 0 {
            0
        } else {
            2 + (next() % 4000) as usize
        };
        for class in 0..classes as usize {
            let mut v = (next() >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 10.0;
            if class == peak || (step % 5 == 1 && class == peak + 7) {
                v = 4.0;
            }
            logits.push(v);
        }
    }
    let input: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(charges);
        let inputs = [HostTensor {
            dtype: 66,
            dims: vec![1, steps, classes],
            bytes: input.clone(),
        }];
        let graph = session
            .load_onnx(&source, &plain, Vec::new(), 1, 1)
            .unwrap_or_else(|f| {
                panic!(
                    "{mode}: {:?} {:?}",
                    f.cause,
                    f.construction.as_ref().map(|c| format!("{:?}", c.cause()))
                )
            });
        let full = session.run_host(&source, &graph, 0, &inputs).expect("ran");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        let graph = session
            .load_onnx(&source, &picked, Vec::new(), 1, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        let pick = session.run_host(&source, &graph, 0, &inputs).expect("ran");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!(pick.len(), 2, "{mode}");
        assert_eq!((pick[0].dtype, pick[1].dtype), (98, 66), "{mode}");
        assert_eq!(pick[0].dims, [1, steps, 1], "{mode}");
        let from_rows = profile
            .bind(
                &[tenta_tensor_processors::GraphPort {
                    name: "fetch_name_0",
                    element: PortElement::F32,
                    dims: &full[0].dims,
                }],
                Some(0.0),
            )
            .expect("bound")
            .decode(&full[0].bytes)
            .expect("decoded");
        let from_picks = profile
            .bind_picks(
                &[
                    port_of(PICK_IDS_PORT, &pick[0]),
                    port_of(PICK_VALUES_PORT, &pick[1]),
                ],
                Some(0.0),
            )
            .expect("bound")
            .decode_picks(&pick[0].bytes, &pick[1].bytes)
            .expect("decoded");
        assert!(from_rows.text.is_some(), "{mode}: the logits say something");
        assert_eq!(from_rows.text, from_picks.text, "{mode}");
        assert_eq!(
            from_rows.score.map(f32::to_bits),
            from_picks.score.map(f32::to_bits),
            "{mode}"
        );
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **A backend that does not realize the picks refuses a model that has them, by the operation's name and before any plugin call**: the
/// recognizer's graph ends in `ArgMax` and `ReduceMax`, and a backend id the registry lists no rule of them for (any backend that has not declared
/// the operations) is refused `NoRealization { operation: "onnx/ArgMax/11", .. }`; the load never silently takes the full softmax instead.
///
/// **Mutation.** Skip the realization check for the pick entries, or fall back to the unpatched model: the load is not refused, or not by this name.
#[test]
fn a_backend_without_the_picks_refuses_the_model_by_name_before_any_plugin_call() {
    let _lock = host::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the original operation");
    let before = hosted.device_free();
    let security = hosted.world.security;
    let mut session = GraphSession::open(
        &hosted.execution,
        &hosted.port,
        &hosted.device,
        security,
        "a-backend-without-the-picks",
        Arc::new(GraphCharges::new(AMPLE)),
    )
    .expect("a session");
    let model = pick_model(2, 8);
    let refused = session
        .load_onnx(&source, &model, Vec::new(), 1, 1)
        .expect_err("refused");
    assert!(
        matches!(&refused.cause, GraphSessionRefusal::NoRealization { operation, backend }
            if operation == "onnx/ArgMax/11" && backend == "a-backend-without-the-picks"),
        "{:?}",
        refused.cause
    );
    assert!(
        !refused.steps.contains(&GraphStep::Capability),
        "no plugin call"
    );
    drop(session);
    assert_eq!(hosted.device_free(), before);
    assert!(loan.settle().is_ok(), "the original loan settles");
}

/// **A session loads and releases a hundred graphs**: a released load gives its place back, so the count of loads a session makes over its life
/// is not bounded by the host adapter's tables. (Fails today at the 65th load: `MalformedBuffer` at `BeginGraphLoad`, hosting.rs:2704.)
#[test]
fn a_session_loads_and_releases_a_hundred_graphs_in_both_modes() {
    let head = fixture("cases/relu01_signed.head");
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        for n in 0..100 {
            let graph = session
                .load_head(&source, &head, &[], 1, 1)
                .unwrap_or_else(|f| panic!("{mode}: load {n}: {:?}", f.cause));
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .unwrap_or_else(|r| panic!("{mode}: release {n}: {r:?}"));
        }
        assert_eq!(charges.charged(), 0, "{mode}: nothing stays charged");
        drop(session);
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **Graph loads reclaim their released predecessors, and 64 loads that are not released still refuse the 65th, in both hosting modes**: a hundred
/// loads begun and aborted one after another; then 64 held live refuse the next with the same refusal as before; ending one makes room for it; the
/// handles of a reclaimed load answer `ALREADY_RELEASED` to the caller that held them (its abort replays `Ok`, its workspace was released) and are
/// never the handles of a later load.
///
/// **Mutation.** Reclaim a live load, forget a reclaimed handle at once, or let a later load take a reclaimed handle: a case below differs.
#[test]
fn graph_loads_reclaim_released_ones_and_sixty_four_live_ones_refuse_the_next_in_both_modes() {
    let head = fixture("cases/relu01_signed.head");
    both_raw_modes(|hosted, mode| {
        let mut first = None;
        for nonce in 1..=100_u64 {
            let answer = begin_raw(hosted, &head, 1, 1, nonce)
                .unwrap_or_else(|e| panic!("{mode}: load {nonce}: {e:?}"));
            let context = hosted.context(nonce);
            hosted
                .adapter
                .abort_model_load(answer.load, answer.workspace, &context)
                .unwrap_or_else(|e| panic!("{mode}: abort {nonce}: {e:?}"));
            first.get_or_insert((answer, nonce));
        }
        let (stale, stale_nonce) = first.expect("a first load");
        let mut live = Vec::new();
        for nonce in 101..=164_u64 {
            live.push((
                begin_raw(hosted, &head, 1, 1, nonce)
                    .unwrap_or_else(|e| panic!("{mode}: live {nonce}: {e:?}")),
                nonce,
            ));
        }
        assert!(
            matches!(
                begin_raw(hosted, &head, 1, 1, 165),
                Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::BeginGraphLoad
                })
            ),
            "{mode}: sixty-four live loads refuse the next"
        );
        let (ended, ended_nonce) = live.remove(0);
        let context = hosted.context(ended_nonce);
        hosted
            .adapter
            .abort_model_load(ended.load, ended.workspace, &context)
            .expect("aborted");
        let newest = begin_raw(hosted, &head, 1, 1, 165).expect("a place once one is ended");
        let context = hosted.context(stale_nonce);
        hosted
            .adapter
            .abort_model_load(stale.load, stale.workspace, &context)
            .unwrap_or_else(|e| {
                panic!("{mode}: a reclaimed aborted load replays its abort: {e:?}")
            });
        let released = hosted.adapter.release_workspace(stale.workspace, &context);
        assert!(
            matches!(
                &released,
                Err(PluginRefusal::PluginRefused {
                    status: Status::ALREADY_RELEASED,
                    ..
                })
            ),
            "{mode}: {released:?}"
        );
        for (answer, _) in live.iter().chain([&(newest, 165)]) {
            assert_ne!(answer.load, stale.load, "{mode}");
            assert_ne!(answer.workspace, stale.workspace, "{mode}");
        }
        // a live load is untouched by all of it
        let (kept, kept_nonce) = &live[0];
        let context = hosted.context(*kept_nonce);
        hosted
            .adapter
            .abort_model_load(kept.load, kept.workspace, &context)
            .expect("a live load still aborts");
    });
}

/// **A graph given a byte input answers the float graph's bytes, on the CPU plugin in both hosting modes** (ADR-0045 amendment of 2026-11-30, the
/// byte input): YuNet's graph as the file has it, fed the profile stage's normalised tensor of a canvas, and the same graph edited by
/// `with_byte_input`, fed the canvas's bytes as three planes. The constants are PP-OCR detection's (a divisor, a mean and a standard deviation
/// a channel), so every one of the four added nodes changes the values. The outputs are equal bit for bit for two canvases, which differ from one
/// another. The edited graph's port is the byte (dtype 100); a table that takes no byte port refuses it by the port (`PortDtype`), the CPU's admits it.
///
/// **Mutation.** Give the CPU's `Cast` the bool's answer (0 or 1) for a byte, swap the mean and the standard deviation in the edit, or admit a
/// byte port on the shared GPU table: an assertion fails.
#[test]
fn a_byte_input_graph_answers_the_float_graphs_bytes_in_both_modes() {
    use tenta_backend_cpu::graph::CPU_GRAPH_REALIZATIONS;
    use tenta_schedule::graph::{GPU_F32_REALIZATIONS, GraphRefusal, admit};
    use tenta_tensor_processors::byte_graph::with_byte_input;
    use tenta_tensor_processors::normalise::{ChannelOrder, NormaliseSpec, normalise};
    let spec = NormaliseSpec {
        divisor: 255.0,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        order: ChannelOrder::Rgb,
    };
    let plain = yunet();
    let edited = with_byte_input(&plain, &spec).expect("YuNet takes a byte input");
    // admission by the port's dtype
    let mut construction = prepare_onnx_graph(&edited, Vec::new(), &OnnxGraphAllowance::DEFAULT)
        .expect("the edited source admits");
    build_onnx_graph(&mut construction).expect("B3 builds");
    let artifact = construction.result().expect("the completed artifact");
    let version = artifact.profile().version;
    let (head, _) = decode_onnx_graph_head(
        artifact.head(),
        artifact.profile(),
        &OnnxGraphParseLimits::FIXED,
    )
    .expect("the head decodes");
    assert_eq!(
        admit(version, &head, &GPU_F32_REALIZATIONS, 1).err(),
        Some(GraphRefusal::PortDtype { port: 0 }),
        "a table that takes no byte port refuses the graph by its port"
    );
    assert!(admit(version, &head, &CPU_GRAPH_REALIZATIONS, 1).is_ok());
    let side = 640_usize;
    let canvases: Vec<Vec<u8>> = [11_u64, 12]
        .iter()
        .map(|seed| {
            splitmix(*seed, side * side * 3)
                .into_iter()
                .map(|z| (z >> 56) as u8)
                .collect()
        })
        .collect();
    both_graph_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the original operation");
        let charges = Arc::new(GraphCharges::new(AMPLE));
        let mut session = hosted.session(Arc::clone(&charges));
        let mut answers: Vec<Vec<Vec<HostTensor>>> = Vec::new();
        for (bytes, byte_input) in [(&plain, false), (&edited, true)] {
            let graph = session
                .load_onnx(&source, bytes, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
            let port = graph.inputs()[0];
            assert_eq!(port.dtype, if byte_input { 100 } else { 66 }, "{mode}");
            let dims: Vec<u64> = port.max[..port.rank as usize].to_vec();
            assert_eq!(dims, [1, 3, side as u64, side as u64], "{mode}");
            let mut of_graph = Vec::new();
            for canvas in &canvases {
                let tensor = if byte_input {
                    // three planes of the canvas's bytes, in the canvas's own channel order
                    (0..3)
                        .flat_map(|c| canvas.iter().skip(c).step_by(3).copied())
                        .collect()
                } else {
                    normalise(canvas, ChannelOrder::Rgb, side, side, &spec).expect("a canvas")
                };
                let inputs = [HostTensor {
                    dtype: port.dtype,
                    dims: dims.clone(),
                    bytes: tensor,
                }];
                of_graph.push(
                    session
                        .run_host(&source, &graph, 0, &inputs)
                        .unwrap_or_else(|r| panic!("{mode}: {r:?}")),
                );
            }
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
            answers.push(of_graph);
        }
        let bytes_of = |outputs: &[HostTensor]| -> Vec<(u32, Vec<u64>, Vec<u8>)> {
            outputs
                .iter()
                .map(|o| (o.dtype, o.dims.clone(), o.bytes.clone()))
                .collect()
        };
        for (canvas, (float, byte)) in answers[0].iter().zip(&answers[1]).enumerate() {
            assert!(!float.is_empty(), "{mode}");
            assert_eq!(
                bytes_of(byte),
                bytes_of(float),
                "{mode} canvas {canvas}: the byte input answers the float input's bytes"
            );
        }
        assert_eq!(answers[0].len(), canvases.len(), "{mode}");
        assert_eq!(answers[1].len(), canvases.len(), "{mode}");
        assert_ne!(
            bytes_of(&answers[0][0]),
            bytes_of(&answers[0][1]),
            "{mode}: the canvases answer differently"
        );
        assert_eq!(charges.charged(), 0, "{mode}: every charge came back");
        assert!(loan.settle().is_ok(), "the original loan settles");
    });
}

/// **A byte is read from an input port alone, and the port rule is about the ports a node reads** (ADR-0045 amendment of 2026-11-30, the byte
/// input, decisions 5 and 6). A weight of bytes read by a `Cast` is refused by the head builder, as it was before a port of bytes was taken; a
/// graph with an input port of another dtype that no node reads is admitted on the shared GPU table, as it was before the table named its ports.
///
/// **Mutation.** Take a byte operand of `Cast` from any value in the head builder, or hold every port to the table's dtypes in the admission:
/// an assertion fails.
#[test]
fn a_byte_is_an_input_ports_alone_and_an_unread_port_is_not_held_to_the_table() {
    use tenta_schedule::graph::{GPU_F32_REALIZATIONS, admit};
    let (float, int32, uint8) = (1_u64, 6_u64, 2_u64);
    let node = |op: &str, inputs: &[&str], output: &str, attributes: &[Vec<u8>]| {
        let mut body: Vec<u8> = inputs
            .iter()
            .flat_map(|name| pick_ld(1, name.as_bytes()))
            .collect();
        body.extend(pick_ld(2, output.as_bytes()));
        body.extend(pick_ld(3, output.as_bytes()));
        body.extend(pick_ld(4, op.as_bytes()));
        body.extend(attributes.iter().flat_map(|a| pick_ld(5, a)));
        body
    };
    let model = |nodes: &[Vec<u8>], weights: &[Vec<u8>], inputs: &[Vec<u8>]| {
        let mut graph: Vec<u8> = nodes.iter().flat_map(|n| pick_ld(1, n)).collect();
        graph.extend(pick_ld(2, b"g"));
        graph.extend(weights.iter().flat_map(|w| pick_ld(5, w)));
        graph.extend(inputs.iter().flat_map(|i| pick_ld(11, i)));
        graph.extend(pick_ld(12, &pick_value_info("y", float, &[1, 4])));
        [
            pick_vi(1, 6),
            pick_ld(8, &[pick_ld(1, b""), pick_vi(2, 11)].concat()),
            pick_ld(7, &graph),
        ]
        .concat()
    };
    let to_float = [pick_ld(1, b"to"), pick_vi(3, 1), pick_vi(20, 2)].concat();
    // a weight of four bytes, cast and added to the input
    let bytes_weight = [
        pick_vi(1, 1),
        pick_vi(1, 4),
        pick_vi(2, uint8),
        pick_ld(8, b"b"),
        pick_ld(9, &[1, 2, 3, 4]),
    ]
    .concat();
    let weight_cast = model(
        &[
            node("Cast", &["b"], "bf", std::slice::from_ref(&to_float)),
            node("Add", &["x", "bf"], "y", &[]),
        ],
        &[bytes_weight],
        &[pick_value_info("x", float, &[1, 4])],
    );
    let refusal = match prepare_onnx_graph(&weight_cast, Vec::new(), &OnnxGraphAllowance::DEFAULT) {
        Err(refusal) => format!("{refusal:?}"),
        Ok(mut construction) => {
            build_onnx_graph(&mut construction).expect_err("a weight of bytes has no reader");
            format!("{:?}", construction.cause())
        }
    };
    assert!(refusal.contains("ElementType"), "{refusal}");
    // the same graph with the bytes as an input port builds: the refusal above is the weight's
    let port_cast = model(
        &[
            node("Cast", &["b"], "bf", std::slice::from_ref(&to_float)),
            node("Add", &["x", "bf"], "y", &[]),
        ],
        &[],
        &[
            pick_value_info("x", float, &[1, 4]),
            pick_value_info("b", uint8, &[1, 4]),
        ],
    );
    let admitted_on_gpu = |bytes: &[u8]| {
        let mut construction = prepare_onnx_graph(bytes, Vec::new(), &OnnxGraphAllowance::DEFAULT)
            .expect("the source admits");
        build_onnx_graph(&mut construction).expect("B3 builds");
        let artifact = construction.result().expect("the completed artifact");
        let (head, _) = decode_onnx_graph_head(
            artifact.head(),
            artifact.profile(),
            &OnnxGraphParseLimits::FIXED,
        )
        .expect("the head decodes");
        admit(artifact.profile().version, &head, &GPU_F32_REALIZATIONS, 1).map(|_| ())
    };
    assert_eq!(
        admitted_on_gpu(&port_cast).err(),
        Some(tenta_schedule::graph::GraphRefusal::PortDtype { port: 1 }),
        "a port of bytes a node reads is refused by its port"
    );
    // an input port of another dtype that no node reads
    let unread = model(
        &[node("Relu", &["x"], "y", &[])],
        &[],
        &[
            pick_value_info("x", float, &[1, 4]),
            pick_value_info("lengths", int32, &[1, 4]),
        ],
    );
    assert!(
        admitted_on_gpu(&unread).is_ok(),
        "a port no node reads is not held to the table: {:?}",
        admitted_on_gpu(&unread)
    );
}
