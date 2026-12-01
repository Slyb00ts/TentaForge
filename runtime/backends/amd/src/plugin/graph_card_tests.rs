// =============================================================================
// File: graph_card_tests.rs
// Description: The on-card S6-AMD-2 controls (TF-P02-080): YuNet and the S3/S6 corpora through
//              GraphSession on the R9700, in this process and in a worker process, against the CPU
//              reference. Every test opens /dev/kfd (directly or through its worker) and is ignored
//              by the gate; run one GPU process at a time, under the card's lock.
// Example: cargo test -p tenta-backend-amd
//          --lib plugin::graph_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **One GPU process at a time.** A control runs in the one hosting mode `TF_GRAPH_HOSTING` names
//! (`in-process`, the default, or `worker`), so each mode is its own test process: in the worker
//! mode the parent never opens the card — it builds the typed host and reaches the plugin over the
//! bridge — and the worker it re-executes from this binary is the only GPU process. Hosting
//! equivalence (C5) compares the digests the two runs print.

use super::graph_tests::{decode, s3, unpack};
use crate::emitter::graph_program::GraphKernel;
use crate::plugin::executor;
use crate::plugin::graph;
use crate::plugin::hosting;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tenta_device::plugin::bridge::{BridgeClient, WorkerAdapterInput, WorkerServeBody};
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::SourceOperationContext;
use tenta_device::plugin::session::{
    BackendFront, DeviceFront, EventRetentionPolicy, ExecutionFront, ModelPort,
    TrustedExecutionHost, TrustedSessionTransport,
};
use tenta_device::plugin::{
    OriginalSourceParent, OriginalSourceParentConstruction, SourceOperationLoan,
    StartupConstruction,
};
use tenta_execution_artifact::OnnxGraphHead;
use tenta_reference::onnx::{DTYPE_F32, ReferenceTensor, run_onnx_graph};
use tenta_serving::graph::{GraphSession, GraphSessionRefusal, HostTensor, LoadedGraph};
use tenta_serving::graph_charges::{GraphAccountLimits, GraphCharges};

const WORKER_PORT: &str = "TF_S6_AMD_GRAPH_WORKER_PORT";
const WORKER_GENERATION: &str = "TF_S6_AMD_GRAPH_WORKER_GENERATION";
/// An account limit no test load reaches.
const UNREACHED_LIMIT: u64 = 1 << 40;
/// The realization id GraphSession checks the registry under (S6-A).
const REALIZATION: &str = "amd-gfx1201";

// ---- hosting -----------------------------------------------------------------------------------

/// The card this process (or its worker) runs on: the selected one.
fn world() -> super::AmdWorld {
    let device = crate::discovery::Device::selected();
    super::AmdWorld::on(device).expect("the card is on this host")
}

/// The AMD plugin behind the typed host, in this process or in a worker.
struct Hosted {
    execution: ExecutionFront,
    port: ModelPort,
    device: DeviceFront,
    security: tenta_device::plugin::repr::SecurityEnvelope,
    parent: OriginalSourceParent<()>,
    backend: BackendFront,
    owner: TrustedExecutionHost,
    worker: Option<Child>,
    closed: bool,
}

impl Hosted {
    fn in_process() -> Self {
        executor::reset();
        let adapter = hosting::in_process_adapter(1).expect("the AMD plugin hosts");
        Self::open(Box::new(adapter), None, None)
    }

    fn worker() -> Self {
        let mut registry = AdapterRegistry::new();
        let generation = hosting::register(&mut registry, &crate::plugin::tables::tables())
            .expect("the backend registers")
            .generation();
        let (child, stream) = start_worker(generation).expect("an OS worker process");
        let bootstrap = stream
            .try_clone()
            .expect("the same socket for the bootstrap");
        Self::open(
            Box::new(BridgeClient::new(stream, generation)),
            Some(child),
            Some(bootstrap),
        )
    }

    fn open(
        adapter: Box<dyn TrustedSessionTransport>,
        worker: Option<Child>,
        mut bootstrap: Option<TcpStream>,
    ) -> Self {
        let generation = adapter.generation();
        let policy = EventRetentionPolicy::new(NonZeroUsize::new(4096).expect("nonzero"));
        let owner =
            TrustedExecutionHost::from_owned(adapter, generation, policy).expect("the session");
        let execution = owner.execution();
        let port = owner.model_port();
        let mut startup = StartupConstruction::holding();
        startup.acquire_process_entry_channel();
        let construction = OriginalSourceParentConstruction::holding(startup, vec![()]);
        let parent = construction
            .complete_unenforced(&port)
            .unwrap_or_else(|cause| panic!("the fixture parent: {:?}", cause.cause()));
        if let Some(stream) = bootstrap.as_mut() {
            let context = parent
                .fixture_installation_context()
                .expect("the installation context");
            for word in [
                context.endpoint_id,
                context.parent_incarnation,
                context.transport_incarnation,
            ] {
                stream.write_all(&word.to_le_bytes()).expect("bootstrap");
            }
        }
        let world = world();
        let backend = execution
            .create(world.create_info(u32::try_from(generation).expect("generation")))
            .expect("created");
        let device = execution
            .open_device(&backend, world.physical_device, world.security)
            .expect("opened");
        if worker.is_none() {
            parent
                .install_device(&port, &device)
                .expect("the device installation");
        }
        parent.publish(&port, &[&device]).expect("published");
        parent
            .admit_row(0, &port, &device, world.security)
            .expect("the device row");
        Self {
            execution,
            port,
            device,
            security: world.security,
            parent,
            backend,
            owner,
            worker,
            closed: false,
        }
    }

    fn session(&self, charges: Arc<GraphCharges>) -> GraphSession<'_> {
        GraphSession::open(
            &self.execution,
            &self.port,
            &self.device,
            self.security,
            REALIZATION,
            charges,
        )
        .expect("a graph session")
    }

    fn source(&self) -> SourceOperationLoan<()> {
        self.parent.issue(0).expect("the source loan")
    }

    fn device_free(&self) -> u64 {
        self.execution
            .placement_capabilities(&self.device)
            .expect("a report")
            .device_free
    }

    fn close(&mut self) {
        self.parent.retire_row(0).expect("the row retires");
        self.execution
            .close_device(&self.device)
            .expect("the device closes");
        self.execution.destroy(&self.backend).expect("destroyed");
        self.owner.shutdown().expect("the session closes");
        if let Some(mut child) = self.worker.take() {
            assert!(child.wait().expect("the worker exits").success());
        }
        self.closed = true;
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        if !self.closed && !thread::panicking() && !self.execution.terminally_fenced() {
            self.close();
        }
        if let Some(mut child) = self.worker.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// The hosting mode this test process runs its control in: `TF_GRAPH_HOSTING`, refused rather
/// than guessed when it names neither mode.
fn hosting_mode() -> &'static str {
    match env::var("TF_GRAPH_HOSTING").as_deref() {
        Err(env::VarError::NotPresent) | Ok("in-process") => "in-process",
        Ok("worker") => "worker",
        other => panic!("TF_GRAPH_HOSTING={other:?} names neither in-process nor worker"),
    }
}

/// Runs `body` in the hosting mode of this process ([`hosting_mode`]).
fn both_modes(mut body: impl FnMut(&mut Hosted, &str)) {
    let _lock = executor::plugin_lock();
    let mode = hosting_mode();
    let mut hosted = if mode == "worker" {
        Hosted::worker()
    } else {
        Hosted::in_process()
    };
    body(&mut hosted, mode);
}

fn start_worker(generation: u64) -> std::io::Result<(Child, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = Command::new(env::current_exe()?)
        .args([
            "--exact",
            "plugin::graph_card_tests::worker_main",
            "--ignored",
            "--nocapture",
        ])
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
                stream.set_nodelay(true)?;
                return Ok((child, stream));
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            return Err(std::io::Error::other("the worker did not connect"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// **The worker half**, re-executed from this binary by [`start_worker`]; the GPU process of a
/// worker-mode control.
#[test]
#[ignore = "the worker half of the on-card graph controls, started by them with TF_S6_AMD_GRAPH_WORKER_PORT and TF_S6_AMD_GRAPH_WORKER_GENERATION set; run alone (or in an --ignored sweep) it fails at its first line, which is expected"]
fn worker_main() {
    let port = env::var(WORKER_PORT).expect("worker port");
    let generation: u64 = env::var(WORKER_GENERATION)
        .expect("worker generation")
        .parse()
        .expect("generation");
    let mut stream = TcpStream::connect(format!("127.0.0.1:{port}")).expect("the worker socket");
    stream.set_nodelay(true).expect("no delay");
    let mut words = [0_u64; 3];
    for word in &mut words {
        let mut bytes = [0; 8];
        stream.read_exact(&mut bytes).expect("bootstrap");
        *word = u64::from_le_bytes(bytes);
    }
    executor::reset();
    let mut original = WorkerServeBody::holding(WorkerAdapterInput::Construct, stream, generation);
    original
        .associate_fixture_source_registration(&SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: words[0],
            parent_incarnation: words[1],
            transport_incarnation: words[2],
            row_id: 0,
            row_incarnation: 0,
            operation_nonce: 0,
        })
        .expect("the worker's fixture lease");
    let mut original = std::pin::pin!(original);
    let exit = hosting::serve_worker(original.as_mut());
    std::process::exit(WorkerProcessStatus::of_exit(&exit).code());
}

// ---- runs and values ---------------------------------------------------------------------------

fn run_host(
    session: &mut GraphSession<'_>,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    graph: &LoadedGraph,
    slot: u32,
    inputs: &[HostTensor],
) -> Result<Vec<HostTensor>, GraphSessionRefusal> {
    let views: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(index, tensor)| tensor.view(u32::try_from(index).expect("port")))
        .collect();
    session
        .run(source, graph, slot, &views)
        .map(|answer| answer.outputs)
}

/// SplitMix64, as the S3 corpus defines it.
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
        .map(|z| (((z >> 40) as i64 - (1 << 23)) as f32) / 65536.0)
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

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

fn same(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// The spacing of binary32 at `|value|`: `2⁻¹⁴⁹` below the normal range.
fn ulp(value: f32) -> f64 {
    let magnitude = value.abs();
    if magnitude < f32::MIN_POSITIVE {
        return 2_f64.powi(-149);
    }
    f64::from(f32::from_bits(magnitude.to_bits() + 1)) - f64::from(magnitude)
}

/// `ulp4-or-flush` (S3 §9): within four ulp of the reference, or `+0` where `|y_ref| < 2⁻¹²⁶`.
fn ulp4_or_flush(y: f32, r: f32) -> bool {
    if y.is_nan() || r.is_nan() {
        return y.is_nan() && r.is_nan();
    }
    if y == 0.0 && f64::from(r.abs()) < 2_f64.powi(-126) {
        return true;
    }
    (f64::from(y) - f64::from(r)).abs() <= 4.0 * ulp(r)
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
        for word in tensor.bytes.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*word);
            hasher.update(if v.is_nan() {
                [0x00, 0x00, 0xc0, 0x7f]
            } else {
                *word
            });
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Whether the head computes a Sigmoid (its outputs are then compared under `ulp4-or-flush`).
fn has_sigmoid(head: &OnnxGraphHead) -> bool {
    head.operations
        .iter()
        .any(|operation| operation.name == "Sigmoid")
}

/// **One output against its reference, element by element**: bit-equal (NaN-aware), or — for a
/// graph with a Sigmoid — `ulp4-or-flush`, or within `bound` (the S6 oracle's propagated bound)
/// when one is given. Answers `(identical, within-class, failures)`.
fn compare(
    got: &[f32],
    want: &[f32],
    sigmoid: bool,
    bounds: Option<&[f32]>,
) -> (usize, usize, Vec<String>) {
    assert_eq!(got.len(), want.len(), "element count");
    let (mut identical, mut within) = (0, 0);
    let mut failures = Vec::new();
    for (index, (&y, &r)) in got.iter().zip(want).enumerate() {
        if same(y, r) {
            identical += 1;
            continue;
        }
        let bounded = bounds
            .and_then(|b| b.get(index))
            .is_some_and(|b| y.is_finite() && (f64::from(y) - f64::from(r)).abs() <= f64::from(*b));
        if (sigmoid && ulp4_or_flush(y, r)) || bounded {
            within += 1;
        } else if failures.len() < 4 {
            failures.push(format!("{index}: {y:e} want {r:e}"));
        } else {
            failures.push(String::new());
        }
    }
    (identical, within, failures)
}

// ---- C2 and C3 ---------------------------------------------------------------------------------

/// The S6 oracle's propagated bounds of a set (`c21`, `s1s2`), `preserve` profile (AMD keeps IEEE
/// denormals), by graph label. Read from the S6-0 goldens; an on-card control only.
fn oracle_bounds(set: &str) -> BTreeMap<String, Vec<f32>> {
    let goldens = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-080/s6-0-baseline-oracle-20261009/goldens/bounds");
    let index = std::fs::read_to_string(goldens.join(format!("{set}.index.txt"))).expect("index");
    let values = floats(&std::fs::read(goldens.join(format!("{set}.preserve.f32"))).expect("f32"));
    let mut at = 0;
    let mut bounds = BTreeMap::new();
    for line in index.lines().filter(|l| l.starts_with("graph ")) {
        let words: Vec<&str> = line.split_whitespace().collect();
        // The one integer S1/S2 head has no bound: it refuses on the GPUs.
        let Some(elements) = words[2].strip_prefix("elements=") else {
            continue;
        };
        let elements: usize = elements.parse().expect("count");
        bounds.insert(words[1].to_owned(), values[at..at + elements].to_vec());
        at += elements;
    }
    assert_eq!(at, values.len(), "every bound is a graph's");
    bounds
}

/// **C2 and C3 on the card** (packet §12), in either hosting mode: the 52 S3 per-operator cases —
/// the 41 f32 cases against their golden outputs (bit-equal, Sigmoid under `ulp4-or-flush`), the
/// 11 integer cases refused `DtypeNotRealized` before `begin_graph_load` — and the 39 S1/S2 heads
/// and 387 `S2-C21` graphs against the CPU reference, each element bit-equal or within the S6
/// oracle's propagated bound (`preserve`), the graphs the f32 table does not admit refused at load.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c2_c3_the_s3_cases_and_graphs_on_the_card() {
    let goldens = String::from_utf8(s3("s3-goldens.txt")).expect("utf8");
    let mut work: Vec<Item> = goldens
        .lines()
        .filter(|l| l.starts_with("case "))
        .map(|l| {
            let name = l.split_whitespace().nth(1).expect("name").to_owned();
            let head = s3(&format!("cases/{name}.head"));
            let weights = (0..decode(&head).weight_count)
                .map(|k| s3(&format!("cases/{name}.w{k}")))
                .collect();
            Item {
                set: "case",
                label: name,
                head,
                weights,
                seed_base: 0,
            }
        })
        .collect();
    assert_eq!(work.len(), 52);
    for (set, pack, seed_base) in [
        ("s1s2", "graphs/s1-s2.pack", 200_u64),
        ("c21", "graphs/c21.pack", 300_u64),
    ] {
        for (label, head, weights) in unpack(&s3(pack)) {
            work.push(Item {
                set,
                label,
                head,
                weights,
                seed_base,
            });
        }
    }
    assert_eq!(work.len(), 52 + 39 + 387);
    let bounds: BTreeMap<&str, BTreeMap<String, Vec<f32>>> = [
        ("s1s2", oracle_bounds("s1s2")),
        ("c21", oracle_bounds("c21")),
    ]
    .into();
    let _lock = executor::plugin_lock();
    let mode = hosting_mode();
    let mut tally: BTreeMap<&str, Tally> = BTreeMap::new();
    // A fresh host for every 32 loads: an adapter generation keeps at most 64 model records
    // (`tenta-device`'s `MAX_HOST_MODEL_RECORDS`, released ones included), which this control is
    // not about.
    for batch in work.chunks(32) {
        let hosted = if mode == "worker" {
            Hosted::worker()
        } else {
            Hosted::in_process()
        };
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: UNREACHED_LIMIT,
            device: Some(UNREACHED_LIMIT),
        }));
        let mut session = hosted.session(Arc::clone(&charges));
        for item in batch {
            let entry = tally.entry(item.set).or_default();
            check_item(&mut session, &source, item, &bounds, mode, entry);
        }
        drop(session);
        assert_eq!(charges.charged(), 0, "{mode}: every charge came back");
        assert_eq!(charges.device_charged(), 0, "{mode}");
        assert!(loan.settle().is_ok(), "{mode}");
        drop(hosted);
    }
    for (set, t) in &tally {
        println!(
            "s6-amd-2 c2c3 {mode} set={set} ran={} refused_at_load={} bit_identical_heads={} \
             identical_elements={} within_class_or_bound={} only_within_oracle_bound={}",
            t.ran, t.refused, t.identical_heads, t.identical, t.within, t.bound_only
        );
    }
    assert_eq!(
        (tally["case"].ran, tally["case"].refused),
        (41, 11),
        "{mode}: C2"
    );
}

/// One head of the C2/C3 corpus.
struct Item {
    set: &'static str,
    label: String,
    head: Vec<u8>,
    weights: Vec<Vec<u8>>,
    seed_base: u64,
}

#[derive(Default)]
struct Tally {
    ran: usize,
    refused: usize,
    identical_heads: usize,
    identical: usize,
    within: usize,
    bound_only: usize,
}

/// Loads one corpus head, runs it once and compares it, then releases it. An S3 case reads its own
/// golden inputs and outputs; an S1/S2 or S2-C21 head runs on the oracle's `signed` inputs at its
/// ports' max (seed `base + port`) against the reference, with the oracle's bound beside it.
fn check_item(
    session: &mut GraphSession<'_>,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    item: &Item,
    bounds: &BTreeMap<&str, BTreeMap<String, Vec<f32>>>,
    mode: &str,
    tally: &mut Tally,
) {
    let (set, label) = (item.set, item.label.as_str());
    let head = decode(&item.head);
    let refs: Vec<&[u8]> = item.weights.iter().map(Vec::as_slice).collect();
    let graph = match session.load_head(source, &item.head, &refs, 1, 1) {
        Ok(graph) => graph,
        Err(failure) => {
            assert!(
                matches!(
                    failure.cause,
                    GraphSessionRefusal::Admission(
                        tenta_schedule::graph::GraphRefusal::DtypeNotRealized { .. }
                            | tenta_schedule::graph::GraphRefusal::WeightEncoding { .. }
                    ) | GraphSessionRefusal::Encoding { .. }
                ),
                "{mode} {set} {label}: {:?}",
                failure.cause
            );
            tally.refused += 1;
            return;
        }
    };
    let inputs: Vec<HostTensor> = head
        .inputs
        .iter()
        .enumerate()
        .map(|(k, row)| {
            let dims: Vec<u64> = row.max[..row.rank as usize].to_vec();
            let count = dims.iter().product::<u64>() as usize;
            HostTensor {
                dtype: row.dtype,
                bytes: if set == "case" {
                    s3(&format!("cases/{label}.in{k}"))
                } else {
                    signed(item.seed_base + k as u64, count)
                },
                dims,
            }
        })
        .collect();
    let want: Vec<Vec<f32>> = if set == "case" {
        (0..head.outputs.len())
            .map(|k| floats(&s3(&format!("cases/{label}.out{k}"))))
            .collect()
    } else {
        let reference: Vec<ReferenceTensor> = inputs
            .iter()
            .map(|t| ReferenceTensor {
                dtype: t.dtype,
                dims: t.dims.clone(),
                bytes: t.bytes.clone(),
            })
            .collect();
        run_onnx_graph(&head, &refs, &reference)
            .unwrap_or_else(|r| panic!("{set} {label}: the reference {r:?}"))
            .iter()
            .map(|t| {
                assert_eq!(t.dtype, DTYPE_F32);
                floats(&t.bytes)
            })
            .collect()
    };
    let got = run_host(session, source, &graph, 0, &inputs)
        .unwrap_or_else(|r| panic!("{mode} {set} {label}: {r:?}"));
    let flat_got: Vec<f32> = got.iter().flat_map(|t| floats(&t.bytes)).collect();
    let flat_want: Vec<f32> = want.iter().flatten().copied().collect();
    let bound = bounds
        .get(set)
        .and_then(|b| b.get(label))
        .map(Vec::as_slice);
    let (identical, within, failures) = compare(&flat_got, &flat_want, has_sigmoid(&head), bound);
    assert!(failures.is_empty(), "{mode} {set} {label}: {failures:?}");
    // How many elements only the oracle's propagated bound admits (not the entry class).
    let (_, _, beyond_class) = compare(&flat_got, &flat_want, has_sigmoid(&head), None);
    tally.bound_only += beyond_class.len();
    if set == "case" {
        println!(
            "s6-amd-2 c2 {mode} {label} elements={} identical={identical} within_class={within}",
            flat_want.len()
        );
    }
    tally.ran += 1;
    tally.identical_heads += usize::from(within == 0);
    tally.identical += identical;
    tally.within += within;
    session
        .release(source, graph)
        .map_err(|(_, r)| r)
        .expect("released");
}

// ---- YuNet -------------------------------------------------------------------------------------

fn yunet_head_and_weights() -> (Vec<u8>, Vec<Vec<u8>>) {
    let entries = unpack(&s3("graphs/yunet-weights.pack"));
    let [(_, _, weights)] = entries.as_slice() else {
        panic!("one YuNet weights entry");
    };
    (s3("heads/yunet.bin"), weights.clone())
}

fn yunet_input(seed: u64) -> HostTensor {
    HostTensor {
        dtype: DTYPE_F32,
        dims: vec![1, 3, 640, 640],
        bytes: pixels(seed, 3 * 640 * 640),
    }
}

fn reference_outputs(head_bytes: &[u8], weights: &[Vec<u8>], input: &HostTensor) -> Vec<Vec<f32>> {
    let head = decode(head_bytes);
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    run_onnx_graph(
        &head,
        &refs,
        &[ReferenceTensor {
            dtype: input.dtype,
            dims: input.dims.clone(),
            bytes: input.bytes.clone(),
        }],
    )
    .expect("the reference runs YuNet")
    .iter()
    .map(|t| floats(&t.bytes))
    .collect()
}

/// **YuNet on the card, in either hosting mode** — C4, C5, C8, C9, C11 (the runtime half), C17 and
/// C35 (packet §12): seeds 1001 and 1002 against the CPU reference, every element bit-equal or,
/// for the six Sigmoid outputs, `ulp4-or-flush` (C4's propagated bound is vacuous on YuNet, S6-0
/// finding 1, so the reference itself is the tighter judge); layer 1 — a second run, the other
/// seat and 300 more runs give the same bits, and each mode prints its digests for the other's to
/// equal; the answered arena; the
/// card's free memory falls by the load and is given back by the release; in this process the
/// backend's own pinned staging, code buffer and lineage.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn yunet_on_the_card() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let inputs = [yunet_input(1001), yunet_input(1002)];
    let wants: Vec<Vec<Vec<f32>>> = inputs
        .iter()
        .map(|input| reference_outputs(&head_bytes, &weights, input))
        .collect();
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: UNREACHED_LIMIT,
            device: Some(UNREACHED_LIMIT),
        }));
        let before = hosted.device_free();
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = session
            .load_head(&source, &head_bytes, &refs, 2, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        let loaded = hosted.device_free();
        println!(
            "s6-amd-2 yunet {mode} arena_bytes_per_seat={} host_part={} device_part={} \
             device_free_before={before} after_seal={loaded} fall={}",
            graph.arena_bytes_per_seat(),
            graph.charged(),
            graph.charged_device(),
            before.saturating_sub(loaded)
        );
        // Host part: the pinned staging of two seats (each its inputs, its outputs and its own kernel
        // arguments: the ADR-0045 note of 2026-11-30), the geometry blocks (decision (4)) and the
        // envelope's queue (its 8 MiB ring, descriptor and signal: `backend_queue_host_bytes`),
        // which this load, the envelope's only one on the card, holds (a later load of the same
        // envelope joins it and is charged without it: ADR-0039 amendment of 2026-11-02).
        assert_eq!(
            graph.charged(),
            2 * 5_472_256 + 4_544 + tenta_schedule::graph::backend_queue_host_bytes(REALIZATION),
            "{mode}: the host part"
        );
        assert!(
            graph.charged_device() >= before.saturating_sub(loaded),
            "{mode}: the host's device part covers what the card was charged"
        );
        if mode == "in-process" {
            let backend = executor::backend();
            let graphs = backend.graphs();
            assert_eq!(
                graphs.staging_allocated(),
                2 * 5_472_256,
                "C35: the backend's pinned staging is the host's figure"
            );
            assert_eq!(
                graphs.code_buffers(),
                1,
                "C10: one code buffer for the load"
            );
            assert_eq!(
                graph::answered_arena_of_the_only_load(&backend),
                Some(graph.arena_bytes_per_seat()),
                "C8"
            );
        }
        let mut mode_digests = Vec::new();
        for (input, want) in inputs.iter().zip(&wants) {
            let first = run_host(
                &mut session,
                &source,
                &graph,
                0,
                std::slice::from_ref(input),
            )
            .expect("a run");
            for (port, (got, want)) in first.iter().zip(want).enumerate() {
                let sigmoid = port < 6; // cls_* and obj_* carry the Sigmoid (F3).
                let (identical, within, failures) =
                    compare(&floats(&got.bytes), want, sigmoid, None);
                assert!(failures.is_empty(), "{mode} port {port}: {failures:?}");
                println!(
                    "s6-amd-2 c4 {mode} port={port} elements={} identical={identical} \
                     ulp4={within}",
                    want.len()
                );
            }
            let other_seat = run_host(
                &mut session,
                &source,
                &graph,
                1,
                std::slice::from_ref(input),
            )
            .expect("the other seat");
            assert_eq!(first, other_seat, "{mode}: seats 0 and 1 (C5)");
            for _ in 0..300 {
                let again = run_host(
                    &mut session,
                    &source,
                    &graph,
                    0,
                    std::slice::from_ref(input),
                )
                .expect("again");
                assert_eq!(first, again, "{mode}: repeated runs (C5)");
            }
            mode_digests.push(digest(&first));
        }
        println!("s6-amd-2 c5 {mode} digests={mode_digests:?}");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!(
            (charges.charged(), charges.device_charged()),
            (0, 0),
            "{mode}"
        );
        if mode == "in-process" {
            let backend = executor::backend();
            assert_eq!(backend.graphs().charged(), 0, "C17: the class is refunded");
            assert_eq!(backend.graphs().staging_allocated(), 0);
        }
        assert!(loan.settle().is_ok(), "{mode}");
    });
}

/// **C32**: YuNet fused (F1–F3) and unfused (every node its own dispatch, a plan option of this
/// test build) answer the same bits on both seeds, in this process.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c32_fused_and_unfused_answer_the_same_bits() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let charges = Arc::new(GraphCharges::new(UNREACHED_LIMIT));
    let mut session = hosted.session(charges);
    let mut answers = Vec::new();
    for unfused in [false, true] {
        graph::run_unfused_for_a_test(unfused);
        let graph = session
            .load_head(&source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        let mut outputs = Vec::new();
        for seed in [1001, 1002] {
            outputs.push(
                run_host(&mut session, &source, &graph, 0, &[yunet_input(seed)]).expect("a run"),
            );
        }
        println!(
            "s6-amd-2 c32 unfused={unfused} arena_bytes_per_seat={} digests={:?}",
            graph.arena_bytes_per_seat(),
            outputs.iter().map(|o| digest(o)).collect::<Vec<_>>()
        );
        answers.push(outputs);
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
    }
    graph::run_unfused_for_a_test(false);
    assert_eq!(
        answers[0], answers[1],
        "C32: fused and unfused are bit-identical"
    );
    assert!(loan.settle().is_ok());
}

/// The reference value of every value of `program`, from `input` and the weights, by the
/// reference's own per-operator entries in node order.
fn reference_values(
    program: &tenta_schedule::graph::GraphProgram,
    weights: &[Vec<u8>],
    input: &HostTensor,
) -> Vec<Option<Vec<f32>>> {
    use tenta_backend_cpu::graph_kernels as cpu;
    use tenta_reference::onnx as r;
    use tenta_schedule::graph::GraphOp;
    let bytes_of =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut values: Vec<Option<Vec<f32>>> = vec![None; program.dims.len()];
    values[0] = Some(floats(&input.bytes));
    for (k, weight) in weights.iter().enumerate() {
        values[program.input_count as usize + k] = Some(floats(weight));
    }
    let dims = |v: u32| program.max_dims(v).expect("static dims");
    for node in &program.nodes {
        let operand =
            |i: usize| -> Vec<f32> { values[node.operands[i] as usize].clone().expect("computed") };
        let x = node.operands[0];
        let result = match &node.op {
            GraphOp::Conv {
                group,
                kernel,
                pads,
                strides,
                ..
            } => {
                let bias = node
                    .operands
                    .get(2)
                    .map(|b| values[*b as usize].clone().expect("b"));
                r::conv2d_f32(
                    &operand(0),
                    &dims(x),
                    &operand(1),
                    &dims(node.operands[1]),
                    bias.as_deref(),
                    &r::Conv2d {
                        group: *group as i64,
                        kernel: kernel.map(|e| e as i64),
                        pads: pads.map(|e| e as i64),
                        strides: strides.map(|e| e as i64),
                    },
                )
                .expect("conv")
                .0
            }
            GraphOp::MaxPool {
                kernel,
                pads,
                strides,
            } => {
                r::maxpool2d_f32(
                    &operand(0),
                    &dims(x),
                    &r::Pool2d {
                        kernel: kernel.map(|e| e as i64),
                        pads: pads.map(|e| e as i64),
                        strides: strides.map(|e| e as i64),
                    },
                )
                .expect("maxpool")
                .0
            }
            GraphOp::Resize {
                scales,
                linear: false,
            } => {
                let scales: Vec<f32> = scales.iter().map(|s| f32::from_bits(*s)).collect();
                r::resize_nearest(&operand(0), &dims(x), &scales)
                    .expect("resize")
                    .0
            }
            GraphOp::Add => {
                r::add(&operand(0), &dims(x), &operand(1), &dims(node.operands[1]))
                    .expect("add")
                    .0
            }
            GraphOp::Relu => r::relu_f32(&operand(0)),
            GraphOp::Sigmoid => r::sigmoid_f32(&operand(0)),
            GraphOp::Transpose { perm } => {
                let perm: Vec<i64> = perm.iter().map(|p| *p as i64).collect();
                r::transpose(&operand(0), &dims(x), &perm)
                    .expect("transpose")
                    .0
            }
            GraphOp::Reshape | GraphOp::Identity => operand(0),
            // Version 2 (TF-P02-080): the CPU backend's oracle kernels, which the card's programs are held to.
            GraphOp::Mul => {
                let (a, b) = (dims(x), dims(node.operands[1]));
                let out = dims(node.result);
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                cpu::mul_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&a).expect("dims"),
                    &bytes_of(&operand(1)),
                    cpu::Dims::of(&b).expect("dims"),
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            GraphOp::Concat { axis } => {
                let out = dims(node.result);
                let rank = out.len() as i64;
                let axis = if *axis < 0 { axis + rank } else { *axis } as usize;
                let host: Vec<(Vec<u8>, Vec<u64>)> = (0..node.operands.len())
                    .map(|i| (bytes_of(&operand(i)), dims(node.operands[i])))
                    .collect();
                let operands: Vec<(&[u8], cpu::Dims)> = host
                    .iter()
                    .map(|(bytes, d)| (bytes.as_slice(), cpu::Dims::of(d).expect("dims")))
                    .collect();
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                cpu::concat(
                    &operands,
                    axis,
                    4,
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            GraphOp::Slice {
                starts,
                ends,
                axes,
                steps,
            } => {
                let (xd, out) = (dims(x), dims(node.result));
                let rank = xd.len() as i64;
                let selection: Vec<(usize, i64, i64, i64)> = axes
                    .iter()
                    .zip(starts.iter().zip(ends.iter().zip(steps)))
                    .map(|(&a, (&s, (&e, &t)))| {
                        ((if a < 0 { a + rank } else { a }) as usize, s, e, t)
                    })
                    .collect();
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                cpu::slice(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    &selection,
                    4,
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            // Version 3 (TF-P02-080): the CPU backend's oracle kernels as well.
            GraphOp::HardSigmoid { alpha, beta } => {
                let input = operand(0);
                let mut bytes = vec![0_u8; input.len() * 4];
                cpu::hardsigmoid_f32(
                    &bytes_of(&input),
                    f32::from_bits(*alpha),
                    f32::from_bits(*beta),
                    &mut bytes,
                    input.len(),
                );
                floats(&bytes)
            }
            GraphOp::BatchNormalization { epsilon } => {
                let xd = dims(x);
                let mut bytes = vec![0_u8; xd.iter().product::<u64>() as usize * 4];
                cpu::batchnorm_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    &bytes_of(&operand(1)),
                    &bytes_of(&operand(2)),
                    &bytes_of(&operand(3)),
                    &bytes_of(&operand(4)),
                    f32::from_bits(*epsilon),
                    &mut bytes,
                );
                floats(&bytes)
            }
            GraphOp::GlobalAveragePool => {
                let xd = dims(x);
                let mut bytes = vec![0_u8; (xd[0] * xd[1]) as usize * 4];
                cpu::global_average_pool_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    &mut bytes,
                );
                floats(&bytes)
            }
            GraphOp::ConvTranspose { kernel } => {
                let (xd, wd, out) = (dims(x), dims(node.operands[1]), dims(node.result));
                let bias = node
                    .operands
                    .get(2)
                    .map(|b| bytes_of(&values[*b as usize].clone().expect("b")));
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                cpu::conv_transpose_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    &bytes_of(&operand(1)),
                    cpu::Dims::of(&wd).expect("dims"),
                    bias.as_deref(),
                    *kernel,
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            // Version 4 (TF-P02-080): the CPU backend's oracle kernels as well. Version 5 adds no operation of its own (the
            // compile expands Softmax-13 and Split into Transpose, Slice and the last-axis Softmax).
            GraphOp::Sub | GraphOp::Div => {
                let (a, b, out) = (dims(x), dims(node.operands[1]), dims(node.result));
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                let kernel = if node.op == GraphOp::Sub {
                    cpu::sub_f32
                } else {
                    cpu::div_f32
                };
                kernel(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&a).expect("dims"),
                    &bytes_of(&operand(1)),
                    cpu::Dims::of(&b).expect("dims"),
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            GraphOp::Sqrt | GraphOp::Pow => {
                let input = operand(0);
                let mut bytes = vec![0_u8; input.len() * 4];
                if node.op == GraphOp::Sqrt {
                    cpu::sqrt_f32(&bytes_of(&input), &mut bytes, input.len());
                } else {
                    cpu::square_f32(&bytes_of(&input), &mut bytes, input.len());
                }
                floats(&bytes)
            }
            GraphOp::ReduceMean => {
                let xd = dims(x);
                let mut bytes = vec![0_u8; dims(node.result).iter().product::<u64>() as usize * 4];
                cpu::reduce_mean_last_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    &mut bytes,
                );
                floats(&bytes)
            }
            GraphOp::Softmax => {
                let xd = dims(x);
                let mut bytes = vec![0_u8; xd.iter().product::<u64>() as usize * 4];
                cpu::softmax_last_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    &mut bytes,
                );
                floats(&bytes)
            }
            GraphOp::MatMul => {
                let (a, b, out) = (dims(x), dims(node.operands[1]), dims(node.result));
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                cpu::matmul_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&a).expect("dims"),
                    &bytes_of(&operand(1)),
                    cpu::Dims::of(&b).expect("dims"),
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            GraphOp::AveragePool { kernel, strides } => {
                let (xd, out) = (dims(x), dims(node.result));
                let mut bytes = vec![0_u8; out.iter().product::<u64>() as usize * 4];
                cpu::averagepool_f32(
                    &bytes_of(&operand(0)),
                    cpu::Dims::of(&xd).expect("dims"),
                    *kernel,
                    *strides,
                    &mut bytes,
                    cpu::Dims::of(&out).expect("dims"),
                );
                floats(&bytes)
            }
            GraphOp::Squeeze { .. } | GraphOp::Unsqueeze { .. } => operand(0),
            // The teacher-forced reference covers YuNet's operators (versions 1 to 5); the version 6
            // operators are held to the CPU oracle by `version_six_subgraph_on_the_card` and the
            // per-program controls of `emitter::graph_device_tests`.
            other => panic!("no teacher-forced reference for {other:?}"),
        };
        values[node.result as usize] = Some(result);
    }
    values
}

/// **C33, teacher-forced** (packet §12): every one of YuNet's 71 fused dispatches runs alone on the
/// card, fed the **reference's** own values for what it reads, and its result is held to the
/// reference's value of what it writes under the dispatch's tight class — bit-equal, or for the
/// six F3 port writes with a Sigmoid, `ulp4-or-flush` — so no error is inherited from an earlier
/// dispatch. Both seeds, in this process.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c33_every_yunet_dispatch_teacher_forced() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
    let graph_handle = session
        .load_head(&source, &head_bytes, &refs, 1, 1)
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    for seed in [1001, 1002] {
        let input = yunet_input(seed);
        let mut claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
        let program = graph::claimed_program(&claim);
        let values = reference_values(&program, &weights, &input);
        let sigmoid_results: std::collections::BTreeSet<u32> = program
            .nodes
            .iter()
            .filter(|n| matches!(n.op, tenta_schedule::graph::GraphOp::Sigmoid))
            .map(|n| n.result)
            .collect();
        let symbols = program.symbol_bounds.clone();
        let (mut identical_dispatches, mut class_dispatches) = (0, 0);
        for (index, (node, reads, write)) in graph::claimed_dispatches(&claim).iter().enumerate() {
            let read_bytes: Vec<Vec<u8>> = reads
                .iter()
                .map(|v| {
                    values[*v as usize]
                        .as_ref()
                        .expect("read")
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect()
                })
                .collect();
            let got = floats(
                &graph::run_one_dispatch(&mut claim, &symbols, index, &read_bytes)
                    .unwrap_or_else(|r| panic!("dispatch {index}: {r:?}")),
            );
            let want = values[*write as usize].as_ref().expect("written");
            let sigmoid = sigmoid_results.contains(write);
            let (identical, within, failures) = compare(&got, want, sigmoid, None);
            assert!(
                failures.is_empty(),
                "seed {seed} dispatch {index} (node {node:?}): {failures:?}"
            );
            if within == 0 {
                identical_dispatches += 1;
            } else {
                class_dispatches += 1;
            }
            assert_eq!(identical + within, want.len());
        }
        println!(
            "s6-amd-2 c33 seed={seed} dispatches={} bit_identical={identical_dispatches} \
             ulp4_or_flush={class_dispatches}",
            identical_dispatches + class_dispatches
        );
        graph::unclaim(&mut executor::backend(), claim);
    }
    session
        .release(&source, graph_handle)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok());
}

/// **C15 and C16** (packet §12): while a run holds the load, another seat's run and a release
/// answer `BUSY` and change nothing, and the retry succeeds once the seat is given back; a request
/// with a short output capacity is refused `INVALID` before anything is dispatched, and the load
/// stays usable. In this process, through the backend and through the session.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c15_c16_a_held_load_is_busy_and_a_short_request_invalid() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
    let loaded = session
        .load_head(&source, &head_bytes, &refs, 2, 1)
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let first = run_host(&mut session, &source, &loaded, 0, &[yunet_input(1001)]).expect("run");
    {
        let mut backend = executor::backend();
        let claim = graph::claim_the_only_load(&mut backend, 0).expect("claimed");
        let busy = graph::claim_the_only_load(&mut backend, 1).map(|_| ());
        assert_eq!(
            busy.as_ref().map_err(graph::CardGraphError::status).err(),
            Some(tenta_device::plugin::status::Status::BUSY),
            "C15: the other seat's run while one holds the load: {busy:?}"
        );
        let release = graph::release_the_only_workspace(&mut backend);
        assert_eq!(
            release
                .as_ref()
                .map_err(graph::CardGraphError::status)
                .err(),
            Some(tenta_device::plugin::status::Status::BUSY),
            "C15: a release during a run: {release:?}"
        );
        graph::unclaim(&mut backend, claim);
        let retried = graph::claim_the_only_load(&mut backend, 1).expect("the retry succeeds");
        graph::unclaim(&mut backend, retried);
    }
    // C16: a short output capacity, straight at the backend's run.
    {
        let mut claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
        let input = yunet_input(1001);
        let tensor = tenta_device::plugin::repr::GraphTensorRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::GraphTensorRepr>(),
            port: 0,
            dtype: DTYPE_F32,
            rank: 4,
            reserved: 0,
            shape: [1, 3, 640, 640, 0, 0, 0, 0],
            bytes: tenta_device::plugin::repr::SliceRepr {
                ptr: input.bytes.as_ptr(),
                len: input.bytes.len(),
            },
        };
        let mut storage: Vec<Vec<u8>> = loaded
            .outputs()
            .iter()
            .map(|port| {
                vec![0xa5; (port.max[..port.rank as usize].iter().product::<u64>() * 4) as usize]
            })
            .collect();
        storage[3].truncate(8); // one output port a few bytes short
        let mut outputs = Vec::new();
        for (port, (bytes, row)) in storage.iter_mut().zip(loaded.outputs()).enumerate() {
            let descriptor = tenta_device::plugin::repr::GraphOutputRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::GraphOutputRepr>(),
                port: port as u32,
                dtype: row.dtype,
                rank: 0,
                reserved: 0,
                shape: [0; 8],
                bytes: tenta_device::plugin::repr::MutSliceRepr {
                    ptr: bytes.as_mut_ptr(),
                    len: bytes.len(),
                },
                written: 0,
            };
            outputs.push((descriptor, bytes.as_mut_slice()));
        }
        let mut io = graph::CardRequestIo {
            inputs: vec![(tensor, input.bytes.as_slice())],
            outputs,
        };
        let refused = graph::run(&mut claim, &mut [&mut io]);
        assert_eq!(
            refused
                .as_ref()
                .map_err(graph::CardGraphError::status)
                .err(),
            Some(tenta_device::plugin::status::Status::INVALID),
            "C16"
        );
        drop(io);
        assert!(
            storage.iter().all(|bytes| bytes.iter().all(|b| *b == 0xa5)),
            "C16: nothing was written"
        );
        graph::unclaim(&mut executor::backend(), claim);
    }
    let again = run_host(&mut session, &source, &loaded, 0, &[yunet_input(1001)]).expect("run");
    assert_eq!(
        first, again,
        "the load stays usable and answers the same bits"
    );
    session
        .release(&source, loaded)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok());
}

/// **C24**: a YuNet load whose device demand is past the 1 GiB graph class cap (64 seats) is
/// refused `UNSUPPORTED` at `begin_graph_load`, before any allocation: the card's free
/// memory is unchanged and nothing stays charged. In either hosting mode.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c24_a_load_past_the_class_cap_is_refused_before_any_allocation() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: UNREACHED_LIMIT,
            device: Some(UNREACHED_LIMIT),
        }));
        let before = hosted.device_free();
        let mut session = hosted.session(Arc::clone(&charges));
        let failure = session
            .load_head(&source, &head_bytes, &refs, 64, 1)
            .expect_err("past the cap");
        assert!(
            matches!(
                failure.cause,
                GraphSessionRefusal::Plugin {
                    step: tenta_serving::graph::GraphStep::Begin,
                    ref refusal,
                } if refusal.status() == tenta_device::plugin::status::Status::UNSUPPORTED
            ),
            "{mode}: {:?}",
            failure.cause
        );
        drop(failure);
        println!(
            "s6-amd-2 c24 {mode} refused UNSUPPORTED; device_free {before} -> {}",
            hosted.device_free()
        );
        assert_eq!(
            hosted.device_free(),
            before,
            "{mode}: nothing was allocated"
        );
        assert_eq!(
            (
                charges.charged(),
                charges.transient(),
                charges.device_charged()
            ),
            (0, 0, 0)
        );
        assert!(loan.settle().is_ok(), "{mode}");
    });
}

/// **C21: conformance check 27** with the `onnx-graph` conformance head (two seats, four requests a
/// call, a symbolic row count) on this plugin, in either hosting mode, straight at the adapter; and
/// its pipeline head (Mul, Concat, Slice).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c21_check_27_holds_on_the_amd_plugin() {
    use tenta_device::plugin::hosting::WorkerTransport;
    let _lock = executor::plugin_lock();
    {
        let mode = hosting_mode();
        executor::reset();
        let (mut adapter, mut child): (Box<dyn WorkerTransport>, Option<Child>) =
            if mode == "worker" {
                let mut registry = AdapterRegistry::new();
                let generation = hosting::register(&mut registry, &crate::plugin::tables::tables())
                    .expect("registers")
                    .generation();
                let (child, mut stream) = start_worker(generation).expect("a worker");
                for word in [1_u64, 1, 1] {
                    stream.write_all(&word.to_le_bytes()).expect("bootstrap");
                }
                (Box::new(BridgeClient::new(stream, generation)), Some(child))
            } else {
                (
                    Box::new(hosting::in_process_adapter(1).expect("hosts")),
                    None,
                )
            };
        let world = world();
        let generation = u32::try_from(adapter.generation()).unwrap_or(1);
        let backend = adapter
            .create(world.create_info(generation))
            .expect("created");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("opened");
        let context = tenta_device::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelLoadContextRepr>()
                as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: SourceOperationContext {
                struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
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
        let outcome =
            tenta_device::plugin::conformance::onnx_graph_check(adapter.as_mut(), device, &context);
        println!("s6-amd-2 c21 {mode} check27={outcome:?}");
        assert_eq!(
            outcome,
            tenta_device::plugin::conformance::CheckOutcome::Held,
            "{mode}"
        );
        // Profile version 2 (TF-P02-080): the version 2 conformance head (`Slice(Concat(Mul(x, w), x))`, two seats,
        // malformed requests refused), which check 27 holds every plugin answering the version 2 row to.
        let outcome = tenta_device::plugin::conformance::onnx_graph_pipeline_check(
            adapter.as_mut(),
            device,
            &context,
        );
        println!("tf-p02-080 amd c21 {mode} check27_v2={outcome:?}");
        assert_eq!(
            outcome,
            tenta_device::plugin::conformance::CheckOutcome::Held,
            "{mode}: version 2"
        );
        let _ = adapter.close_device(device);
        let _ = adapter.destroy(backend);
        drop(adapter);
        if let Some(child) = child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// The AMD plugin straight at the adapter, in this process or in a worker, with one device open:
/// the adapter, the backend and device handles, the load context and the worker child.
fn adapter_in_mode(
    mode: &str,
) -> (
    Box<dyn tenta_device::plugin::hosting::WorkerTransport>,
    tenta_device::plugin::repr::BackendHandle,
    tenta_device::plugin::repr::DeviceHandle,
    tenta_device::plugin::repr::ModelLoadContextRepr,
    Option<Child>,
) {
    use tenta_device::plugin::hosting::WorkerTransport;
    executor::reset();
    let (mut adapter, child): (Box<dyn WorkerTransport>, Option<Child>) = if mode == "worker" {
        let mut registry = AdapterRegistry::new();
        let generation = hosting::register(&mut registry, &crate::plugin::tables::tables())
            .expect("registers")
            .generation();
        let (child, mut stream) = start_worker(generation).expect("a worker");
        for word in [1_u64, 1, 1] {
            stream.write_all(&word.to_le_bytes()).expect("bootstrap");
        }
        (Box::new(BridgeClient::new(stream, generation)), Some(child))
    } else {
        (
            Box::new(hosting::in_process_adapter(1).expect("hosts")),
            None,
        )
    };
    let world = world();
    let generation = u32::try_from(adapter.generation()).unwrap_or(1);
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let context = tenta_device::plugin::repr::ModelLoadContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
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
    (adapter, backend, device, context, child)
}

/// **C44: conformance check 44** (ABI 39 group 37, `shared-graph-weights-follows-declaration`) on
/// this plugin, in either hosting mode, straight at the adapter: three loads of the conformance
/// head, a load that wrote refused, one that wrote nothing sharing once, runs bit for bit equal, the
/// first holder released first and the second still running. Then **another graph file is not
/// shared** (`weights-differ`): the pipeline head's load asked to share the version 1 head's span
/// is refused `INVALID`, fences nothing, and is aborted as an ordinary load.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn c44_check_44_holds_on_the_amd_plugin() {
    use tenta_device::plugin::conformance::{
        CheckOutcome, onnx_conformance_chunk_hash, onnx_conformance_head,
        onnx_conformance_head_hash, onnx_conformance_load, onnx_conformance_ports,
        onnx_conformance_weight, onnx_pipeline_head, onnx_pipeline_head_hash, onnx_pipeline_load,
        onnx_pipeline_ports, shared_graph_weights_check,
    };
    use tenta_device::plugin::error::PluginRefusal;
    use tenta_device::plugin::status::Status;
    let _lock = executor::plugin_lock();
    let mode = hosting_mode();
    let (mut adapter, backend, device, context, mut child) = adapter_in_mode(mode);
    let outcome = shared_graph_weights_check(
        adapter.as_mut(),
        device,
        &context,
        crate::plugin::capability::declared_predicates().bits(),
    );
    println!("abi39 amd c44 {mode} check44={outcome:?}");
    assert_eq!(outcome, CheckOutcome::Held, "{mode}");
    if mode == "in-process" {
        let backend = executor::backend();
        assert_eq!(backend.graphs().spans(), 0, "{mode}: every span freed");
        assert_eq!(backend.graphs().charged(), 0, "{mode}: the class refunded");
    }
    // Another graph file: another span root hash, refused by name and with no effect.
    let (inputs, outputs) = onnx_conformance_ports();
    let load = onnx_conformance_load(&inputs, &outputs, 1, 1);
    let a = adapter
        .begin_graph_load(
            device,
            &context,
            onnx_conformance_head(),
            onnx_conformance_head_hash(),
            &load,
        )
        .expect("began");
    adapter
        .write_model_chunk(
            a.load,
            &context,
            0,
            0,
            onnx_conformance_weight(),
            onnx_conformance_chunk_hash(),
        )
        .expect("written");
    let model_a = adapter
        .seal_model(a.load, a.workspace, &context)
        .expect("sealed");
    let (pipeline_inputs, pipeline_outputs) = onnx_pipeline_ports();
    let pipeline_load = onnx_pipeline_load(&pipeline_inputs, &pipeline_outputs, 1, 1);
    let other = adapter
        .begin_graph_load(
            device,
            &context,
            onnx_pipeline_head(),
            onnx_pipeline_head_hash(),
            &pipeline_load,
        )
        .expect("began the pipeline head");
    let refused = adapter
        .share_graph_weights(other.load, model_a, &context)
        .expect_err("another graph's span is not shared");
    assert!(
        matches!(
            refused,
            PluginRefusal::PluginRefused {
                status: Status::INVALID,
                ..
            } | PluginRefusal::Bridged {
                status: Status::INVALID,
                ..
            }
        ),
        "{mode}: weights-differ is INVALID, got {refused:?}"
    );
    assert!(!adapter.terminally_fenced(), "{mode}: nothing fenced");
    if mode == "in-process" {
        assert_eq!(
            executor::backend().graphs().spans(),
            2,
            "{mode}: the refused load keeps its own span"
        );
    }
    adapter
        .abort_model_load(other.load, other.workspace, &context)
        .expect("the refused load aborts as an ordinary one");
    // A begin beside a live equal span takes none; a load that then writes instead of sharing
    // takes its own at its first chunk, and runs as an ordinary load.
    let d = adapter
        .begin_graph_load(
            device,
            &context,
            onnx_conformance_head(),
            onnx_conformance_head_hash(),
            &load,
        )
        .expect("began beside an equal span");
    if mode == "in-process" {
        assert_eq!(
            executor::backend().graphs().spans(),
            1,
            "{mode}: the begin took no span"
        );
    }
    adapter
        .write_model_chunk(
            d.load,
            &context,
            0,
            0,
            onnx_conformance_weight(),
            onnx_conformance_chunk_hash(),
        )
        .expect("the first chunk takes the span");
    if mode == "in-process" {
        assert_eq!(
            executor::backend().graphs().spans(),
            2,
            "{mode}: the load that wrote holds its own span"
        );
    }
    let model_d = adapter
        .seal_model(d.load, d.workspace, &context)
        .expect("sealed");
    adapter
        .share_graph_weights(d.load, model_a, &context)
        .expect_err("a sealed load does not share");
    adapter
        .release_workspace(d.workspace, &context)
        .and_then(|()| adapter.release_model(model_d, &context))
        .expect("released");
    adapter
        .release_workspace(a.workspace, &context)
        .and_then(|()| adapter.release_model(model_a, &context))
        .expect("released");
    if mode == "in-process" {
        let backend = executor::backend();
        assert_eq!(
            (backend.graphs().spans(), backend.graphs().charged()),
            (0, 0)
        );
    }
    let _ = adapter.close_device(device);
    let _ = adapter.destroy(backend);
    drop(adapter);
    if let Some(child) = child.as_mut() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// **ABI 39 through the host on the card** (the ADR-0013 amendment of 2026-11-01, section 3):
/// YuNet loaded twice through `GraphSession`, the second beside the first, shares the first's span
/// — the account charges the span once and the second load its arenas only, the card's free memory
/// falls by one span, the plugin holds one span — the two answer the same bits and the CPU
/// reference's, the span stays while either holder lives and is freed with the last, released in
/// either order (the second round ends with the card's free memory where it began); and a graph of
/// another file beside YuNet is loaded in full, not shared.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn shared_weights_yunet_loads_share_one_span_on_the_card() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let input = [yunet_input(1001)];
    let want = reference_outputs(&head_bytes, &weights, &input[0]);
    let (other_head, other_weights) = {
        // The first S1/S2 graph that carries weights: another file, another span root hash.
        let (_, head, weights) = unpack(&s3("graphs/s1-s2.pack"))
            .into_iter()
            .find(|(_, _, weights)| weights.iter().any(|w| !w.is_empty()))
            .expect("an S1/S2 graph with weights");
        (head, weights)
    };
    let other_refs: Vec<&[u8]> = other_weights.iter().map(Vec::as_slice).collect();
    both_modes(|hosted, mode| {
        let mut ends = Vec::new();
        for owner_goes_first in [true, false] {
            let loan = hosted.source();
            let source = loan.current().expect("the operation");
            let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host: UNREACHED_LIMIT,
                device: Some(UNREACHED_LIMIT),
            }));
            let before = hosted.device_free();
            let mut session = hosted.session(Arc::clone(&charges));
            let first = session
                .load_head(&source, &head_bytes, &refs, 1, 1)
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
            let alone = hosted.device_free();
            let class_alone =
                (mode == "in-process").then(|| executor::backend().graphs().charged());
            assert!(!first.shares_weights(), "{mode}: nothing to share with yet");
            let second = session
                .load_head_beside(&source, &head_bytes, &refs, 1, 1, &[&first])
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
            let both = hosted.device_free();
            assert!(second.shares_weights(), "{mode}: the span is shared");
            assert_eq!(second.span_root(), first.span_root(), "{mode}");
            let span = first.charged_device() - second.charged_device();
            println!(
                "abi39 amd yunet {mode} owner_first={owner_goes_first} first_device={} second_device={} span={span} account_device={} card_fall_first={} card_fall_second={}",
                first.charged_device(),
                second.charged_device(),
                charges.device_charged(),
                before.saturating_sub(alone),
                alone.saturating_sub(both)
            );
            assert!(
                span > 0,
                "{mode}: the sharing load is charged less, by its span"
            );
            assert_eq!(
                charges.device_charged(),
                first.charged_device() + second.charged_device(),
                "{mode}: the span once"
            );
            // One queue a card and envelope (ADR-0039 amendment of 2026-11-02): the second load
            // joins the first's and its host part is the first's without the queue's bytes.
            assert_eq!(
                first.charged() - second.charged(),
                tenta_schedule::graph::backend_queue_host_bytes(REALIZATION),
                "{mode}: the queue's host bytes once"
            );
            assert_eq!(
                charges.charged(),
                first.charged() + second.charged(),
                "{mode}: the account holds the queue once"
            );
            assert!(
                before.saturating_sub(both) <= charges.device_charged(),
                "{mode}: the account's device part, the span once, covers what the card was charged"
            );
            if mode == "in-process" {
                let backend = executor::backend();
                let graphs = backend.graphs();
                assert_eq!(graphs.spans(), 1, "{mode}: one span on the card");
                assert!(
                    graphs.charged() < 2 * class_alone.unwrap_or(0),
                    "{mode}: the class charges the span once"
                );
            }
            // The two loads answer the same bits, and the CPU reference's.
            let a = run_host(&mut session, &source, &first, 0, &input).expect("ran");
            let b = run_host(&mut session, &source, &second, 0, &input).expect("ran shared");
            assert_eq!(a, b, "{mode}: a sharing load runs to the same bits");
            for (port, (got, want)) in a.iter().zip(&want).enumerate() {
                let (_, _, failures) = compare(&floats(&got.bytes), want, port < 6, None);
                assert!(failures.is_empty(), "{mode} port {port}: {failures:?}");
            }
            let (early, late) = if owner_goes_first {
                (first, second)
            } else {
                (second, first)
            };
            session
                .release(&source, early)
                .map_err(|(_, r)| r)
                .expect("released");
            if mode == "in-process" {
                assert_eq!(
                    executor::backend().graphs().spans(),
                    1,
                    "{mode}: the span stays while a holder lives"
                );
            }
            let again = run_host(&mut session, &source, &late, 0, &input)
                .expect("the remaining holder runs");
            assert_eq!(a, again, "{mode}: after the other holder left");
            // Another file beside the remaining holder: another root, loaded in full.
            let other = session
                .load_head_beside(&source, &other_head, &other_refs, 1, 1, &[&late])
                .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
            assert!(
                !other.shares_weights(),
                "{mode}: another file is not shared"
            );
            assert_ne!(other.span_root(), late.span_root(), "{mode}");
            for graph in [other, late] {
                session
                    .release(&source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
            }
            assert_eq!(
                (charges.charged(), charges.device_charged()),
                (0, 0),
                "{mode}"
            );
            assert_eq!(charges.fault(), None, "{mode}: no double release");
            if mode == "in-process" {
                let backend = executor::backend();
                assert_eq!(
                    (backend.graphs().spans(), backend.graphs().charged()),
                    (0, 0),
                    "{mode}: the span freed with its last holder"
                );
            }
            drop(session);
            // The card's retention owner keeps released buffers for reuse (ADR-0032), so the
            // first round's end is the steady state: the second round ends where it began.
            ends.push((before, hosted.device_free()));
            assert!(loan.settle().is_ok(), "{mode}");
        }
        println!("abi39 amd yunet {mode} device_free (before, after) per round = {ends:?}");
        assert_eq!(
            ends[1].0, ends[1].1,
            "{mode}: nothing is held past the last holder"
        );
    });
}

/// **Where a YuNet request's time goes on the card** (a diagnostic, not a gate result): the whole
/// `run_graph` through the session, the 71-dispatch batch alone, and each dispatch alone (its
/// median of 31, which carries one batch's launch and completion overhead), in this process.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn diagnostic_yunet_time_on_the_card() {
    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
    let loaded = session
        .load_head(&source, &head_bytes, &refs, 1, 1)
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let input = [yunet_input(1001)];
    let mut whole = Vec::new();
    for round in 0..250 {
        let started = Instant::now();
        let _ = run_host(&mut session, &source, &loaded, 0, &input).expect("run");
        if round >= 50 {
            whole.push(started.elapsed());
        }
    }
    let mut claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
    let symbols = graph::claimed_program(&claim).symbol_bounds.clone();
    let dispatches = graph::claimed_dispatches(&claim);
    let mut batch = Vec::new();
    for round in 0..250 {
        let elapsed = graph::time_dispatches_for_a_test(&mut claim, &symbols, 0..dispatches.len())
            .expect("batch");
        if round >= 50 {
            batch.push(elapsed);
        }
    }
    println!(
        "s6-amd-2 diagnostic run_graph_p50_us={} batch_p50_us={}",
        median(whole).as_micros(),
        median(batch).as_micros()
    );
    let kernels = graph::claimed_kernels(&claim);
    let mut sum = Duration::ZERO;
    for (index, (node, _, _)) in dispatches.iter().enumerate() {
        let alone = median(
            (0..31)
                .map(|_| {
                    graph::time_dispatches_for_a_test(&mut claim, &symbols, index..index + 1)
                        .expect("one")
                })
                .collect(),
        );
        sum += alone;
        println!(
            "s6-amd-2 diagnostic dispatch={index} node={node:?} kernel={:?} alone_us={}",
            kernels[index],
            alone.as_micros()
        );
    }
    println!("s6-amd-2 diagnostic sum_alone_us={}", sum.as_micros());
    graph::unclaim(&mut executor::backend(), claim);
    session
        .release(&source, loaded)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok());
}

/// **Where one ONNX file's request time goes on the card** (a diagnostic, not a gate result): the
/// file in `TENTA_GRAPH_DIAG_FILE` loaded through `GraphSession::load_onnx` (no bindings, one seat,
/// one request, as `tenta serve` loads a detector), its input a fixed pixel tensor of the head's
/// static shape. Prints the whole `run_graph` through the session, the whole batch (input copies
/// included), every prefix `0..k` of the batch (back to back; the step between two prefixes is a
/// dispatch's in-batch marginal cost, its barrier wait included), and each dispatch alone.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic; needs TENTA_GRAPH_DIAG_FILE (an .onnx file, e.g. <test models>/onnx/yolox-tiny/yolox_tiny.onnx) and, for another input shape, TENTA_GRAPH_DIAG_DIMS (default 1,3,416,416)"]
fn diagnostic_onnx_graph_time_on_the_card() {
    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }
    let path = env::var("TENTA_GRAPH_DIAG_FILE").expect("TENTA_GRAPH_DIAG_FILE");
    let dims: Vec<u64> = env::var("TENTA_GRAPH_DIAG_DIMS")
        .unwrap_or_else(|_| "1,3,416,416".to_owned())
        .split(',')
        .map(|d| d.parse().expect("dim"))
        .collect();
    let bytes = std::fs::read(&path).expect("the graph file");
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
    let loaded = session
        .load_onnx(&source, &bytes, Vec::new(), 1, 1)
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let elements = usize::try_from(dims.iter().product::<u64>()).expect("count");
    let input = [HostTensor {
        dtype: DTYPE_F32,
        dims: dims.clone(),
        bytes: pixels(1001, elements),
    }];
    let mut whole = Vec::new();
    for round in 0..250 {
        let started = Instant::now();
        let _ = run_host(&mut session, &source, &loaded, 0, &input).expect("run");
        if round >= 50 {
            whole.push(started.elapsed());
        }
    }
    let mut claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
    let symbols = graph::claimed_program(&claim).symbol_bounds.clone();
    let labels = graph::claimed_step_labels(&claim, &symbols);
    let kernels = graph::claimed_kernels(&claim);
    let count = labels.len();
    let mut batch = Vec::new();
    for round in 0..250 {
        let elapsed =
            graph::time_dispatches_for_a_test(&mut claim, &symbols, 0..count).expect("batch");
        if round >= 50 {
            batch.push(elapsed);
        }
    }
    let (barriers, workgroups) = graph::claimed_barriers_and_workgroups(&claim);
    if env::var("TENTA_GRAPH_DIAG_QUICK").is_ok_and(|value| value == "1") {
        println!(
            "graph-diag quick file={path} dispatches={count} run_graph_p50_us={} batch_p50_us={}",
            median(whole).as_micros(),
            median(batch).as_micros()
        );
        graph::unclaim(&mut executor::backend(), claim);
        session
            .release(&source, loaded)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok());
        return;
    }
    let rounds = env::var("TENTA_GRAPH_DIAG_ROUNDS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(15);
    let mut prefix = vec![Duration::ZERO];
    for k in 1..count {
        prefix.push(median(
            (0..rounds)
                .map(|_| graph::time_dispatches_for_a_test(&mut claim, &symbols, 0..k).expect("k"))
                .collect(),
        ));
    }
    prefix.push(median(batch.clone()));
    let mut alone = Vec::with_capacity(count);
    for index in 0..count {
        alone.push(median(
            (0..rounds)
                .map(|_| {
                    graph::time_dispatches_for_a_test(&mut claim, &symbols, index..index + 1)
                        .expect("one")
                })
                .collect(),
        ));
    }
    let floor = alone.iter().min().copied().unwrap_or_default();
    println!(
        "graph-diag file={path} dispatches={count} barriers={} run_graph_p50_us={} batch_p50_us={} alone_floor_us={}",
        barriers.len(),
        median(whole).as_micros(),
        prefix[count].as_micros(),
        floor.as_micros()
    );
    let mut by_kernel: BTreeMap<String, (usize, i128, Duration)> = BTreeMap::new();
    for index in 0..count {
        let (op, out, reads) = &labels[index];
        // the in-batch marginal: prefix k+1 minus prefix k (prefix 0 is an empty batch: the
        // first dispatch's marginal is its prefix minus the floor's launch and completion)
        let before = if index == 0 { floor } else { prefix[index] };
        let marginal = prefix[index + 1].as_nanos() as i128 - before.as_nanos() as i128;
        println!(
            "graph-diag dispatch={index} kernel={:?} op={op} barrier={} workgroups={} out={out:?} reads={reads:?} alone_us={} marginal_us={:.1}",
            kernels[index],
            barriers.contains(&index),
            workgroups.get(index).copied().unwrap_or(0),
            alone[index].as_micros(),
            marginal as f64 / 1000.0
        );
        let entry = by_kernel
            .entry(format!("{:?}", kernels[index]))
            .or_default();
        entry.0 += 1;
        entry.1 += marginal;
        entry.2 += alone[index].saturating_sub(floor);
    }
    let mut sorted: Vec<_> = by_kernel.into_iter().collect();
    sorted.sort_by_key(|entry| std::cmp::Reverse(entry.1.1));
    for (kernel, (n, marginal, above)) in sorted {
        println!(
            "graph-diag program={kernel} dispatches={n} marginal_sum_us={:.1} alone_above_floor_sum_us={}",
            marginal as f64 / 1000.0,
            above.as_micros()
        );
    }
    graph::unclaim(&mut executor::backend(), claim);
    session
        .release(&source, loaded)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok());
}

/// **Each dispatch's serial cost on the card** (a diagnostic, not a gate result): the file in
/// `TENTA_GRAPH_DIAG_FILE` loaded as [`diagnostic_onnx_graph_time_on_the_card`] loads it, run once,
/// then every dispatch published alone `1` and `1 + R` times back to back in one batch, each copy
/// with the barrier bit (`R` is `TENTA_GRAPH_DIAG_REPEATS`, 32 by default); the median over
/// `TENTA_GRAPH_DIAG_ROUNDS` (7) of the difference over `R` is the dispatch's time on the card with
/// its barrier, without the batch's submit and completion. Prints one line a dispatch (its program,
/// its whole operation, its target and read dimensions, its workgroups) and the whole batch.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic; needs TENTA_GRAPH_DIAG_FILE (an .onnx file) and, for another input shape, TENTA_GRAPH_DIAG_DIMS (default 1,3,416,416)"]
fn diagnostic_onnx_graph_dispatch_profile_on_the_card() {
    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }
    let path = env::var("TENTA_GRAPH_DIAG_FILE").expect("TENTA_GRAPH_DIAG_FILE");
    let dims: Vec<u64> = env::var("TENTA_GRAPH_DIAG_DIMS")
        .unwrap_or_else(|_| "1,3,416,416".to_owned())
        .split(',')
        .map(|d| d.parse().expect("dim"))
        .collect();
    let repeats: usize = env::var("TENTA_GRAPH_DIAG_REPEATS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(32);
    let rounds: usize = env::var("TENTA_GRAPH_DIAG_ROUNDS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(7);
    let bytes = std::fs::read(&path).expect("the graph file");
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
    let loaded = session
        .load_onnx(&source, &bytes, Vec::new(), 1, 1)
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let elements = usize::try_from(dims.iter().product::<u64>()).expect("count");
    let input = [HostTensor {
        dtype: DTYPE_F32,
        dims: dims.clone(),
        bytes: pixels(1001, elements),
    }];
    for _ in 0..20 {
        let _ = run_host(&mut session, &source, &loaded, 0, &input).expect("run");
    }
    let mut claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
    let symbols = graph::claimed_program(&claim).symbol_bounds.clone();
    let labels = graph::claimed_step_labels(&claim, &symbols);
    let ops = graph::claimed_step_ops(&claim);
    let kernels = graph::claimed_kernels(&claim);
    let count = labels.len();
    let mut batch = Vec::new();
    for round in 0..120 {
        let elapsed =
            graph::time_dispatches_for_a_test(&mut claim, &symbols, 0..count).expect("batch");
        if round >= 20 {
            batch.push(elapsed.as_secs_f64() * 1e6);
        }
    }
    let (barriers, workgroups) = graph::claimed_barriers_and_workgroups(&claim);
    let mut sum = 0.0;
    for index in 0..count {
        let mut differences = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let one = graph::time_repeated_dispatch_for_a_test(&mut claim, &symbols, index, 1)
                .expect("one");
            let many =
                graph::time_repeated_dispatch_for_a_test(&mut claim, &symbols, index, 1 + repeats)
                    .expect("many");
            differences.push((many.as_secs_f64() - one.as_secs_f64()) * 1e6 / repeats as f64);
        }
        let each = median(differences);
        sum += each;
        let (_, out, reads) = &labels[index];
        println!(
            "graph-profile dispatch={index} kernel={:?} barrier={} workgroups={} us={each:.2} out={out:?} reads={reads:?} op={}",
            kernels[index],
            barriers.contains(&index),
            workgroups.get(index).copied().unwrap_or(0),
            ops[index]
        );
    }
    println!(
        "graph-profile file={path} dispatches={count} batch_p50_us={:.1} sum_of_dispatches_us={sum:.1}",
        median(batch)
    );
    graph::unclaim(&mut executor::backend(), claim);
    session
        .release(&source, loaded)
        .map_err(|(_, r)| r)
        .expect("released");
    assert!(loan.settle().is_ok());
}

/// **The real detectors answer the same bytes with their Convs lowered** (the YOLOX lowering of
/// TF-P02-080): YOLOX-tiny (31 Convs lowered), the PP-OCR detector at its served 960 canvas (three) and
/// YuNet (none: its one direct Conv has 27 patch rows) are each loaded twice through
/// `GraphSession::load_onnx`, once with every Conv on the direct program and once lowered to the patch
/// matrix and the product over it, and run on the same three inputs; every output is equal byte for byte.
/// The tiled direct walks, which a served plan gives these 3x3 Convs ahead of the lowering, are held off
/// in both passes ([`graph::DirectWalks`]), so the lowering is held on real graphs although none of them
/// is served with it.
/// Each pass's plan is held to its lowered Conv count (none direct; 31, 3 and 0 lowered), so neither
/// pass can run the other's plan unnoticed.
/// Prints each load's run time (median of 50 after 10 warm-up runs). Files under `<test models>/onnx`;
/// a missing one is skipped.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_lowered_detectors_answer_the_direct_plans_bytes() {
    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }
    // (file, bindings, input dims)
    // (file, bindings, input dims, Convs lowered)
    type Detector = (
        &'static str,
        &'static [(&'static str, u64)],
        [u64; 4],
        usize,
    );
    let detectors: [Detector; 3] = [
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            31,
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            &[
                ("DynamicDimension.0", 1),
                ("DynamicDimension.1", 960),
                ("DynamicDimension.2", 960),
            ],
            [1, 3, 960, 960],
            3,
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
    ];
    let lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    for (path, bindings, dims, expected) in detectors {
        let Ok(bytes) = std::fs::read(path) else {
            println!("{path} is not on this machine; skipped");
            continue;
        };
        let elements = usize::try_from(dims.iter().product::<u64>()).expect("count");
        let inputs: Vec<[HostTensor; 1]> = (0..3)
            .map(|k| {
                [HostTensor {
                    dtype: DTYPE_F32,
                    dims: dims.to_vec(),
                    bytes: pixels(2001 + k, elements),
                }]
            })
            .collect();
        let mut answers: Vec<Vec<Vec<HostTensor>>> = Vec::new();
        for direct in [true, false] {
            // the tiled direct walks take these Convs ahead of the lowering: held off in both passes
            let _walks = graph::DirectWalks::for_a_test(&lock);
            let switch = direct.then(|| graph::DirectConvs::for_a_test(&lock));
            let source = loan.current().expect("the operation");
            let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
            let loaded = session
                .load_onnx(
                    &source,
                    &bytes,
                    bindings
                        .iter()
                        .map(|(name, extent)| ((*name).to_owned(), *extent))
                        .collect(),
                    1,
                    1,
                )
                .unwrap_or_else(|f| panic!("{path}: {:?}", f.cause));
            let claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
            let kernels = graph::claimed_kernels(&claim);
            graph::unclaim(&mut executor::backend(), claim);
            let lowered = kernels
                .iter()
                .filter(|kernel| **kernel == GraphKernel::ConvPatches)
                .count();
            assert_eq!(
                lowered,
                if direct { 0 } else { expected },
                "{path} direct={direct}: the plan's lowered Convs"
            );
            drop(switch);
            answers.push(
                inputs
                    .iter()
                    .map(|input| run_host(&mut session, &source, &loaded, 0, input).expect("run"))
                    .collect(),
            );
            let mut times = Vec::new();
            for round in 0..60 {
                let started = Instant::now();
                let _ = run_host(&mut session, &source, &loaded, 0, &inputs[0]).expect("run");
                if round >= 10 {
                    times.push(started.elapsed());
                }
            }
            println!(
                "lowered-detector {path} direct={direct} dispatches={} lowered_convs={lowered} run_graph_p50_us={}",
                kernels.len(),
                median(times).as_micros()
            );
            session
                .release(&source, loaded)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        let (direct, lowered) = (&answers[0], &answers[1]);
        for (k, (a, b)) in direct.iter().zip(lowered).enumerate() {
            assert_eq!(a.len(), b.len());
            for (port, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.dims, y.dims);
                assert!(
                    x.bytes == y.bytes,
                    "{path}: input {k} output {port} differs between the direct and the lowered plan"
                );
            }
            println!(
                "lowered-detector {path} input={k} outputs={} bytes={} identical=true",
                a.len(),
                a.iter().map(|t| t.bytes.len()).sum::<usize>()
            );
        }
    }
    assert!(loan.settle().is_ok());
}

/// Bytes of `count` f32 values from [`signed`] (about ±128) with specials planted every 37th element:
/// NaNs of two payloads and both signs, both infinities, both zeros, subnormals, ±1e30 and ±100 (so a
/// SiLU meets its clamp at ±256, its `e = +∞` select below −88.7, NaN and every sign).
fn planted(seed: u64, count: usize) -> Vec<u8> {
    const SPECIALS: [u32; 12] = [
        0x7fc0_0000,
        0xffc1_2345,
        0x7f80_0000,
        0xff80_0000,
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7149_f2ca,
        0xf149_f2ca,
        0x42c8_0000,
        0xc2c8_0000,
    ];
    let mut bytes = signed(seed, count);
    for (k, chunk) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if k % 37 == 5 {
            chunk.copy_from_slice(&SPECIALS[(k / 37) % SPECIALS.len()].to_le_bytes());
        }
    }
    bytes
}

/// **A plan rewrite answers the bytes of the plan without it**: `written` (its bytes, its input ports'
/// dimensions, the dispatches the rewrite removes) and the real detectors (YOLOX-tiny, the PP-OCR detector
/// at 960, YuNet, each with the dispatches it removes there) are each loaded twice through
/// `GraphSession::load_onnx`, once while `without` holds the rewrite off and once with it, and run on the
/// same inputs: random values, and for `written` planted specials (NaN payloads, infinities, signed zeros,
/// subnormals, ±1e30); every output is equal byte for byte, NaN payloads included. Each pass's plan is
/// held to its dispatch count, so neither pass can run the other's plan unnoticed. Prints each load's run
/// time (median of 50 after 10 warm-up runs). Files under `<test models>/onnx`; a missing one is skipped.
fn both_plans_answer_the_same_bytes(
    label: &str,
    written: (Vec<u8>, &[&[u64]], usize),
    removed: [usize; 3],
    without: &dyn Fn(&std::sync::MutexGuard<'static, ()>) -> Box<dyn std::any::Any>,
) {
    let real: [RealModel; 3] = [
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            removed[0],
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            PPOCR_DET_960,
            [1, 3, 960, 960],
            removed[1],
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            removed[2],
        ),
    ];
    plans_answer_the_same_bytes(label, written, &real, without);
}

/// The PP-OCR detector's bindings at its served 960 canvas.
const PPOCR_DET_960: &[(&str, u64)] = &[
    ("DynamicDimension.0", 1),
    ("DynamicDimension.1", 960),
    ("DynamicDimension.2", 960),
];

/// A real model of [`plans_answer_the_same_bytes`]: its file, its bindings, its one input's dimensions
/// and the dispatches the rewrite removes there.
type RealModel = (
    &'static str,
    &'static [(&'static str, u64)],
    [u64; 4],
    usize,
);

/// [`both_plans_answer_the_same_bytes`] over the real models the caller names.
fn plans_answer_the_same_bytes(
    label: &str,
    written: (Vec<u8>, &[&[u64]], usize),
    real: &[RealModel],
    without: &dyn Fn(&std::sync::MutexGuard<'static, ()>) -> Box<dyn std::any::Any>,
) {
    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }
    // (name, file bytes, bindings, inputs, dispatches removed)
    type Model = (
        &'static str,
        Vec<u8>,
        &'static [(&'static str, u64)],
        Vec<Vec<HostTensor>>,
        usize,
    );
    let tensors = |dims: &[&[u64]], fill: &dyn Fn(u64, usize) -> Vec<u8>, seed: u64| {
        dims.iter()
            .enumerate()
            .map(|(port, dims)| HostTensor {
                dtype: DTYPE_F32,
                dims: dims.to_vec(),
                bytes: fill(
                    seed + 100 * port as u64,
                    usize::try_from(dims.iter().product::<u64>()).expect("count"),
                ),
            })
            .collect::<Vec<_>>()
    };
    let (written, written_dims, written_removed) = written;
    let mut models: Vec<Model> = vec![(
        "written",
        written,
        &[],
        vec![
            tensors(written_dims, &signed, 3001),
            tensors(written_dims, &planted, 3002),
            tensors(written_dims, &planted, 3003),
        ],
        written_removed,
    )];
    for &(path, bindings, dims, fused) in real {
        let Ok(bytes) = std::fs::read(path) else {
            println!("{path} is not on this machine; skipped");
            continue;
        };
        let inputs = (0..3)
            .map(|k| tensors(&[&dims[..]], &pixels, 2001 + k))
            .chain(std::iter::once(tensors(&[&dims[..]], &signed, 2101)))
            .collect();
        models.push((path, bytes, bindings, inputs, fused));
    }
    let lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    for (name, bytes, bindings, inputs, fused) in models {
        let mut answers: Vec<Vec<Vec<HostTensor>>> = Vec::new();
        let mut dispatches = Vec::new();
        for chained in [true, false] {
            let switch = chained.then(|| without(&lock));
            let source = loan.current().expect("the operation");
            let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
            let loaded = session
                .load_onnx(
                    &source,
                    &bytes,
                    bindings
                        .iter()
                        .map(|(name, extent)| ((*name).to_owned(), *extent))
                        .collect(),
                    1,
                    1,
                )
                .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause));
            let claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
            let kernels = graph::claimed_kernels(&claim);
            graph::unclaim(&mut executor::backend(), claim);
            drop(switch);
            dispatches.push(kernels.len());
            answers.push(
                inputs
                    .iter()
                    .map(|input| run_host(&mut session, &source, &loaded, 0, input).expect("run"))
                    .collect(),
            );
            let mut times = Vec::new();
            for round in 0..60 {
                let started = Instant::now();
                let _ = run_host(&mut session, &source, &loaded, 0, &inputs[0]).expect("run");
                if round >= 10 {
                    times.push(started.elapsed());
                }
            }
            println!(
                "{label} {name} without={chained} dispatches={} chains={} run_graph_p50_us={}",
                kernels.len(),
                kernels
                    .iter()
                    .filter(|kernel| **kernel == GraphKernel::Chain)
                    .count(),
                median(times).as_micros()
            );
            session
                .release(&source, loaded)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        assert_eq!(
            dispatches[0],
            dispatches[1] + fused,
            "{name}: the dispatches the rewrite removes"
        );
        let (chained, fused) = (&answers[0], &answers[1]);
        for (k, (a, b)) in chained.iter().zip(fused).enumerate() {
            assert_eq!(a.len(), b.len());
            let mut nans = 0;
            for (port, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.dims, y.dims);
                assert!(
                    x.bytes == y.bytes,
                    "{name}: input {k} output {port} differs between the plans without and with the rewrite"
                );
                nans += floats(&x.bytes).iter().filter(|v| v.is_nan()).count();
            }
            println!(
                "{label} {name} input={k} outputs={} bytes={} nan={nans} identical=true",
                a.len(),
                a.iter().map(|t| t.bytes.len()).sum::<usize>()
            );
        }
    }
    assert!(loan.settle().is_ok());
}

/// **A Conv's SiLU as its epilogue answers the chain's bytes** (TF-P02-080): the written graph of every
/// Conv program with its SiLU in both Mul orders (`graph_tests::silu_graph`, six SiLUs fused, five
/// dispatches fewer: the first branch's chain ran on into the sum), YOLOX-tiny (all 74 fused, 69
/// dispatches fewer), the PP-OCR detector at 960 and YuNet (none: no SiLU), each with every SiLU left in
/// its chain dispatch and fused ([`both_plans_answer_the_same_bytes`]).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_silu_epilogue_answers_the_chains_bytes() {
    #[allow(clippy::cast_precision_loss)]
    let written = super::graph_tests::silu_graph(|k| {
        ((k.wrapping_mul(2_654_435_761) % 2001) as f32 - 1000.0) / 2000.0
    });
    both_plans_answer_the_same_bytes(
        "silu-epilogue",
        (written, &[&[1, 8, 16, 16], &[1, 64, 16, 16]], 5),
        [69, 0, 0],
        &|lock| Box::new(graph::ChainedSilu::for_a_test(lock)),
    );
}

/// **YOLOX's merged copies answer the separate copies' bytes** (TF-P02-080): the written Focus and head
/// (`graph_tests::copies_graph`), YOLOX-tiny (the Focus as one strided view, two head levels written
/// into the outer Concat), the PP-OCR detector at 960 and YuNet (none), each with every Slice and Concat
/// part its own copy and merged ([`both_plans_answer_the_same_bytes`]). The merges take 13 dispatches
/// of each list; both passes place their contiguous copies after (`place_steps`), which takes eight of
/// the written graph's separate parts and five more of YOLOX-tiny's than of its merged list, so the
/// passes differ by 5 and 8 dispatches.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_merged_copies_answer_the_separate_copies_bytes() {
    both_plans_answer_the_same_bytes(
        "merged-copies",
        (super::graph_tests::copies_graph(), &[&[1, 3, 8, 8]], 5),
        [8, 0, 0],
        &|lock| Box::new(graph::SeparateCopies::for_a_test(lock)),
    );
}

/// **The tiled direct walks answer the bytes of the programs before them** (TF-P02-080, TF-P02-104):
/// the written graph of [`super::graph_tests::direct_tile_graph`] (walks of both strides, two with a SiLU
/// epilogue; without the walks two Convs run the direct program and two are lowered) and the real
/// detectors (YOLOX-tiny, the PP-OCR detector at 960, YuNet, YOLO pose and YOLO face), each loaded with
/// every group-one 3x3 Conv on its patch matrix and the product or on the direct program
/// ([`graph::DirectWalks`]) and on its tiled direct walk ([`plans_answer_the_same_bytes`]; a lowered Conv
/// is one dispatch more, which is each model's figure, and
/// `graph_tests::written_3x3_convs_run_the_tiled_direct_walk` holds that the switch changes the
/// programs).
///
/// **Mutation.** A walk multiplies a tap by its neighbour's weight (`+ j` to `+ (j ^ 1)` in the
/// generator's product): every model's outputs differ.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_direct_tile_answers_the_direct_programs_bytes() {
    let real: [RealModel; 5] = [
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            31,
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            PPOCR_DET_960,
            [1, 3, 960, 960],
            3,
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov8n-pose/model.onnx"),
            &[],
            [1, 3, 640, 640],
            44,
        ),
        (
            tenta_test_models::path("onnx/yolov11n-face/model.onnx"),
            &[],
            [1, 3, 640, 640],
            34,
        ),
    ];
    plans_answer_the_same_bytes(
        "direct-tile",
        (
            super::graph_tests::direct_tile_graph(),
            &[&[1, 6, 24, 24]],
            2,
        ),
        &real,
        &|lock| Box::new(graph::DirectWalks::for_a_test(lock)),
    );
}

/// **A Conv's tail answers the bytes of the chain dispatch it replaces** (TF-P02-104):
/// [`super::graph_tests::tail_graph`] (every program that runs a tail: the four walks, the wave with a
/// ragged last tile, both depthwise programs; every operation of the tail, the stream on either side, an
/// operand a channel and one for all, a tail with no operand, a tail behind a bias and a Relu) and the
/// real detectors, each loaded with every tail left in its chain dispatch (`graph::ChainedTails`) and
/// with the tails ([`both_plans_answer_the_same_bytes`], planted specials on the written graph: NaN
/// payloads, infinities, signed zeros, subnormals). PP-OCR det loses 52 dispatches of 149; the YOLO
/// detectors and YuNet have no chain behind a Conv (their SiLU is the epilogue) and lose none.
///
/// **Mutations** of the generator's `graph_conv::tail`, each failing this test on the written graph
/// (`evidence/TF-P02-104/amd-graph-conv-tail-20261130.md`): the tail skipped; a neighbour channel's
/// operand; the first channel's operand for every channel; every second operation skipped; the
/// second operand read where the first lies; `alpha` and `beta` swapped in the HardSwish and in the
/// HardSigmoid; the Relu dropped; each of the four binary forms with its operands in the other
/// order (the planted NaN operands: the payload is the instruction's first NaN operand's); a Mul run
/// as an Add; a HardSigmoid run as a HardSwish; a later tile reading the first tile's operands, in
/// the direct family, the walks and the wave. The HardSwish's product in the other order moves no
/// bit and no test: its HardSigmoid is never a NaN, so the two orders are one answer.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_conv_tail_answers_its_chains_bytes() {
    let real: [RealModel; 5] = [
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            PPOCR_DET_960,
            [1, 3, 960, 960],
            52,
        ),
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            6,
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov8n-pose/model.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov11n-face/model.onnx"),
            &[],
            [1, 3, 640, 640],
            2,
        ),
    ];
    plans_answer_the_same_bytes(
        "conv-tail",
        (
            super::graph_tests::tail_graph(),
            &[&[1, 6, 400, 400], &[1, 6, 100, 100], &[1, 6, 50, 50]],
            7,
        ),
        &real,
        &|lock| Box::new(graph::ChainedTails::for_a_test(lock)),
    );
}

/// **A Sigmoid in a Conv's tail answers its dispatch's bytes** (TF-P02-104, the gate of a squeeze-and-excitation
/// block): [`super::graph_tests::sigmoid_tail_graph`] (every program that runs a tail with a Sigmoid in it: alone,
/// behind an Add, a Mul and the Relu, before a Mul; a stream past the sequence's clamp on both sides, an infinity
/// and a NaN of its own payload among its values) and HSEmotion, whose sixteen gates' Sigmoids were dispatches of
/// their own (and whose nine residual sums are the tails' too: 25 dispatches), each loaded with every tail left in
/// its chain dispatch (`graph::ChainedTails`) and with the tails
/// ([`plans_answer_the_same_bytes`], planted specials on the written graph). The tail runs the Unary program's
/// sequence on the value the dispatch would have loaded back, so every byte is equal. The written graph is then
/// loaded with the walks held off (`graph::DirectWalks`), where its four 3x3 Convs run the direct program with
/// the same tails: the eighth program answers the walks' bytes.
///
/// **Mutations.** In the generator's tail: the Sigmoid run as the Relu (its label after the Relu's values); the
/// Sigmoid of the first value alone; in the host's block the Sigmoid's code written as the HardSigmoid's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_sigmoid_in_a_convs_tail_answers_its_dispatchs_bytes() {
    plans_answer_the_same_bytes(
        "conv-tail-sigmoid",
        (
            super::graph_tests::sigmoid_tail_graph(),
            &[&[1, 6, 400, 400], &[1, 6, 100, 100], &[1, 6, 50, 50]],
            7,
        ),
        &[(
            tenta_test_models::path("onnx/hsemotion/enet_b0_8_best_afew.onnx"),
            &[("batch_size", 1)],
            [1, 3, 224, 224],
            25,
        )],
        &|lock| Box::new(graph::ChainedTails::for_a_test(lock)),
    );
    // the direct program's own tail: the four 3x3 Convs with the walks held off, the same dispatches
    plans_answer_the_same_bytes(
        "direct-tail-sigmoid",
        (
            super::graph_tests::sigmoid_tail_graph(),
            &[&[1, 6, 400, 400], &[1, 6, 100, 100], &[1, 6, 50, 50]],
            0,
        ),
        &[],
        &|lock| Box::new(graph::DirectWalks::for_a_test(lock)),
    );
}

/// **A residual sum in a pointwise Conv's tail answers the Add's bytes** (TF-P02-104, a residual connection):
/// [`super::graph_tests::tail_sum_graph`] (the wave's sum with a tensor the seat computes and with an input, the
/// stream first and second, beside a bias of the tail's list and before a Relu; two images, a plane of an odd
/// count of pixels, a ragged tile of channels, a stream of NaNs and infinities, a NaN of the stream beside a NaN
/// of another payload in the tensor, whichever is first) loaded with every tail left in its
/// chain dispatch (`graph::ChainedTails`) and with the tails ([`plans_answer_the_same_bytes`], planted specials).
/// The tail adds the element the Add would have loaded, in the Add's order, so every byte is equal. The files
/// with residual sums behind pointwise Convs are held by the tests beside this one: HSEmotion's nine
/// ([`a_sigmoid_in_a_convs_tail_answers_its_dispatchs_bytes`]) and the face detector's two
/// ([`the_conv_tail_answers_its_chains_bytes`]).
///
/// The same graphs hold the wave's store (a lane's two pixels one run of bytes, the last lane of an odd plane its
/// one pixel) and, in the tests of the walks, a ragged row's (a whole quad one run, the row's last lane pixel by
/// pixel).
///
/// **Mutations.** In the generator: the sum's operands exchanged where the stream is second, and where it is
/// first; the tensor not moved
/// to the batch; not moved to the tile's first channel; the wave's store without the lanes of one pixel; a
/// walk's ragged store without the row's last lane; the whole quads of a ragged row stored a channel off. In the
/// host's block: the two codes exchanged; the tensor's address not written.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_residual_sum_in_a_convs_tail_answers_the_adds_bytes() {
    plans_answer_the_same_bytes(
        "conv-tail-sum",
        (super::graph_tests::tail_sum_graph(), &[&[2, 11, 13, 13]], 5),
        &[],
        &|lock| Box::new(graph::ChainedTails::for_a_test(lock)),
    );
}

/// **A plan with the narrow wave answers the wide wave's bytes** (TF-P02-104): the written graphs of
/// [`super::graph_tests::tail_sum_graph`] (five pointwise Convs with residual sums in their tails, NaNs of
/// several payloads in their weights) and [`super::graph_tests::silu_graph`] (pointwise Convs and a product
/// over a patch matrix with their SiLU epilogues), and the real models whose Convs the rule moves (HSEmotion:
/// 61 of its 64 wave products; YOLOX-tiny, YuNet, YOLO pose and YOLO face), each loaded with every wave product
/// on the wide wave ([`graph::WideWaves`]) and with the wave the Conv's own outputs choose
/// (`graph::POINTWISE_WAVE_WIDE_OUTPUTS`; [`plans_answer_the_same_bytes`]). Only the program changes, so the
/// dispatch counts are equal, and `graph_tests::a_convs_own_outputs_choose_its_wave` holds that the switch
/// changes it. The tails are the wide wave's own code, so its sums are held here against the narrow wave's,
/// which [`a_residual_sum_in_a_convs_tail_answers_the_adds_bytes`] holds against the Adds.
///
/// **Mutations**: those of `emitter::graph_device_tests::the_pointwise_wave_answers_the_direct_and_the_tiled_bits`.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_narrow_wave_answers_the_wide_waves_bytes() {
    plans_answer_the_same_bytes(
        "narrow-wave-sums",
        (super::graph_tests::tail_sum_graph(), &[&[2, 11, 13, 13]], 0),
        &[],
        &|lock| Box::new(graph::WideWaves::for_a_test(lock)),
    );
    let real: [RealModel; 5] = [
        (
            tenta_test_models::path("onnx/hsemotion/enet_b0_8_best_afew.onnx"),
            &[("batch_size", 1)],
            [1, 3, 224, 224],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            0,
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov8n-pose/model.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov11n-face/model.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
    ];
    #[allow(clippy::cast_precision_loss)]
    let written = super::graph_tests::silu_graph(|k| {
        ((k.wrapping_mul(2_654_435_761) % 2001) as f32 - 1000.0) / 2000.0
    });
    plans_answer_the_same_bytes(
        "narrow-wave",
        (written, &[&[1, 8, 16, 16], &[1, 64, 16, 16]], 0),
        &real,
        &|lock| Box::new(graph::WideWaves::for_a_test(lock)),
    );
}

/// **A Pad read as its Conv's padding answers the Pad's bytes** (the ADR-0045 amendment of 2026-11-30, a Pad
/// is its Conv's padding): the written graph of [`super::graph_tests::pad_graph`] (a Pad by `+0.0` before every
/// Conv program: the four walks, the direct program, the patch matrix, the two depthwise programs, one of them
/// a Conv with padding of its own; two infinite weights, whose products with a padding position are NaNs; a
/// Pad by 0.5, which stays) and HSEmotion (the five strided Convs of its EfficientNet, padded below and on the
/// right), each loaded with every Pad a copy dispatch ([`graph::UnfoldedPads`]) and with the Pads the planner
/// folds ([`plans_answer_the_same_bytes`], planted specials on the written graph). A Conv program reads a
/// padding position as `+0.0` and takes its product like any other tap, so every byte is equal.
///
/// **Mutations.** In the planner, the amounts read `[left, top, right, bottom]`: the Conv padded one above and
/// one on the right answers other bytes. In the planner, a Pad by any constant folds: the Conv behind the Pad
/// by 0.5 answers other bytes. In AMD's folded Conv, the rows above given the amount below and the other way
/// round: every Conv padded below alone answers other bytes.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_pad_read_as_its_convs_padding_answers_the_pads_bytes() {
    plans_answer_the_same_bytes(
        "folded-pads",
        (
            super::graph_tests::pad_graph(),
            &[&[1, 6, 200, 200], &[1, 6, 50, 50], &[1, 6, 50, 50]],
            9,
        ),
        &[(
            tenta_test_models::path("onnx/hsemotion/enet_b0_8_best_afew.onnx"),
            &[("batch_size", 1)],
            [1, 3, 224, 224],
            5,
        )],
        &|lock| Box::new(graph::UnfoldedPads::for_a_test(lock)),
    );
}

/// **The direct program's tail answers the walks' bytes** (TF-P02-104): the written graphs of
/// [`super::graph_tests::tail_graph`] and [`super::graph_tests::tail_lowering_graph`], each loaded with
/// the walks held off (`graph::DirectWalks`: a 3x3 Conv that took a tail runs the direct program with
/// it, never a patch matrix) and on the walks; the dispatch counts are equal, only the program
/// changes. With [`the_conv_tail_answers_its_chains_bytes`] this holds the direct program's tail
/// to the chain's bytes for a Conv of group one, which the plan runs on a walk.
///
/// **Mutation.** The direct family's tail reads the first channel's operand for every channel of a
/// tile (`s_min_u32 s{into}, 0, s{LAST}` in the generator): both graphs' outputs differ.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_direct_programs_tail_answers_the_walks_bytes() {
    plans_answer_the_same_bytes(
        "direct-tail",
        (
            super::graph_tests::tail_graph(),
            &[&[1, 6, 400, 400], &[1, 6, 100, 100], &[1, 6, 50, 50]],
            0,
        ),
        &[],
        &|lock| Box::new(graph::DirectWalks::for_a_test(lock)),
    );
    plans_answer_the_same_bytes(
        "direct-tail-lowering",
        (
            super::graph_tests::tail_lowering_graph(),
            &[&[1, 8, 24, 24]],
            0,
        ),
        &[],
        &|lock| Box::new(graph::DirectWalks::for_a_test(lock)),
    );
}

/// **A HardSwish between two elementwise runs answers the bytes of its three dispatches** (TF-P02-080):
/// [`super::graph_tests::hardswish_graph`] (both Mul orders, a chain tail and a plain Mul tail, and one
/// HardSigmoid whose input has another reader, a chain of its own that reads that input from memory;
/// four chains against thirteen dispatches) and the real detectors (PP-OCR det's 24
/// PP-LCNet blocks fold, 48 dispatches fewer; YOLOX-tiny and YuNet have no HardSigmoid), each loaded with
/// every HardSigmoid and its Mul their own dispatches and folded ([`both_plans_answer_the_same_bytes`],
/// planted specials on the written graph: NaN payloads, infinities, signed zeros, subnormals).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_hardswish_chain_answers_its_dispatches_bytes() {
    both_plans_answer_the_same_bytes(
        "hardswish",
        (super::graph_tests::hardswish_graph(), &[&[1, 8, 16, 16]], 9),
        [0, 48, 0],
        &|lock| Box::new(graph::ChainedHardSwish::for_a_test(lock)),
    );
}

/// **A gate's HardSigmoid in a chain answers its own dispatch's bytes** (TF-P02-080): [`super::graph_tests::gate_graph`]
/// and the real detectors (PP-OCR det: eight squeeze-excitation gates chain, ten dispatches fewer; YOLOX-tiny and YuNet have
/// no HardSigmoid), each loaded with every HardSigmoid its own Unary dispatch and chained
/// ([`both_plans_answer_the_same_bytes`], planted specials on the written graph).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_chained_hardsigmoid_answers_its_dispatchs_bytes() {
    both_plans_answer_the_same_bytes(
        "chained-hardsigmoid",
        (
            super::graph_tests::gate_graph(),
            &[&[1, 8, 16, 16], &[1, 8, 1, 1]],
            1,
        ),
        [0, 10, 0],
        &|lock| Box::new(graph::SeparateHardSigmoids::for_a_test(lock)),
    );
}

/// **The review's graphs answer the same bytes on both plans** (the barriers of the rewritten list
/// and the nested-Concat merge, TF-P02-080): [`super::graph_tests::silu_overwrite_graph`] with its two
/// SiLUs chained and as epilogues (the second fused Conv's input is overwritten by the next dispatch,
/// now behind a barrier), [`super::graph_tests::silu_with_another_reader_graph`] (its SiLU stays
/// chained on both plans), [`super::graph_tests::copies_graph_of`] over a batch of two with every copy
/// separate and merged, and [`super::graph_tests::repeated_inner_concat_graph`] (an inner Concat named
/// twice: nothing is scattered, both halves of the outer result are written); each with the real
/// detectors ([`both_plans_answer_the_same_bytes`]; YOLOX-tiny's separate and merged lists differ by
/// eight dispatches once both placed their contiguous copies, and a batch of two has none to place). A race is a matter of timing, so equal bytes here
/// do not prove a barrier; the host control `the_barriers_follow_the_rewritten_list` does.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_reviewed_rewrites_answer_the_unrewritten_bytes() {
    both_plans_answer_the_same_bytes(
        "silu-overwrite",
        (
            super::graph_tests::silu_overwrite_graph(),
            &[&[1, 32, 16, 16]],
            2,
        ),
        [69, 0, 0],
        &|lock| Box::new(graph::ChainedSilu::for_a_test(lock)),
    );
    both_plans_answer_the_same_bytes(
        "silu-another-reader",
        (
            super::graph_tests::silu_with_another_reader_graph(),
            &[&[1, 8, 16, 16]],
            0,
        ),
        [69, 0, 0],
        &|lock| Box::new(graph::ChainedSilu::for_a_test(lock)),
    );
    both_plans_answer_the_same_bytes(
        "merged-copies-batch-two",
        (super::graph_tests::copies_graph_of(2), &[&[2, 3, 8, 8]], 13),
        [8, 0, 0],
        &|lock| Box::new(graph::SeparateCopies::for_a_test(lock)),
    );
    both_plans_answer_the_same_bytes(
        "repeated-inner-concat",
        (
            super::graph_tests::repeated_inner_concat_graph(),
            &[&[1, 1, 4], &[1, 1, 4]],
            0,
        ),
        [8, 0, 0],
        &|lock| Box::new(graph::SeparateCopies::for_a_test(lock)),
    );
}

/// **The placed copies answer the copy dispatches' bytes** (the ADR-0045 amendment of 2026-11-30, placed
/// copies): [`super::graph_tests::placed_graph`] (a split and its Concat, values read again after they
/// were joined, an input operand and an operand of two Concats, which stay copies; six dispatches fewer,
/// planted specials) and the real detectors (YOLOX-tiny 31 fewer, the PP-OCR detector at 960 four, YuNet
/// none, YOLO pose 64 and YOLO face 71: the halves of their split blocks and the Concats that join them),
/// each loaded with every Slice and Concat part a copy dispatch and with the contiguous ones placed
/// ([`plans_answer_the_same_bytes`]).
///
/// **Mutation.** `place_steps` keeps the arena plan it had (the dispatches go, the values stay where
/// they lay): the written graph's and every YOLO's outputs differ.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_placed_copies_answer_the_copy_dispatches_bytes() {
    let real: [RealModel; 5] = [
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            31,
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            PPOCR_DET_960,
            [1, 3, 960, 960],
            4,
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov8n-pose/model.onnx"),
            &[],
            [1, 3, 640, 640],
            64,
        ),
        (
            tenta_test_models::path("onnx/yolov11n-face/model.onnx"),
            &[],
            [1, 3, 640, 640],
            71,
        ),
    ];
    plans_answer_the_same_bytes(
        "placed-copies",
        (super::graph_tests::placed_graph(), &[&[1, 32, 8, 8]], 6),
        &real,
        &|lock| Box::new(graph::UnplacedCopies::for_a_test(lock)),
    );
}

/// **The wave product answers the bytes of the programs before it** (TF-P02-104): the written graph of
/// [`super::graph_tests::silu_graph`] (pointwise Convs of 8 and 64 channels and a lowered 5x5 Conv, each
/// with its SiLU epilogue; planted specials) and the real detectors (YOLOX-tiny, the PP-OCR detector at
/// 960, YuNet, YOLO pose and YOLO face), each loaded with every pointwise Conv and every product over a
/// patch matrix on the tiled product or the direct program ([`graph::TiledProducts`]) and on the
/// pointwise program, the wave product ([`plans_answer_the_same_bytes`]; only the program changes, and
/// `graph_tests::a_convs_silu_runs_as_its_epilogue` holds that the switch changes it). The dispatch
/// counts are equal but the PP-OCR detector's and YOLOX-tiny's: the tiled product runs no tail
/// ([`the_conv_tail_answers_its_chains_bytes`]), so the chains behind 38 of the detector's pointwise Convs
/// and the six Sigmoids of YOLOX-tiny's head stay their own dispatches there.
///
/// **Mutation.** The wave's walk multiplies an input channel by its neighbour's weight
/// (`weight(body % 2, i) + (u ^ 1)` in the generator): every model's outputs differ.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_wave_product_answers_the_tiled_products_bytes() {
    let real: [RealModel; 5] = [
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
            [1, 3, 416, 416],
            6,
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            PPOCR_DET_960,
            [1, 3, 960, 960],
            38,
        ),
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov8n-pose/model.onnx"),
            &[],
            [1, 3, 640, 640],
            0,
        ),
        (
            tenta_test_models::path("onnx/yolov11n-face/model.onnx"),
            &[],
            [1, 3, 640, 640],
            // the wave takes two residual sums as its tail's, which the tile leaves Adds
            2,
        ),
    ];
    #[allow(clippy::cast_precision_loss)]
    let written = super::graph_tests::silu_graph(|k| {
        ((k.wrapping_mul(2_654_435_761) % 2001) as f32 - 1000.0) / 2000.0
    });
    plans_answer_the_same_bytes(
        "wave-product",
        (written, &[&[1, 8, 16, 16], &[1, 64, 16, 16]], 0),
        &real,
        &|lock| Box::new(graph::TiledProducts::for_a_test(lock)),
    );
}

// ---- profile version 6: a Supertonic-shaped subgraph through the one entry ---------------------

/// A minimal ONNX writer (the S2 generator's field layout, as `tenta-model-runtime`'s v6 tests write it).
pub(super) mod onnx_writer {
    pub fn varint(mut value: u64) -> Vec<u8> {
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

    pub fn ld(number: u64, payload: &[u8]) -> Vec<u8> {
        [
            varint(number << 3 | 2),
            varint(payload.len() as u64),
            payload.to_vec(),
        ]
        .concat()
    }

    pub fn vi(number: u64, value: u64) -> Vec<u8> {
        [varint(number << 3), varint(value)].concat()
    }

    pub fn value_info(name: &str, dims: &[u64]) -> Vec<u8> {
        value_info_of(name, dims, 1)
    }

    /// A value of ONNX element type `element` (1 float, 7 int64).
    pub fn value_info_of(name: &str, dims: &[u64], element: u64) -> Vec<u8> {
        let shape: Vec<u8> = dims.iter().flat_map(|d| ld(1, &vi(1, *d))).collect();
        let tensor_type = [vi(1, element), ld(2, &shape)].concat();
        [ld(1, name.as_bytes()), ld(2, &ld(1, &tensor_type))].concat()
    }

    pub fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
        let mut body: Vec<u8> = inputs.iter().flat_map(|i| ld(1, i.as_bytes())).collect();
        body.extend(outputs.iter().flat_map(|o| ld(2, o.as_bytes())));
        body.extend(ld(3, outputs[0].as_bytes()));
        body.extend(ld(4, op.as_bytes()));
        body.extend(attributes.iter().flat_map(|a| ld(5, a)));
        body
    }

    pub fn model(
        nodes: &[Vec<u8>],
        initializers: &[Vec<u8>],
        inputs: &[Vec<u8>],
        output: &[u8],
    ) -> Vec<u8> {
        model_at(19, nodes, initializers, inputs, output)
    }

    /// [`model`] importing the default operator set at `opset` (ReduceMax takes `axes` as an attribute up to opset 13).
    pub fn model_at(
        opset: u64,
        nodes: &[Vec<u8>],
        initializers: &[Vec<u8>],
        inputs: &[Vec<u8>],
        output: &[u8],
    ) -> Vec<u8> {
        let mut graph: Vec<u8> = nodes.iter().flat_map(|n| ld(1, n)).collect();
        graph.extend(ld(2, b"g"));
        graph.extend(initializers.iter().flat_map(|t| ld(5, t)));
        graph.extend(inputs.iter().flat_map(|i| ld(11, i)));
        graph.extend(ld(12, output));
        [
            vi(1, 6),
            ld(8, &[ld(1, b""), vi(2, opset)].concat()),
            ld(7, &graph),
        ]
        .concat()
    }

    pub fn int_attribute(name: &str, value: i64) -> Vec<u8> {
        [ld(1, name.as_bytes()), vi(3, value as u64), vi(20, 2)].concat()
    }

    /// A float attribute (`AttributeProto.f`, field 2, a fixed 32-bit word; type FLOAT = 1).
    pub fn float_attribute(name: &str, value: f32) -> Vec<u8> {
        let mut body = ld(1, name.as_bytes());
        body.push(2 << 3 | 5);
        body.extend(value.to_le_bytes());
        body.extend(vi(20, 1));
        body
    }

    /// A text attribute (`AttributeProto.s`, field 4; type STRING = 3).
    pub fn text_attribute(name: &str, value: &str) -> Vec<u8> {
        [ld(1, name.as_bytes()), ld(4, value.as_bytes()), vi(20, 3)].concat()
    }

    pub fn ints_attribute(name: &str, values: &[i64]) -> Vec<u8> {
        let mut body = ld(1, name.as_bytes());
        body.extend(values.iter().flat_map(|v| vi(8, *v as u64)));
        body.extend(vi(20, 7));
        body
    }

    pub fn floats(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
        let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
        body.extend(vi(2, 1));
        body.extend(ld(8, name.as_bytes()));
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        body.extend(ld(9, &raw));
        body
    }

    /// An `int64` initializer (a Slice's or a Reshape's constant operands).
    pub fn int64s(name: &str, dims: &[u64], values: &[i64]) -> Vec<u8> {
        let mut body: Vec<u8> = dims.iter().flat_map(|d| vi(1, *d)).collect();
        body.extend(vi(2, 7));
        body.extend(ld(8, name.as_bytes()));
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        body.extend(ld(9, &raw));
        body
    }

    pub fn conv(kernel: i64, dilation: i64, pad: i64, group: i64) -> Vec<Vec<u8>> {
        vec![
            ints_attribute("kernel_shape", &[kernel]),
            ints_attribute("dilations", &[dilation]),
            ints_attribute("pads", &[pad, pad]),
            int_attribute("group", group),
        ]
    }
}

/// Finite SplitMix64 values in `[-scale, scale)`.
fn uniform(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    splitmix(seed, count)
        .into_iter()
        .map(|z| ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale)
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// **A Supertonic-shaped profile version 6 subgraph on the card, through `GraphSession::load_onnx`**
/// (TF-P02-082): a ConvNeXt block of the vocoder — the one-dimensional depthwise Conv (kernel 7,
/// dilation 2, 64 groups), the pointwise 64 → 256 (the tiled product), GELU as `x · (erf(x / √2) + 1) /
/// 2`, the pointwise 256 → 64, PRelu and the residual — then every other version 6 operator (Tanh, Sin,
/// Cos, Softplus, Exp, Reciprocal, Clip) and a mask path (Equal into the bool byte, Cast to f32 and to
/// bool, Where). Every version 6 operator runs on the card; the answer is held bit for bit to the same
/// steps composed from the CPU oracle's kernels (`tenta_backend_cpu::graph_kernels`), in both hosting
/// modes, both seats and repeated runs.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn version_six_subgraph_on_the_card() {
    use onnx_writer::{conv, floats as initializer, int_attribute, model, node, value_info};
    use tenta_backend_cpu::graph_kernels as cpu;
    const C: u64 = 64;
    const H: u64 = 256;
    const W: u64 = 40;
    let dw_w = uniform(1, (C * 7) as usize, 0.4);
    let dw_b = uniform(2, C as usize, 0.1);
    let pw1_w = uniform(3, (H * C) as usize, 0.15);
    let pw1_b = uniform(4, H as usize, 0.1);
    let pw2_w = uniform(5, (C * H) as usize, 0.07);
    let pw2_b = uniform(6, C as usize, 0.1);
    let slope = uniform(7, C as usize, 0.3);
    let bytes = model(
        &[
            node(
                "Conv",
                &["x", "dw_w", "dw_b"],
                &["h"],
                &conv(7, 2, 6, C as i64),
            ),
            node("Conv", &["h", "pw1_w", "pw1_b"], &["u"], &conv(1, 1, 0, 1)),
            node("Div", &["u", "sqrt2"], &["ud"], &[]),
            node("Erf", &["ud"], &["e"], &[]),
            node("Add", &["e", "one"], &["e1"], &[]),
            node("Mul", &["u", "e1"], &["g"], &[]),
            node("Mul", &["g", "half"], &["gelu"], &[]),
            node(
                "Conv",
                &["gelu", "pw2_w", "pw2_b"],
                &["v"],
                &conv(1, 1, 0, 1),
            ),
            node("PRelu", &["v", "slope"], &["pr"], &[]),
            node("Add", &["pr", "x"], &["res"], &[]),
            node("Tanh", &["res"], &["t"], &[]),
            node("Sin", &["t"], &["s"], &[]),
            node("Cos", &["res"], &["co"], &[]),
            node("Add", &["s", "co"], &["sc"], &[]),
            node("Softplus", &["sc"], &["sp"], &[]),
            node("Exp", &["t"], &["ex"], &[]),
            node("Reciprocal", &["ex"], &["rc"], &[]),
            node("Mul", &["sp", "rc"], &["m1"], &[]),
            node("Clip", &["m1", "lo", "hi"], &["cl"], &[]),
            node("Equal", &["mask", "zero"], &["off"], &[]),
            node("Where", &["off", "zero", "cl"], &["y0"], &[]),
            node("Cast", &["off"], &["offf"], &[int_attribute("to", 1)]),
            node("Cast", &["mask"], &["on"], &[int_attribute("to", 9)]),
            node("Where", &["on", "y0", "offf"], &["y1"], &[]),
            node("Add", &["y1", "offf"], &["y"], &[]),
        ],
        &[
            initializer("dw_w", &[C, 1, 7], &dw_w),
            initializer("dw_b", &[C], &dw_b),
            initializer("pw1_w", &[H, C, 1], &pw1_w),
            initializer("pw1_b", &[H], &pw1_b),
            initializer("pw2_w", &[C, H, 1], &pw2_w),
            initializer("pw2_b", &[C], &pw2_b),
            initializer("slope", &[C, 1], &slope),
            initializer("sqrt2", &[1], &[std::f32::consts::SQRT_2]),
            initializer("one", &[1], &[1.0]),
            initializer("half", &[1], &[0.5]),
            initializer("zero", &[1], &[0.0]),
            initializer("lo", &[], &[-0.75]),
            initializer("hi", &[], &[2.5]),
        ],
        &[value_info("x", &[1, C, W]), value_info("mask", &[1, 1, W])],
        &value_info("y", &[1, C, W]),
    );
    // the oracle: the same steps through the CPU oracle's kernels
    let d = |dims: &[u64]| cpu::Dims::of(dims).expect("dims");
    let oracle = |x: &[f32], mask: &[f32]| -> Vec<u8> {
        let (xc, xh, hw) = ([1, C, W], [1, H, W], [1, C, 1, W]);
        let n = |dims: &[u64]| dims.iter().product::<u64>() as usize * 4;
        let conv =
            |input: &[u8], id: [u64; 4], w: &[f32], wd: [u64; 4], b: &[f32], group, k, dil, pad| {
                let od = [1, wd[0], 1, id[3] + 2 * pad - (k - 1) * dil];
                let mut out = vec![0_u8; n(&od)];
                cpu::conv_f32(
                    input,
                    d(&id),
                    &bytes_of(w),
                    d(&wd),
                    Some(&bytes_of(b)),
                    cpu::ConvParams {
                        group,
                        kernel: [1, k],
                        pads: [0, pad, 0, pad],
                        strides: [1, 1],
                        dilations: [1, dil],
                    },
                    &mut out,
                    d(&od),
                );
                out
            };
        type Binary = fn(&[u8], cpu::Dims, &[u8], cpu::Dims, &mut [u8], cpu::Dims);
        let binary = |op: Binary, a: &[u8], ad: &[u64], b: &[u8], bd: &[u64], od: &[u64]| {
            let mut out = vec![0_u8; n(od)];
            op(a, d(ad), b, d(bd), &mut out, d(od));
            out
        };
        let add: Binary =
            |a, ad, b, bd, out, od| cpu::binary_f32(|p, q| p + q, a, ad, b, bd, out, od);
        type Unary = fn(&[u8], &mut [u8], usize);
        let unary = |op: Unary, a: &[u8]| {
            let mut out = vec![0_u8; a.len()];
            op(a, &mut out, a.len() / 4);
            out
        };
        let s = |v: f32| bytes_of(&[v]);
        let x = bytes_of(x);
        let h = conv(&x, hw, &dw_w, [C, 1, 1, 7], &dw_b, C, 7, 2, 6);
        let u = conv(&h, hw, &pw1_w, [H, C, 1, 1], &pw1_b, 1, 1, 1, 0);
        let ud = binary(
            cpu::div_f32,
            &u,
            &xh,
            &s(std::f32::consts::SQRT_2),
            &[1],
            &xh,
        );
        let e = unary(cpu::erf_f32, &ud);
        let e1 = binary(add, &e, &xh, &s(1.0), &[1], &xh);
        let g = binary(cpu::mul_f32, &u, &xh, &e1, &xh, &xh);
        let gelu = binary(cpu::mul_f32, &g, &xh, &s(0.5), &[1], &xh);
        let v = conv(
            &gelu,
            [1, H, 1, W],
            &pw2_w,
            [C, H, 1, 1],
            &pw2_b,
            1,
            1,
            1,
            0,
        );
        let pr = binary(cpu::prelu_f32, &v, &xc, &bytes_of(&slope), &[C, 1], &xc);
        let res = binary(add, &pr, &xc, &x, &xc, &xc);
        let t = unary(cpu::tanh_f32, &res);
        let sn = unary(cpu::sin_f32, &t);
        let co = unary(cpu::cos_f32, &res);
        let sc = binary(add, &sn, &xc, &co, &xc, &xc);
        let sp = unary(cpu::softplus_f32, &sc);
        let ex = unary(cpu::exp_f32, &t);
        let rc = unary(cpu::reciprocal_f32, &ex);
        let m1 = binary(cpu::mul_f32, &sp, &xc, &rc, &xc, &xc);
        let mut cl = vec![0_u8; m1.len()];
        cpu::clip_f32(
            &m1,
            Some((-0.75_f32).to_bits()),
            Some(2.5_f32.to_bits()),
            &mut cl,
            m1.len() / 4,
        );
        let mask = bytes_of(mask);
        let mut off = vec![0_u8; W as usize];
        cpu::equal_f32(
            &mask,
            d(&[1, 1, W]),
            &s(0.0),
            d(&[1]),
            &mut off,
            d(&[1, 1, W]),
        );
        let mut y0 = vec![0_u8; n(&xc)];
        cpu::where_f32(
            &off,
            d(&[1, 1, W]),
            &s(0.0),
            d(&[1]),
            &cl,
            d(&xc),
            &mut y0,
            d(&xc),
        );
        let mut offf = vec![0_u8; W as usize * 4];
        cpu::cast_f32_u8(&off, 100, 66, &mut offf, W as usize);
        let mut on = vec![0_u8; W as usize];
        cpu::cast_f32_u8(&mask, 66, 100, &mut on, W as usize);
        let mut y1 = vec![0_u8; n(&xc)];
        cpu::where_f32(
            &on,
            d(&[1, 1, W]),
            &y0,
            d(&xc),
            &offf,
            d(&[1, 1, W]),
            &mut y1,
            d(&xc),
        );
        binary(add, &y1, &xc, &offf, &[1, 1, W], &xc)
    };
    let cases: Vec<(Vec<f32>, Vec<f32>)> = (0..3_u64)
        .map(|seed| {
            let x = uniform(100 + seed, (C * W) as usize, 3.0);
            let mask: Vec<f32> = (0..W)
                .map(|k| if (k + seed) % 5 == 0 { 0.0 } else { 1.0 })
                .collect();
            (x, mask)
        })
        .collect();
    let wants: Vec<Vec<u8>> = cases.iter().map(|(x, m)| oracle(x, m)).collect();
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: UNREACHED_LIMIT,
            device: Some(UNREACHED_LIMIT),
        }));
        let mut session = hosted.session(Arc::clone(&charges));
        let graph = session
            .load_onnx(&source, &bytes, Vec::new(), 2, 1)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        let mut digests = Vec::new();
        for ((x, mask), want) in cases.iter().zip(&wants) {
            let inputs = [
                HostTensor {
                    dtype: DTYPE_F32,
                    dims: vec![1, C, W],
                    bytes: bytes_of(x),
                },
                HostTensor {
                    dtype: DTYPE_F32,
                    dims: vec![1, 1, W],
                    bytes: bytes_of(mask),
                },
            ];
            let first = run_host(&mut session, &source, &graph, 0, &inputs).expect("a run");
            let got = &first[0].bytes;
            let identical = got
                .as_chunks::<4>()
                .0
                .iter()
                .zip(want.as_chunks::<4>().0)
                .filter(|(a, b)| a == b)
                .count();
            println!(
                "tf-p02-082 amd v6-subgraph {mode} elements={} identical={identical}",
                want.len() / 4
            );
            assert_eq!(got, want, "{mode}: bit for bit with the CPU oracle's steps");
            let other = run_host(&mut session, &source, &graph, 1, &inputs).expect("seat 1");
            assert_eq!(first, other, "{mode}: seats 0 and 1");
            for _ in 0..20 {
                let again = run_host(&mut session, &source, &graph, 0, &inputs).expect("again");
                assert_eq!(first, again, "{mode}: repeated runs");
            }
            digests.push(digest(&first));
        }
        println!("tf-p02-082 amd v6-subgraph {mode} digests={digests:?}");
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!(
            (charges.charged(), charges.device_charged()),
            (0, 0),
            "{mode}"
        );
        assert!(loan.settle().is_ok(), "{mode}");
    });
}

/// **Where a Supertonic-3 graph's time goes on the card** (a diagnostic, not a gate result): each of the four graphs of the
/// bundle in `TENTA_SUPERTONIC_DIR` (default `<test models>/onnx/tts-supertonic-3`) loaded through `GraphSession::load_onnx`
/// at `T = 128`, `L = 160`, its whole dispatch batch timed (median of 41 after 10), then each dispatch alone (median of 7),
/// summed by program and by operator. A dispatch alone carries one batch's submission and completion, so the per-program
/// sums are an upper bound; their ranking is what the optimisation reads.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic that reads the Supertonic-3 bundle"]
fn diagnostic_supertonic_time_on_the_card() {
    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }
    let dir = PathBuf::from(
        env::var("TENTA_SUPERTONIC_DIR")
            .unwrap_or_else(|_| tenta_test_models::path("onnx/tts-supertonic-3").to_owned()),
    );
    let only = env::var("TENTA_SUPERTONIC_GRAPH").ok();
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    for (graph, bindings) in [
        (
            "duration_predictor",
            vec![("batch_size", 1), ("text_length", 128)],
        ),
        (
            "text_encoder",
            vec![("batch_size", 1), ("text_length", 128)],
        ),
        (
            "vector_estimator",
            vec![
                ("batch_size", 1),
                ("text_length", 128),
                ("latent_length", 160),
            ],
        ),
        ("vocoder", vec![("batch_size", 1), ("latent_length", 160)]),
    ] {
        if only.as_deref().is_some_and(|only| only != graph) {
            continue;
        }
        let bytes = std::fs::read(dir.join(format!("{graph}.onnx"))).expect("the bundle's graph");
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
        let loaded = session
            .load_onnx(
                &source,
                &bytes,
                bindings
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), *value))
                    .collect(),
                1,
                1,
            )
            .unwrap_or_else(|f| panic!("{graph}: {:?}", f.cause));
        let mut claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
        let symbols = graph::claimed_program(&claim).symbol_bounds.clone();
        let dispatches = graph::claimed_step_labels(&claim, &symbols);
        // `TENTA_SUPERTONIC_LIST=1` prints every dispatch with the values it reads and writes
        if env::var("TENTA_SUPERTONIC_LIST").is_ok_and(|value| value == "1") {
            let kernels = graph::claimed_kernels(&claim);
            for (index, ((op, out, reads), (_, read_values, write))) in dispatches
                .iter()
                .zip(graph::claimed_dispatches(&claim))
                .enumerate()
            {
                println!(
                    "supertonic-list {graph} {index} kernel={:?} op={op} write={write} reads={read_values:?} out={out:?} operands={reads:?}",
                    kernels[index]
                );
            }
        }
        let mut batch = Vec::new();
        for round in 0..51 {
            let elapsed =
                graph::time_dispatches_for_a_test(&mut claim, &symbols, 0..dispatches.len())
                    .expect("batch");
            if round >= 10 {
                batch.push(elapsed);
            }
        }
        let kernels = graph::claimed_kernels(&claim);
        let mut by_kernel: BTreeMap<String, (usize, Duration)> = BTreeMap::new();
        let mut by_op: BTreeMap<String, (usize, Duration)> = BTreeMap::new();
        let mut floor = Duration::MAX;
        let mut alone_all = Vec::with_capacity(dispatches.len());
        for index in 0..dispatches.len() {
            let alone = median(
                (0..7)
                    .map(|_| {
                        graph::time_dispatches_for_a_test(&mut claim, &symbols, index..index + 1)
                            .expect("one")
                    })
                    .collect(),
            );
            floor = floor.min(alone);
            alone_all.push(alone);
        }
        let labels = &dispatches;
        let top = env::var("TENTA_SUPERTONIC_TOP")
            .ok()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0);
        let mut ranked: Vec<usize> = (0..labels.len()).collect();
        ranked.sort_by_key(|index| std::cmp::Reverse(alone_all[*index]));
        for &index in ranked.iter().take(top) {
            let (op, out, reads) = &labels[index];
            println!(
                "supertonic-amd {graph} dispatch={index} kernel={:?} op={op} out={out:?} reads={reads:?} alone_us={}",
                kernels[index],
                alone_all[index].as_micros()
            );
        }
        for (index, (op, _, _)) in labels.iter().enumerate() {
            let op = op.clone();
            let cost = alone_all[index].saturating_sub(floor);
            let entry = by_kernel
                .entry(format!("{:?}", kernels[index]))
                .or_default();
            entry.0 += 1;
            entry.1 += cost;
            let entry = by_op.entry(op).or_default();
            entry.0 += 1;
            entry.1 += cost;
        }
        println!(
            "supertonic-amd {graph} dispatches={} batch_p50_us={} alone_floor_us={}",
            dispatches.len(),
            median(batch).as_micros(),
            floor.as_micros()
        );
        let mut kernels_sorted: Vec<_> = by_kernel.into_iter().collect();
        kernels_sorted.sort_by_key(|entry| std::cmp::Reverse(entry.1.1));
        for (kernel, (count, total)) in kernels_sorted {
            println!(
                "supertonic-amd {graph} program={kernel} dispatches={count} above_floor_us={}",
                total.as_micros()
            );
        }
        let mut ops_sorted: Vec<_> = by_op.into_iter().collect();
        ops_sorted.sort_by_key(|entry| std::cmp::Reverse(entry.1.1));
        for (op, (count, total)) in ops_sorted {
            println!(
                "supertonic-amd {graph} op={op} dispatches={count} above_floor_us={}",
                total.as_micros()
            );
        }
        graph::unclaim(&mut executor::backend(), claim);
        session
            .release(&source, loaded)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok());
    }
}

/// **What each Supertonic-3 load's run state is made of** (diagnostic, TF-P02-082 performance slice):
/// every graph at every bucket and row count the voice loads (`tenta voice`), loaded alone, and the
/// parts its begin charges at the 2 MiB granule: the code buffer, the geometry buffer, the queue's
/// EOP and context-save areas, and the seat's buffer (fused arena, input copies and their arguments).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn diagnostic_supertonic_run_state_parts() {
    const MIB: f64 = 1_048_576.0;
    let dir = PathBuf::from(
        env::var("TENTA_SUPERTONIC_DIR")
            .unwrap_or_else(|_| tenta_test_models::path("onnx/tts-supertonic-3").to_owned()),
    );
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    type Configuration = (&'static str, String, Vec<(&'static str, u64)>);
    let mut configurations: Vec<Configuration> = vec![
        (
            "duration_predictor",
            "duration_predictor".to_owned(),
            vec![("batch_size", 1), ("text_length", 128)],
        ),
        (
            "text_encoder",
            "text_encoder".to_owned(),
            vec![("batch_size", 1), ("text_length", 128)],
        ),
    ];
    for bucket in [96_u64, 160, 256] {
        for rows in [1_u64, 2] {
            configurations.push((
                "vector_estimator",
                format!("vector_estimator-{bucket}-b{rows}"),
                vec![
                    ("batch_size", rows),
                    ("text_length", 128),
                    ("latent_length", bucket),
                ],
            ));
        }
        configurations.push((
            "vocoder",
            format!("vocoder-{bucket}"),
            vec![("batch_size", 1), ("latent_length", bucket)],
        ));
    }
    for (graph, label, bindings) in configurations {
        let bytes = std::fs::read(dir.join(format!("{graph}.onnx"))).expect("the bundle's graph");
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
        let loaded = session
            .load_onnx(
                &source,
                &bytes,
                bindings
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), *value))
                    .collect(),
                1,
                1,
            )
            .unwrap_or_else(|f| panic!("{label}: {:?}", f.cause));
        let claim = graph::claim_the_only_load(&mut executor::backend(), 0).expect("claimed");
        let [code, geometry, eop, cwsr, seat, arena, seat_raw] =
            graph::run_state_parts_for_a_test(&mut executor::backend(), &claim).expect("parts");
        // Since the ADR-0039 amendment of 2026-11-02 the code buffer and the queue are the card's
        // one graph executor, charged once a card; a load's own run state is its geometry and seat.
        let executor_part = code + eop + cwsr;
        println!(
            "supertonic-run-state {label} load_run_state_mib={:.1} card_executor_mib={:.1} code_mib={:.1} geometry_mib={:.1} eop_mib={:.1} context_save_mib={:.1} seat_mib={:.1} fused_arena_mib={:.2} seat_planned_mib={:.2}",
            (geometry + seat) as f64 / MIB,
            executor_part as f64 / MIB,
            code as f64 / MIB,
            geometry as f64 / MIB,
            eop as f64 / MIB,
            cwsr as f64 / MIB,
            seat as f64 / MIB,
            arena as f64 / MIB,
            seat_raw as f64 / MIB,
        );
        graph::unclaim(&mut executor::backend(), claim);
        session
            .release(&source, loaded)
            .map_err(|(_, r)| r)
            .expect("released");
        assert!(loan.settle().is_ok());
    }
}

// ---- one graph queue a card (the ADR-0039 amendment of 2026-11-02) ----------------------------

/// One request on seat `seat` straight through the backend's run word (`claim_waiting`, `run`,
/// `unclaim`: what `run_graph` calls), every input port filled from `inputs` and every output given
/// its port's whole capacity. Answers each output's written bytes, or the status the run crossed as.
fn run_direct(
    seat: &tenta_device::plugin::repr::SeatContextRepr,
    ports: (&[GraphPortRepr], &[GraphPortRepr]),
    inputs: &[Vec<u8>],
) -> Result<Vec<Vec<u8>>, tenta_device::plugin::status::Status> {
    let claim = graph::claim_waiting(seat).map_err(|refusal| refusal.status())?;
    run_claimed(claim, ports, inputs)
}

/// [`run_direct`] on a seat already claimed: the run and the `unclaim`.
fn run_claimed(
    claim: graph::CardClaim,
    ports: (&[GraphPortRepr], &[GraphPortRepr]),
    inputs: &[Vec<u8>],
) -> Result<Vec<Vec<u8>>, tenta_device::plugin::status::Status> {
    run_claimed_call(claim, ports, &[inputs]).map(|mut answers| answers.remove(0))
}

/// Every request of `requests` in one call of the backend's run word on seat `seat`'s load
/// (`claim_waiting`, `run`, `unclaim`): each request's outputs, in the call's order.
fn run_call(
    seat: &tenta_device::plugin::repr::SeatContextRepr,
    ports: (&[GraphPortRepr], &[GraphPortRepr]),
    requests: &[&[Vec<u8>]],
) -> Result<Vec<Vec<Vec<u8>>>, tenta_device::plugin::status::Status> {
    let claim = graph::claim_waiting(seat).map_err(|refusal| refusal.status())?;
    run_claimed_call(claim, ports, requests)
}

/// [`run_call`] on a load already claimed: the run and the `unclaim`.
fn run_claimed_call(
    mut claim: graph::CardClaim,
    ports: (&[GraphPortRepr], &[GraphPortRepr]),
    requests: &[&[Vec<u8>]],
) -> Result<Vec<Vec<Vec<u8>>>, tenta_device::plugin::status::Status> {
    use tenta_device::plugin::repr::{GraphOutputRepr, GraphTensorRepr, MutSliceRepr, SliceRepr};
    let (in_ports, out_ports) = ports;
    let mut storage: Vec<Vec<Vec<u8>>> = requests
        .iter()
        .map(|_| {
            out_ports
                .iter()
                .map(|port| {
                    vec![0; (port.max[..port.rank as usize].iter().product::<u64>() * 8) as usize]
                })
                .collect()
        })
        .collect();
    let mut ios: Vec<graph::CardRequestIo<'_>> = requests
        .iter()
        .zip(storage.iter_mut())
        .map(|(inputs, storage)| {
            let tensors: Vec<(GraphTensorRepr, &[u8])> = in_ports
                .iter()
                .zip(inputs.iter())
                .enumerate()
                .map(|(index, (port, bytes))| {
                    let mut shape = [0_u64; 8];
                    shape[..port.rank as usize].copy_from_slice(&port.max[..port.rank as usize]);
                    (
                        GraphTensorRepr {
                            struct_size: std::mem::size_of::<GraphTensorRepr>(),
                            port: index as u32,
                            dtype: port.dtype,
                            rank: port.rank,
                            reserved: 0,
                            shape,
                            bytes: SliceRepr {
                                ptr: bytes.as_ptr(),
                                len: bytes.len(),
                            },
                        },
                        bytes.as_slice(),
                    )
                })
                .collect();
            let mut outputs = Vec::new();
            for (index, (bytes, port)) in storage.iter_mut().zip(out_ports).enumerate() {
                let descriptor = GraphOutputRepr {
                    struct_size: std::mem::size_of::<GraphOutputRepr>(),
                    port: index as u32,
                    dtype: port.dtype,
                    rank: 0,
                    reserved: 0,
                    shape: [0; 8],
                    bytes: MutSliceRepr {
                        ptr: bytes.as_mut_ptr(),
                        len: bytes.len(),
                    },
                    written: 0,
                };
                outputs.push((descriptor, bytes.as_mut_slice()));
            }
            graph::CardRequestIo {
                inputs: tensors,
                outputs,
            }
        })
        .collect();
    let mut call: Vec<&mut graph::CardRequestIo<'_>> = ios.iter_mut().collect();
    let answered = graph::run(&mut claim, &mut call);
    drop(call);
    drop(ios);
    graph::unclaim(&mut executor::backend(), claim);
    let answers = answered.map_err(|refusal| refusal.status())?;
    Ok(storage
        .into_iter()
        .zip(&answers)
        .map(|(storage, answers)| {
            storage
                .into_iter()
                .zip(answers)
                .map(|(mut bytes, (_, _, written))| {
                    bytes.truncate(*written as usize);
                    bytes
                })
                .collect()
        })
        .collect())
}

/// **The requests of one call answer the bytes each answers alone** (the ADR-0045 note of
/// 2026-11-30: a call of several requests of one binding runs them at once, request `i` on seat `i`,
/// as one batch of the seats' dispatches side by side). YuNet, YOLOX-tiny (its 3x3 convolutions
/// lowered, so every seat writes its own patch region) and PP-OCR detection with its symbols bound,
/// each loaded with four seats: four different requests alone, then calls of two, three and four of
/// them, forwards and in another order (so a seat runs a request it did not hold before), every
/// output byte for byte the request's own; and the time of a call of four beside four calls of one.
///
/// **Mutation.** Every seat's packets on the first seat's arguments: the second request of the
/// first call of two differs.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_requests_of_a_call_answer_their_single_bytes() {
    // (file, bindings)
    type Detector = (&'static str, &'static [(&'static str, u64)]);
    let detectors: [Detector; 3] = [
        (
            tenta_test_models::path("onnx/yunet/face_detection_yunet_2023mar.onnx"),
            &[],
        ),
        (
            tenta_test_models::path("onnx/yolox-tiny/yolox_tiny.onnx"),
            &[],
        ),
        (
            tenta_test_models::path("onnx/ppocrv5/ppocrv5_det.onnx"),
            &[
                ("DynamicDimension.0", 1),
                ("DynamicDimension.1", 960),
                ("DynamicDimension.2", 960),
            ],
        ),
    ];
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    for (path, bindings) in detectors {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
        let loaded = session
            .load_onnx(
                &source,
                &bytes,
                bindings
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), *value))
                    .collect(),
                4,
                4,
            )
            .unwrap_or_else(|f| panic!("{path}: {:?}", f.cause));
        assert_eq!(
            (loaded.seats(), loaded.max_requests()),
            (4, 4),
            "{path}: four seats and a call of four"
        );
        let seat = graph::sealed_seats_for_a_test(&executor::backend(), 0)[0];
        let ports = (loaded.inputs(), loaded.outputs());
        let requests: Vec<Vec<Vec<u8>>> = (0..4)
            .map(|index| seeded_inputs(loaded.inputs(), 4001 + index).expect("f32 inputs"))
            .collect();
        let singles: Vec<Vec<Vec<u8>>> = requests
            .iter()
            .map(|inputs| run_direct(&seat, ports, inputs).expect("a request alone"))
            .collect();
        assert!(
            singles.windows(2).all(|pair| pair[0] != pair[1]),
            "{path}: the requests answer different bytes"
        );
        for order in [
            &[0_usize, 1][..],
            &[1, 0],
            &[0, 1, 2],
            &[2, 0, 1],
            &[0, 1, 2, 3],
            &[3, 2, 1, 0],
            &[1, 1, 3, 3],
        ] {
            let call: Vec<&[Vec<u8>]> = order.iter().map(|&at| requests[at].as_slice()).collect();
            let answers = run_call(&seat, ports, &call).expect("a call");
            assert_eq!(answers.len(), order.len());
            for (place, (&at, answer)) in order.iter().zip(&answers).enumerate() {
                assert!(
                    *answer == singles[at],
                    "{path}: request {at} at place {place} of a call of {} differs from its own bytes",
                    order.len()
                );
            }
        }
        // a request alone again, after its seat ran another's
        assert!(run_direct(&seat, ports, &requests[2]).expect("alone again") == singles[2]);
        let rounds = 20;
        let all: Vec<&[Vec<u8>]> = requests.iter().map(Vec::as_slice).collect();
        let started = Instant::now();
        for _ in 0..rounds {
            run_call(&seat, ports, &all).expect("a call of four");
        }
        let together = started.elapsed();
        let started = Instant::now();
        for _ in 0..rounds {
            for inputs in &requests {
                run_direct(&seat, ports, inputs).expect("a call of one");
            }
        }
        let apart = started.elapsed();
        println!(
            "call-of-four {path}: a request {:.0} us in a call of four, {:.0} us alone",
            together.as_secs_f64() * 1e6 / f64::from(rounds * 4),
            apart.as_secs_f64() * 1e6 / f64::from(rounds * 4),
        );
        session
            .release(&source, loaded)
            .map_err(|(_, r)| r)
            .expect("released");
    }
    assert_eq!(
        executor::backend().graphs().charged(),
        0,
        "the class is refunded"
    );
    assert!(loan.settle().is_ok());
}

/// Request bytes for every input port of a graph, at its bound shape: `f32` ports seeded values,
/// `int64` ports zeros. `None` for a port of another dtype.
fn seeded_inputs(ports: &[GraphPortRepr], seed: u64) -> Option<Vec<Vec<u8>>> {
    ports
        .iter()
        .enumerate()
        .map(|(index, port)| {
            let count = port.max[..port.rank as usize].iter().product::<u64>() as usize;
            match port.dtype {
                DTYPE_F32 => Some(signed(seed + index as u64, count)),
                7 => Some(vec![0; count * 8]),
                _ => None,
            }
        })
        .collect()
}

use tenta_device::plugin::repr::GraphPortRepr;

/// **Two loads, two threads, one card queue** (the ADR-0039 amendment of 2026-11-02): two YuNet
/// loads (and, when the Supertonic-3 bundle is on this machine, the estimator at buckets 96 and 160
/// and the vocoder at 96) share the card's one graph executor — one code buffer, one class charge
/// for it — and two threads running them at once both finish, each output bit-equal to the same
/// load's single run, with at least one run having waited for the queue instead of being refused.
/// In this process (the controls drive the backend's run word from two threads).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn shared_queue_parallel_runs_answer_their_single_bits() {
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let hosted = Hosted::in_process();
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
    let mut loaded = Vec::new();
    let mut charged = Vec::new();
    for _ in 0..2 {
        loaded.push(
            session
                .load_head(&source, &head_bytes, &refs, 1, 1)
                .unwrap_or_else(|f| panic!("{:?}", f.cause)),
        );
        charged.push(executor::backend().graphs().charged());
    }
    let dir = PathBuf::from(
        env::var("TENTA_SUPERTONIC_DIR")
            .unwrap_or_else(|_| tenta_test_models::path("onnx/tts-supertonic-3").to_owned()),
    );
    let mut supertonic = Vec::new();
    if dir.join("vector_estimator.onnx").exists() {
        for (graph, bindings) in [
            (
                "vector_estimator",
                vec![
                    ("batch_size", 1),
                    ("text_length", 128),
                    ("latent_length", 96),
                ],
            ),
            (
                "vector_estimator",
                vec![
                    ("batch_size", 1),
                    ("text_length", 128),
                    ("latent_length", 160),
                ],
            ),
            ("vocoder", vec![("batch_size", 1), ("latent_length", 96)]),
        ] {
            let bytes = std::fs::read(dir.join(format!("{graph}.onnx"))).expect("the graph");
            let graph_loaded = session
                .load_onnx(
                    &source,
                    &bytes,
                    bindings
                        .iter()
                        .map(|(name, value)| ((*name).to_owned(), *value))
                        .collect(),
                    1,
                    1,
                )
                .unwrap_or_else(|f| panic!("{graph}: {:?}", f.cause));
            supertonic.push(graph_loaded);
        }
    }
    {
        let backend = executor::backend();
        assert_eq!(
            backend.graphs().code_buffers(),
            1,
            "one code buffer (and queue) for every graph load of the card"
        );
    }
    // The second YuNet load is charged its own run state only: the card's executor (34 MiB on
    // the R9700) was the first load's.
    let first = charged[0];
    let second = charged[1] - charged[0];
    println!("shared-queue yunet first_load_charge={first} second_load_charge={second}");
    assert!(
        first >= second + 34 * 1024 * 1024,
        "the second load pays no executor: {first} vs {second}"
    );
    let all: Vec<&LoadedGraph> = loaded.iter().chain(&supertonic).collect();
    let seats = graph::sealed_seats_for_a_test(&executor::backend(), 0);
    assert_eq!(seats.len(), all.len());
    let jobs: Vec<_> = all
        .iter()
        .zip(&seats)
        .enumerate()
        .map(|(index, (graph, seat))| {
            let inputs = if index < 2 {
                vec![yunet_input(1001 + index as u64).bytes]
            } else {
                seeded_inputs(graph.inputs(), 7 + index as u64).expect("f32/int64 inputs")
            };
            (
                *seat,
                graph.inputs().to_vec(),
                graph.outputs().to_vec(),
                inputs,
            )
        })
        .collect();
    let singles: Vec<Vec<Vec<u8>>> = jobs
        .iter()
        .map(|(seat, ins, outs, inputs)| run_direct(seat, (ins, outs), inputs).expect("single"))
        .collect();
    let waits_before = executor::backend().graphs().queue_waits();
    let started = Instant::now();
    let (sender, receiver) = std::sync::mpsc::channel();
    // Two threads, each running its share of the loads round after round.
    let handles: Vec<_> = (0..2)
        .map(|half| {
            let mine: Vec<_> = jobs
                .iter()
                .zip(&singles)
                .enumerate()
                .filter(|(index, _)| index % 2 == half)
                .map(|(_, (job, single))| (job.clone(), single.clone()))
                .collect();
            let sender = sender.clone();
            thread::spawn(move || {
                let rounds = if mine.len() > 1 { 60 } else { 120 };
                for _ in 0..rounds {
                    for ((seat, ins, outs, inputs), single) in &mine {
                        let got = run_direct(seat, (ins, outs), inputs).expect("a parallel run");
                        assert!(got == *single, "a parallel run differs from its single run");
                    }
                }
                sender.send(half).expect("sent");
            })
        })
        .collect();
    drop(sender);
    for _ in 0..2 {
        receiver
            .recv_timeout(Duration::from_secs(300))
            .expect("both threads finish: no hang");
    }
    for handle in handles {
        handle
            .join()
            .expect("no panic: every parallel output equals its single run");
    }
    let waits = executor::backend().graphs().queue_waits() - waits_before;
    println!(
        "shared-queue parallel loads={} waits={waits} elapsed_ms={}",
        jobs.len(),
        started.elapsed().as_millis()
    );
    assert!(
        waits > 0,
        "a run waited for the card's queue, none was refused"
    );
    for graph in loaded.into_iter().chain(supertonic) {
        session
            .release(&source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
    }
    {
        let backend = executor::backend();
        assert_eq!(backend.graphs().charged(), 0, "the class is refunded");
        assert_eq!(
            backend.graphs().code_buffers(),
            0,
            "the executor went with the last load"
        );
    }
    assert!(loan.settle().is_ok());
}

/// The graph class's bytes held now.
fn class_charged() -> u64 {
    executor::backend().graphs().charged()
}

/// Waits (no sleep: the line itself is read) until `count` runs wait for seat `seat`'s executor.
fn until_waiters(seat: &tenta_device::plugin::repr::SeatContextRepr, count: usize) {
    let until = Instant::now() + Duration::from_secs(30);
    while executor::backend().graphs().queue_waiters(seat) != count {
        assert!(Instant::now() < until, "{count} runs never queued");
        thread::yield_now();
    }
}

/// **A run that does not prove its completion: the real unproven-queue road** (the ADR-0039
/// amendment of 2026-11-02, review findings C and D). The fault is injected in software on one
/// executor (`fail_next_wait_for_a_test`, never a GPU fault): the batch is committed and its real
/// completion wait reads the signal as still live under a zero deadline, so the run fails whether
/// or not the batch has already finished and the queue's use record is left `WaitFailed` — the road a
/// production timeout takes, not a wait that already succeeded (a real wait with a zero deadline
/// reads the signal first, so a batch that finished first answered `Ok`: the flake this replaces). Three sealed loads and one begun, unsealed load hold the executor; one run has
/// it out and two runs of the other loads wait in its line. Then: the faulting run and both waiters
/// answer `DEVICE_LOST` (no hang), the line is empty, the card's retention owner counts one more
/// blocking queue, the class charge is exactly what it was, every later run of the three loads is
/// `DEVICE_LOST` and the unsealed load's seal is `DEVICE_LOST` (its abort refunds its own run state at
/// once). A fresh load gets a fresh executor (charged again, exactly) and its single run's bits. The
/// fenced load's released run state stays parked (a drain answers not quiescent, one queue
/// `WaitFailed`); when the fenced executor's last holder goes, its queue is destroyed, the blocking
/// count drops back, a drain retires what was parked with nothing quarantined, and the executor's
/// charge and the fenced load's run state are refunded — exactly; only the fenced load's weights span
/// stays charged (unchanged rule). The device closes cleanly.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn shared_queue_fault_fences_the_executor_wakes_waiters_and_refunds_after_the_destroy() {
    use crate::memory::retention::DrainOutcome;
    use tenta_device::plugin::status::Status;
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
        let executor_charge =
            graph::executor_charge_for_a_test(&mut executor::backend()).expect("the card");
        let base = class_charged();
        // Three sealed loads on one executor; each one's run state is its charge less its own span
        // and, for the first, the executor.
        let mut loaded = Vec::new();
        let mut run_states = Vec::new();
        for index in 0..3 {
            let (charged, spans) = {
                let backend = executor::backend();
                (backend.graphs().charged(), backend.graphs().span_charges())
            };
            loaded.push(
                session
                    .load_head(&source, &head_bytes, &refs, 1, 1)
                    .unwrap_or_else(|f| panic!("{:?}", f.cause)),
            );
            let backend = executor::backend();
            let span = backend.graphs().span_charges() - spans;
            let paid = if index == 0 { executor_charge } else { 0 };
            run_states.push(backend.graphs().charged() - charged - span - paid);
        }
        let run_state = run_states[0];
        assert_eq!(run_states, vec![run_state; 3], "one executor charge, once");
        assert_eq!(executor::backend().graphs().code_buffers(), 1);
        let seats = graph::sealed_seats_for_a_test(&executor::backend(), 0);
        let (seat_a, seat_b, seat_d) = (seats[0], seats[1], seats[2]);
        let ports = (loaded[0].inputs().to_vec(), loaded[0].outputs().to_vec());
        let input = vec![yunet_input(1001).bytes];
        let single = run_direct(&seat_a, (&ports.0, &ports.1), &input).expect("the single run");
        // A fourth holder, begun and not sealed.
        let before_unsealed = class_charged();
        let (unsealed, unsealed_workspace, unsealed_context) =
            graph::begin_beside_for_a_test(&mut executor::backend(), &seat_a, &head_bytes)
                .expect("an unsealed load beside");
        assert_eq!(
            class_charged() - before_unsealed,
            run_state,
            "it joins the executor and shares the span"
        );
        let held = class_charged();
        let kept_span = executor::backend().graphs().span_charge_of(&seat_a);
        let context = executor::backend().graph_context().expect("the card");
        let report_before = context.retention_report();

        // The fault: seat A's run has the executor out with the hook armed; B and D wait.
        assert!(graph::fail_next_wait_for_a_test(
            &mut executor::backend(),
            &seat_a
        ));
        let claim_a = graph::claim_waiting(&seat_a).expect("claimed");
        let (sender, receiver) = std::sync::mpsc::channel();
        let waiters: Vec<_> = [("b", seat_b), ("d", seat_d)]
            .into_iter()
            .map(|(who, seat)| {
                let (sender, ports, input) = (sender.clone(), ports.clone(), input.clone());
                thread::spawn(move || {
                    let outcome = run_direct(&seat, (&ports.0, &ports.1), &input).map(|_| ());
                    sender.send((who, outcome)).expect("sent");
                })
            })
            .collect();
        drop(sender);
        until_waiters(&seat_a, 2);
        let faulted = run_claimed(claim_a, (&ports.0, &ports.1), &input).map(|_| ());
        let mut outcomes = BTreeMap::new();
        for _ in 0..2 {
            let (who, outcome) = receiver
                .recv_timeout(Duration::from_secs(60))
                .expect("every waiter answers: none is hung");
            outcomes.insert(who, outcome);
        }
        for waiter in waiters {
            waiter.join().expect("joined");
        }
        let report_fault = context.retention_report();
        println!(
            "shared-queue fault faulting={faulted:?} waiters={outcomes:?} blocking_queues {} -> {} charged={} held={held}",
            report_before.blocking_queues(),
            report_fault.blocking_queues(),
            class_charged()
        );
        assert_eq!(faulted, Err(Status::DEVICE_LOST));
        assert_eq!(outcomes["b"], Err(Status::DEVICE_LOST), "woken, not hung");
        assert_eq!(outcomes["d"], Err(Status::DEVICE_LOST), "woken, not hung");
        assert_eq!(executor::backend().graphs().queue_waiters(&seat_a), 0);
        assert_eq!(
            report_fault.blocking_queues(),
            report_before.blocking_queues() + 1,
            "the injected timeout left the queue WaitFailed: its completion is not proven"
        );
        assert_eq!(class_charged(), held, "nothing refunded at the fault");
        for seat in [&seat_a, &seat_b, &seat_d] {
            assert_eq!(
                run_direct(seat, (&ports.0, &ports.1), &input).map(|_| ()),
                Err(Status::DEVICE_LOST),
                "every later run on the fenced executor"
            );
        }
        // The unsealed holder: its seal is refused as a lost device; its abort refunds its own.
        let sealed = graph::seal(
            &mut executor::backend(),
            unsealed,
            unsealed_workspace,
            &unsealed_context,
        )
        .map(|_| ())
        .map_err(|refusal| refusal.status());
        assert_eq!(sealed, Err(Status::DEVICE_LOST));
        graph::abort(
            &mut executor::backend(),
            unsealed,
            unsealed_workspace,
            &unsealed_context,
        )
        .expect("aborted");
        assert_eq!(
            class_charged(),
            held - run_state,
            "the abort refunds its run state"
        );

        // A fresh load: a fresh executor, charged again, and its single run's bits.
        let (before_fresh, spans_before_fresh) = {
            let backend = executor::backend();
            (backend.graphs().charged(), backend.graphs().span_charges())
        };
        let fresh_graph = session
            .load_head(&source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("the next load: {:?}", f.cause));
        let fresh_charge = class_charged() - before_fresh;
        let fresh_span = executor::backend().graphs().span_charges() - spans_before_fresh;
        assert_eq!(fresh_charge, fresh_span + run_state + executor_charge);
        assert_eq!(
            executor::backend().graphs().code_buffers(),
            2,
            "fenced and fresh"
        );
        let seat_c = *graph::sealed_seats_for_a_test(&executor::backend(), 0)
            .last()
            .expect("the fresh load");
        let fresh = run_direct(&seat_c, (&ports.0, &ports.1), &input).expect("the fresh run");
        assert!(
            fresh == single,
            "the fresh executor answers the single run's bits"
        );

        // The fenced load and B go first; their run state parks while the queue is WaitFailed.
        let mut loaded = loaded.into_iter();
        let (a, b, d) = (
            loaded.next().expect("a"),
            loaded.next().expect("b"),
            loaded.next().expect("d"),
        );
        for graph in [a, b] {
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        let blocked = context.retention().retire_parked();
        println!("shared-queue fault drain_while_fenced={blocked:?}");
        assert!(
            matches!(blocked, DrainOutcome::NotQuiescent { wait_failed: 1, .. }),
            "the fenced executor's queue keeps what was parked: {blocked:?}"
        );
        let parked = context.retention_report();
        // D is the fenced executor's last holder: its queue is destroyed, the charges come back.
        session
            .release(&source, d)
            .map_err(|(_, r)| r)
            .expect("released");
        let destroyed = context.retention_report();
        let drained = context.retention().retire_parked();
        println!(
            "shared-queue fault parked_on_the_card={} after_destroy={} blocking={} drain={drained:?} charged={} expected={}",
            parked.parked_on_the_card(),
            destroyed.parked_on_the_card(),
            destroyed.blocking_queues(),
            class_charged(),
            base + kept_span + fresh_charge
        );
        assert_eq!(
            destroyed.blocking_queues(),
            report_before.blocking_queues(),
            "the fenced queue is destroyed: nothing blocks retirement"
        );
        assert!(
            destroyed.parked_on_the_card() >= parked.parked_on_the_card() + executor_charge,
            "the executor's code, EOP and context-save buffers parked with the retention owner"
        );
        assert!(
            matches!(drained, DrainOutcome::Completed { retired, quarantined: 0 } if retired > 0),
            "{drained:?}"
        );
        assert!(!destroyed.frozen());
        assert_eq!(
            class_charged(),
            base + kept_span + fresh_charge,
            "the fenced executor's charge and the fenced load's run state are refunded"
        );
        assert_eq!(
            executor::backend().graphs().code_buffers(),
            1,
            "the fresh one"
        );
        session
            .release(&source, fresh_graph)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!(
            class_charged(),
            base + kept_span,
            "only the fenced load's weights span stays charged"
        );
        assert_eq!(executor::backend().graphs().code_buffers(), 0);
        assert!(loan.settle().is_ok());
    }
    hosted.close();
}

/// **A waiter whose load goes while it waits** (review finding D), and **a waiter's own deadline**:
/// with seat A's run holding the executor, a run of load B waits in the line; B is released (both
/// handles) meanwhile, refunded exactly; when A's run returns, B's run answers `INVALID` (its
/// workspace is gone), its ticket leaves the line and the executor is home — A runs again with the
/// same bits. A run that waits past its own deadline answers `BUSY` by name and leaves no ticket.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn shared_queue_a_waiter_whose_load_goes_leaves_the_line() {
    use tenta_device::plugin::status::Status;
    let (head_bytes, weights) = yunet_head_and_weights();
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let _lock = executor::plugin_lock();
    let mut hosted = Hosted::in_process();
    {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let mut session = hosted.session(Arc::new(GraphCharges::new(UNREACHED_LIMIT)));
        let base = class_charged();
        let a = session
            .load_head(&source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        let before_b = class_charged();
        let b = session
            .load_head(&source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        let b_charge = class_charged() - before_b;
        let seats = graph::sealed_seats_for_a_test(&executor::backend(), 0);
        let (seat_a, seat_b) = (seats[0], seats[1]);
        let ports = (a.inputs().to_vec(), a.outputs().to_vec());
        let input = vec![yunet_input(1001).bytes];
        let single = run_direct(&seat_a, (&ports.0, &ports.1), &input).expect("the single run");
        let claim_a = graph::claim_waiting(&seat_a).expect("claimed");
        // A run with a short deadline is refused by name, and leaves the line.
        let impatient = graph::claim_waiting_for_a_test(&seat_b, Duration::from_millis(50))
            .map(|_| ())
            .map_err(|refusal| refusal.status());
        assert_eq!(impatient, Err(Status::BUSY));
        assert_eq!(executor::backend().graphs().queue_waiters(&seat_a), 0);
        let (sender, receiver) = std::sync::mpsc::channel();
        let waiter = {
            let (ports, input) = (ports.clone(), input.clone());
            thread::spawn(move || {
                let outcome = run_direct(&seat_b, (&ports.0, &ports.1), &input).map(|_| ());
                sender.send(outcome).expect("sent");
            })
        };
        until_waiters(&seat_a, 1);
        let held = class_charged();
        session
            .release(&source, b)
            .map_err(|(_, r)| r)
            .expect("released while its run waits");
        assert_eq!(class_charged(), held - b_charge, "refunded exactly");
        let again = run_claimed(claim_a, (&ports.0, &ports.1), &input).expect("A's run");
        assert!(again == single);
        let outcome = receiver
            .recv_timeout(Duration::from_secs(60))
            .expect("the waiter answers");
        waiter.join().expect("joined");
        println!("shared-queue released waiter outcome={outcome:?}");
        assert_eq!(outcome, Err(Status::INVALID), "its load is gone");
        assert_eq!(executor::backend().graphs().queue_waiters(&seat_a), 0);
        assert!(
            !executor::backend().graphs().queue_out(&seat_a),
            "the executor is home"
        );
        let third = run_direct(&seat_a, (&ports.0, &ports.1), &input).expect("A runs on");
        assert!(third == single);
        session
            .release(&source, a)
            .map_err(|(_, r)| r)
            .expect("released");
        assert_eq!(class_charged(), base, "the class is refunded");
        assert_eq!(executor::backend().graphs().code_buffers(), 0);
        assert!(loan.settle().is_ok());
    }
    hosted.close();
}

// ---- ArgMax-11 and ReduceMax-11 through the one entry (the version 7 amendment of 2026-11-04) ---

/// **The picks run through the graph executor and follow the rule** (`GreedyPickRepr::of_row`): one ONNX model a node
/// (ArgMax gives an `int64` token, ReduceMax an `f32` value, over the last axis, `keepdims` 1) in both hosting modes, over
/// the 19 conformance rows (each alone), random rows of widths 1 to 70 and the block edges with NaN, infinities, signed zeros
/// and ties, and the recognition head `[160, 18385]`; each row among others answers the bits it answers alone.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_picks_run_through_the_executor_and_follow_the_rule() {
    use onnx_writer::{int_attribute, ints_attribute, model_at, node, value_info, value_info_of};
    use tenta_device::plugin::repr::GreedyPickRepr;
    let pick_model = |op: &str, rows: u64, n: u64| -> Vec<u8> {
        let element = if op == "ArgMax" { 7 } else { 1 };
        // ArgMax-11 names its axis, ReduceMax-11 its axes
        let axis = if op == "ArgMax" {
            int_attribute("axis", -1)
        } else {
            ints_attribute("axes", &[-1])
        };
        // opset 13: ArgMax and ReduceMax take their axis as an attribute there (ReduceMax-18 takes it as an input)
        model_at(
            13,
            &[node(
                op,
                &["x"],
                &["y"],
                &[axis, int_attribute("keepdims", 1)],
            )],
            &[],
            &[value_info("x", &[rows, n])],
            &value_info_of("y", &[rows, 1], element),
        )
    };
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut cases: Vec<(Vec<f32>, u64, u64)> = GreedyPickRepr::conformance_rows()
        .into_iter()
        .map(|(row, _, _)| {
            let n = row.len() as u64;
            (row, 1, n)
        })
        .collect();
    for n in (1..=70_u64).chain([100, 255, 256, 257, 511, 512, 513, 1000]) {
        let rows = 5_u64;
        let x = (0..rows * n)
            .map(|_| match next() % 11 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 0.0,
                4 => -0.0,
                // subnormals (denormals are kept: a comparison must see them)
                9 => f32::from_bits((next() % 8) as u32 + 1),
                10 => -f32::from_bits((next() % 8) as u32 + 1),
                5 => (next() % 3) as f32,
                _ => (next() >> 40) as f32 / (1_u64 << 24) as f32 - 0.5,
            })
            .collect();
        cases.push((x, rows, n));
    }
    let (rows, last) = (160_u64, 18385_u64);
    let mut head: Vec<f32> = (0..rows * last)
        .map(|_| (next() >> 40) as f32 / (1_u64 << 24) as f32 * 1e-3)
        .collect();
    for r in 0..rows as usize {
        head[r * last as usize + r * 97] = 0.5 + r as f32 * 1e-3;
    }
    head[last as usize + 5] = 0.9;
    head[last as usize + 18000] = 0.9;
    for v in &mut head[3 * last as usize..4 * last as usize] {
        *v = f32::NAN;
    }
    cases.push((head, rows, last));
    // a fresh host for every 12 cases: an adapter generation keeps at most 64 model records, released ones included
    for chunk in cases.chunks(12) {
        both_modes(|hosted, mode| {
            let loan = hosted.source();
            let source = loan.current().expect("the operation");
            let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host: UNREACHED_LIMIT,
                device: Some(UNREACHED_LIMIT),
            }));
            let mut session = hosted.session(Arc::clone(&charges));
            for (x, rows, n) in chunk {
                for op in ["ArgMax", "ReduceMax"] {
                    let graph = session
                        .load_onnx(&source, &pick_model(op, *rows, *n), Vec::new(), 1, 1)
                        .unwrap_or_else(|f| panic!("{mode}: {op} width {n}: {:?}", f.cause));
                    let inputs = [HostTensor {
                        dtype: DTYPE_F32,
                        dims: vec![*rows, *n],
                        bytes: bytes_of(x),
                    }];
                    let answer =
                        run_host(&mut session, &source, &graph, 0, &inputs).expect("a run");
                    let got = &answer[0].bytes;
                    for (r, row) in x.chunks_exact(*n as usize).enumerate() {
                        let want = GreedyPickRepr::of_row(row);
                        if op == "ArgMax" {
                            let token =
                                u64::from_le_bytes(got[r * 8..r * 8 + 8].try_into().unwrap());
                            assert_eq!(
                                token,
                                u64::from(want.token),
                                "{mode}: ArgMax width {n} row {r}"
                            );
                        } else {
                            let value =
                                u32::from_le_bytes(got[r * 4..r * 4 + 4].try_into().unwrap());
                            assert_eq!(value, want.value, "{mode}: ReduceMax width {n} row {r}");
                        }
                    }
                    session
                        .release(&source, graph)
                        .map_err(|(_, r)| r)
                        .expect("released");
                }
            }
            drop(session);
            assert_eq!(charges.charged(), 0, "{mode}: every charge came back");
            assert!(loan.settle().is_ok(), "{mode}");
        });
    }
}

// ---- an input port of bytes (the ADR-0045 amendment of 2026-11-30, the byte input) ---------------

/// **A graph fed an image's bytes answers the bits it answers fed the host's normalised tensor**, on the card in both hosting
/// modes: one model twice, with a float port and with a port of bytes behind which `Cast`, `Div`, `Sub` and `Div` stand (a
/// divisor, a mean and a standard deviation a channel), then a 3x3 convolution, a Relu and the sum with a second, float
/// port (it lies past the bytes in the request, at an odd offset since the image is 5,883 bytes and the staging is
/// packed, and past the table's values on the card). The float graph is fed
/// `((b / 255) - mean[c]) / std[c]` computed by the host in `f32`; the byte graph is fed `b`. The planner folds the four nodes
/// into a table the host computes and the card looks every byte up, so the outputs are equal bit for bit: three images, a
/// plane that is no multiple of a wave or a workgroup, both seats, and a call of two requests at once. The byte graph runs
/// no `Cast`, `Div` or `Sub` dispatch.
///
/// **Mutation.** Read the table of channel 0 for every channel, write a lookup's plane at the first plane's place, stage the
/// bytes at the float layout's offset, or build the table with the mean and the standard deviation swapped: an output differs.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_port_of_bytes_answers_the_float_ports_bits_on_the_card() {
    use onnx_writer::{
        floats as initializer, int_attribute, ints_attribute, model, node, value_info,
        value_info_of,
    };
    const DTYPE_BYTE: u32 = 100;
    let (height, width, out_channels) = (37_u64, 53_u64, 8_u64);
    let plane = (height * width) as usize;
    let (mean, std) = ([0.485_f32, 0.456, 0.406], [0.229_f32, 0.224, 0.225]);
    let weight = uniform(1, (out_channels * 3 * 9) as usize, 0.4);
    let bias = uniform(2, out_channels as usize, 0.2);
    let body = [
        node(
            "Conv",
            &["x", "w", "b"],
            &["h"],
            &[
                ints_attribute("kernel_shape", &[3, 3]),
                ints_attribute("pads", &[1, 1, 1, 1]),
            ],
        ),
        node("Relu", &["h"], &["r"], &[]),
        node("Add", &["r", "shift"], &["y"], &[]),
    ];
    let weights = [
        initializer("w", &[out_channels, 3, 3, 3], &weight),
        initializer("b", &[out_channels], &bias),
    ];
    let output = value_info("y", &[1, out_channels, height, width]);
    let float_model = model(
        &body,
        &weights,
        &[
            value_info("x", &[1, 3, height, width]),
            value_info("shift", &[1, out_channels, 1, 1]),
        ],
        &output,
    );
    let mut nodes = vec![
        node("Cast", &["image"], &["values"], &[int_attribute("to", 1)]),
        node("Div", &["values", "divisor"], &["scaled"], &[]),
        node("Sub", &["scaled", "mean"], &["centred"], &[]),
        node("Div", &["centred", "std"], &["x"], &[]),
    ];
    nodes.extend(body.iter().cloned());
    let mut constants = weights.to_vec();
    constants.extend([
        initializer("divisor", &[1, 1, 1, 1], &[255.0]),
        initializer("mean", &[1, 3, 1, 1], &mean),
        initializer("std", &[1, 3, 1, 1], &std),
    ]);
    let byte_model = model(
        &nodes,
        &constants,
        &[
            value_info_of("image", &[1, 3, height, width], 2),
            value_info("shift", &[1, out_channels, 1, 1]),
        ],
        &output,
    );
    let shift = HostTensor {
        dtype: DTYPE_F32,
        dims: vec![1, out_channels, 1, 1],
        bytes: bytes_of(&uniform(3, out_channels as usize, 0.5)),
    };
    let images: Vec<Vec<u8>> = (0..3_u64)
        .map(|seed| {
            splitmix(40 + seed, 3 * plane)
                .into_iter()
                .map(|z| (z >> 56) as u8)
                .collect()
        })
        .collect();
    let normalised = |image: &[u8]| -> Vec<u8> {
        image
            .iter()
            .enumerate()
            .flat_map(|(at, byte)| {
                let channel = at / plane;
                (((f32::from(*byte) / 255.0) - mean[channel]) / std[channel]).to_le_bytes()
            })
            .collect()
    };
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: UNREACHED_LIMIT,
            device: Some(UNREACHED_LIMIT),
        }));
        let mut session = hosted.session(Arc::clone(&charges));
        let float_graph = session
            .load_onnx(&source, &float_model, Vec::new(), 2, 2)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        let byte_graph = session
            .load_onnx(&source, &byte_model, Vec::new(), 2, 2)
            .unwrap_or_else(|f| panic!("{mode}: {:?}", f.cause));
        assert_eq!(byte_graph.inputs()[0].dtype, DTYPE_BYTE, "{mode}");
        let dims = vec![1, 3, height, width];
        let float_of = |image: &[u8]| HostTensor {
            dtype: DTYPE_F32,
            dims: dims.clone(),
            bytes: normalised(image),
        };
        let byte_of = |image: &[u8]| HostTensor {
            dtype: DTYPE_BYTE,
            dims: dims.clone(),
            bytes: image.to_vec(),
        };
        let mut answers = Vec::new();
        for image in &images {
            let want = run_host(
                &mut session,
                &source,
                &float_graph,
                0,
                &[float_of(image), shift.clone()],
            )
            .expect("the float graph");
            assert!(
                floats(&want[0].bytes).iter().any(|value| *value > 0.0),
                "{mode}: the answer is not all zeros"
            );
            for seat in 0..2 {
                let got = run_host(
                    &mut session,
                    &source,
                    &byte_graph,
                    seat,
                    &[byte_of(image), shift.clone()],
                )
                .expect("the byte graph");
                assert_eq!(got, want, "{mode} seat {seat}: bit for bit");
            }
            answers.push(want);
        }
        assert_ne!(
            answers[0], answers[1],
            "{mode}: the images answer differently"
        );
        // two requests of one call, at once on the load's two seats
        let pair = [byte_of(&images[2]), byte_of(&images[0])];
        let (first, second) = (
            [pair[0].view(0), shift.view(1)],
            [pair[1].view(0), shift.view(1)],
        );
        let both = session
            .run_many_on(
                &source,
                &byte_graph,
                0,
                &[(&first[..], None), (&second[..], None)],
            )
            .expect("a call of two");
        assert_eq!(
            both[0].outputs, answers[2],
            "{mode}: the call's first request"
        );
        assert_eq!(
            both[1].outputs, answers[0],
            "{mode}: the call's second request"
        );
        drop(both);
        for graph in [float_graph, byte_graph] {
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        assert_eq!(
            (charges.charged(), charges.device_charged()),
            (0, 0),
            "{mode}"
        );
        assert!(loan.settle().is_ok(), "{mode}");
    });
}

// ---- the linear Resize through the one entry (profile version 8; ADR-0045 amendment of 2026-12-01) ----

/// **A linear Resize runs through the graph executor and answers the definition** in both hosting modes: by `scales` that
/// differ by axis, by a constant `sizes` (the palm detector's form, lowered at the load), and beside a nearest Resize of the
/// same value under one Add (the nearest one is the Add's gather, fusion F2; the linear one keeps its dispatch). Each answer
/// is the CPU oracle's (`tenta_backend_cpu::graph_kernels::resize_linear_f32`) bit for bit, two NaNs agreeing; the values
/// carry NaN, both infinities, both zeros and subnormals.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_linear_resize_runs_through_the_executor_and_answers_the_definition() {
    use onnx_writer::{floats as float_tensor, int64s, model_at, node, text_attribute, value_info};
    use tenta_backend_cpu::graph_kernels as cpu;
    let linear = || {
        vec![
            text_attribute("coordinate_transformation_mode", "half_pixel"),
            text_attribute("mode", "linear"),
        ]
    };
    let oracle = |x: &[f32], dims: [u64; 4], (sh, sw): (u64, u64)| -> Vec<f32> {
        let out = [dims[0], dims[1], dims[2] * sh, dims[3] * sw];
        let mut want = vec![0_u8; out.iter().product::<u64>() as usize * 4];
        let bits = [1.0_f32, 1.0, sh as f32, sw as f32].map(f32::to_bits);
        assert!(cpu::resize_linear_f32(
            &bytes_of(x),
            cpu::Dims::of(&dims).expect("dims"),
            &bits,
            &mut want,
            cpu::Dims::of(&out).expect("dims"),
        ));
        floats(&want)
    };
    let mut state = 0x8e51_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut values = |count: u64| -> Vec<f32> {
        (0..count)
            .map(|_| match next() % 23 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => 0.0,
                4 => -0.0,
                5 => f32::from_bits((next() % 0x007f_ffff) as u32 + 1),
                6 => -f32::from_bits((next() % 0x007f_ffff) as u32 + 1),
                _ => (next() >> 40) as f32 / (1_u64 << 20) as f32 - 8.0,
            })
            .collect()
    };
    // (the model, the input's shape, the result's shape, what the result is)
    type Want = Box<dyn Fn(&[f32]) -> Vec<f32>>;
    type Case = (&'static str, Vec<u8>, [u64; 4], [u64; 4], Want);
    let mut cases: Vec<Case> = Vec::new();
    for (dims, scales) in [
        ([2_u64, 3, 5, 7], (2_u64, 3_u64)),
        ([1, 24, 48, 48], (2, 2)),
        ([1, 4, 9, 1], (1, 4)),
    ] {
        let out = [dims[0], dims[1], dims[2] * scales.0, dims[3] * scales.1];
        cases.push((
            "scales",
            model_at(
                11,
                &[node("Resize", &["x", "roi", "scales"], &["y"], &linear())],
                &[
                    float_tensor("roi", &[0], &[]),
                    float_tensor(
                        "scales",
                        &[4],
                        &[1.0, 1.0, scales.0 as f32, scales.1 as f32],
                    ),
                ],
                &[value_info("x", &dims)],
                &value_info("y", &out),
            ),
            dims,
            out,
            Box::new(move |x| oracle(x, dims, scales)),
        ));
    }
    for dims in [[1_u64, 256, 6, 6], [1, 256, 12, 12]] {
        let out = [dims[0], dims[1], dims[2] * 2, dims[3] * 2];
        cases.push((
            "sizes",
            model_at(
                11,
                &[node(
                    "Resize",
                    &["x", "roi", "scales", "sizes"],
                    &["y"],
                    &linear(),
                )],
                &[
                    float_tensor("roi", &[0], &[]),
                    float_tensor("scales", &[0], &[]),
                    int64s("sizes", &[4], &out.map(|extent| extent as i64)),
                ],
                &[value_info("x", &dims)],
                &value_info("y", &out),
            ),
            dims,
            out,
            Box::new(move |x| oracle(x, dims, (2, 2))),
        ));
    }
    {
        let dims = [1_u64, 3, 10, 6];
        let out = [1_u64, 3, 20, 12];
        let twice = || float_tensor("twice", &[4], &[1.0, 1.0, 2.0, 2.0]);
        cases.push((
            "beside a nearest Resize",
            model_at(
                11,
                &[
                    node(
                        "Resize",
                        &["x", "roi", "twice"],
                        &["m"],
                        &[
                            text_attribute("coordinate_transformation_mode", "asymmetric"),
                            text_attribute("mode", "nearest"),
                            text_attribute("nearest_mode", "floor"),
                        ],
                    ),
                    node("Resize", &["x", "roi", "twice"], &["l"], &linear()),
                    node("Add", &["m", "l"], &["y"], &[]),
                ],
                &[float_tensor("roi", &[0], &[]), twice()],
                &[value_info("x", &dims)],
                &value_info("y", &out),
            ),
            dims,
            out,
            Box::new(move |x| {
                let smooth = oracle(x, dims, (2, 2));
                let (h, w) = (dims[2] as usize, dims[3] as usize);
                smooth
                    .iter()
                    .enumerate()
                    .map(|(index, l)| {
                        let (plane, rest) = (index / (4 * h * w), index % (4 * h * w));
                        let (row, column) = (rest / (2 * w) / 2, rest % (2 * w) / 2);
                        x[plane * h * w + row * w + column] + l
                    })
                    .collect()
            }),
        ));
    }
    both_modes(|hosted, mode| {
        let loan = hosted.source();
        let source = loan.current().expect("the operation");
        let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
            host: UNREACHED_LIMIT,
            device: Some(UNREACHED_LIMIT),
        }));
        let mut session = hosted.session(Arc::clone(&charges));
        for (label, bytes, dims, out, want) in &cases {
            let graph = session
                .load_onnx(&source, bytes, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{mode}: {label} {dims:?}: {:?}", f.cause));
            for _ in 0..2 {
                let x = values(dims.iter().product());
                let inputs = [HostTensor {
                    dtype: DTYPE_F32,
                    dims: dims.to_vec(),
                    bytes: bytes_of(&x),
                }];
                let answer = run_host(&mut session, &source, &graph, 0, &inputs).expect("a run");
                assert_eq!(answer[0].dims, out.to_vec(), "{mode}: {label}");
                let (got, want) = (floats(&answer[0].bytes), want(&x));
                assert_eq!(got.len(), want.len(), "{mode}: {label}");
                for (index, (y, r)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        same(*y, *r),
                        "{mode}: {label} {dims:?} element {index}: {y:e} ({:#010x}) against {r:e} ({:#010x})",
                        y.to_bits(),
                        r.to_bits()
                    );
                }
            }
            session
                .release(&source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        drop(session);
        assert_eq!(charges.charged(), 0, "{mode}: every charge came back");
        assert!(loan.settle().is_ok(), "{mode}");
    });
}
