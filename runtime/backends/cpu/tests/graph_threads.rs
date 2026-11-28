// =============================================================================
// File: graph_threads.rs
// Description: TF-P02-092 CG2 controls of the graph executor on the worker pool: every S3 case at
//              1, 2, 3 and 8 participants with every node cut, bit for bit against its golden
//              output; a panic inside one cell answers PANIC, returns the lease's workers and
//              leaves the next run exact; and a run allocates the same at 8 participants as at 1.
// Example: cargo test -p tenta-backend-cpu --test graph_threads
//          cargo test -p tenta-backend-cpu --test graph_threads
// =============================================================================

//! The plugin runs in this process through the host's in-process adapter, on a pool this test
//! owns (seven workers, outside load ignored), so the grant is exactly the ceiling asked for.
//! Every control here holds the plugin lock and puts the graph controls back when it ends.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tenta_backend_cpu::graph::{self, controls, fault};
use tenta_backend_cpu::{CpuWorld, host, hosting};
use tenta_cpu_simd::WorkerPool;
use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_device::plugin::conformance::onnx_graph_profile;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::graph::{
    GraphLoad, GraphOutput, GraphRequest, GraphTensor, graph_signature_hash, graph_snapshot_hash,
};
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, GraphPortRepr, ModelHandle, ModelLoadContextRepr,
    SeatContextRepr, SourceOperationContext, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ExecutionManifest, OnnxGraphHead, OnnxGraphParseLimits, ProfileDescriptor, TREE_CHUNK_BYTES,
    chunk_leaves, decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_identity,
    write_tree_hash,
};

// ---- a counting allocator over every thread ----------------------------------------------------

struct Counting;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Allocations and bytes every thread made while `work` ran.
fn counted<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOCATIONS.store(0, Ordering::SeqCst);
    BYTES.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
    let out = work();
    ARMED.store(false, Ordering::SeqCst);
    (
        out,
        ALLOCATIONS.load(Ordering::SeqCst),
        BYTES.load(Ordering::SeqCst),
    )
}

// ---- the controls, set for one test and put back -------------------------------------------------

/// A pool of seven workers that ignores outside load, made once for this process.
fn pool() -> &'static WorkerPool {
    static POOL: std::sync::OnceLock<WorkerPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        WorkerPool::new(PoolConfig {
            workers: Some(7),
            // One domain: on a two-CCD machine a lease takes helpers from one domain only.
            topology: Some(tenta_cpu_simd::topology::CpuTopology::unknown()),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::default()
        })
    })
}

struct Controls;

impl Controls {
    fn set(cut_from: Option<usize>) -> Self {
        controls::use_pool(Some(pool()));
        controls::cut_from(cut_from);
        Controls
    }
}

impl Drop for Controls {
    fn drop(&mut self) {
        controls::use_pool(None);
        controls::limit_participants(None);
        controls::cut_from(None);
        fault::panic_in_cell(None);
    }
}

// ---- fixtures and the plugin ---------------------------------------------------------------------

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/reference/tests/fixtures/s3-onnx")
}

fn fixture(name: &str) -> Vec<u8> {
    let path = fixtures().join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn profile() -> ProfileDescriptor {
    let p = onnx_graph_profile();
    ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: p.schema_ref.to_hash().expect("schema ref"),
    }
}

/// Every S3 case: its name, head bytes, decoded head, weights, inputs and golden outputs.
struct Case {
    name: String,
    bytes: Vec<u8>,
    head: OnnxGraphHead,
    weights: Vec<Vec<u8>>,
    inputs: Vec<Vec<u8>>,
    outputs: Vec<Vec<u8>>,
}

fn cases() -> Vec<Case> {
    let text = String::from_utf8(fixture("s3-goldens.txt")).expect("utf-8");
    text.lines()
        .filter(|l| l.starts_with("case "))
        .map(|l| {
            let name = l.split_whitespace().nth(1).expect("name").to_owned();
            let bytes = fixture(&format!("cases/{name}.head"));
            let (head, _) =
                decode_onnx_graph_head(&bytes, &profile(), &OnnxGraphParseLimits::FIXED)
                    .expect("a case head");
            let weights = (0..head.weight_count)
                .map(|k| fixture(&format!("cases/{name}.w{k}")))
                .collect();
            let inputs = (0..head.inputs.len())
                .map(|k| fixture(&format!("cases/{name}.in{k}")))
                .collect();
            let outputs = (0..head.outputs.len())
                .map(|k| fixture(&format!("cases/{name}.out{k}")))
                .collect();
            Case {
                name,
                bytes,
                head,
                weights,
                inputs,
                outputs,
            }
        })
        .collect()
}

/// Byte storage whose start is aligned to eight (ADR-0045 "Aligned storage").
struct Aligned {
    storage: Vec<u8>,
    offset: usize,
    len: usize,
}

impl Aligned {
    fn filled(len: usize, byte: u8) -> Self {
        let storage = vec![byte; len + 8];
        let offset = storage.as_ptr().align_offset(8).min(8);
        Self {
            storage,
            offset,
            len,
        }
    }
    fn of(bytes: &[u8]) -> Self {
        let mut out = Self::filled(bytes.len(), 0);
        out.bytes_mut().copy_from_slice(bytes);
        out
    }
    fn bytes(&self) -> &[u8] {
        &self.storage[self.offset..self.offset + self.len]
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.storage[self.offset..self.offset + self.len]
    }
}

struct Plugin {
    adapter: Box<dyn WorkerTransport>,
    device: DeviceHandle,
    world: CpuWorld,
    nonce: u64,
}

struct Loaded {
    model: ModelHandle,
    workspace: WorkspaceHandle,
    context: ModelLoadContextRepr,
}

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

impl Plugin {
    fn open() -> Self {
        host::reset();
        let mut adapter: Box<dyn WorkerTransport> =
            Box::new(hosting::in_process_adapter(1).expect("the CPU plugin hosts"));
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
            world,
            nonce: 0,
        }
    }

    fn context(&self) -> ModelLoadContextRepr {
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
                operation_nonce: self.nonce,
            },
        }
    }

    fn load(&mut self, case: &Case) -> Loaded {
        self.nonce += 1;
        let context = self.context();
        let (inputs, outputs) = ports(&case.head);
        let identity = ContentHashRepr::of(&onnx_graph_identity(&case.bytes).expect("identity"))
            .expect("repr");
        let profile = onnx_graph_profile();
        let signature = graph_signature_hash(&inputs, &outputs);
        let load = GraphLoad {
            source_artifact_hash: identity,
            source_artifact_length: case.bytes.len() as u64,
            profile,
            signature_hash: signature,
            snapshot_hash: graph_snapshot_hash(
                &identity,
                case.bytes.len() as u64,
                &profile,
                &signature,
            ),
            seats: 1,
            max_requests: 1,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            inputs: &inputs,
            outputs: &outputs,
        };
        let answer = self
            .adapter
            .begin_graph_load(self.device, &context, &case.bytes, identity, &load)
            .unwrap_or_else(|r| panic!("{}: begin {r:?}", case.name));
        let manifest = ExecutionManifest::decode(&case.head.manifest).expect("manifest");
        for (tensor, data) in manifest.tensors.iter().zip(&case.weights) {
            let hash = ContentHashRepr::of(
                &write_tree_hash(data.len() as u64, &chunk_leaves(data)).expect("node"),
            )
            .expect("repr");
            assert!(
                data.len() as u64 <= TREE_CHUNK_BYTES * 1024,
                "one write per tensor"
            );
            self.adapter
                .write_model_chunk(answer.load, &context, 0, tensor.offset, data, hash)
                .unwrap_or_else(|r| panic!("{}: write {r:?}", case.name));
        }
        let model = self
            .adapter
            .seal_model(answer.load, answer.workspace, &context)
            .unwrap_or_else(|r| panic!("{}: seal {r:?}", case.name));
        Loaded {
            model,
            workspace: answer.workspace,
            context,
        }
    }

    fn release(&mut self, loaded: &Loaded) {
        self.adapter
            .release_workspace(loaded.workspace, &loaded.context)
            .expect("workspace released");
        self.adapter
            .release_model(loaded.model, &loaded.context)
            .expect("model released");
    }

    /// One request at slot 0 with the case's inputs at the input ports' largest shapes; the
    /// written bytes of each output.
    fn run(&mut self, loaded: &Loaded, case: &Case) -> Result<Vec<Vec<u8>>, PluginRefusal> {
        let storage: Vec<Aligned> = case.inputs.iter().map(|b| Aligned::of(b)).collect();
        let tensors: Vec<GraphTensor<'_>> = case
            .head
            .inputs
            .iter()
            .zip(&storage)
            .enumerate()
            .map(|(port, (row, bytes))| GraphTensor {
                port: port as u32,
                dtype: row.dtype,
                rank: row.rank,
                shape: row.max,
                bytes: bytes.bytes(),
            })
            .collect();
        let mut out_storage: Vec<Aligned> = case
            .outputs
            .iter()
            .map(|o| Aligned::filled(o.len(), 0xa5))
            .collect();
        let mut outputs: Vec<GraphOutput<'_>> = case
            .head
            .outputs
            .iter()
            .zip(out_storage.iter_mut())
            .enumerate()
            .map(|(port, ((row, _), bytes))| GraphOutput {
                port: port as u32,
                dtype: row.dtype,
                bytes: bytes.bytes_mut(),
                rank: 0,
                shape: [0; 8],
                written: 0,
            })
            .collect();
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.world.security,
            device_incarnation: self.device.generation(),
            model: loaded.model,
            workspace: loaded.workspace,
            slot: 0,
            reserved: 0,
        };
        let mut requests = [GraphRequest {
            inputs: &tensors,
            outputs: &mut outputs,
        }];
        self.adapter.run_graph(&seat, &mut requests)?;
        Ok(outputs
            .iter()
            .map(|o| o.bytes[..o.written as usize].to_vec())
            .collect())
    }
}

/// `f32` outputs compared with every NaN as one value (decision S3-1); other dtypes byte for byte.
fn canonical(dtype: u32, bytes: &[u8]) -> Vec<u8> {
    if dtype != 66 {
        return bytes.to_vec();
    }
    bytes
        .chunks(4)
        .flat_map(|c| {
            let v = f32::from_le_bytes(c.try_into().expect("four bytes"));
            if v.is_nan() {
                f32::NAN.to_bits().to_le_bytes()
            } else {
                v.to_bits().to_le_bytes()
            }
        })
        .collect()
}

fn same_as_golden(case: &Case, answered: &[Vec<u8>], what: &str) {
    assert_eq!(answered.len(), case.outputs.len(), "{}: {what}", case.name);
    for (port, ((row, _), (got, golden))) in case
        .head
        .outputs
        .iter()
        .zip(answered.iter().zip(&case.outputs))
        .enumerate()
    {
        assert_eq!(
            canonical(row.dtype, got),
            canonical(row.dtype, golden),
            "{}: {what}: port {port}",
            case.name
        );
    }
}

// ---- the controls ---------------------------------------------------------------------------------

/// **Bit-identical at 1, 2, 3 and 8 participants, every node cut.** Each S3 case runs with every
/// node cut into cells (the threshold at zero work) and the lease limited to each count; every
/// answer equals the case's golden output (the reference's), at this process's SIMD level.
#[test]
fn every_case_answers_its_golden_bits_at_one_two_three_and_eight_participants() {
    let _lock = host::plugin_lock();
    let _controls = Controls::set(Some(0));
    let cases = cases();
    assert!(cases.len() >= 50, "the S3 corpus: {}", cases.len());
    let mut plugin = Plugin::open();
    for case in &cases {
        let loaded = plugin.load(case);
        for participants in [1, 2, 3, 8] {
            controls::limit_participants(Some(participants));
            let answered = plugin
                .run(&loaded, case)
                .unwrap_or_else(|r| panic!("{}: {participants}: {r:?}", case.name));
            assert_eq!(
                graph::last_run_participants(),
                participants,
                "{}",
                case.name
            );
            same_as_golden(case, &answered, &format!("{participants} participants"));
        }
        plugin.release(&loaded);
    }
}

/// The case whose largest node is a convolution with a direct kernel (the YuNet stem shape).
fn stem_case() -> Case {
    cases()
        .into_iter()
        .find(|c| c.name == "conv02_stride2_yunet_stem")
        .expect("the stem case")
}

/// **A panic inside one cell answers `PANIC`, and nothing is held after it.** The panic is raised
/// on whichever participant runs that cell; the pool resumes it on the caller after every
/// participant stopped and the plugin's guard answers `PANIC`, which the host treats as terminal
/// for that adapter (the existing rule: a handler that unwound is not given more work). The
/// lease's workers are back — a fresh lease of the pool gets all of them — and a fresh plugin's
/// run of the same graph is exact.
#[test]
fn a_panic_inside_a_cell_answers_panic_and_returns_the_workers() {
    let _lock = host::plugin_lock();
    let _controls = Controls::set(Some(0));
    let case = stem_case();
    controls::limit_participants(Some(8));
    for cell in [0, 1, 3] {
        let mut plugin = Plugin::open();
        let loaded = plugin.load(&case);
        fault::panic_in_cell(Some(cell));
        let refused = plugin.run(&loaded, &case);
        fault::panic_in_cell(None);
        assert_eq!(
            refused.as_ref().map_err(PluginRefusal::status).err(),
            Some(Status::PANIC),
            "cell {cell}"
        );
        assert!(
            plugin.run(&loaded, &case).is_err(),
            "cell {cell}: the adapter that panicked takes no more work"
        );
        assert_eq!(
            pool().lease(8).participants(),
            8,
            "cell {cell}: every worker came back"
        );
        let mut plugin = Plugin::open();
        let loaded = plugin.load(&case);
        let answered = plugin.run(&loaded, &case).expect("a fresh plugin's run");
        assert_eq!(graph::last_run_participants(), 8);
        same_as_golden(&case, &answered, &format!("after a panic in cell {cell}"));
        assert_eq!(pool().lease(8).participants(), 8, "and after a normal run");
        plugin.release(&loaded);
    }
}

/// **Cutting allocates nothing.** A run at 8 participants with every node cut makes exactly as
/// many allocations, of the same bytes, as the same run at one participant (inline, uncut): the
/// cells, the participants' scratch and the step add none. (The run's remaining allocations are the
/// executor's per-node operand lists and the answer, the same at every count.)
#[test]
fn a_run_allocates_the_same_at_eight_participants_as_at_one() {
    let _lock = host::plugin_lock();
    let _controls = Controls::set(Some(0));
    let case = stem_case();
    let mut plugin = Plugin::open();
    let loaded = plugin.load(&case);
    let mut figures = Vec::new();
    for participants in [1, 8, 1, 8] {
        controls::limit_participants(Some(participants));
        // Warm: the first run of a count touches nothing new, but measure the second.
        plugin.run(&loaded, &case).expect("warm");
        let (answered, allocations, bytes) = counted(|| plugin.run(&loaded, &case));
        same_as_golden(&case, &answered.expect("a run"), "counted");
        assert_eq!(graph::last_run_participants(), participants);
        figures.push((participants, allocations, bytes));
    }
    eprintln!("allocations per run (participants, count, bytes): {figures:?}");
    assert_eq!(figures[0].1, figures[1].1, "{figures:?}");
    assert_eq!(figures[0].2, figures[1].2, "{figures:?}");
    assert_eq!(figures[2], figures[0], "{figures:?}");
    assert_eq!(figures[3], figures[1], "{figures:?}");
    plugin.release(&loaded);
}

/// **The device ledger holds a graph load's own bytes and nothing for the worker pool**, after
/// either half's release. The process-wide pool is the serving process's memory and is charged
/// once at graph-server start-up (`tenta_serving::graph::charge_worker_pool`), not per backend:
/// CG2's transitional backend charge is gone. So releasing the workspace first leaves exactly the
/// weights and releasing the model first exactly the arenas, the two halves add up to the whole
/// load, a run (which leases the pool) adds nothing, and both orders give everything back. The host
/// refuses a model's release while its workspace is held (`BUSY`), so the model-first order
/// reaches the backend only through its own table, called here directly.
///
/// **Mutation.** Charge the pool in the backend again (at the load, refunded with the last one):
/// the halves add up to the whole load plus the pool.
#[test]
fn a_graph_load_holds_only_its_own_bytes_in_the_device_ledger() {
    let _lock = host::plugin_lock();
    let _controls = Controls::set(None);
    let case = stem_case();
    let mut plugin = Plugin::open();
    let free = |plugin: &mut Plugin| {
        plugin
            .adapter
            .placement_capabilities(plugin.device)
            .expect("a report")
            .device_free
    };
    let before = free(&mut plugin);

    // The workspace first: the weights stay.
    let loaded = plugin.load(&case);
    let whole = before - free(&mut plugin);
    plugin.run(&loaded, &case).expect("a run on the pool");
    assert_eq!(before - free(&mut plugin), whole, "a run charges nothing");
    plugin
        .adapter
        .release_workspace(loaded.workspace, &loaded.context)
        .expect("workspace released");
    let weights = before - free(&mut plugin);
    plugin
        .adapter
        .release_model(loaded.model, &loaded.context)
        .expect("model released");
    assert_eq!(free(&mut plugin), before, "workspace then model: all back");

    // The model first: the host refuses it; the backend's own table takes it, and the arenas stay.
    let loaded = plugin.load(&case);
    assert_eq!(
        before - free(&mut plugin),
        whole,
        "the same load, the same charge"
    );
    let refused = plugin
        .adapter
        .release_model(loaded.model, &loaded.context)
        .expect_err("the host keeps the workspace-first order");
    assert_eq!(refused.status(), Status::BUSY);
    let table = tenta_backend_cpu::plugin::model_artifact_load_table();
    let release_model = table.release_model.expect("release_model");
    let release_workspace = table.release_workspace.expect("release_workspace");
    assert_eq!(release_model(loaded.model, &loaded.context), Status::OK);
    let arenas = before - free(&mut plugin);
    assert!(weights > 0 && arenas > 0, "{weights} {arenas}");
    assert_eq!(weights + arenas, whole, "the halves are the whole load");
    assert_eq!(
        release_workspace(loaded.workspace, &loaded.context),
        Status::OK
    );
    assert_eq!(free(&mut plugin), before, "model then workspace: all back");
}

/// The process-wide worker pool is started by the graph load, not by the first run: the runs in
/// this binary use the pool the test owns, so only `begin_graph_load` can have created the global.
///
/// **Mutation.** Remove the `WorkerPool::global()` call from `graph::begin`: the pool stays
/// unstarted after the load, and the first real run would create it.
#[test]
fn a_graph_load_starts_the_process_pool_before_any_run() {
    let _lock = host::plugin_lock();
    let _controls = Controls::set(None);
    let case = stem_case();
    let mut plugin = Plugin::open();
    let loaded = plugin.load(&case);
    assert!(
        WorkerPool::global_started(),
        "the load starts the pool; a run never creates it"
    );
    plugin.release(&loaded);
}
