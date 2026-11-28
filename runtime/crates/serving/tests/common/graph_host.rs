// =============================================================================
// File: graph_host.rs
// Description: Original typed CPU graph-session owners for in-process and OS-worker controls.
// Example: let hosted = Hosted::in_process(); let loan = hosted.source();
// =============================================================================

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_cpu::{CpuWorld, host, hosting};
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
use tenta_serving::graph::GraphSession;
use tenta_serving::graph_charges::GraphCharges;

thread_local! {
    static GRAPH_ALLOCATION_PROBE: Cell<(bool, usize, usize, usize)> = const {
        Cell::new((false, 0, 0, 0))
    };
}

struct GraphAllocationProbe;

/// The process-wide gauge (S4d2): whether it counts, the live bytes since it was armed, its peak.
static GLOBAL_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GLOBAL_LIVE: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
static GLOBAL_PEAK: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

fn global_step(bytes: isize) {
    use std::sync::atomic::Ordering;
    if GLOBAL_ACTIVE.load(Ordering::Relaxed) {
        let live = GLOBAL_LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        GLOBAL_PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for GraphAllocationProbe {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            global_step(layout.size() as isize);
            let _ = GRAPH_ALLOCATION_PROBE.try_with(|probe| {
                let (active, live, peak, count) = probe.get();
                if active {
                    let live = live + layout.size();
                    probe.set((active, live, peak.max(live), count + 1));
                }
            });
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        global_step(-(layout.size() as isize));
        let _ = GRAPH_ALLOCATION_PROBE.try_with(|probe| {
            let (active, live, peak, count) = probe.get();
            if active {
                probe.set((active, live.saturating_sub(layout.size()), peak, count));
            }
        });
        unsafe { System.dealloc(pointer, layout) };
    }
}

#[global_allocator]
static GRAPH_ALLOCATOR: GraphAllocationProbe = GraphAllocationProbe;

pub(crate) fn allocation_peak<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    GRAPH_ALLOCATION_PROBE.with(|probe| probe.set((true, 0, 0, 0)));
    let answer = work();
    let (_, _, peak, allocations) = GRAPH_ALLOCATION_PROBE.with(|probe| {
        let measured = probe.get();
        probe.set((false, 0, 0, 0));
        measured
    });
    (answer, peak, allocations)
}

/// **Every thread's allocations while `work` runs** (S4d2): the peak of the bytes allocated and
/// not yet freed since it began, over the whole process — the serving loop, the acceptor, every
/// reader and the test's own clients. Frees of memory allocated before it began lower the figure,
/// so the peak is a bound on what was allocated during `work`, not below it.
// Not every control that includes this helper counts every thread.
#[allow(dead_code)]
pub(crate) fn global_allocation_peak<T>(work: impl FnOnce() -> T) -> (T, usize) {
    use std::sync::atomic::Ordering;
    GLOBAL_LIVE.store(0, Ordering::SeqCst);
    GLOBAL_PEAK.store(0, Ordering::SeqCst);
    GLOBAL_ACTIVE.store(true, Ordering::SeqCst);
    let answer = work();
    GLOBAL_ACTIVE.store(false, Ordering::SeqCst);
    let peak = GLOBAL_PEAK.load(Ordering::SeqCst);
    (answer, usize::try_from(peak).unwrap_or(0))
}

const WORKER_PORT: &str = "TF_TYPED_GRAPH_WORKER_PORT";
const WORKER_GENERATION: &str = "TF_TYPED_GRAPH_WORKER_GENERATION";

pub(crate) struct Hosted {
    pub(crate) execution: ExecutionFront,
    pub(crate) port: ModelPort,
    pub(crate) device: DeviceFront,
    pub(crate) world: CpuWorld,
    parent: OriginalSourceParent<()>,
    backend: BackendFront,
    owner: TrustedExecutionHost,
    worker: Option<Child>,
    closed: bool,
}

impl Hosted {
    pub(crate) fn in_process() -> Self {
        host::reset();
        let adapter = hosting::in_process_adapter(1).expect("the CPU plugin hosts");
        Self::open(Box::new(adapter), None, None)
    }

    pub(crate) fn worker() -> Self {
        let mut registry = AdapterRegistry::new();
        let generation = hosting::register(&mut registry, &tenta_backend_cpu::plugin::tables())
            .expect("the backend registers")
            .generation();
        let (child, stream) = start_worker(generation).expect("an OS worker process");
        let bootstrap = stream
            .try_clone()
            .expect("the same socket for fixture bootstrap");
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
        let policy = EventRetentionPolicy::new(NonZeroUsize::new(4096).expect("nonzero retention"));
        let owner = TrustedExecutionHost::from_owned(adapter, generation, policy)
            .expect("the original session");
        let execution = owner.execution();
        let port = owner.model_port();
        let mut startup = StartupConstruction::holding();
        startup.acquire_process_entry_channel();
        assert!(
            startup.launch_profile_absent(),
            "the fixture has no deployment launch profile"
        );
        let construction = OriginalSourceParentConstruction::holding(startup, vec![()]);
        let parent = construction
            .complete_unenforced(&port)
            .unwrap_or_else(|cause| {
                panic!(
                    "the original fixture parent: {:?} {:?}",
                    cause.cause(),
                    cause.gate_cause()
                )
            });
        if let Some(stream) = bootstrap.as_mut() {
            let context = parent
                .fixture_installation_context()
                .expect("the actual parent installation context");
            for word in [
                context.endpoint_id,
                context.parent_incarnation,
                context.transport_incarnation,
            ] {
                stream
                    .write_all(&word.to_le_bytes())
                    .expect("fixture bootstrap write");
            }
        }
        let world = CpuWorld::fixed();
        let backend = execution
            .create(world.create_info(u32::try_from(generation).expect("generation fits")))
            .expect("created");
        let device = execution
            .open_device(&backend, world.physical_device, world.security)
            .expect("opened");
        if worker.is_none() {
            parent
                .install_device(&port, &device)
                .expect("the actual device installation");
        }
        parent
            .publish(&port, &[&device])
            .expect("the parent publishes last");
        parent
            .admit_row(0, &port, &device, world.security)
            .expect("the actual device row");
        Self {
            execution,
            port,
            device,
            world,
            parent,
            backend,
            owner,
            worker,
            closed: false,
        }
    }

    pub(crate) fn session(&self, charges: Arc<GraphCharges>) -> GraphSession<'_> {
        GraphSession::open(
            &self.execution,
            &self.port,
            &self.device,
            self.world.security,
            "cpu",
            charges,
        )
        .expect("a typed graph session")
    }

    pub(crate) fn source(&self) -> SourceOperationLoan<()> {
        self.parent.issue(0).expect("the original source loan")
    }

    pub(crate) fn close(&mut self) {
        self.parent
            .retire_row(0)
            .expect("the original row retires after release");
        self.execution
            .close_device(&self.device)
            .expect("the typed device closes");
        self.execution
            .destroy(&self.backend)
            .expect("the typed backend closes");
        self.owner.shutdown().expect("the original session closes");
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

pub(crate) fn both_modes(mut body: impl FnMut(&mut Hosted, &str)) {
    let _lock = host::plugin_lock();
    let mut here = Hosted::in_process();
    body(&mut here, "in process");
    drop(here);
    host::reset();
    let mut there = Hosted::worker();
    body(&mut there, "worker");
}

fn start_worker(generation: u64) -> io::Result<(Child, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = Command::new(env::current_exe()?)
        .args(["--exact", "typed_worker_main", "--ignored", "--nocapture"])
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
                // BSD sockets (macOS) inherit the listener's non-blocking mode on `accept`.
                stream.set_nonblocking(false)?;
                stream.set_nodelay(true)?;
                return Ok((child, stream));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            return Err(io::Error::other("the typed worker did not connect"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

pub(crate) fn worker_main() {
    let port = env::var(WORKER_PORT).expect("fixture worker port");
    let generation: u64 = env::var(WORKER_GENERATION)
        .expect("fixture worker generation")
        .parse()
        .expect("generation");
    let mut stream =
        TcpStream::connect(format!("127.0.0.1:{port}")).expect("the original worker socket");
    stream
        .set_nodelay(true)
        .expect("no delayed acknowledgments");
    let mut words = [0_u64; 3];
    for word in &mut words {
        let mut bytes = [0; 8];
        stream
            .read_exact(&mut bytes)
            .expect("fixture installation bootstrap");
        *word = u64::from_le_bytes(bytes);
    }
    host::reset();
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
        .expect("the actual worker-thread fixture lease");
    let mut original = std::pin::pin!(original);
    let exit = hosting::serve_worker(original.as_mut());
    std::process::exit(WorkerProcessStatus::of_exit(&exit).code());
}

/// The S3/S4 controls' owned inputs, lent to the borrowed `GraphSession::run` (S4c2c D3) without
/// an allocation: at most 32 views in a fixed array. The outputs come back as before.
pub(crate) trait RunHost {
    fn run_host(
        &mut self,
        source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
        graph: &tenta_serving::graph::LoadedGraph,
        slot: u32,
        inputs: &[tenta_serving::graph::HostTensor],
    ) -> Result<Vec<tenta_serving::graph::HostTensor>, tenta_serving::graph::GraphSessionRefusal>;
}

impl RunHost for GraphSession<'_> {
    fn run_host(
        &mut self,
        source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
        graph: &tenta_serving::graph::LoadedGraph,
        slot: u32,
        inputs: &[tenta_serving::graph::HostTensor],
    ) -> Result<Vec<tenta_serving::graph::HostTensor>, tenta_serving::graph::GraphSessionRefusal>
    {
        const NONE: tenta_serving::tensor_frame::FrameTensor<'static> =
            tenta_serving::tensor_frame::FrameTensor {
                port: 0,
                dtype: 0,
                rank: 0,
                shape: [0; 8],
                bytes: &[],
            };
        let mut views = [NONE; 33];
        for (index, (view, tensor)) in views.iter_mut().zip(inputs).enumerate() {
            *view = tensor.view(u32::try_from(index).expect("a port index"));
        }
        let count = inputs.len().min(views.len());
        self.run(source, graph, slot, &views[..count])
            .map(|answer| answer.outputs)
    }
}
