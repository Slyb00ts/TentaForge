// =============================================================================
// File: onnx_graph_fuzz.rs
// Description: The in-tree deterministic fuzz targets of TF-P02-080 S3 (hostile-inputs.md §4,
//              decision S2-3): F8 schema mutations, F9 the admitted-head differential and F10 the
//              run bounds, and control C8's allocation and time bound on the 47 hostile heads. The
//              CPU plugin runs in this process through the host's in-process adapter.
// Example: cargo test -p tenta-backend-cpu --test onnx_graph_fuzz
//          TENTA_FUZZ_ITERATIONS=100 TENTA_FUZZ_SEED=7 cargo test -p tenta-backend-cpu
//          --test onnx_graph_fuzz -- --ignored long_run
// =============================================================================

//! Every input runs under the S2 harness's two bounds: a thread-local `PeakCounting` allocator
//! (the plugin runs on the calling thread here, so its allocations are counted) and a 2 s limit.
//! The peak bound is a constant multiple of what the input itself holds — the head, the weights,
//! the request and output bytes, and the arena the backend answered — plus a fixed 4 MiB: a load
//! never allocates in proportion to anything else, and a refused head allocates in proportion to
//! its own length only.
//!
//! - **F8** mutates one thing in a valid case head (a record field, a value dimension, an operand
//!   index or an operation), or, with equal weight, sets an attribute admission depends on to an
//!   extreme. The head is re-encoded with valid framing, a recomputed signature and manifest, and
//!   result dimensions re-inferred where the harness can. Admission refuses with a typed rule or
//!   admits; an admitted head loads and runs without a panic, writes exactly its declared bytes,
//!   and equals the reference whenever the reference runs it.
//! - **F9** builds small random graphs over the realized entries directly as heads (symbolic
//!   batches and copy ports included) with static extents of at most 16; every one must load, and
//!   the CPU must equal the reference bit for bit (NaN canonical, decision S3-1).
//! - **F10** runs the conformance head and `h29` with request shapes inside and outside the
//!   bounds, random capacities, random request counts and random slots, through the host and
//!   straight at the plugin: inside answers `OK` and equals the reference; outside is refused and
//!   no output byte changes; nothing panics.
//!
//! A failing input is printed as hex so it can be added to the fixtures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;
use tenta_backend_cpu::graph::CPU_GRAPH_REALIZATIONS;
use tenta_backend_cpu::{CpuWorld, host, hosting};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::conformance::onnx_graph_profile;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::graph::{
    GraphLoad, GraphOutput, GraphRequest, GraphTensor, graph_signature_hash, graph_snapshot_hash,
};
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, GraphOutputRepr, GraphPortRepr, GraphRequestRepr,
    GraphTensorRepr, ModelHandle, ModelLoadContextRepr, MutSliceRepr, SeatContextRepr, SliceRepr,
    SourceOperationContext, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ExecutionManifest, ManifestTensorDescriptor, ONNX_GRAPH_PASSES, OnnxGraphClass,
    OnnxGraphDimension, OnnxGraphExpression, OnnxGraphField, OnnxGraphHead, OnnxGraphNode,
    OnnxGraphOperation, OnnxGraphParseLimits, OnnxGraphPortRow, OnnxGraphRecord, OnnxGraphValue,
    OnnxGraphWeightBinding, ProfileDescriptor, SpanDescriptor, TREE_CHUNK_BYTES, chunk_leaves,
    decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_dtype_width, onnx_graph_identity,
    onnx_graph_signature, onnx_graph_source_hash, write_tree_hash,
};
use tenta_reference::onnx::{ReferenceTensor, run_onnx_graph};
use tenta_schedule::graph::{ONNX_SCHEMA_DIGESTS, admit};

// ---- the bounds: a thread-local counting allocator ---------------------------

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
}

unsafe impl GlobalAlloc for PeakCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak, count) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current), count + 1));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak, count) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak, count));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PEAK_COUNTING: PeakCounting = PeakCounting;

/// The fixed part of the peak bound.
const PEAK_FIXED: usize = 4 << 20;
/// The allocations beside the input's own: a path whose count outgrows its input exceeds the line however fast the machine is.
const ALLOCATIONS_FIXED: usize = 2048;
/// The allocations the input may cost for each byte it holds.
const ALLOCATIONS_PER_BYTE: usize = 1;
/// The proportional part: bytes allocated per byte the input holds.
const PEAK_FACTOR: usize = 8;

/// What one bounded input held, for its peak bound.
#[derive(Default)]
struct Held(usize);

/// Runs `work` under the peak and the allocation-count bounds and checks them. `work` adds what the input holds to `held`.
fn bounded<T>(what: &str, work: impl FnOnce(&mut Held) -> T) -> T {
    let mut held = Held::default();
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let result = work(&mut held);
    let (peak, count) = TRACK.with(|track| {
        let (_, _, peak, count) = track.get();
        track.set((false, 0, 0, 0));
        (peak, count)
    });
    let allocations = ALLOCATIONS_FIXED + ALLOCATIONS_PER_BYTE * held.0;
    assert!(
        count <= allocations,
        "{what}: {count} allocations, bound {allocations} for {} B held",
        held.0
    );
    let bound = PEAK_FIXED + PEAK_FACTOR * held.0;
    assert!(
        peak <= bound,
        "{what}: allocated a peak of {peak} B, bound {bound} B for {} B held",
        held.0
    );
    result
}

// ---- the generator ---------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 { 0 } else { self.next() % bound }
    }
    fn index(&mut self, len: usize) -> usize {
        self.below(len as u64) as usize
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.index(items.len())]
    }
    /// A finite f32 in about ±128, or, with `special` percent, an edge value.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn value_f32(&mut self, special: u64) -> f32 {
        if self.chance(special) {
            return *self.pick(&[
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                0.0,
                f32::MAX,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE / 4.0,
            ]);
        }
        ((((self.next() >> 40) as f64) - 8_388_608.0) / 65_536.0) as f32
    }
    /// `count` elements of `dtype`, little-endian.
    fn data(&mut self, dtype: u32, count: usize, special: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * width(dtype));
        for _ in 0..count {
            match dtype {
                66 => out.extend_from_slice(&self.value_f32(special).to_le_bytes()),
                80 => out.extend_from_slice(&(self.next() as u32).to_le_bytes()),
                98 => out.extend_from_slice(&self.next().to_le_bytes()),
                _ => out.push(self.next() as u8),
            }
        }
        out
    }
}

fn iterations(default: u64) -> u64 {
    std::env::var("TENTA_FUZZ_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn seed(pinned: u64) -> u64 {
    std::env::var("TENTA_FUZZ_SEED")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(pinned)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn width(dtype: u32) -> usize {
    onnx_graph_dtype_width(dtype).map_or(1, |w| w as usize)
}

// ---- fixtures and the profile ----------------------------------------------------------------------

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

fn decode(bytes: &[u8]) -> Option<OnnxGraphHead> {
    decode_onnx_graph_head(bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .ok()
        .map(|(head, _)| head)
}

fn canonical(dtype: u32, bytes: &[u8]) -> Vec<u8> {
    if dtype != 66 {
        return bytes.to_vec();
    }
    bytes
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

// ---- the plugin, in this process ---------------------------------------------------------------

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
    backend: tenta_device::plugin::repr::BackendHandle,
    world: CpuWorld,
    nonce: u64,
    loads: u64,
}

struct Loaded {
    model: ModelHandle,
    workspace: WorkspaceHandle,
    context: ModelLoadContextRepr,
    arena: u64,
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
            backend,
            world,
            nonce: 0,
            loads: 0,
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

    /// Begins, writes and seals a load. The host keeps 64 model records per device until it
    /// closes, so the device is reopened every 32 loads (every load here is released first).
    fn load(
        &mut self,
        bytes: &[u8],
        head: &OnnxGraphHead,
        weights: &[Vec<u8>],
        seats: u32,
        max_requests: u32,
    ) -> Result<Loaded, PluginRefusal> {
        self.loads += 1;
        if self.loads.is_multiple_of(32) {
            self.adapter.close_device(self.device).expect("closed");
            self.device = self
                .adapter
                .open_device(
                    self.backend,
                    self.world.physical_device,
                    self.world.security,
                )
                .expect("reopened");
        }
        self.nonce += 1;
        let context = self.context();
        let (inputs, outputs) = ports(head);
        let identity =
            ContentHashRepr::of(&onnx_graph_identity(bytes).expect("identity")).expect("repr");
        let profile = onnx_graph_profile();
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
        let answer =
            self.adapter
                .begin_graph_load(self.device, &context, bytes, identity, &load)?;
        let manifest = ExecutionManifest::decode(&head.manifest).expect("an admitted manifest");
        let leaves = (16 << 20) / TREE_CHUNK_BYTES as usize;
        let mut written = Ok(());
        'tensors: for (tensor, data) in manifest.tensors.iter().zip(weights) {
            for (index, piece) in data.chunks(leaves * TREE_CHUNK_BYTES as usize).enumerate() {
                let offset = tensor.offset + (index * leaves) as u64 * TREE_CHUNK_BYTES;
                let hash = ContentHashRepr::of(
                    &write_tree_hash(piece.len() as u64, &chunk_leaves(piece)).expect("node"),
                )
                .expect("repr");
                if let Err(refusal) =
                    self.adapter
                        .write_model_chunk(answer.load, &context, 0, offset, piece, hash)
                {
                    written = Err(refusal);
                    break 'tensors;
                }
            }
        }
        let sealed = written.and_then(|()| {
            self.adapter
                .seal_model(answer.load, answer.workspace, &context)
        });
        match sealed {
            Ok(model) => Ok(Loaded {
                model,
                workspace: answer.workspace,
                context,
                arena: answer.arena_bytes_per_seat.saturating_mul(u64::from(seats)),
            }),
            Err(refusal) => {
                self.adapter
                    .abort_model_load(answer.load, answer.workspace, &context)
                    .expect("aborted");
                Err(refusal)
            }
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

    fn seat(&self, loaded: &Loaded, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.world.security,
            device_incarnation: self.device.generation(),
            model: loaded.model,
            workspace: loaded.workspace,
            slot,
            reserved: 0,
        }
    }
}

fn ports(head: &OnnxGraphHead) -> (Vec<GraphPortRepr>, Vec<GraphPortRepr>) {
    let port = |row: &OnnxGraphPortRow| GraphPortRepr {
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

/// One request's tensors: per input port its dtype, dims and bytes.
type Request = Vec<(u32, Vec<u64>, Vec<u8>)>;

/// One request's answer: per output port its dtype, dims and written bytes.
type Answer = Vec<(u32, Vec<u64>, Vec<u8>)>;

/// Runs one request through the host at slot 0 with exact output capacities taken from
/// `expected` dims, answering each output's dtype, dims and written bytes.
fn run_one(
    plugin: &mut Plugin,
    loaded: &Loaded,
    head: &OnnxGraphHead,
    request: &Request,
    capacities: &[usize],
) -> Result<Answer, PluginRefusal> {
    let storage: Vec<Aligned> = request.iter().map(|(_, _, b)| Aligned::of(b)).collect();
    let tensors: Vec<GraphTensor<'_>> = request
        .iter()
        .zip(&storage)
        .enumerate()
        .map(|(port, ((dtype, dims, _), bytes))| GraphTensor {
            port: port as u32,
            dtype: *dtype,
            rank: dims.len() as u32,
            shape: shape_of(dims),
            bytes: bytes.bytes(),
        })
        .collect();
    let mut out_storage: Vec<Aligned> = capacities.iter().map(|c| Aligned::filled(*c, 0)).collect();
    let mut outputs: Vec<GraphOutput<'_>> = head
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
    let seat = plugin.seat(loaded, 0);
    let mut requests = [GraphRequest {
        inputs: &tensors,
        outputs: &mut outputs,
    }];
    plugin.adapter.run_graph(&seat, &mut requests)?;
    Ok(outputs
        .iter()
        .map(|o| {
            (
                o.dtype,
                o.shape[..o.rank as usize].to_vec(),
                o.bytes[..o.written as usize].to_vec(),
            )
        })
        .collect())
}

fn shape_of(dims: &[u64]) -> [u64; 8] {
    let mut shape = [0_u64; 8];
    for (slot, d) in shape.iter_mut().zip(dims) {
        *slot = *d;
    }
    shape
}

fn reference(
    head: &OnnxGraphHead,
    weights: &[Vec<u8>],
    request: &Request,
) -> Option<Vec<ReferenceTensor>> {
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let inputs: Vec<ReferenceTensor> = request
        .iter()
        .map(|(dtype, dims, bytes)| ReferenceTensor {
            dtype: *dtype,
            dims: dims.clone(),
            bytes: bytes.clone(),
        })
        .collect();
    run_onnx_graph(head, &refs, &inputs).ok()
}

// ---- building heads --------------------------------------------------------------------------------

/// A dimension the harness builds: static, or the one symbolic batch (`Expression(0)`, symbol 1,
/// bounds `[1, BATCH_MAX]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extent {
    S(u64),
    N,
}

const BATCH_MAX: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ref {
    Input(usize),
    Weight(usize),
    Node(usize),
}

/// A graph before encoding: values by reference, nodes in order.
#[derive(Clone, Debug, Default)]
struct Spec {
    inputs: Vec<(u32, Vec<Extent>)>,
    weights: Vec<(u32, Vec<u64>, Vec<u8>)>,
    nodes: Vec<SpecNode>,
    outputs: Vec<Ref>,
}

#[derive(Clone, Debug)]
struct SpecNode {
    op: &'static str,
    fields: Vec<OnnxGraphField>,
    operands: Vec<Ref>,
    dtype: u32,
    dims: Vec<Extent>,
}

impl Spec {
    fn dims(&self, value: Ref) -> (u32, Vec<Extent>) {
        match value {
            Ref::Input(i) => self.inputs[i].clone(),
            Ref::Weight(k) => (
                self.weights[k].0,
                self.weights[k].1.iter().map(|d| Extent::S(*d)).collect(),
            ),
            Ref::Node(n) => (self.nodes[n].dtype, self.nodes[n].dims.clone()),
        }
    }
}

fn schema_of(name: &str) -> (u32, [u8; 32]) {
    ONNX_SCHEMA_DIGESTS
        .iter()
        .find(|(n, _, _, _)| *n == name)
        .map(|(_, version, digest, _)| (*version, *digest))
        .expect("a realized operation")
}

fn row_of(dtype: u32, dims: &[Extent]) -> OnnxGraphPortRow {
    let mut row = OnnxGraphPortRow {
        role: 1,
        pair: 0,
        dtype,
        rank: dims.len() as u32,
        min: [0; 8],
        max: [0; 8],
        symbol: [0; 8],
        value_dependent: 0,
    };
    for (axis, dim) in dims.iter().enumerate() {
        match dim {
            Extent::S(d) => {
                row.min[axis] = *d;
                row.max[axis] = *d;
            }
            Extent::N => {
                row.min[axis] = 1;
                row.max[axis] = BATCH_MAX;
                row.symbol[axis] = 1;
            }
        }
    }
    row
}

fn weight_encoding(dtype: u32) -> u32 {
    if dtype == 66 { 0 } else { dtype }
}

/// The manifest of `weights` (one span, each tensor at a 64-byte boundary), as the S2 encoder
/// writes it.
fn manifest_of(
    profile: &ProfileDescriptor,
    source_sha256: [u8; 32],
    signature: &ContentHash,
    weights: &[(u32, Vec<u64>, Vec<u8>)],
) -> Vec<u8> {
    let mut tensors = Vec::new();
    let mut end = 0_u64;
    for (k, (dtype, dims, data)) in weights.iter().enumerate() {
        let offset = if k == 0 { 0 } else { end.div_ceil(64) * 64 };
        tensors.push(ManifestTensorDescriptor {
            role: 0,
            name: format!("w{k:08}"),
            dimensions: dims.clone(),
            encoding: weight_encoding(*dtype),
            span: 0,
            offset,
            length: data.len() as u64,
            alignment: 64,
            chunks: chunk_leaves(data),
            hash: ContentHash::new(
                SchemaId::new("tentaforge-model-tensor", 2).expect("schema"),
                [0; 32],
            ),
            provenance: format!("onnx-initializer {k}"),
        });
        end = offset + data.len() as u64;
    }
    ExecutionManifest {
        profile: profile.clone(),
        model_snapshot_hash: onnx_graph_source_hash(source_sha256).expect("source hash"),
        binding_schema_id: "onnx-graph-weights".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: signature.clone(),
        schedule_class: 0,
        schedule_hash: ContentHash::new(
            SchemaId::new("tentaforge-execution-schedule", 1).expect("schema"),
            [0; 32],
        ),
        spans: if weights.is_empty() {
            Vec::new()
        } else {
            vec![SpanDescriptor {
                ordinal: 0,
                kind: 0,
                arena_offset: 0,
                length: end.div_ceil(64) * 64,
                alignment: 64,
                hash: ContentHash::new(
                    SchemaId::new("tentaforge-model-span", 2).expect("schema"),
                    [0; 32],
                ),
            }]
        },
        tensors,
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes")
    .encode()
    .expect("manifest")
}

/// Encodes a spec: operations ascending, attribute records shared and in first-reference order,
/// weights in first-reference order, one expression for the symbolic batch.
fn encode(spec: &Spec, profile: &ProfileDescriptor) -> (Vec<u8>, OnnxGraphHead) {
    let ic = spec.inputs.len() as u32;
    let wc = spec.weights.len() as u32;
    let index = |value: Ref| match value {
        Ref::Input(i) => i as u32,
        Ref::Weight(k) => ic + k as u32,
        Ref::Node(n) => ic + wc + n as u32,
    };
    let mut names: Vec<&str> = spec.nodes.iter().map(|n| n.op).collect();
    names.sort_unstable();
    names.dedup();
    let operations: Vec<OnnxGraphOperation> = names
        .iter()
        .map(|name| {
            let (version, schema) = schema_of(name);
            OnnxGraphOperation {
                namespace: "onnx".to_owned(),
                name: (*name).to_owned(),
                version,
                schema,
            }
        })
        .collect();
    let symbolic = spec
        .inputs
        .iter()
        .map(|(_, d)| d)
        .chain(spec.nodes.iter().map(|n| &n.dims))
        .any(|dims| dims.contains(&Extent::N));
    let dims_of = |dims: &[Extent]| -> Vec<OnnxGraphDimension> {
        dims.iter()
            .map(|d| match d {
                Extent::S(d) => OnnxGraphDimension::Static(*d),
                Extent::N => OnnxGraphDimension::Expression(0),
            })
            .collect()
    };
    let mut values: Vec<OnnxGraphValue> = spec
        .inputs
        .iter()
        .map(|(dtype, dims)| OnnxGraphValue {
            dtype: *dtype,
            dimensions: dims_of(dims),
        })
        .collect();
    values.extend(spec.weights.iter().map(|(dtype, dims, _)| {
        OnnxGraphValue {
            dtype: *dtype,
            dimensions: dims
                .iter()
                .map(|d| OnnxGraphDimension::Static(*d))
                .collect(),
        }
    }));
    let mut records: Vec<OnnxGraphRecord> = Vec::new();
    let mut nodes = Vec::new();
    for (n, node) in spec.nodes.iter().enumerate() {
        let operation = names.iter().position(|x| *x == node.op).expect("named") as u32;
        let record = OnnxGraphRecord {
            operation,
            fields: node.fields.clone(),
        };
        let at = records
            .iter()
            .position(|r| *r == record)
            .unwrap_or_else(|| {
                records.push(record);
                records.len() - 1
            });
        nodes.push(OnnxGraphNode {
            operation,
            record: at as u32,
            operands: node.operands.iter().map(|v| index(*v)).collect(),
            results: vec![index(Ref::Node(n))],
        });
        values.push(OnnxGraphValue {
            dtype: node.dtype,
            dimensions: dims_of(&node.dims),
        });
    }
    let inputs: Vec<OnnxGraphPortRow> = spec
        .inputs
        .iter()
        .map(|(dtype, dims)| row_of(*dtype, dims))
        .collect();
    let outputs: Vec<(OnnxGraphPortRow, u32)> = spec
        .outputs
        .iter()
        .map(|value| {
            let (dtype, dims) = spec.dims(*value);
            (row_of(dtype, &dims), index(*value))
        })
        .collect();
    let rows: Vec<OnnxGraphPortRow> = outputs.iter().map(|(r, _)| *r).collect();
    let signature = onnx_graph_signature(&inputs, &rows).expect("signature");
    let source_sha256 = [0x53; 32];
    let manifest = manifest_of(profile, source_sha256, &signature, &spec.weights);
    let head = OnnxGraphHead {
        variant: 0,
        signature,
        source_sha256,
        source_length: 1,
        operations,
        records,
        expressions: if symbolic {
            vec![OnnxGraphExpression::Symbol(1)]
        } else {
            Vec::new()
        },
        values,
        input_count: ic,
        weight_count: wc,
        nodes,
        classes: spec
            .inputs
            .iter()
            .map(|(_, dims)| {
                if dims.contains(&Extent::N) {
                    OnnxGraphClass::Runtime
                } else {
                    OnnxGraphClass::Exact
                }
            })
            .collect(),
        inputs,
        outputs,
        state: Vec::new(),
        manifest,
        bindings: (0..wc)
            .map(|k| OnnxGraphWeightBinding {
                value: ic + k,
                tensor: k,
                lineage: 0,
            })
            .collect(),
        schema_table: profile.schema_ref.clone(),
        passes: ONNX_GRAPH_PASSES.to_vec(),
        specialisation: Vec::new(),
    };
    (head.encode(), head)
}

// ---- static shape inference (the harness's own, never the authority) ------------------------------

fn ints(field: Option<&OnnxGraphField>) -> Option<&[i64]> {
    match field {
        Some(OnnxGraphField::Ints(v)) => Some(v),
        _ => None,
    }
}

fn broadcast(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    let rank = a.len().max(b.len());
    let at = |x: &[u64], i: usize| {
        let pad = rank - x.len();
        if i < pad { 1 } else { x[i - pad] }
    };
    (0..rank)
        .map(|i| match (at(a, i), at(b, i)) {
            (x, y) if x == y => Some(x),
            (1, y) => Some(y),
            (x, 1) => Some(x),
            _ => None,
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn window(extent: u64, begin: i64, end: i64, kernel: i64, stride: i64) -> Option<u64> {
    let padded = i64::try_from(extent)
        .ok()?
        .checked_add(begin)?
        .checked_add(end)?;
    if kernel < 1 || stride < 1 || padded < kernel {
        return None;
    }
    Some(((padded - kernel) / stride + 1) as u64)
}

/// The result dims of `op` on static operands, or `None` where the harness cannot tell.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn infer(op: &str, fields: &[OnnxGraphField], operands: &[Vec<u64>]) -> Option<Vec<u64>> {
    let x = operands.first()?;
    let out = match op {
        "Relu" | "Sigmoid" | "Identity" => x.clone(),
        "Add" => broadcast(x, operands.get(1)?)?,
        "Transpose" => {
            let perm = ints(fields.first())?;
            if perm.len() != x.len() {
                return None;
            }
            perm.iter()
                .map(|p| usize::try_from(*p).ok().and_then(|p| x.get(p).copied()))
                .collect::<Option<Vec<u64>>>()?
        }
        "Reshape" => {
            let shape = ints(fields.first())?;
            let total = x.iter().try_fold(1_u64, |a, d| a.checked_mul(*d))?;
            let mut out = Vec::with_capacity(shape.len());
            let mut unknown = None;
            for (i, s) in shape.iter().enumerate() {
                match *s {
                    0 => out.push(*x.get(i)?),
                    -1 if unknown.is_none() => {
                        unknown = Some(i);
                        out.push(1);
                    }
                    s if s > 0 => out.push(s as u64),
                    _ => return None,
                }
            }
            let known = out.iter().try_fold(1_u64, |a, d| a.checked_mul(*d))?;
            if let Some(i) = unknown {
                if known == 0 || total % known != 0 {
                    return None;
                }
                out[i] = total / known;
            }
            out
        }
        "Conv" | "MaxPool" => {
            let conv = op == "Conv";
            let (kernel, pads, strides) = if conv {
                (
                    ints(fields.get(3))?,
                    ints(fields.get(4))?,
                    ints(fields.get(5))?,
                )
            } else {
                (
                    ints(fields.get(3))?,
                    ints(fields.get(4))?,
                    ints(fields.get(6))?,
                )
            };
            if x.len() != 4 || kernel.len() != 2 || pads.len() != 4 || strides.len() != 2 {
                return None;
            }
            let channels = if conv {
                *operands.get(1)?.first()?
            } else {
                x[1]
            };
            vec![
                x[0],
                channels,
                window(x[2], pads[0], pads[2], kernel[0], strides[0])?,
                window(x[3], pads[1], pads[3], kernel[1], strides[1])?,
            ]
        }
        "Resize" => {
            let scales = match fields.get(7) {
                Some(OnnxGraphField::Floats(v)) => v,
                _ => return None,
            };
            if scales.len() != x.len() {
                return None;
            }
            x.iter()
                .zip(scales)
                .map(|(d, s)| {
                    let v = (*d as f64) * f64::from(f32::from_bits(*s));
                    (v.is_finite() && (1.0..1e9).contains(&v)).then(|| v.floor() as u64)
                })
                .collect::<Option<Vec<u64>>>()?
        }
        _ => return None,
    };
    let elements = out.iter().try_fold(1_u64, |a, d| a.checked_mul(*d))?;
    (elements > 0 && elements <= 1 << 22).then_some(out)
}

/// The result dims with the symbolic batch: inferred at two batch values; an axis that follows
/// the batch is symbolic, any other change refuses.
fn infer_dims(
    op: &str,
    fields: &[OnnxGraphField],
    operands: &[Vec<Extent>],
) -> Option<Vec<Extent>> {
    let at = |n: u64| -> Vec<Vec<u64>> {
        operands
            .iter()
            .map(|dims| {
                dims.iter()
                    .map(|d| if let Extent::S(d) = d { *d } else { n })
                    .collect()
            })
            .collect()
    };
    let two = infer(op, fields, &at(2))?;
    let three = infer(op, fields, &at(3))?;
    let one = infer(op, fields, &at(1))?;
    let four = infer(op, fields, &at(4))?;
    if two.len() != three.len() {
        return None;
    }
    two.iter()
        .zip(&three)
        .zip(one.iter().zip(&four))
        .map(
            |((a, b), (c, d))| match (a == b, (*a, *b, *c, *d) == (2, 3, 1, 4)) {
                (true, _) if c == a && d == a => Some(Extent::S(*a)),
                (false, true) => Some(Extent::N),
                _ => None,
            },
        )
        .collect()
}

// ---- F9: random admitted graphs, the CPU against the reference -------------------------------------

fn conv_fields(
    group: i64,
    kernel: [i64; 2],
    pads: [i64; 4],
    strides: [i64; 2],
) -> Vec<OnnxGraphField> {
    vec![
        OnnxGraphField::Spelling("NOTSET".into()),
        OnnxGraphField::Ints(vec![1, 1]),
        OnnxGraphField::Int(group),
        OnnxGraphField::Ints(kernel.to_vec()),
        OnnxGraphField::Ints(pads.to_vec()),
        OnnxGraphField::Ints(strides.to_vec()),
    ]
}

fn pool_fields(kernel: [i64; 2], pads: [i64; 4], strides: [i64; 2]) -> Vec<OnnxGraphField> {
    vec![
        OnnxGraphField::Spelling("NOTSET".into()),
        OnnxGraphField::Int(0),
        OnnxGraphField::Ints(vec![1, 1]),
        OnnxGraphField::Ints(kernel.to_vec()),
        OnnxGraphField::Ints(pads.to_vec()),
        OnnxGraphField::Int(0),
        OnnxGraphField::Ints(strides.to_vec()),
    ]
}

fn resize_fields(scales: &[f32]) -> Vec<OnnxGraphField> {
    vec![
        OnnxGraphField::Spelling("asymmetric".into()),
        OnnxGraphField::Float((-0.75_f32).to_bits()),
        OnnxGraphField::Int(0),
        OnnxGraphField::Float(0),
        OnnxGraphField::Spelling("nearest".into()),
        OnnxGraphField::Spelling("floor".into()),
        OnnxGraphField::Floats(Vec::new()),
        OnnxGraphField::Floats(scales.iter().map(|s| s.to_bits()).collect()),
    ]
}

fn statics(dims: &[Extent]) -> Option<Vec<u64>> {
    dims.iter()
        .map(|d| if let Extent::S(d) = d { Some(*d) } else { None })
        .collect()
}

/// One random node on `current`; `None` when the drawn operation does not fit.
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
fn grow(rng: &mut Rng, spec: &mut Spec, current: Ref) -> Option<Ref> {
    let (dtype, dims) = spec.dims(current);
    let float = dtype == 66;
    let rank = dims.len();
    // Contract N4d: a symbolic dimension passes only Relu, Sigmoid, Identity, Transpose and Add.
    let symbolic = dims.contains(&Extent::N);
    let choices: &[&str] = if symbolic && float {
        &["Relu", "Sigmoid", "Identity", "Add", "Transpose"]
    } else if symbolic && dtype == 100 {
        &["Identity", "Transpose"]
    } else if symbolic {
        &["Identity", "Add", "Transpose"]
    } else if float {
        &[
            "Relu",
            "Sigmoid",
            "Identity",
            "Conv",
            "Conv",
            "MaxPool",
            "Resize",
            "Add",
            "Transpose",
            "Reshape",
        ]
    } else if dtype == 100 {
        &["Identity", "Resize", "Transpose", "Reshape"]
    } else {
        &["Identity", "Resize", "Add", "Transpose", "Reshape"]
    };
    let op = *rng.pick(choices);
    let mut weights: Vec<(u32, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut extra: Vec<Ref> = Vec::new();
    let fields = match op {
        "Conv" => {
            let tail = statics(dims.get(1..)?)?;
            if rank != 4 {
                return None;
            }
            let channels = tail[0];
            let depthwise = channels > 1 && rng.chance(30);
            let (group, out_channels) = if depthwise {
                (channels, channels)
            } else {
                (1, 1 + rng.below(4))
            };
            let kh = 1 + rng.below(3) as i64;
            let kw = 1 + rng.below(3) as i64;
            let pads = [
                rng.below(kh as u64) as i64,
                rng.below(kw as u64) as i64,
                rng.below(kh as u64) as i64,
                rng.below(kw as u64) as i64,
            ];
            let strides = [1 + rng.below(2) as i64, 1 + rng.below(2) as i64];
            let w_dims = vec![out_channels, channels / group, kh as u64, kw as u64];
            let count = w_dims.iter().product::<u64>() as usize;
            weights.push((66, w_dims, rng.data(66, count, 3)));
            if rng.chance(50) {
                weights.push((
                    66,
                    vec![out_channels],
                    rng.data(66, out_channels as usize, 3),
                ));
            }
            conv_fields(group as i64, [kh, kw], pads, strides)
        }
        "MaxPool" => {
            if rank != 4 {
                return None;
            }
            let kh = 1 + rng.below(3) as i64;
            let kw = 1 + rng.below(3) as i64;
            let pads = [
                rng.below(kh as u64) as i64,
                rng.below(kw as u64) as i64,
                rng.below(kh as u64) as i64,
                rng.below(kw as u64) as i64,
            ];
            pool_fields(
                [kh, kw],
                pads,
                [1 + rng.below(2) as i64, 1 + rng.below(2) as i64],
            )
        }
        "Resize" => {
            let mut scales = vec![1.0_f32; rank];
            for (axis, dim) in dims.iter().enumerate() {
                if matches!(dim, Extent::S(_)) && rng.chance(50) {
                    scales[axis] = *rng.pick(&[2.0, 0.5, 1.5, 0.7, 3.0, 1.0]);
                }
            }
            resize_fields(&scales)
        }
        "Add" => {
            let same: Vec<Ref> = (0..spec.nodes.len())
                .map(Ref::Node)
                .chain((0..spec.inputs.len()).map(Ref::Input))
                .filter(|v| *v != current && spec.dims(*v) == (dtype, dims.clone()))
                .collect();
            if !same.is_empty() && rng.chance(40) {
                extra.push(*rng.pick(&same));
            } else {
                let w_dims: Vec<u64> = match rng.below(3) {
                    0 => vec![1],
                    1 if rank == 4 => vec![statics(&dims[1..2])?[0], 1, 1],
                    _ => statics(dims.get(1..)?)?,
                };
                let count = w_dims.iter().product::<u64>() as usize;
                let data = rng.data(dtype, count, 3);
                weights.push((dtype, w_dims, data));
            }
            Vec::new()
        }
        "Transpose" => {
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            for i in (1..perm.len()).rev() {
                let j = rng.index(i + 1);
                perm.swap(i, j);
            }
            vec![OnnxGraphField::Ints(perm)]
        }
        "Reshape" => {
            let shape: Vec<i64> = match rng.below(3) {
                0 => vec![0, -1],
                1 => vec![0, -1, 1, 1],
                _ if statics(&dims).is_some() => vec![-1],
                _ => vec![0, -1, 1],
            };
            vec![OnnxGraphField::Ints(shape)]
        }
        _ => Vec::new(),
    };
    let first_weight = spec.weights.len();
    let mut operands = vec![current];
    operands.extend(extra);
    operands.extend((0..weights.len()).map(|k| Ref::Weight(first_weight + k)));
    let mut operand_dims: Vec<Vec<Extent>> = operands
        .iter()
        .filter(|v| !matches!(v, Ref::Weight(_)))
        .map(|v| spec.dims(*v).1)
        .collect();
    operand_dims.extend(
        weights
            .iter()
            .map(|(_, d, _)| d.iter().map(|d| Extent::S(*d)).collect()),
    );
    let result = infer_dims(op, &fields, &operand_dims)?;
    if result.iter().any(|d| matches!(d, Extent::S(e) if *e > 64)) {
        return None;
    }
    spec.weights.extend(weights);
    spec.nodes.push(SpecNode {
        op,
        fields,
        operands,
        dtype,
        dims: result,
    });
    Some(Ref::Node(spec.nodes.len() - 1))
}

fn random_graph(rng: &mut Rng) -> Spec {
    let dtype = if rng.chance(70) {
        66
    } else {
        *rng.pick(&[80, 98, 100])
    };
    let batch = if rng.chance(35) {
        Extent::N
    } else {
        Extent::S(1 + rng.below(2))
    };
    let dims = vec![
        batch,
        Extent::S(1 + rng.below(4)),
        Extent::S(1 + rng.below(16)),
        Extent::S(1 + rng.below(16)),
    ];
    let mut spec = Spec {
        inputs: vec![(dtype, dims)],
        ..Spec::default()
    };
    let mut current = Ref::Input(0);
    let steps = 1 + rng.below(5);
    for _ in 0..steps * 3 {
        if spec.nodes.len() as u64 >= steps {
            break;
        }
        if let Some(next) = grow(rng, &mut spec, current) {
            current = next;
        }
    }
    if spec.nodes.is_empty() {
        let (dtype, dims) = spec.dims(current);
        spec.nodes.push(SpecNode {
            op: "Identity",
            fields: Vec::new(),
            operands: vec![current],
            dtype,
            dims,
        });
        current = Ref::Node(0);
    }
    spec.outputs.push(current);
    if rng.chance(30) {
        // A second port: the input (an input copy), an earlier result, or the same result again
        // (an output copy).
        let candidates: Vec<Ref> = std::iter::once(Ref::Input(0))
            .chain((0..spec.nodes.len()).map(Ref::Node))
            .collect();
        spec.outputs.push(*rng.pick(&candidates));
    }
    spec
}

/// A request for `head` with the symbolic batch at `batch`.
fn request_for(rng: &mut Rng, head: &OnnxGraphHead, batch: u64, special: u64) -> Request {
    head.inputs
        .iter()
        .map(|row| {
            let dims: Vec<u64> = (0..row.rank as usize)
                .map(|axis| {
                    if row.symbol[axis] == 0 {
                        row.max[axis]
                    } else {
                        batch
                    }
                })
                .collect();
            let count = dims.iter().product::<u64>() as usize;
            (row.dtype, dims.clone(), rng.data(row.dtype, count, special))
        })
        .collect()
}

/// The output capacities at the port maxima.
fn capacities(head: &OnnxGraphHead) -> Vec<usize> {
    head.outputs
        .iter()
        .map(|(row, _)| {
            row.max[..row.rank as usize].iter().product::<u64>() as usize * width(row.dtype)
        })
        .collect()
}

fn same_as_reference(
    what: &str,
    answered: &[(u32, Vec<u64>, Vec<u8>)],
    expected: &[ReferenceTensor],
) {
    assert_eq!(answered.len(), expected.len(), "{what}: output count");
    for (port, ((dtype, dims, bytes), reference)) in answered.iter().zip(expected).enumerate() {
        assert_eq!(*dtype, reference.dtype, "{what}: port {port} dtype");
        assert_eq!(*dims, reference.dims, "{what}: port {port} dims");
        assert_eq!(
            canonical(*dtype, bytes),
            canonical(reference.dtype, &reference.bytes),
            "{what}: port {port} bytes"
        );
    }
}

fn f9(plugin: &mut Plugin, rng: &mut Rng, count: u64) {
    let profile = profile();
    for iteration in 0..count {
        let spec = random_graph(rng);
        let (bytes, head) = encode(&spec, &profile);
        let what = format!("F9 #{iteration} head {}", hex(&bytes));
        let decoded = decode(&bytes).unwrap_or_else(|| panic!("{what}: does not parse"));
        assert_eq!(decoded, head, "{what}: re-decodes to itself");
        if let Err(refusal) = admit(1, &head, &CPU_GRAPH_REALIZATIONS, 1) {
            panic!(
                "{what}: admission refused {refusal:?}; graph {:?} {:?}",
                spec.inputs,
                spec.nodes
                    .iter()
                    .map(|n| (n.op, &n.fields, &n.operands, &n.dims))
                    .collect::<Vec<_>>()
            );
        }
        let weights: Vec<Vec<u8>> = spec.weights.iter().map(|(_, _, d)| d.clone()).collect();
        let batch = 1 + rng.below(BATCH_MAX);
        let request = request_for(rng, &head, batch, 4);
        bounded(&what, |held| {
            held.0 += bytes.len() + weights.iter().map(Vec::len).sum::<usize>();
            held.0 += request.iter().map(|(_, _, b)| b.len()).sum::<usize>();
            let caps = capacities(&head);
            held.0 += caps.iter().sum::<usize>();
            let loaded = plugin
                .load(&bytes, &head, &weights, 1, 1)
                .unwrap_or_else(|r| panic!("{what}: refused {r:?}"));
            held.0 += usize::try_from(loaded.arena).unwrap_or(usize::MAX / 16);
            let answered = run_one(plugin, &loaded, &head, &request, &caps)
                .unwrap_or_else(|r| panic!("{what}: run refused {r:?}"));
            plugin.release(&loaded);
            let expected = reference(&head, &weights, &request)
                .unwrap_or_else(|| panic!("{what}: the reference refused"));
            held.0 += expected.iter().map(|t| t.bytes.len()).sum::<usize>();
            same_as_reference(&what, &answered, &expected);
        });
    }
}

// ---- F8: schema mutations of the case heads ------------------------------------------------------

struct Seed {
    head: OnnxGraphHead,
    weights: Vec<Vec<u8>>,
}

fn case_seeds() -> Vec<Seed> {
    let text = String::from_utf8(fixture("s3-goldens.txt")).expect("utf-8");
    text.lines()
        .filter(|l| l.starts_with("case "))
        .map(|l| {
            let name = l.split_whitespace().nth(1).expect("name");
            let head = decode(&fixture(&format!("cases/{name}.head"))).expect("a case head");
            let weights = (0..head.weight_count)
                .map(|k| fixture(&format!("cases/{name}.w{k}")))
                .collect();
            Seed { head, weights }
        })
        .collect()
}

fn random_field(rng: &mut Rng) -> OnnxGraphField {
    let small = |rng: &mut Rng| rng.below(7) as i64 - 2;
    match rng.below(5) {
        0 => OnnxGraphField::Int(small(rng)),
        1 => OnnxGraphField::Float(rng.value_f32(20).to_bits()),
        2 => OnnxGraphField::Spelling(
            (*rng.pick(&[
                "NOTSET",
                "SAME_UPPER",
                "VALID",
                "nearest",
                "linear",
                "asymmetric",
                "half_pixel",
                "floor",
                "ceil",
                "",
            ]))
            .to_owned(),
        ),
        3 => OnnxGraphField::Ints((0..rng.below(6)).map(|_| small(rng)).collect()),
        _ => OnnxGraphField::Floats(
            (0..rng.below(6))
                .map(|_| *rng.pick(&[0.5_f32, 1.0, 2.0, 1.5, 0.0, -1.0]))
                .map(f32::to_bits)
                .collect(),
        ),
    }
}

/// An attribute admission depends on, set to an extreme (hostile-inputs.md §4, review §4).
#[allow(clippy::cast_possible_wrap)]
fn extreme(rng: &mut Rng, field: &mut OnnxGraphField) {
    match field {
        OnnxGraphField::Ints(values) => match rng.below(5) {
            0 if !values.is_empty() => {
                let at = rng.index(values.len());
                values[at] = (1_i64 << 62) - rng.below(4) as i64;
            }
            1 if !values.is_empty() => {
                let at = rng.index(values.len());
                values[at] = *rng.pick(&[-1, -2, 0, i64::MIN, i64::MAX]);
            }
            2 => values.push(rng.below(3) as i64),
            3 => {
                values.pop();
            }
            _ => values.extend([0, 0]),
        },
        OnnxGraphField::Floats(values) => match rng.below(4) {
            0 if !values.is_empty() => {
                let at = rng.index(values.len());
                values[at] = rng
                    .pick(&[1e-30_f32, 3e38, f32::NAN, f32::INFINITY, 0.0])
                    .to_bits();
            }
            1 => values.push(1.0_f32.to_bits()),
            2 => {
                values.pop();
            }
            _ => *values = vec![0.0_f32.to_bits(); 1 + rng.index(5)],
        },
        OnnxGraphField::Int(value) => *value = *rng.pick(&[i64::MAX, -1, 1 << 62, 0, 1000]),
        OnnxGraphField::Float(bits) => *bits = rng.next() as u32,
        OnnxGraphField::Spelling(text) => *text = "SAME_LOWER".to_owned(),
    }
}

/// Re-derives result dims, output rows, the signature and the manifest of an edited head, and
/// resizes weights whose dims changed (with fresh data).
fn rebuild(rng: &mut Rng, head: &mut OnnxGraphHead, weights: &mut [Vec<u8>]) {
    let static_of = |value: &OnnxGraphValue| -> Option<Vec<u64>> {
        value
            .dimensions
            .iter()
            .map(|d| {
                if let OnnxGraphDimension::Static(d) = d {
                    Some(*d)
                } else {
                    None
                }
            })
            .collect()
    };
    for n in 0..head.nodes.len() {
        let node = head.nodes[n].clone();
        let Some(name) = head
            .operations
            .get(node.operation as usize)
            .map(|o| o.name.clone())
        else {
            continue;
        };
        let fields = head
            .records
            .get(node.record as usize)
            .map(|r| r.fields.clone())
            .unwrap_or_default();
        let operands: Option<Vec<Vec<u64>>> = node
            .operands
            .iter()
            .map(|v| head.values.get(*v as usize).and_then(static_of))
            .collect();
        if let (Some(operands), Some(result)) = (operands, node.results.first())
            && let Some(dims) = infer(&name, &fields, &operands)
            && let Some(value) = head.values.get_mut(*result as usize)
        {
            value.dimensions = dims.into_iter().map(OnnxGraphDimension::Static).collect();
        }
    }
    for (row, value) in &mut head.outputs {
        if let Some(dims) = head.values.get(*value as usize).and_then(static_of)
            && dims.len() <= 8
        {
            row.rank = dims.len() as u32;
            row.min = [0; 8];
            row.max = [0; 8];
            row.min[..dims.len()].copy_from_slice(&dims);
            row.max[..dims.len()].copy_from_slice(&dims);
        }
    }
    let ic = head.input_count as usize;
    let mut described = Vec::new();
    for (k, weight) in weights
        .iter_mut()
        .enumerate()
        .take(head.weight_count as usize)
    {
        let value = &head.values[ic + k];
        let dims = static_of(value).unwrap_or_default();
        let count = dims
            .iter()
            .try_fold(1_u64, |a, d| a.checked_mul(*d))
            .unwrap_or(0);
        let length = count.saturating_mul(width(value.dtype) as u64);
        if weight.len() as u64 != length && length <= 1 << 22 {
            *weight = rng.data(value.dtype, count as usize, 3);
        }
        described.push((value.dtype, dims, weight.clone()));
    }
    let rows: Vec<OnnxGraphPortRow> = head.outputs.iter().map(|(r, _)| *r).collect();
    head.signature = onnx_graph_signature(&head.inputs, &rows).expect("signature");
    head.manifest = manifest_of(&profile(), head.source_sha256, &head.signature, &described);
}

fn mutate(rng: &mut Rng, seed: &Seed) -> (OnnxGraphHead, Vec<Vec<u8>>) {
    let mut head = seed.head.clone();
    let mut weights = seed.weights.clone();
    let has_fields = head.records.iter().any(|r| !r.fields.is_empty());
    if rng.chance(50) && has_fields {
        let records: Vec<usize> = (0..head.records.len())
            .filter(|r| !head.records[*r].fields.is_empty())
            .collect();
        let record = *rng.pick(&records);
        let at = rng.index(head.records[record].fields.len());
        extreme(rng, &mut head.records[record].fields[at]);
    } else {
        match rng.below(4) {
            0 if has_fields => {
                let records: Vec<usize> = (0..head.records.len())
                    .filter(|r| !head.records[*r].fields.is_empty())
                    .collect();
                let record = *rng.pick(&records);
                let at = rng.index(head.records[record].fields.len());
                head.records[record].fields[at] = random_field(rng);
            }
            1 => {
                let value = rng.index(head.values.len());
                let dims = &mut head.values[value].dimensions;
                if !dims.is_empty() {
                    let axis = rng.index(dims.len());
                    let extent = rng.below(20);
                    dims[axis] = OnnxGraphDimension::Static(extent);
                    if value < head.input_count as usize {
                        head.inputs[value].min[axis] = extent;
                        head.inputs[value].max[axis] = extent;
                    }
                }
            }
            2 => {
                let n = rng.index(head.nodes.len());
                let result = head.nodes[n].results[0];
                let operands = &mut head.nodes[n].operands;
                if !operands.is_empty() {
                    let at = rng.index(operands.len());
                    operands[at] = rng.below(u64::from(result)) as u32;
                }
            }
            _ => {
                let originals: Vec<(&str, u32, [u8; 32])> = ONNX_SCHEMA_DIGESTS
                    .iter()
                    .filter(|entry| entry.3 == 1)
                    .map(|&(name, version, schema, _)| (name, version, schema))
                    .collect();
                let (name, version, schema) = *rng.pick(&originals);
                let at = rng.index(head.operations.len());
                head.operations[at] = OnnxGraphOperation {
                    namespace: "onnx".to_owned(),
                    name: name.to_owned(),
                    version,
                    schema,
                };
            }
        }
    }
    rebuild(rng, &mut head, &mut weights);
    (head, weights)
}

fn f8(plugin: &mut Plugin, rng: &mut Rng, count: u64) -> (u64, u64) {
    let seeds = case_seeds();
    assert_eq!(seeds.len(), 52);
    let (mut admitted, mut ran) = (0, 0);
    for iteration in 0..count {
        let seed = rng.pick(&seeds);
        let (head, weights) = mutate(rng, seed);
        let bytes = head.encode();
        let what = format!("F8 #{iteration} head {}", hex(&bytes));
        bounded(&what, |held| {
            held.0 += bytes.len() + weights.iter().map(Vec::len).sum::<usize>();
            // A refusal of the parser is a typed refusal too; only parsed heads reach admission.
            let Some(decoded) = decode(&bytes) else {
                return;
            };
            let Ok(program) = admit(1, &decoded, &CPU_GRAPH_REALIZATIONS, 1) else {
                return;
            };
            drop(program);
            admitted += 1;
            let loaded = match plugin.load(&bytes, &decoded, &weights, 1, 1) {
                Ok(loaded) => loaded,
                Err(refusal) => {
                    assert_ne!(refusal.status(), Status::PANIC, "{what}");
                    return;
                }
            };
            held.0 += usize::try_from(loaded.arena).unwrap_or(usize::MAX / 16);
            let request = request_for(rng, &decoded, 1, 4);
            held.0 += request.iter().map(|(_, _, b)| b.len()).sum::<usize>();
            let caps = capacities(&decoded);
            held.0 += caps.iter().sum::<usize>();
            let answered = run_one(plugin, &loaded, &decoded, &request, &caps);
            plugin.release(&loaded);
            let answered = match answered {
                Ok(answered) => answered,
                Err(refusal) => {
                    assert_ne!(refusal.status(), Status::PANIC, "{what}");
                    return;
                }
            };
            ran += 1;
            for (port, ((row, _), (_, dims, bytes))) in
                decoded.outputs.iter().zip(&answered).enumerate()
            {
                let elements: u64 = dims.iter().product();
                assert_eq!(
                    bytes.len() as u64,
                    elements * width(row.dtype) as u64,
                    "{what}: port {port} wrote exactly its dims"
                );
            }
            if let Some(expected) = reference(&decoded, &weights, &request) {
                held.0 += expected.iter().map(|t| t.bytes.len()).sum::<usize>();
                same_as_reference(&what, &answered, &expected);
            }
        });
    }
    (admitted, ran)
}

// ---- F10: run bounds -------------------------------------------------------------------------------

/// A request's tensors and, per output, its capacity, drawn inside or outside the bounds.
struct Drawn {
    request: Request,
    capacities: Vec<usize>,
    inside: bool,
}

fn draw(rng: &mut Rng, head: &OnnxGraphHead) -> Drawn {
    let mut inside = true;
    let batch = 1 + rng.below(4);
    let mut request = Vec::new();
    for row in &head.inputs {
        let dims: Vec<u64> = (0..row.rank as usize)
            .map(|axis| {
                if row.min[axis] == row.max[axis] {
                    row.max[axis]
                } else if rng.chance(15) {
                    let value = *rng.pick(&[0, row.max[axis] + 1, row.max[axis] + 2, 23]);
                    inside &= value >= row.min[axis] && value <= row.max[axis];
                    value
                } else {
                    batch.clamp(row.min[axis], row.max[axis])
                }
            })
            .collect();
        let count = dims.iter().product::<u64>() as usize;
        let mut bytes = rng.data(row.dtype, count, 4);
        if rng.chance(8) {
            inside = false;
            if bytes.is_empty() || rng.chance(50) {
                bytes.extend_from_slice(&[0; 4]);
            } else {
                bytes.truncate(bytes.len() - 1);
            }
        }
        request.push((row.dtype, dims, bytes));
    }
    // Symbols must agree across ports: a request whose ports disagree is outside.
    let mut bound: Vec<(u32, u64)> = Vec::new();
    for (row, (_, dims, _)) in head.inputs.iter().zip(&request) {
        for (symbol, dim) in row.symbol.iter().zip(dims) {
            if *symbol != 0 {
                match bound.iter().find(|(s, _)| s == symbol) {
                    Some((_, v)) if v != dim => inside = false,
                    Some(_) => {}
                    None => bound.push((*symbol, *dim)),
                }
            }
        }
    }
    let capacities = head
        .outputs
        .iter()
        .map(|(row, _)| {
            let need: u64 = (0..row.rank as usize)
                .map(|axis| {
                    if row.symbol[axis] == 0 {
                        row.max[axis]
                    } else {
                        bound
                            .iter()
                            .find(|(s, _)| *s == row.symbol[axis])
                            .map_or(row.max[axis], |(_, v)| *v)
                    }
                })
                .product();
            let need = need as usize * width(row.dtype);
            match rng.below(10) {
                0 if need > 0 => {
                    inside = false;
                    need - 1 - rng.index(need.min(4))
                }
                1 => need + 1 + rng.index(64),
                _ => need,
            }
        })
        .collect();
    Drawn {
        request,
        capacities,
        inside,
    }
}

const SENTINEL: u8 = 0xA5;

/// Runs `drawn` (one or more requests) at `slot`, through the host or straight at the plugin;
/// answers the status and the output buffers.
fn run_drawn(
    plugin: &mut Plugin,
    loaded: &Loaded,
    head: &OnnxGraphHead,
    drawn: &[Drawn],
    slot: u32,
    direct: bool,
) -> (Status, Vec<Answer>, Vec<Vec<Aligned>>) {
    let inputs: Vec<Vec<Aligned>> = drawn
        .iter()
        .map(|d| d.request.iter().map(|(_, _, b)| Aligned::of(b)).collect())
        .collect();
    let mut outputs: Vec<Vec<Aligned>> = drawn
        .iter()
        .map(|d| {
            d.capacities
                .iter()
                .map(|c| Aligned::filled(*c, SENTINEL))
                .collect()
        })
        .collect();
    let seat = plugin.seat(loaded, slot);
    let mut answers = Vec::new();
    let status = if direct {
        let tensors: Vec<Vec<GraphTensorRepr>> = drawn
            .iter()
            .zip(&inputs)
            .map(|(d, storage)| {
                d.request
                    .iter()
                    .zip(storage)
                    .enumerate()
                    .map(|(port, ((dtype, dims, _), bytes))| GraphTensorRepr {
                        struct_size: std::mem::size_of::<GraphTensorRepr>(),
                        port: port as u32,
                        dtype: *dtype,
                        rank: dims.len() as u32,
                        reserved: 0,
                        shape: shape_of(dims),
                        bytes: SliceRepr {
                            ptr: bytes.bytes().as_ptr(),
                            len: bytes.len,
                        },
                    })
                    .collect()
            })
            .collect();
        let mut descriptors: Vec<Vec<GraphOutputRepr>> = outputs
            .iter_mut()
            .map(|ports| {
                ports
                    .iter_mut()
                    .zip(&head.outputs)
                    .enumerate()
                    .map(|(port, (bytes, (row, _)))| GraphOutputRepr {
                        struct_size: std::mem::size_of::<GraphOutputRepr>(),
                        port: port as u32,
                        dtype: row.dtype,
                        rank: 0,
                        reserved: 0,
                        shape: [0; 8],
                        bytes: MutSliceRepr {
                            ptr: bytes.bytes_mut().as_mut_ptr(),
                            len: bytes.len,
                        },
                        written: 0,
                    })
                    .collect()
            })
            .collect();
        let requests: Vec<GraphRequestRepr> = tensors
            .iter()
            .zip(descriptors.iter_mut())
            .map(|(t, o)| GraphRequestRepr {
                struct_size: std::mem::size_of::<GraphRequestRepr>(),
                inputs: SliceRepr {
                    ptr: t.as_ptr(),
                    len: t.len(),
                },
                outputs: MutSliceRepr {
                    ptr: o.as_mut_ptr(),
                    len: o.len(),
                },
            })
            .collect();
        let tables = tenta_backend_cpu::plugin::tables();
        let api = tables
            .tensor_graph
            .as_ref()
            .expect("valid")
            .expect("group 21");
        let mut count = 0_u64;
        let status = (api.run_graph.expect("present"))(
            &raw const seat,
            SliceRepr {
                ptr: requests.as_ptr(),
                len: requests.len(),
            },
            &raw mut count,
        );
        if status == Status::OK {
            for ports in &descriptors {
                answers.push(
                    ports
                        .iter()
                        .map(|o| {
                            // SAFETY: the plugin wrote `written` bytes into this buffer, which
                            // lives in `outputs` for this whole function.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(o.bytes.ptr, o.written as usize)
                            };
                            (o.dtype, o.shape[..o.rank as usize].to_vec(), bytes.to_vec())
                        })
                        .collect(),
                );
            }
        }
        status
    } else {
        let tensors: Vec<Vec<GraphTensor<'_>>> = drawn
            .iter()
            .zip(&inputs)
            .map(|(d, storage)| {
                d.request
                    .iter()
                    .zip(storage)
                    .enumerate()
                    .map(|(port, ((dtype, dims, _), bytes))| GraphTensor {
                        port: port as u32,
                        dtype: *dtype,
                        rank: dims.len() as u32,
                        shape: shape_of(dims),
                        bytes: bytes.bytes(),
                    })
                    .collect()
            })
            .collect();
        let mut ports: Vec<Vec<GraphOutput<'_>>> = outputs
            .iter_mut()
            .map(|ports| {
                ports
                    .iter_mut()
                    .zip(&head.outputs)
                    .enumerate()
                    .map(|(port, (bytes, (row, _)))| GraphOutput {
                        port: port as u32,
                        dtype: row.dtype,
                        bytes: bytes.bytes_mut(),
                        rank: 0,
                        shape: [0; 8],
                        written: 0,
                    })
                    .collect()
            })
            .collect();
        let mut requests: Vec<GraphRequest<'_, '_>> = tensors
            .iter()
            .zip(ports.iter_mut())
            .map(|(t, o)| GraphRequest {
                inputs: t,
                outputs: o,
            })
            .collect();
        let status = match plugin.adapter.run_graph(&seat, &mut requests) {
            Ok(_) => Status::OK,
            Err(refusal) => refusal.status(),
        };
        drop(requests);
        if status == Status::OK {
            for request in &ports {
                answers.push(
                    request
                        .iter()
                        .map(|o| {
                            (
                                o.dtype,
                                o.shape[..o.rank as usize].to_vec(),
                                o.bytes[..o.written as usize].to_vec(),
                            )
                        })
                        .collect(),
                );
            }
        }
        status
    };
    (status, answers, outputs)
}

fn f10(plugin: &mut Plugin, rng: &mut Rng, count: u64) -> (u64, u64) {
    let conformance_bytes = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/device/src/plugin/conformance/onnx-graph-conformance.head"),
    )
    .expect("the conformance head");
    let conformance_weight = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/device/src/plugin/conformance/onnx-graph-conformance.w0"),
    )
    .expect("its weight");
    let h29 = fixture("hostile/h29_relu_symbolic_batch_admitted.head");
    let heads = [
        (conformance_bytes, vec![conformance_weight]),
        (h29, Vec::new()),
    ];
    let (seats, max_requests) = (2_u32, 2_u32);
    let (mut inside_runs, mut outside_runs) = (0, 0);
    for (bytes, weights) in &heads {
        let head = decode(bytes).expect("parses");
        let loaded = plugin
            .load(bytes, &head, weights, seats, max_requests)
            .expect("loads");
        for iteration in 0..count {
            let what = format!("F10 {} #{iteration}", hex(&bytes[..8]));
            let requests = rng.below(u64::from(max_requests) + 2) as usize;
            let drawn: Vec<Drawn> = (0..requests).map(|_| draw(rng, &head)).collect();
            let slot = rng.below(u64::from(seats) + 1) as u32;
            let direct = rng.chance(50);
            let inside = requests >= 1
                && requests <= max_requests as usize
                && slot < seats
                && drawn.iter().all(|d| d.inside);
            bounded(&what, |held| {
                held.0 += bytes.len() + weights.iter().map(Vec::len).sum::<usize>();
                held.0 += usize::try_from(loaded.arena).unwrap_or(0);
                for d in &drawn {
                    held.0 += d.request.iter().map(|(_, _, b)| b.len() + 8).sum::<usize>();
                    held.0 += 2 * d.capacities.iter().map(|c| c + 8).sum::<usize>();
                }
                let (status, answers, buffers) =
                    run_drawn(plugin, &loaded, &head, &drawn, slot, direct);
                assert_ne!(status, Status::PANIC, "{what}");
                if inside {
                    assert_eq!(
                        status,
                        Status::OK,
                        "{what}: inside the bounds (direct {direct})"
                    );
                    for (d, answered) in drawn.iter().zip(&answers) {
                        let expected = reference(&head, weights, &d.request)
                            .unwrap_or_else(|| panic!("{what}: the reference refused"));
                        same_as_reference(&what, answered, &expected);
                    }
                } else {
                    assert_ne!(
                        status,
                        Status::OK,
                        "{what}: outside the bounds (direct {direct})"
                    );
                    for (r, ports) in buffers.iter().enumerate() {
                        for (port, buffer) in ports.iter().enumerate() {
                            assert!(
                                buffer.bytes().iter().all(|b| *b == SENTINEL),
                                "{what}: request {r} port {port} written after a refusal"
                            );
                        }
                    }
                }
            });
            if inside {
                inside_runs += 1;
            } else {
                outside_runs += 1;
            }
        }
        plugin.release(&loaded);
    }
    (inside_runs, outside_runs)
}

// ---- C8: the hostile heads under the bounds ------------------------------------------------------

fn c8(plugin: &mut Plugin) {
    let text = String::from_utf8(fixture("s3-goldens.txt")).expect("utf-8");
    let mut count = 0;
    for line in text.lines().filter(|l| l.starts_with("hostile ")) {
        let name = line.split_whitespace().nth(1).expect("name");
        let outcome = line.split(" outcome ").nth(1).expect("outcome");
        let bytes = fixture(&format!("hostile/{name}.head"));
        let head = decode(&bytes).expect("a hostile head parses");
        bounded(name, |held| {
            held.0 += bytes.len();
            match plugin.load(&bytes, &head, &[], 1, 1) {
                Ok(loaded) => {
                    assert!(
                        outcome.starts_with("Ok"),
                        "{name}: loaded, golden {outcome}"
                    );
                    held.0 += usize::try_from(loaded.arena).unwrap_or(0);
                    let mut rng = Rng::new(29);
                    let request = request_for(&mut rng, &head, BATCH_MAX, 0);
                    let caps = capacities(&head);
                    held.0 += request.iter().map(|(_, _, b)| b.len()).sum::<usize>();
                    held.0 += caps.iter().sum::<usize>();
                    let answered = run_one(plugin, &loaded, &head, &request, &caps)
                        .unwrap_or_else(|r| panic!("{name}: run refused {r:?}"));
                    plugin.release(&loaded);
                    let expected = reference(&head, &[], &request).expect("the reference runs");
                    held.0 += expected.iter().map(|t| t.bytes.len()).sum::<usize>();
                    same_as_reference(name, &answered, &expected);
                }
                Err(refusal) => {
                    let status = outcome.split_whitespace().next().expect("status");
                    let expected = if status == "INVALID" {
                        Status::INVALID
                    } else {
                        Status::UNSUPPORTED
                    };
                    assert_eq!(refusal.status(), expected, "{name}: {refusal:?}");
                }
            }
        });
        count += 1;
    }
    assert_eq!(count, 47);
}

// ---- the tests -------------------------------------------------------------------------------------

/// The pinned seeds (hostile-inputs.md §4: each target pins its seed).
const F8_SEED: u64 = 0x5338_0008;
const F9_SEED: u64 = 0x5338_0009;
const F10_SEED: u64 = 0x5338_0010;
/// Inputs per target in the default gate.
const GATE_INPUTS: u64 = 256;

fn run_targets(count: u64) {
    let _lock = host::plugin_lock();
    let mut plugin = Plugin::open();
    let (admitted, ran) = f8(&mut plugin, &mut Rng::new(seed(F8_SEED)), count);
    eprintln!("F8: {count} mutants, {admitted} admitted, {ran} ran");
    f9(&mut plugin, &mut Rng::new(seed(F9_SEED)), count);
    eprintln!("F9: {count} graphs equal to the reference");
    let (inside, outside) = f10(&mut plugin, &mut Rng::new(seed(F10_SEED)), count);
    eprintln!("F10: {inside} runs inside the bounds, {outside} outside");
}

#[test]
fn f8_f9_f10_fixed_iterations() {
    run_targets(GATE_INPUTS);
}

#[test]
fn c8_every_hostile_head_stays_inside_the_allocation_and_time_bound() {
    let _lock = host::plugin_lock();
    let mut plugin = Plugin::open();
    c8(&mut plugin);
}

/// **CG2 (TF-P02-092): F9 and F10 with every node cut into cells, at 1, 2, 3 and 8 participants.**
/// The graphs are small (extents of at most 16), so cutting every node gives cells of one row,
/// empty bands, plane blocks shorter than the rest and more cells than rows; every answer must still
/// equal the reference bit for bit, at the level this process runs (`--cpu-simd-level`).
#[test]
fn f9_f10_with_every_node_cut_at_one_two_three_and_eight_participants() {
    use tenta_backend_cpu::graph::controls;
    use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
    let _lock = host::plugin_lock();
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            controls::use_pool(None);
            controls::limit_participants(None);
            controls::cut_from(None);
        }
    }
    let _restore = Restore;
    let pool: &'static tenta_cpu_simd::WorkerPool =
        Box::leak(Box::new(tenta_cpu_simd::WorkerPool::new(PoolConfig {
            workers: Some(7),
            // One domain: on a two-CCD machine a lease takes helpers from one domain only.
            topology: Some(tenta_cpu_simd::topology::CpuTopology::unknown()),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::default()
        })));
    controls::use_pool(Some(pool));
    controls::cut_from(Some(0));
    let mut plugin = Plugin::open();
    for participants in [1, 2, 3, 8] {
        controls::limit_participants(Some(participants));
        f9(&mut plugin, &mut Rng::new(seed(F9_SEED)), GATE_INPUTS / 4);
        let (inside, _) = f10(&mut plugin, &mut Rng::new(seed(F10_SEED)), GATE_INPUTS / 4);
        assert!(inside > 0, "{participants}: some runs inside the bounds");
        assert_eq!(
            tenta_backend_cpu::graph::last_run_participants(),
            participants,
            "the lease granted what was asked"
        );
    }
}

/// The long run: `TENTA_FUZZ_ITERATIONS` inputs per target from `TENTA_FUZZ_SEED`.
#[test]
#[ignore = "long run; set TENTA_FUZZ_ITERATIONS and TENTA_FUZZ_SEED"]
fn long_run() {
    run_targets(iterations(100_000));
}
