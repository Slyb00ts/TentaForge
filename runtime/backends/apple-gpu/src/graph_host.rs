// =============================================================================
// File: graph_host.rs
// Description: The host side of the tensor-graph group on Metal (ADR-0045, groups 13 and 21): what a graph load is, the errors its words answer, the profile this backend runs, and the second-line check of a request.
// Example: let version = graph_host::profile_version(&profile).ok_or(MetalGraphError::Unsupported("profile"))?;
// =============================================================================

//! **The contract is the CPU backend's** (`backends/cpu/src/graph.rs`, section 6): the order of a
//! load, the verified weight writes, `UNSUPPORTED` only at load, `INVALID` or `BUSY` at a run. What
//! is Metal's is where the bytes live (one shared-storage span for the weights, one buffer for each
//! seat's arena, charged to the device's graph account) and who computes the nodes
//! (`crate::graph_engine`, behind the platform seam). The words are in
//! `crate::executor::graph_words`.

use crate::platform::PlatformBuffer;
use crate::refusal::AppleRefusal;
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::repr::{
    ContentHashRepr, GraphOutputRepr, GraphPortRepr, GraphTensorRepr,
    ModelArtifactLoadCapabilityRepr, ProfileRefRepr, SecurityEnvelope,
};
use tenta_execution_artifact::{
    ExecutionManifest, LeafLedger, LeafRefusal, OnnxGraphHead, ProfileDescriptor,
    onnx_graph_body_hash, onnx_graph_dtype_width,
};
use tenta_schedule::graph::{
    CopyPlacement, FusedProgram, FusedStep, GraphOp, GraphProgram, GraphRefusal, GroupMember,
    GroupRole, GroupSource, GroupStep, NodeStep, PadFold, PadFolding, PlacedCopy, PlacedStep,
    ValueLocation, concat_part_run, fold_pads, group_steps, place_copies, slice_run,
};

/// **Whether a graph load could never be held** (the ADR-0047 amendment of 2026-12-01): its demand
/// past the device's whole working set, which no wait frees, so it is `UNSUPPORTED`; a demand only
/// past what the device has free now is the ledger's ordinary `BUSY`.
pub(crate) const fn never_held(demand: u64, working_set: u64) -> bool {
    demand > working_set
}

/// Weight encodings advertised: fixed code 0 (`f32`) and the registry codes 80 (`int32`), 98
/// (`int64`) and 100 (`uint8`). Bit `b` of word `w` is code `64 + 64 w + b`.
const GRAPH_REGISTRY_ENCODINGS: [u64; 8] = [
    (1 << (80 - 64)) | (1 << (98 - 64)) | (1 << (100 - 64)),
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// Why a graph call is refused, and the status it crosses as. The reasons name the refusal for a
/// debugger and the tests; the host sees only the status.
#[derive(Debug)]
#[allow(dead_code, reason = "the reasons are read through Debug")]
pub(crate) enum MetalGraphError {
    /// A malformed call or artifact.
    Invalid(&'static str),
    /// Something this backend does not do: only ever at load.
    Unsupported(&'static str),
    /// Ordinary and retryable: a full class, an allocation the device refused.
    Busy(&'static str),
    /// A handle of another context or incarnation.
    Denied,
    /// A handle released twice.
    AlreadyReleased,
    /// The head's admission or plan refusal.
    Admission(GraphRefusal),
    /// A weights write the leaf ledger refused.
    Leaf(LeafRefusal),
    /// A refusal of the backend's own checks (phase, device, generation, a device failure).
    Backend(AppleRefusal),
}

impl From<AppleRefusal> for MetalGraphError {
    fn from(refusal: AppleRefusal) -> Self {
        Self::Backend(refusal)
    }
}

/// The versions of the `onnx-graph` profile this backend runs.
const VERSIONS: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

pub(crate) fn hash_repr(hash: &ContentHash) -> Result<ContentHashRepr, MetalGraphError> {
    ContentHashRepr::of(hash).map_err(|_| MetalGraphError::Invalid("content hash"))
}

/// The profile of `version`: `onnx-graph` with the S2 grammar and that version's schema table.
pub(crate) fn profile_of(
    version: u32,
) -> Result<(ProfileDescriptor, ProfileRefRepr), MetalGraphError> {
    let digest = tenta_device::plugin::conformance::onnx_graph_schema_table_digest(version)
        .ok_or(MetalGraphError::Unsupported("profile version"))?;
    let descriptor = ProfileDescriptor {
        name: "onnx-graph".into(),
        version,
        body_hash: onnx_graph_body_hash().map_err(|_| MetalGraphError::Invalid("body hash"))?,
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", version)
                .map_err(|_| MetalGraphError::Invalid("schema"))?,
            digest,
        ),
    };
    let repr = ProfileRefRepr::new(
        &descriptor.name,
        descriptor.version,
        hash_repr(&descriptor.body_hash)?,
        hash_repr(&descriptor.schema_ref)?,
    )
    .map_err(|_| MetalGraphError::Invalid("profile"))?;
    Ok((descriptor, repr))
}

/// The profile version `requested` names, if it names one this backend runs.
pub(crate) fn profile_version(requested: &ProfileRefRepr) -> Option<u32> {
    VERSIONS
        .into_iter()
        .find(|version| profile_of(*version).is_ok_and(|(_, own)| own == *requested))
}

/// The capability row of a graph profile.
pub(crate) fn capability_row(
    version: u32,
) -> Result<ModelArtifactLoadCapabilityRepr, MetalGraphError> {
    let (_, own) = profile_of(version)?;
    Ok(ModelArtifactLoadCapabilityRepr {
        struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
        profile: own,
        manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
        supported_encodings: 1,
        supported_schedule_classes: 1,
        max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
        supported_registry_encodings: GRAPH_REGISTRY_ENCODINGS,
        max_in_flight: 1,
        max_in_flight_per_seat: 1,
    })
}

pub(crate) fn port_repr(row: &tenta_execution_artifact::OnnxGraphPortRow) -> GraphPortRepr {
    GraphPortRepr {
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
    }
}

pub(crate) fn chunk_hash_of(repr: &ContentHashRepr) -> Result<ContentHash, MetalGraphError> {
    let name = repr
        .schema_name
        .get(..repr.schema_name_len as usize)
        .and_then(|n| std::str::from_utf8(n).ok())
        .ok_or(MetalGraphError::Invalid("chunk hash"))?;
    Ok(ContentHash::new(
        SchemaId::new(name, repr.schema_version)
            .map_err(|_| MetalGraphError::Invalid("chunk hash"))?,
        repr.digest,
    ))
}

/// Per weight value, its byte offset in the span, from the manifest tensor its binding names.
pub(crate) fn weight_offsets(
    head: &OnnxGraphHead,
    manifest: &ExecutionManifest,
) -> Result<Vec<u64>, MetalGraphError> {
    let mut offsets = vec![0_u64; usize::try_from(head.weight_count).unwrap_or(0)];
    for binding in &head.bindings {
        let weight = binding
            .value
            .checked_sub(head.input_count)
            .and_then(|w| usize::try_from(w).ok())
            .ok_or(MetalGraphError::Invalid("binding"))?;
        let tensor = usize::try_from(binding.tensor)
            .ok()
            .and_then(|t| manifest.tensors.get(t))
            .ok_or(MetalGraphError::Invalid("binding"))?;
        *offsets
            .get_mut(weight)
            .ok_or(MetalGraphError::Invalid("binding"))? = tensor.offset;
    }
    Ok(offsets)
}

/// `bytes` rounded up to a multiple of `page`.
pub(crate) const fn page_charged(bytes: u64, page: u64) -> Option<u64> {
    match bytes.checked_add(page - 1) {
        Some(v) => Some(v / page * page),
        None => None,
    }
}

/// **The tables of a load's folded ports of bytes** (`tenta_schedule::byte_input::byte_table`), each from the
/// chain's constants read out of the load's weights span `span` (a weight's bytes at its offset of
/// `weight_offsets`, `f32` of static dimensions). `None` where a constant does not lie in the span.
pub(crate) fn byte_inputs(
    program: &GraphProgram,
    ports: &[tenta_schedule::byte_input::BytePort],
    weight_offsets: &[u64],
    span: &[u8],
) -> Option<Vec<ByteInput>> {
    let constant = |value: u32| -> Option<Vec<f32>> {
        let weight = value.checked_sub(program.input_count)?;
        let at = usize::try_from(*weight_offsets.get(weight as usize)?).ok()?;
        let count = program
            .dims
            .get(value as usize)?
            .iter()
            .try_fold(1_usize, |count, dim| match dim {
                tenta_schedule::graph::Dim::Static(extent) => {
                    count.checked_mul(usize::try_from(*extent).ok()?)
                }
                _ => None,
            })?;
        let bytes = span.get(at..at.checked_add(count.checked_mul(4)?)?)?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
        )
    };
    ports
        .iter()
        .map(|port| {
            let table = tenta_schedule::byte_input::byte_table(port, constant)?;
            Some(ByteInput {
                port: usize::try_from(port.port).ok()?,
                channels: u32::try_from(port.channels).ok()?,
                table: table.iter().map(|value| value.to_bits()).collect(),
            })
        })
        .collect()
}

/// One folded port of bytes of a load (`tenta_schedule::byte_input`): the port, its channels and
/// its table's `channels * 256` values as bits, computed from the load's weights at its seal.
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code, reason = "read by the Metal engine, which this build lacks")
)]
pub(crate) struct ByteInput {
    pub(crate) port: usize,
    pub(crate) channels: u32,
    pub(crate) table: Vec<u32>,
}

/// **One turn of a graph call in flight** (ABI 67): the call's requests it ran, its first seat, its requests' input
/// lengths (what places their outputs) and its committed command buffers.
pub(crate) struct InFlightTurn {
    pub(crate) requests: std::ops::Range<usize>,
    pub(crate) first: usize,
    pub(crate) input_lengths: Vec<usize>,
    pub(crate) batch: crate::platform::PlatformInFlight,
}

/// **A graph call in flight** (ABI 67, group 47): its ticket, the seats it holds (`slot` to `slot + n`), each request's
/// symbols, and its turns (one, or one a request where they cannot run at once).
pub(crate) struct GraphTicket {
    pub(crate) ticket: u64,
    pub(crate) seats: std::ops::Range<usize>,
    pub(crate) symbols_of: Vec<GraphSymbols>,
    pub(crate) turns: Vec<InFlightTurn>,
}

/// One graph load, from `begin_graph_load` to the release of both its handles.
pub(crate) struct MetalGraphLoad {
    /// **Its calls in flight** (ABI 67), declared first so a record dropped with one waits for the device before any of
    /// the buffers below goes: the device reads the seats' arenas and kept buffers, the weights span and the tap weights
    /// until a call is collected. A release, an abort and a `run_graph` of the load are `BUSY` while one is live.
    pub(crate) tickets: Vec<GraphTicket>,
    pub(crate) device: u64,
    pub(crate) security: SecurityEnvelope,
    pub(crate) incarnation: u64,
    pub(crate) workspace: u64,
    pub(crate) model: Option<u64>,
    /// The program the load plans and runs: the admitted one with its ports of bytes folded.
    pub(crate) program: Arc<GraphProgram>,
    /// The admitted program, whose ports are the request's as it is carried (a port of bytes a byte an element).
    pub(crate) admitted: Arc<GraphProgram>,
    /// The folded ports of bytes, and their tables once the load is sealed.
    pub(crate) byte_ports: Vec<tenta_schedule::byte_input::BytePort>,
    pub(crate) byte_inputs: Arc<Vec<ByteInput>>,
    pub(crate) fused: Arc<FusedProgram>,
    /// The dispatches the load's placement took out of the list (`plan_graph_list`).
    pub(crate) elided: Arc<Vec<(usize, usize)>>,
    /// The dispatches that run as one (`plan_graph_list`).
    pub(crate) groups: Arc<StepGroups>,
    /// The Pads the load folded into their Convs (`plan_graph_list`).
    pub(crate) pads: Arc<FoldedPads>,
    pub(crate) seats: u32,
    pub(crate) max_requests: u32,
    /// **The operand terms its Convs, ConvTransposes and MatMuls multiply in** (ADR-0050 amendment of 2026-12-01): 0 each
    /// operand as it is, [`crate::precision::ONE_OPERAND_TERM`] one binary16 term; the engine of that count runs the load
    /// (`GraphEngine::new`). Set by the plan word before the first chunk, 0 where none came.
    pub(crate) operand_terms: u32,
    /// One seat's arena in bytes (the plan's, page-charged). The answered `arena_bytes_per_seat`
    /// is this and the seat's inputs and outputs buffers (`seat_buffers`).
    pub(crate) arena: u64,
    /// A seat's inputs buffer and its outputs buffer in bytes (the ports at their largest,
    /// page-charged), and the load's tap weights (the filters `tap_filters` names, page-charged):
    /// made at the seal off the load's promise.
    pub(crate) seat_buffers: [u64; 2],
    pub(crate) tap_bytes: u64,
    /// What the load answered a seat costs (`arena_bytes_per_seat`): its arena, its two buffers, its stand-in and
    /// its share of what the load holds once (the tap weights and the weights' stand-in). The seal takes this a seat.
    pub(crate) seat_bytes: u64,
    pub(crate) tap_filters: Vec<TapFilter>,
    /// The weights span. A lock because several loads of one graph file may hold the one span
    /// (ABI 39); a run holds the backend's lock, so the span's own is never contended.
    pub(crate) weights: Option<Arc<std::sync::Mutex<PlatformBuffer>>>,
    /// The manifest's span root hash: what `share_graph_weights` compares (ABI 39).
    pub(crate) root: Option<ContentHash>,
    /// A chunk was written (so the load may no longer share).
    pub(crate) written: bool,
    /// The load reads another's span and wrote none of its own.
    pub(crate) shared: bool,
    pub(crate) weight_offsets: Vec<u64>,
    pub(crate) ledger: LeafLedger,
    pub(crate) sealed: bool,
    pub(crate) slots: Vec<Option<PlatformBuffer>>,
    /// What the load keeps between its runs: its last dispatch lists and a run's transient buffers.
    pub(crate) kept: crate::platform::PlatformKeptRun,
    /// What the device's ledger still holds for this load's seats (their arenas and buffers) and its tap weights, from
    /// its begin to its seal: a promise of the graph class they are taken off, given back with the load.
    pub(crate) promise: Option<crate::platform::PlatformPromise>,
    pub(crate) model_released: bool,
    pub(crate) workspace_released: bool,
}

/// Every graph load of the backend, under the backend's lock.
#[derive(Default)]
pub(crate) struct MetalGraphState {
    pub(crate) loads: BTreeMap<u64, MetalGraphLoad>,
    /// Model handle raw -> load raw.
    pub(crate) models: BTreeMap<u64, u64>,
    /// Workspace handle raw -> load raw.
    pub(crate) workspaces: BTreeMap<u64, u64>,
}

impl MetalGraphState {
    /// Whether any graph load of `device` is still held.
    pub(crate) fn device_holds_loads(&self, device: u64) -> bool {
        self.loads.values().any(|load| load.device == device)
    }

    pub(crate) fn is_load(&self, load: u64) -> bool {
        self.loads.contains_key(&load)
    }

    pub(crate) fn is_model(&self, model: u64) -> bool {
        self.models.contains_key(&model)
    }

    pub(crate) fn is_workspace(&self, workspace: u64) -> bool {
        self.workspaces.contains_key(&workspace)
    }

    /// Drops the record once both its handles are released.
    pub(crate) fn retire(&mut self, raw: u64) {
        let done = self
            .loads
            .get(&raw)
            .is_some_and(|record| record.model_released && record.workspace_released);
        if done && let Some(record) = self.loads.remove(&raw) {
            self.workspaces.remove(&record.workspace);
            if let Some(model) = record.model {
                self.models.remove(&model);
            }
        }
    }
}

/// One request's borrowed tensors, as the FFI layer lends them.
pub(crate) struct MetalRequestIo<'a> {
    pub(crate) inputs: Vec<(GraphTensorRepr, &'a [u8])>,
    pub(crate) outputs: Vec<(GraphOutputRepr, &'a mut [u8])>,
}

/// What a request answered per output: `(rank, shape, written)`.
pub(crate) type MetalOutputAnswer = (u32, [u64; 8], u64);

pub(crate) type GraphSymbols = BTreeMap<u32, (u64, u64)>;

/// The second line of the request checks (contract 5.6): the request is the program's, in ports,
/// types, ranks and byte lengths, before any node runs.
pub(crate) fn check_request(
    program: &GraphProgram,
    request: &MetalRequestIo<'_>,
) -> Result<GraphSymbols, MetalGraphError> {
    let invalid = MetalGraphError::Invalid("request");
    if request.inputs.len() != program.input_count as usize
        || request.outputs.len() != program.outputs.len()
    {
        return Err(invalid);
    }
    let mut shapes: Vec<&[u64]> = Vec::with_capacity(request.inputs.len());
    for (port, (tensor, bytes)) in request.inputs.iter().enumerate() {
        let dtype = *program
            .dtypes
            .get(port)
            .ok_or(MetalGraphError::Invalid("request"))?;
        let rank = program.dims.get(port).map_or(0, Vec::len);
        if tensor.port as usize != port
            || tensor.dtype != dtype
            || tensor.rank as usize != rank
            || tensor.reserved != 0
        {
            return Err(invalid);
        }
        let shape = tensor
            .shape
            .get(..rank)
            .ok_or(MetalGraphError::Invalid("request"))?;
        shapes.push(shape);
        let width = onnx_graph_dtype_width(dtype).ok_or(MetalGraphError::Invalid("request"))?;
        let expected = shape
            .iter()
            .try_fold(width, |a, d| a.checked_mul(*d))
            .ok_or(MetalGraphError::Invalid("request"))?;
        if bytes.len() as u64 != expected {
            return Err(invalid);
        }
    }
    let symbols = program
        .bind(&shapes)
        .ok_or(MetalGraphError::Invalid("request"))?;
    for (port, shape) in shapes.iter().enumerate() {
        let dims = program
            .dims_with(
                u32::try_from(port).map_err(|_| MetalGraphError::Invalid("request"))?,
                &symbols,
            )
            .ok_or(MetalGraphError::Invalid("request"))?;
        if dims.as_slice() != *shape {
            return Err(invalid);
        }
    }
    for (port, (descriptor, bytes)) in request.outputs.iter().enumerate() {
        let value = *program
            .outputs
            .get(port)
            .ok_or(MetalGraphError::Invalid("request"))?;
        let dtype = *program
            .dtypes
            .get(value as usize)
            .ok_or(MetalGraphError::Invalid("request"))?;
        let need = program
            .bytes_with(value, &symbols)
            .ok_or(MetalGraphError::Invalid("request"))?;
        if descriptor.port as usize != port
            || descriptor.dtype != dtype
            || descriptor.reserved != 0
            || (bytes.len() as u64) < need
        {
            return Err(invalid);
        }
    }
    Ok(symbols)
}

/// The answer rows of one request: per output, its rank, shape and byte count.
pub(crate) fn answers(
    program: &GraphProgram,
    symbols: &GraphSymbols,
) -> Result<Vec<MetalOutputAnswer>, MetalGraphError> {
    program
        .outputs
        .iter()
        .map(|value| {
            let dims = program
                .dims_with(*value, symbols)
                .ok_or(MetalGraphError::Invalid("dims"))?;
            let mut shape = [0_u64; 8];
            for (slot, d) in shape.iter_mut().zip(&dims) {
                *slot = *d;
            }
            Ok((
                u32::try_from(dims.len()).unwrap_or(0),
                shape,
                program
                    .bytes_with(*value, symbols)
                    .ok_or(MetalGraphError::Invalid("bytes"))?,
            ))
        })
        .collect()
}

/// The fewest output channels and, under a 3x3 kernel, the fewest output columns the matrix-unit
/// convolution takes.
pub(crate) const MATRIX_CONV_CHANNELS: u32 = 16;

/// The fewest input channels of a 3x3 convolution whose count is no multiple of eight that the
/// matrix units take (its last channels are gathered, which a short sum does not pay back).
/// Measured on the M5-class device in YOLOX-tiny's profile: 12 > 24 at 208x208 is 0.083 ms on the
/// register tiles and 0.088 ms on the matrix units; yolov8n-pose's 51 > 51 at 80x80 is 0.241 ms
/// against 0.067 ms. Nothing between the two was measured.
pub(crate) const MATRIX_ODD_CHANNELS: u32 = 16;

/// The fewest output columns the matrix-unit convolution takes under a 3x3 kernel.
pub(crate) const MATRIX_CONV_COLUMNS: u32 = 10;

/// The fewest output columns of a 3x3 convolution at stride 2 the matrix units take: one tile of
/// eight (`g_conv_mu_s2` gathers its columns, so a row's ends need no tile of their own).
pub(crate) const MATRIX_STRIDED_COLUMNS: u32 = 8;

/// Whether a row of a 3x3 convolution at unit steps is one the matrix units take: `wo` output
/// columns from `wd` input columns under `pad_left` columns of padding, with at most one column of
/// padding at each end and at least [`MATRIX_CONV_COLUMNS`] output columns (so no tile lies at
/// both ends of a row). The one rule the run's choice and the load's copies share.
pub(crate) const fn row_on_the_matrix_units(pad_left: u32, wd: u32, wo: u32) -> bool {
    // the columns the kernel passes the row's right end by
    let past = (wo + 2).saturating_sub(pad_left + wd);
    pad_left <= 1 && past <= 1 && wo + 2 >= pad_left + wd && wo >= MATRIX_CONV_COLUMNS
}

/// The bytes of a filter's `graph_engine::tap_weights`: its values, a tap's channels in whole
/// blocks of eight, and a word an output channel.
pub(crate) const fn tap_weight_bytes(m: usize, c: usize, taps: usize) -> usize {
    (m * c.next_multiple_of(8) * taps + m) * 4
}

/// A filter of the load's weights: its byte offset there, output channels, input channels, taps.
pub(crate) type TapFilter = (u32, u32, u32, u32);

/// **The filters a load copies with the taps outermost**: every 3x3 Conv of one group at unit
/// dilations whose filter is a weight with input channels a multiple of 8 (or, at unit strides,
/// any count of at least [`MATRIX_ODD_CHANNELS`]) and at least
/// [`MATRIX_CONV_CHANNELS`] output channels, either at unit strides on a row
/// [`row_on_the_matrix_units`] takes or at stride 2 both ways with at least
/// [`MATRIX_STRIDED_COLUMNS`] output columns. That is `graph_engine::conv_on_the_matrix_units` and
/// `graph_engine::conv_strided_on_the_matrix_units` under a 2-D kernel (a Conv's extents are
/// static at admission), so a run finds each filter it names and the load copies no other. A
/// function of the program and its weights' places, known at the load.
///
/// `None` for a filter whose extents or place cannot be named.
pub(crate) fn tap_filters(
    program: &GraphProgram,
    fused: &FusedProgram,
    weight_offsets: &[u64],
) -> Option<Vec<TapFilter>> {
    let none = BTreeMap::new();
    let mut filters: Vec<TapFilter> = Vec::new();
    for step in &fused.steps {
        let FusedStep::Node {
            node, reads, write, ..
        } = step
        else {
            continue;
        };
        let Some(GraphOp::Conv {
            group,
            strides,
            dilations,
            pads,
            ..
        }) = program.nodes.get(*node).map(|node| &node.op)
        else {
            continue;
        };
        let Some(filter) = reads.get(1).copied() else {
            continue;
        };
        let Some(ValueLocation::Weight(index)) =
            fused.arena.locations.get(filter as usize).copied()
        else {
            continue;
        };
        let Some(dims) = program.dims_with(filter, &none) else {
            continue;
        };
        let filter = <[u64; 4]>::try_from(dims.as_slice()).ok()?;
        if !filter_on_the_matrix_units(*group, filter, strides, dilations) {
            continue;
        }
        let [m, cg, _, _] = filter;
        let extent = |value: u32, axis: usize| -> Option<u32> {
            u32::try_from(*program.dims_with(value, &none)?.get(axis)?).ok()
        };
        if strides.as_slice() == [2, 2] {
            // The strided rule asks only for enough output columns, so the widest request decides:
            // a filter is copied where any request the load admits runs it on the matrix units.
            let widest = program
                .max_dims(*write)
                .and_then(|dims| dims.get(3).copied());
            if widest.is_none_or(|wo| wo < u64::from(MATRIX_STRIDED_COLUMNS)) {
                continue;
            }
        } else {
            // A row of fixed extents is judged by the run's own rule. A row whose width a request
            // binds may meet the rule at one width and not at another: its filter is copied, so no
            // request names a filter the load lacks.
            let fixed = (
                reads.first().and_then(|x| extent(*x, 3)),
                extent(*write, 3),
                pads.get(1).and_then(|pad| u32::try_from(*pad).ok()),
            );
            match fixed {
                (Some(wd), Some(wo), Some(pad_left)) => {
                    if !row_on_the_matrix_units(pad_left, wd, wo) {
                        continue;
                    }
                }
                _ if program.max_dims(*write).is_some() => {}
                _ => continue,
            }
        }
        let offset = *weight_offsets.get(index)?;
        let named = (
            u32::try_from(offset).ok()?,
            u32::try_from(m).ok()?,
            u32::try_from(cg).ok()?,
            9,
        );
        if !filters.contains(&named) {
            filters.push(named);
        }
    }
    Some(filters)
}

/// **Whether a 3x3 filter is one the matrix-unit kernels may run**, by what no request changes: one
/// group, a 3x3 kernel `[m, c, 3, 3]` at unit dilations and at strides 1 or 2 both ways, input
/// channels a multiple of 8 (or, at unit strides, any count of at least [`MATRIX_ODD_CHANNELS`])
/// and at least [`MATRIX_CONV_CHANNELS`] output channels. The run's rules
/// (`graph_engine::conv_on_the_matrix_units`, `conv_strided_on_the_matrix_units`) ask this of a 2-D
/// kernel and then the row's extents and the filter's place; a Conv this refuses runs the register
/// tiles at every extent.
pub(crate) fn filter_on_the_matrix_units(
    group: u64,
    [m, cg, kh, kw]: [u64; 4],
    strides: &[u64],
    dilations: &[u64],
) -> bool {
    group == 1
        && (kh, kw) == (3, 3)
        && (strides == [1, 1] || strides == [2, 2])
        && dilations.iter().all(|step| *step == 1)
        && (cg % 8 == 0 || (strides == [1, 1] && cg >= u64::from(MATRIX_ODD_CHANNELS)))
        && m >= u64::from(MATRIX_CONV_CHANNELS)
}

/// **Whether a Conv's kernel reads a Pad before it as its own padding to the Pad's bits** (the
/// ADR-0045 amendment of 2026-11-30, a Pad is its Conv's padding): what this backend answers the
/// shared `fold_pads`. The register tiles (`g_conv_tiled`) and the 1-D tap product (`g_conv_tap`)
/// read a position outside the plane as `+0.0` on any side by any amount and take its product like
/// any other tap, in the order they sum the padded tensor in, so a filter value that is not finite
/// there gives the NaN the Pad's zero gave. The other kernels do not: the pointwise product reads
/// no padding, and the matrix units skip a padding row and sum a padding column apart, another
/// order than the one they sum a padded tensor in. A Conv is taken only where no request runs it
/// on those, as its filter says ([`filter_on_the_matrix_units`]; a 1x1 kernel is left out whole).
/// No kernel clamps its reads, so a Pad by its border keeps its dispatch.
pub(crate) fn conv_takes_a_pad(
    program: &GraphProgram,
    op: &GraphOp,
    reads: &[u32],
    edge: bool,
) -> bool {
    let GraphOp::Conv {
        group,
        strides,
        dilations,
        ..
    } = op
    else {
        return false;
    };
    // a filter of fixed extents: the kernel a request runs is then the one judged here
    let filter = reads
        .get(1)
        .and_then(|filter| program.dims_with(*filter, &BTreeMap::new()))
        .and_then(|dims| <[u64; 4]>::try_from(dims.as_slice()).ok());
    let Some(filter) = filter else {
        return false;
    };
    let [_, _, kh, kw] = filter;
    !edge && (kh, kw) != (1, 1) && !filter_on_the_matrix_units(*group, filter, strides, dilations)
}

/// The Pads a load folded: each Conv node that reads its Pad's input, with the padding it runs
/// with, `[top, left, bottom, right]`; ascending by node.
pub(crate) type FoldedPads = Vec<(usize, [u64; 4])>;

/// The bytes of the tap weights of `filters`, one after another.
pub(crate) fn tap_filter_bytes(filters: &[TapFilter]) -> usize {
    filters
        .iter()
        .map(|(_, m, c, taps)| tap_weight_bytes(*m as usize, *c as usize, *taps as usize))
        .sum()
}

/// **A Slice that is one run of its source's bytes**: `(the source, the run's first byte)`, as the
/// shared planner says it (`tenta_schedule::graph::slice_run`). The selection is the node's four
/// lists entry by entry, as shape inference reads them.
fn slice_window(
    program: &GraphProgram,
    node: usize,
    reads: &[u32],
    write: u32,
) -> Option<(u32, u64)> {
    let GraphOp::Slice {
        starts,
        ends,
        axes,
        steps,
    } = &program.nodes.get(node)?.op
    else {
        return None;
    };
    let [source] = reads else { return None };
    if [starts.len(), ends.len(), steps.len()] != [axes.len(); 3] {
        return None;
    }
    let selection: Vec<(i64, i64, i64, i64)> = axes
        .iter()
        .zip(starts)
        .zip(ends)
        .zip(steps)
        .map(|(((axis, start), end), step)| (*axis, *start, *end, *step))
        .collect();
    slice_run(program, *source, write, &selection).map(|at| (*source, at))
}

/// **The part of a Concat that is one run of the result's bytes**: the byte it lands at, as the
/// shared planner says it (`tenta_schedule::graph::concat_part_run`).
fn concat_part_at(
    program: &GraphProgram,
    node: usize,
    reads: &[u32],
    write: u32,
    part: usize,
) -> Option<u64> {
    let GraphOp::Concat { axis } = &program.nodes.get(node)?.op else {
        return None;
    };
    concat_part_run(program, write, *axis, reads, part)
}

/// The most operations a convolution runs in its epilogue and a chain runs in all (the words a
/// dispatch has after its own: `graph_engine::chain` holds its layout to these).
pub(crate) const EPILOGUE_OPS: usize = 8;
pub(crate) const CHAIN_OPS: usize = 14;

/// How a chain reads an operand that lies in memory, by the element number `i` of the result: the
/// same element, one value, `i % p1`, or `(i / p1) % p2` (`graph_engine::chain`'s modes).
pub(crate) const SIDE_SAME: u32 = 0;
pub(crate) const SIDE_SCALAR: u32 = 1;
pub(crate) const SIDE_INNER: u32 = 2;
pub(crate) const SIDE_CHANNEL: u32 = 3;

/// **How a chain reads the two operands of a broadcast operation of result `out`**: the mode of
/// each ([`SIDE_SAME`] and the rest), `None` for an operand no mode reads. The axes are the
/// engine's own (`fill_map_merged`): an axis of extent one is dropped and two neighbours are one
/// where both operands step over the inner one's extent in the outer.
pub(crate) fn side_modes(out: &[u64], a: &[u64], b: &[u64]) -> Option<[Option<u32>; 2]> {
    let steps = |dims: &[u64]| -> Option<Vec<u64>> {
        let lead = out.len().checked_sub(dims.len())?;
        let mut strides = vec![1_u64; dims.len()];
        for axis in (0..dims.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1].checked_mul(dims[axis + 1])?;
        }
        Some(
            (0..out.len())
                .map(|axis| {
                    axis.checked_sub(lead)
                        .map_or(0, |own| if dims[own] == 1 { 0 } else { strides[own] })
                })
                .collect(),
        )
    };
    let (a, b) = (steps(a)?, steps(b)?);
    let mut merged: Vec<(u64, u64, u64)> = Vec::new();
    for ((extent, a), b) in out.iter().zip(&a).zip(&b) {
        if *extent == 1 {
            continue;
        }
        match merged.last_mut() {
            Some((outer, outer_a, outer_b))
                if Some(*outer_a) == a.checked_mul(*extent)
                    && Some(*outer_b) == b.checked_mul(*extent) =>
            {
                *outer = outer.checked_mul(*extent)?;
                *outer_a = *a;
                *outer_b = *b;
            }
            _ => merged.push((*extent, *a, *b)),
        }
    }
    if merged.is_empty() {
        merged.push((1, 0, 0));
    }
    let total = out
        .iter()
        .try_fold(1_u64, |n, extent| n.checked_mul(*extent))?;
    let mode = |of: fn(&(u64, u64, u64)) -> u64| -> Option<u32> {
        let own: Vec<u64> = merged.iter().map(of).collect();
        let mut inner = 1_u64;
        let row_major = merged.iter().zip(&own).rev().all(|((extent, _, _), step)| {
            let same = *step == inner;
            inner = inner.saturating_mul(*extent);
            same
        });
        if row_major && inner == total {
            return Some(SIDE_SAME);
        }
        match own.as_slice() {
            steps if steps.iter().all(|step| *step == 0) => Some(SIDE_SCALAR),
            [0, 1] => Some(SIDE_INNER),
            [1, 0] | [0, 1, 0] => Some(SIDE_CHANNEL),
            _ => None,
        }
    };
    Some([mode(|axis| axis.1), mode(|axis| axis.2)])
}

/// One operation a chain runs: over one operand, or over two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainOpKind {
    Unary,
    Binary,
}

/// **Which MatMuls the row product `g_matmul_row` takes: a function of the product's own shape, nothing else.**
/// One of one row (`m` = 1, a classifier's head): its threadgroups stage the row and a block of eight columns in
/// threadgroup memory and add in g_matmul's order, so the bits are g_matmul's (`graph_ops_tests` holds them to the CPU
/// oracle's). One thread an output had waited on each of its loads in turn.
pub(crate) const fn matmul_is_one_row(m: u64) -> bool {
    m == 1
}

/// The elementwise operations a chain runs (`graph_engine::chain`'s codes), or `None`.
pub(crate) fn chain_kind(op: &GraphOp) -> Option<ChainOpKind> {
    match op {
        GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Div => Some(ChainOpKind::Binary),
        GraphOp::Relu
        | GraphOp::Sigmoid
        | GraphOp::HardSigmoid { .. }
        | GraphOp::Clip { .. }
        | GraphOp::Sqrt
        | GraphOp::Pow
        | GraphOp::Erf
        | GraphOp::Tanh
        | GraphOp::Sin
        | GraphOp::Cos
        | GraphOp::Exp
        | GraphOp::Reciprocal
        | GraphOp::Softplus => Some(ChainOpKind::Unary),
        _ => None,
    }
}

/// One operation of a group as the chain planner reads it: its kind, where each operand comes from
/// (in the node's order) and how a chain reads each from memory ([`side_modes`]).
#[derive(Clone, Debug)]
pub(crate) struct ChainMember {
    pub(crate) kind: ChainOpKind,
    pub(crate) operands: Vec<GroupSource>,
    pub(crate) modes: [Option<u32>; 2],
}

/// Where an operation takes the operand that is not its stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainSide {
    /// A unary operation has none.
    None,
    /// The one value a chain holds back in a register.
    Held,
    /// Memory, read by the operand's mode.
    Memory,
}

/// One operation of a planned chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChainOpPlan {
    /// The stream is the operation's first operand.
    pub(crate) stream_is_a: bool,
    pub(crate) side: ChainSide,
    /// The chain holds this operation's result back for a later one.
    pub(crate) save: bool,
}

/// A group as the chain kernels run it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChainLayout {
    /// The chain holds the stream's first value back (a convolution's output).
    pub(crate) save_head: bool,
    pub(crate) steps: Vec<ChainOpPlan>,
}

/// **What the chain kernels make of a group's operations**, or `None` where they run no such
/// chain: the one definition the load's predicate and the run's words share. `ops` are the group's
/// elementwise members in order (a convolution head is not among them: its output is the stream's
/// first value). An operation's stream is the member before it, or for the first operation of a
/// chain with no convolution the operand it reads element for element. Its other operand is memory
/// read by a mode, or an earlier member's result, which the chain holds back in its one register:
/// a second value is held only once the first has no reader left.
pub(crate) fn chain_plan(head_is_convolution: bool, ops: &[ChainMember]) -> Option<ChainLayout> {
    let first = usize::from(head_is_convolution);
    let limit = if head_is_convolution {
        EPILOGUE_OPS
    } else {
        CHAIN_OPS
    };
    if ops.is_empty() || ops.len() > limit {
        return None;
    }
    let mut plan = ChainLayout {
        save_head: false,
        steps: Vec::with_capacity(ops.len()),
    };
    // the register held back (0: the stream's first value, k + 1: operation k's result) and the
    // last operation that reads it
    let (mut held, mut last_read): (Option<usize>, Option<usize>) = (None, None);
    for (k, op) in ops.iter().enumerate() {
        // the member before this operation, as its operands name it
        let previous = (k + first).checked_sub(1).map(GroupSource::Member);
        let (stream_is_a, side) = match (op.kind, op.operands.as_slice(), previous) {
            (ChainOpKind::Unary, [x, ..], Some(previous)) if *x == previous => (true, None),
            (ChainOpKind::Unary, [GroupSource::Value(_), ..], None) => (true, None),
            // the member before is the stream: its result holds the stream's elements, so an operand of it read as one
            // scalar is a result of one element, where the scalar is that element (a classifier's head of one output)
            (ChainOpKind::Binary, [x, y], Some(previous)) => {
                let stream = |mode: Option<u32>| matches!(mode, Some(SIDE_SAME | SIDE_SCALAR));
                if *x == previous && stream(op.modes[0]) {
                    (true, Some((*y, op.modes[1])))
                } else if *y == previous && stream(op.modes[1]) {
                    (false, Some((*x, op.modes[0])))
                } else {
                    return None;
                }
            }
            (ChainOpKind::Binary, [x, y], None) => {
                if op.modes[0] == Some(SIDE_SAME) {
                    (true, Some((*y, op.modes[1])))
                } else if op.modes[1] == Some(SIDE_SAME) {
                    (false, Some((*x, op.modes[0])))
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let side = match side {
            None => ChainSide::None,
            // this backend states no copy a group reads through
            Some((GroupSource::Gathered(_), _)) => return None,
            Some((GroupSource::Value(_), mode)) => {
                mode?;
                ChainSide::Memory
            }
            Some((GroupSource::Member(member), mode)) => {
                if mode != Some(SIDE_SAME) || member >= k + first {
                    return None;
                }
                // member `member` is register `member` behind a convolution, `member + 1` otherwise
                let register = member + 1 - first;
                if held != Some(register) {
                    if held.is_some_and(|other| other > register)
                        || last_read.is_some_and(|at| at >= register)
                    {
                        return None;
                    }
                    match register.checked_sub(1) {
                        None => plan.save_head = true,
                        Some(of) => plan.steps.get_mut(of)?.save = true,
                    }
                    held = Some(register);
                }
                last_read = Some(k);
                ChainSide::Held
            }
        };
        plan.steps.push(ChainOpPlan {
            stream_is_a,
            side,
            save: false,
        });
    }
    Some(plan)
}

/// A group of the load's list: its members by their step of `fused.steps`, each with its operands
/// (`GroupSource::Member` counts the group's own members).
pub(crate) type StepGroups = Vec<Vec<GroupMember>>;

/// The most members a group has: a chain's operations and a convolution before them.
const GROUP_MEMBERS: usize = CHAIN_OPS + 1;

/// **The list a load runs: which Pads are a Conv's padding, which dispatches run as one, and which
/// copies go.** First the shared `fold_pads` (the ADR-0045 amendment of 2026-11-30, a Pad is its
/// Conv's padding): a folded Pad's step leaves `fused.steps`, and its Conv reads the Pad's input
/// with the padding the answer names ([`conv_takes_a_pad`] is this backend's word). Then the shared
/// `group_steps` (the ADR-0045 amendment of 2026-11-30, grouped steps) decides which elementwise
/// dispatches run as one chain and which follow a convolution as its epilogue; this backend says
/// only what its chain kernels run ([`chain_plan`]) and that every convolution kernel but the 1-D
/// tap product takes an epilogue. Then `place_copies` (the amendment's placed copies) over the
/// grouped list: a Slice that is one run of its source's bytes is those bytes, and an operand of a
/// Concat that lands as one run of the result is written there by the dispatch that computes it.
/// `fused` takes the list without the folded Pads and the plan of the list as it runs. The answers:
/// the dispatches that go as `(the step of fused.steps, the dispatch of that step)`, ascending (a
/// Concat is a dispatch an operand, every other node one), the groups, and the folded Pads.
///
/// An operand's mode is judged at the largest and at the smallest extents the load admits, and a
/// group is taken only where both agree: the decision is the load's, for every request.
///
/// The views are `fuse_views`'s: a Reshape, Squeeze, Unsqueeze or Identity of one operand that is
/// no output port and that the fused list does not run.
pub(crate) fn plan_graph_list(
    program: &GraphProgram,
    fused: &mut FusedProgram,
    folding: bool,
    grouping: bool,
    placing: bool,
) -> (Vec<(usize, usize)>, StepGroups, FoldedPads) {
    let run: std::collections::BTreeSet<usize> = fused
        .steps
        .iter()
        .filter_map(|step| match step {
            FusedStep::Node { node, .. } => Some(*node),
            FusedStep::PortCopy { .. } => None,
        })
        .collect();
    let mut views: BTreeMap<u32, u32> = BTreeMap::new();
    for (index, node) in program.nodes.iter().enumerate() {
        let view = matches!(
            node.op,
            GraphOp::Reshape
                | GraphOp::Squeeze { .. }
                | GraphOp::Unsqueeze { .. }
                | GraphOp::Identity
        );
        if view
            && !run.contains(&index)
            && let [source] = node.operands.as_slice()
        {
            let bytes = *views.get(source).unwrap_or(source);
            views.insert(node.result, bytes);
        }
    }
    // The list as the plan reads it: its entries, each entry's `(step of fused.steps, dispatch)`, and
    // the place among the entries of each step that is one dispatch (a Concat is a dispatch an operand).
    type Stated = (Vec<PlacedStep>, Vec<(usize, usize)>, Vec<Option<usize>>);
    let state =
        |fused: &FusedProgram| -> Stated {
            let mut placed = Vec::new();
            let mut names = Vec::new();
            let mut plain: Vec<Option<usize>> = vec![None; fused.steps.len()];
            for (index, step) in fused.steps.iter().enumerate() {
                match step {
                    FusedStep::Node {
                        node, reads, write, ..
                    } => {
                        if matches!(
                            program.nodes.get(*node).map(|n| &n.op),
                            Some(GraphOp::Concat { .. })
                        ) {
                            for (part, operand) in reads.iter().enumerate() {
                                placed.push(PlacedStep {
                                    reads: vec![*operand],
                                    write: Some(*write),
                                    copy: concat_part_at(program, *node, reads, *write, part)
                                        .map_or(PlacedCopy::None, |at| PlacedCopy::Part {
                                            operand: *operand,
                                            at,
                                        }),
                                    stored_width: None,
                                });
                                names.push((index, part));
                            }
                            continue;
                        }
                        plain[index] = Some(placed.len());
                        placed.push(PlacedStep {
                            reads: reads.clone(),
                            write: Some(*write),
                            copy: slice_window(program, *node, reads, *write).map_or(
                                PlacedCopy::None,
                                |(source, at)| PlacedCopy::Window { source, at },
                            ),
                            stored_width: None,
                        });
                        names.push((index, 0));
                    }
                    FusedStep::PortCopy { value, .. } => {
                        placed.push(PlacedStep {
                            reads: vec![*value],
                            write: None,
                            copy: PlacedCopy::None,
                            stored_width: None,
                        });
                        names.push((index, 0));
                    }
                }
            }
            (placed, names, plain)
        };
    let mut pads: FoldedPads = Vec::new();
    if folding {
        let (placed, names, plain) = state(fused);
        let node_at = |at: usize| -> Option<usize> {
            let (step, _) = *names.get(at)?;
            plain
                .get(step)
                .copied()
                .flatten()
                .filter(|own| *own == at)?;
            match fused.steps.get(step)? {
                FusedStep::Node { node, .. } => Some(*node),
                FusedStep::PortCopy { .. } => None,
            }
        };
        let stated: Vec<NodeStep> = placed
            .iter()
            .enumerate()
            .map(|(at, step)| NodeStep {
                step: step.clone(),
                node: node_at(at),
                part: None,
            })
            .collect();
        let takes = |fold: &PadFold| -> bool {
            let conv = node_at(fold.conv).and_then(|node| program.nodes.get(node));
            let rank = program.max_dims(fold.source).map(|dims| dims.len());
            conv.zip(placed.get(fold.conv)).is_some_and(|(node, step)| {
                matches!(rank, Some(3 | 4))
                    && fold.pads.iter().all(|pad| u32::try_from(*pad).is_ok())
                    && conv_takes_a_pad(program, &node.op, &step.reads, fold.edge)
            })
        };
        if let Ok(PadFolding { folds, arena }) =
            fold_pads(program, &fused.arena, &views, &stated, takes)
            && !folds.is_empty()
        {
            // every fold names its Pad's and its Conv's step, or none is made
            let named: Option<Vec<(usize, usize, usize, &PadFold)>> = folds
                .iter()
                .map(|fold| {
                    Some((
                        names.get(fold.pad)?.0,
                        names.get(fold.conv)?.0,
                        node_at(fold.conv)?,
                        fold,
                    ))
                })
                .collect();
            if let Some(named) = named {
                for (_, conv, node, fold) in &named {
                    if let Some(FusedStep::Node { reads, .. }) = fused.steps.get_mut(*conv)
                        && let Some(input) = reads.first_mut()
                    {
                        *input = fold.source;
                    }
                    pads.push((*node, fold.pads));
                }
                let mut at = 0;
                fused.steps.retain(|_| {
                    at += 1;
                    !named.iter().any(|(pad, ..)| *pad == at - 1)
                });
                fused.arena = arena;
                pads.sort_unstable();
            }
        }
    }
    let (placed, names, plain) = state(fused);
    // the node of each entry of `placed` that is one dispatch of its step
    let node_of = |at: usize| -> Option<(usize, &GraphOp)> {
        let (step, _) = *names.get(at)?;
        plain
            .get(step)
            .copied()
            .flatten()
            .filter(|own| *own == at)?;
        match fused.steps.get(step)? {
            FusedStep::Node { node, .. } => Some((*node, &program.nodes.get(*node)?.op)),
            FusedStep::PortCopy { .. } => None,
        }
    };
    let mut groups: StepGroups = Vec::new();
    let mut list = placed.clone();
    let mut gone = vec![false; placed.len()];
    if grouping {
        let smallest: BTreeMap<u32, (u64, u64)> = program
            .symbol_bounds
            .iter()
            .map(|(symbol, (least, _))| (*symbol, (*least, *least)))
            .collect();
        let modes_of = |at: usize, result: u32| -> [Option<u32>; 2] {
            let Some(reads) = placed.get(at).map(|step| step.reads.as_slice()) else {
                return [None; 2];
            };
            let at_bounds = |symbols: &BTreeMap<u32, (u64, u64)>| -> Option<[Option<u32>; 2]> {
                let out = program.dims_with(result, symbols)?;
                match reads {
                    [x] => side_modes(&out, &program.dims_with(*x, symbols)?, &[]),
                    [x, y, ..] => side_modes(
                        &out,
                        &program.dims_with(*x, symbols)?,
                        &program.dims_with(*y, symbols)?,
                    ),
                    [] => None,
                }
            };
            match (at_bounds(&program.symbol_bounds), at_bounds(&smallest)) {
                (Some(largest), Some(least)) if largest == least => largest,
                _ => [None; 2],
            }
        };
        let role_of = |at: usize| -> GroupRole {
            let (Some((_, op)), Some(step)) = (node_of(at), placed.get(at)) else {
                return GroupRole::Other;
            };
            if step.copy != PlacedCopy::None {
                return GroupRole::Other;
            }
            match op {
                GraphOp::Conv { .. } => {
                    // the 1-D tap product (`g_conv_tap`, a filter of one row and several taps) has no
                    // epilogue form: such a filter is no head at any width
                    let taps = step
                        .reads
                        .get(1)
                        .and_then(|filter| program.max_dims(*filter))
                        .is_some_and(|dims| dims.get(2) == Some(&1) && dims.get(3) != Some(&1));
                    if taps {
                        GroupRole::Other
                    } else {
                        GroupRole::Head
                    }
                }
                // the MatMul of one row runs its epilogue (`g_matmul_row_chained`) where the product is that row
                // at every bound of the program's symbols and has an output (an empty one keeps `g_matmul`)
                GraphOp::MatMul => {
                    let one_row = |dims: Option<Vec<u64>>| {
                        dims.is_some_and(|dims| {
                            dims.len() >= 2
                                && matmul_is_one_row(dims[dims.len() - 2])
                                && dims.iter().all(|extent| *extent > 0)
                        })
                    };
                    match step.write {
                        Some(result)
                            if one_row(program.min_dims(result))
                                && one_row(program.max_dims(result)) =>
                        {
                            GroupRole::Head
                        }
                        _ => GroupRole::Other,
                    }
                }
                op if chain_kind(op).is_some() => GroupRole::Elementwise,
                _ => GroupRole::Other,
            }
        };
        let roles: Vec<GroupRole> = (0..placed.len()).map(role_of).collect();
        let stated: Vec<GroupStep> = placed
            .iter()
            .zip(&roles)
            .map(|(step, role)| GroupStep {
                step: step.clone(),
                result: step.write,
                role: *role,
            })
            .collect();
        let takes = |members: &[GroupMember]| -> bool {
            // a member whose result drops the stream's axes of one (the ADR-0045 amendment of 2026-12-01) is judged against its
            // own result, and its dispatch's words are its own: a chain reads every operand by the element's index, which an
            // axis of one does not move
            let Some(head) = members.first().and_then(|member| roles.get(member.step)) else {
                return false;
            };
            let head_is_convolution = *head == GroupRole::Head;
            let ops: Option<Vec<ChainMember>> = members[usize::from(head_is_convolution)..]
                .iter()
                .map(|member| {
                    let kind = chain_kind(node_of(member.step)?.1)?;
                    let result = placed.get(member.step)?.write?;
                    Some(ChainMember {
                        kind,
                        operands: member.operands.clone(),
                        modes: modes_of(member.step, result),
                    })
                })
                .collect();
            // an elementwise chain is worth a dispatch only past one operation
            ops.is_some_and(|ops| {
                (head_is_convolution || ops.len() > 1)
                    && chain_plan(head_is_convolution, &ops).is_some()
            })
        };
        if let Ok(grouping) =
            group_steps(program, &fused.arena, &views, &stated, GROUP_MEMBERS, takes)
            && !grouping.groups.is_empty()
        {
            fused.arena = grouping.arena;
            for members in &grouping.groups {
                // the group is one dispatch at its last member's place: it reads every value its
                // members read from memory and writes its last member's result
                let Some((last, before)) = members.split_last() else {
                    continue;
                };
                let mut reads: Vec<u32> = Vec::new();
                for member in members {
                    for operand in &member.operands {
                        if let GroupSource::Value(value) = operand
                            && !reads.contains(value)
                        {
                            reads.push(*value);
                        }
                    }
                }
                if let Some(step) = list.get_mut(last.step) {
                    step.reads = reads;
                }
                for member in before {
                    if let Some(flag) = gone.get_mut(member.step) {
                        *flag = true;
                    }
                }
            }
            groups = grouping
                .groups
                .into_iter()
                .filter_map(|members| {
                    members
                        .into_iter()
                        .map(|member| {
                            Some(GroupMember {
                                step: names.get(member.step)?.0,
                                operands: member.operands,
                            })
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .collect();
        }
    }
    // The copies of the list as it runs now: the members a group took in are no dispatches.
    let kept: Vec<usize> = (0..list.len()).filter(|at| !gone[*at]).collect();
    let running: Vec<PlacedStep> = kept.iter().map(|at| list[*at].clone()).collect();
    let mut elided = Vec::new();
    if placing
        && let Ok(Some(CopyPlacement {
            elided: placed_out,
            arena,
            ..
        })) = place_copies(program, &fused.arena, &views, &running)
    {
        fused.arena = arena;
        elided = placed_out
            .into_iter()
            .filter_map(|at| names.get(*kept.get(at)?).copied())
            .collect();
    }
    (elided, groups, pads)
}

#[cfg(test)]
#[path = "graph_host_chain_tests.rs"]
mod chain_plan_tests;

/// **A load the device could never hold is refused for good, one past what is free now waits** (the ADR-0047
/// amendment of 2026-12-01): only a demand past the whole working set is `UNSUPPORTED`; the retired 4 GiB cap refuses
/// nothing. The begin word's own refusal is held on the device by
/// `graph_device_tests::a_graph_load_past_the_whole_device_is_refused_for_good`.
#[test]
fn a_graph_load_past_the_whole_device_is_never_held() {
    let working_set = 96_u64 << 30;
    assert!(!never_held(4 << 30, working_set));
    assert!(!never_held((4 << 30) + 1, working_set));
    assert!(!never_held(working_set, working_set));
    assert!(never_held(working_set + 1, working_set));
}
