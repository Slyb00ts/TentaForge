// =============================================================================
// File: graph_host.rs
// Description: The host side of the tensor-graph group on Metal (ADR-0045, groups 13 and 21): what a graph load is, the errors its words answer, the profile this backend runs, and the second-line check of a request.
// Example: let version = graph_host::profile_version(&profile).ok_or(MetalGraphError::Unsupported("profile"))?;
// =============================================================================

//! **The contract is the CPU backend's** (`backends/cpu/src/graph.rs`, section 6): the order of a
//! load, the verified weight writes, `UNSUPPORTED` only at load, `INVALID` or `BUSY` at a run. What
//! is Metal's is where the bytes live (one shared-storage span for the weights, one buffer for each
//! seat's arena, charged against the graph class's cap) and who computes the nodes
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
    ArenaPlan, CopyPlacement, Dim, FusedProgram, FusedStep, GraphOp, GraphProgram, GraphRefusal,
    PlacedCopy, PlacedStep, ValueLocation, place_copies, plan_stated_steps,
};

/// **The graph class's cap** on this machine: the weights spans plus `seats x arena` of every live
/// graph load, page-charged. A policy figure, not a machine limit: a graph whose demand exceeds it
/// is refused on any machine, and raising it is a written change with a measured need.
pub(crate) const APPLE_GRAPH_CLASS_CAP: u64 = 4 << 30;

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
const VERSIONS: [u32; 7] = [1, 2, 3, 4, 5, 6, 7];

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

/// One graph load, from `begin_graph_load` to the release of both its handles.
pub(crate) struct MetalGraphLoad {
    pub(crate) device: u64,
    pub(crate) security: SecurityEnvelope,
    pub(crate) incarnation: u64,
    pub(crate) workspace: u64,
    pub(crate) model: Option<u64>,
    pub(crate) program: Arc<GraphProgram>,
    pub(crate) fused: Arc<FusedProgram>,
    /// The dispatches the load's placement took out of the list (`place_graph_copies`).
    pub(crate) elided: Arc<Vec<(usize, usize)>>,
    pub(crate) seats: u32,
    pub(crate) max_requests: u32,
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

/// The bytes of a filter's `graph_engine::tap_weights`: its values and a word an output channel.
pub(crate) const fn tap_weight_bytes(m: usize, c: usize, taps: usize) -> usize {
    (m * c * taps + m) * 4
}

/// A filter of the load's weights: its byte offset there, output channels, input channels, taps.
pub(crate) type TapFilter = (u32, u32, u32, u32);

/// **The filters a load copies with the taps outermost**: every 3x3 Conv of one group at unit
/// dilations whose filter is a weight with input channels a multiple of 8 and at least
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
        let [m, cg, kh, kw] = <[u64; 4]>::try_from(dims.as_slice()).ok()?;
        if *group != 1
            || (kh, kw) != (3, 3)
            || !(strides.as_slice() == [1, 1] || strides.as_slice() == [2, 2])
            || dilations.iter().any(|step| *step != 1)
            || cg % 8 != 0
            || m < u64::from(MATRIX_CONV_CHANNELS)
        {
            continue;
        }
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

/// The bytes of the tap weights of `filters`, one after another.
pub(crate) fn tap_filter_bytes(filters: &[TapFilter]) -> usize {
    filters
        .iter()
        .map(|(_, m, c, taps)| tap_weight_bytes(*m as usize, *c as usize, *taps as usize))
        .sum()
}

/// A value's extents where every one is static.
fn static_dims(program: &GraphProgram, value: u32) -> Option<Vec<u64>> {
    let dims = program.dims.get(value as usize)?;
    dims.iter()
        .all(|dim| matches!(dim, Dim::Static(_)))
        .then(|| program.max_dims(value))
        .flatten()
}

/// **A Slice that is one run of its source's bytes**: `(the source, the run's first byte)`. Every
/// step is one, the extents are static, and at most one axis is cut, with nothing but extents of
/// one before it. The first index of an axis is the one the engine's Slice dispatch reads.
fn slice_window(
    program: &GraphProgram,
    node: usize,
    reads: &[u32],
    write: u32,
) -> Option<(u32, u64)> {
    let GraphOp::Slice {
        starts,
        axes,
        steps,
        ..
    } = &program.nodes.get(node)?.op
    else {
        return None;
    };
    let [source] = reads else { return None };
    let dims = static_dims(program, *source)?;
    let out = static_dims(program, write)?;
    if out.len() != dims.len() {
        return None;
    }
    let rank = i64::try_from(dims.len()).ok()?;
    let mut first = vec![0_u64; dims.len()];
    for (k, axis) in axes.iter().enumerate() {
        let axis = usize::try_from(if *axis < 0 { axis + rank } else { *axis }).ok()?;
        let extent = i64::try_from(*dims.get(axis)?).ok()?;
        if *steps.get(k)? != 1 {
            return None;
        }
        let start = *starts.get(k)?;
        let start = if start < 0 { start + extent } else { start };
        first[axis] = u64::try_from(start.clamp(0, extent)).ok()?;
    }
    let mut at = 0_u64;
    let mut stride = 1_u64;
    let mut cut = None;
    for axis in (0..dims.len()).rev() {
        if first[axis].checked_add(out[axis])? > dims[axis] || out[axis] == 0 {
            return None;
        }
        if out[axis] != dims[axis] {
            if cut.is_some() {
                return None;
            }
            cut = Some(axis);
        }
        at = at.checked_add(first[axis].checked_mul(stride)?)?;
        stride = stride.checked_mul(dims[axis])?;
    }
    if let Some(axis) = cut
        && dims[..axis].iter().any(|extent| *extent != 1)
    {
        return None;
    }
    let count: u64 = dims.iter().product();
    let width = program
        .bytes_with(*source, &program.symbol_bounds)?
        .checked_div(count)?;
    Some((*source, at.checked_mul(width)?))
}

/// **The part of a Concat that is one run of the result's bytes**: the byte it lands at. The
/// extents are static and nothing but extents of one lies before the axis, so operand `part` lands
/// whole after the operands before it.
fn concat_part_run(
    program: &GraphProgram,
    node: usize,
    reads: &[u32],
    write: u32,
    part: usize,
) -> Option<u64> {
    let GraphOp::Concat { axis } = &program.nodes.get(node)?.op else {
        return None;
    };
    let out = static_dims(program, write)?;
    let rank = i64::try_from(out.len()).ok()?;
    let axis = usize::try_from(if *axis < 0 { axis + rank } else { *axis }).ok()?;
    if out.get(..axis)?.iter().any(|extent| *extent != 1) {
        return None;
    }
    let mut at = 0_u64;
    for earlier in reads.get(..part)? {
        static_dims(program, *earlier)?;
        at = at.checked_add(program.bytes_with(*earlier, &program.symbol_bounds)?)?;
    }
    static_dims(program, *reads.get(part)?)?;
    Some(at)
}

/// The most operations a convolution runs in its epilogue (`graph_engine::chain`'s own bound,
/// which is held equal to this one there).
pub(crate) const EPILOGUE_STEPS: usize = 8;

/// Whether a node is an elementwise operation a chain may take after a convolution.
fn joins_an_epilogue(op: &GraphOp) -> bool {
    matches!(
        op,
        GraphOp::Add
            | GraphOp::Sub
            | GraphOp::Mul
            | GraphOp::Div
            | GraphOp::Relu
            | GraphOp::Sigmoid
            | GraphOp::HardSigmoid { .. }
            | GraphOp::Tanh
            | GraphOp::Erf
            | GraphOp::Exp
            | GraphOp::Sqrt
            | GraphOp::Reciprocal
            | GraphOp::Softplus
            | GraphOp::Pow
            | GraphOp::Sin
            | GraphOp::Cos
    )
}

/// **States a convolution's input as read by the activation after it** (decision 7 of the
/// placed-copies amendment): the engine runs the elementwise steps that follow a convolution as its
/// epilogue, one dispatch that reads the convolution's input and writes the last step's result, so
/// that result may not take the input's bytes, which the plan of the steps one by one gives it (the
/// input is free once the convolution alone has run). The same holds for the other operand of an
/// earlier step of the epilogue (a shortcut added before the activation), stated alike. `placed[plain[i]]` is step `i` of
/// `fused.steps`. Only a convolution whose input is at most `largest` bytes is stated. Answers the
/// input sizes of the convolutions stated, one each.
fn state_epilogue_reads(
    program: &GraphProgram,
    fused: &FusedProgram,
    plain: &[Option<usize>],
    placed: &mut [PlacedStep],
    largest: u64,
) -> Vec<u64> {
    let op_of = |step: &FusedStep| match step {
        FusedStep::Node { node, .. } => program.nodes.get(*node).map(|node| &node.op),
        FusedStep::PortCopy { .. } => None,
    };
    let mut stated = Vec::new();
    for (index, step) in fused.steps.iter().enumerate() {
        let FusedStep::Node { reads, write, .. } = step else {
            continue;
        };
        if !matches!(op_of(step), Some(GraphOp::Conv { .. })) {
            continue;
        }
        let Some(input) = reads.first().copied() else {
            continue;
        };
        let Some(input_bytes) = program
            .bytes_with(input, &program.symbol_bounds)
            .filter(|bytes| *bytes <= largest)
        else {
            continue;
        };
        let mut joined = false;
        // what the epilogue reads so far: the input, then each joined step's other operands
        let mut epilogue_reads = vec![input];
        let mut previous = *write;
        for next in index + 1..=index + EPILOGUE_STEPS {
            let Some(follower @ FusedStep::Node { reads, write, .. }) = fused.steps.get(next)
            else {
                break;
            };
            if !reads.contains(&previous) || !op_of(follower).is_some_and(joins_an_epilogue) {
                break;
            }
            let Some(at) = plain.get(next).copied().flatten() else {
                break;
            };
            let Some(stated_step) = placed.get_mut(at).filter(|s| s.copy == PlacedCopy::None)
            else {
                break;
            };
            let own: Vec<u32> = stated_step.reads.clone();
            for value in &epilogue_reads {
                if !stated_step.reads.contains(value) {
                    stated_step.reads.push(*value);
                    joined = true;
                }
            }
            epilogue_reads.extend(own.into_iter().filter(|value| *value != previous));
            previous = *write;
        }
        if joined {
            stated.push(input_bytes);
        }
    }
    stated
}

/// **Places the copies a run need not make** (`tenta_schedule::graph::place_copies`, the ADR-0045
/// amendment of 2026-11-30): a Slice that is one run of its source's bytes is those bytes, and an
/// operand of a Concat that lands as one run of the result is written there by the dispatch that
/// computes it. `fused` takes the plan without them; the answer names the dispatches that go as
/// `(the step of fused.steps, the dispatch of that step)`, ascending: a Concat is a dispatch an
/// operand, every other node one. A program with nothing to place keeps its plan and answers none.
///
/// The views are `fuse_views`'s: a Reshape, Squeeze, Unsqueeze or Identity of one operand that is
/// no output port and that the fused list does not run.
///
/// With `state_epilogues` the list is planned as the engine runs it: a convolution's input is read
/// by the activation after it ([`state_epilogue_reads`]), also where nothing is placed, for the
/// convolutions of the smallest inputs as far as a seat's arena stays what it was. The second
/// answer is how many convolutions were stated so.
pub(crate) fn place_graph_copies(
    program: &GraphProgram,
    fused: &mut FusedProgram,
    state_epilogues: bool,
) -> (Vec<(usize, usize)>, usize) {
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
    let mut placed = Vec::new();
    let mut names = Vec::new();
    // the place in `placed` of each step that is one dispatch (a Concat is a dispatch an operand)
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
                            copy: concat_part_run(program, *node, reads, *write, part).map_or(
                                PlacedCopy::None,
                                |at| PlacedCopy::Part {
                                    operand: *operand,
                                    at,
                                },
                            ),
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
                });
                names.push((index, 0));
            }
            FusedStep::PortCopy { value, .. } => {
                placed.push(PlacedStep {
                    reads: vec![*value],
                    write: None,
                    copy: PlacedCopy::None,
                });
                names.push((index, 0));
            }
        }
    }
    // The plan of a list: its copies placed where it has any, the list as stated otherwise.
    let plan = |list: &[PlacedStep], stated: bool| -> Option<(Vec<usize>, ArenaPlan)> {
        match place_copies(program, &fused.arena, &views, list) {
            Ok(Some(CopyPlacement { elided, arena, .. })) => Some((elided, arena)),
            Ok(None) if stated => plan_stated_steps(program, &fused.arena, &views, list)
                .ok()
                .flatten()
                .map(|arena| (Vec::new(), arena)),
            _ => None,
        }
    };
    let unstated = plan(&placed, false);
    let mut chosen = unstated.clone();
    let mut stated = 0;
    if state_epilogues {
        // An input that lives through its convolution's activation may raise a seat's arena (an
        // early layer's is the largest value of the graph). The convolutions are stated from the
        // smallest input up, as far as the arena stays what it was: no seat pays for an epilogue.
        let ceiling = unstated
            .as_ref()
            .map_or(fused.arena.arena_bytes_per_seat, |(_, arena)| {
                arena.arena_bytes_per_seat
            });
        let mut sizes = state_epilogue_reads(program, fused, &plain, &mut placed.clone(), u64::MAX);
        sizes.sort_unstable();
        sizes.dedup();
        while let Some(largest) = sizes.pop() {
            let mut list = placed.clone();
            let count = state_epilogue_reads(program, fused, &plain, &mut list, largest).len();
            if let Some(planned) = plan(&list, true)
                && planned.1.arena_bytes_per_seat <= ceiling
            {
                chosen = Some(planned);
                stated = count;
                break;
            }
        }
    }
    let Some((elided, arena)) = chosen else {
        return (Vec::new(), 0);
    };
    fused.arena = arena;
    let elided = elided
        .into_iter()
        .filter_map(|at| names.get(at).copied())
        .collect();
    (elided, stated)
}
