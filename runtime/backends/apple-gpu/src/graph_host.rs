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
use tenta_schedule::graph::{FusedProgram, GraphProgram, GraphRefusal};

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
    pub(crate) seats: u32,
    pub(crate) max_requests: u32,
    /// One seat's arena in bytes (the plan's, page-charged): the answered `arena_bytes_per_seat`.
    pub(crate) arena: u64,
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
    /// What the device's ledger still holds for this load's seats' arenas, from its begin to its seal: a promise of
    /// the graph class the arenas are taken off, given back with the load.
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
