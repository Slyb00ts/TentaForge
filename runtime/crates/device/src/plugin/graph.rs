// =============================================================================
// File: graph.rs
// Description: The host's rules for group 21, TensorGraph (ADR-0045): admitted tensor dtypes, the two canonical identity hashes, and the checks a graph load, a run and a run's answer pass in both hosting modes.
// Example: let record = admit_graph_load(&load, GroupFunction::BeginGraphLoad)?;
// =============================================================================

//! **One set of rules, called by both hosting modes.** The in-process adapter runs every check
//! here before it calls the plugin and again on what the plugin answered; the worker hosts that
//! same adapter, and the bridge client runs the request checks before it sends. Nothing here
//! follows a pointer: the host's own spellings ([`GraphLoad`], [`GraphRequest`]) carry slices, and
//! the representations are built from them only after they are admitted.
//!
//! **Checked arithmetic everywhere** (ADR-0045 "Refusals"): every byte count is a `u64` product
//! or sum taken with `checked_mul` / `checked_add`, and an overflow refuses rather than wrapping
//! into a small length that would pass.

use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::GroupFunction;
use crate::plugin::repr::{
    ContentHashRepr, GraphLoadRepr, GraphOutputRepr, GraphPortRepr, GraphTensorRepr, MutSliceRepr,
    ProfileRefRepr, SliceRepr, WorkspacePolicyRepr,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use tenta_core_types::encoding_code::{EncodingLayout, registry_encoding_code};

/// A data port: a tensor in or out of one run.
pub const GRAPH_ROLE_DATA: u32 = 1;
/// A state-in port, legal in `inputs` only, paired with a state-out port.
pub const GRAPH_ROLE_STATE_IN: u32 = 2;
/// A state-out port, legal in `outputs` only, paired with a state-in port.
pub const GRAPH_ROLE_STATE_OUT: u32 = 3;
/// The most dimensions a port has.
pub const GRAPH_MAX_RANK: usize = 8;
/// The most ports in either list.
pub const GRAPH_MAX_PORTS: usize = 32;
/// The most seats one graph load opens.
pub const GRAPH_MAX_SEATS: u32 = 64;
/// **The most graph calls in flight on a backend** (group 47, ABI 67): one running while the host stages the next.
pub const GRAPH_MAX_IN_FLIGHT: usize = 2;
/// The most requests one `run_graph` carries.
pub const GRAPH_MAX_REQUESTS: u32 = 256;
/// The schema of [`graph_signature_hash`].
pub const GRAPH_SIGNATURE_SCHEMA: &str = "tensor-graph-signature";
/// The schema of [`graph_snapshot_hash`].
pub const GRAPH_SNAPSHOT_SCHEMA: &str = "tensor-graph-snapshot";

/// **The tensor dtypes ABI 18 admits** (ADR-0045 "Ports"): `(ordinal in
/// STANDARD_FORMAT_ALIASES, element width in bytes)`. A dtype code is the identity's `RowMajor`
/// registry code, `64 + 2 * ordinal`; `tenta-quant` pins the same codes against its alias list.
const ADMITTED_DTYPES: [(u32, u64); 12] = [
    (1, 4),  // fp32
    (17, 8), // int64
    (8, 4),  // int32
    (18, 1), // uint8
    (2, 2),  // fp16
    (3, 2),  // bf16
    (0, 8),  // fp64
    (9, 1),  // int8
    (16, 2), // int16
    (19, 2), // uint16
    (20, 4), // uint32
    (21, 8), // uint64
];

/// **The element width of an admitted tensor dtype**, or `None` for every other code: a fixed
/// code, an odd (`ResidentInterleaved`) code, and every sub-byte, block-quantized or fp8 identity.
#[must_use]
pub fn graph_dtype_width(code: u32) -> Option<u64> {
    ADMITTED_DTYPES.iter().find_map(|(ordinal, width)| {
        (registry_encoding_code(*ordinal, EncodingLayout::RowMajor) == Some(code)).then_some(*width)
    })
}

/// `f32`'s tensor dtype code: the registry `RowMajor` code of `fp32`.
pub const GRAPH_DTYPE_F32: u32 = 66;

/// `int64`'s tensor dtype code: the registry `RowMajor` code of `int64`.
pub const GRAPH_DTYPE_I64: u32 = 98;

/// The dtype code of the byte (ADR-0045: a bool is the byte 0 or 1; an input port of bytes carries an image's bytes,
/// the amendment of 2026-11-30).
pub const GRAPH_DTYPE_BYTE: u32 = 100;

// ---- the two identity hashes (ADR-0045 "Loading") ----------------------------------------------

fn push_hash(buffer: &mut Vec<u8>, hash: &ContentHashRepr) {
    let length = usize::try_from(hash.schema_name_len).unwrap_or(usize::MAX);
    let name = hash.schema_name.get(..length).unwrap_or(&[]);
    buffer.extend_from_slice(&(name.len() as u32).to_le_bytes());
    buffer.extend_from_slice(name);
    buffer.extend_from_slice(&hash.schema_version.to_le_bytes());
    buffer.extend_from_slice(&hash.digest);
}

fn push_profile(buffer: &mut Vec<u8>, profile: &ProfileRefRepr) {
    let length = usize::try_from(profile.name_len).unwrap_or(usize::MAX);
    let name = profile.name.get(..length).unwrap_or(&[]);
    buffer.extend_from_slice(&(name.len() as u32).to_le_bytes());
    buffer.extend_from_slice(name);
    buffer.extend_from_slice(&profile.version.to_le_bytes());
    push_hash(buffer, &profile.body_hash);
    push_hash(buffer, &profile.schema_ref);
}

fn hash_of(schema: &str, preimage: &[u8]) -> ContentHashRepr {
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    for (slot, byte) in schema_name.iter_mut().zip(schema.as_bytes()) {
        *slot = *byte;
    }
    ContentHashRepr {
        digest: Sha256::digest(preimage).into(),
        schema_name,
        schema_version: 1,
        schema_name_len: schema.len() as u32,
    }
}

/// **`signature_hash`**: SHA-256 over `TGS1`, the two port counts and each port's 180-byte record
/// — `role`, `pair`, `dtype`, `rank`, `min[8]`, `max[8]`, `symbol[8]`, `value_dependent` — inputs
/// then outputs, in list order. `struct_size` and the reserved word are not part of it.
#[must_use]
pub fn graph_signature_hash(
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
) -> ContentHashRepr {
    let mut preimage = Vec::with_capacity(12 + (inputs.len() + outputs.len()) * 180);
    preimage.extend_from_slice(b"TGS1");
    preimage.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    preimage.extend_from_slice(&(outputs.len() as u32).to_le_bytes());
    for port in inputs.iter().chain(outputs) {
        for word in [port.role, port.pair, port.dtype, port.rank] {
            preimage.extend_from_slice(&word.to_le_bytes());
        }
        for bound in port.min.iter().chain(&port.max) {
            preimage.extend_from_slice(&bound.to_le_bytes());
        }
        for symbol in &port.symbol {
            preimage.extend_from_slice(&symbol.to_le_bytes());
        }
        preimage.extend_from_slice(&port.value_dependent.to_le_bytes());
    }
    hash_of(GRAPH_SIGNATURE_SCHEMA, &preimage)
}

/// **`snapshot_hash`**: SHA-256 over `TGL1`, the encoded source artifact hash, its length, the
/// encoded profile and the encoded signature. Seats, `max_requests` and the weights policy are
/// placement, not identity, and are excluded.
#[must_use]
pub fn graph_snapshot_hash(
    source_artifact_hash: &ContentHashRepr,
    source_artifact_length: u64,
    profile: &ProfileRefRepr,
    signature_hash: &ContentHashRepr,
) -> ContentHashRepr {
    let mut preimage = Vec::with_capacity(512);
    preimage.extend_from_slice(b"TGL1");
    push_hash(&mut preimage, source_artifact_hash);
    preimage.extend_from_slice(&source_artifact_length.to_le_bytes());
    push_profile(&mut preimage, profile);
    push_hash(&mut preimage, signature_hash);
    hash_of(GRAPH_SNAPSHOT_SCHEMA, &preimage)
}

/// **The `BeginGraphLoad` frame's fixed bytes**: the opcode (4), the device (16), the load context
/// (96), the artifact hash (72), the artifact's length prefix (8) and the graph-load message
/// (444). Each port adds [`GRAPH_PORT_FRAME_BYTES`]. The `onnx-graph` v1 head cap is the worker
/// frame less this overhead at 32 + 32 ports (grammar §13).
pub const GRAPH_BEGIN_FRAME_FIXED_BYTES: usize = 4 + 16 + 96 + 72 + 8 + 444;
/// One port row inside the `BeginGraphLoad` frame.
pub const GRAPH_PORT_FRAME_BYTES: usize = 192;

/// **The largest artifact a `BeginGraphLoad` with these ports carries in either hosting mode**
/// (ADR-0045: the host applies the worker's frame bound in both modes, so a load that works in
/// process also works through a worker; TF-P02-080 S3, `S2-C20`).
#[must_use]
pub fn graph_artifact_bound(ports: usize) -> usize {
    crate::plugin::bridge::MAX_FRAME_PAYLOAD
        .saturating_sub(GRAPH_BEGIN_FRAME_FIXED_BYTES)
        .saturating_sub(ports.saturating_mul(GRAPH_PORT_FRAME_BYTES))
}

// ---- the host's spellings ----------------------------------------------------------------------

/// **A graph load, as the host spells it**: [`GraphLoadRepr`] with its two port lists as
/// slices, so the bridge never sees a pointer and the in-process arm builds the representation
/// from storage the caller holds for the call.
#[derive(Clone, Copy, Debug)]
pub struct GraphLoad<'a> {
    pub source_artifact_hash: ContentHashRepr,
    pub source_artifact_length: u64,
    pub profile: ProfileRefRepr,
    pub signature_hash: ContentHashRepr,
    pub snapshot_hash: ContentHashRepr,
    pub seats: u32,
    pub max_requests: u32,
    pub weights_on_card_kind: u32,
    pub weights_on_card_value: u64,
    pub inputs: &'a [GraphPortRepr],
    pub outputs: &'a [GraphPortRepr],
}

impl GraphLoad<'_> {
    /// The representation, pointing into the port lists this load borrows.
    #[must_use]
    pub fn repr(&self) -> GraphLoadRepr {
        GraphLoadRepr {
            struct_size: std::mem::size_of::<GraphLoadRepr>(),
            source_artifact_hash: self.source_artifact_hash,
            source_artifact_length: self.source_artifact_length,
            profile: self.profile,
            signature_hash: self.signature_hash,
            snapshot_hash: self.snapshot_hash,
            seats: self.seats,
            max_requests: self.max_requests,
            weights_on_card_kind: self.weights_on_card_kind,
            reserved: 0,
            weights_on_card_value: self.weights_on_card_value,
            inputs: SliceRepr::of(self.inputs),
            outputs: SliceRepr::of(self.outputs),
        }
    }
}

/// **One input tensor of a run**, borrowed: row-major, little-endian, exactly
/// `product(shape) × width` bytes, aligned to the element width.
#[derive(Clone, Copy, Debug)]
pub struct GraphTensor<'a> {
    pub port: u32,
    pub dtype: u32,
    pub rank: u32,
    pub shape: [u64; 8],
    pub bytes: &'a [u8],
}

/// **One output of a run**: the caller's capacity, and — after an `Ok` answer only — the rank,
/// shape and byte count the backend wrote. After a refusal the bytes are unspecified.
#[derive(Debug)]
pub struct GraphOutput<'a> {
    pub port: u32,
    pub dtype: u32,
    pub bytes: &'a mut [u8],
    pub rank: u32,
    pub shape: [u64; 8],
    pub written: u64,
}

/// **One request of a run**: one tensor per input port and one output per output port, both in
/// port order.
#[derive(Debug)]
pub struct GraphRequest<'r, 'a> {
    pub inputs: &'r [GraphTensor<'a>],
    pub outputs: &'r mut [GraphOutput<'a>],
}

/// **What the host keeps of an admitted graph load**: its own copy of every port, the seats and
/// the request bound. Every run is admitted against this copy, never against a descriptor a
/// caller or a backend could change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphLoadRecord {
    pub seats: u32,
    pub max_requests: u32,
    pub inputs: Vec<GraphPortRepr>,
    pub outputs: Vec<GraphPortRepr>,
}

// ---- load admission ----------------------------------------------------------------------------

fn product_bytes(mut extents: impl Iterator<Item = u64>, width: u64) -> Option<u64> {
    extents.try_fold(width, |total, extent| total.checked_mul(extent))
}

/// One of a port's eight dimension slots, read without indexing.
#[derive(Clone, Copy, Debug)]
struct Dimension {
    index: usize,
    min: u64,
    max: u64,
    symbol: u32,
    value_dependent: bool,
}

/// Every one of a port's eight dimension slots, in order, used or not.
fn dimensions(port: &GraphPortRepr) -> impl Iterator<Item = Dimension> + '_ {
    port.min
        .iter()
        .zip(&port.max)
        .zip(&port.symbol)
        .enumerate()
        .map(|(index, ((min, max), symbol))| Dimension {
            index,
            min: *min,
            max: *max,
            symbol: *symbol,
            value_dependent: u32::try_from(index)
                .ok()
                .and_then(|shift| port.value_dependent.checked_shr(shift))
                .is_some_and(|bits| bits & 1 != 0),
        })
}

fn rank_of(port: &GraphPortRepr) -> Option<usize> {
    let rank = usize::try_from(port.rank).ok()?;
    (rank <= GRAPH_MAX_RANK).then_some(rank)
}

/// One port, alone: everything [`admit_graph_ports`] checks that does not need another port.
fn admit_port(port: &GraphPortRepr, output: bool) -> Option<()> {
    if port.struct_size != std::mem::size_of::<GraphPortRepr>() || port.reserved != 0 {
        return None;
    }
    let legal_role = if output {
        matches!(port.role, GRAPH_ROLE_DATA | GRAPH_ROLE_STATE_OUT)
    } else {
        matches!(port.role, GRAPH_ROLE_DATA | GRAPH_ROLE_STATE_IN)
    };
    if !legal_role || (port.role == GRAPH_ROLE_DATA && port.pair != 0) {
        return None;
    }
    let width = graph_dtype_width(port.dtype)?;
    let rank = rank_of(port)?;
    for dimension in dimensions(port) {
        if dimension.index < rank {
            if dimension.min > dimension.max {
                return None;
            }
        } else if dimension.min != 0
            || dimension.max != 0
            || dimension.symbol != 0
            || dimension.value_dependent
        {
            return None;
        }
    }
    // Value-dependent dimensions: outputs only, below the rank (checked above), carrying no symbol,
    // and never on a state port.
    if port.value_dependent != 0 {
        if !output || port.role != GRAPH_ROLE_DATA || port.value_dependent >> GRAPH_MAX_RANK != 0 {
            return None;
        }
        if dimensions(port).any(|dimension| dimension.value_dependent && dimension.symbol != 0) {
            return None;
        }
    }
    // One tensor at its `max` bounds must fit one frame.
    let largest = product_bytes(port.max.iter().take(rank).copied(), width)?;
    (largest <= crate::plugin::bridge::MAX_FRAME_PAYLOAD as u64).then_some(())
}

/// **The two port lists of a load** (ADR-0045, refusals step 4, per port): each port alone, then
/// every state pair symmetric and alike, then every symbol carrying one `[min, max]`.
pub fn admit_graph_ports(
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if !(1..=GRAPH_MAX_PORTS).contains(&inputs.len())
        || !(1..=GRAPH_MAX_PORTS).contains(&outputs.len())
    {
        return Err(malformed());
    }
    for port in inputs {
        admit_port(port, false).ok_or_else(malformed)?;
    }
    for port in outputs {
        admit_port(port, true).ok_or_else(malformed)?;
    }
    // A state pair names its partner in the other list, the partner names it back, and the two
    // are the same tensor: dtype, rank, bounds and symbols.
    for (lists, own_role, other_role) in [
        ((inputs, outputs), GRAPH_ROLE_STATE_IN, GRAPH_ROLE_STATE_OUT),
        ((outputs, inputs), GRAPH_ROLE_STATE_OUT, GRAPH_ROLE_STATE_IN),
    ] {
        let (own, other) = lists;
        for (index, port) in own.iter().enumerate() {
            if port.role != own_role {
                continue;
            }
            let partner = usize::try_from(port.pair)
                .ok()
                .and_then(|pair| other.get(pair))
                .ok_or_else(malformed)?;
            if partner.role != other_role
                || usize::try_from(partner.pair).ok() != Some(index)
                || partner.dtype != port.dtype
                || partner.rank != port.rank
                || partner.min != port.min
                || partner.max != port.max
                || partner.symbol != port.symbol
            {
                return Err(malformed());
            }
        }
    }
    // Every dimension carrying one symbol declares one `[min, max]`, across every port.
    let mut bounds: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
    for port in inputs.iter().chain(outputs) {
        let rank = rank_of(port).ok_or_else(malformed)?;
        for dimension in dimensions(port).take(rank) {
            if dimension.symbol == 0 {
                continue;
            }
            let bound = (dimension.min, dimension.max);
            if *bounds.entry(dimension.symbol).or_insert(bound) != bound {
                return Err(malformed());
            }
        }
    }
    Ok(())
}

/// **A whole `begin_graph_load` request** (ADR-0045, refusals step 4): the profile, the seats and
/// request bound, the weights policy, the ports, and both identity hashes equal to the host's own
/// recomputation. Answers the record every later run is admitted against.
pub fn admit_graph_load(
    load: &GraphLoad<'_>,
    function: GroupFunction,
) -> PluginResult<GraphLoadRecord> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    load.profile.admit().map_err(|_| malformed())?;
    for hash in [
        load.source_artifact_hash,
        load.signature_hash,
        load.snapshot_hash,
    ] {
        hash.to_hash().map_err(|_| malformed())?;
    }
    if load.source_artifact_length == 0
        || !(1..=GRAPH_MAX_SEATS).contains(&load.seats)
        || !(1..=GRAPH_MAX_REQUESTS).contains(&load.max_requests)
        || load.weights_on_card_kind > WorkspacePolicyRepr::WEIGHTS_AT_MOST
        || ((load.weights_on_card_kind == WorkspacePolicyRepr::WEIGHTS_AT_MOST)
            != (load.weights_on_card_value != 0))
    {
        return Err(malformed());
    }
    admit_graph_ports(load.inputs, load.outputs, function)?;
    let signature = graph_signature_hash(load.inputs, load.outputs);
    if signature != load.signature_hash
        || graph_snapshot_hash(
            &load.source_artifact_hash,
            load.source_artifact_length,
            &load.profile,
            &signature,
        ) != load.snapshot_hash
    {
        return Err(malformed());
    }
    Ok(GraphLoadRecord {
        seats: load.seats,
        max_requests: load.max_requests,
        inputs: load.inputs.to_vec(),
        outputs: load.outputs.to_vec(),
    })
}

/// **The answer of `begin_graph_load`** (ADR-0045): its size, non-null handles, a non-zero arena
/// whose product with the seats does not overflow, and a zero reserved word.
pub fn admit_graph_load_answer(
    answer: &crate::plugin::repr::GraphLoadAnswerRepr,
    seats: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    if answer.struct_size != std::mem::size_of::<crate::plugin::repr::GraphLoadAnswerRepr>()
        || answer.load.is_null()
        || answer.workspace.is_null()
        || answer.arena_bytes_per_seat == 0
        || answer.reserved != 0
        || answer
            .arena_bytes_per_seat
            .checked_mul(u64::from(seats))
            .is_none()
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **The arena a `set_precision_plan` answers** (ABI 69, ADR-0013 amendment of 2026-12-02 on the graph arena after the
/// plan): for a graph load of `graph_seats` seats, the bytes one seat's arena takes under the plan, non-zero and whose
/// product with the seats does not overflow, as the begin's answer is admitted; for any other load (`None`), zero.
///
/// # Errors
/// `MalformedBuffer` for an answer that breaks either rule.
pub fn admit_planned_arena(
    arena_bytes_per_seat: u64,
    graph_seats: Option<u32>,
    function: GroupFunction,
) -> PluginResult<()> {
    let admitted = match graph_seats {
        Some(seats) => {
            arena_bytes_per_seat != 0
                && arena_bytes_per_seat.checked_mul(u64::from(seats)).is_some()
        }
        None => arena_bytes_per_seat == 0,
    };
    if admitted {
        Ok(())
    } else {
        Err(PluginRefusal::MalformedBuffer { function })
    }
}

// ---- run admission -----------------------------------------------------------------------------

/// **The symbols one request binds, without allocating** (S4d E2 review): at most eight dimensions
/// on each of at most [`GRAPH_MAX_PORTS`] ports, so a fixed array holds every binding and a run's
/// admission allocates nothing for its symbols.
struct SymbolValues {
    entries: [(u32, u64); GRAPH_MAX_PORTS * 8],
    len: usize,
}

impl SymbolValues {
    const fn new() -> Self {
        Self {
            entries: [(0, 0); GRAPH_MAX_PORTS * 8],
            len: 0,
        }
    }

    fn get(&self, symbol: u32) -> Option<u64> {
        self.entries
            .get(..self.len)?
            .iter()
            .find(|(bound, _)| *bound == symbol)
            .map(|(_, value)| *value)
    }

    /// The value `symbol` is bound to, binding it to `value` first if it is not; `None` when a new
    /// binding finds the array full.
    fn bind(&mut self, symbol: u32, value: u64) -> Option<u64> {
        if let Some(bound) = self.get(symbol) {
            return Some(bound);
        }
        *self.entries.get_mut(self.len)? = (symbol, value);
        self.len += 1;
        Some(value)
    }
}

/// The value every symbol takes in one request's inputs, or `None` when two input dimensions that
/// share a symbol disagree.
fn input_symbols(record: &GraphLoadRecord, inputs: &[GraphTensor<'_>]) -> Option<SymbolValues> {
    let mut values = SymbolValues::new();
    for (port, tensor) in record.inputs.iter().zip(inputs) {
        for (dimension, extent) in dimensions(port).zip(&tensor.shape).take(rank_of(port)?) {
            if dimension.symbol != 0 && values.bind(dimension.symbol, *extent)? != *extent {
                return None;
            }
        }
    }
    Some(values)
}

/// The least bytes an output port can take for one request, as far as the host can compute it:
/// `max` on a value-dependent dimension, the value a symbol took in the inputs, `max` on a static
/// dimension, and `min` on any other. The backend holds the exact extent against the capacity.
fn least_output_bytes(port: &GraphPortRepr, symbols: &SymbolValues) -> Option<u64> {
    let rank = rank_of(port)?;
    let width = graph_dtype_width(port.dtype)?;
    product_bytes(
        dimensions(port).take(rank).map(|dimension| {
            let symbol = dimension.symbol;
            if dimension.value_dependent {
                dimension.max
            } else if let Some(value) = (symbol != 0).then(|| symbols.get(symbol)).flatten() {
                value
            } else if dimension.min == dimension.max {
                dimension.max
            } else {
                dimension.min
            }
        }),
        width,
    )
}

/// Refuses when any output range overlaps an input or another output, within or across requests.
/// Inputs may overlap each other. Ranges are `[start, start + len)`; empty ones overlap nothing.
fn admit_no_overlap(ranges: &mut [(usize, usize, bool)]) -> bool {
    ranges.sort_unstable_by_key(|(start, _, _)| *start);
    let (mut input_end, mut output_end) = (0_usize, 0_usize);
    for (start, end, output) in ranges.iter() {
        if *start < output_end || (*output && *start < input_end) {
            return false;
        }
        if *output {
            output_end = output_end.max(*end);
        } else {
            input_end = input_end.max(*end);
        }
    }
    true
}

/// **A whole `run_graph` request, before the call** (ADR-0045, refusals step 5 after the seat):
/// the request count, one tensor per port in port order with matching `port`, `dtype` and `rank`,
/// shapes within bounds and equal symbols equal, exact input lengths, element-aligned pointers,
/// capacities at least the host's computable bound, and no output overlapping anything.
pub fn admit_graph_run(
    record: &GraphLoadRecord,
    requests: &[GraphRequest<'_, '_>],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if requests.is_empty() || requests.len() > record.max_requests as usize {
        return Err(malformed());
    }
    // Every tensor's range, reserved once at its exact count (S4d E2 review): the vector never
    // grows, so its bytes are what `run_graph_host_bookkeeping` says.
    let mut ranges: Vec<(usize, usize, bool)> = Vec::new();
    let count = requests
        .len()
        .checked_mul(record.inputs.len() + record.outputs.len())
        .ok_or_else(malformed)?;
    ranges.try_reserve_exact(count).map_err(|_| malformed())?;
    for request in requests {
        if request.inputs.len() != record.inputs.len()
            || request.outputs.len() != record.outputs.len()
        {
            return Err(malformed());
        }
        for (index, (port, tensor)) in record.inputs.iter().zip(request.inputs).enumerate() {
            let rank = rank_of(port).ok_or_else(malformed)?;
            let width = graph_dtype_width(port.dtype).ok_or_else(malformed)?;
            if tensor.port as usize != index
                || tensor.dtype != port.dtype
                || tensor.rank != port.rank
            {
                return Err(malformed());
            }
            for (dimension, extent) in dimensions(port).zip(&tensor.shape) {
                let inside = if dimension.index < rank {
                    (dimension.min..=dimension.max).contains(extent)
                } else {
                    *extent == 0
                };
                if !inside {
                    return Err(malformed());
                }
            }
            let length = product_bytes(tensor.shape.iter().take(rank).copied(), width)
                .ok_or_else(malformed)?;
            if tensor.bytes.len() as u64 != length {
                return Err(malformed());
            }
            if !tensor.bytes.is_empty() {
                let start = tensor.bytes.as_ptr() as usize;
                if !start.is_multiple_of(width as usize) {
                    return Err(malformed());
                }
                ranges.push((start, start.saturating_add(tensor.bytes.len()), false));
            }
        }
        let symbols = input_symbols(record, request.inputs).ok_or_else(malformed)?;
        for (index, (port, output)) in record
            .outputs
            .iter()
            .zip(request.outputs.iter())
            .enumerate()
        {
            let width = graph_dtype_width(port.dtype).ok_or_else(malformed)?;
            if output.port as usize != index || output.dtype != port.dtype {
                return Err(malformed());
            }
            let least = least_output_bytes(port, &symbols).ok_or_else(malformed)?;
            if (output.bytes.len() as u64) < least {
                return Err(malformed());
            }
            if !output.bytes.is_empty() {
                let start = output.bytes.as_ptr() as usize;
                if !start.is_multiple_of(width as usize) {
                    return Err(malformed());
                }
                ranges.push((start, start.saturating_add(output.bytes.len()), true));
            }
        }
    }
    if !admit_no_overlap(&mut ranges) {
        return Err(malformed());
    }
    Ok(())
}

/// **What one output answered**: the three words the host reads back from the descriptor it lent,
/// and nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphAnswer {
    pub rank: u32,
    pub shape: [u64; 8],
    pub written: u64,
}

/// **One `Ok` answer, after the call** (ADR-0045 "The host trusts only its own copies"): per
/// output, `rank` equal to the port's, dimensions past it zero, every dimension within its bound,
/// symbols agreeing with the inputs and across outputs, and `written` exactly
/// `product(shape) × width` and within the capacity the host retained. A violation is a backend
/// fault: the caller refuses the answer and fences.
pub fn admit_graph_answer(
    record: &GraphLoadRecord,
    inputs: &[&[GraphTensor<'_>]],
    capacities: &[Vec<u64>],
    answers: &[Vec<GraphAnswer>],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if inputs.len() != answers.len() || capacities.len() != answers.len() {
        return Err(malformed());
    }
    for ((request_inputs, request_capacities), request_answers) in
        inputs.iter().zip(capacities).zip(answers)
    {
        if request_answers.len() != record.outputs.len()
            || request_capacities.len() != record.outputs.len()
        {
            return Err(malformed());
        }
        let symbols = input_symbols(record, request_inputs).ok_or_else(malformed)?;
        let mut output_symbols = SymbolValues::new();
        for ((port, capacity), answer) in record
            .outputs
            .iter()
            .zip(request_capacities)
            .zip(request_answers)
        {
            let rank = rank_of(port).ok_or_else(malformed)?;
            let width = graph_dtype_width(port.dtype).ok_or_else(malformed)?;
            if answer.rank != port.rank {
                return Err(malformed());
            }
            for (dimension, extent) in dimensions(port).zip(&answer.shape) {
                let extent = *extent;
                if dimension.index >= rank {
                    if extent != 0 {
                        return Err(malformed());
                    }
                    continue;
                }
                if !(dimension.min..=dimension.max).contains(&extent) {
                    return Err(malformed());
                }
                if dimension.symbol == 0 {
                    continue;
                }
                let expected = match symbols.get(dimension.symbol) {
                    Some(value) => value,
                    None => output_symbols
                        .bind(dimension.symbol, extent)
                        .ok_or_else(malformed)?,
                };
                if extent != expected {
                    return Err(malformed());
                }
            }
            let bytes = product_bytes(answer.shape.iter().take(rank).copied(), width)
                .ok_or_else(malformed)?;
            if answer.written != bytes || answer.written > *capacity {
                return Err(malformed());
            }
        }
    }
    Ok(())
}

/// **What crosses a frame for one request**: each input's byte length and each output's
/// capacity, in port order. The transport bounds are computed from these alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunGraphSizes {
    pub inputs: Vec<u64>,
    pub capacities: Vec<u64>,
}

/// The sizes of every request of a run.
#[must_use]
pub fn run_graph_sizes(requests: &[GraphRequest<'_, '_>]) -> Vec<RunGraphSizes> {
    requests
        .iter()
        .map(|request| RunGraphSizes {
            inputs: request
                .inputs
                .iter()
                .map(|tensor| tensor.bytes.len() as u64)
                .collect(),
            capacities: request
                .outputs
                .iter()
                .map(|output| output.bytes.len() as u64)
                .collect(),
        })
        .collect()
}

/// **Both transport bounds of a run** (ADR-0045 "The transport cap"), the same in both hosting
/// modes: the request with its input bytes, and the reply at the outputs' capacities.
pub fn admit_graph_transport(sizes: &[RunGraphSizes], function: GroupFunction) -> PluginResult<()> {
    if !crate::plugin::bridge::run_graph_request_fits(sizes)
        || !crate::plugin::bridge::run_graph_reply_fits(sizes)
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **The host bytes a run's transport stages in this hosting mode** (S4d E2), owned by the
/// bridge client and computed from its own arithmetic: through a worker, the request frame or the
/// reply frame at the outputs' capacities, whichever is larger, plus the client's per-request and
/// per-output bookkeeping; in process, nothing (the plugin is lent the caller's buffers). A caller
/// funds this before the run allocates. `None` on overflow.
#[must_use]
pub fn run_graph_host_staging(
    hosting: crate::plugin::hosting::HostingMode,
    sizes: &[RunGraphSizes],
) -> Option<u64> {
    match hosting {
        crate::plugin::hosting::HostingMode::InProcess => Some(0),
        crate::plugin::hosting::HostingMode::WorkerProcess => {
            crate::plugin::bridge::run_graph_host_staging(sizes)
        }
    }
}

/// **Every host byte a run's adapter allocates besides its transport frames** (S4d E2 review),
/// from exact type sizes, for a graph of `inputs` and `outputs` ports and the run `sizes`. Both
/// modes: the adapter's clone of the load record, the admission's tensor ranges (reserved at
/// their exact count; the symbols use no heap) and the run's sizes. In process also the
/// descriptors the plugin is lent, the retained capacities, the read-back answers and the input
/// list. (Through a worker the client's answers, capacities and input list are in
/// [`run_graph_host_staging`].) Summed, though not all live at once. `None` on overflow.
#[must_use]
pub fn run_graph_host_bookkeeping(
    hosting: crate::plugin::hosting::HostingMode,
    inputs: usize,
    outputs: usize,
    sizes: &[RunGraphSizes],
) -> Option<u64> {
    use std::mem::size_of;
    let size = |bytes: usize| bytes as u64;
    let requests = sizes.len() as u64;
    let tensors = sizes.iter().try_fold(0_u64, |total, request| {
        total.checked_add((request.inputs.len() + request.capacities.len()) as u64)
    })?;
    let (input_count, output_count) =
        sizes.iter().try_fold((0_u64, 0_u64), |(i, o), request| {
            Some((
                i.checked_add(request.inputs.len() as u64)?,
                o.checked_add(request.capacities.len() as u64)?,
            ))
        })?;
    let record = ((inputs + outputs) as u64).checked_mul(size(size_of::<GraphPortRepr>()))?;
    let ranges = requests
        .checked_mul((inputs + outputs) as u64)?
        .checked_mul(size(size_of::<(usize, usize, bool)>()))?;
    let run_sizes = requests
        .checked_mul(size(size_of::<RunGraphSizes>()))?
        .checked_add(tensors.checked_mul(8)?)?;
    let common = record.checked_add(ranges)?.checked_add(run_sizes)?;
    match hosting {
        crate::plugin::hosting::HostingMode::WorkerProcess => Some(common),
        crate::plugin::hosting::HostingMode::InProcess => {
            let per_request = size(
                4 * size_of::<Vec<u64>>()
                    + size_of::<crate::plugin::repr::GraphRequestRepr>()
                    + size_of::<&[GraphTensor<'static>]>(),
            );
            let per_input = size(size_of::<GraphTensorRepr>());
            let per_output =
                size(size_of::<GraphOutputRepr>() + size_of::<u64>() + size_of::<GraphAnswer>());
            common
                .checked_add(requests.checked_mul(per_request)?)?
                .checked_add(input_count.checked_mul(per_input)?)?
                .checked_add(output_count.checked_mul(per_output)?)
        }
    }
}

/// **The host bytes a graph load's transport stages in this hosting mode** (S4d E2): through a
/// worker, the `BeginGraphLoad` frame for an `artifact`-byte head with `ports` ports or the
/// `WriteModelChunk` frame of the load's `largest_chunk`, whichever is larger; in process,
/// nothing (both words are lent the caller's bytes). `None` on overflow.
#[must_use]
pub fn graph_load_host_staging(
    hosting: crate::plugin::hosting::HostingMode,
    artifact: u64,
    ports: u64,
    largest_chunk: u64,
) -> Option<u64> {
    match hosting {
        crate::plugin::hosting::HostingMode::InProcess => Some(0),
        crate::plugin::hosting::HostingMode::WorkerProcess => {
            crate::plugin::bridge::graph_load_host_staging(artifact, ports, largest_chunk)
        }
    }
}

/// **Byte storage aligned to eight**: a tensor's bytes held in 64-bit words, so its start is
/// aligned to every admitted dtype's width (ADR-0045 "Aligned storage"). The worker decodes every
/// input into one and prepares every output in one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorStorage {
    words: Vec<u64>,
    length: usize,
}

impl TensorStorage {
    /// `length` zero bytes, or a refusal when the storage cannot be reserved.
    pub fn zeroed(length: usize, function: GroupFunction) -> PluginResult<Self> {
        let words = length.div_ceil(8);
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(words)
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        storage.resize(words, 0);
        Ok(Self {
            words: storage,
            length,
        })
    }

    /// A copy of `bytes` in aligned storage.
    pub fn copied(bytes: &[u8], function: GroupFunction) -> PluginResult<Self> {
        let mut aligned = Self::zeroed(bytes.len(), function)?;
        aligned.as_bytes_mut().copy_from_slice(bytes);
        Ok(aligned)
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        crate::plugin::ffi::u64_words_as_bytes(&self.words)
            .get(..self.length)
            .unwrap_or(&[])
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let length = self.length;
        crate::plugin::ffi::u64_words_as_bytes_mut(&mut self.words)
            .get_mut(..length)
            .unwrap_or(&mut [])
    }
}

/// The representation of one input tensor, pointing into the bytes it borrows.
#[must_use]
pub fn tensor_repr(tensor: &GraphTensor<'_>) -> GraphTensorRepr {
    GraphTensorRepr {
        struct_size: std::mem::size_of::<GraphTensorRepr>(),
        port: tensor.port,
        dtype: tensor.dtype,
        rank: tensor.rank,
        reserved: 0,
        shape: tensor.shape,
        bytes: SliceRepr::of(tensor.bytes),
    }
}

/// The representation of one output, pointing into the capacity it borrows, with the three
/// answered words zero.
#[must_use]
pub fn output_repr(output: &mut GraphOutput<'_>) -> GraphOutputRepr {
    GraphOutputRepr {
        struct_size: std::mem::size_of::<GraphOutputRepr>(),
        port: output.port,
        dtype: output.dtype,
        rank: 0,
        reserved: 0,
        shape: [0; 8],
        bytes: MutSliceRepr::of(output.bytes),
        written: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A data port of `f32` with these bounds and symbols.
    pub(crate) fn port(role: u32, pair: u32, bounds: &[(u64, u64, u32)]) -> GraphPortRepr {
        let mut port = GraphPortRepr {
            struct_size: std::mem::size_of::<GraphPortRepr>(),
            role,
            pair,
            dtype: GRAPH_DTYPE_F32,
            rank: bounds.len() as u32,
            min: [0; 8],
            max: [0; 8],
            symbol: [0; 8],
            value_dependent: 0,
            reserved: 0,
        };
        for (dimension, (min, max, symbol)) in bounds.iter().enumerate() {
            port.min[dimension] = *min;
            port.max[dimension] = *max;
            port.symbol[dimension] = *symbol;
        }
        port
    }

    /// **The admitted dtype codes are the registry's `RowMajor` codes** of the twelve identities
    /// ADR-0045 lists, and nothing else is one: no fixed code, no odd code, no sub-byte identity.
    #[test]
    fn the_admitted_dtypes_are_the_listed_registry_codes() {
        let expected = [
            (64, 8),
            (66, 4),
            (68, 2),
            (70, 2),
            (80, 4),
            (82, 1),
            (96, 2),
            (98, 8),
            (100, 1),
            (102, 2),
            (104, 4),
            (106, 8),
        ];
        for (code, width) in expected {
            assert_eq!(graph_dtype_width(code), Some(width), "code {code}");
        }
        let admitted = (0..1024).filter(|code| graph_dtype_width(*code).is_some());
        assert_eq!(admitted.count(), expected.len());
        for refused in [0, 1, 2, 8, 9, 63, 65, 67, 84, 120, 121] {
            assert_eq!(graph_dtype_width(refused), None, "code {refused}");
        }
        assert_eq!(graph_dtype_width(GRAPH_DTYPE_F32), Some(4));
        assert_eq!(graph_dtype_width(GRAPH_DTYPE_I64), Some(8));
    }

    /// **The signature preimage is the ADR's**, pinned by a digest computed outside this code:
    /// Python `hashlib.sha256` over `TGS1`, the counts and each port's 180-byte record, for one
    /// input `f32[s ∈ 1..=4, 3]` with symbol 7 and one output of the same bounds.
    #[test]
    fn the_signature_hash_has_the_canonical_preimage() {
        let input = port(GRAPH_ROLE_DATA, 0, &[(1, 4, 7), (3, 3, 0)]);
        let hash = graph_signature_hash(&[input], &[input]);
        assert_eq!(&hash.schema_name[..22], GRAPH_SIGNATURE_SCHEMA.as_bytes());
        assert_eq!(hash.schema_version, 1);
        assert_eq!(
            hash.digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            SIGNATURE_DIGEST
        );
        // Every field of the record moves the digest; `struct_size` and `reserved` do not.
        let mut moved = input;
        moved.value_dependent = 1;
        assert_ne!(graph_signature_hash(&[input], &[moved]), hash);
        let mut sized = input;
        sized.struct_size = 0;
        sized.reserved = 9;
        assert_eq!(graph_signature_hash(&[sized], &[sized]), hash);
    }

    /// The digest of [`the_signature_hash_has_the_canonical_preimage`]'s ports, from Python.
    const SIGNATURE_DIGEST: &str =
        "da764fd75917acd8a20c37d1990be69ae2e40277f243d6f0c1f94edf05449896";

    /// **Overlap**: an output may not overlap an input or another output; inputs may overlap.
    #[test]
    fn an_output_overlapping_anything_is_refused_and_inputs_may_overlap() {
        assert!(admit_no_overlap(&mut [(0, 8, false), (4, 12, false)]));
        assert!(admit_no_overlap(&mut [(0, 8, false), (8, 16, true)]));
        assert!(!admit_no_overlap(&mut [(0, 8, false), (4, 12, true)]));
        assert!(!admit_no_overlap(&mut [(4, 12, true), (0, 8, false)]));
        assert!(!admit_no_overlap(&mut [(0, 8, true), (7, 9, true)]));
        assert!(!admit_no_overlap(&mut [(0, 100, true), (10, 20, false)]));
    }
}
