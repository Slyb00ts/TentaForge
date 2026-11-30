// =============================================================================
// File: graph_words.rs
// Description: ABI 18 group 21 and the group-13 words a graph load uses, on Metal (ADR-0045): `begin_graph_load`, the verified weight writes, the seal that allocates each seat's arena, the releases, and `run_graph`.
// Example: let answer = backend.begin_graph(device, &context, &hash, bytes, &load, &inputs, &outputs)?;
// =============================================================================

//! **The order of a load is the contract's** (6.2): sizes and ranges, the profile, the artifact's
//! identity and the snapshot, the parse, the signature, admission, the plan, then the memory,
//! charged against the graph class before anything is allocated, and only then the weights span.
//! The seats' arenas are allocated at the seal; a device that cannot give one answers `BUSY` and
//! the charge stays until the load is aborted or released. A run holds the backend's lock for its
//! duration (one memory, one queue: the dispatches of two runs would not overlap anyway).

use super::{AppleBackend, AppleRefusal};
use crate::graph_host::{
    APPLE_GRAPH_CLASS_CAP, MetalGraphError, MetalGraphLoad, MetalOutputAnswer, MetalRequestIo,
    answers, capability_row, check_request, chunk_hash_of, hash_repr, page_charged, port_repr,
    profile_of, profile_version, weight_offsets,
};
use crate::platform;
use std::sync::Arc;
use tenta_device::plugin::graph::{graph_signature_hash, graph_snapshot_hash};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, GraphLoadAnswerRepr, GraphLoadRepr, GraphPortRepr,
    ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
    ProfileRefRepr, SeatContextRepr, WorkspaceHandle,
};
use tenta_execution_artifact::{
    ExecutionManifest, LeafLedger, OnnxGraphParseLimits, decode_onnx_graph_head,
    onnx_graph_identity,
};
use tenta_schedule::graph::{GPU_F32_REALIZATIONS, admit, fuse_views};

type GraphResult<T> = Result<T, MetalGraphError>;

impl AppleBackend {
    /// Whether a load handle is a graph load of this backend.
    pub(crate) fn is_graph_load(&self, load: ModelLoadHandle) -> bool {
        self.graphs.is_load(load.0.raw)
    }

    /// Whether a model handle is a graph model of this backend.
    pub(crate) fn is_graph_model(&self, model: ModelHandle) -> bool {
        self.graphs.is_model(model.0.raw)
    }

    /// Whether a workspace handle is a graph workspace of this backend.
    pub(crate) fn is_graph_workspace(&self, workspace: WorkspaceHandle) -> bool {
        self.graphs.is_workspace(workspace.0.raw)
    }

    /// **`get_model_load_capability`** for an `onnx-graph` profile this backend runs.
    pub(crate) fn graph_capability(
        &self,
        device: DeviceHandle,
        requested: &ProfileRefRepr,
    ) -> GraphResult<Option<ModelArtifactLoadCapabilityRepr>> {
        self.admit_call(GroupFunction::GetModelLoadCapability)?;
        let Some(version) = profile_version(requested) else {
            return Ok(None);
        };
        self.device_raw(device)?;
        capability_row(version).map(Some)
    }

    /// **`begin_graph_load`** (contract 6.2), steps 1 to 9.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_graph(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        artifact_hash: &ContentHashRepr,
        artifact_bytes: &[u8],
        load: &GraphLoadRepr,
        inputs: &[GraphPortRepr],
        outputs: &[GraphPortRepr],
    ) -> GraphResult<GraphLoadAnswerRepr> {
        let device_raw = self.model_context(device, context, GroupFunction::BeginGraphLoad)?;
        // 1. Sizes, reserved words, ranges.
        if load.struct_size != std::mem::size_of::<GraphLoadRepr>()
            || load.reserved != 0
            || !(1..=tenta_device::plugin::graph::GRAPH_MAX_SEATS).contains(&load.seats)
            || !(1..=tenta_device::plugin::graph::GRAPH_MAX_REQUESTS).contains(&load.max_requests)
            || inputs.iter().chain(outputs).any(|port| {
                port.struct_size != std::mem::size_of::<GraphPortRepr>() || port.reserved != 0
            })
        {
            return Err(MetalGraphError::Invalid("graph load"));
        }
        // 2. The profile.
        let version =
            profile_version(&load.profile).ok_or(MetalGraphError::Unsupported("profile"))?;
        let (descriptor, own) = profile_of(version)?;
        if load.profile != own {
            return Err(MetalGraphError::Unsupported("profile"));
        }
        // 3. The artifact's identity and the snapshot, recomputed here.
        let identity = hash_repr(
            &onnx_graph_identity(artifact_bytes)
                .map_err(|_| MetalGraphError::Invalid("identity"))?,
        )?;
        if *artifact_hash != identity
            || load.source_artifact_hash != identity
            || load.source_artifact_length != artifact_bytes.len() as u64
        {
            return Err(MetalGraphError::Invalid("artifact identity"));
        }
        let signature = graph_signature_hash(inputs, outputs);
        if signature != load.signature_hash
            || graph_snapshot_hash(&identity, load.source_artifact_length, &own, &signature)
                != load.snapshot_hash
        {
            return Err(MetalGraphError::Invalid("snapshot"));
        }
        // 4. The parse (any parse refusal is INVALID).
        let (head, _) =
            decode_onnx_graph_head(artifact_bytes, &descriptor, &OnnxGraphParseLimits::FIXED)
                .map_err(|_| MetalGraphError::Invalid("parse"))?;
        // 5. The received ports are the head's ports.
        let head_inputs: Vec<GraphPortRepr> = head.inputs.iter().map(port_repr).collect();
        let head_outputs: Vec<GraphPortRepr> =
            head.outputs.iter().map(|(row, _)| port_repr(row)).collect();
        if hash_repr(&head.signature)? != signature
            || graph_signature_hash(&head_inputs, &head_outputs) != signature
        {
            return Err(MetalGraphError::Invalid("signature"));
        }
        // 6. Admission, 7. the plan (one dispatch a node).
        let program = admit(version, &head, &GPU_F32_REALIZATIONS, load.max_requests)
            .map_err(MetalGraphError::Admission)?;
        // Reshape, Squeeze, Unsqueeze and Identity give their operand's bytes under another shape: no dispatch.
        let fused = fuse_views(&program).map_err(MetalGraphError::Admission)?;
        let manifest = ExecutionManifest::decode(&head.manifest)
            .map_err(|_| MetalGraphError::Invalid("manifest"))?;
        let ledger =
            LeafLedger::of_span(&manifest, 0).map_err(|_| MetalGraphError::Invalid("manifest"))?;
        let offsets = weight_offsets(&head, &manifest)?;
        let root = manifest
            .spans
            .iter()
            .find(|span| span.ordinal == 0)
            .map(|span| span.hash.clone());
        // 8. Memory, charged before it is taken.
        let page = platform::page_bytes().unwrap_or(16_384);
        let span = ledger.span_length();
        let arena = page_charged(fused.arena.arena_bytes_per_seat.max(16), page)
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        let reserved_weights =
            page_charged(span.max(16), page).ok_or(MetalGraphError::Unsupported("budget"))?;
        let reserved_arenas = arena
            .checked_mul(u64::from(load.seats))
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        let demand = reserved_weights
            .checked_add(reserved_arenas)
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        if demand > APPLE_GRAPH_CLASS_CAP {
            return Err(MetalGraphError::Unsupported(
                "ArenaCap: the graph class can never hold this load",
            ));
        }
        let record = self
            .devices
            .get(&device_raw)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        let size = usize::try_from(span.max(16)).map_err(|_| MetalGraphError::Busy("span"))?;
        // **the whole load is promised by the device's ledger before anything is taken** (ADR-0069 step 2a): its span
        // and its seats' arenas under the graph class's one cap a device and the device's room; the span is taken
        // off the promise now, the arenas at the seal
        let mut promise =
            record.device.promise_graph(demand).map_err(|shortfall| {
                match graph_short(&shortfall) {
                    MetalGraphError::Backend(refusal) => {
                        MetalGraphError::Backend(record.device.named(refusal))
                    }
                    other => other,
                }
            })?;
        let weights = record
            .device
            .allocate_promised(&mut promise, size)
            .map_err(|_| MetalGraphError::Busy("the weights span could not be allocated"))?;
        let (raw, generation) = self.raw();
        let (workspace, _) = self.raw();
        self.graphs.workspaces.insert(workspace, raw);
        self.graphs.loads.insert(
            raw,
            MetalGraphLoad {
                device: device_raw,
                security: context.security,
                incarnation: context.device_incarnation,
                workspace,
                model: None,
                program: Arc::new(program),
                fused: Arc::new(fused),
                seats: load.seats,
                max_requests: load.max_requests,
                arena,
                weights: Some(Arc::new(std::sync::Mutex::new(weights))),
                root,
                written: false,
                shared: false,
                weight_offsets: offsets,
                ledger,
                sealed: false,
                slots: (0..load.seats).map(|_| None).collect(),
                kept: crate::platform::PlatformKeptRun::default(),
                promise: Some(promise),
                model_released: false,
                workspace_released: false,
            },
        );
        Ok(GraphLoadAnswerRepr {
            struct_size: std::mem::size_of::<GraphLoadAnswerRepr>(),
            load: ModelLoadHandle::new(raw, generation),
            workspace: WorkspaceHandle::new(workspace, generation),
            arena_bytes_per_seat: arena,
            reserved: 0,
        })
    }

    fn graph_of_load(
        &self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> GraphResult<u64> {
        self.admit_context(context, function)?;
        self.fence(load.generation())?;
        let record = self
            .graphs
            .loads
            .get(&load.0.raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        if record.security != context.security || record.incarnation != context.device_incarnation {
            return Err(MetalGraphError::Denied);
        }
        Ok(load.0.raw)
    }

    /// **`write_model_chunk`** for a graph load (contract 6.3): component 0 only, each leaf
    /// verified against the manifest before it is copied into the span.
    pub(crate) fn write_graph_chunk(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHashRepr,
    ) -> GraphResult<()> {
        let raw = self.graph_of_load(load, context, GroupFunction::WriteModelChunk)?;
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        if record.sealed {
            return Err(MetalGraphError::Invalid("the load is sealed"));
        }
        if component != 0 {
            return Err(MetalGraphError::Invalid(
                "an onnx-graph load has only component 0",
            ));
        }
        if bytes.len() as u64 > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES {
            return Err(MetalGraphError::Invalid("chunk past 16 MiB"));
        }
        let range = record
            .ledger
            .locate(offset, bytes.len() as u64)
            .map_err(MetalGraphError::Leaf)?;
        let chunk_hash = chunk_hash_of(hash)?;
        record
            .ledger
            .verify(range, bytes, &chunk_hash)
            .map_err(MetalGraphError::Leaf)?;
        let start = usize::try_from(offset).map_err(|_| MetalGraphError::Invalid("offset"))?;
        // A load that shares another's span has its chunk verified above and not written: a
        // running kernel never sees the bytes of a span it reads rewritten (ABI 39).
        if !record.shared {
            record
                .weights
                .as_ref()
                .ok_or(MetalGraphError::Invalid("the span is released"))?
                .lock()
                .map_err(|_| MetalGraphError::Busy("the span is poisoned"))?
                .bytes_mut()
                .get_mut(start..start + bytes.len())
                .ok_or(MetalGraphError::Invalid("range"))?
                .copy_from_slice(bytes);
        }
        record.ledger.mark(range);
        record.written = true;
        Ok(())
    }

    /// **`share_graph_weights`** (ABI 39): the load, which has written nothing, takes a reference
    /// on the weights span of a sealed graph model of the same device and gives back the span it
    /// allocated at its begin (that charge is refunded; the shared span stays charged once, on
    /// the load that allocated it). The span root hashes must be equal; every leaf then counts as
    /// verified, and a chunk written anyway is verified and not written.
    pub(crate) fn share_graph_weights(
        &mut self,
        load: ModelLoadHandle,
        from: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> GraphResult<()> {
        let raw = self.graph_of_load(load, context, GroupFunction::ShareGraphWeights)?;
        self.fence(from.generation())?;
        let source_raw = *self
            .graphs
            .models
            .get(&from.0.raw)
            .ok_or(MetalGraphError::Invalid("weights-not-graph"))?;
        let source = self
            .graphs
            .loads
            .get(&source_raw)
            .ok_or(MetalGraphError::Invalid("weights-not-graph"))?;
        if source.security != context.security || source.incarnation != context.device_incarnation {
            return Err(MetalGraphError::Invalid("weights-other-device"));
        }
        if !source.sealed || source.model_released {
            return Err(MetalGraphError::Invalid("weights-not-graph"));
        }
        let Some(span) = source.weights.clone() else {
            return Err(MetalGraphError::Invalid("weights-not-graph"));
        };
        if source.ledger.span_length() == 0 {
            return Err(MetalGraphError::Invalid("weights-empty"));
        }
        let (root, device) = (source.root.clone(), source.device);
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        if record.sealed || record.written || record.shared {
            return Err(MetalGraphError::Invalid("weights-after-write"));
        }
        if record.device != device {
            return Err(MetalGraphError::Invalid("weights-other-device"));
        }
        if root.is_none() || record.root != root {
            return Err(MetalGraphError::Invalid("weights-differ"));
        }
        // The allocation this load made at its begin was never written: it is dropped here, and its bytes go back to
        // the device's graph class with it.
        record.weights = Some(span);
        record.shared = true;
        Ok(())
    }

    /// **`seal_model`** for a graph load: every leaf verified, then one arena for each seat.
    pub(crate) fn seal_graph(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> GraphResult<ModelHandle> {
        let raw = self.graph_of_load(load, context, GroupFunction::SealModel)?;
        self.fence(workspace.generation())?;
        let record = self
            .graphs
            .loads
            .get(&raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        if record.workspace != workspace.0.raw {
            return Err(MetalGraphError::Denied);
        }
        if record.sealed {
            return Err(MetalGraphError::Invalid("already sealed"));
        }
        if !record.shared && !record.ledger.is_complete() {
            return Err(MetalGraphError::Invalid("a weight leaf was not written"));
        }
        let size = usize::try_from(record.arena).map_err(|_| MetalGraphError::Busy("arena"))?;
        let device = self
            .devices
            .get(&record.device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        let seats = record.slots.len();
        // the arenas are taken off what the load's begin promised; what is left of the promise goes back
        let mut promise = self
            .graphs
            .loads
            .get_mut(&raw)
            .and_then(|record| record.promise.take());
        let mut arenas = Vec::with_capacity(seats);
        for _ in 0..seats {
            let made = match promise.as_mut() {
                Some(promise) => device.device.allocate_promised(promise, size),
                None => device
                    .device
                    .allocate_as(crate::platform::HeldAs::Graph, size),
            };
            match made {
                Ok(arena) => arenas.push(Some(arena)),
                Err(_) => {
                    // the load stays unsealed: the arenas made go back to the class, and with the one refused they
                    // are promised again where the ledger still gives them (a later seal asks for what it lacks)
                    let lost = (arenas.len() as u64 + 1).saturating_mul(size as u64);
                    drop(arenas);
                    if let Some(promise) = promise.as_mut() {
                        let _ = device.device.top_up(promise, lost);
                    }
                    if let Some(record) = self.graphs.loads.get_mut(&raw) {
                        record.promise = promise;
                    }
                    return Err(MetalGraphError::Busy("an arena could not be allocated"));
                }
            }
        }
        let (model, generation) = self.raw();
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        record.slots = arenas;
        record.sealed = true;
        record.model = Some(model);
        self.graphs.models.insert(model, raw);
        Ok(ModelHandle::new(model, generation))
    }

    /// **`abort_model_load`** for a graph load: everything released and refunded.
    pub(crate) fn abort_graph(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> GraphResult<()> {
        let raw = self.graph_of_load(load, context, GroupFunction::AbortModelLoad)?;
        let record = self
            .graphs
            .loads
            .get(&raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        if record.workspace != workspace.0.raw {
            return Err(MetalGraphError::Denied);
        }
        if record.sealed {
            return Err(MetalGraphError::Invalid(
                "a sealed load is released, not aborted",
            ));
        }
        // the load's span (with its last holder, where loads share it), its arenas and what is left of its promise go
        // back to the device's graph class as the record drops
        if let Some(record) = self.graphs.loads.remove(&raw) {
            self.graphs.workspaces.remove(&record.workspace);
        }
        Ok(())
    }

    /// **`release_model`** for a graph model: the weights are freed and their charge refunded.
    pub(crate) fn release_graph_model(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> GraphResult<()> {
        self.admit_context(context, GroupFunction::ReleaseModel)?;
        self.fence(model.generation())?;
        let raw = *self
            .graphs
            .models
            .get(&model.0.raw)
            .ok_or(MetalGraphError::Invalid("model handle"))?;
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("model"))?;
        if record.security != context.security || record.incarnation != context.device_incarnation {
            return Err(MetalGraphError::Denied);
        }
        if record.model_released {
            return Err(MetalGraphError::AlreadyReleased);
        }
        record.model_released = true;
        // the span goes back to the device's graph class with its last holder
        record.weights = None;
        self.graphs.retire(raw);
        Ok(())
    }

    /// **`release_workspace`** for a graph workspace: the arenas are freed and their charge refunded.
    pub(crate) fn release_graph_workspace(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> GraphResult<()> {
        self.admit_context(context, GroupFunction::ReleaseWorkspace)?;
        self.fence(workspace.generation())?;
        let raw = *self
            .graphs
            .workspaces
            .get(&workspace.0.raw)
            .ok_or(MetalGraphError::Invalid("workspace handle"))?;
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("workspace"))?;
        if record.security != context.security || record.incarnation != context.device_incarnation {
            return Err(MetalGraphError::Denied);
        }
        if record.workspace_released {
            return Err(MetalGraphError::AlreadyReleased);
        }
        if !record.sealed {
            return Err(MetalGraphError::Invalid(
                "an unsealed load is aborted, not released",
            ));
        }
        record.workspace_released = true;
        record.slots = (0..record.seats).map(|_| None).collect();
        // what the load kept of its last request goes with its seats
        record.kept = crate::platform::PlatformKeptRun::default();
        self.graphs.retire(raw);
        Ok(())
    }

    /// The most requests one `run_graph` call of the seat's load may carry.
    pub(crate) fn graph_max_requests(&self, seat: &SeatContextRepr) -> Option<usize> {
        let raw = self.graphs.workspaces.get(&seat.workspace.0.raw)?;
        self.graphs
            .loads
            .get(raw)
            .map(|record| record.max_requests as usize)
    }

    /// **`run_graph`**: every request is checked before any node runs, then each runs on the
    /// seat's arena over the load's weights, all or nothing in its checks.
    pub(crate) fn run_graph(
        &mut self,
        seat: &SeatContextRepr,
        requests: &mut [&mut MetalRequestIo<'_>],
    ) -> GraphResult<Vec<Vec<MetalOutputAnswer>>> {
        self.admit_call(GroupFunction::RunGraph)?;
        self.fence(seat.workspace.generation())?;
        self.fence(seat.model.generation())?;
        let raw = *self
            .graphs
            .workspaces
            .get(&seat.workspace.0.raw)
            .ok_or(MetalGraphError::Invalid("workspace"))?;
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("workspace"))?;
        if record.model != Some(seat.model.0.raw)
            || record.security != seat.security
            || record.incarnation != seat.device_incarnation
        {
            return Err(MetalGraphError::Denied);
        }
        if !record.sealed || record.model_released || record.workspace_released {
            return Err(MetalGraphError::Invalid("the load is not runnable"));
        }
        let slot = usize::try_from(seat.slot).map_err(|_| MetalGraphError::Invalid("slot"))?;
        if requests.is_empty() || requests.len() > record.max_requests as usize {
            return Err(MetalGraphError::Invalid("request count"));
        }
        let program = Arc::clone(&record.program);
        let fused = Arc::clone(&record.fused);
        let mut symbols_of = Vec::with_capacity(requests.len());
        for request in requests.iter() {
            symbols_of.push(check_request(&program, request)?);
        }
        let device = &self
            .devices
            .get(&record.device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?
            .device;
        let arena = record
            .slots
            .get_mut(slot)
            .ok_or(MetalGraphError::Invalid("slot past the seats"))?
            .as_mut()
            .ok_or(MetalGraphError::Invalid("the load is not runnable"))?;
        let weights = Arc::clone(
            record
                .weights
                .as_ref()
                .ok_or(MetalGraphError::Invalid("the load is not runnable"))?,
        );
        let mut weights = weights
            .lock()
            .map_err(|_| MetalGraphError::Busy("the span is poisoned"))?;
        let mut all = Vec::with_capacity(requests.len());
        for (request, symbols) in requests.iter_mut().zip(&symbols_of) {
            let inputs: Vec<&[u8]> = request.inputs.iter().map(|(_, bytes)| *bytes).collect();
            let mut outputs: Vec<&mut [u8]> = request
                .outputs
                .iter_mut()
                .map(|(_, bytes)| &mut **bytes)
                .collect();
            device
                .run_graph(
                    &program,
                    &fused,
                    symbols,
                    &record.weight_offsets,
                    &mut record.kept,
                    arena,
                    &mut weights,
                    &inputs,
                    &mut outputs,
                )
                .map_err(|error| MetalGraphError::Backend(AppleRefusal::Device(error)))?;
            all.push(answers(&program, symbols)?);
        }
        Ok(all)
    }
}

/// **A graph load the device's ledger does not promise**: the graph class's cap (one a device, every backend's loads
/// under it) or the device's room, by name with both figures; `BUSY`, room that other loads or other holdings give
/// back.
fn graph_short(shortfall: &tenta_cache::one_budget::Shortfall) -> MetalGraphError {
    MetalGraphError::Backend(
        if shortfall.why == tenta_cache::one_budget::ShortOf::ClassCap {
            AppleRefusal::ClassShort {
                class: "graph",
                asked: shortfall.asked,
                free: shortfall.free,
            }
        } else {
            AppleRefusal::OutOfDeviceMemory {
                charged: shortfall.asked,
                free: shortfall.free,
            }
        },
    )
}
