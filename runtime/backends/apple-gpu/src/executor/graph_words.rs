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
    MetalGraphError, MetalGraphLoad, MetalOutputAnswer, MetalRequestIo, answers, capability_row,
    check_request, chunk_hash_of, hash_repr, page_charged, port_repr, profile_of, profile_version,
    weight_offsets,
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
    onnx_graph_dtype_width, onnx_graph_identity,
};
use tenta_schedule::graph::{APPLE_GRAPH_BACKEND_ID, admit, backend_realizations, fuse_views};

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
        let admitted = admit(
            version,
            &head,
            &backend_realizations(APPLE_GRAPH_BACKEND_ID),
            load.max_requests,
        )
        .map_err(MetalGraphError::Admission)?;
        // A port of bytes is its table (ADR-0045 amendment of 2026-11-30, the byte input): the planner's fold
        // gives the program this load plans and runs, in which such a port holds `f32`.
        let tenta_schedule::byte_input::ByteFold {
            program,
            ports: byte_ports,
        } = tenta_schedule::byte_input::fold_byte_ports(&admitted)
            .map_err(MetalGraphError::Admission)?;
        if byte_ports
            .iter()
            .any(|byte| program.outputs.contains(&byte.port))
        {
            return Err(MetalGraphError::Unsupported(
                "an output port that is a port of bytes' table",
            ));
        }
        // Reshape, Squeeze, Unsqueeze and Identity give their operand's bytes under another shape: no dispatch.
        let mut fused = fuse_views(&program).map_err(MetalGraphError::Admission)?;
        // Which Pads are a Conv's padding, which dispatches run as one, and which Slice or Concat operand that is one run of bytes is placed,
        // not copied: before the plan is priced.
        let (elided, groups, pads) = crate::graph_host::plan_graph_list(
            &program,
            &mut fused,
            folding_pads(),
            grouping_steps(),
            placing_copies(),
        );
        note_placed(elided.len(), groups.len(), fused.arena.arena_bytes_per_seat);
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
        // A seat is its arena and the buffers a request's inputs and outputs lie in (the ports at their largest,
        // each tensor at a 16-byte offset); the load also holds its 3x3 filters with the taps outermost. All of it
        // is promised here and made at the seal, so a load holds nothing its promise does not price.
        let port_bytes = |ports: &[GraphPortRepr]| -> Option<u64> {
            ports.iter().try_fold(0_u64, |total, port| {
                let extents = port.max.get(..port.rank as usize)?;
                let bytes = extents
                    .iter()
                    .try_fold(onnx_graph_dtype_width(port.dtype)?, |bytes, extent| {
                        bytes.checked_mul(*extent)
                    })?;
                total.checked_add(bytes.checked_next_multiple_of(16)?)
            })
        };
        // a folded port's table values lie behind the outputs in a seat's outputs buffer, 4 bytes an element
        let folded_bytes = byte_ports.iter().try_fold(0_u64, |total, byte| {
            let port = head_inputs.get(byte.port as usize)?;
            let bytes = port
                .max
                .get(..port.rank as usize)?
                .iter()
                .try_fold(4_u64, |bytes, extent| bytes.checked_mul(*extent))?;
            total.checked_add(bytes.checked_next_multiple_of(16)?)
        });
        let seat_buffers = [&head_inputs, &head_outputs].map(|ports| port_bytes(ports));
        let seat_buffers = [
            seat_buffers[0],
            seat_buffers[1]
                .zip(folded_bytes)
                .and_then(|(a, b)| a.checked_add(b)),
        ]
        .map(|bytes| bytes.and_then(|bytes| page_charged(bytes.max(16), page)));
        let [Some(seat_inputs), Some(seat_outputs)] = seat_buffers else {
            return Err(MetalGraphError::Unsupported("budget"));
        };
        let tap_filters = crate::graph_host::tap_filters(&program, &fused, &offsets)
            .ok_or(MetalGraphError::Invalid("a filter the load cannot place"))?;
        // What the load holds once (the tap weights and the stand-in that sits in the span's place during a run) is
        // answered as an equal share a seat, in whole pages, and the tap weights' buffer takes the pages the shares
        // round up by: the host charges `arena_bytes_per_seat` a seat and that is all the load holds past its span.
        let seats = u64::from(load.seats);
        let once = page_charged(
            (crate::graph_host::tap_filter_bytes(&tap_filters) as u64).max(16),
            page,
        )
        .and_then(|taps| taps.checked_add(page))
        .ok_or(MetalGraphError::Unsupported("budget"))?;
        let share = page_charged(once.div_ceil(seats), page)
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        let tap_bytes = share
            .checked_mul(seats)
            .and_then(|bytes| bytes.checked_sub(page))
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        // a seat: its arena, its inputs and outputs buffers, the stand-in for its arena, its share
        let seat = [seat_inputs, seat_outputs, page, share]
            .into_iter()
            .try_fold(arena, u64::checked_add)
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        let reserved_seats = seat
            .checked_mul(seats)
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        let demand = reserved_weights
            .checked_add(reserved_seats)
            .ok_or(MetalGraphError::Unsupported("budget"))?;
        let record = self
            .devices
            .get(&device_raw)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        if crate::graph_host::never_held(
            demand,
            record.device.facts().recommended_working_set_bytes,
        ) {
            return Err(MetalGraphError::Unsupported(
                "the device's memory can never hold this load",
            ));
        }
        let size = usize::try_from(span.max(16)).map_err(|_| MetalGraphError::Busy("span"))?;
        // **the whole load is promised by the device's ledger before anything is taken** (ADR-0069 step 2a): its span
        // and its seats' arenas under the device's room; the span is taken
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
                admitted: Arc::new(admitted),
                byte_ports,
                byte_inputs: Arc::new(Vec::new()),
                fused: Arc::new(fused),
                elided: Arc::new(elided),
                groups: Arc::new(groups),
                pads: Arc::new(pads),
                seats: load.seats,
                max_requests: load.max_requests,
                arena,
                seat_buffers: [seat_inputs, seat_outputs],
                tap_bytes,
                seat_bytes: seat,
                tap_filters,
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
            arena_bytes_per_seat: seat,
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
        let page = platform::page_bytes().unwrap_or(16_384);
        let sizes = [
            record.arena,
            record.seat_buffers[0],
            record.seat_buffers[1],
            record.tap_bytes,
            page,
        ]
        .map(|bytes| usize::try_from(bytes).ok());
        let [
            Some(size),
            Some(inputs),
            Some(outputs),
            Some(tap),
            Some(stand_in),
        ] = sizes
        else {
            return Err(MetalGraphError::Busy("a seat's sizes"));
        };
        let span = Arc::clone(
            record
                .weights
                .as_ref()
                .ok_or(MetalGraphError::Invalid("the load is not runnable"))?,
        );
        let device = self
            .devices
            .get(&record.device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        let seats = record.slots.len();
        let seal_bytes = record.seat_bytes.saturating_mul(seats as u64);
        let filters = record.tap_filters.clone();
        // A folded port's table, from the chain's constants as the span holds them (whole at the seal).
        let byte_inputs = {
            let span = span
                .lock()
                .map_err(|_| MetalGraphError::Busy("the span is poisoned"))?;
            crate::graph_host::byte_inputs(
                &record.program,
                &record.byte_ports,
                &record.weight_offsets,
                span.bytes(),
            )
            .ok_or(MetalGraphError::Invalid(
                "a port of bytes whose constants do not lie in the weights",
            ))?
        };
        // Everything the seal makes is taken off what the load's begin promised: the seats' arenas, their buffers
        // and stand-ins, the tap weights. Nothing between here and the end returns without settling the promise.
        let mut promise = self
            .graphs
            .loads
            .get_mut(&raw)
            .and_then(|record| record.promise.take());
        let made = (|| -> Result<_, bool> {
            let mut arenas = Vec::with_capacity(seats);
            for _ in 0..seats {
                arenas.push(Some(
                    match promise.as_mut() {
                        Some(promise) => device.device.allocate_promised(promise, size),
                        None => device
                            .device
                            .allocate_as(crate::platform::HeldAs::Graph, size),
                    }
                    .map_err(|_| false)?,
                ));
            }
            let span = span.lock().map_err(|_| false)?;
            let kept = device.device.graph_kept_at_load(
                promise.as_mut(),
                &filters,
                &span,
                seats,
                [inputs, outputs, tap, stand_in],
            )?;
            Ok((arenas, kept))
        })();
        let (arenas, kept) = match made {
            Ok(made) => made,
            Err(permanent) => {
                // The load stays unsealed. What the seal made went back to the class as it dropped; what was left
                // of the promise goes back too, and the whole of the seal is promised again as one grant where the
                // ledger still gives it (a later seal takes it, or asks the class buffer by buffer).
                let _ = promise.take();
                let again = device.device.promise_graph(seal_bytes).ok();
                if let Some(record) = self.graphs.loads.get_mut(&raw) {
                    record.promise = again;
                }
                return Err(if permanent {
                    MetalGraphError::Invalid("the load's filters do not lie in its weights")
                } else {
                    MetalGraphError::Busy("a seat or the tap weights could not be allocated")
                });
            }
        };
        // The chains' own pipelines are built now, with the list of a request at the largest extents
        // the load admits, so its first request builds nothing. A refusal here is no refusal of the
        // load: its chains then run on the kernels that read their words, the same bits.
        let mut kept = kept;
        // (both were found above; nothing here returns before the promise is settled)
        if let Some((record, device)) = self.graphs.loads.get(&raw).and_then(|record| {
            self.devices
                .get(&record.device)
                .map(|device| (record, device))
        }) {
            let prepared = device.device.graph_prepare(
                &record.program,
                &record.fused,
                &record.elided,
                &record.groups,
                &record.pads,
                &record.weight_offsets,
                &byte_inputs,
                &mut kept,
            );
            #[cfg(all(
                test,
                feature = "apple-gpu",
                any(target_os = "macos", target_os = "ios"),
                target_arch = "aarch64"
            ))]
            PREPARED_CHAINS.store(
                prepared.as_ref().map_or(usize::MAX, |count| *count),
                std::sync::atomic::Ordering::Relaxed,
            );
            let _ = prepared;
        }
        let (model, generation) = self.raw();
        let record = self
            .graphs
            .loads
            .get_mut(&raw)
            .ok_or(MetalGraphError::Invalid("load handle"))?;
        record.slots = arenas;
        record.kept = kept;
        record.byte_inputs = Arc::new(byte_inputs);
        // the begin promised the span, the seats and the tap weights and the seal took the last of them: nothing of
        // the promise is left to go back
        #[cfg(all(
            test,
            feature = "apple-gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        ))]
        SEAL_PROMISE_LEFT.store(
            promise
                .as_ref()
                .map_or(u64::MAX, crate::platform::PlatformPromise::left),
            std::sync::atomic::Ordering::Relaxed,
        );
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
        let elided = Arc::clone(&record.elided);
        let groups = Arc::clone(&record.groups);
        let pads = Arc::clone(&record.pads);
        let byte_inputs = Arc::clone(&record.byte_inputs);
        let mut symbols_of = Vec::with_capacity(requests.len());
        for request in requests.iter() {
            // a request is the admitted program's: a port of bytes carries a byte an element
            symbols_of.push(check_request(&record.admitted, request)?);
        }
        let device = &self
            .devices
            .get(&record.device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?
            .device;
        if record.slots.get(slot).is_none_or(Option::is_none) {
            return Err(if slot < record.slots.len() {
                MetalGraphError::Invalid("the load is not runnable")
            } else {
                MetalGraphError::Invalid("slot past the seats")
            });
        }
        let weights = Arc::clone(
            record
                .weights
                .as_ref()
                .ok_or(MetalGraphError::Invalid("the load is not runnable"))?,
        );
        let mut weights = weights
            .lock()
            .map_err(|_| MetalGraphError::Busy("the span is poisoned"))?;
        // **A call's requests run at once on the load's seats**, request `i` in seat `i`'s arena,
        // where the call has no more requests than the load has seats and every request binds the
        // same symbols and brings inputs of the same lengths (one dispatch list serves them all);
        // any other call runs its requests one after another in the caller's seat. Either way a
        // request answers the bytes it answers alone.
        let equal = symbols_of.windows(2).all(|pair| pair[0] == pair[1])
            && requests.windows(2).all(|pair| {
                pair[0].inputs.len() == pair[1].inputs.len()
                    && pair[0]
                        .inputs
                        .iter()
                        .zip(pair[1].inputs.iter())
                        .all(|(a, b)| a.1.len() == b.1.len())
            });
        let seated = record
            .slots
            .iter()
            .take_while(|seat| seat.is_some())
            .count();
        let serial = serial_reason(
            requests.len(),
            seated,
            equal,
            crate::diagnostics::get().graph_profile,
        );
        let turns: Vec<std::ops::Range<usize>> = match serial {
            None => {
                if requests.len() > 1 {
                    OVERLAPPED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                std::iter::once(0..requests.len()).collect()
            }
            Some(reason) => {
                if requests.len() > 1 {
                    note_serial(reason, requests.len());
                }
                (0..requests.len()).map(|at| at..at + 1).collect()
            }
        };
        let mut all = Vec::with_capacity(requests.len());
        for turn in turns {
            let overlapped = turn.len() > 1;
            let mut arenas: Vec<&mut crate::platform::PlatformBuffer> = if overlapped {
                record.slots.iter_mut().take(turn.len()).flatten().collect()
            } else {
                record.slots.get_mut(slot).into_iter().flatten().collect()
            };
            // Every seat of a sealed load holds its arena and no graph word leaves a step in
            // flight (the backend is entered by one caller at a time), so an overlapped call may
            // take seats 0 to n-1 whatever seat its caller holds: an arena keeps nothing between
            // runs.
            if arenas.len() != turn.len() {
                return Err(MetalGraphError::Invalid("the load is not runnable"));
            }
            let symbols = &symbols_of[turn.start];
            let mut inputs: Vec<Vec<&[u8]>> = Vec::with_capacity(turn.len());
            let mut outputs: Vec<Vec<&mut [u8]>> = Vec::with_capacity(turn.len());
            for request in requests[turn.clone()].iter_mut() {
                inputs.push(request.inputs.iter().map(|(_, bytes)| *bytes).collect());
                outputs.push(
                    request
                        .outputs
                        .iter_mut()
                        .map(|(_, bytes)| &mut **bytes)
                        .collect(),
                );
            }
            let input_refs: Vec<&[&[u8]]> = inputs.iter().map(Vec::as_slice).collect();
            let mut output_refs: Vec<&mut [&mut [u8]]> =
                outputs.iter_mut().map(Vec::as_mut_slice).collect();
            device
                .run_graph(
                    &program,
                    &fused,
                    &elided,
                    &groups,
                    &pads,
                    symbols,
                    &record.weight_offsets,
                    &byte_inputs,
                    &mut record.kept,
                    &mut arenas,
                    &mut weights,
                    &input_refs,
                    &mut output_refs,
                )
                .map_err(|error| MetalGraphError::Backend(AppleRefusal::Device(error)))?;
            for at in turn {
                all.push(answers(&program, &symbols_of[at])?);
            }
        }
        Ok(all)
    }
}

/// **A graph load the device's ledger does not promise**: the device's room (or a graph class cap, which the Apple
/// GPU's account no longer sets), by name with both figures; `BUSY`, room that other loads or other holdings give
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

/// Why a call of several requests runs them one after another instead of at once on the load's seats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InTurnReason {
    /// The call has more requests than the load has seats.
    TooFewSeats,
    /// The requests bind different symbols or bring inputs of different lengths, so one dispatch
    /// list cannot serve them all.
    UnequalBindings,
    /// `--diagnostics apple-graph-profile` prices one request's kernels.
    Profiled,
}

impl InTurnReason {
    const fn name(self) -> &'static str {
        match self {
            Self::TooFewSeats => "more-requests-than-seats",
            Self::UnequalBindings => "unequal-bindings",
            Self::Profiled => "profiled",
        }
    }
}

/// The reason a call of `requests` requests cannot run at once on `seats` seats, or `None` when it
/// can: a function of the call and the load, never of what the requests hold.
pub(crate) const fn serial_reason(
    requests: usize,
    seats: usize,
    equal_bindings: bool,
    profiled: bool,
) -> Option<InTurnReason> {
    if requests > seats {
        Some(InTurnReason::TooFewSeats)
    } else if !equal_bindings {
        Some(InTurnReason::UnequalBindings)
    } else if profiled {
        Some(InTurnReason::Profiled)
    } else {
        None
    }
}

static SERIAL_CALLS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Counts a call that ran its requests one after another and names the reason on stderr the first
/// time it happens.
fn note_serial(reason: InTurnReason, requests: usize) {
    let index = reason as usize;
    if SERIAL_CALLS[index].fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        eprintln!(
            "tenta-apple graph: a call of {requests} requests ran one after another ({})",
            reason.name()
        );
    }
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static SEAL_PROMISE_LEFT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// The chain pipelines the last seal built ([`crate::graph_engine::GraphEngine::prepare`]),
/// `usize::MAX` where its plan was refused.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) static PREPARED_CHAINS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// What was left of the last sealed load's promise once its seal had made everything the load
/// holds (zero where the promise prices exactly that; `u64::MAX` before any seal).
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn seal_promise_left() -> u64 {
    SEAL_PROMISE_LEFT.load(std::sync::atomic::Ordering::Relaxed)
}

static OVERLAPPED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The calls of several requests that ran them at once on the load's seats since the process
/// started (what a test reads to know its call took that road).
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn overlapped_calls() -> u64 {
    OVERLAPPED_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static PLACING_COPIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static LAST_PLACED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a load places its copies: always, but in the card control that loads a graph both ways.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
fn placing_copies() -> bool {
    PLACING_COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
const fn placing_copies() -> bool {
    true
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static LAST_GROUPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static LAST_ARENA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
fn note_placed(dispatches: usize, grouped: usize, arena: u64) {
    LAST_PLACED.store(dispatches, std::sync::atomic::Ordering::Relaxed);
    LAST_GROUPED.store(grouped, std::sync::atomic::Ordering::Relaxed);
    LAST_ARENA.store(arena, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(not(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
const fn note_placed(_dispatches: usize, _grouped: usize, _arena: u64) {}

/// The groups the last begun load made of its dispatches, and the plan's arena bytes a seat.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn last_load_grouped() -> (usize, u64) {
    (
        LAST_GROUPED.load(std::sync::atomic::Ordering::Relaxed),
        LAST_ARENA.load(std::sync::atomic::Ordering::Relaxed),
    )
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static GROUPING_STEPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether a load groups its dispatches (`tenta_schedule::graph::group_steps`): always, but in the
/// card control that loads a graph both ways.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
fn grouping_steps() -> bool {
    GROUPING_STEPS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
const fn grouping_steps() -> bool {
    true
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static FOLDING_PADS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether a load reads a Pad as its Conv's padding (`tenta_schedule::graph::fold_pads`): always,
/// but in the card control that loads a graph both ways.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
fn folding_pads() -> bool {
    FOLDING_PADS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
const fn folding_pads() -> bool {
    true
}

/// The control's third switch: the loads that follow run every Pad as a dispatch (`false`) or
/// fold the ones a Conv takes (`true`, what every load outside the control does).
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn fold_pads_at_loads(on: bool) {
    FOLDING_PADS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The control's second switch: the loads that follow run every dispatch on its own (`false`) or
/// group them (`true`, what every load outside the control does).
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn group_steps_at_loads(on: bool) {
    GROUPING_STEPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The control's switch: the loads that follow keep every Slice and Concat part a copy dispatch
/// (`false`) or place the contiguous ones (`true`, what every load outside the control does).
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn place_copies_at_loads(on: bool) {
    PLACING_COPIES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The dispatches the last begun load's placement took out of its list.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn last_load_placed() -> usize {
    LAST_PLACED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod serial_tests {
    use super::{InTurnReason, serial_reason};

    /// A call runs at once only with a seat for every request, equal bindings and no profile.
    #[test]
    fn a_call_overlaps_only_on_enough_seats_with_equal_bindings() {
        assert_eq!(serial_reason(4, 4, true, false), None);
        assert_eq!(serial_reason(1, 1, true, false), None);
        assert_eq!(
            serial_reason(5, 4, true, false),
            Some(InTurnReason::TooFewSeats)
        );
        assert_eq!(
            serial_reason(2, 4, false, false),
            Some(InTurnReason::UnequalBindings)
        );
        assert_eq!(
            serial_reason(2, 4, true, true),
            Some(InTurnReason::Profiled)
        );
    }
}
