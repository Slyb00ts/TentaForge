// =============================================================================
// File: encoder_runtime.rs
// Description: Native CPU encoder executable bindings, vacant-seat claims and complete staged forward answers through the production ABI.
// Example: let claim = claim(&mut backend, executable, &seat, bytes)?;
// =============================================================================

use crate::encoder::{CpuEncoderProgram, CpuEncoderScratch};
use crate::encoder_load::CpuResidentError;
use crate::executor::CpuBackend;
use std::sync::Arc;
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, ExecutableHandle, ExecutionBufferRepr, PlacementReportRepr,
    SeatCapacityRepr, SeatContextRepr, SeatReservationRepr, SecurityEnvelope,
};

#[derive(Debug)]
pub(crate) struct CpuEncoderExecutable {
    pub device: u64,
    pub invalidated: bool,
    pub schema: ContentHashRepr,
    pub security: Option<SecurityEnvelope>,
    pub model: Option<(u64, u64)>,
    pub buffers: Option<[ExecutionBufferRepr; 2]>,
}

pub(crate) fn compile(
    backend: &mut CpuBackend,
    device: DeviceHandle,
) -> Result<ExecutableHandle, CpuResidentError> {
    backend.admit_graph_call(GroupFunction::CompileRegion)?;
    let raw = backend.device_raw_for_graph(device)?;
    if backend.residents().executables.len() >= 64 {
        return Err(CpuResidentError::busy("CPU encoder executable quota"));
    }
    let schema = crate::encoder_load::decoder_binding()?.hash;
    let mut residents = backend
        .residents()
        .loads
        .values()
        .filter(|record| record.device == raw && record.sealed() && !record.model_released)
        .peekable();
    if residents.peek().is_none() {
        return Err(CpuResidentError::invalid(
            "CPU encoder needs a sealed resident model",
        ));
    }
    if residents.any(|record| record.manifest.binding_schema_hash != schema) {
        return Err(CpuResidentError::invalid(
            "CPU native executable requires one binding schema per opened device",
        ));
    }
    let schema =
        ContentHashRepr::of(&schema).map_err(|e| CpuResidentError::invalid(e.to_string()))?;
    let (handle, generation) = backend.raw_for_graph();
    backend.residents_mut().executables.insert(
        handle,
        CpuEncoderExecutable {
            device: raw,
            invalidated: false,
            schema,
            security: None,
            model: None,
            buffers: None,
        },
    );
    Ok(ExecutableHandle::new(handle, generation))
}

pub(crate) fn executable(
    backend: &CpuBackend,
    handle: ExecutableHandle,
) -> Result<&CpuEncoderExecutable, CpuResidentError> {
    if handle.generation() != backend.generation_for_graph() {
        return Err(CpuResidentError::invalid("CPU encoder stale executable"));
    }
    backend
        .residents()
        .executables
        .get(&handle.0.raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder executable"))
}

pub(crate) fn bind(
    backend: &mut CpuBackend,
    handle: ExecutableHandle,
    info: &BindInfoRepr,
    buffers: &[ExecutionBufferRepr],
) -> Result<(), CpuResidentError> {
    backend.admit_graph_call(GroupFunction::Bind)?;
    let row = executable(backend, handle)?;
    if row.invalidated {
        return Err(CpuResidentError::invalid(
            "CPU encoder executable invalidated",
        ));
    }
    if info.struct_size != std::mem::size_of::<BindInfoRepr>()
        || info.carries_exact_requirement != 0
        || buffers.len() != 2
        || buffers[0].slot != 0
        || buffers[0].access != ExecutionBufferRepr::ACCESS_READ
        || buffers[1].slot != 1
        || buffers[1].access != ExecutionBufferRepr::ACCESS_WRITE
        || info.security != backend.device_security_for_graph(row.device)?
    {
        return Err(CpuResidentError::invalid(
            "CPU encoder stable binding/security",
        ));
    }
    let expected = tenta_device::plugin::repr::ProfileRefRepr::new(
        "decoder",
        1,
        ContentHashRepr::ZERO,
        ContentHashRepr::ZERO,
    )
    .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
    if info.constraint_profile != expected {
        return Err(CpuResidentError::invalid(
            "CPU encoder decoder binding profile",
        ));
    }
    for buffer in buffers {
        backend.admit_encoder_buffer(row.device, buffer)?;
    }
    let row = backend
        .residents_mut()
        .executables
        .get_mut(&handle.0.raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder executable"))?;
    row.security = Some(info.security);
    row.buffers = Some([buffers[0], buffers[1]]);
    Ok(())
}

pub(crate) fn generation_refusal(
    backend: &CpuBackend,
    handle: ExecutableHandle,
) -> CpuResidentError {
    let Ok(exe) = executable(backend, handle) else {
        return CpuResidentError::invalid("CPU generation executable");
    };
    if exe.invalidated {
        return CpuResidentError::invalid("CPU encoder executable invalidated");
    }
    let Some((model, _)) = exe.model else {
        return CpuResidentError::invalid("CPU generation model is not bound");
    };
    let Some(load) = backend.residents().models.get(&model) else {
        return CpuResidentError::invalid("CPU generation model");
    };
    let Some(record) = backend.residents().loads.get(load) else {
        return CpuResidentError::invalid("CPU generation model released");
    };
    if record.whisper.is_some() {
        return CpuResidentError::invalid(
            "a CPU speech model decodes through execute with the seat step payload, not decode_batched",
        );
    }
    if record.vision.is_some() {
        return CpuResidentError::invalid(
            "a CPU vision tower answers image windows through encode_features; it has no step",
        );
    }
    if record.post_norm.is_some() {
        return CpuResidentError::invalid(
            "a CPU post-norm encoder answers hidden rows through encode; it has no step",
        );
    }
    if record.hybrid.is_some() {
        return CpuResidentError::invalid(
            "a CPU qwen35-hybrid steps through step_rows, prefill_rows and execute with the seat \
             step payload, not decode_batched",
        );
    }
    let Some(program) = record.program.as_ref() else {
        return CpuResidentError::invalid("CPU generation program");
    };
    CpuResidentError::invalid(if program.has_vocabulary_head {
        "CPU resident encoder computes embeddings and selected head rows, not generation"
    } else {
        "this embedding schedule has no vocabulary head"
    })
}

pub(crate) fn seat_load(
    backend: &CpuBackend,
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    seat.admit(function)
        .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
    backend.admit_graph_call(function)?;
    let load = *backend
        .residents()
        .models
        .get(&seat.model.0.raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder model"))?;
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder model is terminally released"))?;
    if backend.residents().workspaces.get(&seat.workspace.0.raw) != Some(&load)
        || seat.model.generation() != row.incarnation
        || seat.workspace.generation() != row.incarnation
        || seat.device_incarnation != row.incarnation
        || seat.security != row.security
        || row.model_released
        || row.workspace_released
        || !row.sealed()
        || seat.slot as usize >= row.policy.seats as usize
    {
        return Err(CpuResidentError::invalid(
            "CPU encoder seat association/security",
        ));
    }
    // **every word of a load collects what the device's pools owe** before it counts or takes anything
    crate::seat_lifecycle::collect_owed_give_backs(backend);
    Ok(load)
}

pub(crate) fn bind_model(
    backend: &mut CpuBackend,
    handle: ExecutableHandle,
    seat: &SeatContextRepr,
) -> Result<(), CpuResidentError> {
    let load = seat_load(backend, seat, GroupFunction::BindModel)?;
    let exe = executable(backend, handle)?;
    if exe.invalidated {
        return Err(CpuResidentError::invalid(
            "CPU encoder executable invalidated",
        ));
    }
    let row = &backend.residents().loads[&load];
    if exe.device != row.device
        || exe.security != Some(seat.security)
        || exe.schema
            != ContentHashRepr::of(&row.manifest.binding_schema_hash)
                .map_err(|e| CpuResidentError::invalid(e.to_string()))?
    {
        return Err(CpuResidentError::invalid("CPU encoder model binding"));
    }
    backend
        .residents_mut()
        .executables
        .get_mut(&handle.0.raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder executable"))?
        .model = Some((seat.model.0.raw, seat.workspace.0.raw));
    crate::encoder_load::collect_released(backend)
}

pub(crate) fn reserve(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    positions: u64,
) -> Result<SeatReservationRepr, CpuResidentError> {
    if crate::vision_resident::is_vision_seat(backend, seat) {
        return crate::vision_resident::reserve(backend, seat, positions);
    }
    let load = seat_load(backend, seat, GroupFunction::ReserveSeat)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder load"))?;
    let index = seat.slot as usize;
    if row.claimed[index] {
        return Err(CpuResidentError::busy("CPU encoder seat is claimed"));
    }
    let wanted = positions.div_ceil(16);
    let available = row.positions.div_ceil(16) as u64;
    let previous = row.promises[index];
    let granted = wanted <= available;
    if granted {
        row.promises[index] = wanted as usize;
    }
    // **under one budget a promise holds its record ahead in the device's budget** (ABI 50, the memory plan's A12): one
    // the device cannot hold beside its other workspaces is not granted, and the device holds no whole seat for it
    let refused = if granted {
        crate::seat_lifecycle::hold_promise(backend, load, index, previous)?
    } else {
        None
    };
    Ok(SeatReservationRepr {
        struct_size: std::mem::size_of::<SeatReservationRepr>(),
        granted: u32::from(granted && refused.is_none()),
        prompt_word: 0,
        blocks_wanted: wanted,
        // a promise the device's budget cannot hold answers the blocks it still holds for the load
        blocks_available: refused.unwrap_or(available),
    })
}

pub(crate) fn clear(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    function: GroupFunction,
    positions: u64,
) -> Result<u64, CpuResidentError> {
    if crate::whisper_resident::is_speech_seat(backend, seat) {
        return crate::whisper_resident::clear(backend, seat, function, positions);
    }
    if crate::vision_resident::is_vision_seat(backend, seat) {
        return crate::vision_resident::clear(backend, seat, function, positions);
    }
    if crate::hybrid_words::is_hybrid_seat(backend, seat) {
        return crate::hybrid_words::clear(backend, seat, function, positions);
    }
    if crate::dense_words::is_dense_seat(backend, seat) {
        return crate::dense_words::clear(backend, seat, function, positions);
    }
    let load = seat_load(backend, seat, function)?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder load"))?;
    let index = seat.slot as usize;
    if row.claimed[index] {
        return Err(CpuResidentError::busy("CPU encoder seat is claimed"));
    }
    if positions != 0 {
        return Err(CpuResidentError::invalid(
            "CPU encoder seat retains no positions",
        ));
    }
    row.promises[index] = 0;
    row.held[index] = 0;
    row.occupancy[index] = u64::MAX;
    Ok(0)
}

pub(crate) fn capacity(
    backend: &CpuBackend,
    seat: &SeatContextRepr,
) -> Result<(SeatCapacityRepr, PlacementReportRepr), CpuResidentError> {
    let load = seat_load(backend, seat, GroupFunction::GetSeatCapacity)?;
    let r = &backend.residents().loads[&load];
    let blocks = r.positions.div_ceil(16) as u64 * u64::from(r.policy.seats);
    let speech_cache = speech_cache_bytes(r);
    let reserved: u64 = r
        .held
        .iter()
        .zip(&r.promises)
        .map(|(h, p)| (*h).max(*p) as u64)
        .sum();
    let cache = speech_cache
        .unwrap_or(blocks * r.snapshot.shape.layers * r.snapshot.shape.kv_elements * 64);
    // **under one budget the figures are what the device's `P` can back** (ABI 50, A12, as the Apple GPU's and NVIDIA's):
    // the free blocks refit to what the made seats and the records the device's budget still holds for this load can
    // hold (another model's maps and give-backs show in them), and the cache the bytes of `P` the load's records hold; the
    // pool's blocks stay the address range the host bounds a request by
    let (free, cache) = match crate::seat_lifecycle::one_budget_room(backend, r) {
        Some((room, mapped)) => (
            room.map_or(blocks - reserved, |room| (blocks - reserved).min(room)),
            mapped,
        ),
        None => (blocks - reserved, cache),
    };
    // the key/value disk tier's slots, its free slots and the card blocks its spills in flight free (ABI 62; zero once
    // every job landed, which each word of the tier waits for), where the load has one (ADR-0069 B3 step 2)
    let (store_blocks, store_free, leaving) = r
        .kv_tier
        .as_ref()
        .map_or((0, 0, 0), crate::kv_tier::CpuKvTier::figures);
    Ok((
        SeatCapacityRepr {
            struct_size: std::mem::size_of::<SeatCapacityRepr>(),
            held_blocks: r.held[seat.slot as usize] as u64,
            pool_blocks: blocks - reserved,
            minimum_prefill_chunk: 1,
            prefix_bytes_per_block: 0,
            prefix_block_positions: 0,
            parked_prefix_capacity: 0,
            widest_parked_prefix_bytes: 0,
        },
        PlacementReportRepr {
            struct_size: std::mem::size_of::<PlacementReportRepr>(),
            blocks,
            free,
            cache_bytes: cache,
            asked_kind: r.policy.pool_kind,
            asked_reserved: 0,
            asked_value: r.policy.pool_value,
            fitted_present: 0,
            card_free_present: 0,
            kfd_available: 0,
            card_free: 0,
            fitted_to_present: 0,
            reserved: 0,
            fitted_to: 0,
            store_blocks,
            store_free,
            leaving,
        },
    ))
}

pub(crate) struct CpuEncoderClaim {
    pub load: u64,
    pub slot: usize,
    pub program: Arc<CpuEncoderProgram>,
    pub weights: Arc<Vec<u8>>,
    pub scratch: CpuEncoderScratch,
}

pub(crate) fn claim(
    backend: &mut CpuBackend,
    handle: ExecutableHandle,
    seat: &SeatContextRepr,
) -> Result<CpuEncoderClaim, CpuResidentError> {
    let load = seat_load(backend, seat, GroupFunction::Encode)?;
    let exe = executable(backend, handle)?;
    if exe.invalidated {
        return Err(CpuResidentError::invalid(
            "CPU encoder executable invalidated",
        ));
    }
    if exe.model != Some((seat.model.0.raw, seat.workspace.0.raw))
        || exe.security != Some(seat.security)
    {
        return Err(CpuResidentError::invalid(
            "CPU encoder executable seat binding",
        ));
    }
    backend.admit_memory_growth()?;
    let current = &backend.residents().loads[&load];
    if current.whisper.is_some() || current.vision.is_some() {
        return Err(CpuResidentError::invalid(
            "a CPU speech model or vision tower encodes through encode_features, not encode",
        ));
    }
    if current.hybrid.is_some() {
        return Err(CpuResidentError::invalid(
            "a CPU qwen35-hybrid generates through its step words; it does not encode",
        ));
    }
    let index = seat.slot as usize;
    if current.claimed[index] || current.held[index] != 0 || current.program.is_none() {
        return Err(CpuResidentError::busy("CPU encoder requires a vacant seat"));
    }
    backend.begin_encoder_request()?;
    let r = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder load"))?;
    let slot = seat.slot as usize;
    if r.claimed[slot] || r.held[slot] != 0 {
        return Err(CpuResidentError::busy("CPU encoder requires a vacant seat"));
    }
    // a request takes any request scratch the load holds; none free is `BUSY` and may be retried
    let Some(scratch) = r.scratches.pop() else {
        backend.finish_encoder_request();
        return Err(CpuResidentError::busy(
            "every request scratch of this load is in use",
        ));
    };
    let program = r
        .program
        .clone()
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder program"))?;
    r.claimed[slot] = true;
    Ok(CpuEncoderClaim {
        load,
        slot,
        program,
        weights: r.weights.clone(),
        scratch,
    })
}

pub(crate) fn restore(
    backend: &mut CpuBackend,
    mut claim: CpuEncoderClaim,
) -> Result<(), CpuResidentError> {
    claim.scratch.clear_cache();
    let r = backend
        .residents_mut()
        .loads
        .get_mut(&claim.load)
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder claimed load disappeared"))?;
    r.scratches.push(claim.scratch);
    r.claimed[claim.slot] = false;
    r.held[claim.slot] = 0;
    r.promises[claim.slot] = 0;
    r.occupancy[claim.slot] = u64::MAX;
    backend.finish_encoder_request();
    Ok(())
}

pub(crate) fn ledger(
    backend: &CpuBackend,
    seat: &SeatContextRepr,
) -> Result<tenta_device::plugin::repr::PlacementLedgerRepr, CpuResidentError> {
    use tenta_device::plugin::repr::PlacementLedgerRepr as P;
    let load = seat_load(backend, seat, GroupFunction::GetPlacementLedger)?;
    let r = &backend.residents().loads[&load];
    let cache = speech_cache_bytes(r).unwrap_or(
        r.positions.div_ceil(16) as u64
            * u64::from(crate::encoder_sizing::request_scratches(
                crate::placement::pool_mode(&r.policy),
                r.policy.seats,
            ))
            * r.snapshot.shape.layers
            * r.snapshot.shape.kv_elements
            * 64,
    );
    let parameters = r.model_backed;
    let weights = parameters;
    let working = r
        .workspace_backed
        .checked_sub(cache)
        .ok_or_else(|| CpuResidentError::invalid("CPU cache exceeds workspace backing"))?;
    let total = parameters
        .checked_add(r.workspace_backed)
        .ok_or_else(|| CpuResidentError::invalid("CPU live ledger overflow"))?;
    let now = crate::placement::PlacementFigures::read()
        .available
        .ok_or_else(|| CpuResidentError::invalid("CPU OS available memory"))?;
    let says = i64::try_from(i128::from(r.before_available) - i128::from(now))
        .map_err(|_| CpuResidentError::invalid("CPU observed memory difference"))?;
    let unaccounted = says
        .checked_sub(
            i64::try_from(total)
                .map_err(|_| CpuResidentError::invalid("CPU live memory difference"))?,
        )
        .ok_or_else(|| CpuResidentError::invalid("CPU live memory difference"))?;
    Ok(P {
        struct_size: std::mem::size_of::<P>(),
        card_before: r.before_available,
        card_now: now,
        weights,
        weights_on_card: parameters,
        weights_in_host: 0,
        cache,
        cache_on_card: cache,
        cache_in_host: 0,
        working,
        host: 0,
        on_card_total: total,
        card_says: says,
        unaccounted,
        consistent: u32::from(weights.checked_add(cache).is_some_and(|n| n <= total)),
        reserved: 0,
        live_card: total,
        live_host: 0,
        parked_card: 0,
        parked_host: 0,
        parked_units: 0,
        quarantined_card: 0,
        quarantined_host: 0,
        quarantined_units: 0,
        kernel_owned_card: 0,
        kernel_owned_host: 0,
        retired_units: 0,
        blocking_queues: 0,
        queue_create_failures: 0,
        unrung_destroy_failures: 0,
        frozen_queues: 0,
        queue_quarantine_kind: 0,
        queue_quarantine_errno: 0,
        freeze_kind: 0,
        freeze_errno: 0,
        freeze_phase: 0,
        freeze_reserved: 0,
    })
}

/// **A speech model's cache bytes** (ADR-0013 amendment, section 2): every seat's cross region and
/// self-attention cache, as the seal allocated them; a vision tower's, its one pool of image rows
/// (ADR-0065 §7); a hybrid's, every seat's attention caches and recurrent states and windows; a
/// post-norm encoder's, nothing; `None` for every other model.
fn speech_cache_bytes(row: &crate::encoder_load::CpuResidentLoad) -> Option<u64> {
    // a post-norm encoder holds no cache: one encode's working rows are its whole workspace
    if row.post_norm.is_some() {
        return Some(0);
    }
    if let Some(regions) = crate::vision_resident::region_bytes(row) {
        return Some(regions);
    }
    // a hybrid's: every seat's attention caches, recurrent states and windows (TF-P02-104)
    if let Some(cache) = crate::hybrid_resident::cache_bytes(row) {
        return Some(cache);
    }
    if let Some(cache) = crate::dense_resident::cache_bytes(row) {
        return Some(cache);
    }
    let model = row.whisper.as_ref()?;
    let shape = model.shape();
    let per_seat = shape.cross_region_bytes() + shape.self_cache_bytes(row.positions);
    // under one budget (ABI 50) the seats made now (an id acquired alone, or one whose record went back under a shared
    // budget, holds no buffers); every other pool kind's seats are the seal's
    let seats = if crate::placement::pool_mode(&row.policy) == crate::placement::PoolMode::OneBudget
    {
        crate::seat_lifecycle::made_count(row)
    } else {
        u64::from(row.policy.seats)
    };
    Some(per_seat * seats)
}
