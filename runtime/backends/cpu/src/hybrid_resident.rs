// =============================================================================
// File: hybrid_resident.rs
// Description: The CPU's resident Qwen3.5 hybrid (`qwen35-hybrid`, profile kind 5; TF-P02-104 slice 1): the begin-time charges of its manifest under the profile's own measured resident budget (a model that cannot fit it is refused by name), the sealed program read in place from its arena with one seat (attention caches, recurrent state and window, working buffers) per policy seat, and the cache bytes the placement ledger answers.
// Example: let (positions, workspace) = begin_workspace(&manifest, &snapshot, &policy, model, &budget, room, page)?;
// =============================================================================

//! **What this module is.** The plugin side of [`crate::hybrid_engine`]: the load path is the
//! shared resident one (`encoder_load`'s begin, write and seal, every chunk checked against the
//! manifest's leaves), and this module supplies what differs for profile kind 5 — the charges the
//! begin reserves, the program and seats the seal builds, and the ledger's cache figure.
//!
//! **The words** that step a sealed hybrid (`step_rows`, `prefill_rows`, `execute`, the seat words
//! and the parked seats of a swap) are [`crate::hybrid_words`]'s (slice 3); `encode` is refused by
//! name.
//!
//! **Charges.** The model's are the begin's: the weights arena, the constants and the bookkeeping;
//! the vector arena and the layer table the seal copies out of the constants are backed against the
//! bookkeeping promise, and the seal then gives the constants span and its coverage map back, with
//! the span's charge and the map's share of the promise (`encoder_load::release_constants`), so the
//! model holds its weights arena and the copied vectors. A seat's are its allocation list ([`seat_allocations`]), each buffer charged
//! at the page, allocated at the seal; the products' transient tiles ([`worker_peak`]) are reserved
//! beside each seat and never held.
//!
//! **The budget** (`decisions/ADR-0016-amendment-2026-11-01-cpu-hybrid-resident-budget.md`, and
//! since `decisions/ADR-0016-amendment-2026-11-17-one-measured-cpu-ledger.md` every CPU model's):
//! `MemAvailable − max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)`, read from the operating system at
//! the begin ([`crate::memory_budget::ResidentBudget`]), less what the device's one ledger has
//! promised and not yet backed. Its charges are page charged in that ledger, reserved at begin,
//! backed at the arena's allocation and at the seal, refunded after the owning buffers are dropped. A model whose weights, working set, cache and recurrent state do
//! not fit it is refused by name (`UNSUPPORTED`, naming the profile, the figures and the budget)
//! before any arena; the host's tier check runs the same comparison before it loads. Weights stay
//! resident: nothing is streamed from disk.

use crate::encoder_load::CpuResidentError;
use crate::hybrid_engine::{
    HybridProgram, HybridSeat, HybridWidths, admit_widths, charged, seat_allocations, worker_peak,
};
use crate::placement::PoolMode;
use std::sync::Arc;
use tenta_device::plugin::repr::{ModelSnapshotRepr, WorkspacePolicyRepr};
use tenta_execution_artifact::{ExecutionManifest, ResidentProfileKind};

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// Whether a profile kind is the hybrid this module serves.
pub(crate) const fn is_hybrid(kind: ResidentProfileKind) -> bool {
    matches!(kind, ResidentProfileKind::Qwen35Hybrid)
}

/// **The widths and layer counts a snapshot declares**, held to the CPU's admission: the shape's
/// recurrence present, widths that tile, and layers of which every `interval`-th is attention.
/// Answers `(widths, layers, attention layers)`.
pub(crate) fn declared(
    snapshot: &ModelSnapshotRepr,
) -> Result<(HybridWidths, usize, usize), CpuResidentError> {
    declared_shape(&snapshot.shape)
}

/// [`declared`] of a shape alone, for the placement words asked before any load.
pub(crate) fn declared_shape(
    s: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Result<(HybridWidths, usize, usize), CpuResidentError> {
    let width = |value: u64| usize::try_from(value).map_err(|_| invalid("a hybrid width"));
    if s.gdp != [0; 4] {
        return Err(invalid("GDP requires a dedicated CPU schedule"));
    }
    if s.recurrence_present != 1 {
        return Err(invalid("a qwen35 hybrid declares its recurrence"));
    }
    let widths = HybridWidths {
        hidden: width(s.hidden)?,
        feed_forward: width(s.feed_forward)?,
        query_heads: width(s.query_heads)?,
        kv_heads: width(s.kv_heads)?,
        head_dim: width(s.head_dim)?,
        rotary_dim: width(s.rotary_dim)?,
        key_heads: width(s.recurrence_key_heads)?,
        value_heads: width(s.recurrence_value_heads)?,
        state: width(s.recurrence_state)?,
        conv_kernel: width(s.recurrence_conv_kernel)?,
        vocabulary: width(s.vocabulary)?,
    };
    let interval = width(s.recurrence_full_attention_interval)?;
    let layers = width(s.layers)?;
    admit_widths(&widths, width(s.kv_elements)?, interval).map_err(|e| invalid(e.to_string()))?;
    if layers == 0 || layers > 256 {
        return Err(invalid("a hybrid of no layers or more than 256"));
    }
    Ok((widths, layers, layers / interval))
}

/// **The manifest's tensors agree with the declared shape**, read before any chunk: the embedding
/// `[hidden, vocabulary]`, an `attn_q` in each attention layer and an `attn_qkv` in each recurrent
/// one, and no other layer.
fn manifest_agrees(
    manifest: &ExecutionManifest,
    widths: &HybridWidths,
    layers: usize,
    interval: usize,
) -> Result<(), CpuResidentError> {
    let has = |name: &str| manifest.tensors.iter().any(|tensor| tensor.name == name);
    let embedding = manifest
        .tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .ok_or_else(|| invalid("the hybrid manifest has no token_embd.weight"))?;
    if embedding.dimensions != [widths.hidden as u64, widths.vocabulary as u64]
        || has(&format!("blk.{layers}.attn_norm.weight"))
        || (0..layers).any(|layer| {
            let full = (layer + 1).is_multiple_of(interval);
            !has(&format!(
                "blk.{layer}.{}.weight",
                if full { "attn_q" } else { "attn_qkv" }
            ))
        })
    {
        return Err(invalid(
            "the hybrid manifest's tensors and the snapshot's shape disagree",
        ));
    }
    Ok(())
}

/// **What one block of a hybrid's key and value cache costs** (group 18, `get_kv_block_bytes`):
/// sixteen positions of every attention layer's half-precision keys and values; the recurrent
/// layers hold no per-position cache, their state is the working set's
/// ([`working_set`]).
pub(crate) fn kv_block(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    key: u32,
    value: u32,
) -> Result<tenta_device::plugin::repr::KvBlockBytesRepr, CpuResidentError> {
    use tenta_device::plugin::repr::KvBlockBytesRepr;
    let (widths, _, attention_layers) = declared_shape(shape)?;
    if key != KvBlockBytesRepr::ENCODING_FP16 || value != KvBlockBytesRepr::ENCODING_FP16 {
        return Err(invalid("the CPU qwen35-hybrid cache is FP16/FP16"));
    }
    let bytes = (widths.kv() as u64)
        .checked_mul(16 * 2)
        .ok_or_else(|| invalid("a hybrid block's figures overflow"))?;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: key,
        value_encoding: value,
        block_positions: 16,
        cache_layers: attention_layers as u64,
        key_bytes_per_block: bytes,
        value_bytes_per_block: bytes,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    })
}

/// **The working set `seats` hybrid seats of `positions` positions open** (group 18,
/// `working_set_bytes`), under the accounting `mode`:
///
/// - [`PoolMode::Seats`] (every pool kind but `POOL_ONE_BUDGET`): each seat's allocations but its
///   attention caches (the pool blocks'), so its recurrent states and windows, its tables and its
///   working buffers, page charged, with the products' transient tiles beside each seat;
/// - [`PoolMode::OneBudget`] (ABI 50): no seat (the memory contract's C2.2: every seat, the first
///   included, is a record of `P`, `seat_lifecycle`); a hybrid seat holds every buffer it uses (its
///   caches, states, windows, working rows and tiles), so the working set is the id-bound tables alone
///   (`seat_lifecycle::id_table_bytes`), which grow with `seats` by exactly themselves.
///
/// A seat cuts its prompt into chunks of [`crate::hybrid_engine::HYBRID_CHUNK_TOKENS`] whatever
/// `chunk` names.
pub(crate) fn working_set(
    mode: PoolMode,
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
) -> Result<tenta_device::plugin::repr::WorkingSetRepr, CpuResidentError> {
    let (widths, layers, attention_layers) = declared_shape(shape)?;
    if seats == 0
        || positions == 0
        || positions > shape.context
        || chunk == 0
        || chunk > tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS
    {
        return Err(invalid(
            "a hybrid working geometry this backend does not cut",
        ));
    }
    let positions = usize::try_from(positions).map_err(|_| invalid("a hybrid window"))?;
    let list = seat_allocations(&widths, layers, attention_layers, positions)
        .ok_or_else(|| invalid("a hybrid seat's figures overflow"))?;
    if mode == PoolMode::OneBudget {
        // ABI 51: the tables an id bound sizes are the whole of it (C1.4); a seat's working rows and tiles are its record's
        // (the CPU's device is host memory: the working set is already the device's, counted once, no host bytes)
        return crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
            code: vec![id_tables(seats, page)?],
            allocations: Some(crate::seat_lifecycle::ID_TABLES),
            ..tenta_pool_runtime::WorkingParts::default()
        });
    }
    // the attention caches are the pool's: the first `2 · attention_layers` entries of the list
    let rest = &list[2 * attention_layers..];
    let (cache, working) =
        charged(rest, page).ok_or_else(|| invalid("a hybrid seat's charge overflows"))?;
    let peak = worker_peak(&widths)
        .and_then(|peak| crate::memory_budget::charge(peak, page).ok())
        .ok_or_else(|| invalid("a hybrid seat's worker peak overflows"))?;
    // (each figure checked as before)
    cache
        .checked_add(working)
        .and_then(|seat| seat.checked_add(peak))
        .and_then(|seat| seat.checked_mul(seats))
        .ok_or_else(|| invalid("the hybrid working set overflows"))?;
    // every seat's in one entry (the CPU's entries are its ledger's charges, priced at a byte: the review of 7f7bd876a,
    // its High: an entry a seat built a vector of the caller's `seats`, terabytes at a large count)
    let scratch = working
        .checked_add(peak)
        .and_then(|seat| seat.checked_mul(seats))
        .ok_or_else(|| invalid("the hybrid working set overflows"))?;
    let states = cache
        .checked_mul(seats)
        .ok_or_else(|| invalid("the hybrid working set overflows"))?;
    // ABI 51: each seat's working rows, product cells, scores and its products' tiles are pass scratch (C1.3); its
    // recurrent states, windows and their tables are a sequence's state, no part of C1, so they stay unattributed (records
    // of `P` under one budget: `PoolRecords` kinds in ADR-0069 step 4)
    crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
        pass_scratch: vec![scratch],
        unattributed: vec![states],
        allocations: Some(
            (rest.len() as u64)
                .checked_mul(seats)
                .ok_or_else(|| invalid("the hybrid working set overflows"))?,
        ),
        ..tenta_pool_runtime::WorkingParts::default()
    })
}

/// **The id-bound tables of a hybrid workspace of `seats` ids** ([`crate::seat_lifecycle::id_table_bytes`]): the whole
/// of its working set under one budget.
pub(crate) fn id_tables(seats: u64, page: u64) -> Result<u64, CpuResidentError> {
    crate::seat_lifecycle::id_table_bytes(
        seats,
        std::mem::size_of::<Option<HybridSeat>>() as u64,
        page,
    )
    .ok_or_else(|| invalid("the hybrid id tables overflow"))
}

/// **The page-charged bytes `seats` seats of `positions` positions reserve**: each seat's
/// allocations, cache and working, and its products' transient tiles.
pub(crate) fn workspace_charge(
    widths: &HybridWidths,
    layers: usize,
    attention_layers: usize,
    positions: usize,
    seats: u32,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let list = seat_allocations(widths, layers, attention_layers, positions)
        .ok_or_else(|| invalid("a hybrid seat's figures overflow"))?;
    let (cache, working) =
        charged(&list, page).ok_or_else(|| invalid("a hybrid seat's charge overflows"))?;
    let peak = worker_peak(widths)
        .and_then(|peak| crate::memory_budget::charge(peak, page).ok())
        .ok_or_else(|| invalid("a hybrid seat's worker peak overflows"))?;
    cache
        .checked_add(working)
        .and_then(|seat| seat.checked_add(peak))
        .and_then(|seat| seat.checked_mul(u64::from(seats)))
        .ok_or_else(|| invalid("the hybrid workspace overflows"))
}

/// **Whether a model of `model` charged bytes and its `workspace` fit the hybrid budget**
/// (ADR-0016 amendment of 2026-11-01): past `room` — the measured `budget` less what the ledger
/// has promised and not backed — a hybrid is refused by name (`UNSUPPORTED`, naming the profile,
/// the figures and the budget); past a pool budget the operator wrote (`pool_limit`) it is `BUSY`.
pub(crate) fn admit_budget(
    profile: &str,
    model: u64,
    workspace: u64,
    budget: &crate::memory_budget::ResidentBudget,
    room: u64,
    pool_limit: Option<u64>,
) -> Result<(), CpuResidentError> {
    let total = model
        .checked_add(workspace)
        .ok_or_else(|| invalid("the hybrid's charge overflows"))?;
    if total > room {
        return Err(CpuResidentError::unsupported(format!(
            "{profile} on the CPU: {model} bytes of model (weights, constants, bookkeeping) \
                 and {workspace} bytes of seats (key/value cache, recurrent state, working set) \
                 exceed its resident budget: {room} bytes left of {} (MemAvailable {} less the OS \
                 reserve {} = max(vm.min_free_kbytes {}, MemTotal {} / 16, 2 GiB)); nothing was \
                 loaded",
            budget.budget, budget.available, budget.reserve, budget.min_free, budget.total
        )));
    }
    if pool_limit.is_some_and(|limit| total > limit) {
        return Err(CpuResidentError::busy(
            "the hybrid model and its seats exceed the pool budget written",
        ));
    }
    Ok(())
}

/// **What a hybrid begin reserves for its workspace**: every seat's buffers and tiles, pages
/// charged, after the manifest is held to the snapshot's shape and the model to its budget.
/// Answers `(positions, workspace)`; `positions` is each seat's window: the policy's selected
/// context, or a pool in positions shared out between the seats.
pub(crate) fn begin_workspace(
    manifest: &ExecutionManifest,
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    budget: &crate::memory_budget::ResidentBudget,
    room: u64,
    page: u64,
) -> Result<(u64, u64), CpuResidentError> {
    let (widths, layers, attention_layers) = declared(snapshot)?;
    let interval = usize::try_from(snapshot.shape.recurrence_full_attention_interval)
        .map_err(|_| invalid("a hybrid interval"))?;
    manifest_agrees(manifest, &widths, layers, interval)?;
    // **A pool in positions is cut into the seats' windows** (TF-P02-104 slice 3): a hybrid seat
    // holds its whole window from the seal, so a pool of `P` positions over `s` seats is `s` windows
    // of `P / s` positions (whole blocks of 16), never more than the selected window; the other
    // kinds give every seat the selected window, held to the budget below.
    let positions = match policy.pool_kind {
        WorkspacePolicyRepr::POOL_POSITIONS if policy.seats != 0 => {
            let share = policy.pool_value / u64::from(policy.seats) / 16 * 16;
            policy.selected_context.min(share)
        }
        _ => policy.selected_context,
    };
    if policy.seats == 0
        || positions == 0
        || positions > snapshot.shape.context
        || !matches!(
            policy.pool_kind,
            WorkspacePolicyRepr::POOL_WHOLE
                | WorkspacePolicyRepr::POOL_POSITIONS
                | WorkspacePolicyRepr::POOL_FIT_DEVICE
                | WorkspacePolicyRepr::POOL_FIT_BUDGET
                // ABI 50: no seat reserved here, every seat a record of `P` (`seat_lifecycle`, C2.2)
                | WorkspacePolicyRepr::POOL_ONE_BUDGET
        )
    {
        return Err(invalid(
            "the hybrid seat policy is not one this backend serves (seats, and a window within \
             the model's context)",
        ));
    }
    let seat = workspace_charge(
        &widths,
        layers,
        attention_layers,
        usize::try_from(positions).map_err(|_| invalid("a hybrid window"))?,
        1,
        page,
    )?;
    let pool_limit =
        (policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET).then_some(policy.pool_value);
    // **under one budget the begin reserves no seat** (the memory contract's C2.2): every seat, the first included, is a
    // record of `P` made at `acquire_seat`; the begin holds the id-bound tables, and is still held to a model that can serve
    // one request (its weights and one seat fit the room, and one seat's record fits `P`). Every other pool kind reserves one seat's worth here, so a model that
    // loads serves a request, the others reserved by `acquire_seat` (ADR-0067).
    //
    // **The seat the begin holds `P` and the room to is the least any plan serves a request with** (decision 9 of
    // ADR-0069's amendment of 2026-11-23): the plan arrives after the begin (group 24's word names the load), and one that
    // names a key/value disk store (role 21) serves the request whose window passes the budget from the tier, stepping
    // with the tier's floor on the card ([`floor_seat`]). The whole window's check is [`whole_window_refusal`]'s,
    // answered by the plan word of a plan that names no store (and by the seal of a load sent no plan).
    if crate::placement::pool_mode(policy) == PoolMode::OneBudget {
        let floor = floor_seat(&widths, layers, attention_layers, positions, page)?;
        crate::seat_lifecycle::admit_one_seat("qwen35-hybrid", policy, floor.min(seat))?;
        let tables = id_tables(u64::from(policy.seats), page)?;
        admit_budget(
            "qwen35-hybrid",
            model,
            floor
                .min(seat)
                .checked_add(tables)
                .ok_or_else(|| invalid("the hybrid workspace overflows"))?,
            budget,
            room,
            pool_limit,
        )?;
        return Ok((positions, tables));
    }
    admit_budget("qwen35-hybrid", model, seat, budget, room, pool_limit)?;
    Ok((positions, seat))
}

/// **One seat's record at the key/value disk tier's floor**: what a load whose plan names the tier draws from `P` for
/// the request it serves from the tier. The seat is the window's in everything but its key/value planes (its working
/// rows, its attention scores and its row of the block table are the window's whatever the tier holds: the review of
/// this rule, its High), and its planes are the whole extents the floor's blocks lie in
/// ([`crate::kv_tier::floor_positions`], `kv_arena::extent_positions_for`: a pool backs an extent whole). Never past
/// the whole window's record.
pub(crate) fn floor_seat(
    widths: &HybridWidths,
    layers: usize,
    attention_layers: usize,
    positions: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let window = usize::try_from(positions).map_err(|_| invalid("a hybrid window"))?;
    let whole = workspace_charge(widths, layers, attention_layers, window, 1, page)?;
    // (the planes are the seat list's first allocations: a key and a value plane an attention layer)
    let planes = |positions: usize| {
        seat_allocations(widths, layers, attention_layers, positions)?
            .into_iter()
            .take(2 * attention_layers)
            .try_fold(0_u64, |total, (_, bytes)| {
                total.checked_add(crate::memory_budget::charge(bytes, page).ok()?)
            })
    };
    crate::kv_tier::floor_record(window, widths.kv(), whole, planes)
        .ok_or_else(|| invalid("a hybrid seat's floor overflows"))
}

/// **Why a one-budget hybrid load cannot serve one request of its whole window out of `P` and its room**, `None` where
/// it can (and for every other pool kind, whose begin reserved its seats): the refusal [`begin_workspace`] owes a plan
/// that names no key/value disk store, in the words it always had (`P` short of one seat's record, then the model and
/// one seat past the resident budget). Read at the begin, with the begin's figures.
pub(crate) fn whole_window_refusal(
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    budget: &crate::memory_budget::ResidentBudget,
    room: u64,
    page: u64,
) -> Result<Option<CpuResidentError>, CpuResidentError> {
    if crate::placement::pool_mode(policy) != PoolMode::OneBudget {
        return Ok(None);
    }
    let (widths, layers, attention_layers) = declared(snapshot)?;
    let seat = workspace_charge(
        &widths,
        layers,
        attention_layers,
        usize::try_from(policy.selected_context).map_err(|_| invalid("a hybrid window"))?,
        1,
        page,
    )?;
    let tables = id_tables(u64::from(policy.seats), page)?;
    Ok(whole_window_refusal_of(
        "qwen35-hybrid",
        policy,
        model,
        (seat, tables),
        budget,
        room,
    ))
}

/// **[`whole_window_refusal`] for either decoder**: `seat` the whole window's record and `tables` the id-bound tables
/// of a one-budget load named `name`, refused in the begin's own words where `P` is short of the record or the model
/// and the record pass the resident budget.
pub(crate) fn whole_window_refusal_of(
    name: &'static str,
    policy: &WorkspacePolicyRepr,
    model: u64,
    (seat, tables): (u64, u64),
    budget: &crate::memory_budget::ResidentBudget,
    room: u64,
) -> Option<CpuResidentError> {
    let pool_limit =
        (policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET).then_some(policy.pool_value);
    crate::seat_lifecycle::admit_one_seat(name, policy, seat)
        .and_then(|()| {
            admit_budget(
                name,
                model,
                seat.checked_add(tables)
                    .ok_or_else(|| invalid("the workspace overflows"))?,
                budget,
                room,
                pool_limit,
            )
        })
        .err()
}

/// The sealed program, its seats, the workspace bytes they back and the model bytes the seal
/// copied.
pub(crate) type SealedHybrid = (Arc<HybridProgram>, Vec<Option<HybridSeat>>, u64, u64);

/// **The sealed program and its seats**: the program read in place from `weights`, held to the
/// snapshot's shape, one seat per policy seat at the served window, and the bytes they back — the
/// seats' actual allocation list, held to the shape's and to the begin's reservation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn seal(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    snapshot: &ModelSnapshotRepr,
    weights: &Arc<Vec<u8>>,
    constants: &[u8],
    prompt_compute: crate::encoder_int::Compute,
    decode_compute: crate::encoder_int::Compute,
    seats: u32,
    one_budget: bool,
    positions: usize,
    reserved: u64,
    page: u64,
) -> Result<SealedHybrid, CpuResidentError> {
    let (declared_widths, layers, attention_layers) = declared(snapshot)?;
    let mut program = HybridProgram::new(metadata, constants, weights.len())
        .map_err(|e| invalid(e.to_string()))?;
    program.prompt_compute = prompt_compute;
    program.decode_compute = decode_compute;
    // the words no row answers (ABI 85)
    program.suppressed = snapshot.shape.suppressed.ids().to_vec();
    if program.widths != declared_widths
        || program.layers.len() != layers
        || program.attention_layers() != attention_layers
    {
        return Err(invalid(
            "the hybrid program and its snapshot's shape disagree",
        ));
    }
    let expected = seat_allocations(&program.widths, layers, attention_layers, positions)
        .ok_or_else(|| invalid("a hybrid seat's figures overflow"))?;
    // **No seat is allocated at the seal** (ADR-0067 step 3): the ids run `0..seats` and each seat's
    // buffers are made by `acquire_seat` (or by the first word that names the seat). One probe seat
    // is made and dropped here so the shape's list is held to what a seat really allocates.
    {
        let probe = program
            .seat(positions)
            .map_err(|e| CpuResidentError::busy(e.to_string()))?;
        if probe.allocations() != expected {
            return Err(invalid(
                "a hybrid seat's buffers are not the list its shape names",
            ));
        }
    }
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(seats as usize)
        .map_err(|e| CpuResidentError::busy(e.to_string()))?;
    prepared.resize_with(seats as usize, || None);
    let backed = 0_u64;
    // the begin's reservation: under one budget the id-bound tables (no seat, C2.2), else one seat
    let planned = if one_budget {
        id_tables(u64::from(seats), page)?
    } else {
        workspace_charge(
            &program.widths,
            layers,
            attention_layers,
            positions,
            1,
            page,
        )?
    };
    if planned > reserved {
        return Err(invalid("the hybrid seats exceed the reserved workspace"));
    }
    let copied = crate::memory_budget::charge(program.copied_bytes(), page)
        .map_err(|e| invalid(format!("{e:?}")))?;
    Ok((Arc::new(program), prepared, backed, copied))
}

/// **A hybrid's cache bytes**: every seat's attention caches and recurrent states and windows, page
/// charged as the seal allocated them; `None` for every other model.
pub(crate) fn cache_bytes(row: &crate::encoder_load::CpuResidentLoad) -> Option<u64> {
    let program = row.hybrid.as_ref()?;
    let list = seat_allocations(
        &program.widths,
        program.layers.len(),
        program.attention_layers(),
        row.positions,
    )?;
    let (cache, _) = charged(&list, crate::placement::page_bytes())?;
    // the seats made now (claimed ones included): an id acquired alone under a shared budget holds no buffers
    cache.checked_mul(crate::seat_lifecycle::made_count(row))
}

/// **What one seat of a sealed hybrid reserves and backs** (page charged): the reservation is the
/// seat's buffers and its products' tiles, the backing the buffers alone.
pub(crate) fn seat_charges(row: &crate::encoder_load::CpuResidentLoad) -> Option<(u64, u64)> {
    let program = row.hybrid.as_ref()?;
    let page = crate::placement::page_bytes();
    let list = seat_allocations(
        &program.widths,
        program.layers.len(),
        program.attention_layers(),
        row.positions,
    )?;
    let (cache, working) = charged(&list, page)?;
    let peak = worker_peak(&program.widths)
        .and_then(|peak| crate::memory_budget::charge(peak, page).ok())?;
    let backed = cache.checked_add(working)?;
    Some((backed.checked_add(peak)?, backed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::status::Status;

    fn snapshot(shape: tenta_core_types::ModelShape) -> ModelSnapshotRepr {
        let recurrence = shape.recurrence.expect("a recurrence");
        let mut snapshot: ModelSnapshotRepr = zeroed_snapshot();
        snapshot.shape.layers = shape.layers as u64;
        snapshot.shape.hidden = shape.hidden as u64;
        snapshot.shape.feed_forward = shape.feed_forward as u64;
        snapshot.shape.query_heads = shape.query_heads as u64;
        snapshot.shape.kv_heads = shape.kv_heads as u64;
        snapshot.shape.head_dim = shape.head_dim as u64;
        snapshot.shape.kv_elements = shape.kv_elements as u64;
        snapshot.shape.rotary_dim = shape.rotary_dim as u64;
        snapshot.shape.context = shape.context as u64;
        snapshot.shape.vocabulary = shape.vocabulary as u64;
        snapshot.shape.recurrence_present = 1;
        snapshot.shape.recurrence_state = recurrence.state as u64;
        snapshot.shape.recurrence_key_heads = recurrence.key_heads as u64;
        snapshot.shape.recurrence_value_heads = recurrence.value_heads as u64;
        snapshot.shape.recurrence_conv_kernel = recurrence.conv_kernel as u64;
        snapshot.shape.recurrence_full_attention_interval =
            recurrence.full_attention_interval as u64;
        snapshot
    }

    /// A snapshot whose every field is zero but the shape the test writes.
    fn zeroed_snapshot() -> ModelSnapshotRepr {
        let hash = tenta_device::plugin::repr::ContentHashRepr::ZERO;
        ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: hash,
            source_artifact_length: 0,
            profile: tenta_device::plugin::repr::ProfileRefRepr::new(
                "qwen35-hybrid",
                1,
                hash,
                hash,
            )
            .expect("a reference"),
            shape_hash: hash,
            shape: tenta_device::plugin::repr::ModelShapeRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
                layers: 0,
                hidden: 0,
                feed_forward: 0,
                query_heads: 0,
                kv_heads: 0,
                head_dim: 0,
                kv_elements: 0,
                rotary_dim: 0,
                rope_base_bits: 0,
                epsilon_bits: 0,
                context: 0,
                vocabulary: 0,
                recurrence_present: 0,
                recurrence_reserved: 0,
                gdp: [0; 4],
                recurrence_state: 0,
                recurrence_key_heads: 0,
                recurrence_value_heads: 0,
                recurrence_conv_kernel: 0,
                recurrence_full_attention_interval: 0,
                moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
                stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
                kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
                suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
            },
            pinned_model_hash: hash,
            pinned_processors_hash: hash,
            pinned_configuration_hash: hash,
            snapshot_hash: hash,
        }
    }

    fn qwen35(
        layers: usize,
        hidden: usize,
        feed_forward: usize,
        query_heads: usize,
        kv_heads: usize,
        value_heads: usize,
    ) -> tenta_core_types::ModelShape {
        tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers,
            hidden,
            feed_forward,
            query_heads,
            kv_heads,
            head_dim: 256,
            kv_elements: kv_heads * 256,
            rotary_dim: 64,
            rope_base: 10_000_000.0,
            epsilon: 1.0e-6,
            context: 262_144,
            vocabulary: 248_320,
            recurrence: Some(tenta_core_types::RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
        }
    }

    /// **Under its own budget (ADR-0016 amendment of 2026-11-01) Qwen 3.8 27B is admitted when the
    /// memory is available and refused by name when it is not; 0.8B and 4B fit a small machine**,
    /// each with its file's weights and a whole 8,192-position window. The 27B's model charge is
    /// its stock `Q4_K_M` file's 16,810,714,336 bytes (ADR-0016 amendment of 2026-10-17). The
    /// budgets are figures written here (no 27B is loaded): this machine's 64 GiB with 55 GiB
    /// available, and an artificially small 16 GiB machine with 12 GiB available.
    ///
    /// **Mutation caught:** a 4 GiB policy applied to the hybrid (the 27B would be refused
    /// on the big machine), the budget check dropped (the 27B would pass on the small one), the
    /// refusal turned into a retryable `BUSY` or no longer naming the profile and its figures, or the
    /// small models' seats counted so wide that they no longer fit.
    #[test]
    fn the_27b_hybrid_fits_its_own_budget_when_memory_is_there_and_is_refused_by_name_when_not() {
        let gib = 1_u64 << 30;
        let page = 4096;
        let charge = |bytes: u64| crate::memory_budget::charge(bytes, page).expect("a charge");
        let big = crate::memory_budget::ResidentBudget::measure(
            Some(64 * gib),
            Some(55 * gib),
            Some(67 << 20),
        )
        .expect("measured");
        let small = crate::memory_budget::ResidentBudget::measure(
            Some(16 * gib),
            Some(12 * gib),
            Some(45 << 20),
        )
        .expect("measured");
        assert_eq!(small.budget, 10 * gib);
        for (shape, weights, fits_small) in [
            (qwen35(24, 1024, 3584, 8, 2, 16), 532_517_120_u64, true),
            (qwen35(32, 2560, 9216, 16, 4, 32), 2_740_937_888, true),
            (qwen35(64, 5120, 17408, 24, 4, 48), 16_810_714_336, false),
        ] {
            let (widths, layers, attention) = declared(&snapshot(shape)).expect("declared");
            assert_eq!(attention, layers / 4);
            let workspace =
                workspace_charge(&widths, layers, attention, 8192, 1, page).expect("a workspace");
            let model = charge(weights);
            let on_big = admit_budget("qwen35-hybrid", model, workspace, &big, big.budget, None);
            assert!(on_big.is_ok(), "{layers} layers on 55 GiB: {on_big:?}");
            let on_small = admit_budget(
                "qwen35-hybrid",
                model,
                workspace,
                &small,
                small.budget,
                None,
            );
            if fits_small {
                assert!(on_small.is_ok(), "{layers} layers on 12 GiB: {on_small:?}");
            } else {
                let refusal = on_small.expect_err("the 27B does not fit 12 GiB available");
                assert_eq!(refusal.status(), Status::UNSUPPORTED);
                for named in [
                    "qwen35-hybrid",
                    "resident budget",
                    &small.budget.to_string(),
                    &small.available.to_string(),
                    &small.reserve.to_string(),
                    &model.to_string(),
                    &workspace.to_string(),
                ] {
                    assert!(
                        refusal.reason.contains(named),
                        "{named}: {}",
                        refusal.reason
                    );
                }
            }
        }
        // what the ledger promised is off the room: the 4B is refused by name when only a
        // little of the measured budget is left
        let (widths, layers, attention) =
            declared(&snapshot(qwen35(32, 2560, 9216, 16, 4, 32))).expect("declared");
        let workspace =
            workspace_charge(&widths, layers, attention, 8192, 1, page).expect("a workspace");
        let refused = admit_budget(
            "qwen35-hybrid",
            charge(2_740_937_888),
            workspace,
            &big,
            gib,
            None,
        )
        .expect_err("1 GiB of room");
        assert_eq!(refused.status(), Status::UNSUPPORTED);
        // a pool budget the operator wrote is busy, not refused by name
        let busy = admit_budget(
            "qwen35-hybrid",
            1 << 30,
            1 << 20,
            &big,
            big.budget,
            Some(1 << 29),
        )
        .expect_err("past the written pool");
        assert_eq!(busy.status(), Status::BUSY);
    }

    /// A manifest of a hybrid's geometry, as [`manifest_agrees`] reads one: the embedding and each layer's mixer.
    fn manifest_of(
        template: &ExecutionManifest,
        widths: &HybridWidths,
        layers: usize,
    ) -> ExecutionManifest {
        let tensor = |name: String, dimensions: Vec<u64>| {
            tenta_execution_artifact::ManifestTensorDescriptor {
                name,
                dimensions,
                ..template.tensors[0].clone()
            }
        };
        let mut tensors = vec![tensor(
            "token_embd.weight".into(),
            vec![widths.hidden as u64, widths.vocabulary as u64],
        )];
        tensors.extend((0..layers).map(|layer| {
            let full = (layer + 1) % 4 == 0;
            tensor(
                format!(
                    "blk.{layer}.{}.weight",
                    if full { "attn_q" } else { "attn_qkv" }
                ),
                vec![1],
            )
        }));
        ExecutionManifest {
            tensors,
            ..template.clone()
        }
    }

    /// **A shape the CPU does not compute is refused before anything is reserved**: no recurrence, a
    /// rotary wider than the head, value heads that the key heads do not tile, a window of no rows.
    /// **A one-budget begin reserves no seat** (the memory contract's C2.2): from a manifest of the 0.8B's
    /// geometry, `begin_workspace` under `POOL_ONE_BUDGET` reserves the id-bound tables alone (what the
    /// planning word answers, [`working_set`]), while it is still held to a model that can serve one request
    /// (weights, one seat and the tables within the room: a room one byte short of that is refused; and `P`
    /// itself must hold one seat's record: a `P` one page short of it is refused `UNSUPPORTED` by name); under
    /// `POOL_WHOLE` it reserves one seat, as before.
    ///
    /// **Mutation caught:** a one-budget begin that reserves the first seat, one no longer held to a model
    /// that serves a request, or one that does not hold `P` to a seat's record; a begin held to the whole window (a
    /// tiered plan's load is refused before its plan arrives), a window owed to nobody (a plan with no store starts
    /// and serves no request), a floor past the window; a floor seat figured wholly at the floor's positions (the
    /// window's scores and block row, or the extents' blocks, left out: a start that cannot make its first seat).
    #[test]
    fn a_one_budget_begin_reserves_the_id_tables_and_no_seat() {
        let _lock = crate::host::plugin_lock();
        crate::host::reset();
        let fixture = crate::encoder_load::tests::fixture(&mut crate::executor::backend());
        // the begin holds `P` in the device's own granules (16 KiB on macOS), so the test's figures are cut in them
        let page = crate::placement::page_bytes();
        let snapshot = snapshot(qwen35(24, 1024, 3584, 8, 2, 16));
        let (widths, layers, attention) = declared(&snapshot).expect("a shape");
        let manifest = manifest_of(&fixture.manifest, &widths, layers);
        let budget = crate::memory_budget::ResidentBudget::measure(
            Some(64 << 30),
            Some(48 << 30),
            Some(64 << 20),
        )
        .expect("a budget");
        let positions = 16_384_u64;
        let seat = workspace_charge(&widths, layers, attention, positions as usize, 1, page)
            .expect("a seat");
        let tables = id_tables(32, page).expect("the tables");
        let policy = |pool_kind| WorkspacePolicyRepr {
            seats: 32,
            selected_context: positions,
            pool_kind,
            pool_value: 1 << 40,
            ..fixture.policy
        };
        let model = 1 << 20;
        let begin = |kind, room| {
            begin_workspace(
                &manifest,
                &snapshot,
                &policy(kind),
                model,
                &budget,
                room,
                page,
            )
        };
        let one = WorkspacePolicyRepr::POOL_ONE_BUDGET;
        assert_eq!(
            begin(one, u64::MAX).expect("a one-budget begin").1,
            tables,
            "the id-bound tables, no seat"
        );
        let planned = working_set(
            PoolMode::OneBudget,
            &snapshot.shape,
            32,
            positions,
            256,
            page,
        )
        .expect("a figure");
        assert_eq!(planned.bytes, tables, "what the planning word answers");
        // **the begin holds the room and `P` to the seat at the tier's floor** (the least any plan serves with), and
        // owes the whole window to a plan that names no key/value disk store ([`whole_window_refusal`])
        let floor = floor_seat(&widths, layers, attention, positions, page).expect("the floor");
        assert!(
            floor < seat,
            "a window of 16,384 is past the floor's extents"
        );
        // **the floor seat is the window's seat but for its key/value planes**: a seat made for the tier allocates the
        // window's working rows, scores and block-table row, and its pool backs the floor's blocks in whole extents
        let at_the_floor = workspace_charge(
            &widths,
            layers,
            attention,
            crate::kv_tier::floor_positions(),
            1,
            page,
        )
        .expect("a seat of the floor's positions");
        let scores = |window: u64| 32 * (window + widths.head_dim as u64) * 4;
        assert!(
            floor >= at_the_floor + scores(positions) - scores(272) - page,
            "the window's scores are the seat's: {floor} over {at_the_floor}"
        );
        let wider = floor_seat(&widths, layers, attention, 2 * positions, page).expect("a floor");
        assert!(
            wider >= floor + scores(2 * positions) - scores(positions) - page,
            "a wider window is a larger floor seat: {wider} over {floor}"
        );
        let extent = crate::kv_arena::extent_positions_for(widths.kv(), 17);
        assert!(extent > 272 && (extent as u64) < positions, "{extent}");
        assert!(
            floor
                >= workspace_charge(&widths, layers, attention, extent, 1, page)
                    .expect("a seat of one extent"),
            "the floor's blocks are backed in whole extents"
        );
        assert_eq!(
            floor_seat(&widths, layers, attention, extent as u64, page).expect("a floor"),
            workspace_charge(&widths, layers, attention, extent, 1, page).expect("a seat"),
            "a window within the floor's extents is its own record"
        );
        let owed = |pool_value: u64, room: u64| {
            whole_window_refusal(
                &snapshot,
                &WorkspacePolicyRepr {
                    pool_value,
                    ..policy(one)
                },
                model,
                &budget,
                room,
                page,
            )
            .expect("figures")
        };
        let room = model + seat + tables;
        assert!(begin(one, room).is_ok());
        assert!(owed(1 << 40, room).is_none(), "the whole window fits");
        assert!(
            begin(one, room - 1).is_ok(),
            "a room short of the window is a tiered plan's to serve"
        );
        let refused = owed(1 << 40, room - 1).expect("the window is owed");
        assert_eq!(refused.status(), Status::UNSUPPORTED);
        assert!(
            refused.reason.contains("resident budget"),
            "{}",
            refused.reason
        );
        let least = model + floor + tables;
        assert!(begin(one, least).is_ok());
        assert!(
            begin(one, least - 1).is_err(),
            "still held to one request at the floor"
        );
        // `P` itself must hold the floor seat's record at the begin, and one whole seat's for a plan with no store
        let short = |pool_value: u64| {
            begin_workspace(
                &manifest,
                &snapshot,
                &WorkspacePolicyRepr {
                    pool_value,
                    ..policy(one)
                },
                model,
                &budget,
                u64::MAX,
                page,
            )
        };
        let refused = short(floor - page).expect_err("P a page short of the floor seat");
        assert_eq!(refused.status(), Status::UNSUPPORTED);
        assert!(
            refused.reason.contains("one seat's record"),
            "{}",
            refused.reason
        );
        assert!(short(floor).is_ok(), "P of the floor seat begins");
        assert!(short(seat - page).is_ok(), "a tiered plan's to serve");
        let refused = owed(seat - page, u64::MAX).expect("P a page short of one seat");
        assert_eq!(refused.status(), Status::UNSUPPORTED);
        assert!(
            refused.reason.contains("one seat's record"),
            "{}",
            refused.reason
        );
        assert!(
            owed(seat, u64::MAX).is_none(),
            "P of exactly one seat serves one request"
        );
        assert!(
            owed(1, 0).is_some() && {
                let whole = WorkspacePolicyRepr {
                    pool_value: 1,
                    ..policy(WorkspacePolicyRepr::POOL_WHOLE)
                };
                whole_window_refusal(&snapshot, &whole, model, &budget, 0, page)
                    .expect("figures")
                    .is_none()
            },
            "only a one-budget begin owes it: every other kind reserved its seats"
        );
        assert_eq!(
            begin(WorkspacePolicyRepr::POOL_WHOLE, u64::MAX)
                .expect("a whole begin")
                .1,
            seat,
            "every other kind reserves one seat"
        );
        crate::host::reset();
    }

    /// **The memory contract's C6 on the CPU's hybrid** (ABI 51): for the 0.8B, 4B and 27B shapes at 32 ids, the planning
    /// word under one budget answers its whole working set as `code`, the id-bound tables ([`id_tables`]), with no pass
    /// scratch (a seat's working rows and tiles are its record's, C2.2) and nothing unattributed, and those parts beside the
    /// model's charge add to what a one-budget begin with `P` at one seat's record reserves (the ledger's model and workspace
    /// charge), within a page a part; under every other pool kind each seat's working rows, cells, scores and tiles are the pass
    /// scratch and its states and windows stay unattributed.
    ///
    /// **Mutation caught:** a part dropped (its bytes left unattributed), a part inflated past the charge or the ledger, or a
    /// begin that reserves the first seat (no part of C1) under one budget.
    #[test]
    fn the_hybrids_working_set_parts_are_what_its_one_budget_begin_holds() {
        let _lock = crate::host::plugin_lock();
        crate::host::reset();
        let fixture = crate::encoder_load::tests::fixture(&mut crate::executor::backend());
        let page = 4096;
        let budget = crate::memory_budget::ResidentBudget::measure(
            Some(64 << 30),
            Some(48 << 30),
            Some(64 << 20),
        )
        .expect("a budget");
        let (ids, positions) = (32_u32, 4096_u64);
        for shape in [
            qwen35(24, 1024, 3584, 8, 2, 16),
            qwen35(32, 2560, 9216, 16, 4, 32),
            qwen35(64, 5120, 17408, 24, 4, 48),
        ] {
            let snapshot = snapshot(shape);
            let (widths, layers, attention) = declared(&snapshot).expect("a shape");
            let manifest = manifest_of(&fixture.manifest, &widths, layers);
            let seat = workspace_charge(&widths, layers, attention, positions as usize, 1, page)
                .expect("a seat");
            let policy = crate::working_set_parts_tests::smallest_p(
                WorkspacePolicyRepr {
                    seats: ids,
                    selected_context: positions,
                    ..fixture.policy
                },
                seat,
            );
            let model = 1 << 20;
            let (_, workspace) = begin_workspace(
                &manifest,
                &snapshot,
                &policy,
                model,
                &budget,
                u64::MAX,
                page,
            )
            .expect("a one-budget begin at the smallest P");
            let planned = working_set(
                PoolMode::OneBudget,
                &snapshot.shape,
                u64::from(ids),
                positions,
                256,
                page,
            )
            .expect("a planned working set");
            crate::working_set_parts_tests::hold_the_parts_to_the_ledger(
                &format!("qwen35-hybrid layers={layers} hidden={}", widths.hidden),
                model,
                &planned,
                crate::working_set_parts_tests::Named {
                    code: id_tables(u64::from(ids), page).expect("the id tables"),
                    ..crate::working_set_parts_tests::Named::default()
                },
                model + workspace,
            );
            // under every other pool kind: the seats' pass buffers are the scratch, their states and windows unattributed
            let seats = working_set(PoolMode::Seats, &snapshot.shape, 2, positions, 256, page)
                .expect("a seats working set");
            let list = seat_allocations(&widths, layers, attention, positions as usize)
                .expect("a seat's list");
            let (_, working) = charged(&list, page).expect("a charge");
            let peak = crate::memory_budget::charge(worker_peak(&widths).expect("a peak"), page)
                .expect("a charge");
            assert_eq!(seats.pass_scratch_bytes, 2 * (working + peak));
            println!(
                "tenta-cpu qwen35-hybrid layers={layers} positions={positions} seat_pass_scratch={} (working={working} \
                 tiles={peak}, inside each seat's record under one budget)",
                working + peak
            );
            let (states, _) = charged(&list[2 * attention..], page).expect("a charge");
            assert_eq!(seats.budgeted - seats.attributed_bytes(), 2 * states);
            seats.admit().expect("a report the host admits");
        }
        crate::host::reset();
    }

    #[test]
    fn periodic_cpu_placement_rejects_gdp_before_sizing() {
        let mut shape = snapshot(qwen35(24, 1024, 3584, 8, 2, 16)).shape;
        assert!(declared_shape(&shape).is_ok());
        shape.gdp = tenta_device::plugin::repr::ModelShapeRepr::nemochonk_nano().gdp;
        assert!(declared_shape(&shape).is_err());
        assert!(working_set(PoolMode::OneBudget, &shape, 4, 4096, 256, 4096).is_err());
    }

    /// **The plan word prices a hybrid's parts scratch where the load makes one, by the load's own figure**
    /// (`plugin::with_parts`, `hybrid_engine::parts_bytes`, `encoder_load::charge_parts`): for the 0.8B and the 4B
    /// shapes a window whose keys stay below [`crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES`] under a plan with no
    /// disk tier is answered unchanged; from the first window that reaches it, and at any window under a plan that
    /// names the tier, the answer grows by the page charge of 32 rows' scores over the window and their sums, every
    /// query head, as one pass-scratch part of one allocation, and the host admits it.
    ///
    /// **Mutation caught:** a scratch priced for a window that never reads in parts, one left out under a tiered plan
    /// or at the threshold, a price that is not the buffer's bytes.
    #[test]
    fn the_plan_word_prices_the_parts_scratch_the_load_makes() {
        use crate::hybrid_engine::{IN_PLACE_PARTS_KEY_BYTES, parts_bytes, reads_in_parts};
        let page = 4096;
        for shape in [
            qwen35(24, 1024, 3584, 8, 2, 16),
            qwen35(32, 2560, 9216, 16, 4, 32),
        ] {
            let shape = snapshot(shape).shape;
            let (widths, _, _) = declared_shape(&shape).expect("a shape");
            // (a target that reads no context in memory in parts has no threshold window: the tiered case alone)
            let from = IN_PLACE_PARTS_KEY_BYTES
                .div_ceil(widths.kv() * 2)
                .min(1 << 20);
            let sized = working_set(PoolMode::OneBudget, &shape, 4, 4096, 256, page)
                .expect("a working set");
            for positions in [4096, from - 1] {
                assert!(!reads_in_parts(widths.parts(), positions, false));
                assert_eq!(parts_bytes(widths.parts(), positions, false), Some(0));
                let same = crate::plugin::with_parts(sized, &shape, positions as u64, false, page)
                    .expect("priced");
                assert_eq!(
                    (same.bytes, same.pass_scratch_bytes, same.allocations),
                    (sized.bytes, sized.pass_scratch_bytes, sized.allocations),
                    "a window of {positions} reads no context in parts"
                );
            }
            let in_memory: &[(usize, bool)] = if crate::hybrid_engine::IN_MEMORY_PARTS {
                &[(from, false), (65_536, false)]
            } else {
                &[]
            };
            for &(positions, tiered) in in_memory.iter().chain(&[(4096, true)]) {
                assert!(reads_in_parts(widths.parts(), positions, tiered));
                let bytes = (32 * widths.query_heads * (positions + widths.head_dim) * 4) as u64;
                assert_eq!(parts_bytes(widths.parts(), positions, tiered), Some(bytes));
                let charge = crate::memory_budget::charge(bytes, page).expect("a charge");
                let priced =
                    crate::plugin::with_parts(sized, &shape, positions as u64, tiered, page)
                        .expect("priced");
                assert_eq!(
                    (
                        priced.bytes - sized.bytes,
                        priced.budgeted - sized.budgeted,
                        priced.pass_scratch_bytes - sized.pass_scratch_bytes,
                        priced.allocations - sized.allocations
                    ),
                    (charge, charge, charge, 1),
                    "a window of {positions}, tiered {tiered}"
                );
                priced.admit().expect("a report the host admits");
            }
        }
    }

    /// **Under one budget the working set prices no seat, and grows with the ids by exactly the id-bound
    /// tables** (ABI 50, ADR-0013 amendment of 2026-11-14, point 4; the memory plan's A8 and A15; the
    /// memory contract's C2.2): for the 0.8B, 4B and 27B shapes the answer is the id-bound tables alone
    /// ([`id_tables`]: every seat, the first included, is a record of `P`), so the answer at 1,024 ids less
    /// the answer at one is exactly the tables at 1,024 less the tables at one, and far less than one seat;
    /// under every other pool kind the answer is what it was: a seat's non-cache part times the seats.
    ///
    /// **Mutation caught:** a one-budget answer that prices a seat (the begin's), one that multiplies a
    /// seat by the ids, or a `Seats` answer moved by the accounting.
    #[test]
    fn under_one_budget_the_working_set_prices_no_seat_and_grows_by_the_id_tables() {
        let page = 4096;
        for shape in [
            qwen35(24, 1024, 3584, 8, 2, 16),
            qwen35(32, 2560, 9216, 16, 4, 32),
            qwen35(64, 5120, 17408, 24, 4, 48),
        ] {
            let s = snapshot(shape).shape;
            let positions = 8192;
            let one =
                working_set(PoolMode::OneBudget, &s, 1, positions, 256, page).expect("one id");
            let many = working_set(PoolMode::OneBudget, &s, 1024, positions, 256, page)
                .expect("1,024 ids");
            let tables = |ids: u64| id_tables(ids, page).expect("the id tables");
            assert_eq!(
                (one.bytes, many.bytes),
                (tables(1), tables(1024)),
                "the id-bound tables alone"
            );
            assert_eq!(
                many.bytes - one.bytes,
                tables(1024) - tables(1),
                "the slope is exactly the id-bound tables"
            );
            let (widths, layers, attention) = declared_shape(&s).expect("a shape");
            let seat = workspace_charge(&widths, layers, attention, positions as usize, 1, page)
                .expect("a seat");
            assert!(one.bytes < seat, "no seat priced");
            assert_eq!(
                one.host_held_bytes, 0,
                "the CPU's working set is its device's"
            );
            one.admit().expect("a report the host admits");
            assert!(
                working_set(PoolMode::OneBudget, &s, 0, 4096, 256, page).is_err(),
                "no ids is no working set"
            );
            many.admit().expect("a report the host admits");
            let seats_one =
                working_set(PoolMode::Seats, &s, 1, positions, 256, page).expect("one seat");
            let seats_many =
                working_set(PoolMode::Seats, &s, 1024, positions, 256, page).expect("seats");
            assert_eq!(seats_many.bytes, 1024 * seats_one.bytes);
            assert_eq!(seats_many.allocations, 1024 * seats_one.allocations);
            // **a seat count past any id bound answers a figure or INVALID, never a vector of its seats** (the review
            // of 7f7bd876a, its High; mutation by reading, not run: an entry a seat would build 2^32 entries, 32 GiB)
            let huge = working_set(
                PoolMode::Seats,
                &s,
                u64::from(u32::MAX),
                positions,
                256,
                page,
            )
            .expect("a figure at u32::MAX seats");
            assert_eq!(huge.bytes, u64::from(u32::MAX) * seats_one.bytes);
            assert!(
                working_set(PoolMode::Seats, &s, u64::MAX, positions, 256, page).is_err(),
                "an overflowing count is INVALID"
            );
        }
    }

    #[test]
    fn a_shape_the_cpu_does_not_compute_is_refused() {
        let base = snapshot(qwen35(24, 1024, 3584, 8, 2, 16));
        assert!(declared(&base).is_ok());
        let mut cases = Vec::new();
        let mut no_recurrence = base;
        no_recurrence.shape.recurrence_present = 0;
        cases.push(no_recurrence);
        let mut wide_rotary = base;
        wide_rotary.shape.rotary_dim = 512;
        cases.push(wide_rotary);
        let mut untiled = base;
        untiled.shape.recurrence_value_heads = 24;
        untiled.shape.recurrence_key_heads = 16;
        cases.push(untiled);
        let mut windowless = base;
        windowless.shape.recurrence_conv_kernel = 1;
        cases.push(windowless);
        let mut cache = base;
        cache.shape.kv_elements = 1024;
        cases.push(cache);
        for case in cases {
            assert_eq!(
                declared(&case).expect_err("refused").status(),
                Status::INVALID
            );
        }
    }
}
