// =============================================================================
// File: dense_resident.rs
// Description: The CPU's resident dense decoder (`DenseNative`, profile kind 0: Bielik 7B and 11B; TF-P02-104 text generation, slice D1): which shapes are this engine's, the placement figures (cache block, working set), the begin-time charges under the resident budget and the program the seal builds.
// Example: let (positions, workspace) = begin_workspace(&manifest, &snapshot, &policy, model, &budget, room, page)?;
// =============================================================================

//! **What this module is.** The plugin side of [`crate::dense_engine`], as [`crate::hybrid_resident`]
//! is the plugin side of the hybrid: the load path is the shared resident one (`encoder_load`'s
//! begin, write and seal, every chunk checked against the manifest's leaves), and this module supplies
//! what differs for profile kind 0 — the shapes it recognises, the figures the placement words
//! answer, the charges the begin reserves, and the program the seal builds.
//!
//! **The shape names the engine.** The placement words (group 18) are asked before any load and
//! carry a shape, not a profile; the encoders and the dense decoder are both recurrence-free, so a
//! shape is the dense decoder's exactly when it is one of the profile's closed shapes
//! ([`tenta_execution_artifact::dense_native_shapes`]).
//!
//! **Charges.** The same rule as the hybrid's (owner answer of 2026-11-05: dense 7B to 27B use the
//! host-memory resident budget, which since the ADR-0016 amendment of 2026-11-17 every CPU model is held to): the weights
//! arena, the constants and the bookkeeping are the model's, and the seal gives the constants span and
//! its coverage map back once the program holds its norms and frequencies, with the span's charge and
//! the map's share of the promise (`encoder_load::release_constants`); a seat's are its cache (two half
//! precision planes of every layer, a contiguous window) and the working buffers of a step chunk,
//! each page charged. Weights stay resident; nothing is streamed from disk.

use crate::dense_engine::{DenseProgram, DenseSeat, MAX_STEP_TOKENS};
use crate::encoder_load::CpuResidentError;
use crate::placement::{PoolMode, pool_mode};
use std::sync::Arc;
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, ModelShapeRepr, ModelSnapshotRepr, WorkingSetRepr, WorkspacePolicyRepr,
};
use tenta_execution_artifact::{ExecutionManifest, ResidentProfileKind, dense_native_shapes};

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// The most workers one attention pass leases (its score buffers are charged for each).
const ATTENTION_WORKERS: u64 = tenta_cpu_simd::pool::MAX_PARTICIPANTS as u64;

/// Whether a profile kind is the dense decoder this module serves: Bielik's, and Gemma 4's text decoder (kind 16, the
/// CPU oracle of the ADR-0016 amendment of 2026-12-02), whose program is the dense engine's with its own wave.
pub(crate) const fn is_dense(kind: ResidentProfileKind) -> bool {
    matches!(
        kind,
        ResidentProfileKind::DenseNative | ResidentProfileKind::Gemma4Text
    )
}

/// The widths of a dense decoder's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DenseWidths {
    /// The key/value pool's rows (every layer of a Bielik-shaped model; a Gemma 4 model's `KvRows`).
    pub layers: u64,
    pub hidden: u64,
    pub feed_forward: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub kv_elements: u64,
    pub vocabulary: u64,
    /// Every block of the model (the key/value pool's `layers` are its rows on a Gemma 4 model).
    pub blocks: u64,
    /// The per-layer input values a token carries through a step (Gemma 4's `layers × per_layer`, none on Bielik).
    pub per_layer_inputs: u64,
}

impl DenseWidths {
    /// What the load's parts scratch is sized by (`DenseProgram::parts`), `None` for a figure past a word.
    pub(crate) fn parts(&self) -> Option<crate::hybrid_engine::PartsWidths> {
        Some(crate::hybrid_engine::PartsWidths {
            query_heads: usize::try_from(self.query_heads).ok()?,
            head_dim: usize::try_from(self.head_dim).ok()?,
            row_bytes: usize::try_from(self.kv_elements).ok()?.checked_mul(2)?,
        })
    }
}

/// Whether a shape is one of the profiles' closed shapes (the Bielik 7B or 11B), or a shape that states its layer kinds
/// (`tenta_pool_runtime::layered_of`: a Gemma 4 size, a fine-tune included, or a layout it refuses by name): a shape with
/// a layout is the dense decoder's to answer, so its words ([`declared_shape`]) refuse a layout of no size by the shared
/// sentence and never hand it to the encoders' sizing at its widest figures.
pub(crate) fn is_dense_shape(shape: &ModelShapeRepr) -> bool {
    dense_native_shapes()
        .iter()
        .any(|known| shape.is_exactly(known))
        || !matches!(
            tenta_pool_runtime::layered_of(shape).and_then(tenta_pool_runtime::gemma4_or_refused),
            Ok(None)
        )
}

/// **The widths a snapshot's shape declares**, held to the profiles' closed shapes. A Gemma 4 shape's key/value pool is
/// the shared row layout of its honest shape (`tenta_pool_runtime::KvRows`): its owning layers packed into rows of the
/// widest owning layer's width (E2B: 9 rows of 512), its shared layers holding none.
pub(crate) fn declared_shape(shape: &ModelShapeRepr) -> Result<DenseWidths, CpuResidentError> {
    // a layout of no size is refused by the shared sentence, never read as a closed shape's widths
    if let Some((honest, block)) = tenta_pool_runtime::layered_of(shape)
        .and_then(tenta_pool_runtime::gemma4_or_refused)
        .map_err(invalid)?
    {
        let rows = tenta_pool_runtime::KvRows::of(&honest)
            .ok_or_else(|| invalid("the Gemma 4 shape states no key/value rows"))?;
        return Ok(DenseWidths {
            layers: rows.rows() as u64,
            hidden: shape.hidden,
            feed_forward: shape.feed_forward,
            query_heads: shape.query_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            kv_elements: rows.row_elements() as u64,
            vocabulary: shape.vocabulary,
            blocks: shape.layers,
            per_layer_inputs: shape.layers * u64::from(block.per_layer_input),
        });
    }
    if !is_dense_shape(shape) {
        return Err(invalid(
            "the dense decoder serves its profiles' closed shapes (Bielik 7B and 11B, Gemma 4 E2B); \
             no other shape, Gemma 4 E4B among them, is admitted yet",
        ));
    }
    Ok(DenseWidths {
        layers: shape.layers,
        hidden: shape.hidden,
        feed_forward: shape.feed_forward,
        query_heads: shape.query_heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        kv_elements: shape.kv_elements,
        vocabulary: shape.vocabulary,
        blocks: shape.layers,
        per_layer_inputs: 0,
    })
}

/// The manifest's tensors agree with the declared shape: the embedding `[hidden, vocabulary]`, the
/// first and last layer's query planes, and no layer past the declared count.
fn manifest_agrees(
    manifest: &ExecutionManifest,
    widths: &DenseWidths,
) -> Result<(), CpuResidentError> {
    let has = |name: &str| manifest.tensors.iter().any(|tensor| tensor.name == name);
    let embedding = manifest
        .tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .ok_or_else(|| invalid("the dense manifest has no token_embd.weight"))?;
    if embedding.dimensions != [widths.hidden, widths.vocabulary]
        || has(&format!("blk.{}.attn_norm.weight", widths.blocks))
        || !has("blk.0.attn_q.weight")
        || !has(&format!("blk.{}.attn_q.weight", widths.blocks - 1))
    {
        return Err(invalid(
            "the dense manifest's tensors and the snapshot's shape disagree",
        ));
    }
    Ok(())
}

/// **What one block of a dense decoder's key and value cache costs** (group 18,
/// `get_kv_block_bytes`): sixteen positions of every layer's half-precision keys and values.
pub(crate) fn kv_block(
    shape: &ModelShapeRepr,
    key: u32,
    value: u32,
) -> Result<KvBlockBytesRepr, CpuResidentError> {
    let widths = declared_shape(shape)?;
    if key != KvBlockBytesRepr::ENCODING_FP16 || value != KvBlockBytesRepr::ENCODING_FP16 {
        return Err(invalid("the CPU dense decoder's cache is FP16/FP16"));
    }
    let bytes = widths
        .kv_elements
        .checked_mul(16 * 2)
        .ok_or_else(|| invalid("a dense block's figures overflow"))?;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: key,
        value_encoding: value,
        block_positions: 16,
        cache_layers: widths.layers,
        key_bytes_per_block: bytes,
        value_bytes_per_block: bytes,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    })
}

/// **The bytes a step chunk of the engine allocates and holds at once**, as `DenseProgram::chunk`
/// builds them for [`MAX_STEP_TOKENS`] tokens: the residual stream, the normed rows, the query, key
/// and value products, the output and feed-forward products, the activations, the rotary angles and
/// the products' shared scratch (the widest row), then the logits row and one score buffer per
/// attention worker of a window of `positions`.
pub(crate) fn step_working_bytes(widths: &DenseWidths, positions: u64) -> Option<u64> {
    let per_token = [
        widths.hidden.checked_mul(8)?,
        widths.feed_forward.checked_mul(4)?,
        widths.kv_elements.checked_mul(2)?,
        widths.head_dim,
        // a Gemma 4 row's per-layer inputs, its projection and its table row
        widths.per_layer_inputs.checked_mul(3)?,
        // and its query and attended rows (every query head of the widest head)
        if widths.per_layer_inputs == 0 {
            0
        } else {
            widths
                .query_heads
                .checked_mul(widths.head_dim)?
                .checked_mul(2)?
        },
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)?;
    let chunk = per_token
        .checked_mul(MAX_STEP_TOKENS as u64)?
        .checked_mul(4)?;
    let logits = widths.vocabulary.checked_mul(4 * 2)?;
    let scores = positions.checked_mul(4)?.checked_mul(ATTENTION_WORKERS)?;
    chunk.checked_add(logits)?.checked_add(scores)
}

/// A seat's allocations in bytes: the two cache planes of every layer, then the step working buffers.
pub(crate) fn seat_allocations(widths: &DenseWidths, positions: u64) -> Option<Vec<u64>> {
    let plane = positions.checked_mul(widths.kv_elements)?.checked_mul(2)?;
    let mut list = Vec::new();
    list.try_reserve_exact(
        usize::try_from(widths.layers.checked_mul(2)?)
            .ok()?
            .checked_add(1)?,
    )
    .ok()?;
    for _ in 0..widths.layers.checked_mul(2)? {
        list.push(plane);
    }
    list.push(step_working_bytes(widths, positions)?);
    Some(list)
}

/// The page-charged cache and working bytes of a seat's allocation list.
fn charged(list: &[u64], layers: u64, page: u64) -> Option<(u64, u64)> {
    let cache_entries = usize::try_from(layers.checked_mul(2)?).ok()?;
    let (cache, working) = list.split_at(cache_entries.min(list.len()));
    let sum = |entries: &[u64]| {
        entries.iter().try_fold(0_u64, |total, bytes| {
            total.checked_add(crate::memory_budget::charge(*bytes, page).ok()?)
        })
    };
    Some((sum(cache)?, sum(working)?))
}

/// **The working set `seats` dense seats of `positions` positions open** (group 18,
/// `working_set_bytes`), under the accounting `mode`: under [`PoolMode::Seats`] each seat's step
/// buffers, the caches being the pool's (priced by [`kv_block`]); under [`PoolMode::OneBudget`]
/// (ABI 50) no seat (every seat, the first included, a record of `P`: the memory contract's C2.2),
/// only the id-bound tables ([`id_tables`]), which grow with `seats` by exactly themselves.
pub(crate) fn working_set(
    mode: PoolMode,
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    page: u64,
) -> Result<WorkingSetRepr, CpuResidentError> {
    let widths = declared_shape(shape)?;
    if seats == 0
        || positions == 0
        || positions > shape.context
        || chunk == 0
        || chunk > tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS
    {
        return Err(invalid(
            "a dense working geometry this backend does not cut",
        ));
    }
    if mode == PoolMode::OneBudget {
        // ABI 51: the tables an id bound sizes are the whole of it (C1.4); a seat's step buffers are its record's (the
        // CPU's device is host memory: the working set is already the device's, counted once, no host bytes)
        return crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
            code: vec![id_tables(seats, page)?],
            allocations: Some(crate::seat_lifecycle::ID_TABLES),
            ..tenta_pool_runtime::WorkingParts::default()
        });
    }
    let working = step_working_bytes(&widths, positions)
        .and_then(|bytes| crate::memory_budget::charge(bytes, page).ok())
        .ok_or_else(|| invalid("a dense seat's working figures overflow"))?;
    let bytes = working
        .checked_mul(seats)
        .ok_or_else(|| invalid("the dense working set overflows"))?;
    // ABI 51: a seat's step buffers (its chunk's rows, the logits rows and the attention scores) are pass scratch, every
    // seat's in one entry (the CPU's entries are its ledger's charges, priced at a byte: the review of 7f7bd876a, its
    // High: an entry a seat built a vector of the caller's `seats`, terabytes at a large count)
    crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
        pass_scratch: vec![bytes],
        allocations: Some(seats),
        ..tenta_pool_runtime::WorkingParts::default()
    })
}

/// **The id-bound tables of a dense workspace of `seats` ids** ([`crate::seat_lifecycle::id_table_bytes`]): the whole
/// of its working set under one budget (a dense seat holds its caches and step buffers itself).
pub(crate) fn id_tables(seats: u64, page: u64) -> Result<u64, CpuResidentError> {
    crate::seat_lifecycle::id_table_bytes(
        seats,
        std::mem::size_of::<Option<DenseSeat>>() as u64,
        page,
    )
    .ok_or_else(|| invalid("the dense id tables overflow"))
}

/// **The page-charged bytes `seats` seats of `positions` positions reserve**: the caches and the
/// step buffers.
pub(crate) fn workspace_charge(
    widths: &DenseWidths,
    positions: u64,
    seats: u32,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let list = seat_allocations(widths, positions)
        .ok_or_else(|| invalid("a dense seat's figures overflow"))?;
    let (cache, working) = charged(&list, widths.layers, page)
        .ok_or_else(|| invalid("a dense seat's charge overflows"))?;
    cache
        .checked_add(working)
        .and_then(|seat| seat.checked_mul(u64::from(seats)))
        .ok_or_else(|| invalid("the dense workspace overflows"))
}

/// **What a dense begin reserves for its workspace**: one seat's cache and buffers, page charged,
/// after the manifest is held to the snapshot's shape and the model to its resident budget.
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
    let widths = declared_shape(&snapshot.shape)?;
    manifest_agrees(manifest, &widths)?;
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
            "the dense seat policy is not one this backend serves (seats, and a window within the \
             model's context)",
        ));
    }
    let seat = workspace_charge(&widths, positions, 1, page)?;
    let pool_limit =
        (policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET).then_some(policy.pool_value);
    // **The seat the begin holds `P` and the room to is the least any plan serves a request with** (decision 9 of
    // ADR-0069's amendment of 2026-11-23, as the hybrid's begin): the plan arrives after the begin, and one that names a
    // key/value disk store (role 21) serves the request whose window passes the budget from the tier, stepping with the
    // tier's floor on the card ([`floor_seat`]); the whole window's check is [`whole_window_refusal`]'s, answered by the
    // plan word of a plan that names no store.
    // **under one budget the begin reserves no seat** (C2.2): it holds the id-bound tables and is still held to a model
    // that can serve one request (one seat fits the room, and its record fits `P`); every other pool kind reserves one seat's worth, so a model that loads serves a
    // request, the others reserved by `acquire_seat`
    let (admitted, workspace) = if pool_mode(policy) == PoolMode::OneBudget {
        let floor = floor_seat(&widths, positions, page)?.min(seat);
        crate::seat_lifecycle::admit_one_seat("dense-native", policy, floor)?;
        let tables = id_tables(u64::from(policy.seats), page)?;
        (
            floor
                .checked_add(tables)
                .ok_or_else(|| invalid("the dense workspace overflows"))?,
            tables,
        )
    } else {
        (seat, seat)
    };
    crate::hybrid_resident::admit_budget(
        "dense-native",
        model,
        admitted,
        budget,
        room,
        pool_limit,
    )?;
    Ok((positions, workspace))
}

/// **One dense seat's record at the key/value disk tier's floor** (`kv_tier::floor_record`): what a load whose plan
/// names the tier draws from `P` for the request it serves from the tier. Never past the whole window's record.
pub(crate) fn floor_seat(
    widths: &DenseWidths,
    positions: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let whole = workspace_charge(widths, positions, 1, page)?;
    let past = || invalid("a dense seat's floor overflows");
    // (the planes are the seat list's first allocations: a key and a value plane a layer)
    let planes = |positions: usize| {
        let list = seat_allocations(widths, positions as u64)?;
        charged(&list, widths.layers, page).map(|(cache, _)| cache)
    };
    crate::kv_tier::floor_record(
        usize::try_from(positions).map_err(|_| past())?,
        usize::try_from(widths.kv_elements).map_err(|_| past())?,
        whole,
        planes,
    )
    .ok_or_else(past)
}

/// **Why a one-budget dense load cannot serve one request of its whole window out of `P` and its room**, `None` where
/// it can (and for every other pool kind): the refusal [`begin_workspace`] owes a plan that names no key/value disk
/// store, in the words it always had (`hybrid_resident::whole_window_refusal_of`). Read at the begin, with the begin's
/// figures.
pub(crate) fn whole_window_refusal(
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    budget: &crate::memory_budget::ResidentBudget,
    room: u64,
    page: u64,
) -> Result<Option<CpuResidentError>, CpuResidentError> {
    if pool_mode(policy) != PoolMode::OneBudget {
        return Ok(None);
    }
    let widths = declared_shape(&snapshot.shape)?;
    let seat = workspace_charge(&widths, policy.selected_context, 1, page)?;
    let tables = id_tables(u64::from(policy.seats), page)?;
    Ok(crate::hybrid_resident::whole_window_refusal_of(
        "dense-native",
        policy,
        model,
        (seat, tables),
        budget,
        room,
    ))
}

/// The sealed program, its seats, the workspace bytes they back and the model bytes the seal copied.
pub(crate) type SealedDense = (Arc<DenseProgram>, Vec<Option<DenseSeat>>, u64, u64);

/// **The sealed program and its seat table**: the program read from the metadata and constants,
/// held to the snapshot's shape and to the weights arena's length. No seat is allocated at the seal
/// (ADR-0067 step 3): each seat's buffers are made by `acquire_seat`, or by the first word that
/// names the seat. One probe seat is made and dropped so the shape's list is held to what a seat
/// really allocates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn seal(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    snapshot: &ModelSnapshotRepr,
    weights_len: usize,
    constants: &[u8],
    compute: crate::encoder_int::Compute,
    seats: u32,
    one_budget: bool,
    positions: usize,
    reserved: u64,
    page: u64,
) -> Result<SealedDense, CpuResidentError> {
    let widths = declared_shape(&snapshot.shape)?;
    let mut program = DenseProgram::new(metadata, constants).map_err(|e| invalid(e.to_string()))?;
    // the plan's one product for the whole program: a Gemma 4 program's `Q4_0` planes read the exact one as `Quant::Q40`
    program.compute = compute;
    // the words no row answers (ABI 85)
    program.set_suppressed(snapshot.shape.suppressed.ids());
    if program.layers() as u64 != widths.layers
        || program.hidden as u64 != widths.hidden
        || program.vocabulary as u64 != widths.vocabulary
        || program.kv_elements() as u64 != widths.kv_elements
        // (the parts scratch is priced by the shape's widths and made by the program's: one figure)
        || widths.parts() != Some(program.parts_widths())
    {
        return Err(invalid(
            "the dense program and its snapshot's shape disagree",
        ));
    }
    program
        .admit_arena(weights_len)
        .map_err(|e| invalid(e.to_string()))?;
    let window = positions as u64;
    {
        let probe = program
            .seat(positions)
            .map_err(|e| CpuResidentError::busy(e.to_string()))?;
        let expected = seat_allocations(&widths, window)
            .ok_or_else(|| invalid("a dense seat's figures overflow"))?;
        if probe.cache_bytes() != expected[..expected.len() - 1].iter().sum::<u64>() {
            return Err(invalid(
                "a dense seat's buffers are not the list its shape names",
            ));
        }
    }
    // the begin's reservation: under one budget the id-bound tables (no seat, C2.2), else one seat
    let planned = if one_budget {
        id_tables(u64::from(seats), page)?
    } else {
        workspace_charge(&widths, window, 1, page)?
    };
    if planned > reserved {
        return Err(invalid("the dense seats exceed the reserved workspace"));
    }
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(seats as usize)
        .map_err(|e| CpuResidentError::busy(e.to_string()))?;
    prepared.resize_with(seats as usize, || None);
    let copied = crate::memory_budget::charge(program.copied_bytes(), page)
        .map_err(|e| invalid(format!("{e:?}")))?;
    Ok((Arc::new(program), prepared, 0, copied))
}

/// **A dense load's cache bytes**: every live seat's two cache planes of every layer, page charged
/// as `acquire_seat` allocated them; `None` for every other model.
pub(crate) fn cache_bytes(row: &crate::encoder_load::CpuResidentLoad) -> Option<u64> {
    row.dense.as_ref()?;
    let widths = declared_shape(&row.snapshot.shape).ok()?;
    let list = seat_allocations(&widths, row.positions as u64)?;
    let (cache, _) = charged(&list, widths.layers, crate::placement::page_bytes())?;
    // the seats made now (claimed ones included): an id acquired alone under a shared budget holds no buffers
    cache.checked_mul(crate::seat_lifecycle::made_count(row))
}

/// **What one seat of a sealed dense load reserves and backs** (page charged): the reservation is
/// the seat's cache and its step buffers, the backing the cache alone (the step buffers are
/// transient, reserved beside each seat and never held).
pub(crate) fn seat_charges(row: &crate::encoder_load::CpuResidentLoad) -> Option<(u64, u64)> {
    row.dense.as_ref()?;
    let widths = declared_shape(&row.snapshot.shape).ok()?;
    let list = seat_allocations(&widths, row.positions as u64)?;
    let (cache, working) = charged(&list, widths.layers, crate::placement::page_bytes())?;
    Some((cache.checked_add(working)?, cache))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::status::Status;

    fn bielik(known: &tenta_core_types::ModelShape) -> ModelShapeRepr {
        let mut shape = ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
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
            moe: tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        };
        shape.layers = known.layers as u64;
        shape.hidden = known.hidden as u64;
        shape.feed_forward = known.feed_forward as u64;
        shape.query_heads = known.query_heads as u64;
        shape.kv_heads = known.kv_heads as u64;
        shape.head_dim = known.head_dim as u64;
        shape.kv_elements = known.kv_elements as u64;
        shape.rotary_dim = known.rotary_dim as u64;
        shape.context = known.context as u64;
        shape.vocabulary = known.vocabulary as u64;
        shape.rope_base_bits = known.rope_base.to_bits();
        shape.epsilon_bits = known.epsilon.to_bits();
        shape
    }

    /// **A shape that states its layer kinds is the dense decoder's, and a layout of no Gemma 4 size is refused by the
    /// shared sentence** (the review of d4328c14c): E2B's wire shape is dense and its block word answers; the same
    /// figures with another hidden width are still the dense decoder's, whose block and working-set words refuse them
    /// by `LAYOUT_OF_NO_SIZE`, never the encoders' sizing at the widest figures; a rotary base of zero by its
    /// own sentence.
    ///
    /// **Mutation caught:** `is_dense_shape` reading only `Ok(Some(_))` (the shape goes to `encoder_sizing::kv`).
    #[test]
    fn a_layout_of_no_gemma4_size_is_refused_by_the_shared_sentence() {
        use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
        let (e2b, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(0);
        let mut wire = bielik(&e2b);
        wire.kv_layout = tenta_device::plugin::repr::KvLayoutRepr::of(e2b.kv_layout.as_ref());
        assert!(is_dense_shape(&wire));
        kv_block(&wire, Kv::ENCODING_FP16, Kv::ENCODING_FP16).expect("E2B's block");
        for (change, sentence) in [
            (
                (|shape: &mut ModelShapeRepr| shape.hidden += 256) as fn(&mut ModelShapeRepr),
                tenta_pool_runtime::LAYOUT_OF_NO_SIZE,
            ),
            (
                |shape| shape.rope_base_bits = 0.0_f32.to_bits(),
                tenta_pool_runtime::LAYOUT_ROPE_BASE_NOT_POSITIVE,
            ),
        ] {
            let mut refused = wire;
            change(&mut refused);
            assert!(is_dense_shape(&refused), "{sentence}");
            let block = kv_block(&refused, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                .expect_err("a layout of no size");
            assert_eq!(block.reason, sentence);
            let working = working_set(PoolMode::Seats, &refused, 1, 4096, 256, 4096)
                .expect_err("a layout of no size");
            assert_eq!(working.reason, sentence);
        }
    }

    /// A manifest of a dense decoder's geometry, as [`manifest_agrees`] reads one: the embedding and each layer's query.
    fn manifest_of(template: &ExecutionManifest, widths: &DenseWidths) -> ExecutionManifest {
        let tensor = |name: String, dimensions: Vec<u64>| {
            tenta_execution_artifact::ManifestTensorDescriptor {
                name,
                dimensions,
                ..template.tensors[0].clone()
            }
        };
        let mut tensors = vec![tensor(
            "token_embd.weight".into(),
            vec![widths.hidden, widths.vocabulary],
        )];
        tensors.extend(
            (0..widths.layers).map(|layer| tensor(format!("blk.{layer}.attn_q.weight"), vec![1])),
        );
        ExecutionManifest {
            tensors,
            ..template.clone()
        }
    }

    /// **The plan word prices a dense decoder's parts scratch where the load makes one, by the load's own figure**
    /// (`plugin::with_parts`, `hybrid_engine::parts_bytes`, `encoder_load::charge_parts`): for the Bielik 7B and 11B
    /// shapes a window whose keys stay below [`crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES`] is answered unchanged
    /// by a plan that names no disk tier; under a plan that names one (the load attends a seat past its stream window
    /// in parts), and from the first window that reaches the threshold, the answer grows by the page charge of 32
    /// rows' scores over the window and their sums, every query head, as one pass-scratch part of one allocation, and
    /// the host admits it.
    ///
    /// **Mutation caught:** a scratch priced for a window that never reads in parts, one left out under a tier or at
    /// the threshold, a price that is not the buffer's bytes.
    #[test]
    fn the_plan_word_prices_the_dense_parts_scratch_the_load_makes() {
        use crate::hybrid_engine::{IN_PLACE_PARTS_KEY_BYTES, parts_bytes, reads_in_parts};
        let page = 4096;
        for known in dense_native_shapes() {
            let shape = bielik(&known);
            let widths = declared_shape(&shape).expect("a dense shape");
            let parts = widths.parts().expect("its figures");
            // (a target that reads no context in memory in parts has no threshold window)
            let from = IN_PLACE_PARTS_KEY_BYTES
                .div_ceil(parts.row_bytes)
                .min(1 << 20);
            let sized = working_set(PoolMode::OneBudget, &shape, 4, 4096, 256, page)
                .expect("a working set");
            for positions in [4096, from - 1] {
                assert!(!reads_in_parts(parts, positions, false));
                let same = crate::plugin::with_parts(sized, &shape, positions as u64, false, page)
                    .expect("priced");
                assert_eq!(
                    (same.bytes, same.pass_scratch_bytes, same.allocations),
                    (sized.bytes, sized.pass_scratch_bytes, sized.allocations),
                    "a window of {positions} reads no context in parts"
                );
            }
            let in_memory: &[(usize, bool)] = if crate::hybrid_engine::IN_MEMORY_PARTS {
                &[(from, false), (32_768, false), (4096, true)]
            } else {
                &[(4096, true)]
            };
            for &(positions, tiered) in in_memory {
                assert!(reads_in_parts(parts, positions, tiered));
                let bytes = (32 * known.query_heads * (positions + known.head_dim) * 4) as u64;
                assert_eq!(parts_bytes(parts, positions, tiered), Some(bytes));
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
                    "a window of {positions}"
                );
                priced.admit().expect("a report the host admits");
            }
        }
    }

    /// **The memory contract's C6 on the CPU's dense decoder** (ABI 51): for both Bielik shapes at 32 ids, the planning word
    /// under one budget answers its whole working set as `code`, the id-bound tables ([`id_tables`]), with no pass scratch (a
    /// seat's step buffers are its record's, C2.2) and nothing unattributed, and those parts beside the model's charge add to
    /// what a one-budget begin with `P` at one seat's record reserves, within a page a part; under every other pool kind the
    /// seats' step buffers are the whole working set, all of it pass scratch.
    ///
    /// **Mutation caught:** a part dropped or inflated, or a one-budget begin that reserves the first seat.
    #[test]
    fn the_dense_working_set_parts_are_what_its_one_budget_begin_holds() {
        let _lock = crate::host::plugin_lock();
        crate::host::reset();
        let fixture = crate::encoder_load::tests::fixture(&mut crate::executor::backend());
        let page = crate::placement::page_bytes();
        let budget = crate::memory_budget::ResidentBudget::measure(
            Some(64 << 30),
            Some(48 << 30),
            Some(64 << 20),
        )
        .expect("a budget");
        let (ids, positions) = (32_u32, 4096_u64);
        for known in dense_native_shapes() {
            let mut snapshot = fixture.snapshot;
            snapshot.shape = bielik(&known);
            let widths = declared_shape(&snapshot.shape).expect("a dense shape");
            let manifest = manifest_of(&fixture.manifest, &widths);
            let seat = workspace_charge(&widths, positions, 1, page).expect("a seat");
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
                &format!(
                    "dense-native layers={} hidden={}",
                    widths.layers, widths.hidden
                ),
                model,
                &planned,
                crate::working_set_parts_tests::Named {
                    code: id_tables(u64::from(ids), page).expect("the id tables"),
                    ..crate::working_set_parts_tests::Named::default()
                },
                model + workspace,
            );
            let seats = working_set(PoolMode::Seats, &snapshot.shape, 2, positions, 256, page)
                .expect("a seats working set");
            assert_eq!(seats.pass_scratch_bytes, seats.budgeted);
            seats.admit().expect("a report the host admits");
        }
        crate::host::reset();
    }

    /// **The 7B and the 11B are the dense decoder's shapes, nothing else is**: an encoder shape
    /// (Llama bidirectional, 16 layers) and a Bielik shape with one width off are not.
    /// **A one-budget dense begin reserves no seat** (the memory contract's C2.2): from a manifest of the
    /// 7B's geometry, `begin_workspace` under `POOL_ONE_BUDGET` reserves the id-bound tables alone (the
    /// planning word's answer), still held to a model that serves one request: the seat it holds `P` and the room to
    /// is the one at the key/value disk tier's floor ([`floor_seat`], the least any plan serves a request with: a room
    /// one byte short of weights, that seat and the tables is refused, and so is a `P` one page short of it), and the
    /// whole window's check is owed to a plan that names no store ([`whole_window_refusal`], in the begin's old
    /// words); under `POOL_WHOLE` it reserves one seat, as before.
    ///
    /// **Mutation caught:** a one-budget begin that reserves the first seat, one no longer held to a model
    /// that serves a request, one held to the whole window (a plan with a tier is refused its begin), or a whole
    /// window nobody is owed.
    #[test]
    fn a_one_budget_dense_begin_reserves_the_id_tables_and_no_seat() {
        let _lock = crate::host::plugin_lock();
        crate::host::reset();
        let fixture = crate::encoder_load::tests::fixture(&mut crate::executor::backend());
        let page = crate::placement::page_bytes();
        let [seven, _] = dense_native_shapes();
        let mut snapshot = fixture.snapshot;
        snapshot.shape = bielik(&seven);
        let widths = declared_shape(&snapshot.shape).expect("a dense shape");
        let manifest = manifest_of(&fixture.manifest, &widths);
        let budget = crate::memory_budget::ResidentBudget::measure(
            Some(64 << 30),
            Some(48 << 30),
            Some(64 << 20),
        )
        .expect("a budget");
        let positions = 4096_u64;
        let seat = workspace_charge(&widths, positions, 1, page).expect("a seat");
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
        assert_eq!(begin(one, u64::MAX).expect("a one-budget begin").1, tables);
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
        let floor = floor_seat(&widths, positions, page).expect("the floor");
        assert!(
            floor < seat,
            "the floor's planes are fewer than the window's"
        );
        let room = model + floor + tables;
        assert!(begin(one, room).is_ok());
        assert!(begin(one, room - 1).is_err(), "still held to one request");
        let owed = |room, pool_value| {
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
            .expect("the check")
        };
        assert!(owed(model + seat + tables, 1 << 40).is_none());
        assert!(
            owed(model + seat + tables - 1, 1 << 40).is_some(),
            "the whole window is owed to a plan that names no store"
        );
        let owed_p = owed(u64::MAX, seat - page).expect("P a page short of the window's seat");
        assert!(
            owed_p.reason.contains("one seat's record"),
            "{}",
            owed_p.reason
        );
        // `P` itself must hold one seat's record: a page short of it is refused by name, nothing loaded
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
        let refused = short(floor - page).expect_err("P a page short of one seat");
        assert_eq!(refused.status(), Status::UNSUPPORTED);
        assert!(
            refused.reason.contains("one seat's record"),
            "{}",
            refused.reason
        );
        assert!(
            short(floor).is_ok(),
            "P of exactly one seat serves one request"
        );
        assert_eq!(
            begin(WorkspacePolicyRepr::POOL_WHOLE, u64::MAX)
                .expect("a whole begin")
                .1,
            seat
        );
        crate::host::reset();
    }

    /// **Under one budget the dense working set prices no seat, and grows with the ids by exactly the
    /// id-bound tables** (ABI 50; the memory plan's A8 and A15; the memory contract's C2.2): for both
    /// Bielik shapes the answer is [`id_tables`] alone, its slope from one id to 1,024 exactly theirs, and
    /// less than one seat; under every other pool kind it is the step buffers times the seats, as before.
    ///
    /// **Mutation caught:** a one-budget answer that prices the begin's seat or multiplies a seat by the
    /// ids, or a `Seats` answer moved by the accounting.
    #[test]
    fn under_one_budget_the_dense_working_set_prices_no_seat_and_grows_by_the_id_tables() {
        let page = crate::placement::page_bytes();
        for known in dense_native_shapes() {
            let s = bielik(&known);
            let widths = declared_shape(&s).expect("a dense shape");
            let one = working_set(PoolMode::OneBudget, &s, 1, 4096, 256, page).expect("one id");
            let many = working_set(PoolMode::OneBudget, &s, 1024, 4096, 256, page).expect("ids");
            let tables = |ids: u64| id_tables(ids, page).expect("the id tables");
            assert_eq!((one.bytes, many.bytes), (tables(1), tables(1024)));
            assert_eq!(many.bytes - one.bytes, tables(1024) - tables(1));
            assert!(one.bytes < workspace_charge(&widths, 4096, 1, page).expect("a seat"));
            assert_eq!(one.host_held_bytes, 0);
            one.admit().expect("a report the host admits");
            assert!(
                working_set(PoolMode::OneBudget, &s, 0, 4096, 256, page).is_err(),
                "no ids is no working set"
            );
            let seats = working_set(PoolMode::Seats, &s, 1, 4096, 256, page).expect("one seat");
            let wide = working_set(PoolMode::Seats, &s, 1024, 4096, 256, page).expect("seats");
            assert_eq!((wide.bytes, wide.allocations), (1024 * seats.bytes, 1024));
            // **a seat count past any id bound answers a figure or INVALID, never a vector of its seats** (the review
            // of 7f7bd876a, its High; mutation by reading, not run: an entry a seat would build 2^32 entries, 32 GiB)
            let huge = working_set(PoolMode::Seats, &s, u64::from(u32::MAX), 4096, 256, page)
                .expect("a figure at u32::MAX seats");
            assert_eq!(huge.bytes, u64::from(u32::MAX) * seats.bytes);
            assert!(
                working_set(PoolMode::Seats, &s, u64::MAX, 4096, 256, page).is_err(),
                "an overflowing count is INVALID"
            );
        }
    }

    #[test]
    fn only_the_profiles_closed_shapes_are_the_dense_decoders() {
        let [seven, eleven] = dense_native_shapes();
        assert!(is_dense_shape(&bielik(&seven)));
        assert!(is_dense_shape(&bielik(&eleven)));
        let mut off = bielik(&seven);
        off.feed_forward += 256;
        assert!(!is_dense_shape(&off));
        let mut recurrent = bielik(&seven);
        recurrent.recurrence_present = 1;
        assert!(!is_dense_shape(&recurrent));
        let mut encoder = bielik(&seven);
        encoder.layers = 16;
        encoder.hidden = 2048;
        assert!(!is_dense_shape(&encoder));
        assert_eq!(
            declared_shape(&off).expect_err("refused").status(),
            Status::INVALID
        );
    }

    /// **The 7B and the 11B fit a 55 GiB machine's resident budget with a 32,768-position window
    /// and are refused by name on a 12 GiB one** (the 7B's Q4_K_M file is about 4.4 GB, the 11B's
    /// about 6.8 GB, the window's cache 40 and 50 layers of 64 MiB a plane).
    #[test]
    fn the_bielik_models_fit_the_resident_budget_when_memory_is_there_and_are_refused_by_name_when_not()
     {
        let gib = 1_u64 << 30;
        let page = crate::placement::page_bytes();
        let big = crate::memory_budget::ResidentBudget::measure(
            Some(64 * gib),
            Some(55 * gib),
            Some(67 << 20),
        )
        .expect("measured");
        let small = crate::memory_budget::ResidentBudget::measure(
            Some(8 * gib),
            Some(6 * gib),
            Some(45 << 20),
        )
        .expect("measured");
        for (known, weights) in dense_native_shapes()
            .iter()
            .zip([4_700_000_000_u64, 7_300_000_000])
        {
            let widths = declared_shape(&bielik(known)).expect("declared");
            let workspace = workspace_charge(&widths, 32_768, 1, page).expect("a workspace");
            let model = crate::memory_budget::charge(weights, page).expect("a charge");
            crate::hybrid_resident::admit_budget(
                "dense-native",
                model,
                workspace,
                &big,
                big.budget,
                None,
            )
            .expect("fits 55 GiB");
            let refusal = crate::hybrid_resident::admit_budget(
                "dense-native",
                model,
                workspace,
                &small,
                small.budget,
                None,
            )
            .expect_err("does not fit 6 GiB available");
            assert_eq!(refusal.status(), Status::UNSUPPORTED);
            assert!(
                refusal.reason.contains("dense-native"),
                "{}",
                refusal.reason
            );
        }
    }

    /// The block cost and the seat's cache agree: a window of whole blocks costs the block figure
    /// times the number of blocks, both planes.
    #[test]
    fn a_seats_cache_is_the_block_figure_times_its_blocks() {
        let [seven, _] = dense_native_shapes();
        let shape = bielik(&seven);
        let block = kv_block(
            &shape,
            KvBlockBytesRepr::ENCODING_FP16,
            KvBlockBytesRepr::ENCODING_FP16,
        )
        .expect("block");
        let widths = declared_shape(&shape).expect("widths");
        let list = seat_allocations(&widths, 1024).expect("list");
        let cache: u64 = list[..list.len() - 1].iter().sum();
        assert_eq!(
            cache,
            (1024 / 16)
                * block.cache_layers
                * (block.key_bytes_per_block + block.value_bytes_per_block)
        );
    }
}
