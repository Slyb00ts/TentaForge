// =============================================================================
// File: placement.rs
// Description: What a host reads of NemoChonk Nano before it loads anything: a cache block's bytes, a card's working set under a plan, and what each card of the pair holds.
// Example: let ranks = tensor_placement(&card, (manifest, hash), &query, &plan)?;
// =============================================================================

//! The answers are the load's own price ([`NemochonkQuote`]) for a pair with room for everything: the recurrent heads
//! on both cards, and a part of the readout on the second one. A load that finds less room keeps more on its first
//! card, so a host that goes by these figures can refuse a start the load would still take.
//!
//! Two things a load needs are in no figure of the tensor placement, because the record has no field for them: the
//! bound on a card's page tables, and under one byte budget the recurrent states and the lists of the seats' blocks, which
//! the budget has to hold beside the cache. Under a pool cut whole both are in the working set.

use super::{
    AmdPluginRefusal, AmdPluginResult, DEVICE_ALLOCATION_GRANULE_BYTES, NemochonkAllowance,
    NemochonkQuote, PAIR_CARDS, Role, admit_ranks, admit_target, admit_window, counted,
    load_refusal, priced, resolve_plan, role, runner_allocations, settled, unanswered,
};
use crate::kernels::nemochonk::INDEX_BYTES;
use crate::plugin::placement::amd_charge;
use crate::plugin::precision::pool_mode_of;
use crate::submit::NativeContext;
use std::mem::size_of;
use tenta_cache::one_budget::PoolMode;
use tenta_core_types::ModelShape;
use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
use tenta_device::plugin::repr::{
    ContentHashRepr, KvBlockBytesRepr as Block, TensorPlacementQueryRepr as Query,
    TensorPlacementRepr as Rank, WorkingSetRepr,
};
use tenta_pool_runtime::WorkingParts;
use tenta_tensor_parallel::nemochonk::sparse_backing;
use tenta_tensor_parallel::partition::{GRID_BLOCK_POSITIONS, grid_shares};

/// What one block of a seat's cache costs in one sparse layer over both cards. The index row counts with the keys.
///
/// # Errors
///
/// Every pair but FP8 E4M3 keys beside FP8 E4M3 values.
pub(crate) fn block(key: u32, value: u32) -> AmdPluginResult<Block> {
    if (key, value) != (Block::ENCODING_FP8_E4M3, Block::ENCODING_FP8_E4M3) {
        return Err(unanswered(&format!(
            "its keys and values are FP8 E4M3 alone, not of the encodings {key} and {value}"
        )));
    }
    let pair = [role::KV_CACHE_KEY, role::KV_CACHE_VALUE]
        .map(|id| Role::request(id, Role::REQUIRED, PLAN_FP8_E4M3, [0; 4]));
    // One block on one card, to the byte: the planes of all sparse layers together.
    let planes = sparse_backing(GRID_BLOCK_POSITIONS, 0, &[1], (&pair, &pair), None)
        .map_err(|error| unanswered(&error.to_string()))?;
    let [(planes, _)] = planes[..] else {
        return Err(unanswered("one card with no cache planes"));
    };
    let layers = ModelShape::nemochonk_nano().attention_layers() as u64;
    Ok(Block {
        struct_size: size_of::<Block>(),
        key_encoding: key,
        value_encoding: value,
        block_positions: GRID_BLOCK_POSITIONS as u64,
        cache_layers: layers,
        key_bytes_per_block: (planes.keys + planes.index) / layers,
        value_bytes_per_block: planes.values / layers,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        // A budget cut to the cache's reach would leave the recurrent states no room.
        most_pool_bytes: 0,
    })
}

/// What a card of the pair opens beside its weights and its cache under `plan`, the busier card's figure. The host
/// bytes are the whole load's, once for both cards. The inner refusal is a plan the engine does not compute.
///
/// # Errors
///
/// A card of another target, a question without its manifest, or a window or a file the engine does not serve.
pub(crate) fn working_set(
    card: &NativeContext,
    manifest: Option<(&[u8], ContentHashRepr)>,
    (seats, positions): (u64, u64),
    plan: &[Role],
) -> AmdPluginResult<Result<WorkingSetRepr, String>> {
    admit_target(card.gpu_id(), card.gfx_target_version())?;
    let manifest = manifest.ok_or_else(|| {
        unanswered("its working set is priced from its manifest, and none was handed over")
    })?;
    let quote = match quoted(manifest, (seats, positions), plan)? {
        Ok(quote) => quote,
        Err(why) => return Ok(Err(why)),
    };
    let parts = card_parts(&quote, runner_allocations(), pool_mode_of(plan))?;
    figures(&parts).map(Ok)
}

/// What each card of the pair holds under `plan`, in rank order. The inner refusal is a plan the engine does not
/// compute.
///
/// # Errors
///
/// Another group than two cards, a card of another target, another cache than FP8 E4M3, or a window or a file the engine
/// does not serve.
pub(crate) fn tensor_placement(
    card: &NativeContext,
    manifest: (&[u8], ContentHashRepr),
    query: &Query,
    plan: &[Role],
) -> AmdPluginResult<Result<Vec<Rank>, String>> {
    admit_ranks(usize::try_from(query.ranks).unwrap_or(usize::MAX))?;
    admit_target(card.gpu_id(), card.gfx_target_version())?;
    let block = block(query.key_encoding, query.value_encoding)?;
    let quote = match quoted(manifest, (query.seats, query.positions), plan)? {
        Ok(quote) => quote,
        Err(why) => return Ok(Err(why)),
    };
    let parts = card_parts(&quote, runner_allocations(), pool_mode_of(plan))?;
    ranks(&quote, &block, parts).map(Ok)
}

/// The load's price for a pair with room for everything, or why the engine does not compute the plan.
fn quoted(
    (manifest, hash): (&[u8], ContentHashRepr),
    (seats, positions): (u64, u64),
    plan: &[Role],
) -> AmdPluginResult<Result<NemochonkQuote, String>> {
    admit_window(seats, positions)?;
    let answers = match resolve_plan(plan) {
        Ok((_, answers)) => answers,
        Err(why) => return Ok(Err(why)),
    };
    let manifest = crate::plugin::resident::manifest_named(manifest, hash)?;
    let room = NemochonkAllowance {
        cards: vec![u64::MAX; PAIR_CARDS],
        weights: None,
        host: u64::MAX,
    };
    let seats = counted(seats, pool_mode_of(plan) == PoolMode::OneBudget);
    let quote = priced(&manifest, &room, (seats, positions), (plan, &answers))?;
    Ok(settled(answers, &quote).map(|_| quote))
}

/// The allocations of the busier card beside its weights and its cache. A host reads one working set for the whole
/// group. The first card steps rows the second one does not, and the second one chooses the positions a row attends to.
fn card_parts(
    quote: &NemochonkQuote,
    runner: Vec<u64>,
    mode: PoolMode,
) -> AmdPluginResult<WorkingParts> {
    let cards = quote.cards().map_err(|error| load_refusal(&error))?;
    let working = quote.working().map_err(|error| load_refusal(&error))?;
    // One byte budget holds the seats, and lends the rows of a verify what they leave idle.
    let states = cards.iter().map(|held| match mode {
        PoolMode::OneBudget => [0; 3],
        PoolMode::Seats => [held.seats[0], held.seats[2], held.waiting],
    });
    let (working, state) = working
        .iter()
        .zip(states)
        .max_by_key(|(working, state)| working.scratch.iter().chain(state).sum::<u64>())
        .ok_or_else(|| unanswered("a price of no card"))?;
    // A part of zero bytes has no buffer.
    let held = |parts: &[u64]| parts.iter().copied().filter(|&bytes| bytes > 0).collect();
    Ok(WorkingParts {
        code: runner,
        tables: held(&[working.table]),
        pass_scratch: held(&working.scratch),
        exchange: held(&working.exchange),
        unattributed: held(&state),
        host_held: quote.host(),
        ..WorkingParts::default()
    })
}

fn figures(parts: &WorkingParts) -> AmdPluginResult<WorkingSetRepr> {
    tenta_pool_runtime::price(parts, amd_charge()).map_err(|error| unanswered(&error.to_string()))
}

/// The answer a rank. The exchange is beside the working set here, and a part of it in [`working_set`].
fn ranks(
    quote: &NemochonkQuote,
    block: &Block,
    mut parts: WorkingParts,
) -> AmdPluginResult<Vec<Rank>> {
    let exchange = std::mem::take(&mut parts.exchange)
        .into_iter()
        .map(|bytes| bytes.next_multiple_of(DEVICE_ALLOCATION_GRANULE_BYTES))
        .sum();
    let working = figures(&parts)?;
    let shape = ModelShape::nemochonk_nano();
    let cards = quote.cards().map_err(|error| load_refusal(&error))?;
    let places = grid_shares(shape.query_heads, shape.kv_heads, cards.len())
        .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
    // The cards share the keys and the values. The last one holds the index of all positions.
    let index = (GRID_BLOCK_POSITIONS * INDEX_BYTES) as u64;
    let whole = block.key_bytes_per_block + block.value_bytes_per_block;
    let own = (whole - index) / cards.len() as u64;
    let last = cards.len() - 1;
    Ok(cards
        .iter()
        .zip(places)
        .enumerate()
        .map(|(rank, (held, place))| Rank {
            struct_size: size_of::<Rank>(),
            rank: rank as u32,
            layout: Rank::LAYOUT_GRID,
            whole_reason: 0,
            cached_key_heads: place.key.len() as u32,
            key_groups: (cards.len() / place.slices) as u32,
            slices: place.slices as u32,
            cache_bytes_per_block: own + if rank == last { index } else { 0 },
            weight_bytes: held.weights,
            exchange_bytes: exchange,
            working_allocations: working.allocations,
            working_bytes: working.bytes,
            working_budgeted: working.budgeted,
        })
        .collect())
}

#[cfg(test)]
mod tests;
