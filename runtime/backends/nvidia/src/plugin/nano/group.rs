// =============================================================================
// File: plugin/nano/group.rs
// Description: NemoChonk Nano as a tensor group behind the plugin: what it computes of a plan, what each card holds and what the host reads of that before a load.
// Example: let ranks = tensor_placement(&manifest, &query, &plan, target)?;
// =============================================================================

//! Every card of a group has its slice of the cache's positions ([`block_positions`]), all of the model's layers and its share
//! of their matrices. The answers here and the load read one price ([`GroupPrice`]), so a host that cuts the pool beside them
//! has cut it beside what the cards will hold.

use super::{
    BLOCK, FIXED_SLACK, LAYERS, NanoHolding, block_bytes, cache_pair, codes_a_turn, copies_spans,
    record_copies, refused, resolve_entries, tables, unanswered,
};
use super::{admit_window, codes_a_prompt};
use crate::engine::EngineLimits;
use crate::nano_group::{GroupPrice, first_seat_bytes};
use crate::nano_seats::{NanoSeatPlaces, granules};
use crate::plugin::error::NvidiaResult;
use crate::plugin::placement;
use crate::plugin::precision::one_budget;
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, PrecisionRoleRepr as Role, TensorPlacementQueryRepr as Query,
    TensorPlacementRepr as Rank, WorkspacePolicyRepr as Policy,
};
use tenta_execution_artifact::ExecutionManifest;
use tenta_pool_runtime::WorkingParts;
use tenta_tensor_parallel::nemochonk::group::block_positions;

/// What a group computes of each entry of `plan`. Its decode rows read `f32` activations and its prompts INT8 ones or `f32`
/// ones, over the file's own matrices.
///
/// # Errors
/// As [`super::resolve_plan`], or a required entry that one card or a span computes and a group does not.
pub(crate) fn resolve_group_plan(plan: &[Role]) -> Result<Vec<Role>, String> {
    let answers = resolve_entries(plan, None, true)?;
    plan.iter()
        .zip(answers)
        .map(|(entry, answer)| {
            if !codes_a_turn(&answer) && !copies_spans(&answer) {
                return Ok(answer);
            }
            if entry.requirement == Role::REQUIRED {
                return Err(format!(
                    "the plan requires encoding {} for role {}, which a Nano tensor group does not compute",
                    entry.encoding, entry.role
                ));
            }
            Ok(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_NOT_COMPUTED,
            ))
        })
        .collect()
}

/// The seats of a group. `grows`: the cache takes its memory as they grow, under the one byte budget. Their records always do.
pub(super) const fn group_places(
    seats: usize,
    window: usize,
    blocks: usize,
    grows: bool,
) -> NanoSeatPlaces {
    NanoSeatPlaces {
        seats,
        window,
        blocks,
        copies: record_copies(2),
        grows,
    }
}

/// **The blocks of a group's pool on `cards` cards**, of a workspace whose limits count the host's blocks. One of the group's
/// holds the positions of as many of those as it has cards. A pool of every seat's window, also one that the host has cut to
/// whole blocks of the group a seat, holds each window at its own ceiling. A smaller one holds no more than the host has
/// priced, but a whole window.
///
/// Under the byte budget of `policy`, which is a card's, the pool is what the budget could hold beside one seat's states and the
/// block table can name: a block of the group takes from a card what one of sixteen positions takes from a card alone.
pub(crate) fn group_pool_blocks(limits: &EngineLimits, policy: &Policy, cards: usize) -> usize {
    let window = limits.max_blocks.div_ceil(cards);
    if policy.pool_kind == Policy::POOL_ONE_BUDGET {
        let beside = FIXED_SLACK + first_seat_bytes(cards) as u64;
        let held = policy.pool_value.saturating_sub(beside) / block_bytes(&LAYERS);
        let table = crate::plugin::models::addressable_pool_blocks(0);
        let held = usize::try_from(held.min(table)).unwrap_or(usize::MAX);
        return held.min(limits.seats * window).max(1);
    }
    let whole = limits.seats * (limits.max_blocks / cards) * cards;
    if limits.pool_blocks >= whole {
        limits.seats * window
    } else {
        (limits.pool_blocks / cards).max(window)
    }
}

/// The price of a group of `ranks` cards of a compute capability.
fn price(
    manifest: &ExecutionManifest,
    places: &NanoSeatPlaces,
    (ranks, capability): (usize, Option<(u32, u32)>),
) -> NvidiaResult<GroupPrice> {
    let capability = capability.ok_or_else(|| unanswered("a group on cards of no target"))?;
    let target = crate::engine::target_of_capability(capability).map_err(|e| unanswered(&e.0))?;
    GroupPrice::of(manifest, places, ranks, target).map_err(|error| unanswered(&error.0))
}

/// **What the driver takes on a card of a group beside every allocation**, by compute capability. A pass of a group is one
/// launch a card, so this does not grow with the layers as a span's part does. Four RTX 3090s, 2026-12-27: nothing at the load
/// and 5 MiB behind prompts of 215,000 tokens and 32 clients (the driver's own count, whole MiB).
const DRIVER_BYTES: &[((u32, u32), u64)] = &[((8, 6), 8 << 20)];

fn driver_bytes(target: Option<(u32, u32)>) -> Vec<u64> {
    let row = DRIVER_BYTES.iter().find(|row| Some(row.0) == target);
    row.map(|row| row.1).into_iter().collect()
}

/// What the card gives for each of `buffers`: whole granules for a large one, and shared ones for the small.
fn allocations(buffers: &[u64]) -> Vec<u64> {
    crate::engine::held_allocations(buffers.iter().copied(), false)
}

fn held(buffers: &[u64]) -> u64 {
    allocations(buffers).iter().sum()
}

impl NanoHolding {
    /// What each card of a group holds. The host's part stands with the first one.
    ///
    /// # Errors
    /// A manifest or a number of cards that a group does not run.
    pub(super) fn of_group(
        manifest: &ExecutionManifest,
        places: &NanoSeatPlaces,
        cards: (usize, Option<(u32, u32)>),
        answers: &[Role],
    ) -> NvidiaResult<Vec<Self>> {
        let price = price(manifest, places, cards)?;
        let (ranks, _) = cards;
        let pinned: u64 = price.pinned.iter().sum();
        // under the byte budget these are its own, mapped as the seats come
        let beside = |buffers: &[u64]| if places.grows { 0 } else { held(buffers) };
        let every = Self {
            weights: held(&price.weights),
            cache: beside(&[places.blocks as u64 * block_bytes(&LAYERS)]),
            state: beside(&[price.states]),
            scratch: held(&price.passes) + held(&[price.names]) + beside(&[price.room]),
            host: 0,
            coded_prompt: answers.iter().any(codes_a_prompt),
            coded_turns: false,
            run_rows: 0,
        };
        let mut cards = vec![every; ranks];
        if let Some(first) = cards.first_mut() {
            first.host = price.embeddings + ranks as u64 * pinned;
        }
        Ok(cards)
    }
}

/// **What each card of a group holds**, in rank order.
///
/// # Errors
/// Another cache than FP8 E4M3, a window or a plan that the engine does not serve, or a number of cards that a group does not
/// have.
pub(crate) fn tensor_placement(
    manifest: &ExecutionManifest,
    query: &Query,
    plan: &[Role],
    capability: Option<(u32, u32)>,
) -> NvidiaResult<Vec<Rank>> {
    const FP8: u32 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
    if (query.key_encoding, query.value_encoding) != (FP8, FP8) {
        return Err(unanswered("a group holds fp8-e4m3 keys and values alone"));
    }
    let own = cache_pair();
    let plan = if plan.is_empty() { &own[..] } else { plan };
    resolve_group_plan(plan).map_err(|why| unanswered(&why))?;
    admit_window(query.seats, query.positions)?;
    let whole = |value: u64| usize::try_from(value).map_err(refused);
    let (seats, ranks) = (whole(query.seats)?, query.ranks as usize);
    if !matches!(ranks, 2 | 4) {
        return Err(unanswered(&format!(
            "a tensor group of {ranks} cards, and this one runs over 2 or 4 equal shares"
        )));
    }
    let positions = whole(query.positions)?;
    let window = positions.div_ceil(block_positions(ranks));
    // the pool is no part of the answer
    let grows = one_budget(plan);
    let places = group_places(seats, window, seats * window, grows);
    let price = price(manifest, &places, (ranks, capability))?;
    let (exchange, passes) = price
        .passes
        .split_first()
        .ok_or_else(|| unanswered("a group of no pass"))?;
    let pinned: u64 = price.pinned.iter().sum();
    let parts = WorkingParts {
        code: driver_bytes(capability),
        pass_scratch: allocations(passes),
        unattributed: if grows {
            allocations(&[price.names])
        } else {
            allocations(&[price.names, price.states, price.room])
        },
        host_held: price.embeddings + ranks as u64 * pinned,
        // a card maps the page-locked memory of all of them
        tables: tables(vec![pinned; ranks], plan, capability),
        ..WorkingParts::default()
    };
    let working = tenta_pool_runtime::price(&parts, placement::nvidia_charge()).map_err(refused)?;
    // the cache is one buffer, whatever the host cuts it to, and [`group_pool_blocks`] may hold a block more of every seat's window
    // than the host counts; under the byte budget it grows by whole granules
    let ragged = window - positions.div_ceil(BLOCK) / ranks;
    let rounding = if grows {
        0
    } else {
        granules(1 + seats * ragged * block_bytes(&LAYERS) as usize)
    };
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    let rank = |rank: usize| Rank {
        struct_size: std::mem::size_of::<Rank>(),
        rank: rank as u32,
        layout: Rank::LAYOUT_GRID,
        whole_reason: 0,
        cached_key_heads: shape.kv_heads as u32,
        key_groups: 1,
        // each has the key head's rows of its own positions, an equal part of a block of sixteen
        slices: ranks as u32,
        cache_bytes_per_block: (block_bytes(&LAYERS) / shape.attention_layers() as u64)
            .div_ceil(ranks as u64),
        weight_bytes: held(&price.weights),
        // where the parts of a pass's sums arrive
        exchange_bytes: granules(*exchange as usize),
        working_allocations: working.allocations,
        working_bytes: working.bytes + rounding,
        working_budgeted: working.budgeted + rounding,
    };
    Ok((0..ranks).map(rank).collect())
}
