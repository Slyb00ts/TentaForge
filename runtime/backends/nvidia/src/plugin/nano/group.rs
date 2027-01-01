// =============================================================================
// File: plugin/nano/group.rs
// Description: NemoChonk Nano as a tensor group behind the plugin: what it computes of a plan, what each card holds and what the host reads of that before a load.
// Example: let ranks = tensor_placement(&manifest, &query, &plan, target)?;
// =============================================================================

//! Every card of a group has its slice of the cache's positions ([`block_positions`]), all of the model's layers and its share
//! of their matrices. The answers here and the load read one price ([`GroupPrice`]), so a host that cuts the pool beside them
//! has cut it beside what the cards will hold.

use super::{
    BLOCK, FIXED_SLACK, NanoHolding, cache_pair, codes_a_turn, copies_spans, record_copies,
    refused, resolve_entries, tables, unanswered,
};
use super::{admit_window, codes_a_prompt};
use crate::emitter::kernels::nano_chain::RowForm;
use crate::engine::EngineLimits;
use crate::nano_group::{GroupLoad, GroupPrice, RANK_BLOCK_BYTES, first_seat_bytes};
use crate::nano_seats::{NanoSeatPlaces, granules};
use crate::plugin::error::NvidiaResult;
use crate::plugin::placement;
use crate::plugin::precision::one_budget;
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, PrecisionRoleRepr as Role, TensorPlacementQueryRepr as Query,
    TensorPlacementRepr as Rank, WorkspacePolicyRepr as Policy, precision_role as role,
};
use tenta_execution_artifact::ExecutionManifest;
use tenta_pool_runtime::WorkingParts;
use tenta_tensor_parallel::nemochonk::group::block_positions;

/// What a group computes of each entry of `plan` over the file of `manifest`.
///
/// # Errors
/// As [`resolve_rows`], or a file with a matrix that no group multiplies.
pub(crate) fn resolve_group_plan(
    manifest: &ExecutionManifest,
    plan: &[Role],
) -> Result<Vec<Role>, String> {
    let form = GroupLoad::form(manifest).ok_or(NO_FORM)?;
    resolve_rows(form, plan)
}

/// Why a group refuses a file.
pub(super) const NO_FORM: &str = "a tensor group multiplies MXFP4 experts beside Q8_0 or BF16 projections, and this file has \
                                  other matrices";

/// What a group computes of each entry of `plan` over a file whose rows have this form ([`GroupLoad::form`]).
///
/// Rows of numbers are `f32` in every product, so such a group has the model's own activations in prompts and in decode rows, and
/// neither INT8 prompts nor the copy of the projections that those read. Rows of codes are 16-bit in every product of the
/// chain, so `f32` activations that a plan requires are refused there. Neither has an entry for the decode rows' 16-bit codes yet.
///
/// # Errors
/// As [`super::resolve_plan`], or a required entry that one card or a span computes and a group does not.
fn resolve_rows(form: RowForm, plan: &[Role]) -> Result<Vec<Role>, String> {
    let computes = |answer: &Role| {
        let activation = [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION].contains(&answer.role);
        let apart = codes_a_turn(answer)
            || match form {
                RowForm::Codes => {
                    activation
                        && answer.encoding == Role::NATIVE
                        && answer.requirement == Role::REQUIRED
                }
                RowForm::Numbers => codes_a_prompt(answer),
            };
        !apart && !copies_spans(answer)
    };
    let answers = resolve_entries(plan, None, true)?;
    plan.iter()
        .zip(answers)
        .map(|(entry, answer)| {
            if computes(&answer) {
                return Ok(answer);
            }
            if entry.requirement == Role::REQUIRED {
                return Err(format!(
                    "the plan requires {} in encoding {}, which a Nano tensor group does not compute over {} projections",
                    role::name(entry.role).unwrap_or("an unknown role"),
                    entry.encoding,
                    match form {
                        RowForm::Codes => "Q8_0",
                        RowForm::Numbers => "BF16",
                    }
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
        let held = policy.pool_value.saturating_sub(beside) / RANK_BLOCK_BYTES as u64;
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
        // under the byte budget these are its own, mapped as the seats come
        let beside = |buffers: &[u64]| if places.grows { 0 } else { held(buffers) };
        let every = Self {
            weights: held(&price.weights),
            cache: beside(&[places.blocks as u64 * RANK_BLOCK_BYTES as u64]),
            state: beside(&[price.states]),
            scratch: held(&price.passes) + held(&[price.names]) + beside(&[price.room]),
            host: 0,
            coded_prompt: answers.iter().any(codes_a_prompt),
            coded_turns: false,
            run_rows: 0,
        };
        let mut cards = vec![every; ranks];
        if let Some(first) = cards.first_mut() {
            first.host = price.host_bytes(ranks);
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
    resolve_group_plan(manifest, plan).map_err(|why| unanswered(&why))?;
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
    let parts = WorkingParts {
        code: driver_bytes(capability),
        pass_scratch: allocations(passes),
        unattributed: if grows {
            allocations(&[price.names])
        } else {
            allocations(&[price.names, price.states, price.room])
        },
        host_held: price.host_bytes(ranks),
        // a card maps the page-locked memory of all of them, each registration by its own pages
        tables: tables(price.registered(ranks), plan, capability),
        ..WorkingParts::default()
    };
    let working = tenta_pool_runtime::price(&parts, placement::nvidia_charge()).map_err(refused)?;
    // the cache is one buffer, whatever the host cuts it to, and [`group_pool_blocks`] may hold a block more of every seat's window
    // than the host counts; under the byte budget it grows by whole granules
    let ragged = window - positions.div_ceil(BLOCK) / ranks;
    let rounding = if grows {
        0
    } else {
        granules(1 + seats * ragged * RANK_BLOCK_BYTES)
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
        cache_bytes_per_block: (RANK_BLOCK_BYTES as u64 / shape.attention_layers() as u64)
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

#[cfg(test)]
mod tests {
    use super::super::{PLAN_INT16, PLAN_Q8_BLOCKS, cache_pair};
    use super::{
        KvBlockBytesRepr, Query, Role, RowForm, group_places, price, resolve_rows, role,
        tensor_placement,
    };
    use crate::nano_arena::raw_tests::made_manifest;
    use crate::plugin::runtime_overhead::registration_table_bytes;
    use tenta_model_formats::QuantizationType;
    use tenta_tensor_parallel::nemochonk::group::block_positions;

    /// **Every card of a group owes the page tables of every registration that the group makes, each rounded up by itself**, and the
    /// host's bytes are counted once.
    ///
    /// The sizes are those of the driver's rule on an RTX 3090: 2 MiB units and 512 KiB more for a registration, 224 MiB of the
    /// context's own, and a page of 2 MiB for every whole GiB. All registrations are of one unit, but four of a card with a wide
    /// pass: two of 4 MiB and two with the embeddings of the card's own rows, 48 MiB over the number of cards.
    ///
    /// **Mutation caught:** the registrations of a card added up before they are rounded, which quotes every card a page too little
    /// at each of these boundaries, and the embeddings of a round counted once a card.
    #[test]
    fn every_card_maps_every_registration_by_its_own_pages() {
        const MIB: u64 = 1 << 20;
        const SEATS: usize = 2;
        const POSITIONS: usize = 4096;
        const CARD: Option<(u32, u32)> = Some((8, 6));
        let [raw, blocks] = [QuantizationType::Bf16, QuantizationType::Q8_0]
            .map(|kind| made_manifest(kind.ggml_type()));
        // a card's registrations of one unit and its larger ones in the card's map, in halves of a MiB
        let few = 11 * 5;
        let wide = |ranks: usize| few + 2 * 9 + 2 * (96 / ranks as u64 + 1);
        let check = |file, ranks: usize, pieces, own| {
            let window = POSITIONS.div_ceil(block_positions(ranks));
            let places = group_places(SEATS, window, SEATS * window, false);
            let price = price(file, &places, (ranks, CARD)).unwrap();
            let registered = price.registered(ranks);
            // two rounds have the embeddings of their rows on the first card alone
            assert_eq!(registered.len(), ranks * pieces + 2);
            let whole_pages = |bytes: &u64| bytes.next_multiple_of(4096);
            let card: u64 = price.pinned.iter().map(whole_pages).sum();
            let once: u64 = price.shared.iter().map(whole_pages).sum();
            assert_eq!(once, 2 * (128 * 4 * 3072 + 4096));
            assert_eq!(
                price.host_bytes(ranks),
                price.embeddings + ranks as u64 * card + once
            );

            let mapped = (ranks as u64 * own + 2 * 5) * MIB / 2;
            let reached = (1024 - 224) * MIB - mapped;
            let quote = |beside: u64| {
                let others = Role::request(
                    role::HOST_REGISTRATIONS,
                    Role::REQUIRED,
                    Role::NATIVE,
                    [beside, 0, 0, 0],
                );
                let plan: Vec<_> = cache_pair().into_iter().chain([others]).collect();
                let pair = [KvBlockBytesRepr::ENCODING_FP8_E4M3; 2].into();
                let query = Query::new(ranks as u32, pair, SEATS as u64, POSITIONS as u64, 0);
                let cards = tensor_placement(file, &query, &plan, CARD).unwrap();
                assert_eq!(cards.len(), ranks);
                cards
                    .iter()
                    .map(|card| card.working_bytes)
                    .collect::<Vec<_>>()
            };
            let [below, at] = std::thread::scope(|scope| {
                [reached - 1, reached]
                    .map(|beside| scope.spawn(move || quote(beside)))
                    .map(|quoted| quoted.join().unwrap())
            });
            let page_more: Vec<_> = below.iter().map(|bytes| bytes + 2 * MIB).collect();
            assert_eq!(at, page_more, "{ranks} cards, {pieces} registrations each");
            // the same bytes as one registration a card do not reach it
            let added = vec![price.pinned.iter().sum::<u64>(); ranks];
            assert_eq!(registration_table_bytes(CARD, added, reached), 0);
        };
        // a price walks every job of a group
        std::thread::scope(|scope| {
            for ranks in [2, 4] {
                for (file, pieces, own) in [(&raw, 11, few), (&blocks, 15, wide(ranks))] {
                    let check = &check;
                    scope.spawn(move || check(file, ranks, pieces, own));
                }
            }
        });
    }

    /// A group answers what its rows are: numbers have the model's own activations and no codes, and codes are never called
    /// `f32` where a plan requires that.
    ///
    /// **Mutation caught:** one table of answers for both forms, which would take a required INT8 prompt over BF16 matrices and
    /// run it in `f32`, or a required `f32` over `Q8_0` ones and run it in codes.
    #[test]
    fn a_group_answers_by_the_form_of_its_rows() {
        let roads = [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION];
        let resolve = |form, entries: &[Role]| {
            let plan: Vec<_> = cache_pair().iter().chain(entries).copied().collect();
            resolve_rows(form, &plan).map(|answers| answers[2..].to_vec())
        };
        let entry =
            |role, requirement, encoding| Role::request(role, requirement, encoding, [0; 4]);
        for role in roads {
            let native = entry(role, Role::REQUIRED, Role::NATIVE);
            let own = resolve(RowForm::Numbers, &[native]).unwrap()[0];
            assert_eq!(
                (own.encoding, own.reason),
                (Role::NATIVE, Role::REASON_HONOURED)
            );
            let why = resolve(RowForm::Codes, &[native]).unwrap_err();
            assert!(why.contains("Q8_0 projections"), "{why}");
        }
        let prompt = [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION].into_iter();
        for (role, encoding) in prompt.zip([PLAN_Q8_BLOCKS, PLAN_INT16]) {
            let why = resolve(RowForm::Numbers, &[entry(role, Role::REQUIRED, encoding)]);
            let why = why.unwrap_err();
            assert!(why.contains("BF16 projections"), "{why}");
            let own = resolve(RowForm::Numbers, &[entry(role, Role::PREFERRED, encoding)]);
            let own = own.unwrap()[0];
            assert_eq!(
                (own.encoding, own.reason),
                (Role::NATIVE, Role::REASON_NOT_COMPUTED)
            );
        }
        // the matrix unit's prompt over the other file stays as it was
        let coded = entry(role::PROMPT_ACTIVATION, Role::REQUIRED, PLAN_Q8_BLOCKS);
        let own = resolve(RowForm::Codes, &[coded]).unwrap()[0];
        assert_eq!(
            (own.encoding, own.reason),
            (PLAN_Q8_BLOCKS, Role::REASON_HONOURED)
        );
        // the copy of the projections goes with an INT8 prompt, which neither group reads it for
        let copied = [u64::from(PLAN_Q8_BLOCKS), role::WEIGHT_COPY_PROMPT, 0, 0];
        for form in [RowForm::Codes, RowForm::Numbers] {
            let copy =
                |requirement| Role::request(role::WEIGHT_COPY, requirement, PLAN_Q8_BLOCKS, copied);
            let prompt = Role {
                requirement: Role::PREFERRED,
                ..coded
            };
            assert!(resolve(form, &[prompt, copy(Role::REQUIRED)]).is_err());
            let own = resolve(form, &[prompt, copy(Role::PREFERRED)]).unwrap()[1];
            assert_eq!(own.reason, Role::REASON_NOT_COMPUTED);
        }
        // the cache is required in FP8 E4M3 over either
        assert!(resolve_rows(RowForm::Numbers, &[]).is_err());
    }
}
