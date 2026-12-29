// =============================================================================
// File: stages.rs
// Description: The host rule that divides a model's layers between the devices a span names
//              (ABI 21 group 23, multi-GPU slice E1): contiguous ranges, chosen so the key and
//              value pool every stage can hold — and so the pool the model gets — is largest.
// Example: let (ends, pool) = stage_split(&layers, tail, (per_block, granule), &devices)?;
// =============================================================================

//! **Why the pool decides the split.** Every stage of a spanned model maps one block table, so the
//! model's pool is the smallest pool any stage can cut: a stage that holds a block for each of its
//! cached layers on a card with less room left caps every other stage. The split that serves the
//! most positions is therefore the one that maximises the smallest stage's pool — weights, the
//! tail the stage keeps and the working set on one side, each stage's cached layers on the other.
//! Since E2 a stage keeps only the tail it reads ([`StageTail`]): the head on the last stage, the
//! embedding on the first (and on the last of a hybrid model, whose drafter gathers from it).

use std::io;

/// **The card a span's drafter loads on** (ADR-0049 decision 7, slice S24-10): the last stage of a
/// pipeline, the last rank of a tensor group — the one rule the AMD backend attaches it by.
pub use tenta_tensor_parallel::drafter::drafter_rank;
/// **One layer of a model, as the split weighs it, and the weights outside every layer** —
/// the planner's own types (ADR-0049 slice S24-11), so the span's ledger and the plan weigh a stage
/// by the one rule, [`stage_weights`].
pub use tenta_tensor_parallel::planner::{StageLayer, StageTail, stage_weights};

/// **One device a span may place a stage on**: what it has free for this model, and what a stage
/// costs it before any layer — the working set and the slack the backend reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageDevice {
    pub free: u64,
    pub fixed: u64,
}

/// What one block of the pool costs a stage for each cached layer it holds.
///
/// Each cached layer's pool is two arenas (its keys and its values), each an allocation the card takes in
/// whole `granule`s, so a stage charges a granule of rounding for each (as a one-card fit charges them).
fn blocks_of(
    device: StageDevice,
    weights: u64,
    tail: u64,
    cached: u64,
    (per_block, granule): (u64, u64),
) -> u64 {
    let used = weights
        .saturating_add(tail)
        .saturating_add(device.fixed)
        .saturating_add(cached.saturating_mul(2).saturating_mul(granule));
    let room = device.free.saturating_sub(used);
    if cached == 0 {
        // A stage with no cache bounds no pool; it only has to hold its weights.
        return if used <= device.free { u64::MAX } else { 0 };
    }
    room / cached.saturating_mul(per_block).max(1)
}

/// **The layer each stage's range ends at**, one per device, the last the model's layer count —
/// and the pool, in blocks, the smallest stage then holds, which every stage is cut for.
///
/// Every stage holds at least one layer and the part of `tail` it reads. `per_block` is what one pool block costs one cached layer. The ranges maximise the smallest
/// stage's pool; ties keep the earlier boundary. Refused when there are fewer layers than devices,
/// fewer than two devices, or when no split leaves every stage room for its weights.
pub fn stage_split(
    layers: &[StageLayer],
    tail: &StageTail,
    (per_block, granule): (u64, u64),
    devices: &[StageDevice],
) -> io::Result<(Vec<u32>, u64)> {
    let count = layers.len();
    let stages = devices.len();
    if stages < 2 || count < stages {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a span of {stages} devices over {count} layers"),
        ));
    }
    let mut weight_prefix = Vec::with_capacity(count + 1);
    let mut cached_prefix = Vec::with_capacity(count + 1);
    let (mut weights, mut cached) = (0_u64, 0_u64);
    weight_prefix.push(weights);
    cached_prefix.push(cached);
    for layer in layers {
        weights = weights.saturating_add(layer.weight_bytes);
        cached += u64::from(layer.cached);
        weight_prefix.push(weights);
        cached_prefix.push(cached);
    }
    let broken = || io::Error::other("a split index past its tables");
    let pool_of = |stage: usize, from: usize, to: usize| -> io::Result<u64> {
        let at = |prefix: &[u64], index: usize| prefix.get(index).copied().ok_or_else(broken);
        let device = devices.get(stage).copied().ok_or_else(broken)?;
        Ok(blocks_of(
            device,
            at(&weight_prefix, to)? - at(&weight_prefix, from)?,
            tail.bytes(stage == 0, stage + 1 == stages),
            tail.cache_rows(
                at(&cached_prefix, to)? - at(&cached_prefix, from)?,
                stage + 1 == stages,
            ),
            (per_block, granule),
        ))
    };
    // best[s][e]: the largest smallest-pool of stages 0..=s covering layers 0..e, and where stage s
    // began. Stage s must leave at least one layer for every later stage.
    let mut best: Vec<Vec<Option<(u64, usize)>>> = vec![vec![None; count + 1]; stages];
    for stage in 0..stages {
        let latest = count - (stages - 1 - stage);
        for end in stage + 1..=latest {
            let chosen = if stage == 0 {
                Some((pool_of(0, 0, end)?, 0))
            } else {
                let mut chosen: Option<(u64, usize)> = None;
                for start in stage..end {
                    let before = best
                        .get(stage - 1)
                        .and_then(|row| row.get(start))
                        .copied()
                        .flatten();
                    let Some((before, _)) = before else {
                        continue;
                    };
                    let pool = before.min(pool_of(stage, start, end)?);
                    if chosen.is_none_or(|(held, _)| pool > held) {
                        chosen = Some((pool, start));
                    }
                }
                chosen
            };
            if let Some(slot) = best.get_mut(stage).and_then(|row| row.get_mut(end)) {
                *slot = chosen;
            }
        }
    }
    let answer = |stage: usize, end: usize| {
        best.get(stage)
            .and_then(|row| row.get(end))
            .copied()
            .flatten()
    };
    let Some((pool, _)) = answer(stages - 1, count) else {
        return Err(io::Error::other(
            "no split of these layers over these devices",
        ));
    };
    if pool == 0 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            "no split leaves every stage room for its weights and one block of cache",
        ));
    }
    let mut ends = vec![0_u32; stages];
    let mut end = count;
    for stage in (0..stages).rev() {
        if let Some(slot) = ends.get_mut(stage) {
            *slot = u32::try_from(end).map_err(|_| io::Error::other("a layer past u32"))?;
        }
        let (_, start) = answer(stage, end).ok_or_else(broken)?;
        end = start;
    }
    Ok((ends, pool))
}

/// **What a stage of a span pays a prompt pass**, from the backend's measured row: each layer that keeps no key/value
/// cache (`recurrent`), each that does (`cached`), what a GiB of a layer's weights adds to either (`per_gib`, for a model
/// whose layers do not all hold experts), and what the first and the last stage pay beside their layers (the first
/// stage's embedding and its upload, the last's head). One unit throughout (a row's microseconds a pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageCosts {
    pub recurrent: u64,
    pub cached: u64,
    pub per_gib: u64,
    pub first: u64,
    pub last: u64,
}

impl StageCosts {
    /// Each layer's figure, in the model's order.
    #[must_use]
    pub fn of_layers(&self, layers: &[StageLayer]) -> Vec<u64> {
        layers
            .iter()
            .map(|layer| {
                let own = if layer.cached {
                    self.cached
                } else {
                    self.recurrent
                };
                let weighed = u128::from(self.per_gib) * u128::from(layer.weight_bytes);
                own.saturating_add(u64::try_from(weighed >> 30).unwrap_or(u64::MAX))
            })
            .collect()
    }

    /// **The slowest stage of the split `ends` of `layers`** (`tenta_schedule::pipeline::slowest_stage`), `None` for
    /// ends that are not a split of them.
    #[must_use]
    pub fn slowest(&self, layers: &[StageLayer], ends: &[u32]) -> Option<u64> {
        let ends: Vec<usize> = ends.iter().map(|end| *end as usize).collect();
        tenta_schedule::pipeline::slowest_stage(&self.of_layers(layers), &ends, |stage| {
            self.extra(stage, ends.len())
        })
    }

    /// What stage `stage` of `stages` pays beside its layers.
    #[must_use]
    pub const fn extra(&self, stage: usize, stages: usize) -> u64 {
        let mut extra = 0_u64;
        if stage == 0 {
            extra = extra.saturating_add(self.first);
        }
        if stage + 1 == stages {
            extra = extra.saturating_add(self.last);
        }
        extra
    }
}

/// **A span's split by its stages' cost, within the pool** (the coordinator's order of 2026-12-16, prefill first): the
/// split whose slowest stage costs least (`tenta_schedule::pipeline::balanced_ends`, `costs` the backend's measured row)
/// among those whose every stage still holds the pool [`stage_split`] fits, cut at `reach` (the blocks the model's table
/// addresses, ABI 74): no position a start would serve is given for the balance. Each stage's pool is priced from its
/// own boundaries. Answers the ends and the pool, and the pool split's ends beside them (equal where the balance moved
/// nothing).
///
/// # Errors
/// As [`stage_split`].
pub fn balanced_stage_split(
    layers: &[StageLayer],
    tail: &StageTail,
    (per_block, granule): (u64, u64),
    devices: &[StageDevice],
    costs: &StageCosts,
    reach: Option<u64>,
) -> io::Result<(Vec<u32>, u64, Vec<u32>)> {
    let (pool_ends, best) = stage_split(layers, tail, (per_block, granule), devices)?;
    let floor = reach.map_or(best, |reach| best.min(reach));
    let stages = devices.len();
    let fits = |stage: usize, from: usize, to: usize| {
        let (kept, cached) = stage_weights(layers, tail, &(from..to));
        devices.get(stage).is_some_and(|device| {
            blocks_of(*device, kept, 0, cached, (per_block, granule)) >= floor
        })
    };
    let Some(ends) = tenta_schedule::pipeline::balanced_ends(
        &costs.of_layers(layers),
        stages,
        |stage| costs.extra(stage, stages),
        fits,
    ) else {
        return Ok((pool_ends.clone(), best, pool_ends));
    };
    let ends = ends
        .into_iter()
        .map(|end| u32::try_from(end).map_err(|_| io::Error::other("a layer past u32")))
        .collect::<io::Result<Vec<u32>>>()?;
    let pool = stage_pool(layers, tail, (per_block, granule), devices, &ends)?;
    Ok((ends, pool, pool_ends))
}

/// **The pool, in blocks, every stage of a declared split holds**: the smallest any stage's card
/// leaves room for once it holds its layers, the tail and its working set.
pub fn stage_pool(
    layers: &[StageLayer],
    tail: &StageTail,
    (per_block, granule): (u64, u64),
    devices: &[StageDevice],
    ends: &[u32],
) -> io::Result<u64> {
    let mut start = 0_usize;
    let mut pool = u64::MAX;
    for (device, end) in devices.iter().zip(ends) {
        let end = *end as usize;
        if layers.get(start..end).is_none() {
            return Err(io::Error::other("a declared split past the model"));
        }
        let (kept, cached) = stage_weights(layers, tail, &(start..end));
        pool = pool.min(blocks_of(*device, kept, 0, cached, (per_block, granule)));
        start = end;
    }
    if pool == 0 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            "a stage of this split has no room for its weights and one block of cache",
        ));
    }
    Ok(pool)
}

/// **The widest tensor-parallel group the backend's engines run a model of schedule class
/// `schedule_class` in** (ADR-0049): the dense engine (class 0, slice S24-5) and the hybrid engine
/// (class 1, slice S24-6) and the hybrid engine's routed schedule (class 4, the ADR-0049 amendment
/// of 2026-12-07) sum any group by the rank tree, up to the span's
/// [`DEVICE_SPAN_MAX_STAGES`] (unverified on hardware past the pair). The model's own units bound a
/// group further (`ModelSpec::max_degree`, and the residency rule's refusal at the cut). A routed stream (class 5,
/// ADR-0049 amendment of 2026-12-11) is a pair at most: its attention splits by its two key heads and its engine runs no
/// grid past them.
///
/// [`DEVICE_SPAN_MAX_STAGES`]: tenta_device::plugin::repr::DEVICE_SPAN_MAX_STAGES
#[must_use]
pub const fn served_tensor_degree(schedule_class: u32) -> usize {
    match schedule_class {
        0 | 1 | 4 => tenta_device::plugin::repr::DEVICE_SPAN_MAX_STAGES,
        5 => 2,
        // a schedule class no engine runs is never a tensor group
        _ => 1,
    }
}

/// **Refuses a tensor-parallel span the ABI cannot carry** (`--span tensor`), before any card's
/// placement is read or anything is loaded: two to [`TENSOR_SPAN_MAX_RANKS`] ranks (ABI 23 group
/// 25; thirty-two since ABI 24). Whether the backend's engines run the model as such a group is the backend's answer to
/// `get_tensor_placement`, which refuses by name a schedule class no engine sums or a group the
/// model's units cannot give every rank a share of.
///
/// [`TENSOR_SPAN_MAX_RANKS`]: tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS
///
/// # Errors
///
/// A group of fewer than two cards or more than the ABI's ranks, by name.
pub fn admit_tensor_group(cards: usize) -> io::Result<()> {
    let most = tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS;
    if !(tenta_device::plugin::repr::TENSOR_SPAN_MIN_RANKS..=most).contains(&cards) {
        return Err(io::Error::other(format!(
            "a tensor-parallel group of {cards} cards: a group is two to {most} devices of one \
             backend (ABI 24; a model over several machines is several plugin instances, \
             ADR-0049 slice S24-13)"
        )));
    }
    Ok(())
}

/// **The ranges an operator wrote**: `layers` divided at the given boundaries, refused unless they
/// strictly increase inside the model and give every device a stage.
pub fn declared_split(boundaries: &[u32], layers: usize, devices: usize) -> io::Result<Vec<u32>> {
    let mut ends: Vec<u32> = boundaries.to_vec();
    ends.push(u32::try_from(layers).map_err(|_| io::Error::other("a layer past u32"))?);
    if ends.len() != devices
        || ends.first().is_some_and(|first| *first == 0)
        || ends
            .windows(2)
            .any(|pair| matches!(pair, [left, right] if left >= right))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a split of {layers} layers over {devices} devices names {} increasing \
                 boundaries inside the model, and {boundaries:?} does not",
                devices - 1
            ),
        ));
    }
    Ok(ends)
}

/// **Each layer's weight bytes, whether it holds a key and value cache, and the tail's bytes**,
/// read off a model's manifest for the split of its layers between the devices of a span (ABI 21
/// group 23). A weights tensor belongs to the layer its name numbers (`blk.N.` or `layers.N.`);
/// every other weights tensor is the tail: the head (`output.weight`), the embedding
/// (`token_embd.weight`) and the rest, which every stage keeps ([`StageTail`]). A layer caches when
/// the shape says it attends. NemoChonk Nano's sparse layers stand in no period, so they are its own schedule's.
///
/// # Errors
///
/// A manifest that does not decode, a layer the names do not cover, or a GDP shape that is not Nano's.
pub fn stage_layers_of_manifest(
    manifest: &[u8],
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> io::Result<(Vec<StageLayer>, StageTail)> {
    let decoded = tenta_execution_artifact::ExecutionManifest::decode(manifest)
        .map_err(|error| io::Error::other(format!("the manifest: {error}")))?;
    let nano = decoded.schedule_class == 7;
    let of_nano = *shape == tenta_device::plugin::repr::ModelShapeRepr::nemochonk_nano();
    if (nano || shape.gdp != [0; 4]) && !(nano && of_nano) {
        return Err(io::Error::other("GDP requires Nano's own stage schedule"));
    }
    layer_ledger(&decoded, shape)
}

fn layer_ledger(
    decoded: &tenta_execution_artifact::ExecutionManifest,
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> io::Result<(Vec<StageLayer>, StageTail)> {
    let layers = usize::try_from(shape.layers)
        .map_err(|_| io::Error::other("a layer count past the host"))?;
    let interval = shape.recurrence_full_attention_interval;
    let nano = (decoded.schedule_class == 7).then(tenta_core_types::ModelShape::nemochonk_nano);
    let mut staged: Vec<StageLayer> = (0..layers)
        .map(|layer| StageLayer {
            weight_bytes: 0,
            cached: match &nano {
                Some(model) => model.kind_of(layer) == tenta_core_types::LayerKind::FullAttention,
                None => {
                    shape.recurrence_present == 0
                        || (interval > 0 && (layer as u64 + 1).is_multiple_of(interval))
                }
            },
        })
        .collect();
    let mut tail = StageTail {
        // (a hybrid's drafter gathers from the last stage's copy; Nano's gathers nothing there)
        embedding_on_last: shape.recurrence_present != 0 && nano.is_none(),
        ..StageTail::default()
    };
    for tensor in decoded
        .tensors
        .iter()
        .filter(|tensor| tensor.span == tenta_execution_artifact::COMPONENT_WEIGHTS)
    {
        match layer_of_name(&tensor.name).and_then(|layer| staged.get_mut(layer)) {
            Some(layer) => layer.weight_bytes = layer.weight_bytes.saturating_add(tensor.length),
            None => match tensor.name.as_str() {
                "output.weight" => tail.head = tail.head.saturating_add(tensor.length),
                "token_embd.weight" => {
                    tail.embedding = tail.embedding.saturating_add(tensor.length);
                }
                _ => tail.shared = tail.shared.saturating_add(tensor.length),
            },
        }
    }
    // A head tied to the embedding is the embedding: the last stage reads it as its head.
    if tail.head == 0 {
        tail.embedding_on_last = true;
    }
    if staged.iter().any(|layer| layer.weight_bytes == 0) {
        return Err(io::Error::other(
            "a layer of this model names no weights tensor, so its layers cannot be divided",
        ));
    }
    Ok((staged, tail))
}

/// **The shape figures the residency rule reads, off the ABI's shape and the engine the manifest's
/// schedule class names** (ADR-0049 slice S24-4; the engine since S24-7b, whose attention split
/// programs are an engine's own). The tests' reading of the rule a backend's `get_tensor_placement`
/// answers by (ABI 23); the host reads the backend's answer.
///
/// # Errors
///
/// A manifest that does not decode, a schedule class no engine runs, or a figure past the host's
/// word.
#[cfg(test)]
fn shard_facts(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    manifest: &[u8],
) -> io::Result<tenta_tensor_parallel::residency::ShapeFacts> {
    let decoded = tenta_execution_artifact::ExecutionManifest::decode(manifest)
        .map_err(|error| io::Error::other(format!("the manifest: {error}")))?;
    let engine =
        tenta_tensor_parallel::residency::ShardEngine::of_schedule_class(decoded.schedule_class)
            .map_err(|error| io::Error::other(error.to_string()))?;
    tenta_tensor_parallel::residency::ShapeFacts::of_abi(shape, engine)
        .map_err(|error| io::Error::other(error.to_string()))
}

/// **The weight bytes each card of a tensor-parallel group of `ranks` holds**, rank by rank
/// (ADR-0049 decision 6, slice S24-4), read off the manifest by the rule the backend places them
/// by (`tenta_tensor_parallel::residency`): a hybrid model's rank its shards — its rows and steps
/// of every feed-forward, its heads of a split recurrence, its heads of the attention when a pair
/// caches its key heads alone (`attention`: the cache and the diagnostics that keep it whole) —
/// and every replicated tensor; a dense model's rank its rows and steps of every feed-forward and
/// every other tensor whole (slice S24-5). The tests' reading of the rule; since ABI 23 the host
/// reads each rank's figure off the backend's `get_tensor_placement` and holds the sealed rank's
/// ledger to it.
///
/// # Errors
///
/// A manifest that does not decode, or a model the group cannot split.
#[cfg(test)]
fn tensor_card_weight_bytes(
    manifest: &[u8],
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    ranks: usize,
    attention: tenta_tensor_parallel::residency::AttentionInputs,
) -> io::Result<Vec<u64>> {
    let decoded = tenta_execution_artifact::ExecutionManifest::decode(manifest)
        .map_err(|error| io::Error::other(format!("the manifest: {error}")))?;
    let facts = shard_facts(shape, manifest)?;
    let model = tenta_tensor_parallel::residency::ShardModel::of_manifest(&decoded, &facts)
        .map_err(|error| io::Error::other(error.to_string()))?;
    // the cut itself (S24-8 review M2): a grid's card holds every key head of its group, which a
    // key-head split's does not
    let attention =
        tenta_tensor_parallel::residency::attention_split(&facts, ranks, attention).cut();
    (0..ranks)
        .map(|rank| {
            model
                .rank_weight_bytes(rank, ranks, attention)
                .map_err(|error| io::Error::other(error.to_string()))
        })
        .collect()
}

/// **The pool, in blocks, every card of a tensor-parallel group holds** (ADR-0049 slice S24-4):
/// the least any card's free memory leaves for `cached` layers' blocks of `per_block` once it holds
/// its fixed bytes, the group's `exchange` and the weights its busiest rank holds (`card_weights`,
/// each rank's as the backend's `get_tensor_placement` answered it, ABI 23) — every card is charged
/// the busiest rank's, whichever rank it runs, so mixed memory follows the smallest card — and a
/// `granule` of rounding for each of every cached layer's two pool arenas (its keys and its values,
/// each an allocation the card takes in whole granules, as a one-card fit charges them: the 2x R9700
/// pair's 32 arenas held 36 to 48 MB past their blocks at 66,560 positions, 2026-11-14).
///
/// # Errors
///
/// No card, or a card with no room for one block.
pub fn tensor_pool(
    card_weights: &[u64],
    exchange: u64,
    cached: u64,
    (per_block, granule): (u64, u64),
    devices: &[StageDevice],
) -> io::Result<u64> {
    let weights = card_weights.iter().copied().max().unwrap_or(0);
    let pool = devices
        .iter()
        .map(|device| {
            blocks_of(
                StageDevice {
                    free: device.free,
                    fixed: device.fixed.saturating_add(exchange),
                },
                weights,
                0,
                cached,
                (per_block, granule),
            )
        })
        .min()
        .ok_or_else(|| io::Error::other("a tensor group of no cards"))?;
    if pool == 0 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            "a card of this group has no room for its shards, its exchange and one block of cache",
        ));
    }
    Ok(pool)
}

/// **A tensor group's cards as [`tensor_pool`] reads them where something else stands on one of them** (TF-P02-142, a
/// vision tower): `beside(i)` bytes are off card `i`'s free memory, and [`tensor_pool`] charges that card the busiest rank's
/// weights. What rank `i` holds less than the busiest is room on its own card, so those bytes count only past it. With
/// nothing beside the ranks the cards are answered as they are.
pub fn beside_the_lighter_ranks(
    devices: &[StageDevice],
    card_weights: &[u64],
    beside: impl Fn(usize) -> u64,
) -> Vec<StageDevice> {
    let busiest = card_weights.iter().copied().max().unwrap_or(0);
    let cards = devices.iter().enumerate();
    cards
        .map(|(rank, device)| {
            let own = card_weights.get(rank).copied().unwrap_or(busiest);
            StageDevice {
                free: device.free.saturating_add(beside(rank).min(busiest - own)),
                fixed: device.fixed,
            }
        })
        .collect()
}

/// **Each card of a tensor group charged its own working set as the group moves it** (S24-12a
/// review L3): `devices[i].fixed` is card `i`'s own report — its one-card working set and its
/// headroom — and the backend's group answer was asked of the first card, so the group's
/// difference is `group_working` less the first card's own working set (`devices[0].fixed` less
/// `first_headroom`); every card keeps its own figure moved by that difference, never below zero.
/// Equal cards are charged the answer itself.
pub fn tensor_card_fixed(devices: &mut [StageDevice], first_headroom: u64, group_working: u64) {
    let first = devices
        .first()
        .map_or(0, |device| device.fixed.saturating_sub(first_headroom));
    for device in devices {
        device.fixed = (i128::from(device.fixed) + i128::from(group_working) - i128::from(first))
            .clamp(0, i128::from(u64::MAX)) as u64;
    }
}

/// **A tensor group's fitted pool, cut whole over its grid's slices** (ADR-0049 S24-8, review M1):
/// a grid card holds every seat's share of the pool at its slice's ceiling
/// (`tenta_cache::SlicedTable::slice_pool_blocks`), so a pool fitted to a card's memory at a
/// rank's `cache_bytes_per_block` is rounded down to a multiple of `seats · slices` blocks — the
/// most slices any rank's `get_tensor_placement` answer holds one of (ABI 23) — which the card cuts
/// exactly `blocks / slices` a slice: the bytes it was charged, and a share every seat holds at
/// once. A group with no grid (one slice) keeps its pool.
///
/// # Errors
///
/// A pool of fewer blocks than the grid's slices times the seats.
pub fn tensor_grid_pool(blocks: u64, seats: usize, slices: usize) -> io::Result<u64> {
    if slices <= 1 {
        return Ok(blocks);
    }
    let unit = (slices as u64).saturating_mul(seats.max(1) as u64);
    let rounded = blocks / unit * unit;
    if rounded == 0 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "a card of this grid holds {blocks} blocks of cache, fewer than one block of each \
                 of its {slices} sequence slices for each of {seats} seats"
            ),
        ));
    }
    Ok(rounded)
}

/// The recurrence figures a host reads off a shape.
#[derive(Clone, Copy, Debug)]
struct Recurrence {
    value_heads: usize,
    key_heads: usize,
    state: usize,
}

/// What a tensor-parallel pair's card holds beside its shards: two exchange buffers and a partial
/// of a 256-row pass, the head's buffer of 64 whole logits rows (32 until TF-P02-101) of a vocabulary up to a quarter of
/// a million, the handoff signals, with room to spare (`residency::PAIR_EXCHANGE_BYTES`).
pub const TENSOR_EXCHANGE_BYTES: u64 = tenta_tensor_parallel::residency::PAIR_EXCHANGE_BYTES;

/// **The bytes one more sender past the pair's one takes on a card**: its two receive slots and one
/// intermediate sum of the rank tree, each a 2,048-row FP8 prompt pass of a hidden width up to
/// 8,192 in f32 (64 MiB each).
pub const SENDER_SLOT_BYTES: u64 = tenta_tensor_parallel::residency::SENDER_SLOT_BYTES;

/// **What a card of a group of `ranks` holds for the exchange**: the pair's
/// [`TENSOR_EXCHANGE_BYTES`] and [`SENDER_SLOT_BYTES`] for every sender past the pair's one (two
/// receive slots, `kernels::group::ReceiveSlots` in the AMD backend, and one rank-tree sum).
///
/// # Errors
///
/// A group of fewer than two cards.
pub fn tensor_exchange_bytes(ranks: usize) -> io::Result<u64> {
    tenta_tensor_parallel::residency::exchange_bytes(ranks)
        .map_err(|error| io::Error::other(error.to_string()))
}

/// The layer a tensor name numbers: the integer after a `blk` or `layers` segment.
fn layer_of_name(name: &str) -> Option<usize> {
    let mut segments = name.split('.');
    while let Some(segment) = segments.next() {
        if segment == "blk" || segment == "layers" {
            return segments.next().and_then(|number| number.parse().ok());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The planner over a span (ADR-0049 decision 9, slice S24-11).
// ---------------------------------------------------------------------------

/// The planner's words a span is planned in, for the binary that composes it.
pub use tenta_tensor_parallel::description::TopologyDescription;
pub use tenta_tensor_parallel::description::{parse_topology, read_description};
use tenta_tensor_parallel::partition::{MAX_TENSOR_RANKS, STEP_COLUMNS, TensorUnits};
pub use tenta_tensor_parallel::planner::ModelSpec;
use tenta_tensor_parallel::planner::{
    CacheRows, DeviceSpec, GroupBytes, LayerProfile, LinkFigures, LinkKind, LinkSpec, PlanInputs,
    Residency, TopologySpec, plan, plan_declared,
};
pub use tenta_tensor_parallel::planner::{ContextTarget, Declared, ParallelPlan};

/// **One card a span names, as the host probed it**: its index in `--devices`' numbering (the
/// machine's cards in PCI order), the GPU target its KFD topology reports, and what it has free
/// for this model (its placement report's, under `--vram-budget` the smaller of the two).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbedCard {
    pub index: u32,
    pub target: String,
    pub free: u64,
}

/// **The topology a span plans over** (ADR-0049 section 6.1): the probed cards — one machine,
/// their probed targets and free memory — and, from the operator's description when one is given,
/// their links, link measurements, other machines and measured passes.
///
/// Without a description every pair of probed cards is a link of kind `unprobed` with no
/// measurement: the host reads no peer-mapping fact before the backend opens the cards (the backend
/// maps each pair at load and keeps a host seam where a mapping is refused), and no link was timed.
/// With one, every probed card must be a device of it, of the target the card reports and on one
/// machine; its memory is the probed free figure, never the described one, and a pair of probed
/// cards the description links not at all is linked `unprobed`.
///
/// # Errors
///
/// A description that leaves out a probed card, names another target for it, or puts two probed
/// cards on different machines.
pub fn span_topology(
    cards: &[ProbedCard],
    described: Option<TopologyDescription>,
) -> io::Result<TopologyDescription> {
    let refused = |reason: String| io::Error::new(io::ErrorKind::InvalidInput, reason);
    let mut description = described.unwrap_or_else(|| TopologyDescription {
        topology: TopologySpec {
            devices: cards
                .iter()
                .map(|card| DeviceSpec {
                    id: card.index,
                    node: 0,
                    target: card.target.clone(),
                    memory_bytes: card.free,
                })
                .collect(),
            links: Vec::new(),
        },
        measured_passes: Vec::new(),
    });
    let mut node = None;
    for card in cards {
        let Some(device) = description
            .topology
            .devices
            .iter_mut()
            .find(|device| device.id == card.index)
        else {
            return Err(refused(format!(
                "the topology description names no device {}, which --devices spans",
                card.index
            )));
        };
        if device.target != card.target {
            return Err(refused(format!(
                "the topology description says device {} is {} and the card reports {}",
                card.index, device.target, card.target
            )));
        }
        if node.is_some_and(|node| node != device.node) {
            return Err(refused(format!(
                "the cards --devices names are in this machine, and the topology description \
                 puts device {} on another node",
                card.index
            )));
        }
        node = Some(device.node);
        device.memory_bytes = card.free;
    }
    for (at, a) in cards.iter().enumerate() {
        for b in cards.iter().skip(at + 1) {
            let linked = description.topology.links.iter().any(|link| {
                (link.a, link.b) == (a.index, b.index) || (link.a, link.b) == (b.index, a.index)
            });
            if !linked {
                description.topology.links.push(LinkSpec {
                    a: a.index,
                    b: b.index,
                    kind: LinkKind::Unprobed,
                    figures: None,
                });
            }
        }
    }
    Ok(description)
}

/// The shape figures a span's model spec reads.
#[derive(Clone, Copy, Debug)]
struct SpanShape {
    query_heads: usize,
    key_heads: usize,
    head_dim: usize,
    recurrence: Option<Recurrence>,
}

/// **The model as the planner sees a span of it**, read off its manifest and shape and the
/// backend's own placement figures: layers, attention layers, weight bytes, units and the serving
/// road's residency ([`Residency::Ledger`], ADR-0049 slice S24-4: a card of a group of each degree
/// from two holds its busiest rank's weights, `groups[d - 2]`, as the backend's
/// `get_tensor_placement` answered them — a hybrid model's shards and replicated tensors, a dense
/// model's feed-forward shards and the rest whole — and the whole cache at the backend's
/// `per_block` for one cached layer and block of `block_positions`; a degree past `groups` has no
/// share). `working` is the busiest card's working set and slack as its report states them, which
/// already holds the recurrent state, so the spec counts none apart. The exchange bytes are
/// [`tensor_exchange_bytes`]'s.
///
/// # Errors
///
/// A manifest that does not decode, or a layer the names do not cover.
pub fn span_model(
    manifest: &[u8],
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    per_block: u64,
    block_positions: u64,
    working: u64,
    groups: &[GroupFigures],
) -> io::Result<ModelSpec> {
    let decoded = tenta_execution_artifact::ExecutionManifest::decode(manifest)
        .map_err(|error| io::Error::other(format!("the manifest: {error}")))?;
    let nano = decoded.schedule_class == 7;
    if nano || shape.gdp != [0; 4] {
        use tenta_tensor_parallel::partition::AttentionLayout;
        // A Nano grid has one key head. Each supported degree names that many
        // sequence slices. Degree three keeps its index but has no placement.
        let grid_at = |group: &GroupFigures, ranks| {
            group.weights > 0
                && group.layout
                    == AttentionLayout::Grid {
                        key_groups: 1,
                        slices: ranks,
                    }
        };
        let grid = match groups {
            [two] => grid_at(two, 2),
            [two, GroupFigures::UNSPLIT_DEGREE, four] => {
                (*two == GroupFigures::UNSPLIT_DEGREE || grid_at(two, 2)) && grid_at(four, 4)
            }
            _ => false,
        };
        // no group is a span by layers, and a size that the backend does not cut keeps its place without weights
        let whole = groups
            .iter()
            .all(|group| group.layout == AttentionLayout::Whole)
            && groups.last().is_none_or(|group| group.weights > 0);
        if !nano
            || *shape != tenta_device::plugin::repr::ModelShapeRepr::nemochonk_nano()
            || !(grid || whole)
        {
            return Err(io::Error::other(
                "GDP requires Nano with a two- or four-card sequence grid, a whole cache per card, or a span by layers",
            ));
        }
    }
    let (layers, tail) = layer_ledger(&decoded, shape)?;
    let word =
        |value: u64| usize::try_from(value).map_err(|_| io::Error::other("a shape past usize"));
    let figures = SpanShape {
        query_heads: word(shape.query_heads)?,
        key_heads: word(shape.kv_heads)?,
        head_dim: word(shape.head_dim)?,
        recurrence: if shape.recurrence_present != 0 {
            Some(Recurrence {
                value_heads: word(shape.recurrence_value_heads)?,
                key_heads: word(shape.recurrence_key_heads)?,
                state: word(shape.recurrence_state)?,
            })
        } else {
            None
        },
    };
    let served = if nano {
        1 + groups.len()
    } else {
        served_tensor_degree(decoded.schedule_class)
    };
    let mut model = span_model_of(
        &layers,
        &tail,
        decoded
            .tensors
            .iter()
            .filter(|tensor| tensor.span == tenta_execution_artifact::COMPONENT_WEIGHTS)
            .map(|tensor| {
                (
                    tensor.name.as_str(),
                    tensor.dimensions.first().copied(),
                    tensor.length,
                )
            }),
        figures,
        (per_block, block_positions, working),
        GroupLedger {
            weights: groups.iter().map(|group| group.weights).collect(),
            layouts: groups.iter().map(|group| group.layout).collect(),
            // both engines' ranks hold their shards (the dense engine's since S24-5)
            sharded: matches!(decoded.schedule_class, 0 | 1 | 5 | 7),
        },
    );
    model.served_degree = served;
    Ok(model)
}

/// **What the planner reads of one group degree**: the weight bytes its busiest card holds and the
/// attention layout it runs, both off the backend's `get_tensor_placement` answer (ABI 23,
/// [`group_figures`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupFigures {
    pub weights: u64,
    pub layout: tenta_tensor_parallel::partition::AttentionLayout,
}

impl GroupFigures {
    /// **A degree the backend cannot split the model over** below one it can (the NVIDIA engine runs
    /// two and four cards, never three), kept in the list so every degree past it keeps its index: no
    /// weights, which the planner reads as no share.
    pub const UNSPLIT_DEGREE: Self = Self {
        weights: 0,
        layout: tenta_tensor_parallel::partition::AttentionLayout::Whole,
    };
}

/// **A group's figures off the backend's answer for every one of its ranks** (ABI 23 group 25):
/// the most weight bytes any rank holds, and the layout the ranks share — its key-head shares,
/// its grid of `key_groups × slices`, or whole.
#[must_use]
pub fn group_figures(answer: &[tenta_device::plugin::repr::TensorPlacementRepr]) -> GroupFigures {
    use tenta_device::plugin::repr::TensorPlacementRepr as Rank;
    use tenta_tensor_parallel::partition::AttentionLayout;
    let layout = match answer.first() {
        Some(rank) if rank.layout == Rank::LAYOUT_KEY_HEADS => AttentionLayout::KeyHeads,
        Some(rank) if rank.layout == Rank::LAYOUT_GRID => AttentionLayout::Grid {
            key_groups: rank.key_groups as usize,
            slices: rank.slices as usize,
        },
        _ => AttentionLayout::Whole,
    };
    GroupFigures {
        weights: answer
            .iter()
            .map(|rank| rank.weight_bytes)
            .max()
            .unwrap_or(0),
        layout,
    }
}

/// **The topology a span's plan is asked again over, once the backend measured its links** (ABI 23
/// group 25 `get_tensor_links`, ADR-0049 decision 9): `topology` with every link between two ranks
/// replaced by what the load timed — a peer-mapped or host-staged link with its one signalled hop
/// and its rate, rank `r` the card `ranks[r]`. A link between two ranks on one card (emulated) is
/// no machine's and is left as it was; one the backend did not time keeps the figures the
/// description gave it, its kind the backend's (S24-12a review L4).
#[must_use]
pub fn measured_topology(
    mut topology: TopologyDescription,
    links: &[tenta_device::plugin::repr::TensorLinkRepr],
    ranks: &[u32],
) -> TopologyDescription {
    use tenta_device::plugin::repr::TensorLinkRepr as Link;
    for link in links {
        let kind = match link.road {
            Link::ROAD_PEER => LinkKind::PeerMapped,
            Link::ROAD_HOST => LinkKind::HostStaged,
            // two ranks in different plugin instances (ABI 25, ADR-0049 slice S24-13b): another
            // machine's, to the planner, whatever wire the members run over
            Link::ROAD_REMOTE => LinkKind::Network,
            _ => continue,
        };
        let (Some(a), Some(b)) = (
            ranks.get(link.rank_a as usize).copied(),
            ranks.get(link.rank_b as usize).copied(),
        ) else {
            continue;
        };
        if a == b {
            continue;
        }
        let held = topology
            .topology
            .links
            .iter()
            .find(|held| (held.a, held.b) == (a, b) || (held.a, held.b) == (b, a))
            .and_then(|held| held.figures);
        let figures = if link.measured == 1 {
            Some(LinkFigures {
                latency_us: link.latency_ns as f64 / 1e3,
                bytes_per_us: link.bytes_per_second as f64 / 1e6,
            })
        } else {
            held
        };
        topology
            .topology
            .links
            .retain(|held| !((held.a, held.b) == (a, b) || (held.a, held.b) == (b, a)));
        topology.topology.links.push(LinkSpec {
            a,
            b,
            kind,
            figures,
        });
    }
    topology
}

/// **The planner's figures for a group of each degree from two to `devices`, by the residency
/// rule** — what a backend's `get_tensor_placement` answers (ABI 23), for the tests that build a
/// span's model without one: the busiest card's [`tensor_card_weight_bytes`] and the layout the
/// rule cuts the group by; none past a degree the group cannot split or the engines serve.
#[cfg(test)]
fn ruled_groups(
    manifest: &[u8],
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    devices: usize,
    attention: tenta_tensor_parallel::residency::AttentionInputs,
) -> Vec<GroupFigures> {
    let decoded = tenta_execution_artifact::ExecutionManifest::decode(manifest).unwrap();
    let facts = shard_facts(shape, manifest).unwrap();
    let mut groups = Vec::new();
    for degree in 2..=devices.min(served_tensor_degree(decoded.schedule_class)) {
        match tensor_card_weight_bytes(manifest, shape, degree, attention) {
            Ok(held) => groups.push(GroupFigures {
                weights: held.into_iter().max().unwrap_or(0),
                layout: served_layout(&facts, degree, attention),
            }),
            Err(_) => break,
        }
    }
    groups
}

/// **What the planner reads off a model for each group degree.**
struct GroupLedger {
    weights: Vec<u64>,
    layouts: Vec<tenta_tensor_parallel::partition::AttentionLayout>,
    sharded: bool,
}

/// **The attention layout a served group of `degree` runs**, by the residency rule the backend
/// cuts it by (ADR-0049 slices S24-7, S24-8): what the plan's line prints. The tests' reading of
/// the rule; the host reads the backend's answer ([`group_figures`]).
#[cfg(test)]
fn served_layout(
    facts: &tenta_tensor_parallel::residency::ShapeFacts,
    degree: usize,
    attention: tenta_tensor_parallel::residency::AttentionInputs,
) -> tenta_tensor_parallel::partition::AttentionLayout {
    use tenta_tensor_parallel::partition::AttentionLayout;
    use tenta_tensor_parallel::residency::AttentionSplit;
    match tenta_tensor_parallel::residency::attention_split(facts, degree, attention) {
        AttentionSplit::KeyHeads(_) => AttentionLayout::KeyHeads,
        AttentionSplit::Grid(places) => {
            let slices = places.first().map_or(1, |place| place.slices);
            AttentionLayout::Grid {
                key_groups: places.len() / slices.max(1),
                slices,
            }
        }
        AttentionSplit::Whole(_) => AttentionLayout::Whole,
    }
}

/// [`span_model`] over the split's layers and tail, the weights tensors by name, contraction
/// columns and length, and the ledger's group figures ([`group_ledger`]).
fn span_model_of<'a>(
    layers: &[StageLayer],
    tail: &StageTail,
    tensors: impl Iterator<Item = (&'a str, Option<u64>, u64)>,
    shape: SpanShape,
    (per_block, block_positions, working): (u64, u64, u64),
    ledger: GroupLedger,
) -> ModelSpec {
    let mut feed_forward: Option<usize> = None;
    for (name, columns, _) in tensors {
        if layer_of_name(name).is_none() {
            continue;
        }
        if name.ends_with(".ffn_down.weight") {
            // a projection the backend does not cut into whole steps bounds the group to one card
            let steps = columns
                .filter(|columns| *columns > 0 && columns.is_multiple_of(STEP_COLUMNS as u64))
                .and_then(|columns| usize::try_from(columns / STEP_COLUMNS as u64).ok())
                .unwrap_or(1);
            feed_forward = Some(feed_forward.map_or(steps, |held| held.min(steps)));
        }
    }
    // a recurrence the backend does not cut into whole units bounds the group to one card
    let recurrent = shape.recurrence.map_or(0, |recurrence| {
        tenta_tensor_parallel::partition::recurrence_shares(
            recurrence.value_heads,
            recurrence.key_heads,
            recurrence.state,
            1,
        )
        .ok()
        .map_or(1, |_| recurrence_units(recurrence))
    });
    ModelSpec {
        layers: layers.len(),
        attention_layers: layers.iter().filter(|layer| layer.cached).count(),
        split_weight_bytes: layers
            .iter()
            .fold(0_u64, |sum, layer| sum.saturating_add(layer.weight_bytes)),
        replicated_weight_bytes: tail
            .shared
            .saturating_add(tail.head)
            .saturating_add(tail.embedding),
        working_bytes: working,
        recurrent_state_bytes_per_seat: 0,
        units: TensorUnits {
            feed_forward: feed_forward.unwrap_or(MAX_TENSOR_RANKS),
            recurrent,
            query_heads: shape.query_heads,
            key_heads: shape.key_heads,
        },
        head_dim: shape.head_dim,
        cache: CacheRows::F16,
        group_bytes: GroupBytes {
            pair: TENSOR_EXCHANGE_BYTES,
            per_sender_past_pair: SENDER_SLOT_BYTES,
        },
        residency: Residency::Ledger {
            group_weight_bytes: ledger.weights,
            sharded: ledger.sharded,
            cache_bytes_per_block: per_block,
            block_positions,
            group_layouts: ledger.layouts,
        },
        // each stage weighed as the span's ledger weighs it: its own layers, its cached layers and
        // the part of the tail it keeps
        profile: Some(LayerProfile {
            layers: layers.to_vec(),
            tail: *tail,
        }),
        // what the engines serve is read off the manifest by `span_model`
        served_degree: MAX_TENSOR_RANKS,
    }
}

/// The recurrence's units: value heads whose output columns are whole 256-column steps, a unit
/// `lcm(state, 256) / state` heads (`partition::recurrence_shares`' rule), for a recurrence that
/// admitted one share.
fn recurrence_units(recurrence: Recurrence) -> usize {
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let state = recurrence.state.max(1);
    let unit = (STEP_COLUMNS / gcd(state, STEP_COLUMNS)).max(1);
    (recurrence.value_heads / unit).max(1)
}

/// **The plan of a span the operator declared** (`--devices`, `--span tensor`): the planner's
/// [`plan_declared`] over the span's topology, with the context target the pool the span cuts.
///
/// # Errors
///
/// What the planner refuses (a malformed topology or declaration, mixed GPU targets), by name.
pub fn span_parallel_plan(
    topology: TopologyDescription,
    model: ModelSpec,
    context: ContextTarget,
    declared: &Declared,
) -> io::Result<ParallelPlan> {
    plan_declared(
        &PlanInputs {
            topology: topology.topology,
            model,
            context,
            measured_passes: topology.measured_passes,
        },
        declared,
    )
    .map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("the span's plan: {error}"),
        )
    })
}

/// **The machines of a tensor group composed across plugin instances** (ADR-0049 slice S24-13b),
/// as its members stated them at the mesh (`member::GroupFacts`): one device a rank, its id the
/// rank, on the machine of its member (machines numbered by their members' first ranks), of the
/// target and with the free memory its member stated. Two ranks of one member are linked
/// `unprobed`, two of different members `network`, each unmeasured until the load's own
/// measurement answers (`measured_topology`).
#[must_use]
pub fn member_topology(cards: &[(u32, crate::member::StatedCard)]) -> TopologyDescription {
    let mut nodes: Vec<u32> = cards.iter().map(|(first, _)| *first).collect();
    nodes.dedup();
    let node_of = |first: u32| {
        nodes
            .iter()
            .position(|held| *held == first)
            .map_or(0, |at| u32::try_from(at).unwrap_or(u32::MAX))
    };
    let devices: Vec<DeviceSpec> = cards
        .iter()
        .enumerate()
        .map(|(rank, (first, card))| DeviceSpec {
            id: u32::try_from(rank).unwrap_or(u32::MAX),
            node: node_of(*first),
            target: card.target.clone(),
            memory_bytes: card.free,
        })
        .collect();
    let mut links = Vec::new();
    for (low, a) in devices.iter().enumerate() {
        for b in devices.iter().skip(low + 1) {
            links.push(LinkSpec {
                a: a.id,
                b: b.id,
                kind: if a.node == b.node {
                    LinkKind::Unprobed
                } else {
                    LinkKind::Network
                },
                figures: None,
            });
        }
    }
    TopologyDescription {
        topology: TopologySpec { devices, links },
        measured_passes: Vec::new(),
    }
}

/// **The planner's own plan of a topology** (ADR-0049 decision 9): a tensor group within each
/// island, pipeline stages only when the model fits no island, replicas for the rest — what it
/// would choose, beside what the operator declared ([`span_parallel_plan`]).
///
/// # Errors
///
/// The planner's refusal of the topology or the model, by name.
pub fn span_planned_plan(
    topology: TopologyDescription,
    model: ModelSpec,
    context: ContextTarget,
) -> io::Result<ParallelPlan> {
    plan(&PlanInputs {
        topology: topology.topology,
        model,
        context,
        measured_passes: topology.measured_passes,
    })
    .map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("the planner's plan: {error}"),
        )
    })
}

/// **Whether a plan is the data-parallel replicas the operator declared** (`--span replicas`,
/// TF-P02-109): every declared device is a replica of its own — one stage on one device, the whole
/// model — and none is idle. The planner chooses by fit first, so a model that fits no single card
/// comes back as groups or stages and is refused here by name rather than started as copies that
/// would not load.
///
/// # Errors
///
/// What the planner chose instead, by name.
pub fn replica_layout(plan: &ParallelPlan, declared: &[u32]) -> io::Result<()> {
    let single = |replica: &tenta_tensor_parallel::planner::ReplicaPlan| matches!(replica.stages.as_slice(), [stage] if stage.devices.len() == 1);
    let mut devices: Vec<u32> = plan
        .replicas
        .iter()
        .filter(|replica| single(replica))
        .flat_map(|replica| {
            replica
                .stages
                .iter()
                .flat_map(|stage| stage.devices.iter().copied())
        })
        .collect();
    devices.sort_unstable();
    let mut wanted = declared.to_vec();
    wanted.sort_unstable();
    if plan.replicas.iter().all(single) && plan.idle.is_empty() && devices == wanted {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "--span replicas runs the whole model on each of the cards {declared:?}, and the \
             planner, which chooses by fit first, did not find it fits one card: {}",
            plan.lines.join("; ")
        ),
    ))
}

/// **The devices of a plan's first replica in the order the span runs them**: the group's ranks,
/// or the stages' devices in stage order. The first is the card the load begins on; the rest are
/// the span's peers.
#[must_use]
pub fn span_order(plan: &ParallelPlan) -> Vec<u32> {
    plan.replicas
        .first()
        .map(|replica| {
            replica
                .stages
                .iter()
                .flat_map(|stage| stage.devices.iter().copied())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_tensor_parallel::residency::AttentionInputs;

    const GIB: u64 = 1 << 30;

    const MIB: u64 = 1 << 20;

    /// One weights tensor of the encoded test manifest: name, `ne0` columns, `ne1` rows, encoding
    /// and length.
    type NamedTensor = (String, u64, u64, u32, u64);

    /// MXFP4's resident step: 136 bytes a row of 256 columns.
    const STEP: u64 = 136;
    const MXFP4: u32 = tenta_core_types::encoding_code::MXFP4_RESIDENT;
    const BF16: u32 = tenta_core_types::encoding_code::BF16_RESIDENT;

    /// An MXFP4 tensor of `rows` by `columns`.
    fn mxfp4(name: String, columns: u64, rows: u64) -> NamedTensor {
        (name, columns, rows, MXFP4, rows * (columns / 256) * STEP)
    }

    /// **Qwen 3.8's tensor table at a narrow width** (MXFP4, its resident geometry): 64 layers,
    /// every fourth full attention over Qwen 3.8's 24 query heads of 256 and 4 key heads; a model
    /// width of 512, a feed-forward of 1,024 (four 256-row units), a recurrence of 4 value heads of
    /// 128 over 2 key heads (two units); the tail a BF16 head and embedding of 1,000 rows and the
    /// output norm.
    fn qwen38_tensors() -> Vec<NamedTensor> {
        let mut tensors = Vec::new();
        for layer in 0..64 {
            let named = |role: &str| format!("blk.{layer}.{role}.weight");
            tensors.push(mxfp4(named("ffn_gate"), 512, 1_024));
            tensors.push(mxfp4(named("ffn_up"), 512, 1_024));
            tensors.push(mxfp4(named("ffn_down"), 1_024, 512));
            if (layer + 1) % 4 == 0 {
                tensors.push(mxfp4(named("attn_q"), 512, 12_288));
                tensors.push(mxfp4(named("attn_k"), 512, 1_024));
                tensors.push(mxfp4(named("attn_v"), 512, 1_024));
                tensors.push(mxfp4(named("attn_output"), 6_144, 512));
            } else {
                tensors.push(mxfp4(named("attn_qkv"), 512, 1_024));
                tensors.push(mxfp4(named("attn_gate"), 512, 512));
                tensors.push(mxfp4(named("ssm_out"), 512, 512));
                tensors.push(mxfp4(named("ssm_alpha"), 512, 128));
            }
        }
        tensors.push(("output.weight".to_owned(), 512, 1_000, BF16, 1_000 * 1_024));
        tensors.push((
            "token_embd.weight".to_owned(),
            512,
            1_000,
            BF16,
            1_000 * 1_024,
        ));
        tensors.push(("output_norm.weight".to_owned(), 512, 1, 0, MIB));
        tensors.sort();
        tensors
    }

    /// The bytes of the test table's tensors `filter` names.
    fn total(tensors: &[NamedTensor], filter: &dyn Fn(&str) -> bool) -> u64 {
        tensors
            .iter()
            .filter(|(name, ..)| filter(name))
            .map(|(.., length)| *length)
            .sum()
    }

    /// **The tensor table as an encoded execution manifest**, through the codec's own encoder
    /// (derived hashes, one weights span), so the span code under test decodes it for real.
    fn manifest_of(tensors: Vec<NamedTensor>, schedule_class: u32) -> Vec<u8> {
        use tenta_core_types::{ContentHash, SchemaId};
        use tenta_execution_artifact::{
            ExecutionManifest, ManifestTensorDescriptor, ProfileDescriptor, SpanDescriptor,
        };
        let hash = || ContentHash::new(SchemaId::new("test-hash", 1).unwrap(), [0; 32]);
        let mut offset = 0_u64;
        let tensors: Vec<ManifestTensorDescriptor> = tensors
            .into_iter()
            .map(|(name, columns, rows, encoding, length)| {
                let tensor = ManifestTensorDescriptor {
                    role: 0,
                    name,
                    dimensions: vec![columns, rows],
                    encoding,
                    span: tenta_execution_artifact::COMPONENT_WEIGHTS,
                    offset,
                    length,
                    alignment: 256,
                    chunks: vec![[7; 32]; usize::try_from(length.div_ceil(MIB)).unwrap()],
                    hash: hash(),
                    provenance: String::new(),
                };
                offset += length;
                tensor
            })
            .collect();
        ExecutionManifest {
            profile: if schedule_class == 7 {
                tenta_execution_artifact::resident_profiles()
                    .unwrap()
                    .iter()
                    .find(|p| p.name == tenta_execution_artifact::NEMOCHONK_PROFILE_NAME)
                    .unwrap()
                    .descriptor()
            } else {
                ProfileDescriptor {
                    name: "s24-4-test".to_owned(),
                    version: 1,
                    body_hash: hash(),
                    schema_ref: hash(),
                }
            },
            model_snapshot_hash: if schedule_class == 7 {
                ContentHash::new(SchemaId::new("model-snapshot", 2).unwrap(), [0; 32])
            } else {
                hash()
            },
            binding_schema_id: "decode-v1".to_owned(),
            binding_schema_version: 1,
            binding_schema_hash: hash(),
            schedule_class,
            schedule_hash: hash(),
            spans: vec![SpanDescriptor {
                ordinal: 0,
                kind: 0,
                arena_offset: 0,
                length: offset,
                alignment: 256,
                hash: hash(),
            }],
            tensors,
            sections: Vec::new(),
            regions: Vec::new(),
        }
        .with_derived_hashes()
        .unwrap()
        .encode()
        .unwrap()
    }

    fn qwen38_manifest() -> Vec<u8> {
        manifest_of(qwen38_tensors(), 1)
    }

    #[test]
    fn nano_pair_uses_only_the_explicit_sparse_layers() {
        use tenta_tensor_parallel::partition::AttentionLayout;
        let mut shape = tenta_device::plugin::repr::ModelShapeRepr::nemochonk_nano();
        let manifest = manifest_of(
            (0..shape.layers)
                .map(|i| (format!("blk.{i:02}.input.weight"), 256, 1, BF16, 512))
                .collect(),
            7,
        );
        let pair = GroupFigures {
            weights: 8192,
            layout: AttentionLayout::Grid {
                key_groups: 1,
                slices: 2,
            },
        };
        let plan = |shape: &tenta_device::plugin::repr::ModelShapeRepr, groups: &[GroupFigures]| {
            span_model(&manifest, shape, 4096, 16, 1024, groups)
        };
        let (layers, tail) = stage_layers_of_manifest(&manifest, &shape).unwrap();
        assert_eq!(layers.iter().filter(|layer| layer.cached).count(), 8);
        assert!(layers[36].cached && !layers[39].cached);
        assert_eq!(stage_weights(&layers, &tail, &(0..10)), (10 * 512, 2));
        // A whole-prompt prediction head contributes a cache plane but no target layer.
        let with_head = StageTail {
            last_cache_rows: 1,
            ..tail
        };
        for (split, left, right) in [(20, 4, 5), (34, 7, 2)] {
            assert_eq!(stage_weights(&layers, &with_head, &(0..split)).1, left);
            assert_eq!(stage_weights(&layers, &with_head, &(split..40)).1, right);
            assert_eq!(stage_weights(&layers, &tail, &(split..40)).1, right - 1);
            let block = (10_240, 0);
            let devices = [(0..split, left), (split..40, right)].map(|(range, rows)| StageDevice {
                free: stage_weights(&layers, &with_head, &range).0
                    + rows * block.0 * if range.start == 0 { 11 } else { 10 },
                fixed: 0,
            });
            let ends = [split as u32, 40];
            assert_eq!(
                stage_pool(&layers, &with_head, block, &devices, &ends).unwrap(),
                10
            );
            let (cuts, blocks) = stage_split(&layers, &with_head, block, &devices).unwrap();
            assert_eq!(blocks, 10);
            assert_eq!(
                stage_pool(&layers, &with_head, block, &devices, &cuts).unwrap(),
                blocks
            );
        }
        assert_eq!(plan(&shape, &[]).unwrap().served_degree, 1);
        assert!(plan(&shape, &[GroupFigures::UNSPLIT_DEGREE]).is_err());
        assert!(plan(&shape, &[pair, pair]).is_err());
        let quarter = GroupFigures {
            layout: AttentionLayout::Grid {
                key_groups: 1,
                slices: 4,
            },
            ..pair
        };
        let absent = GroupFigures::UNSPLIT_DEGREE;
        for bad in [
            [pair, pair, quarter],
            [pair, absent, pair],
            [quarter, absent, quarter],
            [
                pair,
                absent,
                GroupFigures {
                    weights: 0,
                    ..quarter
                },
            ],
            [
                pair,
                absent,
                GroupFigures {
                    layout: AttentionLayout::Grid {
                        key_groups: 2,
                        slices: 2,
                    },
                    ..quarter
                },
            ],
        ] {
            assert!(plan(&shape, &bad).is_err(), "{bad:?}");
        }
        for two in [pair, absent] {
            let model = plan(&shape, &[two, absent, quarter]).unwrap();
            assert_eq!(model.served_degree, 4);
            let declared = span_parallel_plan(
                span_topology(&cards(&[32 << 30; 4]), None).unwrap(),
                model,
                ContextTarget {
                    positions: 2048,
                    seats: 1,
                },
                &Declared::TensorGroup(vec![0, 1, 2, 3]),
            )
            .unwrap();
            assert_eq!(declared.replicas[0].stages[0].degree(), 4);
        }
        // a group whose cards hold the whole cache, of the sizes that its backend cuts
        let whole = GroupFigures {
            layout: AttentionLayout::Whole,
            ..pair
        };
        let four = [whole, GroupFigures::UNSPLIT_DEGREE, whole];
        for (groups, cards_of_it) in [(&four[..1], 2), (&four[..], 4)] {
            let model = plan(&shape, groups).unwrap();
            assert_eq!(model.served_degree, cards_of_it);
            let declared = span_parallel_plan(
                span_topology(&cards(&vec![32 << 30; cards_of_it]), None).unwrap(),
                model,
                ContextTarget {
                    positions: 2048,
                    seats: 1,
                },
                &Declared::TensorGroup((0..cards_of_it as u32).collect()),
            )
            .unwrap();
            assert_eq!(declared.replicas[0].stages[0].degree(), cards_of_it);
        }
        assert!(plan(&shape, &four[..2]).is_err());
        assert!(plan(&shape, &[whole, pair]).is_err());
        let model = plan(&shape, &[pair]).unwrap();
        assert_eq!(model.served_degree, 2);
        let declared = span_parallel_plan(
            span_topology(&cards(&[32 << 30; 2]), None).unwrap(),
            model.clone(),
            ContextTarget {
                positions: 2048,
                seats: 1,
            },
            &Declared::TensorGroup(vec![0, 1]),
        )
        .unwrap();
        assert_eq!(span_order(&declared), vec![0, 1]);
        assert_eq!(declared.replicas[0].stages[0].degree(), 2);
        let sparse: Vec<_> = model
            .profile
            .unwrap()
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.cached.then_some(i))
            .collect();
        assert_eq!(sparse.len(), model.attention_layers);
        assert_eq!(sparse, [3, 7, 12, 17, 22, 27, 32, 36]);
        shape.gdp[0] ^= 1;
        assert!(plan(&shape, &[pair]).is_err());
    }

    #[test]
    fn gdp_requires_an_explicit_stage_schedule() {
        let manifest = qwen38_manifest();
        let mut shape = tenta_device::plugin::repr::ModelShapeRepr::nemochonk_nano();
        for interval in [0, 4] {
            shape.recurrence_full_attention_interval = interval;
            let error = stage_layers_of_manifest(&manifest, &shape).unwrap_err();
            assert!(error.to_string().contains("GDP"));
        }
    }

    /// Qwen 3.8's shape at the test table's width, as the ABI carries it.
    fn qwen38_shape() -> tenta_device::plugin::repr::ModelShapeRepr {
        tenta_device::plugin::repr::ModelShapeRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
            layers: 64,
            hidden: 512,
            feed_forward: 1_024,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1_024,
            rotary_dim: 64,
            rope_base_bits: 0,
            epsilon_bits: 0,
            context: 262_144,
            vocabulary: 1_000,
            recurrence_present: 1,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 128,
            recurrence_key_heads: 2,
            recurrence_value_heads: 4,
            recurrence_conv_kernel: 4,
            recurrence_full_attention_interval: 4,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    /// **A card of a hybrid model's pair holds the whole manifest less half of every split
    /// tensor** (ADR-0049 slice S24-4), worked out by hand: the feed-forward's three planes of 64
    /// layers, the 48 recurrent layers' value rows of `attn_qkv` (512 of its 1,024 rows), `attn_gate`
    /// and `ssm_out`, and the 16 attention layers' `attn_q`, `attn_k` and `attn_v` (the pair caches
    /// its key heads alone); the head, embedding, norm, `ssm_alpha` and the pair's `attn_output`
    /// whole. Three cards hold their floor shares of the feed-forward's four units (1, 1, 2) and of
    /// the attention's four key heads (1, 1, 2; slice S24-7) — each key head's quarter of
    /// `attn_q`, `attn_k`, `attn_v` and, past a pair, `attn_output` — and the recurrence's two units
    /// refuse three cards, so it stays whole.
    ///
    /// **Mutation caught:** the whole model charged, the attention kept whole for three cards or
    /// its output projection whole past a pair, the query and key rows of `attn_qkv` charged as
    /// split, or a replicated tensor charged as split.
    #[test]
    fn a_tensor_groups_cards_hold_their_shards_of_the_manifest() {
        let tensors = qwen38_tensors();
        let manifest = qwen38_manifest();
        let shape = qwen38_shape();
        let all = total(&tensors, &|_| true);
        let feed_forward = total(&tensors, &|name| name.contains(".ffn_"));
        let recurrent = total(&tensors, &|name| {
            name.ends_with(".attn_gate.weight") || name.ends_with(".ssm_out.weight")
        }) + 48 * 512 * 2 * STEP;
        let attention = total(&tensors, &|name| {
            [".attn_q.weight", ".attn_k.weight", ".attn_v.weight"]
                .iter()
                .any(|role| name.ends_with(role))
        });
        let pair = tensor_card_weight_bytes(&manifest, &shape, 2, NO_DIAGNOSTICS).unwrap();
        let held = all - (feed_forward + recurrent + attention) / 2;
        assert_eq!(pair, vec![held, held]);
        // three cards: feed-forward units 1, 1, 2 of 4 and key heads 1, 1, 2 of 4 (each with its
        // quarter of the output projection); the recurrence of two units stays whole
        let three = tensor_card_weight_bytes(&manifest, &shape, 3, NO_DIAGNOSTICS).unwrap();
        let unit = feed_forward / 4;
        let attended = attention + total(&tensors, &|name| name.ends_with(".attn_output.weight"));
        let key_head = attended / 4;
        assert_eq!(key_head * 4, attended);
        assert_eq!(
            three,
            vec![
                all - feed_forward + unit - attended + key_head,
                all - feed_forward + unit - attended + key_head,
                all - feed_forward + 2 * unit - attended + 2 * key_head
            ]
        );
        // a dense model's cards hold their feed-forward shards and every other byte (S24-5): half
        // of the feed-forward for a pair, the floor shares 1, 1, 2 of its four units for three
        let dense: Vec<NamedTensor> = tensors
            .iter()
            .filter(|(name, ..)| !name.starts_with("blk.") || name.contains(".ffn_"))
            .cloned()
            .collect();
        let dense_all = total(&dense, &|_| true);
        let dense_feed = total(&dense, &|name| name.contains(".ffn_"));
        let mut flat = qwen38_shape();
        flat.recurrence_present = 0;
        assert_eq!(
            tensor_card_weight_bytes(&manifest_of(dense.clone(), 0), &flat, 2, NO_DIAGNOSTICS)
                .unwrap(),
            vec![dense_all - dense_feed / 2; 2]
        );
        let dense_unit = dense_feed / 4;
        assert_eq!(
            tensor_card_weight_bytes(&manifest_of(dense, 0), &flat, 3, NO_DIAGNOSTICS).unwrap(),
            vec![
                dense_all - dense_feed + dense_unit,
                dense_all - dense_feed + dense_unit,
                dense_all - dense_feed + 2 * dense_unit
            ]
        );
        // a narrow int4/fp8-e4m3 cache keeps the attention whole, as the backend's cut does
        let narrow = tenta_tensor_parallel::residency::AttentionInputs {
            narrow_cache: true,
            ..NO_DIAGNOSTICS
        };
        assert_eq!(
            tensor_card_weight_bytes(&manifest, &shape, 2, narrow).unwrap(),
            vec![all - (feed_forward + recurrent) / 2; 2]
        );
        // a dense Q8_0 model splits too: the dense engine's products read any encoding
        let q8: Vec<NamedTensor> = tensors
            .iter()
            .filter(|(name, ..)| !name.starts_with("blk.") || name.contains(".ffn_"))
            .map(|(name, columns, rows, encoding, length)| {
                let q8 = if *encoding == MXFP4 { 6 } else { *encoding };
                (name.clone(), *columns, *rows, q8, *length)
            })
            .collect();
        let q8_all = total(&q8, &|_| true);
        let q8_feed = total(&q8, &|name| name.contains(".ffn_"));
        assert_eq!(
            tensor_card_weight_bytes(&manifest_of(q8, 0), &flat, 2, NO_DIAGNOSTICS).unwrap(),
            vec![q8_all - q8_feed / 2; 2]
        );
        // five cards are more than the feed-forward's four units
        assert!(tensor_card_weight_bytes(&manifest, &shape, 5, NO_DIAGNOSTICS).is_err());
    }

    /// **A tensor group's pool is what the smallest card holds beside the busiest rank's weights,
    /// the exchange and its fixed bytes** (mixed memory follows the smallest card); a card with
    /// no room for a block is refused.
    #[test]
    fn a_tensor_groups_pool_follows_its_smallest_card() {
        let device = |free: u64| StageDevice {
            free,
            fixed: 100 * MIB,
        };
        let weights = [3 * GIB, 3 * GIB + MIB];
        let room = |free: u64| free - 100 * MIB - TENSOR_EXCHANGE_BYTES - (3 * GIB + MIB);
        let per_block = 64 << 10;
        assert_eq!(
            tensor_pool(
                &weights,
                TENSOR_EXCHANGE_BYTES,
                16,
                (per_block, 0),
                &[device(8 * GIB), device(6 * GIB)]
            )
            .unwrap(),
            room(6 * GIB) / (16 * per_block)
        );
        // every cached layer's two arenas take a granule of rounding each
        assert_eq!(
            tensor_pool(
                &weights,
                TENSOR_EXCHANGE_BYTES,
                16,
                (per_block, 2 * MIB),
                &[device(8 * GIB), device(6 * GIB)]
            )
            .unwrap(),
            (room(6 * GIB) - 32 * 2 * MIB) / (16 * per_block)
        );
        assert!(
            tensor_pool(
                &weights,
                TENSOR_EXCHANGE_BYTES,
                16,
                (per_block, 0),
                &[device(3 * GIB)]
            )
            .is_err()
        );
        assert_eq!(tensor_exchange_bytes(2).unwrap(), TENSOR_EXCHANGE_BYTES);
        assert_eq!(
            tensor_exchange_bytes(4).unwrap(),
            TENSOR_EXCHANGE_BYTES + 2 * SENDER_SLOT_BYTES
        );
        assert!(tensor_exchange_bytes(1).is_err());
    }

    /// The most slices any card of a group of `ranks` holds one of, by the residency rule over a
    /// half-precision cache with no diagnostic: what the backend's placement answers.
    fn grid_slices(facts: &tenta_tensor_parallel::residency::ShapeFacts, ranks: usize) -> usize {
        tenta_tensor_parallel::residency::cache_slices(facts, ranks, NO_DIAGNOSTICS)
            .into_iter()
            .max()
            .unwrap_or(1)
    }

    /// **Every card of a group keeps its own working set, moved by the group's** (review L3):
    /// equal cards get the answer plus their headroom; a card whose own figure is larger keeps
    /// that much more; a group answer above the one-card figure raises every card by as much.
    #[test]
    fn each_card_keeps_its_own_working_set_moved_by_the_groups() {
        let mut devices = [
            StageDevice {
                free: 9,
                fixed: 100 + 10,
            },
            StageDevice {
                free: 9,
                fixed: 100 + 10,
            },
            StageDevice {
                free: 9,
                fixed: 130 + 12,
            },
        ];
        tensor_card_fixed(&mut devices, 10, 90);
        assert_eq!(devices.map(|device| device.fixed), [100, 100, 132]);
        let mut grown = [StageDevice {
            free: 9,
            fixed: 110,
        }];
        tensor_card_fixed(&mut grown, 10, 125);
        assert_eq!(grown[0].fixed, 135);
    }

    /// **A tower on the lighter rank's card takes that rank's room first** (TF-P02-142): a pair of 29 and 26 with a tower of
    /// 2 on its second card keeps the pool it has without one, a tower of 4 costs it what lies past the 3 the rank
    /// leaves, and on the busiest rank's card every byte of it counts. A tower past the room of its card is refused by
    /// name, before anything is placed, and a start without a tower reads its cards as they are.
    ///
    /// **Mutation.** Hand [`tensor_pool`] the cards as they are, credit the busiest rank's card, or credit a card more than
    /// its rank leaves: this fails.
    #[test]
    fn a_tower_takes_the_room_its_lighter_rank_leaves() {
        let weights = [29, 26];
        let pool = |towers: [u64; 2]| {
            let cards = towers.map(|tower| StageDevice {
                free: 34 - tower,
                fixed: 1,
            });
            let read = beside_the_lighter_ranks(&cards, &weights, |rank| towers[rank]);
            assert_eq!(read == cards, towers[1] == 0);
            tensor_pool(&weights, 0, 1, (1, 0), &read).map_err(|error| error.to_string())
        };
        assert_eq!(pool([0, 0]), Ok(4));
        assert_eq!(pool([0, 2]), Ok(4));
        assert_eq!(pool([0, 4]), Ok(3));
        assert_eq!(pool([0, 6]), Ok(1));
        assert_eq!(pool([2, 0]), Ok(2));
        for past in [[0, 7], [0, 20], [4, 0]] {
            let refused = pool(past).expect_err("a tower past its card");
            assert!(refused.contains("no room for its shards"), "{refused}");
        }
    }

    /// A half-precision cache and no diagnostic.
    const NO_DIAGNOSTICS: tenta_tensor_parallel::residency::AttentionInputs =
        tenta_tensor_parallel::residency::AttentionInputs {
            narrow_cache: false,
            replicated: false,
            vector_attention: false,
            one_kv_head: false,
            fp8_cache: false,
            grid_slices: None,
        };

    /// Qwen 3.8's recurrence: 48 value heads of 128 over 16 key heads (24 two-head units).
    const QWEN38: Recurrence = Recurrence {
        value_heads: 48,
        key_heads: 16,
        state: 128,
    };

    /// The figures the planner and the ledger both read: a 16-position block of 64 KiB a cached
    /// layer, 256 MiB of working set and slack, cards with 2.5 GiB free for this model.
    const PER_BLOCK: u64 = 64 << 10;
    const WORKING: u64 = 256 * MIB;
    const FREE: u64 = 2_560 * MIB;

    fn cards(free: &[u64]) -> Vec<ProbedCard> {
        free.iter()
            .enumerate()
            .map(|(index, free)| ProbedCard {
                index: index as u32,
                target: "gfx1201".to_owned(),
                free: *free,
            })
            .collect()
    }

    /// **The plan's line names the layout the residency rule cuts a served group by** (ADR-0049
    /// slice S24-8; the line said `query-heads` for every group before): Qwen 3.8's key-head
    /// shares from two to four cards, its grid past them — one key-head group of five slices, two
    /// of three, one of seven, four of two — and whole where the FP8 cache keeps a grid whole.
    ///
    /// **Mutation caught:** a served group labelled by the planner's own layout rather than the
    /// cut's, or a grid's groups and slices transposed.
    #[test]
    fn a_served_groups_layout_is_the_residency_rules() {
        use tenta_tensor_parallel::partition::AttentionLayout;
        let facts = tenta_tensor_parallel::residency::ShapeFacts::of_abi(
            &qwen38_shape(),
            tenta_tensor_parallel::residency::ShardEngine::Hybrid,
        )
        .unwrap();
        let grid = |key_groups, slices| AttentionLayout::Grid { key_groups, slices };
        let layouts: Vec<AttentionLayout> = (2..=8)
            .map(|degree| served_layout(&facts, degree, NO_DIAGNOSTICS))
            .collect();
        assert_eq!(
            layouts,
            [
                AttentionLayout::KeyHeads,
                AttentionLayout::KeyHeads,
                AttentionLayout::KeyHeads,
                grid(1, 5),
                grid(2, 3),
                grid(1, 7),
                grid(4, 2),
            ]
        );
        assert_eq!(grid(2, 3).label(), "grid-2x3");
        let fp8 = AttentionInputs {
            fp8_cache: true,
            ..NO_DIAGNOSTICS
        };
        assert_eq!(served_layout(&facts, 6, fp8), AttentionLayout::Whole);
        assert_eq!(served_layout(&facts, 4, fp8), AttentionLayout::KeyHeads);
    }

    /// **A span's model spec is the manifest's, decoded**: the encoded manifest's every layer and
    /// tail tensor, the 16 attention layers, 4 feed-forward and 2 recurrent units, the ledger's
    /// residency — the busiest card of a group of each degree to the span's devices, its shards —
    /// at the backend's block figure, and the layer profile `stage_layers_of_manifest` reads off the
    /// same bytes.
    ///
    /// **Mutation caught:** a group charged the whole model, a degree past the span's devices
    /// figured, the recurrence's units taken as its value heads, the profile left out.
    #[test]
    fn a_spans_model_spec_is_read_off_its_manifest() {
        let manifest = qwen38_manifest();
        let shape = qwen38_shape();
        let spec = span_model(
            &manifest,
            &shape,
            PER_BLOCK,
            16,
            WORKING,
            &ruled_groups(&manifest, &shape, 3, NO_DIAGNOSTICS),
        )
        .unwrap();
        let tensors = qwen38_tensors();
        assert_eq!(spec.layers, 64);
        assert_eq!(spec.attention_layers, 16);
        assert_eq!(
            spec.split_weight_bytes,
            total(&tensors, &|name| name.starts_with("blk."))
        );
        assert_eq!(
            spec.replicated_weight_bytes,
            total(&tensors, &|name| !name.starts_with("blk."))
        );
        assert_eq!(spec.units.feed_forward, 4);
        assert_eq!(spec.units.recurrent, 2);
        assert_eq!(spec.units.max_degree(), 2);
        assert_eq!(spec.working_bytes, WORKING);
        let busiest = |ranks: usize| {
            tensor_card_weight_bytes(&manifest, &shape, ranks, NO_DIAGNOSTICS)
                .unwrap()
                .into_iter()
                .max()
                .unwrap()
        };
        // a hybrid model's group is served at any degree the span admits (S24-6): three cards
        // cannot split this recurrence's two units, so each holds it whole beside its third of the
        // feed-forward, and holds half of the attention on its busiest card with half of the
        // output projection the pair holds whole (S24-7)
        let recurrent = total(&tensors, &|name| {
            name.ends_with(".attn_gate.weight") || name.ends_with(".ssm_out.weight")
        }) + 48 * 512 * 2 * STEP;
        let output = total(&tensors, &|name| name.ends_with(".attn_output.weight"));
        assert_eq!(busiest(3) + output / 2, busiest(2) + recurrent / 2);
        assert_eq!(
            spec.residency,
            Residency::Ledger {
                group_weight_bytes: vec![busiest(2), busiest(3)],
                sharded: true,
                cache_bytes_per_block: PER_BLOCK,
                block_positions: 16,
                group_layouts: vec![
                    tenta_tensor_parallel::partition::AttentionLayout::KeyHeads,
                    tenta_tensor_parallel::partition::AttentionLayout::KeyHeads,
                ],
            }
        );
        assert_eq!(spec.served_degree, 32);
        let (layers, tail) = stage_layers_of_manifest(&manifest, &shape).unwrap();
        assert_eq!(spec.profile, Some(LayerProfile { layers, tail }));
        assert_eq!(spec.group_bytes.of(2), TENSOR_EXCHANGE_BYTES);
        assert_eq!(
            spec.group_bytes.of(4),
            TENSOR_EXCHANGE_BYTES + 2 * SENDER_SLOT_BYTES
        );
    }

    /// **A group's planner figures are read off the backend's answer** (ABI 23 group 25): the most
    /// weights any rank holds and the layout its ranks share — key heads, a grid of `g × s`, or
    /// whole.
    ///
    /// **Mutation caught:** the least loaded rank's weights taken, or a grid's groups and slices
    /// transposed.
    #[test]
    fn a_groups_figures_are_the_backends_answer() {
        use tenta_device::plugin::repr::TensorPlacementRepr as Rank;
        use tenta_tensor_parallel::partition::AttentionLayout;
        let rank = |rank: u32, layout: u32, weights: u64| Rank {
            struct_size: std::mem::size_of::<Rank>(),
            rank,
            layout,
            whole_reason: 0,
            cached_key_heads: 1,
            key_groups: 2,
            slices: 3,
            cache_bytes_per_block: 1,
            weight_bytes: weights,
            exchange_bytes: 1,
            working_allocations: 1,
            working_bytes: 1,
            working_budgeted: 1,
        };
        let split = [
            rank(0, Rank::LAYOUT_KEY_HEADS, 5),
            rank(1, Rank::LAYOUT_KEY_HEADS, 7),
        ];
        assert_eq!(
            group_figures(&split),
            GroupFigures {
                weights: 7,
                layout: AttentionLayout::KeyHeads
            }
        );
        let grid: Vec<Rank> = (0..6).map(|at| rank(at, Rank::LAYOUT_GRID, 9)).collect();
        assert_eq!(
            group_figures(&grid).layout,
            AttentionLayout::Grid {
                key_groups: 2,
                slices: 3
            }
        );
        assert_eq!(
            group_figures(&[rank(0, Rank::LAYOUT_WHOLE, 1)]).layout,
            AttentionLayout::Whole
        );
    }

    /// **A grid's charge holds what its cut holds** (S24-12a review L6): for Qwen 3.8's grids of
    /// five to eight cards and several seat counts, a pool the host rounds by
    /// [`tensor_grid_pool`] at the answered slices is cut `blocks / slices` a slice by the card
    /// (`SlicedTable::slice_pool_blocks`, every seat's share at the slice's ceiling), so the bytes a
    /// rank is charged — the rounded pool at its answered block, `rank_block_bytes` — are never
    /// fewer than the slice's blocks of its whole key-head row, and at most a byte a block more.
    ///
    /// **Mutation caught:** the rounding dropped (a seat's slice share then rounds up past the
    /// charge), or the block cost divided by the group rather than the slices.
    #[test]
    fn a_grids_charge_holds_what_its_cut_holds() {
        use tenta_tensor_parallel::residency::{cache_key_heads, cache_slices, rank_block_bytes};
        let facts = shard_facts(&qwen38_shape(), &qwen38_manifest()).unwrap();
        // one card's block of every key head, key and value halves together
        let whole = 2 * PER_BLOCK;
        for ranks in 5..=8 {
            let keys = cache_key_heads(&facts, ranks, NO_DIAGNOSTICS);
            let slices = cache_slices(&facts, ranks, NO_DIAGNOSTICS);
            assert!(slices.iter().all(|slice| *slice >= 2), "{ranks}: a grid");
            let busiest = slices.iter().copied().max().unwrap();
            for seats in [1_usize, 2, 3, 4, 8] {
                for fitted in [97_u64, 1_003, 29_588, 52_097] {
                    let Ok(pool) = tensor_grid_pool(fitted, seats, busiest) else {
                        continue;
                    };
                    for (held, slice) in keys.iter().zip(&slices) {
                        let cut = tenta_cache::SlicedTable::slice_pool_blocks(
                            usize::try_from(pool).unwrap(),
                            seats,
                            *slice,
                        ) as u64;
                        assert_eq!(cut * *slice as u64, pool, "{ranks} {seats} {fitted}");
                        let charged = pool * rank_block_bytes(whole, facts.kv_heads, *held, *slice);
                        let real = cut * rank_block_bytes(whole, facts.kv_heads, *held, 1);
                        assert!(charged >= real, "{ranks} {seats} {fitted}");
                        assert!(charged - real <= pool, "{ranks} {seats} {fitted}");
                    }
                }
            }
        }
    }

    /// **The plan is asked again over the links the load measured** (ABI 23 group 25): a pair's
    /// peer link, timed, replaces the unprobed one the host planned before the load — and becomes
    /// an island edge — while a link between two ranks on one card (emulated) is no machine's and
    /// leaves the topology as it was.
    ///
    /// **Mutation caught:** the ranks read as card indexes, the figures' units mixed up, or an
    /// emulated link planned as a machine's.
    #[test]
    fn a_spans_plan_is_asked_again_over_its_measured_links() {
        use tenta_device::plugin::repr::TensorLinkRepr as Link;
        let probed = span_topology(&cards(&[FREE, FREE]), None).unwrap();
        let link = |road: u32| Link {
            struct_size: std::mem::size_of::<Link>(),
            rank_a: 0,
            rank_b: 1,
            road,
            measured: 1,
            latency_ns: 13_600,
            bytes_per_second: 27_000_000_000,
        };
        // ranks 0 and 1 run on cards 1 and 0
        let measured = measured_topology(probed.clone(), &[link(Link::ROAD_PEER)], &[1, 0]);
        assert_eq!(
            measured.topology.links,
            vec![LinkSpec {
                a: 1,
                b: 0,
                kind: LinkKind::PeerMapped,
                figures: Some(LinkFigures {
                    latency_us: 13.6,
                    bytes_per_us: 27_000.0,
                }),
            }]
        );
        let emulated = measured_topology(probed.clone(), &[link(Link::ROAD_SAME_CARD)], &[0, 1]);
        assert_eq!(emulated, probed);
        let host = measured_topology(probed.clone(), &[link(Link::ROAD_HOST)], &[0, 1]);
        assert_eq!(host.topology.links[0].kind, LinkKind::HostStaged);
        // a link the backend did not time keeps the operator's figures (review L4)
        let mut described = probed;
        described.topology.links[0].figures = Some(LinkFigures {
            latency_us: 20.0,
            bytes_per_us: 10_000.0,
        });
        let untimed = Link {
            measured: 0,
            latency_ns: 0,
            bytes_per_second: 0,
            ..link(Link::ROAD_PEER)
        };
        let kept = measured_topology(described.clone(), &[untimed], &[0, 1]);
        assert_eq!(
            kept.topology.links[0].figures,
            described.topology.links[0].figures
        );
        assert_eq!(kept.topology.links[0].kind, LinkKind::PeerMapped);
    }

    /// **The planner over the machines of a group across plugin instances** (ADR-0049 slice
    /// S24-13b): the members' stated cards are one machine a member, every pair across members a
    /// `network` link, measured where the load's measurement timed it (`ROAD_REMOTE`), and never an
    /// island edge — so the declared pair of two members is a group that spans islands, and the
    /// planner's own plan of the same machines puts no tensor group across them.
    ///
    /// **Mutation caught:** the members' cards on one machine, a remote link dropped from the
    /// measured topology, or a remote link planned as an island edge.
    #[test]
    fn a_group_across_plugin_instances_plans_over_its_members_machines() {
        use crate::member::StatedCard;
        use tenta_device::plugin::repr::TensorLinkRepr as Link;
        let card = |first: u32| {
            (
                first,
                StatedCard {
                    free: FREE,
                    target: "gfx1201".to_owned(),
                },
            )
        };
        // two members of one rank each
        let topology = member_topology(&[card(0), card(1)]);
        assert_eq!(
            topology
                .topology
                .devices
                .iter()
                .map(|device| (device.id, device.node))
                .collect::<Vec<_>>(),
            [(0, 0), (1, 1)]
        );
        assert_eq!(topology.topology.links[0].kind, LinkKind::Network);
        assert_eq!(topology.topology.links[0].figures, None);
        let remote = Link {
            struct_size: std::mem::size_of::<Link>(),
            rank_a: 0,
            rank_b: 1,
            road: Link::ROAD_REMOTE,
            measured: 1,
            latency_ns: 25_000,
            bytes_per_second: 460_000_000,
        };
        let measured = measured_topology(topology, &[remote], &[0, 1]);
        assert_eq!(
            measured.topology.links,
            vec![LinkSpec {
                a: 0,
                b: 1,
                kind: LinkKind::Network,
                figures: Some(LinkFigures {
                    latency_us: 25.0,
                    bytes_per_us: 460.0,
                }),
            }]
        );
        let manifest = qwen38_manifest();
        let shape = qwen38_shape();
        let spec = || {
            span_model(
                &manifest,
                &shape,
                PER_BLOCK,
                16,
                WORKING,
                &ruled_groups(&manifest, &shape, 2, NO_DIAGNOSTICS),
            )
            .unwrap()
        };
        let context = ContextTarget {
            positions: 4096,
            seats: 1,
        };
        let declared = span_parallel_plan(
            measured.clone(),
            spec(),
            context,
            &Declared::TensorGroup(vec![0, 1]),
        )
        .unwrap();
        assert_eq!(
            declared.islands,
            vec![vec![0], vec![1]],
            "a machine an island"
        );
        assert!(
            declared.lines.iter().any(|line| line.contains("network=1")),
            "{:?}",
            declared.lines
        );
        let planned = span_planned_plan(measured, spec(), context).unwrap();
        for replica in &planned.replicas {
            for stage in &replica.stages {
                assert!(
                    stage.devices.len() == 1,
                    "no tensor group across machines: {:?}",
                    planned.lines
                );
            }
        }
        // two members of two ranks each: two machines of two devices, an unprobed pair on each
        let four = member_topology(&[card(0), card(0), card(2), card(2)]);
        assert_eq!(
            four.topology
                .devices
                .iter()
                .map(|device| device.node)
                .collect::<Vec<_>>(),
            [0, 0, 1, 1]
        );
        let kinds: Vec<LinkKind> = four.topology.links.iter().map(|link| link.kind).collect();
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| **kind == LinkKind::Unprobed)
                .count(),
            2
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| **kind == LinkKind::Network)
                .count(),
            4
        );
    }

    /// **The probed topology is one machine of unprobed, unmeasured links**, and a description
    /// supplies links and machines but never the cards' memory or target: a probed card it leaves
    /// out, names as another target or puts on another machine is refused; a probed pair it does
    /// not link is linked `unprobed`.
    #[test]
    fn a_spans_topology_is_the_probe_and_the_operators_description() {
        let probed = span_topology(&cards(&[30 * GIB, 28 * GIB]), None).unwrap();
        assert_eq!(probed.topology.devices.len(), 2);
        assert_eq!(probed.topology.devices[1].memory_bytes, 28 * GIB);
        assert_eq!(
            probed.topology.links,
            vec![LinkSpec {
                a: 0,
                b: 1,
                kind: LinkKind::Unprobed,
                figures: None
            }]
        );
        let described =
            |text: &str| tenta_tensor_parallel::description::parse_topology(text).unwrap();
        let file = described(
            "machine 0 cards=2 target=gfx1201 memory=32GiB links=peer latency_us=13.6 \
             bytes_per_us=27000\nmachine 1 cards=2 target=gfx1201 memory=32GiB links=peer\n\
             network 0-1\npass degree=2 us=25000",
        );
        let merged = span_topology(&cards(&[30 * GIB, 28 * GIB]), Some(file)).unwrap();
        assert_eq!(merged.topology.devices.len(), 4);
        assert_eq!(merged.topology.devices[0].memory_bytes, 30 * GIB);
        assert_eq!(merged.topology.devices[2].memory_bytes, 32 * GIB);
        assert_eq!(merged.topology.links[0].kind, LinkKind::PeerMapped);
        assert_eq!(merged.measured_passes.len(), 1);
        for text in [
            "device 0 node=0 target=gfx1201 memory=32GiB",
            "machine 0 cards=2 target=gfx1100 memory=32GiB links=peer",
            "device 0 node=0 target=gfx1201 memory=32GiB\ndevice 1 node=1 target=gfx1201 memory=32GiB\nlink 0-1 kind=network",
        ] {
            assert!(
                span_topology(&cards(&[30 * GIB, 28 * GIB]), Some(described(text))).is_err(),
                "{text}"
            );
        }
        let unlinked = span_topology(
            &cards(&[30 * GIB, 28 * GIB]),
            Some(described(
                "device 0 node=0 target=gfx1201 memory=32GiB\ndevice 1 node=0 target=gfx1201 memory=32GiB",
            )),
        )
        .unwrap();
        assert_eq!(unlinked.topology.links[0].kind, LinkKind::Unprobed);
    }

    /// **What the span's ledger holds on one stage's card at a pool of `blocks`**: the stage's
    /// layers and the tail it keeps (the shared rule), its fixed bytes, and a block for each cached
    /// layer — and the ledger's own `stage_pool` agrees that this card holds that pool and not one
    /// block more.
    fn ledger_bytes(
        layers: &[StageLayer],
        tail: &StageTail,
        range: std::ops::Range<usize>,
        fixed: u64,
        blocks: u64,
    ) -> u64 {
        let (kept, cached) = stage_weights(layers, tail, &range);
        kept + fixed + blocks * cached * PER_BLOCK
    }

    /// **The pair `--devices 0,1` runs is the planner's answer, and its plan counts the bytes the
    /// span's ledger counts, stage by stage** (slice S24-11, review M1). Over the decoded manifest
    /// and the ledger's own pool: the declared tensor group is one stage of two, ranks `0, 1`, query
    /// heads, every layer, verified, and its busiest card's bytes are the ledger's (its shards and
    /// the replicated tensors, `tensor_card_weight_bytes`, since S24-4; the working set, the
    /// exchange, the pool `tensor_pool` cuts). The pipeline at the
    /// host's own split (`stage_split`) and at the declared splits `--split 20` and `--split 33`
    /// runs card 0 then card 1, and every stage's bytes are that stage's ledger figure — its own
    /// layers, cached layers and the part of the tail it keeps — and fit where the ledger admits
    /// the load. A pool one block larger does not fit the busiest card. Four cards plan as a group
    /// (the serving road refuses it before planning) and mixed targets are refused.
    #[test]
    fn the_declared_pair_is_todays_pair_and_its_plan_is_the_ledgers() {
        let manifest = qwen38_manifest();
        let shape = qwen38_shape();
        let (layers, tail) = stage_layers_of_manifest(&manifest, &shape).unwrap();
        let spec = || {
            span_model(
                &manifest,
                &shape,
                PER_BLOCK,
                16,
                WORKING,
                &ruled_groups(&manifest, &shape, 2, NO_DIAGNOSTICS),
            )
            .unwrap()
        };
        let topology = || span_topology(&cards(&[FREE, FREE]), None).unwrap();
        let context = |blocks: u64| ContextTarget {
            positions: blocks * 16 / 4,
            seats: 4,
        };
        // the tensor group: the ledger's pool, the planner's busiest card
        let held = tensor_card_weight_bytes(&manifest, &shape, 2, NO_DIAGNOSTICS).unwrap();
        let device = StageDevice {
            free: FREE,
            fixed: WORKING,
        };
        let blocks = tensor_pool(
            &held,
            TENSOR_EXCHANGE_BYTES,
            16,
            (PER_BLOCK, 0),
            &[device; 2],
        )
        .unwrap();
        let group_bytes =
            |blocks: u64| held[0] + WORKING + TENSOR_EXCHANGE_BYTES + blocks * 16 * PER_BLOCK;
        let plan = span_parallel_plan(
            topology(),
            spec(),
            context(blocks),
            &Declared::TensorGroup(vec![0, 1]),
        )
        .unwrap();
        assert_eq!(span_order(&plan), vec![0, 1]);
        let stage = &plan.replicas[0].stages[0];
        assert_eq!(stage.degree(), 2);
        assert_eq!(stage.layers, 0..64);
        // the layout the residency rule cuts the pair by (S24-8 fixed the stale `query-heads`)
        assert_eq!(
            stage.layout,
            tenta_tensor_parallel::partition::AttentionLayout::KeyHeads
        );
        assert_eq!(stage.card_bytes, group_bytes(blocks));
        assert!(stage.fits);
        assert!(
            group_bytes(blocks + 1) > FREE,
            "the pool is the most the card holds"
        );
        assert!(
            held[0] < stage_weights(&layers, &tail, &(0..64)).0,
            "a card of the pair holds less than the whole model"
        );
        assert!(
            plan.lines
                .iter()
                .any(|line| line.contains("tp=2 layout=key-heads")
                    && line.contains("fit=yes")
                    && line.contains("hardware=verified"))
        );
        assert!(plan.lines.iter().any(|line| line.contains("unprobed=1")));
        assert!(plan.lines[0].contains("context=4x"));
        // the pipeline: the host's split and two declared ones
        let devices = [StageDevice {
            free: FREE,
            fixed: WORKING,
        }; 2];
        let fitted = stage_split(&layers, &tail, (PER_BLOCK, 0), &devices).unwrap();
        let mut splits = vec![fitted];
        for boundary in [20_u32, 33] {
            let ends = declared_split(&[boundary], 64, 2).unwrap();
            let blocks = stage_pool(&layers, &tail, (PER_BLOCK, 0), &devices, &ends).unwrap();
            splits.push((ends, blocks));
        }
        for (ends, blocks) in splits {
            let pipeline = span_parallel_plan(
                topology(),
                spec(),
                context(blocks),
                &Declared::Pipeline {
                    devices: vec![0, 1],
                    ends: ends.iter().map(|end| *end as usize).collect(),
                },
            )
            .unwrap();
            assert_eq!(span_order(&pipeline), vec![0, 1]);
            let mut start = 0;
            for (stage, end) in pipeline.replicas[0].stages.iter().zip(&ends) {
                let range = start..*end as usize;
                assert_eq!(stage.layers, range, "{ends:?}");
                assert_eq!(
                    stage.card_bytes,
                    ledger_bytes(&layers, &tail, range.clone(), WORKING, blocks),
                    "{ends:?} stage {range:?}"
                );
                assert!(stage.fits, "{ends:?} stage {range:?}");
                start = *end as usize;
            }
        }
        // four probed cards of a hybrid model are admitted by the serving road and planned as a
        // group of four (its rank-tree sums, S24-6), labelled unverified on hardware; thirty-three
        // are past the span (nine since ABI 24 are not)
        assert!(admit_tensor_group(4).is_ok());
        assert!(admit_tensor_group(9).is_ok());
        assert!(admit_tensor_group(33).is_err());
        let hybrid_four = span_parallel_plan(
            span_topology(&cards(&[FREE; 4]), None).unwrap(),
            span_model(
                &manifest,
                &shape,
                PER_BLOCK,
                16,
                WORKING,
                &ruled_groups(&manifest, &shape, 4, NO_DIAGNOSTICS),
            )
            .unwrap(),
            context(blocks),
            &Declared::TensorGroup(vec![0, 1, 2, 3]),
        )
        .unwrap();
        assert!(
            hybrid_four
                .lines
                .iter()
                .any(|line| line.contains("tp=4") && line.contains("hardware=unverified"))
        );
        let dense: Vec<NamedTensor> = qwen38_tensors()
            .into_iter()
            .filter(|(name, ..)| !name.starts_with("blk.") || name.contains(".ffn_"))
            .collect();
        let dense = manifest_of(dense, 0);
        let mut flat = qwen38_shape();
        flat.recurrence_present = 0;
        assert!(admit_tensor_group(4).is_ok());
        let dense_spec = span_model(
            &dense,
            &flat,
            PER_BLOCK,
            16,
            WORKING,
            &ruled_groups(&dense, &flat, 4, NO_DIAGNOSTICS),
        )
        .unwrap();
        assert_eq!(dense_spec.served_degree, 32);
        let four = span_parallel_plan(
            span_topology(&cards(&[FREE; 4]), None).unwrap(),
            dense_spec,
            context(blocks),
            &Declared::TensorGroup(vec![0, 1, 2, 3]),
        )
        .unwrap();
        assert!(
            four.lines
                .iter()
                .any(|line| line.contains("tp=4") && line.contains("hardware=unverified"))
        );
        // mixed targets are refused by the planner
        let mut mixed = cards(&[FREE, FREE]);
        mixed[1].target = "gfx1100".to_owned();
        assert!(
            span_parallel_plan(
                span_topology(&mixed, None).unwrap(),
                spec(),
                context(blocks),
                &Declared::TensorGroup(vec![0, 1]),
            )
            .is_err()
        );
    }

    /// **Cards that each hold the model are spent as replicas, and cards that cannot are refused
    /// by name** (TF-P02-109): the planner's own choice over two probed cards, held to what
    /// `--span replicas` declared.
    #[test]
    fn the_planner_spends_cards_that_fit_one_as_replicas() {
        let (manifest, shape) = (qwen38_manifest(), qwen38_shape());
        let spec = || {
            span_model(
                &manifest,
                &shape,
                PER_BLOCK,
                16,
                WORKING,
                &ruled_groups(&manifest, &shape, 2, NO_DIAGNOSTICS),
            )
            .unwrap()
        };
        let context = ContextTarget {
            positions: 4096,
            seats: 1,
        };
        let roomy = span_planned_plan(
            span_topology(&cards(&[64 * 1024 * MIB; 2]), None).unwrap(),
            spec(),
            context,
        )
        .unwrap();
        replica_layout(&roomy, &[0, 1]).expect("two cards that fit the model are two replicas");
        assert!(replica_layout(&roomy, &[0, 1, 2]).is_err());
        // Cards too small for the model: the planner refuses them itself, or answers groups or
        // stages, which `--span replicas` refuses by name.
        if let Ok(tight) = span_planned_plan(
            span_topology(&cards(&[300 * MIB; 2]), None).unwrap(),
            spec(),
            context,
        ) {
            let refusal = replica_layout(&tight, &[0, 1]).expect_err("the model fits no card");
            assert!(refusal.to_string().contains("fits one card"), "{refusal}");
        }
    }

    /// **The review's repro (M1)**: Qwen 3.8's layers at full scale (250 MiB each, every fourth
    /// cached; a 600 MiB head and embedding and a 1 MiB shared tail kept as a hybrid keeps them),
    /// two 30 GiB cards with 2 GiB fixed, the host's split at layer 33: each stage's bytes are its
    /// ledger figure and fit the card — where spreading the tail and the cached layers evenly by
    /// layer count said 34,711,420,928 bytes and `fit=no` for a load the ledger admits.
    #[test]
    fn the_pipeline_plan_holds_the_ledgers_figure_at_full_scale() {
        let layers: Vec<StageLayer> = (0..64)
            .map(|layer| StageLayer {
                weight_bytes: 250 * MIB,
                cached: (layer + 1) % 4 == 0,
            })
            .collect();
        let tail = StageTail {
            shared: MIB,
            head: 600 * MIB,
            embedding: 600 * MIB,
            embedding_on_last: true,
            last_cache_rows: 0,
        };
        let devices = [StageDevice {
            free: 30 * GIB,
            fixed: 2 * GIB,
        }; 2];
        let (ends, blocks) = stage_split(&layers, &tail, (PER_BLOCK, 0), &devices).unwrap();
        assert_eq!(ends, vec![33, 64]);
        let spec = span_model_of(
            &layers,
            &tail,
            std::iter::empty(),
            SpanShape {
                query_heads: 24,
                key_heads: 4,
                head_dim: 256,
                recurrence: Some(QWEN38),
            },
            (PER_BLOCK, 16, 2 * GIB),
            GroupLedger {
                weights: Vec::new(),
                layouts: Vec::new(),
                sharded: true,
            },
        );
        let plan = span_parallel_plan(
            span_topology(&cards(&[30 * GIB, 30 * GIB]), None).unwrap(),
            spec,
            ContextTarget {
                positions: blocks * 16,
                seats: 1,
            },
            &Declared::Pipeline {
                devices: vec![0, 1],
                ends: vec![33, 64],
            },
        )
        .unwrap();
        let mut start = 0;
        for (stage, end) in plan.replicas[0].stages.iter().zip([33, 64]) {
            assert_eq!(
                stage.card_bytes,
                ledger_bytes(&layers, &tail, start..end, 2 * GIB, blocks)
            );
            assert!(stage.card_bytes <= 30 * GIB);
            start = end;
        }
        assert!(plan.replicas[0].stages.iter().all(|stage| stage.fits));
        assert!(plan.lines.iter().all(|line| !line.contains("fit=no")));
    }

    fn uniform(count: usize, bytes: u64) -> Vec<StageLayer> {
        vec![
            StageLayer {
                weight_bytes: bytes,
                cached: true,
            };
            count
        ]
    }

    #[test]
    fn two_equal_cards_split_a_uniform_model_in_half() {
        let device = StageDevice {
            free: 30 * GIB,
            fixed: GIB,
        };
        let (ends, _) = stage_split(
            &uniform(40, GIB / 4),
            &StageTail::whole(GIB),
            (1 << 20, 0),
            &[device, device],
        )
        .expect("a split");
        assert_eq!(ends, vec![20, 40]);
    }

    #[test]
    fn a_card_with_less_room_takes_fewer_layers() {
        let roomy = StageDevice {
            free: 30 * GIB,
            fixed: GIB,
        };
        let tight = StageDevice {
            free: 15 * GIB,
            fixed: GIB,
        };
        let (ends, _) = stage_split(
            &uniform(40, GIB / 4),
            &StageTail::whole(GIB),
            (1 << 20, 0),
            &[tight, roomy],
        )
        .expect("a split");
        assert!(ends[0] < 20, "the tight card took {} layers", ends[0]);
        assert_eq!(ends[1], 40);
    }

    #[test]
    fn only_cached_layers_bound_the_pool() {
        // A hybrid: every fourth layer is cached. The split balances what is left per cached layer.
        let layers: Vec<StageLayer> = (0..64)
            .map(|index| StageLayer {
                weight_bytes: GIB / 4,
                cached: index % 4 == 3,
            })
            .collect();
        let device = StageDevice {
            free: 30 * GIB,
            fixed: GIB,
        };
        let (ends, pool) = stage_split(
            &layers,
            &StageTail::whole(GIB),
            (1 << 20, 0),
            &[device, device],
        )
        .expect("a split");
        assert_eq!(
            stage_pool(
                &layers,
                &StageTail::whole(GIB),
                (1 << 20, 0),
                &[device, device],
                &ends
            )
            .expect("a pool"),
            pool
        );
        assert_eq!(ends.last(), Some(&64));
        assert!((28..=36).contains(&ends[0]), "split at {}", ends[0]);
    }

    /// **A stage weighs only the tail it keeps** (multi-GPU slice E2): the head on the last, the
    /// embedding on the first (and the last of a hybrid), so a large head moves the split toward
    /// the first card.
    #[test]
    fn a_stage_weighs_only_the_tail_it_keeps() {
        let tail = StageTail {
            shared: 0,
            head: 4 * GIB,
            embedding: GIB,
            embedding_on_last: false,
            last_cache_rows: 0,
        };
        assert_eq!(
            (
                tail.bytes(true, false),
                tail.bytes(false, true),
                tail.bytes(false, false)
            ),
            (GIB, 4 * GIB, 0)
        );
        let hybrid = StageTail {
            embedding_on_last: true,
            ..tail
        };
        assert_eq!(hybrid.bytes(false, true), 5 * GIB);
        let device = StageDevice {
            free: 30 * GIB,
            fixed: GIB,
        };
        let (ends, _) = stage_split(
            &uniform(40, GIB / 4),
            &tail,
            (1 << 20, 0),
            &[device, device],
        )
        .expect("a split");
        assert!(ends[0] > 20, "the head's card took {} layers", 40 - ends[0]);
    }

    /// **A balanced split gives no pool a start would serve** (`balanced_stage_split`): a first stage that pays its
    /// embedding beside eight equal layers on two equal cards keeps the pool's split while the pool is the whole reach
    /// (no block to give), and takes fewer layers where the reach is below the pool, its slowest stage lighter and its
    /// pool still the reach's. **Mutation caught:** the floor taken as the reach alone (the pool given past it), or the
    /// costs' extra dropped (no move).
    #[test]
    fn a_balanced_split_keeps_the_pool_up_to_the_reach() {
        let layers: Vec<StageLayer> = (0..8)
            .map(|layer| StageLayer {
                weight_bytes: 1 << 30,
                cached: layer % 4 == 3,
            })
            .collect();
        let tail = StageTail::whole(0);
        let device = StageDevice {
            free: 8 << 30,
            fixed: 0,
        };
        let devices = [device, device];
        let costs = StageCosts {
            recurrent: 10,
            cached: 10,
            per_gib: 0,
            first: 25,
            last: 0,
        };
        let (pool_ends, best) =
            stage_split(&layers, &tail, (PER_BLOCK, 0), &devices).expect("a split");
        assert_eq!(pool_ends, [4, 8]);
        let (ends, pool, before) =
            balanced_stage_split(&layers, &tail, (PER_BLOCK, 0), &devices, &costs, None)
                .expect("a split");
        assert_eq!(
            (ends.as_slice(), pool, before.as_slice()),
            (&[4_u32, 8][..], best, &[4_u32, 8][..])
        );
        let reach = best / 4;
        let (ends, pool, before) = balanced_stage_split(
            &layers,
            &tail,
            (PER_BLOCK, 0),
            &devices,
            &costs,
            Some(reach),
        )
        .expect("a split");
        assert_eq!(before, [4, 8]);
        assert_eq!(ends, [3, 8]);
        assert!(pool >= reach && pool < best, "{pool} {reach} {best}");
        assert!(costs.slowest(&layers, &ends) < costs.slowest(&layers, &before));
        assert_eq!(costs.slowest(&layers, &[3, 8]), Some(55));
        assert_eq!(costs.slowest(&layers, &[4, 8]), Some(65));
        assert_eq!(costs.slowest(&layers, &[2, 9]), None);
        // a layer's weights add to its own figure, a part of a GiB its part
        let weighed = StageCosts {
            per_gib: 8,
            ..costs
        };
        let mut light = layers[..2].to_vec();
        light[1].weight_bytes = 1 << 29;
        assert_eq!(weighed.of_layers(&light), [18, 14]);
    }

    /// **A stage charges each cached layer's two pool arenas a granule of rounding** (2026-11-14, as a
    /// tensor group and a one-card fit do): two cards of twenty cached layers each lose 2 x 20 granules'
    /// worth of blocks. **Mutation caught:** the rounding charged once a stage, or not at all.
    #[test]
    fn a_stage_charges_each_cached_layers_arenas_a_granule() {
        let device = StageDevice {
            free: 30 * GIB,
            fixed: GIB,
        };
        let layers = uniform(40, GIB / 4);
        let tail = StageTail::whole(GIB);
        let per_block = 1 << 20;
        let granule = 2 << 20;
        let (ends, exact) =
            stage_split(&layers, &tail, (per_block, 0), &[device, device]).expect("a split");
        let rounded = stage_pool(
            &layers,
            &tail,
            (per_block, granule),
            &[device, device],
            &ends,
        )
        .expect("a pool");
        // the smaller stage's room, less 2 x its cached layers' granules, over its layers' blocks
        let cached = u64::from(ends[0].min(40 - ends[0]));
        assert_eq!(
            exact - rounded,
            (2 * cached * granule).div_ceil(cached * per_block)
        );
        let tensor = |granule: u64| {
            tensor_pool(&[GIB], 0, 16, (per_block, granule), &[device]).expect("a pool")
        };
        assert_eq!(
            tensor(0) - tensor(granule),
            (32 * granule) / (16 * per_block)
        );
    }

    #[test]
    fn a_model_no_split_fits_is_refused() {
        let device = StageDevice {
            free: 4 * GIB,
            fixed: GIB,
        };
        let refusal = stage_split(
            &uniform(40, GIB),
            &StageTail::whole(GIB),
            (1 << 20, 0),
            &[device, device],
        )
        .expect_err("forty gibibytes of weights on eight");
        assert_eq!(refusal.kind(), io::ErrorKind::OutOfMemory);
    }

    /// **`--devices` of two to thirty-two cards with `--span tensor` is admitted (eight before ABI
    /// 24), and one or thirty-three are refused by name** (whether the engines run the model as such
    /// a group is the backend's answer to `get_tensor_placement`); both engines serve up to the span.
    ///
    /// **Mutation caught:** the ABI's rank bound not read, or the hybrid engine still served at two.
    #[test]
    fn a_tensor_span_of_either_engine_is_served_up_to_the_span() {
        for cards in 2..=32 {
            assert!(admit_tensor_group(cards).is_ok(), "{cards}");
        }
        for cards in [0, 1, 33] {
            let refusal = admit_tensor_group(cards).unwrap_err().to_string();
            assert!(refusal.contains("two to 32 devices"), "{refusal}");
        }
        assert_eq!(served_tensor_degree(0), 32);
        assert_eq!(served_tensor_degree(1), 32);
        assert_eq!(served_tensor_degree(4), 32);
        assert_eq!(served_tensor_degree(5), 2);
        // a class no engine runs is never a group (the manifest codec refuses one before here)
        assert_eq!(served_tensor_degree(7), 1);
    }

    /// **A grid's card is charged the weights its grid place holds** (ADR-0049 S24-8 review M2):
    /// under the diagnostic grid a pair's and a group of four's cards hold every key head of their
    /// key-head group, so the host charges each rank the grid cut's bytes — more than the key-head
    /// split it charged before, which a pair under the diagnostic grid held 178 MB past.
    ///
    /// **Mutation caught:** the host's charge read off whether the attention splits rather than
    /// how (`attention_splits` again).
    #[test]
    fn a_grid_card_is_charged_the_weights_its_place_holds() {
        use tenta_tensor_parallel::residency::{AttentionCut, ShardModel};
        let manifest = qwen38_manifest();
        let shape = qwen38_shape();
        let decoded = tenta_execution_artifact::ExecutionManifest::decode(&manifest).unwrap();
        let facts = shard_facts(&shape, &manifest).unwrap();
        let model = ShardModel::of_manifest(&decoded, &facts).unwrap();
        let forced = AttentionInputs {
            grid_slices: Some(2),
            ..NO_DIAGNOSTICS
        };
        for ranks in [2, 4] {
            let charged = tensor_card_weight_bytes(&manifest, &shape, ranks, forced).unwrap();
            for (rank, bytes) in charged.iter().enumerate() {
                let grid = model
                    .rank_weight_bytes(rank, ranks, AttentionCut::Grid { slices: 2 })
                    .unwrap();
                let split = model
                    .rank_weight_bytes(rank, ranks, AttentionCut::Split)
                    .unwrap();
                assert_eq!(*bytes, grid, "rank {rank} of {ranks}");
                assert!(grid > split, "rank {rank} of {ranks}");
            }
        }
        // without the diagnostic the charge is the key-head split's, as before
        let pair = tensor_card_weight_bytes(&manifest, &shape, 2, NO_DIAGNOSTICS).unwrap();
        assert_eq!(
            pair[0],
            model.rank_weight_bytes(0, 2, AttentionCut::Split).unwrap()
        );
    }

    /// **A grid's fitted pool is a whole number of every seat's slices** (ADR-0049 S24-8 review
    /// M1): rounded down to a multiple of the seats times the busiest card's slices, so the card
    /// cuts it exactly a slice's share and each seat holds the share the host divides; a group
    /// with no grid keeps its pool, and a pool smaller than one block a slice a seat is refused.
    ///
    /// **Mutation caught:** the rounding dropped, taken over the seats or the slices alone, or a
    /// key-head group's pool rounded.
    #[test]
    fn a_grids_fitted_pool_is_whole_slices_of_every_seat() {
        let facts = shard_facts(&qwen38_shape(), &qwen38_manifest()).unwrap();
        assert_eq!(
            tensor_grid_pool(1_003, 3, grid_slices(&facts, 4)).unwrap(),
            1_003
        );
        assert_eq!(
            tensor_grid_pool(1_003, 3, grid_slices(&facts, 5)).unwrap(),
            990
        );
        assert_eq!(
            tensor_grid_pool(1_003, 2, grid_slices(&facts, 6)).unwrap(),
            1_002
        );
        assert_eq!(
            tensor_grid_pool(1_003, 4, grid_slices(&facts, 8)).unwrap(),
            1_000
        );
        for (ranks, seats) in [(5, 3), (6, 2), (7, 1), (8, 4)] {
            let pool = tensor_grid_pool(1_003, seats, grid_slices(&facts, ranks)).unwrap();
            let slices =
                *tenta_tensor_parallel::residency::cache_slices(&facts, ranks, NO_DIAGNOSTICS)
                    .iter()
                    .max()
                    .unwrap();
            let blocks = usize::try_from(pool).unwrap();
            let per_slice = tenta_cache::SlicedTable::slice_pool_blocks(blocks, seats, slices);
            assert_eq!(per_slice * slices, blocks, "{ranks} {seats}");
        }
        let refusal = tensor_grid_pool(9, 2, grid_slices(&facts, 5)).unwrap_err();
        assert_eq!(refusal.kind(), io::ErrorKind::OutOfMemory);
    }

    #[test]
    fn a_declared_split_is_held_to_the_model() {
        assert_eq!(declared_split(&[18], 40, 2).expect("a split"), vec![18, 40]);
        for wrong in [&[0][..], &[40], &[18, 30], &[]] {
            assert!(declared_split(wrong, 40, 2).is_err(), "{wrong:?}");
        }
    }
}
