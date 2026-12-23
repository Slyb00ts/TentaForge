// =============================================================================
// File: plugin/nano.rs
// Description: NemoChonk Nano behind the plugin: what a load of it may ask for, what it holds on its card and in host memory, the upload its chunks land in, and the seat the serving words step.
// Example: load.nano.put(&session, &cards, room, (COMPONENT_WEIGHTS, offset, bytes, &hash))?;
// =============================================================================

//! One seat over [`NanoSpan`], whole on one card (ADR-0016 amendment of 2026-12-23 on Nano over CUDA) or cut by layers over
//! several (ADR-0049 amendment of 2026-12-23 on Nano's span). Its key/value
//! cache is FP8 E4M3 alone and the plan has to require it. The seat's cache and its recurrent state are allocated whole at
//! the seal, inside the workspace's byte budget; nothing of them is mapped later. A seat is not rewound, copied, parked,
//! verified or given images, and every such word is refused by name.
//!
//! The upload authenticates every chunk against the manifest itself, so a chunk is hashed once.

use crate::driver::{CLASS_GRANULE, Card};
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, EngineError, EngineLimits, EngineShape, SpeculativeRun, StepRow,
};
use crate::nano_arena::{NanoSeatPlan, NanoSpan, NanoTargetUpload};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::model_load::{NvidiaArena, NvidiaModelLoad};
use crate::plugin::placement;
use crate::plugin::serving::{StepEngine, WidePass};
use std::ops::Range;
use std::sync::Arc;
use tenta_core_types::ContentHash;
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_Q8_BLOCKS};
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, ModelShapeRepr, PlacementLedgerRepr, PrecisionRoleRepr as Role,
    SamplingParamsRepr, WorkspacePolicyRepr as Policy, precision_role as role,
};
use tenta_execution_artifact::{DFlashEncoding, DFlashShape, ExecutionManifest};
use tenta_pool_runtime::{SeatRecords, WorkingParts};
use tenta_tensor_parallel::nemochonk::{NanoGdpLayout, stage_backing};

/// Positions of a pool block.
const BLOCK: usize = CUDA_POOL_BLOCK_POSITIONS as usize;
/// Planes of the seat's cache on a card, each allocated in whole granules: keys, values and index rows.
const CACHE_PLANES: u64 = 3;

/// The most rows of a prompt that run as one block, what a lone prompt's chunk run fills.
pub const NANO_BLOCK_ROWS: usize = crate::emitter::kernels::nemochonk::block::MOST_TOKENS;

/// Whether a placement word names the model.
pub(crate) fn is_nano(shape: &ModelShapeRepr) -> bool {
    let named = ModelShapeRepr {
        suppressed: ModelShapeRepr::nemochonk_nano().suppressed,
        ..*shape
    };
    named == ModelShapeRepr::nemochonk_nano()
}

/// The refusal of a question or a workspace this engine has no figure for.
fn unanswered(why: &str) -> NvidiaRefusal {
    NvidiaRefusal::NotComputed(format!("NemoChonk Nano: {why}"))
}

fn refused(error: impl std::fmt::Display) -> NvidiaRefusal {
    unanswered(&error.to_string())
}

/// The refusal of a word the engine has no part for.
fn no_road(what: &str) -> EngineError {
    EngineError(format!("NemoChonk Nano has no {what}"))
}

/// The shape the serving model and the reports read: a sparse layer after every four recurrent ones, whose cache holds one
/// key head.
///
/// # Errors
/// A figure past the engine's widths, or a shape that is not the model's.
pub(crate) fn engine_shape(shape: &ModelShapeRepr) -> NvidiaResult<EngineShape> {
    if !is_nano(shape) {
        return Err(unanswered("another shape than the released model's"));
    }
    let narrow = |value: u64| u32::try_from(value).map_err(refused);
    let wide = |value: u64| usize::try_from(value).map_err(refused);
    let attends = tenta_core_types::ModelShape::nemochonk_nano().attention_layers();
    let layers = wide(shape.layers)?;
    Ok(EngineShape {
        layers,
        hidden: narrow(shape.hidden)?,
        q_heads: narrow(shape.query_heads)?,
        kv_heads: narrow(shape.kv_heads)?,
        head_dim: narrow(shape.head_dim)?,
        rotary_dim: wide(shape.rotary_dim)?,
        rope_base: f32::from_bits(shape.rope_base_bits),
        eps: f32::from_bits(shape.epsilon_bits),
        width: narrow(shape.recurrence_state)?,
        key_heads: narrow(shape.recurrence_key_heads)?,
        value_heads: narrow(shape.recurrence_value_heads)?,
        taps: narrow(shape.recurrence_conv_kernel)?,
        interval: layers / attends,
        vocabulary: narrow(shape.vocabulary)?,
        feed_forward: narrow(shape.feed_forward)?,
    })
}

/// Refuses more seats, or a longer or an empty window, than the engine serves.
fn admit_window(seats: u64, positions: u64) -> NvidiaResult<()> {
    if seats != 1 {
        return Err(unanswered(&format!(
            "a workspace of {seats} seats, and this engine has one"
        )));
    }
    let most = tenta_core_types::ModelShape::nemochonk_nano().context as u64;
    if !(1..=most).contains(&positions) {
        return Err(unanswered(&format!(
            "a window of {positions} positions, and this engine serves 1 to {most}"
        )));
    }
    Ok(())
}

/// Every layer of the model.
const LAYERS: Range<usize> = 0..tenta_core_types::ModelShape::nemochonk_nano().layers;

/// The bytes of the seat's cache of `positions` on the card of `layers`, its planes in whole `granule`s.
fn cache_bytes(layers: &Range<usize>, positions: usize, granule: u64) -> NvidiaResult<[u64; 3]> {
    let pair = cache_pair();
    let planes = stage_backing(positions, layers, granule, (&pair, &pair)).map_err(refused)?;
    Ok([planes.keys, planes.values, planes.index])
}

/// The one cache the model has, as a plan asks for it.
fn cache_pair() -> [Role; 2] {
    [role::KV_CACHE_KEY, role::KV_CACHE_VALUE]
        .map(|id| Role::request(id, Role::REQUIRED, PLAN_FP8_E4M3, [0; 4]))
}

/// The recurrent state of the seat on the card of `layers`, in whole granules: a record of the byte budget where there is one.
fn state_bytes(layers: &Range<usize>) -> NvidiaResult<u64> {
    let layouts = NanoGdpLayout::for_ranks(1).map_err(refused)?;
    let [layout] = &layouts[..] else {
        return Err(unanswered("one card with no recurrent state"));
    };
    Ok(layout
        .stage(layers)
        .map_err(refused)?
        .lengths()
        .into_iter()
        .map(|bytes| (bytes as u64).next_multiple_of(CLASS_GRANULE))
        .sum())
}

/// The records of the byte budget a seat takes beside its blocks. It takes no verify lane.
pub(crate) fn seat_records() -> Option<SeatRecords> {
    let state = state_bytes(&LAYERS).ok()?;
    Some(SeatRecords { state, verify: 0 })
}

/// What one block of the seat's cache costs in one sparse layer. The index row counts with the keys.
///
/// # Errors
/// Every pair but FP8 E4M3 keys beside FP8 E4M3 values.
pub(crate) fn kv_block_bytes(key: u32, value: u32) -> NvidiaResult<KvBlockBytesRepr> {
    const FP8: u32 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
    if (key, value) != (FP8, FP8) {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "NemoChonk Nano holds fp8-e4m3 keys beside fp8-e4m3 values and no other pair",
        ));
    }
    let layers = tenta_core_types::ModelShape::nemochonk_nano().attention_layers() as u64;
    let [keys, values, index] = cache_bytes(&LAYERS, BLOCK, 1)?;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: key,
        value_encoding: value,
        block_positions: BLOCK as u64,
        cache_layers: layers,
        key_bytes_per_block: (keys + index) / layers,
        value_bytes_per_block: values / layers,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        // A budget cut to the cache's reach would leave the recurrent state no room.
        most_pool_bytes: 0,
    })
}

/// The bytes of a pool block over every sparse layer.
fn block_bytes() -> NvidiaResult<u64> {
    Ok(cache_bytes(&LAYERS, BLOCK, 1)?.iter().sum())
}

/// What the engine computes of each entry of `plan`.
///
/// The cache pair has to be asked for and required, since no other precision of it exists here and a reader of FP8 keys and
/// values must not get them unasked. A prompt's linear projections read INT8 activations, a scale a block of 32, where the
/// plan asks for it (ADR-0050 amendment of 2026-12-22). The rest of the arithmetic is the model's own. A preferred entry
/// for anything else falls back to it and says so.
///
/// # Errors
/// A cache pair that is not required in FP8 E4M3, or a required entry this engine does not compute.
pub(crate) fn resolve_plan(plan: &[Role]) -> Result<Vec<Role>, String> {
    let asked = |wanted: &Role| {
        plan.iter().any(|entry| {
            entry.role == wanted.role
                && entry.requirement == Role::REQUIRED
                && entry.encoding == wanted.encoding
                && entry.parameters == wanted.parameters
        })
    };
    if !cache_pair().iter().all(asked) {
        return Err(
            "NemoChonk Nano holds its keys and values in FP8 E4M3 alone, and the plan has to require both"
                .to_owned(),
        );
    }
    let rows = crate::plugin::precision::capability_rows();
    plan.iter()
        .map(|entry| {
            let known = rows.iter().any(|row| row.role == entry.role);
            let native = entry.encoding == Role::NATIVE && entry.parameters == [0; 4];
            let computed = match entry.role {
                role::KV_CACHE_KEY | role::KV_CACHE_VALUE => {
                    entry.encoding == PLAN_FP8_E4M3 && entry.parameters == [0; 4]
                }
                role::PROMPT_ACTIVATION => native || codes_a_prompt(entry),
                role::POOL_ACCOUNTING => {
                    crate::plugin::precision::one_budget(std::slice::from_ref(entry))
                }
                // The host's chunk is a word of any length, cut inside the engine.
                role::PROMPT_PASS => entry.encoding == Role::NATIVE,
                // The recurrent state is binary32 already.
                role::RECURRENT_STATE => entry.encoding == 0 && entry.parameters == [0; 4],
                role::VERIFY_LANES => native,
                // The card's page tables of what the process registers beside it are priced in `working_parts`.
                role::HOST_REGISTRATIONS => {
                    crate::plugin::precision::host_registrations(std::slice::from_ref(entry))
                        .is_some()
                }
                // These three have no spelling for none.
                role::KV_HOST_STORE | role::MOVE_POOL | role::KV_DISK_STORE => false,
                _ => known && native,
            };
            if computed {
                return Ok(Role::answer(
                    entry,
                    entry.encoding,
                    entry.parameters,
                    Role::REASON_HONOURED,
                ));
            }
            if entry.requirement == Role::REQUIRED {
                return Err(format!(
                    "the plan requires {} in encoding {} with parameters {:?}, which NemoChonk Nano does not compute on \
                     this backend",
                    role::name(entry.role).unwrap_or("an unknown role"),
                    entry.encoding,
                    entry.parameters
                ));
            }
            let reason = if known {
                Role::REASON_NOT_COMPUTED
            } else {
                Role::REASON_UNKNOWN_ROLE
            };
            Ok(Role::answer(entry, Role::NATIVE, [0; 4], reason))
        })
        .collect()
}

/// Whether an entry is the prompt's INT8 activations, a scale a block of 32.
fn codes_a_prompt(entry: &Role) -> bool {
    entry.role == role::PROMPT_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_Q8_BLOCKS, [0; 4])
}

/// The cache entries of a plan and of its answers, which is what the engine's own planes are cut by.
fn cache_entries(plan: &[Role]) -> Vec<Role> {
    let pair = |entry: &&Role| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE);
    plan.iter().filter(pair).copied().collect()
}

/// The seat that a plan and its answers ask for, over stages that end at `ends` where it is a span.
fn seat_plan(
    capacity: usize,
    (plan, answers): (&[Role], &[Role]),
    ends: Option<&[usize]>,
) -> NanoSeatPlan {
    NanoSeatPlan {
        ends: ends.map(<[usize]>::to_vec),
        capacity,
        verification: false,
        coded_prompt: answers.iter().any(codes_a_prompt),
        requested: cache_entries(plan),
        effective: cache_entries(answers),
    }
}

/// The layers of each stage that ends at one of `ends`, or of the one card.
fn stage_layers(ends: Option<&[usize]>) -> Vec<Range<usize>> {
    let ends = ends.unwrap_or(&[LAYERS.end]);
    let starts = std::iter::once(0).chain(ends.iter().copied());
    starts.zip(ends).map(|(start, &end)| start..end).collect()
}

/// **The limits of a workspace of the model**: one seat whose blocks are its window, what the byte budget holds of it
/// beside the recurrent state, or the positions that the host cut a span by layers to.
///
/// # Errors
/// More than one seat, a window the model does not have, a cache in host memory, a pool cut any other way, or a budget with
/// room for no block.
pub(crate) fn limits(policy: &Policy) -> NvidiaResult<EngineLimits> {
    admit_window(u64::from(policy.seats), policy.selected_context)?;
    if policy.kv_in_host != 0 {
        return Err(unanswered("a key/value cache in host memory"));
    }
    if policy.prefill_chunk_tokens == 0 {
        return Err(unanswered("a prompt chunk of no rows"));
    }
    let window = policy.selected_context.div_ceil(BLOCK as u64);
    let blocks = match policy.pool_kind {
        Policy::POOL_WHOLE => window,
        Policy::POOL_POSITIONS => (policy.pool_value / BLOCK as u64).min(window),
        Policy::POOL_ONE_BUDGET => {
            let beside = state_bytes(&LAYERS)?.saturating_add(CACHE_PLANES * CLASS_GRANULE);
            (policy.pool_value.saturating_sub(beside) / block_bytes()?).min(window)
        }
        other => {
            return Err(unanswered(&format!(
                "a pool of kind {other}, and the seat is cut whole, to positions or under the one byte budget"
            )));
        }
    };
    if blocks == 0 {
        return Err(unanswered(
            "a pool with no room for the recurrent state and one block",
        ));
    }
    Ok(EngineLimits {
        seats: 1,
        pool_blocks: usize::try_from(blocks).map_err(refused)?,
        max_blocks: usize::try_from(window).map_err(refused)?,
        max_rows: usize::try_from(policy.prefill_chunk_tokens).map_err(refused)?,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    })
}

/// What a target and its seat hold: on a card the weights, the cache, the recurrent state and the pass buffers, and in host
/// memory the vectors and the attention's lists. The host's part of a whole span stands with its first stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NanoHolding {
    pub(crate) weights: u64,
    pub(crate) cache: u64,
    pub(crate) state: u64,
    pub(crate) scratch: u64,
    pub(crate) host: u64,
    /// Whether the prompt runs on INT8 activations, which the sealed model's plan names.
    pub(crate) coded_prompt: bool,
}

impl NanoHolding {
    /// The price of `manifest` with the seat of `seat` on the cards of its stages, each of which may take its own of `cards`
    /// bytes, and all of them `host` bytes of host memory. It reads the manifest alone and allocates nothing.
    ///
    /// # Errors
    /// A manifest that is not the model's, or a card or the host short of room.
    fn of(
        manifest: &ExecutionManifest,
        seat: &NanoSeatPlan,
        (cards, host): (&[u64], u64),
    ) -> NvidiaResult<Vec<Self>> {
        let stages = stage_layers(seat.ends.as_deref());
        let (held, host) = seat
            .required_bytes(manifest, cards, host)
            .map_err(|error| unanswered(&error.0))?;
        let weights = seat
            .weight_bytes(manifest, cards)
            .map_err(|error| unanswered(&error.0))?;
        if [stages.len(), weights.len()] != [held.len(); 2] {
            return Err(unanswered("a price of other cards than the stages'"));
        }
        let mut answers = Vec::with_capacity(stages.len());
        for (stage, ((layers, held), weights)) in stages.iter().zip(held).zip(weights).enumerate() {
            let weights = weights.next_multiple_of(CLASS_GRANULE);
            let cache = cache_bytes(layers, seat.capacity, CLASS_GRANULE)?
                .iter()
                .sum();
            let state = state_bytes(layers)?;
            let scratch = held
                .checked_sub(weights)
                .and_then(|left| left.checked_sub(cache))
                .and_then(|left| left.checked_sub(state))
                .ok_or_else(|| unanswered("a price below its own parts"))?;
            answers.push(Self {
                weights,
                cache,
                state,
                scratch,
                host: if stage == 0 { host } else { 0 },
                coded_prompt: seat.coded_prompt,
            });
        }
        Ok(answers)
    }

    /// Every byte on the card.
    fn on_card(&self) -> u64 {
        self.weights + self.cache + self.state + self.scratch
    }
}

/// **What the model opens beside its cache** for one seat of `positions`, by part. Under the byte budget the recurrent state
/// is the budget's record; under a pool cut whole it is a part here.
///
/// # Errors
/// A question without the manifest, which alone prices the model, or as [`limits`] and [`NanoHolding::of`].
pub(crate) fn working_parts(query: &placement::NvidiaCardQuery) -> NvidiaResult<WorkingParts> {
    admit_window(query.seats, query.positions)?;
    let beside = query.beside.as_ref().ok_or_else(|| {
        unanswered("its working set is priced from its manifest, and none was handed over")
    })?;
    let answers = resolve_plan(&beside.plan).map_err(NvidiaRefusal::NotComputed)?;
    let capacity = usize::try_from(query.positions)
        .map_err(refused)?
        .next_multiple_of(BLOCK);
    let seat = seat_plan(capacity, (&beside.plan, &answers), None);
    let held = NanoHolding::of(&beside.manifest, &seat, (&[u64::MAX], u64::MAX))?;
    let [held] = held[..] else {
        return Err(unanswered("a price of no card"));
    };
    let state = match query.mode {
        tenta_cache::one_budget::PoolMode::OneBudget => Vec::new(),
        tenta_cache::one_budget::PoolMode::Seats => vec![held.state],
    };
    Ok(WorkingParts {
        device_weights: one_cards_weights(held.weights, query.card_total),
        code: code_bytes(query),
        pass_scratch: vec![held.scratch],
        unattributed: state,
        host_held: held.host,
        tables: tables(&seat, &beside.plan, query),
        ..WorkingParts::default()
    })
}

/// The weights that a card of `total` bytes is said to hold of the whole model. A host takes a figure past the card for a
/// broken answer, so a model that only a span holds is left at the manifest's own figure, which zero stands for.
fn one_cards_weights(weights: u64, total: Option<u64>) -> u64 {
    if total.is_some_and(|total| weights > total) {
        0
    } else {
        weights
    }
}

/// What the driver keeps on a card beside every allocation.
fn code_bytes(query: &placement::NvidiaCardQuery) -> Vec<u64> {
    let bytes = crate::plugin::runtime_overhead::runtime_overhead_bytes(query.compute_capability);
    Some(bytes).filter(|bytes| *bytes > 0).into_iter().collect()
}

/// A card's page tables of the host memory that a stage of the seat registers.
fn tables(seat: &NanoSeatPlan, plan: &[Role], query: &placement::NvidiaCardQuery) -> Vec<u64> {
    let registered = vec![seat.registered_bytes()];
    placement::registration_tables(registered, Some(plan), query.compute_capability)
        .into_iter()
        .collect()
}

/// The weights that the host charges to the stage of `layers`: its layers' tensors, the embedding with the first and the
/// head with the last, and every other tensor of the weights with each.
fn charged_weights(manifest: &ExecutionManifest, layers: &Range<usize>) -> u64 {
    let charged = |name: &str| match name {
        "token_embd.weight" => layers.start == LAYERS.start,
        "output.weight" => layers.end == LAYERS.end,
        _ => name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(layer, _)| layer.parse().ok())
            .is_none_or(|layer| layers.contains(&layer)),
    };
    let weights = |t: &&tenta_execution_artifact::ManifestTensorDescriptor| {
        t.span == tenta_execution_artifact::COMPONENT_WEIGHTS && charged(&t.name)
    };
    manifest
        .tensors
        .iter()
        .filter(weights)
        .map(|t| t.length)
        .sum()
}

/// **What each stage of a span by layers opens beside its cache**, whose stages end at `ends`. A stage's weights are the
/// host's figure. What its arena holds past them (the constants, the metadata, the rounding) and its recurrent state stand
/// in no named part.
///
/// # Errors
/// As [`working_parts`], or stages that do not cover the model.
pub(crate) fn stage_working_parts(
    query: &placement::NvidiaCardQuery,
    ends: &[usize],
) -> NvidiaResult<Vec<WorkingParts>> {
    admit_window(query.seats, query.positions)?;
    let beside = query.beside.as_ref().ok_or_else(|| {
        unanswered("its working set is priced from its manifest, and none was handed over")
    })?;
    let answers = resolve_plan(&beside.plan).map_err(NvidiaRefusal::NotComputed)?;
    let capacity = usize::try_from(query.positions)
        .map_err(refused)?
        .next_multiple_of(BLOCK);
    let seat = seat_plan(capacity, (&beside.plan, &answers), Some(ends));
    let cards = vec![u64::MAX; ends.len()];
    let held = NanoHolding::of(&beside.manifest, &seat, (&cards, u64::MAX))?;
    let stages = stage_layers(Some(ends));
    Ok(held
        .iter()
        .zip(&stages)
        .map(|(held, layers)| {
            let inbox = if layers.start == 0 {
                0
            } else {
                seat.inbox_bytes()
            };
            let charged = charged_weights(&beside.manifest, layers);
            WorkingParts {
                code: code_bytes(query),
                pass_scratch: vec![held.scratch - inbox],
                exchange: Some(inbox).filter(|bytes| *bytes > 0).into_iter().collect(),
                unattributed: vec![held.state, held.weights.saturating_sub(charged)],
                host_held: held.host,
                tables: tables(&seat, &beside.plan, query),
                ..WorkingParts::default()
            }
        })
        .collect())
}

/// The ledger of a sealed model against what its card says.
///
/// # Errors
/// A figure past 64 bits.
pub(crate) fn ledger(
    held: &NanoHolding,
    (before, now): (u64, u64),
) -> NvidiaResult<PlacementLedgerRepr> {
    crate::plugin::seats::ledger_of(
        (held.cache, 1),
        held.state + held.scratch,
        held.weights,
        before,
        now,
    )
}

/// What a load may still take: of its card, and of the host. On a card that shares the host's memory they are one figure.
struct Room {
    card: u64,
    host: u64,
    shared: bool,
}

impl Room {
    /// Read now.
    fn of(card: &Card) -> NvidiaResult<Self> {
        let report = placement::report(&crate::plugin::card::CardFacts::of_card(card))?;
        let left = report.device_free.saturating_sub(report.driver_headroom);
        let shared = card.info().integrated;
        let host = if shared {
            left
        } else {
            crate::driver::host_available_memory()
                .ok_or_else(|| unanswered("the host's available memory could not be read"))?
                .saturating_sub(HOST_RESERVE_BYTES)
        };
        Ok(Self {
            card: left,
            host,
            shared,
        })
    }

    /// Refuses what does not fit, by figure.
    fn hold(&self, held: &NanoHolding) -> NvidiaResult<()> {
        let asked = held.on_card() + if self.shared { held.host } else { 0 };
        if asked > self.card {
            return Err(NvidiaRefusal::LoadPeakShort {
                arena: 0,
                beside: asked,
                staging: 0,
                room: self.card,
            });
        }
        Ok(())
    }
}

/// Host memory a load leaves to the rest of the machine.
const HOST_RESERVE_BYTES: u64 = 2 << 30;

/// The chunk of a component, as the load's word carries it.
pub(crate) type ComponentChunk<'a> = (u32, u64, &'a [u8], &'a ContentHash);

/// **A load of the model between its plan and its seal.** Its memory is taken at the first chunk past the metadata.
#[derive(Default)]
pub(crate) struct CudaNanoLoad {
    /// The plan and its answers.
    plan: Option<(Vec<Role>, Vec<Role>)>,
    /// The cards of a span by layers, each with the layer that its stage ends at.
    span: Option<Vec<(Arc<Card>, usize)>>,
    upload: Option<(Box<NanoTargetUpload>, Vec<NanoHolding>)>,
}

impl CudaNanoLoad {
    /// Keeps a plan [`resolve_plan`] answered.
    pub(crate) fn plan(&mut self, plan: &[Role], answers: &[Role]) {
        self.plan = Some((plan.to_vec(), answers.to_vec()));
    }

    /// Whether the load runs as a span.
    pub(crate) const fn spans(&self) -> bool {
        self.span.is_some()
    }

    /// Cuts the load by layers over the stages' cards, before its first chunk.
    ///
    /// # Errors
    /// Stages that do not cover the model, or one without a recurrent and a sparse layer.
    pub(crate) fn spread(&mut self, stages: &[(Arc<Card>, u32)]) -> NvidiaResult<()> {
        let ends: Vec<_> = stages.iter().map(|(_, end)| *end as usize).collect();
        if ends.last() != Some(&LAYERS.end) || !ends.is_sorted() {
            return Err(unanswered("the stages of a span do not cover its layers"));
        }
        for layers in stage_layers(Some(&ends)) {
            state_bytes(&layers)?;
            cache_bytes(&layers, BLOCK, 1)?;
        }
        let cards = stages.iter().map(|(card, _)| Arc::clone(card));
        self.span = Some(cards.zip(ends).collect());
        Ok(())
    }

    /// Takes one chunk past the metadata: checked against the manifest, then placed. The first one prices the target and its
    /// seat in what the card and the host have now, and takes their memory.
    ///
    /// # Errors
    /// No plan, no room, metadata that is not the manifest's, or bytes that are not the file's. The load is over after any.
    pub(crate) fn put<A: NvidiaArena>(
        &mut self,
        session: &NvidiaModelLoad<A>,
        card: &Arc<Card>,
        limits: &EngineLimits,
        (component, offset, bytes, hash): ComponentChunk<'_>,
    ) -> NvidiaResult<()> {
        if self.upload.is_none() {
            self.upload = Some(self.open(session, card, limits)?);
        }
        let (upload, _) = self
            .upload
            .as_mut()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        upload
            .put(component, offset, bytes, hash)
            .map_err(|error| NvidiaRefusal::ModelManifest(error.0))
    }

    fn open<A: NvidiaArena>(
        &self,
        session: &NvidiaModelLoad<A>,
        card: &Arc<Card>,
        limits: &EngineLimits,
    ) -> NvidiaResult<(Box<NanoTargetUpload>, Vec<NanoHolding>)> {
        let (plan, answers) = self.plan.as_ref().ok_or_else(|| {
            unanswered("a load without the plan that requires its FP8 E4M3 cache")
        })?;
        let capacity = limits.pool_blocks * BLOCK;
        let manifest = session.manifest();
        let (cards, ends): (Vec<_>, Option<Vec<_>>) = match &self.span {
            Some(stages) => {
                let (cards, ends) = stages.iter().cloned().unzip();
                (cards, Some(ends))
            }
            None => (vec![Arc::clone(card)], None),
        };
        let rooms = cards
            .iter()
            .map(|card| Room::of(card))
            .collect::<NvidiaResult<Vec<_>>>()?;
        let free: Vec<_> = rooms.iter().map(|room| room.card).collect();
        let host = rooms.iter().map(|room| room.host).min();
        let host = host.ok_or_else(|| unanswered("a load on no card"))?;
        let seat = seat_plan(capacity, (plan, answers), ends.as_deref());
        let held = NanoHolding::of(manifest, &seat, (&free, host))?;
        for (stage, (held, room)) in held.iter().zip(&rooms).enumerate() {
            eprintln!(
                "tenta-backend-nvidia nano stage={stage} weights={} cache={} state={} scratch={} host={} room={}",
                held.weights, held.cache, held.state, held.scratch, held.host, room.card
            );
            room.hold(held)?;
        }
        let address = manifest.content_address().map_err(refused)?;
        let upload = session.with_metadata(|context, metadata| {
            NanoTargetUpload::open(context, &address, metadata, &cards, &free, host, seat)
                .map_err(|error| NvidiaRefusal::ModelManifest(error.0))
        })?;
        Ok((Box::new(upload), held))
    }

    /// Binds the engine once every chunk arrived. `suppressed` are the tokens no pick of it answers.
    ///
    /// # Errors
    /// A load that wrote no weights, missing chunks, or a card's refusal.
    pub(crate) fn finish(
        self,
        manifest: &ExecutionManifest,
        limits: &EngineLimits,
        suppressed: &[u32],
    ) -> NvidiaResult<CudaNanoEngine> {
        let (upload, held) = self
            .upload
            .ok_or_else(|| NvidiaRefusal::ModelManifest("the load wrote no weights".to_owned()))?;
        let mut seat = upload
            .finish(manifest)
            .map_err(|error| NvidiaRefusal::ModelManifest(error.0))?;
        seat.suppress(suppressed)
            .map_err(|error| NvidiaRefusal::ModelManifest(error.0))?;
        Ok(CudaNanoEngine {
            seat,
            held,
            blocks: limits.pool_blocks,
            block_bytes: block_bytes()?,
            last: None,
        })
    }
}

/// **The seat behind the serving words.** The seat pool counts its blocks, and the engine holds them whole.
pub(crate) struct CudaNanoEngine {
    seat: NanoSpan,
    /// What each stage holds, one on a card alone.
    held: Vec<NanoHolding>,
    blocks: usize,
    block_bytes: u64,
    /// The index of the last step's last row, where its scores were asked for. The seat holds them on its last card.
    last: Option<usize>,
}

impl CudaNanoEngine {
    /// An engine that stands on no card and holds nothing, for what the serving words ask before a step.
    #[cfg(test)]
    pub(crate) fn on_no_card() -> Self {
        Self {
            seat: NanoSpan::of_no_stage(NANO_BLOCK_ROWS),
            held: Vec::new(),
            blocks: 0,
            block_bytes: 0,
            last: None,
        }
    }

    pub(crate) fn held(&self) -> &[NanoHolding] {
        &self.held
    }

    /// The recurrent state over every stage.
    fn state(&self) -> u64 {
        self.held.iter().map(|held| held.state).sum()
    }

    /// The ledger of a stage against what its card says, and `None` past the last.
    ///
    /// # Errors
    /// A card that reports no memory, or a figure past 64 bits.
    pub(crate) fn stage_ledger(&self, stage: usize) -> NvidiaResult<Option<PlacementLedgerRepr>> {
        let (Some(held), Some(card)) = (self.held.get(stage), self.seat.card(stage)) else {
            return Ok(None);
        };
        let report = placement::report(&crate::plugin::card::CardFacts::of_card(card))?;
        ledger(held, (report.device_total, report.device_free)).map(Some)
    }

    /// Runs consecutive rows of the seat from where it stands, or from zero over whatever it holds. The rows of a prompt
    /// take its arithmetic whatever their number, and a row of a step the decode's.
    fn run(&mut self, rows: &[&StepRow], scores: bool, prompt: bool) -> Result<(), EngineError> {
        let first = rows.first().ok_or("a step of no rows")?;
        let consecutive = rows
            .iter()
            .zip(first.position..)
            .all(|(row, position)| (row.slot, row.position) == (0, position));
        if !consecutive {
            return Err("the rows of a step are not one run of the one seat".into());
        }
        let stands = self.seat.position();
        match first.position as usize {
            0 if stands != 0 => self.seat.reset()?,
            at if at != stands => {
                return Err(EngineError(format!(
                    "a run from position {at} on a seat that stands at {stands}: its recurrence goes on where it stands or \
                     starts again at zero"
                )));
            }
            _ => {}
        }
        self.last = None;
        if let ([row], false) = (rows, prompt) {
            self.seat.step(row.token as usize, scores)?;
        } else {
            let tokens: Vec<u32> = rows.iter().map(|row| row.token).collect();
            self.seat.prompt_block(&tokens, scores)?;
        }
        self.last = scores.then_some(rows.len() - 1);
        Ok(())
    }

    fn the_seat(slot: usize) -> Result<(), EngineError> {
        if slot == 0 {
            return Ok(());
        }
        Err(EngineError(format!("seat {slot}, and this engine has one")))
    }
}

impl StepEngine for CudaNanoEngine {
    /// The cache is one whole region of the one seat: its rows name nothing the engine reads.
    fn set_table_row(&mut self, slot: usize, _row: &[u32]) -> Result<(), EngineError> {
        Self::the_seat(slot)
    }

    /// The next run from zero clears the state.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        Self::the_seat(slot)
    }

    fn step(&mut self, rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), true, rows.len() > 1)
    }

    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        _per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), !headless, true)
    }

    fn step_headless(&mut self, rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), false, true)
    }

    /// The rows of a block where they pass the host's chunk. A row's bits do not depend on the block it runs in, so the
    /// pieces of a run need no cut of their own.
    fn wide_pass_rows(&self) -> Option<usize> {
        let rows = self.seat.block_rows();
        (rows > placement::NVIDIA_LONGEST_PROMPT_PASS as usize).then_some(rows)
    }

    /// The block's scratch is the seat's from the load on.
    fn runs_wide_runs(&self) -> bool {
        true
    }

    fn step_wide(
        &mut self,
        rows: &[StepRow],
        _pieces: &[usize],
        headless: bool,
    ) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), !headless, true)
    }

    /// The rows of every pass as one run, which the seat cuts itself: a span overlaps its passes across the cards.
    fn step_wide_run(&mut self, passes: &[WidePass<'_>]) -> Result<(), EngineError> {
        let Some((last, before)) = passes.split_last() else {
            return Ok(());
        };
        if before.iter().any(|pass| !pass.headless) {
            return Err("a run whose scores are asked for before its end".into());
        }
        let rows: Vec<_> = passes.iter().flat_map(|pass| pass.rows).collect();
        self.run(&rows, !last.headless, true)?;
        self.last = (!last.headless).then(|| last.rows.len() - 1);
        Ok(())
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        if self.last != Some(row) {
            return Err(no_road("logits of a row that is not a step's last"));
        }
        self.seat.scores()
    }

    /// A step of one row, which is every decode step of the one seat.
    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        if (rows, self.last) != (1, Some(0)) {
            return Ok(None);
        }
        Ok(Some(vec![self.seat.greedy()?]))
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        let &[(row, params)] = picks else {
            return Ok(None);
        };
        if self.last != Some(row as usize) {
            return Ok(None);
        }
        Ok(Some(vec![self.seat.sampled(params)?]))
    }

    fn kv_e4m3(&self) -> bool {
        true
    }

    fn pool_block_bytes(&self) -> Option<u64> {
        Some(self.block_bytes)
    }

    fn pool_mapped_blocks(&self) -> usize {
        self.blocks
    }

    /// The cache's planes in the whole granules that the seal took.
    fn pool_mapped_bytes(&self, _block_bytes: u64) -> u64 {
        self.held.iter().map(|held| held.cache).sum()
    }

    /// Of a span, the placement of each stage names what its own card has free.
    fn card_free_now(&self) -> Option<u64> {
        let card = self.seat.card(0).filter(|_| self.held.len() == 1)?;
        card.reported_free().ok()
    }

    /// The state the seat folds its positions into: a seat that has one is never rewound.
    fn snapshot_page_bytes(&self) -> u64 {
        self.state()
    }

    fn snapshot_slot(&self, _slot: usize) -> Result<Vec<u8>, EngineError> {
        Err(no_road("snapshot"))
    }

    fn snapshot_slot_window(
        &self,
        _slot: usize,
        _offset: usize,
        _window: &mut [u8],
    ) -> Result<(), EngineError> {
        Err(no_road("snapshot"))
    }

    fn restore_slot(&self, _slot: usize, _page: &[u8]) -> Result<(), EngineError> {
        Err(no_road("snapshot"))
    }

    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn state_page_bytes(&self) -> u64 {
        self.state()
    }

    fn one_budget_state_mapped(&self) -> u64 {
        self.state()
    }

    /// The cache's planes end inside a granule each.
    fn one_budget_fixed_slack(&self) -> u64 {
        CACHE_PLANES * CLASS_GRANULE
    }

    fn seat_record_bytes(&self, _slot: usize) -> u64 {
        self.state()
    }

    fn kv_image_bytes(&self, _blocks: usize) -> u64 {
        0
    }

    fn export_blocks(
        &self,
        _blocks: &[u32],
        _start: usize,
        _window: &mut [u8],
    ) -> Result<(), EngineError> {
        Err(no_road("key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(no_road("key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(no_road("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(no_road("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(no_road("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: DFlashEncoding,
        _image: &[u8],
    ) -> Result<(), EngineError> {
        Err(no_road("DFlash drafter"))
    }

    fn detach_dflash(&mut self) {}

    fn dflash_can_draft(&self, _slot: usize, _positions: usize) -> bool {
        false
    }

    fn dflash_block(&self) -> usize {
        0
    }

    fn dflash_start_at(&mut self, _slot: usize, _position: usize) {}

    fn dflash_draft(
        &mut self,
        _seat: u32,
        _anchor: u32,
        _want: usize,
        _held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        Err(no_road("DFlash drafter"))
    }
}

#[cfg(test)]
mod tests;
