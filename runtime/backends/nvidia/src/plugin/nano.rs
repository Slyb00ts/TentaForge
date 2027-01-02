// =============================================================================
// File: plugin/nano.rs
// Description: NemoChonk Nano behind the plugin: what a load of it may ask for, what it holds on its card and in host memory, the upload its chunks land in, and the seats the serving words step.
// Example: load.nano.put(&session, &cards, room, (COMPONENT_WEIGHTS, offset, bytes, &hash))?;
// =============================================================================

//! The seats of [`crate::nano_arena::NanoSpan`], whole on one card (ADR-0016 amendment of 2026-12-23 on Nano over CUDA) or cut by layers over
//! several (ADR-0049 amendment of 2026-12-23 on Nano's span). The key/value cache is FP8 E4M3 alone and the plan has to
//! require it. A seat is not rewound, and every such word is refused by name. A seat that the pool has no blocks for waits in
//! host memory, on one card, a span and a tensor group alike ([`SeatCopies`]).
//!
//! **Snapshots.** A seat's recurrent state is a page that is copied out behind its prompt and into another seat, which goes
//! on from there on the same cache blocks. The copies run on the cards' own threads ([`crate::nano_arena::PageCopy`]).
//!
//! **Pictures.** A row of a picture is read where its tower left it, in the memory of the first layer's card ([`PlacedRow`]),
//! and stands at the next position like a row of text. So a prompt with pictures runs in the blocks of any prompt, and no
//! step behind it asks what its seat has seen.
//!
//! **Memory.** On one card under the byte budget the cache and the records of recurrent state take memory as the seats grow:
//! the shared pool manager maps the cache's extents ([`PoolEngine`]) and a seat takes its record when it is acquired. A pool
//! cut any other way, a span's among them, is whole from the seal on. The records that prompts which may stop walk are part of
//! the working set on every road, so no such prompt can lack one.
//!
//! The upload authenticates every chunk against the manifest itself, so a chunk is hashed once.

use crate::driver::{
    CLASS_GRANULE, Card, DeviceBuffer, GrowableBuffer, PinnedBuffer, PinnedPageMaker, Stream,
    StreamKind,
};
use crate::emitter::kernels::elementwise::CHAIN_SOURCE_NONE;
use crate::engine::copy_queue::CopyRefused;
use crate::engine::pages::PageTake;
use crate::engine::pool_device::{
    FollowingCard, NvidiaPoolDevice, NvidiaResolve, PoolEngine, StoreSpots, pool_extents_for,
};
use crate::engine::transfer::{CardLender, TransferJobs};
use crate::engine::transfer_ranks::CardLenders;
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, CardStepFlight, ChainPlan, EngineError, EngineLimits, EngineShape,
    MixedRun, NO_STATE_PAGE, NO_STATE_PAGE_ROOM, POOL_FULL, PromptReturn, SpeculativeRun, StepRow,
};
use crate::kernel::Target;
use crate::nano_arena::{
    NanoCodeReach, NanoCopies, NanoSeatPlan, NanoTargetUpload, ROUND_ROWS, RowToken, SeatRows,
    SpanRow, SpanRun, SpanToken, turns_downs,
};
use crate::nano_cards::NanoCards;
use crate::nano_group::{GroupLoad, NanoGroup};
use crate::nano_seats::{self, HELD_COPIES, NanoSeatPlaces, granules};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::image_runs::PlacedRow;
use crate::plugin::model_load::{NvidiaArena, NvidiaModelLoad};
use crate::plugin::placement;
use crate::plugin::serving::park::SeatCopies;
use crate::plugin::serving::{
    ServedPoolDevice, SnapshotCopy, SnapshotGrid, StepEngine, WidePass, engine_failed,
};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;
use tenta_cache::capacity::UNMAPPED;
use tenta_cache::device_ledger::Account;
use tenta_cache::one_budget::PoolMode;
use tenta_core_types::ContentHash;
use tenta_core_types::encoding_code::{PLAN_BF16, PLAN_FP8_E4M3, PLAN_INT16, PLAN_Q8_BLOCKS};
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, ModelShapeRepr, PlacementLedgerRepr, PrecisionRoleRepr as Role,
    SamplingParamsRepr, WorkspacePolicyRepr as Policy, precision_role as role,
};
use tenta_execution_artifact::{DFlashEncoding, DFlashShape, ExecutionManifest, NanoMtpHead};
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::{InFlight, SeatRecords, WorkingParts};
use tenta_schedule::nemochonk::{SNAPSHOT_GRID as KEPT_GRID, kept_snapshot};

mod drafting;
mod group;

use drafting::{NanoDrafting, drafts_on};
use group::group_places;
pub(crate) use group::{group_pool_blocks, resolve_group_plan, tensor_placement};

/// Positions of a pool block.
const BLOCK: usize = CUDA_POOL_BLOCK_POSITIONS as usize;

/// Where a seat may be published, with its state there, for blocks of `block` positions: at the end of every other block of
/// sixteen, and of every one of a group's wider blocks, which is behind the last whole question of a chat with few rows left
/// to run. No row's bits depend on the block it runs in, so a prompt may be cut there, and a run may start at any position
/// (`nano_span`'s test `a_prompt_leaves_the_same_bits_wherever_it_is_cut`).
const fn snapshot_grid(block: usize) -> SnapshotGrid {
    let block = block as u64;
    SnapshotGrid {
        positions: if block > KEPT_GRID { block } else { KEPT_GRID },
        cuts_exact: true,
    }
}
const _: () = assert!(2 * BLOCK as u64 == KEPT_GRID);

/// The most rows of a prompt that run as one block, what a lone prompt's chunk run fills.
pub const NANO_BLOCK_ROWS: usize = crate::emitter::kernels::nemochonk::block::MOST_TOKENS;

/// The most rows of a seat's verify on a card of `target`: its token and what the model's prediction head drafts. One GB10
/// (sm_121a) takes copies of the seat's own text that are longer than any draft of the head: sixteen rows cost its lone
/// client 1.5 times a verify of six (`evidence/TF-P02-142/nvidia-nano-longer-copies-20261228.md`).
#[must_use]
pub const fn nano_verify_rows(target: Option<(u32, u32)>) -> usize {
    match target {
        Some((12, 1)) => 16,
        _ => 1 + drafts_on(target),
    }
}

/// **The words a lone prompt's run may be offered on one card, widest first** (`prompt-pass` `parameters[2]`): the rows that
/// read a layer's experts together before the hold may stop the run. A block picks nearly every expert, so each block alone
/// reads nearly all of the banks again. A wider word costs scratch, and the host offers the widest that leaves the pool a
/// whole served window; a plan that names none runs its blocks one by one.
pub const NANO_RUN_WORDS: [usize; 3] = [
    8 * NANO_BLOCK_ROWS,
    4 * NANO_BLOCK_ROWS,
    2 * NANO_BLOCK_ROWS,
];

/// The blocks of a run of the word that the answers to a plan offer, one where they offer none.
fn offered_slices(answers: &[Role]) -> usize {
    let pass = answers.iter().find(|entry| entry.role == role::PROMPT_PASS);
    let offered = pass.map_or(0, |entry| entry.parameters[2]);
    let word = NANO_RUN_WORDS.iter().find(|word| **word as u64 == offered);
    word.map_or(1, |word| word / NANO_BLOCK_ROWS)
}

/// **The seats and the rows of a packed prompt call** over `stages` cards. A call that may stop walks a copy of each seat's
/// record, so as many copies are kept. The host sends the next call once every stage is through with this one, so a stage
/// has work only while the call has a pass for it. With 32 clients on three RTX 3090s the last one had its first token
/// after 11.5 s with calls of 4,096 rows, 8.0 with 8,192 and 6.7 with 16,384
/// (`evidence/TF-P02-142/nvidia-span-seats-20261224.md`).
#[must_use]
pub const fn nano_prompt_call(stages: usize) -> (usize, usize) {
    if stages > 1 {
        (16, 8 * NANO_BLOCK_ROWS)
    } else {
        (4, NANO_BLOCK_ROWS)
    }
}

/// The copies of a seat's record on the cards of so many `stages`: a chunk of a call that may stop walks one, and the state
/// that a prompt keeps on its way stands in another. One card has both for a wide pass too, which stands while such a call
/// runs. Over several cards a call has seldom as many chunks beside decode rows.
const fn record_copies(stages: usize) -> usize {
    let (chunks, _) = nano_prompt_call(stages);
    if stages > 1 {
        chunks
    } else {
        2 * chunks + HELD_COPIES
    }
}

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
    EngineError(format!("{} {what}", crate::nano_cards::NANO_ROAD_REFUSED))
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

/// Refuses more seats than a decode round has rows, or a longer or an empty window than the model's.
fn admit_window(seats: u64, positions: u64) -> NvidiaResult<()> {
    if !(1..=ROUND_ROWS as u64).contains(&seats) {
        return Err(unanswered(&format!(
            "a workspace of {seats} seats, and this engine steps 1 to {ROUND_ROWS} at once"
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

/// The one cache the model has, as a plan asks for it.
fn cache_pair() -> [Role; 2] {
    [role::KV_CACHE_KEY, role::KV_CACHE_VALUE]
        .map(|id| Role::request(id, Role::REQUIRED, PLAN_FP8_E4M3, [0; 4]))
}

/// The recurrent state of a seat on the card of `layers`: a record of the byte budget where there is one.
fn state_bytes(layers: &Range<usize>) -> NvidiaResult<u64> {
    let bytes = nano_seats::record_bytes(layers).map_err(|error| unanswered(&error.0))?;
    Ok(bytes as u64)
}

/// What the maps of a pool that grows may hold past its blocks and records: a granule each for the cache and the records.
const FIXED_SLACK: u64 = 2 * CLASS_GRANULE;

/// The bytes of a pool block over the sparse layers among `layers`.
fn block_bytes(layers: &Range<usize>) -> u64 {
    nano_seats::block_bytes(layers) as u64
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
    // The keys of 256 bytes a position lie beside the values of as many and the index rows of half.
    let block = block_bytes(&LAYERS);
    let values = block / 5 * 2;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding: key,
        value_encoding: value,
        block_positions: BLOCK as u64,
        cache_layers: layers,
        key_bytes_per_block: (block - values) / layers,
        value_bytes_per_block: values / layers,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        // The blocks the block table names. A span by layers is cut there; a budget, which holds the recurrent states too, is not.
        most_pool_bytes: crate::plugin::models::addressable_pool_blocks(0).saturating_mul(block),
    })
}

/// What the engine computes of each entry of `plan`.
///
/// The cache pair has to be asked for and required, since no other precision of it exists here and a reader of FP8 keys and
/// values must not get them unasked. A prompt's linear projections read INT8 activations, a scale a block of 32, where the
/// plan asks for it (ADR-0050 amendment of 2026-12-22). A decode row's read 16-bit ones where the plan requires them, and
/// where it prefers them on a target of [`CODED_TURNS`]. The rest of the arithmetic is the model's own. A preferred entry
/// for anything else falls back to it and says so.
///
/// # Errors
/// A cache pair that is not required in FP8 E4M3, or a required entry this engine does not compute.
pub(crate) fn resolve_plan(plan: &[Role], target: Option<(u32, u32)>) -> Result<Vec<Role>, String> {
    resolve_entries(plan, target, false)
}

/// The host prices each device before it asks the tensor group for its split. A discrete
/// card must include the page tables of the group's move pool in that first quote.
/// Only [`CudaNanoLoad::resolve`] admits the plan against the actual placement.
///
/// # Errors
/// As [`resolve_plan`], except that a discrete card can price a valid move pool.
pub(crate) fn resolve_working_set(
    plan: &[Role],
    target: Option<(u32, u32)>,
    integrated: bool,
) -> Result<Vec<Role>, String> {
    resolve_entries(plan, target, !integrated)
}

/// [`resolve_plan`], where the cached prefixes `move` to host memory and back or stay on the cards.
fn resolve_entries(
    plan: &[Role],
    target: Option<(u32, u32)>,
    moves: bool,
) -> Result<Vec<Role>, String> {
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
                role::DECODE_ACTIVATION => {
                    let asked = entry.requirement == Role::REQUIRED;
                    let gains = target.is_some_and(|target| CODED_TURNS.contains(&target));
                    native || codes_a_turn(entry) && (asked || gains)
                }
                role::POOL_ACCOUNTING => {
                    crate::plugin::precision::one_budget(std::slice::from_ref(entry))
                }
                // The host's chunk is a word of any length, cut inside the engine. A lone prompt's run is one of the listed.
                role::PROMPT_PASS => {
                    let offered = entry.parameters[2];
                    entry.encoding == Role::NATIVE
                        && (offered == 0 || NANO_RUN_WORDS.iter().any(|word| *word as u64 == offered))
                }
                // The recurrent state is binary32 already.
                role::RECURRENT_STATE => entry.encoding == 0 && entry.parameters == [0; 4],
                // the seats share one room for the rows that wait, whatever their number
                role::VERIFY_LANES => {
                    entry.encoding == Role::NATIVE && entry.parameters[1..] == [0; 3]
                }
                role::WEIGHT_COPY => copies_spans(entry) && plan.iter().any(codes_a_prompt),
                // The card's page tables of what the process registers beside it are priced in `working_parts`.
                role::HOST_REGISTRATIONS => {
                    crate::plugin::precision::host_registrations(std::slice::from_ref(entry))
                        .is_some()
                }
                // the host's memory for the prefixes on their way, whose page tables are priced with the others'
                role::MOVE_POOL => {
                    moves
                        && crate::plugin::precision::move_pool(std::slice::from_ref(entry))
                            .is_some()
                }
                // These two have no spelling for none.
                role::KV_HOST_STORE | role::KV_DISK_STORE => false,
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
                if rounds_a_prompt(entry) {
                    return Err(NO_ROUNDED_PROMPT.to_owned());
                }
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

/// **What `answers` come to for a file**: codes that no matrix of it reads and a copy that nothing is made for are not in the
/// model, so they are answered native and never as computed. Codes that the experts alone read stand.
///
/// # Errors
/// A required entry that the file has no matrix for.
fn within_the_file(
    (plan, answers): (&[Role], Vec<Role>),
    coded: &NanoCodeReach,
    target: Option<(u32, u32)>,
) -> Result<Vec<Role>, String> {
    let target = target.and_then(|c| crate::engine::target_of_capability(c).ok());
    let reaches = |answer: &Role| {
        if codes_a_prompt(answer) {
            coded.projections + coded.experts > 0
        } else if codes_a_turn(answer) {
            coded.turns > 0 || coded.turns_experts(target)
        } else {
            !copies_spans(answer) || coded.spans > 0
        }
    };
    plan.iter()
        .zip(answers)
        .map(|(entry, answer)| {
            if reaches(&answer) {
                return Ok(answer);
            }
            if entry.requirement == Role::REQUIRED {
                return Err(format!(
                    "the plan requires {} in encoding {}, and NemoChonk Nano has no matrix in this file that it is computed \
                     for on this card",
                    role::name(entry.role).unwrap_or("an unknown role"),
                    entry.encoding,
                ));
            }
            Ok(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_NOT_IN_MODEL,
            ))
        })
        .collect()
}

/// The words of the line under `--diagnostics nvidia-memory-audit` for what the rows of a load read: which prompt rows read INT8 codes, which decode rows 16-bit ones, and
/// the matrices that it copied for a prompt. The plan has one encoding for all matrices of a role, so the line alone says where
/// the experts read codes and the projections do not.
fn activation_words(
    (held, copied): (&NanoHolding, bool),
    coded: &NanoCodeReach,
    target: Option<Target>,
) -> (&'static str, &'static str, usize) {
    let prompt = match (held.coded_prompt, coded.projections, coded.experts) {
        (false, ..) | (_, 0, 0) => "exact",
        (_, 0, _) => "int8-experts",
        (_, _, 0) => "int8-projections",
        _ => "int8",
    };
    let decode = match (held.coded_turns, coded.turns, coded.turns_experts(target)) {
        (false, ..) | (_, 0, false) => "exact",
        (_, 0, true) => "int16-experts",
        (_, _, false) => "int16-projections",
        _ => "int16",
    };
    let copies = if copied { coded.spans } else { 0 };
    (prompt, decode, copies)
}

/// Compute capabilities whose decode rows read 16-bit codes where a plan leaves them the choice. A round of 32 rows takes
/// 42 % less on the RTX 3090, whose products are bound by arithmetic, and one row takes the same. The GB10 waits for memory
/// up to eight rows, where the codes cost it time.
const CODED_TURNS: &[(u32, u32)] = &[(8, 6), (8, 9)];

/// Whether an entry is the prompt's INT8 activations, a scale a block of 32.
fn codes_a_prompt(entry: &Role) -> bool {
    entry.role == role::PROMPT_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_Q8_BLOCKS, [0; 4])
}

/// Whether an entry is the prompt's activations rounded once to BF16, one term a value (ADR-0050 amendment of 2027-01-01).
fn rounds_a_prompt(entry: &Role) -> bool {
    entry.role == role::PROMPT_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_BF16, [1, 0, 0, 0])
}

/// Why no load rounds a prompt yet. [`crate::nano_arena::NanoSeatPlan::open_rounded`] has the plan; a preferred request keeps the
/// exact plan, and is answered so before any weight is known.
const NO_ROUNDED_PROMPT: &str = "the plan requires BF16 prompt activations, which NemoChonk Nano does not serve on this backend yet";

/// Whether an entry is the copy of a prompt's `Q8_0` projections with one scale for 128 columns.
fn copies_spans(entry: &Role) -> bool {
    let copied = [u64::from(PLAN_Q8_BLOCKS), role::WEIGHT_COPY_PROMPT, 0, 0];
    entry.role == role::WEIGHT_COPY
        && (entry.encoding, entry.parameters) == (PLAN_Q8_BLOCKS, copied)
}

/// Whether an entry is the decode rows' 16-bit activations, a scale a block of 32.
fn codes_a_turn(entry: &Role) -> bool {
    entry.role == role::DECODE_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_INT16, [0; 4])
}

/// The seats that the answers to a plan ask for on a card of `compute_capability`, over stages that end at `ends` where it is
/// a span.
fn seat_plan(
    places: NanoSeatPlaces,
    (answers, compute_capability): (&[Role], Option<(u32, u32)>),
    ends: Option<&[usize]>,
) -> NanoSeatPlan {
    let coded_turns = answers.iter().any(codes_a_turn);
    let target = compute_capability.and_then(|c| crate::engine::target_of_capability(c).ok());
    NanoSeatPlan {
        slices: if ends.is_none() {
            offered_slices(answers)
        } else {
            1
        },
        ends: ends.map(<[usize]>::to_vec),
        places,
        coded_prompt: answers.iter().any(codes_a_prompt),
        coded_turns,
        copies: NanoCopies {
            turned: target.is_some_and(|target| turns_downs(target, coded_turns)),
            spans: answers.iter().any(copies_spans),
        },
        // a plan that does not name the lanes leaves every seat one
        tries: crate::plugin::precision::verify_lanes(answers).is_none_or(|lanes| lanes > 0),
    }
}

/// The seats of a question about the working set. The pool is not its part, so a window a seat stands for it.
fn asked_places(
    query: &placement::NvidiaCardQuery,
    stages: usize,
    grows: bool,
) -> NvidiaResult<NanoSeatPlaces> {
    admit_window(query.seats, query.positions)?;
    let whole = |value: u64| usize::try_from(value).map_err(refused);
    let (seats, window) = (whole(query.seats)?, whole(query.positions)?.div_ceil(BLOCK));
    Ok(NanoSeatPlaces {
        seats,
        window,
        blocks: seats * window,
        copies: record_copies(stages),
        grows,
    })
}

/// Each stage needs a recurrent and a sparse target layer. The head has a plane of its own.
fn check_stage(layers: &Range<usize>) -> NvidiaResult<()> {
    state_bytes(layers)?;
    if nano_seats::sparse_layers(layers) == 0 {
        return Err(unanswered("a stage of a span without a sparse layer"));
    }
    Ok(())
}

/// The layers of each stage that ends at one of `ends`, or of the one card.
fn stage_layers(ends: Option<&[usize]>) -> Vec<Range<usize>> {
    let ends = ends.unwrap_or(&[LAYERS.end]);
    let starts = std::iter::once(0).chain(ends.iter().copied());
    starts.zip(ends).map(|(start, &end)| start..end).collect()
}

/// **The limits of a workspace of the model**: its seats, and a pool of every seat's window, of the positions that the host
/// cut a span by layers to, or of what the byte budget could hold beside one seat's recurrent state and the block table can
/// name. The budget's own account holds the blocks to what the seats leave of it.
///
/// # Errors
/// More seats than a round has rows, a window the model does not have, a cache in host memory, a pool cut any other way, or
/// a budget with room for no block.
pub(crate) fn limits(policy: &Policy) -> NvidiaResult<EngineLimits> {
    admit_window(u64::from(policy.seats), policy.selected_context)?;
    if policy.kv_in_host != 0 {
        return Err(unanswered("a key/value cache in host memory"));
    }
    if policy.prefill_chunk_tokens == 0 {
        return Err(unanswered("a prompt chunk of no rows"));
    }
    let window = policy.selected_context.div_ceil(BLOCK as u64);
    let every = window * u64::from(policy.seats);
    let blocks = match policy.pool_kind {
        Policy::POOL_WHOLE => every,
        Policy::POOL_POSITIONS => (policy.pool_value / BLOCK as u64).min(every),
        Policy::POOL_ONE_BUDGET => {
            let beside = state_bytes(&LAYERS)?.saturating_add(FIXED_SLACK);
            // a budget can hold more blocks than the block table names, 2,097,152 positions
            let table = crate::plugin::models::addressable_pool_blocks(0);
            let held = policy.pool_value.saturating_sub(beside) / block_bytes(&LAYERS);
            held.min(every).min(table)
        }
        other => {
            return Err(unanswered(&format!(
                "a pool of kind {other}, and this one is cut whole, to positions or under the one byte budget"
            )));
        }
    };
    if blocks == 0 {
        return Err(unanswered(
            "a pool with no room for the recurrent state and one block",
        ));
    }
    Ok(EngineLimits {
        seats: usize::try_from(policy.seats).map_err(refused)?,
        pool_blocks: usize::try_from(blocks).map_err(refused)?,
        max_blocks: usize::try_from(window).map_err(refused)?,
        max_rows: usize::try_from(policy.prefill_chunk_tokens).map_err(refused)?,
        verify_lanes: crate::engine::honoured_verify_lanes(policy.seats as usize, None),
        state_pages: 0,
        attention_accumulate: None,
    })
}

/// Limit a loan priced by the first account to what every card can spare.
fn group_loan(accounts: &[Arc<Account>], bytes: u64) -> u64 {
    let Some((first, rest)) = accounts.split_first() else {
        return bytes;
    };
    let room = |account: &Arc<Account>| tenta_pool_runtime::budget_free(Some(account));
    let promised = room(first).saturating_sub(bytes);
    rest.iter().fold(bytes.min(first.free()), |loan, account| {
        loan.min(room(account).saturating_sub(promised))
            .min(account.free())
    })
}

/// The number of entries before the slack entry in a seat's shared block table.
/// Only a tensor group divides a block across ranks. A span keeps a full row on each stage.
const fn row_blocks(limits: &EngineLimits, ranks: Option<usize>) -> usize {
    limits.max_blocks.div_ceil(match ranks {
        Some(ranks) => ranks,
        None => 1,
    })
}

/// The seats that a load binds on `cards` cards, `shared` for a tensor group. Their window is the one that the working set was
/// priced for, also where the pool has fewer blocks: the attention cuts a pass into launches by the room of a window's scores.
const fn bound_places(
    limits: &EngineLimits,
    cards: usize,
    shared: bool,
    grows: bool,
) -> NanoSeatPlaces {
    if shared {
        // the pool is counted in the group's blocks, the window in those of one card
        return group_places(
            limits.seats,
            row_blocks(limits, Some(cards)),
            limits.pool_blocks,
            grows,
        );
    }
    NanoSeatPlaces {
        seats: limits.seats,
        window: limits.max_blocks,
        blocks: limits.pool_blocks,
        copies: record_copies(cards),
        grows,
    }
}

/// What a target and its seats hold from the seal on: on a card the weights, the pass buffers, and the cache and the
/// recurrent state where they are whole, and in host memory the vectors and the attention's lists. The host's part of a whole
/// span stands with its first stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NanoHolding {
    pub(crate) weights: u64,
    pub(crate) cache: u64,
    pub(crate) state: u64,
    pub(crate) scratch: u64,
    pub(crate) host: u64,
    /// Whether the prompt runs on INT8 activations and a decode row on 16-bit ones, which the sealed model's plan names.
    pub(crate) coded_prompt: bool,
    pub(crate) coded_turns: bool,
    /// The rows of a lone prompt's run that the scratch is cut for ([`run_rows`]), which the sealed model's plan names too:
    /// the host runs no wider one.
    pub(crate) run_rows: u64,
}

/// The word of a run of `slices` blocks as a plan offers it, zero where a prompt runs its blocks one by one.
const fn run_rows(slices: usize) -> u64 {
    if slices > 1 {
        (slices * NANO_BLOCK_ROWS) as u64
    } else {
        0
    }
}

impl NanoHolding {
    /// The price of `manifest` with the seats of `seat` on the cards of its stages, each of which may take its own of `cards`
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
            let NanoSeatPlaces {
                seats,
                blocks,
                grows,
                ..
            } = seat.places;
            let whole = |count: usize, bytes: u64| {
                if grows {
                    0
                } else {
                    granules(count * bytes as usize)
                }
            };
            let cache = whole(blocks, block_bytes(layers));
            let state = whole(seats, state_bytes(layers)?);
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
                coded_turns: seat.coded_turns,
                run_rows: run_rows(seat.slices),
            });
        }
        Ok(answers)
    }

    /// Every byte on the card.
    fn on_card(&self) -> u64 {
        self.weights + self.cache + self.state + self.scratch
    }
}

/// **What the model opens beside its cache** for its seats of `positions` each, by part. Under the byte budget the recurrent
/// states are the budget's records; under a pool cut whole they are a part here.
///
/// # Errors
/// A question without the manifest, which alone prices the model, or as [`limits`] and [`NanoHolding::of`].
pub(crate) fn working_parts(query: &placement::NvidiaCardQuery) -> NvidiaResult<WorkingParts> {
    let places = asked_places(query, 1, query.mode == PoolMode::OneBudget)?;
    let beside = query.beside.as_ref().ok_or_else(|| {
        unanswered("its working set is priced from its manifest, and none was handed over")
    })?;
    let coded = NanoCodeReach::of(&beside.manifest.tensors);
    let answers = resolve_working_set(&beside.plan, query.compute_capability, query.integrated)
        .and_then(|own| within_the_file((&beside.plan, own), &coded, query.compute_capability))
        .map_err(NvidiaRefusal::NotComputed)?;
    let seat = seat_plan(places, (&answers, query.compute_capability), None);
    let held = NanoHolding::of(&beside.manifest, &seat, (&[u64::MAX], u64::MAX))?;
    let [held] = held[..] else {
        return Err(unanswered("a price of no card"));
    };
    let state = match query.mode {
        PoolMode::OneBudget => Vec::new(),
        PoolMode::Seats => vec![held.state],
    };
    Ok(WorkingParts {
        device_weights: one_cards_weights(held.weights, query.card_total),
        code: code_bytes(query.compute_capability, LAYERS.len()),
        pass_scratch: vec![held.scratch],
        unattributed: state,
        host_held: held.host,
        tables: tables(
            seat.registered_pieces(),
            &beside.plan,
            query.compute_capability,
        ),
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

/// **What the driver takes on a card for its first passes, a layer that runs there**, by compute capability. No allocation
/// names it, and it goes with the layers of a stage and not with the encodings of the file. The decode passes run at the
/// load, whose check of the ceiling sees what they take; prompts, drafts and full rounds come behind it and take more.
///
/// - An RTX 3090, stages of 10 to 21 layers of three files: 2.1 to 3.9 MiB a layer at the load. Behind prompts and rounds of
///   32 seats it levels off at 6.8 and 7.1 (`evidence/TF-P02-142/nvidia-driver-part-20261225.md`).
/// - One GB10, all 40 layers: 88 to 106 MiB at the load, 118 to 136 behind prompts and rounds
///   (`evidence/TF-P02-142/nvidia-seats-20261223.md`, section 5, and `tower-room-20261224.md` beside it, section 3).
///
/// A target that is not measured answers zero.
const FIRST_PASSES: &[((u32, u32), u64)] = &[((8, 6), 8 << 20), ((12, 1), (136 << 20) / 40)];

/// What the driver keeps on a card of the target beside every allocation, for a stage of so many `layers`.
fn code_bytes(target: Option<(u32, u32)>, layers: usize) -> Vec<u64> {
    let first = FIRST_PASSES.iter().find(|row| Some(row.0) == target);
    let bytes = crate::plugin::runtime_overhead::runtime_overhead_bytes(target)
        + granules(layers * first.map_or(0, |row| row.1 as usize));
    Some(bytes).filter(|bytes| *bytes > 0).into_iter().collect()
}

/// A card's page tables of the host memory that the seats register, by its pieces.
fn tables(registered: Vec<u64>, plan: &[Role], compute_capability: Option<(u32, u32)>) -> Vec<u64> {
    placement::registration_tables(registered, Some(plan), compute_capability)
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
/// host's figure. What its arena holds past them (the constants, the metadata, the rounding) and its recurrent states stand
/// in no named part.
///
/// # Errors
/// As [`working_parts`], or stages that do not cover the model.
pub(crate) fn stage_working_parts(
    query: &placement::NvidiaCardQuery,
    ends: &[usize],
) -> NvidiaResult<Vec<WorkingParts>> {
    let places = asked_places(query, ends.len(), false)?;
    let beside = query.beside.as_ref().ok_or_else(|| {
        unanswered("its working set is priced from its manifest, and none was handed over")
    })?;
    let coded = NanoCodeReach::of(&beside.manifest.tensors);
    let answers = resolve_plan(&beside.plan, query.compute_capability)
        .and_then(|own| within_the_file((&beside.plan, own), &coded, query.compute_capability))
        .map_err(NvidiaRefusal::NotComputed)?;
    let seat = seat_plan(places, (&answers, query.compute_capability), Some(ends));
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
                code: code_bytes(query.compute_capability, layers.len()),
                pass_scratch: vec![held.scratch - inbox],
                exchange: Some(inbox).filter(|bytes| *bytes > 0).into_iter().collect(),
                unattributed: vec![held.state, held.weights.saturating_sub(charged)],
                host_held: held.host,
                tables: tables(
                    seat.registered_pieces(),
                    &beside.plan,
                    query.compute_capability,
                ),
                ..WorkingParts::default()
            }
        })
        .collect())
}

/// The ledger of what a sealed model holds now against what its card says.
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

/// The tensors on their way to the cards of a span by layers, or of a tensor group.
enum Upload {
    Layers(Box<NanoTargetUpload>),
    Tensors(Box<GroupLoad>, NanoSeatPlaces),
}

/// **A load of the model between its plan and its seal.** Its memory is taken at the first chunk past the metadata.
#[derive(Default)]
pub(crate) struct CudaNanoLoad {
    /// The answers to the plan.
    plan: Option<Vec<Role>>,
    /// The cards of a span by layers, each with the layer that its stage ends at.
    span: Option<Vec<(Arc<Card>, usize)>>,
    /// The cards of a tensor group.
    group: Option<Vec<Arc<Card>>>,
    upload: Option<(Upload, Vec<NanoHolding>)>,
}

impl CudaNanoLoad {
    /// Keeps a plan [`resolve_plan`] answered.
    pub(crate) fn plan(&mut self, answers: &[Role]) {
        self.plan = Some(answers.to_vec());
    }

    /// Whether the load copies projections of its file for the prompt with one scale a span. [`Self::resolve`] answers the
    /// copy only where the file has such a projection.
    pub(crate) fn copies_spans(&self) -> bool {
        self.plan.iter().flatten().any(copies_spans)
    }

    /// Whether the load runs over several cards.
    pub(crate) const fn spans(&self) -> bool {
        self.span.is_some() || self.group.is_some()
    }

    /// What the load of `manifest` computes of `plan` on cards of `target`.
    ///
    /// # Errors
    /// A required entry that it does not compute.
    pub(crate) fn resolve(
        &self,
        manifest: &ExecutionManifest,
        plan: &[Role],
        target: Option<(u32, u32)>,
    ) -> Result<Vec<Role>, String> {
        if self.group.is_some() {
            resolve_group_plan(manifest, plan)
        } else {
            let answers = resolve_plan(plan, target)?;
            within_the_file(
                (plan, answers),
                &NanoCodeReach::of(&manifest.tensors),
                target,
            )
        }
    }

    /// Runs the load as a tensor group over `cards`, before its first chunk.
    ///
    /// # Errors
    /// A file with matrices of another kind than a group multiplies.
    pub(crate) fn share(
        &mut self,
        manifest: &ExecutionManifest,
        cards: Vec<Arc<Card>>,
    ) -> NvidiaResult<()> {
        if !GroupLoad::takes(manifest) {
            return Err(unanswered(group::NO_FORM));
        }
        self.group = Some(cards);
        Ok(())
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
            check_stage(&layers)?;
        }
        let cards = stages.iter().map(|(card, _)| Arc::clone(card));
        self.span = Some(cards.zip(ends).collect());
        Ok(())
    }

    /// Takes one chunk past the metadata: checked against the manifest, then placed. The first one prices the target and its
    /// seats in what the card and the host have now, and takes their memory.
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
        let put = match upload {
            Upload::Layers(upload) => upload.put(component, offset, bytes, hash),
            Upload::Tensors(upload, _) => upload.put(component, offset, bytes, hash),
        };
        put.map_err(|error| NvidiaRefusal::ModelManifest(error.0))
    }

    fn open<A: NvidiaArena>(
        &self,
        session: &NvidiaModelLoad<A>,
        card: &Arc<Card>,
        limits: &EngineLimits,
    ) -> NvidiaResult<(Upload, Vec<NanoHolding>)> {
        let answers = self.plan.as_ref().ok_or_else(|| {
            unanswered("a load without the plan that requires its FP8 E4M3 cache")
        })?;
        let manifest = session.manifest();
        let (cards, ends): (Vec<_>, Option<Vec<_>>) = match (&self.group, &self.span) {
            (Some(cards), _) => (cards.clone(), None),
            (None, Some(stages)) => {
                let (cards, ends) = stages.iter().cloned().unzip();
                (cards, Some(ends))
            }
            (None, None) => (vec![Arc::clone(card)], None),
        };
        let rooms = cards
            .iter()
            .map(|card| Room::of(card))
            .collect::<NvidiaResult<Vec<_>>>()?;
        let free: Vec<_> = rooms.iter().map(|room| room.card).collect();
        let host = rooms.iter().map(|room| room.host).min();
        let host = host.ok_or_else(|| unanswered("a load on no card"))?;
        let shared = self.group.is_some();
        let grows = ends.is_none() && crate::plugin::precision::one_budget(answers);
        let places = bound_places(limits, cards.len(), shared, grows);
        let capability = Some(card.info().compute_capability);
        let seat = seat_plan(places, (answers, capability), ends.as_deref());
        let held = if shared {
            NanoHolding::of_group(manifest, &places, (cards.len(), capability), answers)?
        } else {
            NanoHolding::of(manifest, &seat, (&free, host))?
        };
        for (stage, (held, room)) in held.iter().zip(&rooms).enumerate() {
            eprintln!(
                "tenta-backend-nvidia nano stage={stage} weights={} cache={} state={} scratch={} host={} room={}",
                held.weights, held.cache, held.state, held.scratch, held.host, room.card
            );
            room.hold(held)?;
        }
        if let Some(held) = held
            .first()
            .filter(|_| crate::diagnostics::memory_audit_on())
        {
            let coded = NanoCodeReach::of(&manifest.tensors);
            let target = capability.and_then(|c| crate::engine::target_of_capability(c).ok());
            let (prompt, decode, copies) =
                activation_words((held, self.copies_spans()), &coded, target);
            eprintln!(
                "tenta-backend-nvidia memory_audit nano prompt={prompt} decode={decode} prompt_copies={copies}"
            );
        }
        let address = manifest.content_address().map_err(refused)?;
        audit_stages("before-the-target", &cards);
        let upload = session.with_metadata(|context, metadata| {
            let opened = if shared {
                GroupLoad::open(context, &address, metadata, &cards)
                    .map(|upload| Upload::Tensors(Box::new(upload), places))
            } else {
                NanoTargetUpload::open(context, &address, metadata, &cards, &free, host, seat)
                    .map(|upload| Upload::Layers(Box::new(upload)))
            };
            opened.map_err(|error| NvidiaRefusal::ModelManifest(error.0))
        })?;
        audit_stages("target-allocated", &cards);
        Ok((upload, held))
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
        let bound = match upload {
            Upload::Layers(upload) => upload
                .finish(manifest)
                .map(|span| NanoCards::Layers(Box::new(span))),
            Upload::Tensors(upload, places) => {
                let coded = held.iter().all(|held| held.coded_prompt);
                NanoGroup::new(*upload, manifest, places, coded)
                    .map(|group| NanoCards::Tensors(Box::new(group)))
            }
        };
        let mut span = bound.map_err(|error| NvidiaRefusal::ModelManifest(error.0))?;
        span.suppress(suppressed)
            .map_err(|error| NvidiaRefusal::ModelManifest(error.0))?;
        let stages = held.len();
        let mut engine = CudaNanoEngine::over(span, held, *limits)?;
        let cards = |engine: &CudaNanoEngine| -> Vec<_> {
            (0..stages)
                .filter_map(|stage| engine.span.card(stage).cloned())
                .collect()
        };
        audit_stages("programs-loaded", &cards(&engine));
        engine
            .first_passes()
            .map_err(|error| NvidiaRefusal::ModelManifest(error.0))?;
        audit_stages("first-passes", &cards(&engine));
        Ok(engine)
    }
}

/// One line a stage under `--diagnostics nvidia-memory-audit`: what its card has free `when`, for the parts of a load that
/// no allocation names (the programs, and what the driver takes behind the first passes).
fn audit_stages<'a>(when: &str, cards: impl IntoIterator<Item = &'a Arc<Card>>) {
    if !crate::diagnostics::memory_audit_on() {
        return;
    }
    for (stage, card) in cards.into_iter().enumerate() {
        eprintln!(
            "tenta-backend-nvidia memory_audit nano stage={stage} free={} when={when}",
            card.measured_free_memory().unwrap_or(0)
        );
    }
}

/// What the kept scores of the last pass are the scores of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Answered {
    #[default]
    Nothing,
    /// The first rows of a decode round, or the chunks of a prompt call that were asked for their scores.
    Rows(usize),
    /// This row, the last of a run.
    Last(usize),
}

impl Answered {
    /// The kept row that holds the scores of row `row`.
    fn kept(self, row: usize) -> Option<usize> {
        match self {
            Self::Rows(rows) if row < rows => Some(row),
            Self::Last(last) if row == last => Some(0),
            _ => None,
        }
    }
}

/// The memory of a cache that grows, and the streams that the shared pool manager moves its blocks by.
struct GrownCache {
    card: Arc<Card>,
    maps: Vec<GrowableBuffer>,
    /// The caches of a group's other cards, which have memory for the same blocks.
    others: Vec<FollowingCard>,
    /// What each card's memory is charged to, once the pool has a budget.
    accounts: Vec<Arc<Account>>,
    /// The blocks from the first on that have memory.
    frontier: usize,
    /// The compactions' copies. It takes turns with the default stream, which every operator runs on.
    stream: Stream,
    transfer: TransferJobs,
}

/// **The seats behind the serving words.**
pub(crate) struct CudaNanoEngine {
    // the span goes first: its passes read the memory of the cache
    span: NanoCards,
    /// `None` where the cache is whole.
    grown: Option<GrownCache>,
    /// What each stage holds from the seal on, one on a card alone.
    held: Vec<NanoHolding>,
    limits: EngineLimits,
    /// The blocks of each seat, as the span was told them.
    rows: Vec<Vec<u32>>,
    answered: Answered,
    /// The greedy picks of the kept rows.
    picks: Vec<[u32; 4]>,
    /// The picture rows of the next prompt call, in the order of its rows.
    placed: Vec<PlacedRow>,
    /// What the seats have for the prediction head. A round is collected through a shared reference.
    drafting: RefCell<NanoDrafting>,
    /// The page-locked store of the seats that wait in host memory.
    store: Option<Arc<PinnedBuffer>>,
    /// The copies of cached prefixes on each card of a tensor group, none for one card or a span.
    images: Vec<TransferJobs>,
}

impl SeatCopies for CudaNanoEngine {
    fn seat_bytes(&self, blocks: usize) -> u64 {
        self.span.seat_bytes(blocks) as u64
    }

    fn hold_store(&mut self, bytes: usize) -> Result<(), EngineError> {
        self.store = None;
        if let Some(card) = self.span.card(0).filter(|_| bytes > 0) {
            self.store = Some(Arc::new(card.alloc_pinned(bytes)?));
        }
        Ok(())
    }

    fn copy_seat(
        &mut self,
        seat: usize,
        blocks: &[u32],
        at: u64,
        way: CopyDirection,
    ) -> Result<(), CopyRefused> {
        let before = |why: &str| CopyRefused::Before(why.into());
        let store = self.store.as_ref();
        let store = store.ok_or_else(|| before("no store of parked Nano seats"))?;
        let at = usize::try_from(at).map_err(|_| before("a place past the store"))?;
        self.span.move_seat(seat, blocks, (store, at), way)
    }
}

impl CudaNanoEngine {
    fn over(
        mut span: NanoCards,
        held: Vec<NanoHolding>,
        limits: EngineLimits,
    ) -> NvidiaResult<Self> {
        let images = span
            .image_cards()
            .map(|(card, _, _)| TransferJobs::new(card, false))
            .collect::<Result<_, _>>()?;
        let mut maps = span.take_caches();
        let mut others = Vec::new();
        for (index, map) in maps.split_off(maps.len().min(1)).into_iter().enumerate() {
            let card = span
                .card(1 + index)
                .ok_or_else(|| unanswered("a cache on no card"))?;
            others.push(FollowingCard {
                stream: card.create_stream(StreamKind::blocking())?,
                card: Arc::clone(card),
                maps: vec![map],
            });
        }
        let grown = match span.card(0).filter(|_| !maps.is_empty()) {
            Some(card) => Some(GrownCache {
                card: Arc::clone(card),
                maps,
                others,
                accounts: Vec::new(),
                frontier: 0,
                stream: card.create_stream(StreamKind::blocking())?,
                transfer: TransferJobs::new(card, false)?,
            }),
            None => None,
        };
        Ok(Self {
            span,
            grown,
            held,
            rows: vec![Vec::new(); limits.seats],
            drafting: RefCell::new(NanoDrafting::new(limits.seats)),
            store: None,
            images,
            limits,
            answered: Answered::Nothing,
            picks: Vec::new(),
            placed: Vec::new(),
        })
    }

    /// An engine over a span whose seats have their blocks.
    #[cfg(test)]
    pub(crate) fn of_span(span: crate::nano_arena::NanoSpan, seats: usize) -> Self {
        let limits = Self::on_no_card().limits;
        let span = NanoCards::Layers(Box::new(span));
        Self::over(span, Vec::new(), EngineLimits { seats, ..limits }).unwrap()
    }

    /// An engine over a tensor group whose seats nobody has taken.
    #[cfg(test)]
    pub(crate) fn of_group(group: NanoGroup, limits: EngineLimits) -> Self {
        let span = NanoCards::Tensors(Box::new(group));
        Self::over(span, Vec::new(), limits).unwrap()
    }

    /// Run the first decode passes of every stage ([`NanoCards::first_passes`]). One card's cache has no memory before a
    /// seat is promised some, so its first extent, a block for each of their seats and more, is mapped for them alone.
    fn first_passes(&mut self) -> Result<(), EngineError> {
        let extent = |map: &GrowableBuffer| map.extent_bytes().min(map.reserved());
        for map in self.caches_mut() {
            map.map(0, extent(map))?;
        }
        self.span.first_passes()?;
        self.span.trim()?;
        self.span.idle()?;
        for map in self.caches_mut() {
            map.unmap(0, extent(map))?;
        }
        Ok(())
    }

    /// The memory of a cache that grows, on every card.
    fn caches_mut(&mut self) -> impl Iterator<Item = &mut GrowableBuffer> {
        self.grown.iter_mut().flat_map(|grown| {
            let others = grown.others.iter_mut().flat_map(|other| &mut other.maps);
            grown.maps.iter_mut().chain(others)
        })
    }

    /// An engine that stands on no card and holds nothing, for what the serving words ask before a step.
    #[cfg(test)]
    pub(crate) fn on_no_card() -> Self {
        Self {
            span: NanoCards::Layers(Box::new(crate::nano_arena::NanoSpan::of_no_stage(
                NANO_BLOCK_ROWS,
                NANO_RUN_WORDS[0] / NANO_BLOCK_ROWS,
            ))),
            grown: None,
            held: Vec::new(),
            limits: EngineLimits {
                seats: 1,
                pool_blocks: 0,
                max_blocks: 0,
                max_rows: NANO_BLOCK_ROWS,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            },
            rows: vec![Vec::new()],
            answered: Answered::Nothing,
            picks: Vec::new(),
            placed: Vec::new(),
            drafting: RefCell::default(),
            store: None,
            images: Vec::new(),
        }
    }

    pub(crate) fn held(&self) -> &[NanoHolding] {
        &self.held
    }

    /// The cards of a tensor group, and `None` for one card or a span.
    pub(crate) fn group_ranks(&self) -> Option<usize> {
        matches!(self.span, NanoCards::Tensors(_)).then_some(self.images.len())
    }

    /// The ledger of a stage against what its card says, and `None` past the last.
    ///
    /// # Errors
    /// A card that reports no memory, or a figure past 64 bits.
    pub(crate) fn stage_ledger(&self, stage: usize) -> NvidiaResult<Option<PlacementLedgerRepr>> {
        let (Some(held), Some(card)) = (self.held.get(stage), self.span.card(stage)) else {
            return Ok(None);
        };
        let mut held = *held;
        if let Some(grown) = &self.grown {
            held.cache = mapped_bytes(&grown.maps);
            held.state = self.span.records_mapped();
        }
        let report = placement::report(&crate::plugin::card::CardFacts::of_card(card))?;
        ledger(&held, (report.device_total, report.device_free)).map(Some)
    }

    fn grown(&self) -> &GrownCache {
        match &self.grown {
            Some(grown) => grown,
            None => unreachable!("a pool device over a cache that is whole"),
        }
    }

    /// Give the seat its record and let it stand at `position`, where its next row goes: where it is, or at zero again.
    fn stand(&mut self, seat: usize, position: usize) -> Result<(), EngineError> {
        self.acquire_state(seat)?;
        let stands = self.span.position(seat);
        if position == stands {
            return Ok(());
        }
        if position == 0 {
            return self.span.reset(seat);
        }
        Err(EngineError(format!(
            "a run from position {position} on seat {seat}, which stands at {stands}: its recurrence goes on where it stands \
             or starts again at zero"
        )))
    }

    /// The rows of a decode round, a row a seat. `picked` names the row of the round before whose pick a row reads.
    fn take_round(
        &mut self,
        rows: &[StepRow],
        picked: impl Fn(usize) -> Option<u32>,
    ) -> Result<Vec<SpanRow>, EngineError> {
        let mut round = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let (seat, position) = (row.slot as usize, row.position as usize);
            self.stand(seat, position)?;
            self.leaves(seat, position, 1, false);
            round.push(SpanRow {
                seat,
                position,
                token: picked(index).map_or(SpanToken::Id(row.token), SpanToken::Picked),
            });
        }
        Ok(round)
    }

    /// Run a decode round, a row a seat.
    fn round(&mut self, rows: &[StepRow]) -> Result<(), EngineError> {
        self.answered = Answered::Nothing;
        let round = self.take_round(rows, |_| None)?;
        self.picks = self.span.step(&round)?;
        self.sees_round(&round);
        self.answered = Answered::Rows(rows.len());
        Ok(())
    }

    /// Run consecutive rows of one seat's prompt. They take a prompt's arithmetic whatever their number.
    fn run(&mut self, rows: &[&StepRow], scores: bool) -> Result<(), EngineError> {
        self.answered = Answered::Nothing;
        let first = rows.first().ok_or("a step of no rows")?;
        let consecutive = rows
            .iter()
            .zip(first.position..)
            .all(|(row, position)| (row.slot, row.position) == (first.slot, position));
        if !consecutive {
            return Err("the rows of a prompt are not one run of one seat".into());
        }
        let seat = first.slot as usize;
        self.stand(seat, first.position as usize)?;
        let tokens: Vec<_> = rows.iter().map(|row| row.token).collect();
        let run = MixedRun {
            slot: first.slot,
            first: first.position,
            tokens: &tokens,
            decode: false,
        };
        self.prompts(&[run], if scores { &[0] } else { &[] }, None)?
            .whole()?;
        if scores {
            self.answered = Answered::Last(rows.len() - 1);
        }
        Ok(())
    }

    /// The seats keep the first rows of their runs, as many as each names, and take the others back.
    fn keep(&mut self, keeps: &[(usize, usize)]) -> Result<(), EngineError> {
        if keeps.is_empty() {
            return Ok(());
        }
        self.span.keep(keeps)?;
        self.sees_commit(keeps);
        Ok(())
    }

    /// Run chunks of prompts, or go on with the call that stopped.
    fn prompts(
        &mut self,
        runs: &[MixedRun<'_>],
        scored: &[usize],
        budget: Option<Duration>,
    ) -> Result<PromptReturn, EngineError> {
        if !self.resumes_prompts(runs, scored) {
            self.opens_call(runs, scored)?;
        }
        let call = with_chunks(&self.placed, runs, |chunks| {
            self.span.prompt(chunks, scored, budget)
        })?;
        if !call.stopped() {
            self.picks = self.span.prompt_picks()?;
            self.sees_call();
        }
        Ok(call)
    }

    /// Tell the span which blocks the seat has, where they are not the ones it was told. A block that moved ends the prompt
    /// call that is open over it.
    fn place(&mut self, seat: usize, row: &[u32]) -> Result<(), EngineError> {
        let blocks = blocks_of(row);
        let known = self.rows.get_mut(seat).ok_or("a table row of no seat")?;
        if blocks == known {
            return Ok(());
        }
        let reach = match &self.grown {
            Some(grown) => grown.frontier,
            None => self.limits.pool_blocks,
        };
        if blocks.iter().any(|block| *block as usize >= reach) {
            return Err(POOL_FULL.into());
        }
        if !blocks.starts_with(known) {
            self.span.leave_prompt(seat)?;
        }
        self.span.place_seat(seat, blocks)?;
        blocks.clone_into(known);
        Ok(())
    }
}

/// The blocks that a table row names. Every entry behind them repeats the last one, so a long window is not read whole.
fn blocks_of(row: &[u32]) -> &[u32] {
    let repeated = row.windows(2).position(|pair| pair[0] == pair[1]);
    let named = repeated.map_or(row.len(), |last| last + 1);
    if row.first() == Some(&UNMAPPED) {
        return &[];
    }
    &row[..named]
}

fn mapped_bytes(maps: &[GrowableBuffer]) -> u64 {
    maps.iter().map(|map| map.mapped_bytes() as u64).sum()
}

/// The cache is one arena, whose blocks hold every layer's planes.
impl PoolEngine for CudaNanoEngine {
    fn pool_maps(&self) -> &[GrowableBuffer] {
        self.grown.as_ref().map_or(&[], |grown| &grown.maps)
    }

    fn pool_maps_mut(&mut self) -> &mut [GrowableBuffer] {
        self.grown.as_mut().map_or(&mut [], |grown| &mut grown.maps)
    }

    fn following_cards(&self) -> &[FollowingCard] {
        self.grown.as_ref().map_or(&[], |grown| &grown.others)
    }

    fn following_cards_mut(&mut self) -> &mut [FollowingCard] {
        let grown = self.grown.as_mut();
        grown.map_or(&mut [], |grown| &mut grown.others)
    }

    /// One rank of a tensor group holds the sparse layers alone. The head of a span also has a plane in the pool.
    fn pool_block_size(&self) -> usize {
        match self.group_ranks() {
            Some(_) => crate::nano_group::RANK_BLOCK_BYTES,
            None => nano_seats::block_bytes(&LAYERS),
        }
    }

    fn arena_buffers(&self) -> Vec<&DeviceBuffer> {
        self.span.cache().into_iter().collect()
    }

    fn card_pool_blocks(&self) -> usize {
        self.limits.pool_blocks
    }

    fn pool_frontier(&self) -> usize {
        self.pool_mapped_blocks()
    }

    fn set_pool_frontier(&mut self, blocks: usize) {
        if let Some(grown) = &mut self.grown {
            grown.frontier = blocks;
        }
    }

    fn maps_its_pool(&self) -> bool {
        self.grown.is_some()
    }

    fn pool_card(&self) -> &Card {
        &self.grown().card
    }

    fn pool_stream(&self) -> &Stream {
        &self.grown().stream
    }

    fn transfer_parts(&mut self) -> (&mut TransferJobs, &Stream) {
        match &mut self.grown {
            Some(grown) => (&mut grown.transfer, &grown.stream),
            None => unreachable!("a pool device over a cache that is whole"),
        }
    }

    fn row_blocks(&self) -> usize {
        row_blocks(&self.limits, self.group_ranks())
    }

    fn write_row(&mut self, seat: usize, row: &[u32]) -> Result<(), EngineError> {
        self.place(seat, row)
    }

    /// The one arena is no layer's keys or values.
    fn kv_pools(&self) -> Vec<[&DeviceBuffer; 2]> {
        Vec::new()
    }

    fn holds_scratch_block(&self) -> bool {
        false
    }

    fn pool_store_spots(&self) -> Option<StoreSpots> {
        None
    }

    fn streams_a_store(&self) -> bool {
        false
    }

    fn settle_work(&self) -> Result<(), EngineError> {
        self.span.idle()
    }

    fn store_chunk(&self, _index: usize) -> Option<&PinnedBuffer> {
        None
    }

    fn register_store_extent(&mut self, _index: u32) -> NvidiaResult<bool> {
        Err(unanswered("a cache in host memory"))
    }
}

/// The rows of a prompt call as the seats take them: a picture's where `placed` names one, which is in their order, and a
/// token's everywhere else.
fn rows_named(
    placed: &[PlacedRow],
    rows: impl Iterator<Item = StepRow>,
) -> impl Iterator<Item = RowToken> {
    let mut placed = placed.iter().peekable();
    rows.map(move |row| {
        let named = placed.next_if(|p| (p.slot, p.position) == (row.slot, row.position));
        named.map_or(RowToken::Id(row.token), |p| RowToken::Placed(p.at))
    })
}

/// The rows of a prompt call, a chunk behind another.
fn rows_of<'a>(runs: &'a [MixedRun<'_>]) -> impl Iterator<Item = StepRow> + 'a {
    runs.iter().flat_map(|run| {
        let row = |(&token, position)| StepRow {
            slot: run.slot,
            token,
            position,
        };
        run.tokens.iter().zip(run.first..).map(row)
    })
}

/// The chunks of a prompt call as the seats take them, with the picture rows that `placed` names.
fn with_chunks<T>(
    placed: &[PlacedRow],
    runs: &[MixedRun<'_>],
    body: impl FnOnce(&[SeatRows<'_>]) -> T,
) -> T {
    let tokens: Vec<_> = rows_named(placed, rows_of(runs)).collect();
    let mut behind = tokens.as_slice();
    let chunks = runs.iter().map(|run| {
        let (tokens, rest) = behind.split_at(run.tokens.len());
        behind = rest;
        SeatRows {
            seat: run.slot as usize,
            tokens,
        }
    });
    body(&chunks.collect::<Vec<_>>())
}

/// Whether a seat has its record.
fn took_record(taken: PageTake) -> Result<(), EngineError> {
    match taken {
        PageTake::Taken(_) => Ok(()),
        PageTake::NoPage => Err(NO_STATE_PAGE.into()),
        PageTake::NoRoom => Err(NO_STATE_PAGE_ROOM.into()),
    }
}

impl StepEngine for CudaNanoEngine {
    fn lost(&self) -> Option<String> {
        self.span.lost()
    }

    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        self.place(slot, row)
    }

    /// The next run from zero clears the state.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        if slot < self.rows.len() {
            Ok(())
        } else {
            Err("a reset of no seat".into())
        }
    }

    /// The seat gives its record back.
    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.reset_slot(slot)?;
        self.rows[slot].clear();
        self.dflash_release(slot);
        self.span.give_back(slot)
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        took_record(self.span.take(slot)?)
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        if per_seat > 1 {
            return self.run(&rows.iter().collect::<Vec<_>>(), true);
        }
        self.round(rows)
    }

    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        _per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), !headless)
    }

    fn step_headless(&mut self, rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), false)
    }

    /// The rows that read a layer's experts together where they pass the host's chunk, which is a block. A row's bits do not
    /// depend on the pass it runs in, so the pieces of a run need no cut of their own.
    fn wide_pass_rows(&self) -> Option<usize> {
        let rows = self.span.run_rows();
        (rows > self.limits.max_rows).then_some(rows)
    }

    /// The block's scratch is there from the load on.
    fn runs_wide_runs(&self) -> bool {
        true
    }

    fn step_wide(
        &mut self,
        rows: &[StepRow],
        _pieces: &[usize],
        headless: bool,
    ) -> Result<(), EngineError> {
        self.run(&rows.iter().collect::<Vec<_>>(), !headless)
    }

    /// The rows of every pass as one run, which the span cuts itself: its passes overlap across the cards.
    fn step_wide_run(&mut self, passes: &[WidePass<'_>]) -> Result<(), EngineError> {
        let Some((last, before)) = passes.split_last() else {
            return Ok(());
        };
        if before.iter().any(|pass| !pass.headless) {
            return Err("a run whose scores are asked for before its end".into());
        }
        let rows: Vec<_> = passes.iter().flat_map(|pass| pass.rows).collect();
        self.run(&rows, !last.headless)?;
        if !last.headless {
            self.answered = Answered::Last(last.rows.len() - 1);
        }
        Ok(())
    }

    fn has_room_for(&self, first: usize, rows: usize) -> bool {
        self.span.takes(first, rows)
    }

    fn packs_prompts(&self, _rows: usize, _cut: bool) -> bool {
        true
    }

    fn supports_images(&self) -> bool {
        self.span.takes_pictures()
    }

    /// The rows are read with the tokens' embeddings, by the kernel of those.
    fn prepare_images(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    fn placed_rows_card(&self) -> Option<u32> {
        self.span.card(0).map(|card| card.info().ordinal)
    }

    fn place_image_rows(&mut self, rows: Vec<PlacedRow>) -> Result<(), EngineError> {
        self.placed = rows;
        Ok(())
    }

    fn leave_placed_rows(&mut self) -> Result<(), EngineError> {
        self.placed.clear();
        for seat in 0..self.rows.len() {
            self.span.leave_prompt(seat)?;
        }
        self.span.idle()
    }

    fn resumes_prompts(&self, runs: &[MixedRun<'_>], deciding: &[usize]) -> bool {
        with_chunks(&self.placed, runs, |chunks| {
            self.span.goes_on(chunks, deciding)
        })
    }

    fn step_prompts(
        &mut self,
        runs: &[MixedRun<'_>],
        deciding: &[usize],
        budget: Option<Duration>,
    ) -> Result<PromptReturn, EngineError> {
        self.answered = Answered::Nothing;
        for run in runs {
            self.stand(run.slot as usize, run.first as usize)?;
        }
        let call = self.prompts(runs, deciding, budget)?;
        if !call.stopped() {
            self.answered = Answered::Rows(deciding.len());
        }
        Ok(call)
    }

    fn drop_prompt_cut(&mut self, slot: usize) {
        // a stage that fails here has failed its span, and the next word that needs it says so
        let _ = self.span.leave_prompt(slot);
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        let kept = self.answered.kept(row);
        // the pass ran already, so this is no refusal of a road
        self.span
            .scores(kept.ok_or("scores of a Nano row that no pass was asked for")?)
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        let answered = [Answered::Rows(rows), Answered::Last(0)];
        let whole = self.answered == answered[0] || rows == 1 && self.answered == answered[1];
        Ok(whole.then(|| self.picks.clone()))
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        let kept = |&(row, params): &(u32, SamplingParamsRepr)| {
            Some((self.answered.kept(row as usize)? as u32, params))
        };
        let kept: Option<Vec<_>> = picks.iter().map(kept).collect();
        let Some(picks) = kept else {
            return Ok(None);
        };
        let Some(records) = self.span.sampled(&picks)? else {
            return Ok(None);
        };
        self.sees_draws(&picks, &records);
        Ok(Some(records))
    }

    /// The picks of a round stay on the first card, where the round behind it reads them.
    fn chain_supported(&self) -> bool {
        self.span.chains()
    }

    /// The stages' own threads queue a round, so the driver's thread waits for no card.
    fn chain_would_drain(&self, _rows: &[StepRow]) -> bool {
        false
    }

    fn draws_chained(&self) -> bool {
        self.span.chains()
    }

    fn submit_picks(
        &mut self,
        rows: &[StepRow],
        chain: Option<ChainPlan>,
        draws: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
        slot: usize,
    ) -> Result<CardStepFlight, EngineError> {
        self.answered = Answered::Nothing;
        let sources = chain.map(|chain| chain.sources).unwrap_or_default();
        let round = self.take_round(rows, |index| {
            sources
                .get(index)
                .copied()
                .filter(|source| *source != CHAIN_SOURCE_NONE)
        })?;
        // the span knows its rounds by their slot, so the flight's own events are never recorded
        let card = self.span.card(0).ok_or("a round on no card")?;
        let flight = CardStepFlight::new(card.create_event()?, card.create_event()?, rows.len());
        self.span.submit(&round, draws, slot)?;
        self.sees_flight(&round, slot);
        Ok(flight)
    }

    fn collect_picks(
        &self,
        _flight: &CardStepFlight,
        slot: usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        let picks = self.span.collect(slot)?;
        self.sees_landing(slot, &picks);
        Ok(picks)
    }

    /// The flight does not name its slot, so a round counts as done once every round that was submitted is.
    fn step_done(&self, _flight: &CardStepFlight) -> Result<bool, EngineError> {
        self.span.all_done()
    }

    fn kv_e4m3(&self) -> bool {
        true
    }

    /// A block of a tensor group holds as many times the positions of one card's as it has cards, a piece on each.
    fn table_block_positions(&self) -> usize {
        BLOCK * self.group_ranks().unwrap_or(1)
    }

    /// The host counts a group's cache in blocks of sixteen positions, as one card's.
    fn host_blocks(&self) -> usize {
        self.group_ranks().unwrap_or(1)
    }

    fn pool_account_count(&self) -> usize {
        1 + self.following_cards().len()
    }

    /// Every card of a tensor group has a piece of the same size of every block. The byte budget is one card's, and the others hold
    /// the same.
    fn pool_block_bytes(&self) -> Option<u64> {
        let cards = self.group_ranks().filter(|_| self.grown.is_none());
        Some(self.pool_block_size() as u64 * cards.unwrap_or(1) as u64)
    }

    fn pool_mapped_blocks(&self) -> usize {
        match &self.grown {
            Some(grown) => grown.frontier,
            None => self.limits.pool_blocks,
        }
    }

    /// The cache in whole granules.
    fn pool_mapped_bytes(&self, _block_bytes: u64) -> u64 {
        match &self.grown {
            Some(grown) => mapped_bytes(&grown.maps),
            None => self.held.iter().map(|held| held.cache).sum(),
        }
    }

    fn pool_device(&mut self, in_flight: InFlight) -> ServedPoolDevice<'_> {
        if self.grown.is_none() {
            return ServedPoolDevice::None;
        }
        ServedPoolDevice::Nano(NvidiaPoolDevice::over(self, in_flight))
    }

    fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        self.grown.as_ref().and_then(|_| pool_extents_for(self))
    }

    /// A growing tensor group reports the sum across ranks, like its mapped
    /// bytes. A span by layers reports the individual stages separately.
    fn card_free_now(&self) -> Option<u64> {
        let count = self.pool_account_count();
        if count != self.held.len() {
            return None;
        }
        (0..count).try_fold(0_u64, |sum, rank| {
            sum.checked_add(self.span.card(rank)?.reported_free().ok()?)
        })
    }

    /// The state a seat folds its positions into: a seat that has one is never rewound.
    fn snapshot_page_bytes(&self) -> u64 {
        self.span.page_bytes() as u64
    }

    /// The seat's state behind its last row. The prediction head's rows are in the seat's blocks.
    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        self.fills_head(slot, self.span.position(slot))?;
        self.span.page(slot)
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        self.fills_head(slot, self.span.position(slot))?;
        let page = self.span.page(slot)?;
        let part = offset
            .checked_add(window.len())
            .and_then(|end| page.get(offset..end));
        window.copy_from_slice(part.ok_or("a window past the snapshot page")?);
        Ok(())
    }

    fn snapshot_grid(&self) -> SnapshotGrid {
        snapshot_grid(self.table_block_positions())
    }

    fn snapshot_page_maker(&self) -> Result<Option<PinnedPageMaker>, EngineError> {
        let bytes = self.span.page_bytes();
        Ok(self.span.card(0).map(|card| card.pinned_page_maker(bytes)))
    }

    fn snapshot_slot_async(
        &self,
        slot: usize,
        into: &Arc<PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        // whoever takes the seat's blocks takes no row of an earlier holder with them
        self.fills_head(slot, self.span.position(slot))?;
        let copy = self.span.read_page(slot, into)?;
        Ok(Some(SnapshotCopy::Nano(copy)))
    }

    /// The one place of each prompt that [`Self::prompt_ends_at`] names.
    fn interior_snapshots(&self) -> bool {
        true
    }

    /// A seat's next question goes on from here, however many calls the prompt's last rows took.
    fn prompt_ends_at(&mut self, slot: usize, end: u64) {
        let grid = self.snapshot_grid().positions;
        // on the group's own grid, as the host reads it
        let at = kept_snapshot(end).map(|at| at / grid * grid);
        let at = at.filter(|at| *at > 0);
        self.span
            .keeps_at(slot, at.and_then(|at| usize::try_from(at).ok()));
        self.notes_prompt_end(slot, usize::try_from(end).ok());
    }

    fn interior_rows(&self, slot: usize, position: u64) -> Option<u32> {
        let at = u32::try_from(position).ok()?;
        self.span.has_kept(slot, at as usize).then_some(at)
    }

    /// A seat that lost its numbers stands in no prompt that another could go on from, so nothing of it is published.
    fn stands_in_a_prompt(&self, slot: usize) -> bool {
        let whole = match &self.span {
            NanoCards::Layers(cards) => cards.stands_whole(slot).unwrap_or(false),
            NanoCards::Tensors(_) => true,
        };
        whole && self.span.stands_in_a_prompt(slot)
    }

    fn ends_decoded(&mut self, slot: usize) -> Result<(), EngineError> {
        self.span.ends_decoded(slot)
    }

    fn snapshot_interior(&self, slot: usize, rows: u32) -> Result<Vec<u8>, EngineError> {
        self.span.kept_page(slot, rows as usize)
    }

    fn snapshot_interior_async(
        &self,
        slot: usize,
        rows: u32,
        into: &Arc<PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        let copy = self.span.read_kept_page((slot, rows as usize), into)?;
        Ok(Some(SnapshotCopy::Nano(copy)))
    }

    fn stands_on_page(&mut self, slot: usize, positions: usize) -> Result<(), EngineError> {
        self.dflash_release(slot);
        self.starts_at(slot, positions);
        took_record(self.span.start_at(slot, positions)?)
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        self.span.put_page(slot, page)
    }

    fn restore_slot_async(
        &self,
        slot: usize,
        from: &Arc<PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        let copy = self.span.write_page(slot, from)?;
        Ok(Some(SnapshotCopy::Nano(copy)))
    }

    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn verify_note_promise(&mut self, slot: usize, promised: bool) -> bool {
        if let NanoCards::Tensors(cards) = &mut self.span {
            cards.promise(slot, promised);
        }
        true
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.span.records_missing(seats)
    }

    fn state_pages_free(&self) -> usize {
        self.span.records_free(self.rows.len())
    }

    fn state_pages_spare(&self) -> usize {
        self.span.records_spare()
    }

    fn state_page_bytes(&self) -> u64 {
        self.span.record_bytes()
    }

    fn state_records_still_wanted(&self, promised: &[usize]) -> u64 {
        self.span.records_wanted(promised)
    }

    fn one_budget_state_mapped(&self) -> u64 {
        self.span.records_mapped()
    }

    fn prompt_room_bytes(&self, promised: &[usize]) -> u64 {
        self.span.prompt_room_bytes(promised)
    }

    fn prompt_room(&self) -> [u64; 2] {
        self.span.prompt_room()
    }

    fn size_prompt_room(&mut self, bytes: u64) -> Result<bool, EngineError> {
        self.span.size_prompt_room(bytes)
    }

    fn next_state_page_map_bytes(&self) -> u64 {
        self.span.next_map_bytes()
    }

    fn state_takes_map_bytes(&self, takes: usize) -> u64 {
        self.span.takes_map_bytes(takes)
    }

    fn trim_state_pages(&self) -> NvidiaResult<usize> {
        self.span
            .trim()
            .map_err(engine_failed("engine-trim-state-pages"))
    }

    fn one_budget_fixed_slack(&self) -> u64 {
        self.grown.as_ref().map_or(0, |_| FIXED_SLACK)
    }

    /// A seat has no image that another process reads, and still waits in host memory for its blocks.
    fn seat_copies(&mut self) -> Option<&mut dyn SeatCopies> {
        Some(self)
    }

    fn seat_record_bytes(&self, slot: usize) -> u64 {
        self.grown.as_ref().map_or(0, |_| self.span.bytes_of(slot))
    }

    /// The host prices outstanding promises on the first card. Keep the same
    /// room for them on every follower, even where another account also spends.
    fn lend_spare_room(&mut self, bytes: u64) {
        let accounts = self
            .grown
            .as_ref()
            .map_or(&[][..], |grown| grown.accounts.as_slice());
        self.span.lends(group_loan(accounts, bytes));
    }

    fn join_device_ledger(&mut self, p: u64) -> NvidiaResult<Option<Arc<Account>>> {
        let Some(grown) = &mut self.grown else {
            return Ok(None);
        };
        let attach = engine_failed("engine-attach-ledger");
        let granule = grown.maps.first().map_or(0, GrowableBuffer::granule);
        let own = std::iter::once((&grown.card, &mut grown.maps));
        let others = grown.others.iter_mut();
        let others = others.map(|other| (&other.card, &mut other.maps));
        let mut accounts = Vec::new();
        for (card, maps) in own.chain(others) {
            let account = card.ledger().account(p, granule as u64);
            let account = Arc::new(account.map_err(refused)?);
            for map in maps {
                map.attach_account(Arc::clone(&account))
                    .map_err(|error| attach(error.into()))?;
            }
            accounts.push(account);
        }
        self.span.attach(&accounts).map_err(attach)?;
        let first = accounts.first().cloned();
        grown.accounts = accounts;
        Ok(first)
    }

    /// The pieces of a block of all cards.
    fn kv_image_bytes(&self, blocks: usize) -> u64 {
        blocks as u64 * self.pool_block_size() as u64 * self.group_ranks().unwrap_or(1) as u64
    }

    /// The cache is one arena of whole blocks, and no layer has one of its own ([`StepEngine::cached_layers`]).
    fn kv_block_bytes(&self) -> (u64, u64) {
        (self.pool_block_size() as u64, 0)
    }

    fn moves_prefixes_alone(&self) -> bool {
        !self.images.is_empty()
    }

    fn discard_imported_state(&mut self, seat: usize) -> Result<(), EngineError> {
        if let NanoCards::Tensors(group) = &mut self.span {
            group.discard_imported_state(seat)?;
        }
        Ok(())
    }

    fn image_engine(&self) -> u32 {
        tenta_pool_runtime::transfer::ENGINE_GDP
    }

    fn card_transfers(&mut self) -> Option<CardLenders<'_>> {
        let blocks = u32::try_from(self.limits.pool_blocks).ok()?;
        let block_bytes = self.pool_block_size() as u64;
        let cards = self.images.iter_mut().zip(self.span.image_cards());
        let lend = |(transfer, (card, compute, cache))| CardLender {
            transfer,
            card,
            compute,
            resolve: NvidiaResolve {
                pools: vec![cache],
                block_bytes,
                arena_block_bytes: Vec::new(),
                resident: blocks,
                store: None,
                pages: Vec::new(),
                mapped: blocks,
                disk: None,
            },
        };
        CardLenders::of(cards.map(lend).collect())
    }

    /// The copies run behind the zeros of a record that is taken now.
    fn take_state_page_spots(&self, slot: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        self.acquire_state(slot)?;
        self.span.record_spots(slot)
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

    /// The seats share the room for the rows of two calls, whatever the lanes.
    fn enable_verify(&mut self, lanes: usize) -> Result<(), EngineError> {
        self.span.tries(lanes > 0)
    }

    /// A run of one token is a step of its seat, which keeps it at once.
    fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        self.answered = Answered::Nothing;
        let mut own = Vec::with_capacity(runs.len());
        for run in runs {
            let (seat, position) = (run.slot as usize, run.first as usize);
            self.stand(seat, position)?;
            self.leaves(seat, position, run.tokens.len(), false);
            own.push(SpanRun {
                seat,
                position,
                tokens: &run.tokens,
            });
        }
        self.picks = self.span.verify(&own)?;
        self.answered = Answered::Rows(self.picks.len());
        self.sees_runs(&own);
        let steps = own.iter().filter(|run| run.tokens.len() == 1);
        let steps: Vec<_> = steps.map(|run| (run.seat, 1)).collect();
        self.keep(&steps)
    }

    fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError> {
        let commits = commits.iter().map(|&(slot, kept)| (slot as usize, kept));
        self.keep(&commits.collect::<Vec<_>>())
    }

    fn cancel_verify(&mut self, slot: u32) {
        self.span.drop_run(slot as usize);
        self.forgets_seat(slot as usize);
    }

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: DFlashEncoding,
        _image: &[u8],
    ) -> Result<(), EngineError> {
        Err(no_road("DFlash drafter"))
    }

    fn attach_head(&mut self, head: &NanoMtpHead, image: &[u8]) -> Result<(), EngineError> {
        self.span.attach_head(head, image)
    }

    fn detach_dflash(&mut self) {
        for seat in 0..self.rows.len() {
            self.begins_drafting(seat);
        }
        // a stage that fails here has failed its span, and the next word that needs it says so
        let _ = self.span.detach_head();
    }

    fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        self.drafts_behind(slot, positions)
    }

    fn dflash_block(&self) -> usize {
        if self.span.has_head() {
            self.most_drafts()
        } else {
            0
        }
    }

    /// The seat's blocks have the head's rows of its positions. The readout of the last one is not known.
    fn dflash_start_at(&mut self, slot: usize, position: usize) {
        self.starts_at(slot, position);
    }

    fn dflash_release(&mut self, slot: usize) {
        self.begins_drafting(slot);
        self.span.give_ring(slot);
    }

    fn dflash_let_go(&mut self, slot: usize) {
        self.lets_go(slot);
    }

    fn dflash_take_in(&mut self, slot: usize) {
        self.begins_drafting(slot);
    }

    /// The first ask of a round drafts for the other seats in the same passes.
    fn dflash_drafts_one_seat_a_pass(&self) -> bool {
        false
    }

    fn dflash_draft(
        &mut self,
        seat: u32,
        anchor: u32,
        want: usize,
        held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        self.drafts(seat as usize, anchor, want, held)
    }
}

#[cfg(test)]
mod tests;
