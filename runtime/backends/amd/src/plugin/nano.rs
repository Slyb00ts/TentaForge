// =============================================================================
// File: nano.rs
// Description: The owner of a NemoChonk Nano target on a pair of R9700s: what a load of it may ask for, the memory it is admitted under, and the seats it steps.
// Example: let mut load = NanoLoad::open(cards, &context, &address, &metadata, (&policy, &pools), &plan)?; load.put(COMPONENT_WEIGHTS, offset, bytes, &hash)?;
// =============================================================================

//! `ResidentEngine::Nano` is one engine over both cards (ADR-0016 amendment of 2026-12-22 on the resident Nano pair).
//! Its layers are not cut into stages and its cards are no ranks of the shared tensor group, so the model reports no
//! stages and every word that asks a card of a span or of a group for its part finds none here.
//!
//! What is served: profile `nemochonk-nano` under schedule class 7, two different R9700s in the order of group 25's
//! `span_tensor`, as many seats of up to the model's window as the cards have memory for, an FP8 E4M3 key/value cache that
//! the plan requires, prompts of several seats in one call that may stop behind a layer, steps of several seats, and one
//! step queued behind another with the picks made on the card. Everything else is refused by name: another count or kind
//! of cards, a span by layers, a member of a group across processes, emulated ranks, weights or cache outside the cards,
//! and a plan that requires arithmetic this engine does not have. A seat is not rewound. A
//! prefix handle may hold what one has read ([`snapshots`]), and a seat may wait in host memory ([`parked`]).
//! Where the plan names verify lanes and the steps read codes, seats run several tokens at once and keep as many as the host
//! says, and the model's own prediction head may stand beside the target ([`drafting`]).
//!
//! **A row that met a value that is no number** ends its seat and no other one: its vocabulary row is answered as `NaN`, its
//! pick as the record of no token, and so is every later one until the host empties the seat.
//!
//! A load is priced from its manifest before a queue is opened or a byte of a card is taken. Where the workspace runs under
//! one byte budget a card, all that the seats keep is drawn from it as they ask. The window is then as long as the budgets
//! of both cards hold for a lone seat, at most the workspace's, and the host serves what the pool reports. What a host asks
//! before a load is answered by [`placement`], from the same price.

use crate::kernels::chunk::{
    BatchStream, DEVICE_ALLOCATION_GRANULE_BYTES, DRIVER_HEADROOM_BYTES, KV_BLOCK_POSITIONS,
    KvPool, KvPoolSize, Placement, settle_card,
};
use crate::kernels::nemochonk::{
    BLOCK_POSITIONS, MOST_STEP_SEATS, NemochonkAllowance, NemochonkHolding, NemochonkQuote,
    NemochonkSeats, NemochonkTarget, NemochonkUpload, PAIR_CARDS, SeatPrompt, Shortage, StepAnswer,
    StepAsk, StepAsked, StepToken, VocabularyRows, WINDOW,
};
use crate::kernels::precision::{GroupExchange, ModelPrecision};
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::schedule::{
    CHAIN_SOURCE_NONE, ChainRefused, LedgerShare, RowAnswer, plain_speculative, pool_account,
};
use crate::kernels::working::CHUNK_TOKENS;
use crate::memory::{MappedPool, MemoryBuffer, PoolLedger, RetentionReport};
use crate::plugin::error::{AmdPluginRefusal, AmdPluginResult, device_refusal, load_refusal};
use crate::plugin::image_rows::ImageFeed;
use crate::submit::{DeviceMemory, NativeContext};
use drafting::Drafting;
use images::ImageRanks;
use parked::ParkedSeats;
use snapshots::HandlePages;
pub(crate) use snapshots::SNAPSHOT_GRID;
use std::collections::VecDeque;
use std::io;
use std::time::{Duration, Instant};
use tenta_core_types::ContentHash;
use tenta_core_types::encoding_code::{PLAN_BF16, PLAN_FP8_E4M3, PLAN_INT16, PLAN_Q8_BLOCKS};
use tenta_device::plugin::repr::{
    GreedyPickRepr, PrecisionRoleRepr as Role, SampledPickRepr, SamplingParamsRepr,
    SpeculativePickRepr, WorkspacePolicyRepr as Policy, precision_role as role,
};
use tenta_execution_artifact::{
    ExecutionManifest, NEMOCHONK_PROFILE_NAME, ResidentMetadataContext,
};
use tenta_pool_runtime::ChainedPick;

/// The most rows of one prompt block, of any seats.
pub const NANO_BLOCK_ROWS: usize = crate::kernels::nemochonk::UNIT_ROWS;
/// The rows of a lone prompt that run as one block where the pool leaves its memory idle, and as two of [`NANO_BLOCK_ROWS`]
/// where it does not.
pub const NANO_LONE_ROWS: usize = crate::kernels::nemochonk::LONE_ROWS;
/// The seats of a prompt call that may stop at a layer's end, each on a copy of its record.
pub const NANO_CUT_RUNS: usize = crate::kernels::nemochonk::CUT_RUNS;

/// The schedule class of the target, which only its own profile carries.
pub(crate) const PAIR_SCHEDULE_CLASS: u32 = 7;
/// Host memory a load leaves to the rest of the machine.
const HOST_RESERVE_BYTES: u64 = 2 << 30;
/// The host's blocks in one of the engine's.
const HOST_BLOCKS: usize = BLOCK_POSITIONS / KV_BLOCK_POSITIONS;

/// The encodings of the profile that this backend reads: FP32, BF16, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`,
/// `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ4_XS` and MXFP4 as their files store them. A file with another one is refused
/// by the tensor that has it.
const READ_ENCODINGS: [u32; 14] = [0, 1, 9, 3, 120, 4, 154, 156, 148, 150, 152, 158, 132, 180];

/// Whether the manifest is the target's.
pub(crate) fn is_nano(manifest: &ExecutionManifest) -> bool {
    manifest.profile.name == NEMOCHONK_PROFILE_NAME
}

/// What the load capability of the profile offers: its fixed encodings, its registered ones and its schedule class.
pub(crate) fn capability() -> (u64, [u64; 8], u64) {
    let (mut fixed, mut registry) = (0, [0; 8]);
    for code in READ_ENCODINGS {
        match tenta_core_types::encoding_code::registry_capability_bit(code) {
            Some((word, bit)) => registry[word] |= 1 << bit,
            None => fixed |= 1 << code,
        }
    }
    (fixed, registry, 1 << PAIR_SCHEDULE_CLASS)
}

/// The refusal of a word this engine has no road for. It has no effect.
pub(crate) fn nano_refused(what: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::StepRefused(format!("NemoChonk Nano has no {what}"))
}

/// [`nano_refused`] for a caller that answers an [`io::Error`]. It crosses as the same refusal.
pub(crate) fn nano_road(what: &str) -> io::Error {
    io::Error::other(nano_refused(what))
}

fn span_refused(why: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::SpanRefused(format!("NemoChonk Nano runs on two R9700 cards: {why}"))
}

/// Refuses every placement but a group of two whole cards, before a card is opened.
pub(crate) fn admit_ranks(ranks: usize) -> AmdPluginResult<()> {
    if ranks == PAIR_CARDS {
        return Ok(());
    }
    Err(span_refused(&format!("a group of {ranks} has no engine")))
}

/// The refusal of a span by layers, a member of a group across processes, or emulated ranks.
pub(crate) fn placement_refused(what: &str) -> AmdPluginRefusal {
    span_refused(&format!("{what} has no engine"))
}

/// The refusal of a question or a workspace this engine has no figure for.
fn unanswered(why: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::PlacementUnanswered(format!("NemoChonk Nano: {why}"))
}

/// Refuses a workspace of no seat, and a longer or an empty window than the model has.
fn admit_window(seats: u64, positions: u64) -> AmdPluginResult<()> {
    if seats == 0 {
        return Err(unanswered("a workspace of no seat"));
    }
    if !(1..=WINDOW as u64).contains(&positions) {
        return Err(unanswered(&format!(
            "a window of {positions} positions, and the model has 1 to {WINDOW}"
        )));
    }
    Ok(())
}

/// Refuses a workspace the engine does not serve. It reads the policy alone and allocates nothing.
pub(crate) fn admit_policy(policy: &Policy) -> AmdPluginResult<()> {
    admit_window(u64::from(policy.seats), policy.selected_context)?;
    let refuse = |why: String| Err(unanswered(&why));
    if policy.kv_in_host != 0 {
        return refuse("a key/value cache in host memory".to_owned());
    }
    if !matches!(
        policy.pool_kind,
        Policy::POOL_WHOLE | Policy::POOL_ONE_BUDGET
    ) {
        return refuse(format!(
            "a pool of kind {}, and the seats are cut whole or under the one byte budget",
            policy.pool_kind
        ));
    }
    Ok(())
}

/// What the engine computes under `plan`, and the answer to each of its entries.
///
/// The cache pair has to be asked for and required, since no other precision of it exists here and a reader of FP8
/// keys and values must not get them unasked. A prompt's linear projections read INT8 activations, a scale a stretch of 128 columns,
/// and a step's read INT16 ones, a scale a block of 32, each where the plan asks for it and the file allows it, which
/// [`settled`] says once the file is priced (ADR-0050 amendments of 2026-12-23 on Nano's prompt units and on its 16-bit
/// decode). Over the original release a prompt's activations may be one BF16 term instead (amendment of 2027-01-01). The rest of the arithmetic is the model's own. A preferred entry for anything else falls back to it and says so.
///
/// # Errors
///
/// A cache pair that is not required in FP8 E4M3, or a required entry this engine does not compute.
pub(crate) fn resolve_plan(plan: &[Role]) -> Result<(ModelPrecision, Vec<Role>), String> {
    let cache = |id: u32| {
        plan.iter().any(|entry| {
            entry.role == id
                && entry.requirement == Role::REQUIRED
                && entry.encoding == PLAN_FP8_E4M3
                && entry.parameters == [0; 4]
        })
    };
    if !cache(role::KV_CACHE_KEY) || !cache(role::KV_CACHE_VALUE) {
        return Err(
            "NemoChonk Nano holds its keys and values in FP8 E4M3 alone, and the plan has to require both"
                .to_owned(),
        );
    }
    let mut precision = ModelPrecision::native().map_err(|error| error.to_string())?;
    precision.cache = crate::kernels::catalogue::CacheStreams::FP8;
    precision.exchange = GroupExchange::F32;
    let rows = super::precision::capability_rows();
    let mut answers = Vec::with_capacity(plan.len());
    for entry in plan {
        let known = rows.iter().any(|row| row.role == entry.role);
        let same = Role::answer(
            entry,
            entry.encoding,
            entry.parameters,
            Role::REASON_HONOURED,
        );
        let answer = match entry.role {
            role::KV_CACHE_KEY | role::KV_CACHE_VALUE => Some(same),
            role::PROMPT_ACTIVATION if codes_a_prompt(entry) || rounds_a_prompt(entry) => {
                Some(same)
            }
            role::DECODE_ACTIVATION if codes_a_step(entry) => Some(same),
            role::POOL_ACCOUNTING => super::precision::names_one_budget(entry).then_some(same),
            role::PROMPT_PASS => {
                let asked = usize::try_from(entry.parameters[0]).unwrap_or(usize::MAX);
                let runs = crate::kernels::working::is_pass(asked)
                    && asked <= crate::kernels::working::longest_pass();
                if runs {
                    precision.pass = asked;
                }
                // Zero leaves the choice here.
                (runs || asked == 0).then(|| {
                    let pass = [precision.pass as u64, 0, 0, 0];
                    Role::answer(entry, Role::NATIVE, pass, Role::REASON_HONOURED)
                })
            }
            // The state matrices and what the cards exchange are binary32 already.
            role::RECURRENT_STATE | role::TENSOR_PARALLEL_EXCHANGE
                if entry.encoding == 0 && entry.parameters == [0; 4] =>
            {
                Some(same)
            }
            // Zero lanes are no room for a verify's rows, and any other count is the room there is.
            role::VERIFY_LANES => {
                (entry.encoding == Role::NATIVE && entry.parameters[1..] == [0; 3]).then_some(same)
            }
            // The host's memory that prefixes leave through ([`images`]): the host lends it, and no arithmetic changes.
            role::MOVE_POOL => {
                (entry.encoding == Role::NATIVE && entry.parameters[1..] == [0; 3]).then_some(same)
            }
            // These two have no spelling for none.
            role::KV_HOST_STORE | role::KV_DISK_STORE => None,
            role::LONE_DECODE_ROW | role::DELTA_RULE_PRODUCT => None,
            _ => (known && entry.encoding == Role::NATIVE && entry.parameters == [0; 4])
                .then_some(same),
        };
        if answer.is_none() && entry.requirement == Role::REQUIRED {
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
        answers.push(answer.unwrap_or_else(|| Role::answer(entry, Role::NATIVE, [0; 4], reason)));
    }
    Ok((precision, answers))
}

/// Whether an entry is the prompt's INT8 activations, a scale a stretch of 128 columns.
fn codes_a_prompt(entry: &Role) -> bool {
    entry.role == role::PROMPT_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_Q8_BLOCKS, [0; 4])
}

/// Whether an entry is the prompt's activations rounded to one BF16 term. Another count of terms is another composition.
fn rounds_a_prompt(entry: &Role) -> bool {
    entry.role == role::PROMPT_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_BF16, super::precision::SINGLE_TERM)
}

/// Whether an entry is a step's INT16 activations, a scale a block of 32.
fn codes_a_step(entry: &Role) -> bool {
    entry.role == role::DECODE_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_INT16, [0; 4])
}

/// Whether an entry asks for lanes that verify drafts. A plan that names none gets none.
fn verifies(entry: &Role) -> bool {
    entry.role == role::VERIFY_LANES && entry.parameters[0] > 0
}

/// The answers of [`resolve_plan`] for a load that runs its prompt on INT8 activations or on one BF16 term, and its steps on
/// INT16 ones, where `quote` says so. A file with a matrix of a type that has no such product, and a pair without room for the planes of
/// one, keep the exact products, as do steps [`asks_steps`] does not ask for. Only steps on codes verify drafts, where both
/// cards have room for the rows of one.
///
/// # Errors
///
/// Such a load under a plan that requires the codes or the lanes, with what it lacks for them.
fn settled(answers: Vec<Role>, quote: &NemochonkQuote) -> Result<Vec<Role>, String> {
    let [units, steps] = quote.allows().map_err(|error| error.to_string())?;
    let answers = answers.into_iter().map(|answer| {
        let (what, allowed) = match () {
            () if codes_a_prompt(&answer) && !quote.units() => ("INT8 prompt activations", units),
            () if rounds_a_prompt(&answer) && !quote.single() => ("BF16 prompt activations", false),
            () if codes_a_step(&answer) && !quote.coded() => ("INT16 decode activations", steps),
            () if verifies(&answer) && !quote.tries() => ("verify lanes", steps),
            () => return Ok(answer),
        };
        if answer.requirement == Role::REQUIRED {
            let why = if rounds_a_prompt(&answer) {
                "NemoChonk Nano rounds them only over the matrices of its original release, which this file does not hold"
            } else if !allowed {
                "NemoChonk Nano has no kernel of that kind for a matrix type in this file"
            } else if verifies(&answer) && !quote.coded() {
                "NemoChonk Nano verifies drafts only with INT16 decode steps, and this load runs exact ones"
            } else {
                "their working memory does not fit beside the weights and the seats on the two cards or in the host's \
                 memory"
            };
            return Err(format!("the plan requires {what}, but {why}"));
        }
        let reason = Role::REASON_NOT_COMPUTED;
        Ok(Role::answer(&answer, Role::NATIVE, [0; 4], reason))
    });
    answers.collect()
}

/// Whether the answers ask for steps on INT16 activations of this file. Where its BF16 matrices would stay in FP32 beside
/// them, neither the quality nor the rate of such a step is measured, so only a plan that requires them gets them (ADR-0050
/// amendment of 2026-12-23 on Nano's 16-bit decode).
fn asks_steps(answers: &[Role], manifest: &ExecutionManifest) -> AmdPluginResult<bool> {
    let Some(asked) = answers.iter().find(|answer| codes_a_step(answer)) else {
        return Ok(false);
    };
    if asked.requirement == Role::REQUIRED {
        return Ok(true);
    }
    let mixes = NemochonkQuote::mixes(manifest).map_err(|error| load_refusal(&error))?;
    Ok(!mixes)
}

/// The bytes a card's byte budget grants for the seats that are priced whole, in whole granules as the driver charges them.
fn seat_charge(held: &NemochonkHolding) -> u64 {
    held.seats
        .iter()
        .map(|bytes| bytes.next_multiple_of(DEVICE_ALLOCATION_GRANULE_BYTES))
        .sum()
}

/// The programs, the queues and the argument blocks a card's two runners allocate, one by one.
fn runner_allocations() -> Vec<u64> {
    let kind = DispatchRunner::kernarg_kind();
    let mut held = DispatchRunner::device_allocations(kind);
    held.extend(DispatchRunner::beside_allocations(kind));
    held.extend(DispatchRunner::chain_lane_allocations(kind).repeat(2));
    held
}

/// [`runner_allocations`] in whole granules.
fn runner_charge() -> u64 {
    runner_allocations()
        .iter()
        .map(|bytes| bytes.next_multiple_of(DEVICE_ALLOCATION_GRANULE_BYTES))
        .sum()
}

/// What is left of `free` card bytes once the driver, the other workspaces' promises and the runners have theirs.
fn card_room(free: u64, promised: u64, runner: u64) -> u64 {
    free.saturating_sub(DRIVER_HEADROOM_BYTES)
        .saturating_sub(promised)
        .saturating_sub(runner)
}

/// What a load may take of each card and of the host, read now.
fn allowance(cards: &[NativeContext], policy: &Policy) -> AmdPluginResult<NemochonkAllowance> {
    let rooms = cards.iter().map(|card| {
        // The driver gives a released model's memory back up to two seconds late, and a reading before that refuses a
        // load the card has room for.
        settle_card(card);
        let free = card
            .device_memory()
            .map_err(|error| device_refusal(&error))?
            .available();
        let promised = card.device_ledger().promised();
        Ok(card_room(free, promised, runner_charge()))
    });
    let host = super::tensor::host_memory_available().ok_or_else(|| {
        AmdPluginRefusal::LoadDoesNotFit(
            "NemoChonk Nano: the host's available memory could not be read".to_owned(),
        )
    })?;
    Ok(NemochonkAllowance {
        cards: rooms.collect::<AmdPluginResult<_>>()?,
        weights: (policy.weights_on_card_kind == Policy::WEIGHTS_AT_MOST)
            .then_some(policy.weights_on_card_value),
        host: host.saturating_sub(HOST_RESERVE_BYTES),
    })
}

/// Refuses cards that are not two different R9700s.
fn admit_cards(cards: &[(u32, u32)]) -> AmdPluginResult<()> {
    admit_ranks(cards.len())?;
    if cards[0].0 == cards[1].0 {
        return Err(span_refused("one card is named twice"));
    }
    cards
        .iter()
        .try_for_each(|&(card, target)| admit_target(card, target))
}

/// Refuses a card of another target than the R9700's.
fn admit_target(card: u32, target: u32) -> AmdPluginResult<()> {
    if target == crate::discovery::R9700_GFX_TARGET_VERSION {
        return Ok(());
    }
    Err(span_refused(&format!(
        "card {card} is of target {target}, on which the engine has not run"
    )))
}

/// The seats of a workspace, and how many of them the cards have to hold at their whole window: one under a byte budget,
/// from which the others take what is left.
fn counted(seats: u64, one_budget: bool) -> [usize; 2] {
    let count = usize::try_from(seats).unwrap_or(usize::MAX);
    [count, if one_budget { 1 } else { count }]
}

/// Prices the seats of the manifest's target ([`counted`]) in `room`, under a plan and its answers by [`resolve_plan`].
///
/// # Errors
///
/// A manifest of another schedule class or with a tensor the engine does not read, or the card or the host that is
/// short of room.
fn priced(
    manifest: &ExecutionManifest,
    room: &NemochonkAllowance,
    ([count, whole], positions): ([usize; 2], u64),
    (plan, answers): (&[Role], &[Role]),
) -> AmdPluginResult<NemochonkQuote> {
    if manifest.schedule_class != PAIR_SCHEDULE_CLASS {
        return Err(AmdPluginRefusal::ModelManifest(format!(
            "the {NEMOCHONK_PROFILE_NAME} profile runs under schedule class {PAIR_SCHEDULE_CLASS}, not {}",
            manifest.schedule_class
        )));
    }
    let cache = |entries: &[Role]| {
        let pair = |entry: &&Role| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE);
        entries.iter().filter(pair).copied().collect::<Vec<_>>()
    };
    let seat = NemochonkSeats {
        count,
        whole,
        positions: usize::try_from(positions).unwrap_or(usize::MAX),
        units: answers.iter().any(codes_a_prompt),
        coded: asks_steps(answers, manifest)?,
        tries: answers.iter().any(verifies),
        single: answers.iter().any(rounds_a_prompt),
        requested: &cache(plan),
        effective: &cache(answers),
    };
    NemochonkQuote::of(manifest, room, &seat).map_err(|error| load_refusal(&error))
}

/// The price of the seats with the longest window of at most `asked` positions of which one whole seat fits in `left`, what
/// each card's byte budget has free. A longer window never changes how the target is shared out over the cards: that is what the shortest seat gets.
///
/// # Errors
///
/// The refusal of the shortest window.
fn longest_seat(
    asked: u64,
    left: &[u64],
    price: impl Fn(u64) -> AmdPluginResult<NemochonkQuote>,
) -> AmdPluginResult<NemochonkQuote> {
    let step = CHUNK_TOKENS as u64;
    let least = price(asked.min(step))?;
    let held = |positions: u64| {
        price(positions).ok().filter(|quote| {
            let fits = |cards: Vec<NemochonkHolding>| {
                cards.len() == left.len()
                    && cards
                        .iter()
                        .zip(left)
                        .all(|(held, &left)| seat_charge(held) <= left)
            };
            quote.arranged_as(&least) && quote.cards().is_ok_and(fits)
        })
    };
    if asked <= step {
        return Ok(least);
    }
    if let Some(whole) = held(asked) {
        return Ok(whole);
    }
    // Steps the budgets hold, or one, and steps they do not hold.
    let (mut longest, mut quote, mut over) = (1, least.clone(), asked.div_ceil(step));
    while over - longest > 1 {
        let steps = longest.midpoint(over);
        match held(steps * step) {
            Some(longer) => (longest, quote) = (steps, longer),
            None => over = steps,
        }
    }
    Ok(quote)
}

/// What the pair holds beside the engine. It goes after the engine, whose queues use it.
struct Held {
    /// The seats' account of each card's byte budget. None for a workspace that runs under no budget.
    budgets: Vec<Option<PoolLedger>>,
    cards: Vec<NativeContext>,
    bytes: Vec<NemochonkHolding>,
    /// The first card's memory and the least budget, where the window was cut to it.
    fitted: Option<(DeviceMemory, u64)>,
    /// The rows of a prompt chunk the plan names.
    chunk: usize,
    /// Whether the load was priced with a prompt on one BF16 term, which is then what its target runs.
    single: bool,
}

/// A load whose memory is taken and whose weights are still arriving. Dropping it gives everything back.
pub(crate) struct NanoLoad {
    upload: NemochonkUpload,
    held: Held,
}

impl NanoLoad {
    /// Prices the target over `cards`, takes its memory and its metadata. A refusal before the first allocation leaves
    /// the cards as they were, and a later one gives back what was taken.
    ///
    /// # Errors
    ///
    /// Cards, a policy, a plan or a file the engine does not serve, by name; the card, the budget or the host that is
    /// short of memory; or a card's own refusal.
    pub(crate) fn open(
        cards: Vec<NativeContext>,
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        (policy, pools): (&Policy, &[u64]),
        plan: &[Role],
    ) -> AmdPluginResult<Self> {
        let named = cards
            .iter()
            .map(|card| (card.gpu_id(), card.gfx_target_version()))
            .collect::<Vec<_>>();
        admit_cards(&named)?;
        admit_policy(policy)?;
        let (precision, answers) =
            resolve_plan(plan).map_err(AmdPluginRefusal::PrecisionRefused)?;
        let manifest = context.manifest.ok_or_else(|| {
            AmdPluginRefusal::ModelManifest("a NemoChonk load without its manifest".to_owned())
        })?;
        let room = allowance(&cards, policy)?;
        let seats = counted(
            u64::from(policy.seats),
            policy.pool_kind == Policy::POOL_ONE_BUDGET,
        );
        let price = |positions| priced(manifest, &room, (seats, positions), (plan, &answers));
        let asked = policy.selected_context;
        let budgets = cards
            .iter()
            .enumerate()
            .map(|(rank, card)| {
                let own = pools.get(rank).copied().filter(|&own| own != 0);
                budget_of(card, policy, own.unwrap_or(policy.pool_value), plan)
            })
            .collect::<AmdPluginResult<Vec<_>>>()?;
        let left = budgets
            .iter()
            .map(|budget| budget.as_ref().map(PoolLedger::available));
        let (quote, fitted) = match left.collect::<Option<Vec<_>>>() {
            Some(left) => {
                let quote = longest_seat(asked, &left, price)?;
                let memory = cards.first().map(NativeContext::device_memory).transpose();
                let memory = memory.map_err(|error| device_refusal(&error))?;
                let cut = quote.window() < asked;
                (quote, memory.zip(left.into_iter().min()).filter(|_| cut))
            }
            None => (price(asked)?, None),
        };
        settled(answers, &quote).map_err(AmdPluginRefusal::PrecisionRefused)?;
        let bytes = quote.cards().map_err(|error| load_refusal(&error))?;
        for ((card, budget), held) in cards.iter().zip(&budgets).zip(&bytes) {
            let left = budget.as_ref().map_or(u64::MAX, PoolLedger::available);
            if seat_charge(held) > left {
                return Err(AmdPluginRefusal::LoadDoesNotFit(format!(
                    "NemoChonk Nano: a seat takes {} bytes of card {}'s byte budget, which has {left} left",
                    seat_charge(held),
                    card.gpu_id(),
                )));
            }
        }
        let runners = cards
            .iter()
            .map(|card| DispatchRunner::open_unprobed_on(card.clone()))
            .collect::<io::Result<Vec<_>>>()
            .map_err(|error| load_refusal(&error))?;
        let single = quote.single();
        let upload = NemochonkUpload::open(runners, context, address, metadata, quote, &budgets)
            .map_err(|error| load_refusal(&error))?;
        Ok(Self {
            upload,
            held: Held {
                budgets,
                cards,
                bytes,
                fitted,
                chunk: precision.pass,
                single,
            },
        })
    }

    /// Takes one chunk of the weights or the constants, which is checked against the manifest before it is placed.
    ///
    /// # Errors
    ///
    /// Bytes that are not the file's, or a card's failed write. The load is over after either.
    pub(crate) fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> AmdPluginResult<()> {
        self.upload
            .put(component, offset, bytes, hash)
            .map_err(|error| load_refusal(&error))
    }

    /// The bytes of the weights on both cards.
    pub(crate) fn weights(&self) -> u64 {
        self.held.bytes.iter().map(|held| held.weights).sum()
    }

    /// Binds the engine once every chunk arrived.
    ///
    /// # Errors
    ///
    /// Missing chunks, a vector that holds no numbers, or a card's refusal.
    pub(crate) fn finish(self) -> AmdPluginResult<NanoResidentPair> {
        let Self { upload, held } = self;
        Ok(NanoResidentPair {
            target: upload.finish().map_err(|error| load_refusal(&error))?,
            image: None,
            drafting: Drafting::default(),
            chained: VecDeque::new(),
            pages: HandlePages::of(PAIR_CARDS),
            parked: ParkedSeats::default(),
            keeps: false,
            images: ImageRanks::on(&held.cards),
            held,
        })
    }
}

/// The workspace's account of a card's byte budget, or none where it runs under no budget.
fn budget_of(
    card: &NativeContext,
    policy: &Policy,
    bytes: u64,
    plan: &[Role],
) -> AmdPluginResult<Option<PoolLedger>> {
    if policy.pool_kind != Policy::POOL_ONE_BUDGET {
        return Ok(None);
    }
    let free = card
        .device_memory()
        .map_err(|error| device_refusal(&error))?
        .available();
    pool_account(
        (card.device_ledger(), card.parked_credits()),
        Some(bytes),
        free,
        LedgerShare {
            card: true,
            cap: super::precision::account_cap_of(plan),
        },
        DEVICE_ALLOCATION_GRANULE_BYTES,
    )
    .map(Some)
    .map_err(|error| load_refusal(&error))
}

/// A resident target with its seats, and everything both cards hold for it. The engine waits for its last launch when it is
/// dropped, before the accounts and the cards go.
pub struct NanoResidentPair {
    /// The copies of prefixes between the cards and host memory. Their queues go before what they write.
    images: ImageRanks,
    target: NemochonkTarget,
    /// The prediction head's image on the last card, which the target reads.
    image: Option<MemoryBuffer>,
    drafting: Drafting,
    /// Which rows of each step under way ask for a sampled pick.
    chained: VecDeque<Vec<bool>>,
    /// The seats' records that prefix handles hold.
    pages: HandlePages,
    /// The seats that wait in host memory.
    parked: ParkedSeats,
    /// Whether the host may ask for the state inside a prompt's last pass.
    keeps: bool,
    held: Held,
}

/// The next tokens of a seat's prompt.
#[derive(Clone, Copy)]
pub(crate) struct NanoChunk<'a> {
    pub(crate) seat: usize,
    pub(crate) first: u64,
    pub(crate) tokens: &'a [u32],
    /// Whether the last token's vocabulary row is asked for.
    pub(crate) last: bool,
    /// Where the prompt it belongs to ends, if the host said so.
    pub(crate) prompt_end: Option<usize>,
}

/// The position inside a prompt whose state a snapshot takes, from the prompt's end.
fn kept_in(prompt_end: usize) -> Option<usize> {
    let kept = tenta_schedule::nemochonk::kept_snapshot(prompt_end as u64);
    kept.map(|kept| kept as usize)
}

/// The next token of a seat and its position.
#[derive(Clone, Copy)]
pub(crate) struct NanoStep {
    pub(crate) seat: usize,
    pub(crate) position: u64,
    pub(crate) token: u32,
}

impl NanoStep {
    /// The steps of a word, `(slot, token, position)` each, on their seats.
    pub(crate) fn of(steps: &[(u32, u32, u64)], seats: &[usize]) -> Vec<Self> {
        let steps = steps.iter().zip(seats);
        let step = |(&(_, token, position), &seat): (&(u32, u32, u64), &usize)| Self {
            seat,
            position,
            token,
        };
        steps.map(step).collect()
    }
}

impl NanoResidentPair {
    /// Whether prompts run on INT8 activations.
    pub(crate) fn codes_prompt(&self) -> bool {
        self.target.codes_prompt()
    }

    /// Whether prompts run on activations of one BF16 term.
    pub(crate) fn single_prompt(&self) -> bool {
        self.held.single
    }

    /// Whether steps run on INT16 activations.
    pub(crate) fn codes_steps(&self) -> bool {
        self.target.codes_steps()
    }

    /// How many seats one verify takes, none where its rows have no room.
    pub(crate) fn verify_lanes(&self) -> usize {
        let (seats, _) = self.target.shape();
        if self.target.may_try() {
            seats.min(MOST_STEP_SEATS)
        } else {
            0
        }
    }

    /// Whether a step may go behind one that is under way.
    pub(crate) fn chains(&self) -> bool {
        self.target.chains()
    }

    /// The chunks of a lone prompt that run as one block, and the most rows of one: a block on the matrix units reads each
    /// picked expert once, and few rows already pick most of them. The exact products have no wider block.
    pub(crate) fn joined_prompt_words(&self) -> Option<(usize, usize)> {
        let (word, most) = (self.held.chunk, self.target.lone_rows());
        (most > word).then_some((word, most))
    }

    /// The positions a seat holds.
    pub(crate) fn position(&self, seat: usize) -> u64 {
        self.target.position(seat) as u64
    }

    /// Refuses a run of tokens a seat cannot take from `first`, with no effect. A run goes on where the seat stands, or
    /// starts at zero over whatever the seat holds.
    ///
    /// # Errors
    ///
    /// Another first position, no tokens, more than the window has room for, a token outside the vocabulary, or a seat
    /// whose last verify waits for its commit. An engine that broke off answers that it is lost.
    pub(crate) fn admit(&self, seat: usize, first: u64, tokens: &[u32]) -> AmdPluginResult<()> {
        if self.target.failed() {
            return Err(AmdPluginRefusal::SpannedModelFenced(
                "NemoChonk Nano broke off inside a pass and has to be loaded again".to_owned(),
            ));
        }
        admit_first(first, self.position(seat))?;
        if first > 0 && self.target.waits(seat) {
            return Err(AmdPluginRefusal::StepRefused(format!(
                "the last rows of seat {seat} wait for their commit"
            )));
        }
        self.target
            .admit_at(usize::try_from(first).unwrap_or(usize::MAX), tokens)
            .map_err(|error| AmdPluginRefusal::StepRefused(error.to_string()))
    }

    /// Runs the tokens of one seat from `first` and writes the last one's vocabulary row where `row` asks for it. `lone`
    /// runs one token as a step.
    ///
    /// # Errors
    ///
    /// As [`Self::step`].
    pub(crate) fn run(
        &mut self,
        (seat, first): (usize, u64),
        tokens: &[u32],
        row: Option<&mut [f32]>,
        lone: bool,
    ) -> AmdPluginResult<Duration> {
        if let [token] = *tokens
            && lone
            && let Some(row) = row
        {
            let step = NanoStep {
                seat,
                position: first,
                token,
            };
            return self.step(&[step], &mut [RowAnswer::Row(row)]);
        }
        let last = row.is_some();
        let chunk = NanoChunk {
            seat,
            first,
            tokens,
            last,
            prompt_end: None,
        };
        let ran = self.prompt(&[chunk], None)?;
        let (rows, took) = ran.ok_or_else(|| nano_refused("stop in a prompt nobody waits for"))?;
        if let Some(row) = row {
            put_row(row, rows.first().and_then(Option::as_deref))?;
        }
        Ok(took)
    }

    /// Consumes the next tokens of several different seats' prompts in one call and answers each one's last vocabulary row,
    /// where it is asked for and the seat met no value that is no number. Where the call may take `left` and that is over
    /// behind a layer, the answer is none and no seat has moved: the same call goes on from there. Another word for one of its
    /// seats drops it.
    ///
    /// # Errors
    ///
    /// As [`Self::step`].
    pub(crate) fn prompt(
        &mut self,
        chunks: &[NanoChunk<'_>],
        left: Option<Duration>,
    ) -> AmdPluginResult<Option<(VocabularyRows, Duration)>> {
        for chunk in chunks {
            self.admit(chunk.seat, chunk.first, chunk.tokens)?;
        }
        // Rows of a verify lie where a block writes. Those of a seat that starts over are dropped.
        let restarts = |seat| { chunks.iter() }.any(|chunk| chunk.seat == seat && chunk.first == 0);
        if self.target.tries_wait(restarts) {
            return Err(AmdPluginRefusal::StepInFlight(
                "a-verify-waits-for-its-commit",
            ));
        }
        let began = Instant::now();
        for chunk in chunks {
            self.start_at(chunk.seat, chunk.first)?;
        }
        for chunk in chunks {
            self.store_owed(chunk.seat)?;
        }
        let places = self.drafting.opens_call(&self.target, chunks);
        let runs = chunks.iter().zip(&places).map(|(chunk, place)| SeatPrompt {
            seat: chunk.seat,
            tokens: chunk.tokens,
            last: chunk.last,
            left: place.left,
            before: place.before.as_ref(),
            kept: chunk.prompt_end.filter(|_| self.keeps).and_then(kept_in),
        });
        let runs = runs.collect::<Vec<_>>();
        let rows = self.target.prompt(&runs, left).map_err(|error| {
            self.drafting.drop_call(runs[0].seat);
            self.refusal(&error)
        })?;
        if rows.is_some() {
            self.drafting.ends_call();
        }
        Ok(rows.map(|rows| (rows, began.elapsed())))
    }

    /// Consumes the next token of each of several different seats and answers their rows as asked. All seats move or none.
    ///
    /// # Errors
    ///
    /// A seat that stands elsewhere, a token or a position the target does not have, or a pool without room for one: refused
    /// with no seat moved. Any later error ends the engine: its layers may stand at different positions.
    pub(crate) fn step(
        &mut self,
        steps: &[NanoStep],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<Duration> {
        let mut rows = Vec::with_capacity(steps.len());
        for (step, answer) in steps.iter().zip(answers.iter()) {
            self.admit(step.seat, step.position, &[step.token])?;
            rows.push(StepAsked {
                seat: step.seat,
                token: StepToken::Given(step.token),
                ask: match answer {
                    RowAnswer::Row(_) => StepAsk::Row,
                    RowAnswer::Pick(_) => StepAsk::Greedy,
                    RowAnswer::Sampled(params, _) => StepAsk::Sampled(*params),
                    RowAnswer::Speculative(..) => {
                        return Err(nano_refused("step that judges a proposal"));
                    }
                },
                left: None,
            });
        }
        if rows.len() != answers.len() || rows.len() != steps.len() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a step of another count of answers than seats",
            ));
        }
        let began = Instant::now();
        for step in steps {
            self.start_at(step.seat, step.position)?;
        }
        let placed = self.drafting.step(&self.target, &mut rows);
        let answered = self.target.step(&rows);
        let answered = answered.map_err(|error| self.refusal(&error))?;
        self.drafting.stepped(placed, &answered);
        for (into, answer) in answers.iter_mut().zip(answered) {
            put(into, answer)?;
        }
        Ok(began.elapsed())
    }

    /// Queues a step behind the ones under way. `sources` names the row of the step before whose pick a row goes on from, and
    /// `draws` what a sampled pick is drawn under, where a row asks for one instead of the greedy pick.
    ///
    /// # Errors
    ///
    /// [`ChainRefused::Refused`] with no effect for a step that has to run alone, [`ChainRefused::Failed`] for one that broke
    /// off, which ends the engine.
    pub(crate) fn chain(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        sources: &[u32],
        draws: &[Option<SamplingParamsRepr>],
    ) -> Result<(), ChainRefused> {
        let steps = tokens.iter().zip(streams).zip(sources.iter().zip(draws));
        // A row under a soft cap is drawn by the host.
        if draws.iter().flatten().any(|params| params.soft_cap != 0.) {
            return Err(ChainRefused::Refused(io::Error::other(
                "a queued draw under a soft cap",
            )));
        }
        let mut rows = Vec::with_capacity(tokens.len());
        for ((&token, stream), (&source, draw)) in steps {
            let seat = stream.region as usize;
            if self.position(seat) != u64::from(stream.position) {
                return Err(ChainRefused::Refused(io::Error::other(
                    "a queued step elsewhere than where its seat will stand",
                )));
            }
            rows.push(StepAsked {
                seat,
                token: match source {
                    CHAIN_SOURCE_NONE => StepToken::Given(token),
                    row => StepToken::Picked(row as usize),
                },
                ask: draw.map_or(StepAsk::Greedy, StepAsk::Sampled),
                left: None,
            });
        }
        let placed = self.drafting.step(&self.target, &mut rows);
        if let Err(error) = self.target.start(&rows) {
            return Err(if self.target.failed() {
                ChainRefused::Failed(error)
            } else {
                ChainRefused::Refused(error)
            });
        }
        let sampled = draws.iter().map(Option::is_some);
        self.chained.push_back(sampled.collect());
        self.drafting.queued(placed);
        Ok(())
    }

    /// Waits for the oldest queued step and answers its picks, and how long the cards had it.
    ///
    /// # Errors
    ///
    /// No step, or a card's failure, which ends the engine.
    pub(crate) fn complete_chained(&mut self) -> io::Result<(Vec<ChainedPick>, Duration)> {
        let kinds = self.chained.pop_front().unwrap_or_default();
        let (answers, took) = self.target.finish()?;
        self.drafting.landed(&answers);
        let picks = answers
            .into_iter()
            .zip(kinds)
            .map(|(answer, sampled)| match answer {
                StepAnswer::Greedy(pick) => Ok(ChainedPick::Greedy(pick)),
                StepAnswer::Sampled(pick) => Ok(ChainedPick::Sampled(pick)),
                StepAnswer::NoNumber => Ok(tenta_pool_runtime::tickets::no_token_record(sampled)),
                StepAnswer::Row(_) | StepAnswer::Judged(_) => Err(io::Error::other(
                    "a queued step answered more than its pick",
                )),
            });
        Ok((picks.collect::<io::Result<_>>()?, took))
    }

    /// The steps queued and not completed.
    pub(crate) fn chained_in_flight(&self) -> usize {
        self.target.under_way()
    }

    /// Whether the cards have run the queued step `at` places behind the oldest one.
    ///
    /// # Errors
    ///
    /// A signal that cannot be read.
    pub(crate) fn chained_done(&self, at: usize) -> io::Result<bool> {
        self.target.done(at + 1)
    }

    /// The refusal of a word the target did not run, or the loss of a target that broke off inside it.
    fn refusal(&self, error: &io::Error) -> AmdPluginRefusal {
        if self.target.failed() {
            return lost(error);
        }
        match error.kind() {
            io::ErrorKind::OutOfMemory => AmdPluginRefusal::PoolRoomShort(error.to_string()),
            _ => AmdPluginRefusal::StepRefused(error.to_string()),
        }
    }

    // ---- the seats -------------------------------------------------------------------------------

    /// Empties an admitted seat that starts over.
    fn start_at(&mut self, seat: usize, first: u64) -> AmdPluginResult<()> {
        if first == self.position(seat) {
            return Ok(());
        }
        self.empty(seat).map(|_| ())
    }

    /// Gives a seat its record. The answer is the bytes of one where the cards have no room for it, with nothing taken.
    ///
    /// # Errors
    ///
    /// A card's refusal. So for the words below.
    pub(crate) fn acquire(&mut self, seat: usize) -> AmdPluginResult<Option<u64>> {
        let given = self.target.acquire(seat);
        let given = given.map_err(|error| self.refusal(&error))?;
        Ok((!given).then(|| self.target.record_supply().1))
    }

    /// Promises a seat the blocks of its first `positions` positions, no more than its window, which is all a prompt's padding
    /// may ask for beyond. The answer is the blocks of the host's size it lacks and those there are for it, with nothing
    /// taken: also where it would take the idle records of `waiting` requests that hold no seat.
    pub(crate) fn reserve(
        &mut self,
        seat: usize,
        positions: usize,
        waiting: usize,
    ) -> AmdPluginResult<Option<(usize, usize)>> {
        let short = self.target.promise(seat, positions, waiting);
        let short = short.map_err(|error| self.refusal(&error))?;
        Ok(short.map(|Shortage { wanted, free }| (wanted * HOST_BLOCKS, free * HOST_BLOCKS)))
    }

    /// Empties a seat for another request and answers the blocks of the host's size that went. It keeps those it is promised.
    pub(crate) fn empty(&mut self, seat: usize) -> AmdPluginResult<usize> {
        let given = self.target.reset(seat);
        let given = given.map_err(|error| self.refusal(&error))?;
        self.drafting.forget(seat);
        Ok(given * HOST_BLOCKS)
    }

    /// Takes a seat's record and all its blocks back.
    pub(crate) fn retire(&mut self, seat: usize) -> AmdPluginResult<()> {
        let given = self.target.retire(seat);
        given.map_err(|error| self.refusal(&error))?;
        self.drafting.begin(seat);
        Ok(())
    }

    /// Whether the target writes the image rows of a vision tower into a prompt.
    pub(crate) fn writes_rows(&self) -> bool {
        self.target.writes_rows()
    }

    /// Places the image rows of a prompt word, `hidden` values each, for the calls of [`Self::prompt`] until
    /// [`Self::clear_rows`].
    ///
    /// # Errors
    ///
    /// A feed of fewer rows than its plan.
    pub(crate) fn place_rows(&mut self, feed: &ImageFeed, hidden: usize) -> AmdPluginResult<()> {
        for seat in &feed.seats {
            let mut rows = seat.rows.as_slice();
            for segment in &seat.plan.segments {
                let own = rows.split_at_checked(segment.count * hidden);
                let (own, behind) = own.ok_or(AmdPluginRefusal::MalformedStepPayload(
                    "an image feed holds fewer rows than its plan",
                ))?;
                let first = seat.first + segment.offset;
                self.target.place_rows(seat.slot as usize, first, own);
                rows = behind;
            }
        }
        Ok(())
    }

    /// Drops the rows [`Self::place_rows`] placed.
    pub(crate) fn clear_rows(&mut self) {
        self.target.clear_rows();
    }

    /// Drops the prompt call that stopped, if the seat is one of its.
    pub(crate) fn drop_stopped(&mut self, seat: usize) {
        self.target.lapse(seat);
        self.drafting.drop_call(seat);
    }

    /// Gives idle memory back where another workspace shares a card.
    pub(crate) fn trim(&mut self) -> AmdPluginResult<()> {
        let trimmed = self.target.trim();
        trimmed.map_err(|error| self.refusal(&error))
    }

    /// The seats that could be given a record now, and the bytes of one over both cards.
    pub(crate) fn record_supply(&self) -> (usize, u64) {
        self.target.record_supply()
    }

    /// The blocks of the host's size a seat has.
    pub(crate) fn held_blocks(&self, seat: usize) -> usize {
        self.target.held_blocks(seat) * HOST_BLOCKS
    }

    /// The pool as the operator's line reads it: what a lone seat could have, and what a seat could take now.
    pub(crate) fn kv_pool(&self) -> KvPool {
        let [most, free] = self.target.blocks().map(|blocks| blocks * HOST_BLOCKS);
        KvPool::reported(
            most,
            free.min(most),
            self.held.bytes.iter().flat_map(|held| held.seats).sum(),
            self.held.fitted.map(|(memory, _)| memory),
            if self.one_budget() {
                KvPoolSize::FitDevice
            } else {
                KvPoolSize::Whole
            },
            self.held.fitted.map(|(_, budget)| budget),
        )
    }

    /// Each card with the bytes of its budget the seats have mapped, or none under no budget.
    pub(crate) fn budgets(&self) -> impl Iterator<Item = (Option<u64>, &NativeContext)> {
        let mapped =
            |budget: &Option<PoolLedger>| budget.as_ref().map(|budget| budget.own_mapped());
        self.held.budgets.iter().map(mapped).zip(&self.held.cards)
    }

    /// Whether the seats draw what they keep from the one byte budget.
    pub(crate) fn one_budget(&self) -> bool {
        self.held.budgets.iter().all(Option::is_some)
    }

    /// Where each card's share lies, off its ledger, in rank order.
    ///
    /// # Errors
    ///
    /// A card's refusal to answer its memory.
    pub(crate) fn placements(&self) -> io::Result<Vec<(u32, Placement, RetentionReport)>> {
        let shares = self.budgets().zip(&self.held.bytes);
        shares
            .map(|((mapped, card), held)| {
                let resident = card.resident();
                let seats = mapped.unwrap_or_else(|| held.seats.iter().sum::<u64>());
                let plan = Placement::reported(
                    card.opened_with(),
                    card.device_memory()?.available(),
                    held.weights,
                    held.weights,
                    0,
                    &[&[MappedPool(seats)]],
                    resident.on_the_card(),
                    resident.in_host_memory(),
                );
                Ok((card.gpu_id(), plan, card.retention_report()))
            })
            .collect()
    }
}

/// Fences a model whose engine broke off inside the word that answered `answer`: from then on every word is refused.
pub(crate) fn fencing<T>(
    fenced: &mut Option<String>,
    answer: AmdPluginResult<T>,
) -> AmdPluginResult<T> {
    if let Err(AmdPluginRefusal::SpannedModelFenced(cause)) = &answer {
        fenced.get_or_insert_with(|| cause.clone());
    }
    answer
}

/// Refuses a run that neither goes on where the seat stands nor starts over.
fn admit_first(first: u64, position: u64) -> AmdPluginResult<()> {
    if first == 0 || first == position {
        return Ok(());
    }
    Err(AmdPluginRefusal::StepRefused(format!(
        "NemoChonk Nano: a run from position {first} on a seat that holds {position}: its recurrence goes on where it \
         stands or starts again at zero"
    )))
}

/// Writes a vocabulary row, or `NaN` for one that met a value that is no number.
fn put_row(into: &mut [f32], row: Option<&[f32]>) -> AmdPluginResult<()> {
    match row {
        None => into.fill(f32::NAN),
        Some(row) if row.len() == into.len() => into.copy_from_slice(row),
        Some(_) => {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a row that is not the vocabulary's width",
            ));
        }
    }
    Ok(())
}

/// Writes what a prompt call answered for a chunk that decides: its vocabulary row, or the greedy pick of one.
pub(crate) fn put_prompt(into: &mut RowAnswer<'_>, row: Option<&[f32]>) -> AmdPluginResult<()> {
    match into {
        RowAnswer::Row(into) => put_row(into, row),
        RowAnswer::Pick(into) => {
            **into = GreedyPickRepr::of_row(row.unwrap_or(&[f32::NAN]));
            Ok(())
        }
        RowAnswer::Sampled(..) | RowAnswer::Speculative(..) => Err(
            AmdPluginRefusal::MalformedStepPayload("a prompt chunk answers no sampled pick"),
        ),
    }
}

/// Writes what a step answered where the word asked for it.
fn put(into: &mut RowAnswer<'_>, answer: StepAnswer) -> AmdPluginResult<()> {
    match (into, answer) {
        (RowAnswer::Row(into), StepAnswer::Row(row)) => return put_row(into, Some(&row)),
        (RowAnswer::Row(into), StepAnswer::NoNumber) => return put_row(into, None),
        (RowAnswer::Pick(into), StepAnswer::Greedy(pick)) => **into = pick,
        (RowAnswer::Pick(into), StepAnswer::NoNumber) => {
            **into = GreedyPickRepr::of_row(&[f32::NAN]);
        }
        (RowAnswer::Sampled(_, into), StepAnswer::Sampled(pick)) => **into = pick,
        (RowAnswer::Sampled(params, into), StepAnswer::NoNumber) => {
            **into = SampledPickRepr::of_row(&[f32::NAN], params);
        }
        (RowAnswer::Speculative(_, _, into), StepAnswer::Judged(pick)) => **into = pick,
        (RowAnswer::Speculative(_, _, into), StepAnswer::Sampled(pick)) => {
            **into = plain_speculative(pick);
        }
        (RowAnswer::Speculative(params, _, into), StepAnswer::NoNumber) => {
            **into = SpeculativePickRepr::of_row(&[f32::NAN], params, None);
        }
        _ => {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a step answered another kind than the word asked for",
            ));
        }
    }
    Ok(())
}

/// A pass that broke off after it was admitted. The model answers nothing until it is loaded again.
fn lost(error: &io::Error) -> AmdPluginRefusal {
    AmdPluginRefusal::SpannedModelFenced(error.to_string())
}

mod drafting;
mod images;
mod parked;
pub(crate) mod placement;
mod snapshots;

#[cfg(test)]
pub(super) mod tests;
