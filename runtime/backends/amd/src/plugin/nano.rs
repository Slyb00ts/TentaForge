// =============================================================================
// File: nano.rs
// Description: The owner of a NemoChonk Nano target on a pair of R9700s: what a load of it may ask for, the memory it is admitted under, and the seat it steps.
// Example: let mut load = NanoLoad::open(cards, &context, &address, &metadata, &policy, &plan)?; load.put(COMPONENT_WEIGHTS, offset, bytes, &hash)?;
// =============================================================================

//! `ResidentEngine::Nano` is one engine over both cards (ADR-0016 amendment of 2026-12-22 on the resident Nano pair).
//! Its layers are not cut into stages and its cards are no ranks of the shared tensor group, so the model reports no
//! stages and every word that asks a card of a span or of a group for its part finds none here.
//!
//! What is served: profile `nemochonk-nano` under schedule class 7, two different R9700s in the order of group 25's
//! `span_tensor`, one seat of up to the model's window, an FP8 E4M3 key/value cache that the plan requires, prompts and
//! one-token steps. Everything else is refused by name: another count or kind of cards, a span by layers, a member of
//! a group across processes, emulated ranks, weights or cache outside the cards, and a plan that requires arithmetic
//! this engine does not have. A seat is not rewound, copied, parked, verified or given images.
//!
//! A load is priced from its manifest before a queue is opened or a byte of a card is taken. The seat is a record of
//! the card's byte budget where the workspace runs under one, granted before its buffers exist. It is then as long as
//! the budgets of both cards hold, at most the workspace's window, and the host serves what the pool reports.
//! What a host asks before a load is answered by [`placement`], from the same price.

use crate::kernels::chunk::{
    DEVICE_ALLOCATION_GRANULE_BYTES, DRIVER_HEADROOM_BYTES, KV_BLOCK_POSITIONS, KvPool, KvPoolSize,
    Placement, settle_card,
};
use crate::kernels::nemochonk::{
    NemochonkAllowance, NemochonkHolding, NemochonkQuote, NemochonkSeat, NemochonkTarget,
    NemochonkUpload, PAIR_CARDS, WINDOW,
};
use crate::kernels::precision::{GroupExchange, ModelPrecision};
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::schedule::{LedgerShare, pool_account};
use crate::kernels::working::CHUNK_TOKENS;
use crate::memory::{ChargedAs, PoolLedger, RetentionReport};
use crate::plugin::error::{AmdPluginRefusal, AmdPluginResult, device_refusal, load_refusal};
use crate::submit::{DeviceMemory, NativeContext};
use std::io;
use std::time::{Duration, Instant};
use tenta_core_types::ContentHash;
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_Q8_BLOCKS};
use tenta_device::plugin::repr::{
    PrecisionRoleRepr as Role, WorkspacePolicyRepr as Policy, precision_role as role,
};
use tenta_execution_artifact::{
    ExecutionManifest, NEMOCHONK_PROFILE_NAME, ResidentMetadataContext,
};

/// The schedule class of the target, which only its own profile carries.
pub(crate) const PAIR_SCHEDULE_CLASS: u32 = 7;
/// Host memory a load leaves to the rest of the machine.
const HOST_RESERVE_BYTES: u64 = 2 << 30;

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

/// Refuses more seats, or a longer or an empty window, than the engine serves.
fn admit_window(seats: u64, positions: u64) -> AmdPluginResult<()> {
    if seats > 1 {
        return Err(unanswered(&format!(
            "a workspace of {seats} seats, and this engine has one"
        )));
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
            "a pool of kind {}, and the seat is cut whole or under the one byte budget",
            policy.pool_kind
        ));
    }
    Ok(())
}

/// What the engine computes under `plan`, and the answer to each of its entries.
///
/// The cache pair has to be asked for and required, since no other precision of it exists here and a reader of FP8
/// keys and values must not get them unasked. A prompt's linear projections read INT8 activations, a scale a block of 32,
/// where the plan asks for it and the file allows it, which [`settled`] says once the file is priced (ADR-0050 amendment
/// of 2026-12-23 on Nano's prompt units). The rest of the arithmetic is the model's own. A preferred entry for anything
/// else falls back to it and says so.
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
            role::PROMPT_ACTIVATION if codes_a_prompt(entry) => Some(same),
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
            // These three have no spelling for none, and the lanes are never a plan's to size.
            role::KV_HOST_STORE | role::MOVE_POOL | role::KV_DISK_STORE | role::VERIFY_LANES => {
                None
            }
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

/// Whether an entry is the prompt's INT8 activations, a scale a block of 32.
fn codes_a_prompt(entry: &Role) -> bool {
    entry.role == role::PROMPT_ACTIVATION
        && (entry.encoding, entry.parameters) == (PLAN_Q8_BLOCKS, [0; 4])
}

/// The answers of [`resolve_plan`] for a load that runs its prompt on INT8 activations where `coded` says so. A file with
/// a matrix of another type than `Q8_0` or MXFP4 has no such product, and neither has a pair without room for its planes.
///
/// # Errors
///
/// Such a load under a plan that requires them.
fn settled(answers: Vec<Role>, coded: bool) -> Result<Vec<Role>, String> {
    let answers = answers.into_iter().map(|answer| {
        if coded || !codes_a_prompt(&answer) {
            return Ok(answer);
        }
        if answer.requirement == Role::REQUIRED {
            return Err(
                "the plan requires INT8 prompt activations, which NemoChonk Nano computes for a file of Q8_0 and MXFP4 \
                 matrices on a pair with room for a block of them"
                    .to_owned(),
            );
        }
        let reason = Role::REASON_NOT_COMPUTED;
        Ok(Role::answer(&answer, Role::NATIVE, [0; 4], reason))
    });
    answers.collect()
}

/// The bytes a card's byte budget grants for the seat: each buffer in whole granules, as the driver charges it.
fn seat_charge(held: &NemochonkHolding) -> u64 {
    held.seat
        .iter()
        .map(|bytes| bytes.next_multiple_of(DEVICE_ALLOCATION_GRANULE_BYTES))
        .sum()
}

/// The queue, the programs and the argument blocks a card's runner allocates, one by one.
fn runner_allocations(card: &NativeContext) -> Vec<u64> {
    let kind = DispatchRunner::kernarg_kind();
    DispatchRunner::device_allocations(card.profile().cwsr_size, kind)
}

/// [`runner_allocations`] in whole granules.
fn runner_charge(card: &NativeContext) -> u64 {
    runner_allocations(card)
        .iter()
        .map(|bytes| bytes.next_multiple_of(DEVICE_ALLOCATION_GRANULE_BYTES))
        .sum()
}

/// What is left of `free` card bytes once the driver, the other workspaces' promises and the runner have theirs.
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
        Ok(card_room(free, promised, runner_charge(card)))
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

/// Prices one seat of the manifest's target in `room`, under a plan and its answers by [`resolve_plan`].
///
/// # Errors
///
/// A manifest of another schedule class or with a tensor the engine does not read, or the card or the host that is
/// short of room.
fn priced(
    manifest: &ExecutionManifest,
    room: &NemochonkAllowance,
    positions: u64,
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
    let seat = NemochonkSeat {
        positions: usize::try_from(positions).unwrap_or(usize::MAX),
        units: answers.iter().any(codes_a_prompt),
        requested: &cache(plan),
        effective: &cache(answers),
    };
    NemochonkQuote::of(manifest, room, &seat).map_err(|error| load_refusal(&error))
}

/// The price of the longest seat of at most `asked` positions whose planes fit in `left`, what each card's byte budget has
/// free. A longer window never changes how the target is shared out over the cards: that is what the shortest seat gets.
///
/// # Errors
///
/// The refusal of the shortest seat.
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
    /// The seat's account of each card's byte budget. None for a workspace that runs under no budget.
    budgets: Vec<Option<PoolLedger>>,
    cards: Vec<NativeContext>,
    bytes: Vec<NemochonkHolding>,
    /// The first card's memory and the least budget a seat shorter than the workspace's window was cut to.
    fitted: Option<(DeviceMemory, u64)>,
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
        policy: &Policy,
        plan: &[Role],
    ) -> AmdPluginResult<Self> {
        let named = cards
            .iter()
            .map(|card| (card.gpu_id(), card.gfx_target_version()))
            .collect::<Vec<_>>();
        admit_cards(&named)?;
        admit_policy(policy)?;
        let (_, answers) = resolve_plan(plan).map_err(AmdPluginRefusal::PrecisionRefused)?;
        let manifest = context.manifest.ok_or_else(|| {
            AmdPluginRefusal::ModelManifest("a NemoChonk load without its manifest".to_owned())
        })?;
        let room = allowance(&cards, policy)?;
        let price = |positions| priced(manifest, &room, positions, (plan, &answers));
        let asked = policy.selected_context;
        let budgets = cards
            .iter()
            .map(|card| budget_of(card, policy, plan))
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
        settled(answers, quote.units()).map_err(AmdPluginRefusal::PrecisionRefused)?;
        let bytes = quote.cards().map_err(|error| load_refusal(&error))?;
        let mut grants = Vec::with_capacity(cards.len());
        for ((card, budget), held) in cards.iter().zip(&budgets).zip(&bytes) {
            // A grant that is never mapped goes back with its account.
            grants.push(match budget {
                Some(budget) => Some(budget.request(seat_charge(held)).map_err(|short| {
                    AmdPluginRefusal::LoadDoesNotFit(format!(
                        "NemoChonk Nano: the seat takes {} bytes of card {}'s byte budget, which has {} left",
                        short.asked,
                        card.gpu_id(),
                        short.free
                    ))
                })?),
                None => None,
            });
        }
        let seats = budgets
            .iter()
            .map(|budget| {
                budget
                    .as_ref()
                    .map_or(ChargedAs::Fixed, PoolLedger::holding)
            })
            .collect::<Vec<_>>();
        let runners = cards
            .iter()
            .map(|card| DispatchRunner::open_unprobed_on(card.clone()))
            .collect::<io::Result<Vec<_>>>()
            .map_err(|error| load_refusal(&error))?;
        let upload = NemochonkUpload::open(runners, context, address, metadata, quote, &seats)
            .map_err(|error| load_refusal(&error))?;
        for (budget, grant) in budgets.iter().zip(grants) {
            if let (Some(budget), Some(grant)) = (budget, grant) {
                budget.mapped(grant);
            }
        }
        Ok(Self {
            upload,
            held: Held {
                budgets,
                cards,
                bytes,
                fitted,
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
            held,
        })
    }
}

/// The workspace's account of a card's byte budget, or none where it runs under no budget.
fn budget_of(
    card: &NativeContext,
    policy: &Policy,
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
        Some(policy.pool_value),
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

/// A resident target with its one seat, and everything both cards hold for it. The engine waits for its last launch
/// when it is dropped, before the accounts and the cards go.
pub struct NanoResidentPair {
    target: NemochonkTarget,
    held: Held,
}

impl NanoResidentPair {
    /// Whether prompts run on INT8 activations.
    pub(crate) fn codes_prompt(&self) -> bool {
        self.target.codes_prompt()
    }

    /// The words of a lone prompt that run as one block, and the most rows of one: a block on the matrix units reads each
    /// picked expert once, and 256 rows already pick most of them. The exact products have no wider block.
    pub(crate) fn joined_prompt_words(&self) -> Option<(usize, usize)> {
        let (word, most) = (CHUNK_TOKENS, self.target.most_rows());
        (most > word).then_some((word, most))
    }

    /// The positions the seat holds.
    pub(crate) fn position(&self) -> u64 {
        self.target.position() as u64
    }

    /// Refuses a run of tokens the seat cannot take from `first`, with no effect. A run goes on where the seat stands,
    /// or starts at zero over whatever the seat holds.
    ///
    /// # Errors
    ///
    /// Another first position, no tokens, more than the window has room for, or a token outside the vocabulary. An
    /// engine that broke off answers that it is lost.
    pub(crate) fn admit(&self, first: u64, tokens: &[u32]) -> AmdPluginResult<()> {
        if self.target.failed() {
            return Err(AmdPluginRefusal::SpannedModelFenced(
                "NemoChonk Nano broke off inside a pass and has to be loaded again".to_owned(),
            ));
        }
        admit_first(first, self.position())?;
        self.target
            .admit_at(usize::try_from(first).unwrap_or(usize::MAX), tokens)
            .map_err(|error| AmdPluginRefusal::StepRefused(error.to_string()))
    }

    /// Runs the tokens from `first` and writes the last one's vocabulary row where `row` asks for it. `lone` runs one
    /// token as a step, which gives the bits a prompt of it would.
    ///
    /// # Errors
    ///
    /// As [`Self::admit`], with no effect. Any later error ends the engine: its layers may stand at different
    /// positions.
    pub(crate) fn run(
        &mut self,
        first: u64,
        tokens: &[u32],
        row: Option<&mut [f32]>,
        lone: bool,
    ) -> AmdPluginResult<Duration> {
        self.admit(first, tokens)?;
        let began = Instant::now();
        if first != self.position() {
            self.empty()?;
        }
        let answered = match tokens {
            [token] if lone => self.target.decode(*token).map(Some),
            _ => self.target.prompt_block(tokens, row.is_some()),
        }
        .map_err(|error| lost(&error))?;
        if let Some(row) = row {
            let answered = answered.filter(|answered| answered.len() == row.len());
            let answered = answered.ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a row that is not the vocabulary's width",
            ))?;
            row.copy_from_slice(&answered);
        }
        Ok(began.elapsed())
    }

    /// Empties the seat for another request. An empty one is left alone.
    ///
    /// # Errors
    ///
    /// A card's refusal, which ends the engine.
    pub(crate) fn empty(&mut self) -> AmdPluginResult<()> {
        if self.position() == 0 && !self.target.failed() {
            return Ok(());
        }
        self.target.reset().map_err(|error| lost(&error))
    }

    /// Blocks of the pool's size the seat's positions take.
    pub(crate) fn held_blocks(&self) -> usize {
        self.target.position().div_ceil(KV_BLOCK_POSITIONS)
    }

    /// The pool as the operator's line reads it: one seat, as long as the workspace's window or as its budgets hold.
    pub(crate) fn kv_pool(&self) -> KvPool {
        let blocks = self.target.window().div_ceil(KV_BLOCK_POSITIONS);
        KvPool::reported(
            blocks,
            blocks - self.held_blocks(),
            self.held.bytes.iter().flat_map(|held| held.seat).sum(),
            self.held.fitted.map(|(memory, _)| memory),
            if self.one_budget() {
                KvPoolSize::FitDevice
            } else {
                KvPoolSize::Whole
            },
            self.held.fitted.map(|(_, budget)| budget),
        )
    }

    /// Each card with the bytes of its budget the seat has mapped, or none under no budget.
    pub(crate) fn budgets(&self) -> impl Iterator<Item = (Option<u64>, &NativeContext)> {
        let mapped =
            |budget: &Option<PoolLedger>| budget.as_ref().map(|budget| budget.own_mapped());
        self.held.budgets.iter().map(mapped).zip(&self.held.cards)
    }

    /// Whether the seat is a record of the one byte budget.
    pub(crate) fn one_budget(&self) -> bool {
        self.held.budgets.iter().all(Option::is_some)
    }

    /// Where each card's share lies, off its ledger, in rank order.
    ///
    /// # Errors
    ///
    /// A card's refusal to answer its memory.
    pub(crate) fn placements(&self) -> io::Result<Vec<(u32, Placement, RetentionReport)>> {
        let shares = self.held.cards.iter().zip(&self.held.bytes);
        shares
            .zip(self.target.seats())
            .map(|((card, held), seat)| {
                let resident = card.resident();
                let plan = Placement::reported(
                    card.opened_with(),
                    card.device_memory()?.available(),
                    held.weights,
                    held.weights,
                    0,
                    &seat,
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

/// A pass that broke off after it was admitted. The model answers nothing until it is loaded again.
fn lost(error: &io::Error) -> AmdPluginRefusal {
    AmdPluginRefusal::SpannedModelFenced(error.to_string())
}

pub(crate) mod placement;

#[cfg(test)]
pub(super) mod tests;
