// =============================================================================
// File: tensor.rs
// Description: A model spanned across a group of cards as a tensor-parallel group (ADR-0048,
//              ADR-0049): every card holds its shards and the replicated tensors, every word of a
//              step runs on every card at once, and the rows come from the first.
// Example: let model = model.with_tensor_road()?; model.tensor_batch(&tokens, &streams, rows)?;
// =============================================================================

//! **What a tensor-parallel model is to the plugin.** A span of `N` stages whose stages are not
//! layer ranges: each card runs every layer, holding only its shards of the split tensors and every
//! replicated tensor (ADR-0049 slices S24-4 and S24-5, the engines' `shard_window`s) — each runs
//! the same word on its own host thread
//! ([`run_group`]), and the cards exchange the partial sums of a layer through the engines' own
//! barrier-ordered copies (`kernels::chunk::tensor` for a dense model, `kernels::schedule::tensor`
//! for a hybrid one) over rank-addressed slots (`kernels::group`). The first card answers the rows.
//! The host declares the group with ABI 23 group 25's `span_tensor` (in place of the
//! `TF_SPAN_TENSOR` variable before it), asks what each rank holds with `get_tensor_placement`
//! before the load, and reads the startup measurement's links with `get_tensor_links` after it.
//!
//! **What runs.** The road, the meeting, the slots, the signals and the gates are written for any
//! `N` up to the span's thirty-two (ABI 24; eight before it). Both engines sum a pair's partials in the two-operand form and any
//! larger group's by the rank tree (ADR-0049 rule 2: the dense engine since slice S24-5, the
//! hybrid engine since S24-6; unverified on hardware past the pair). The drafter of a hybrid group
//! lives on its last rank (ADR-0049 decision 7; the pair's second card): a draft's head is split
//! over every card of the group and its feed-forwards between rank zero and the drafter's card,
//! for a group of any size (slice S24-10, the shared rule `tenta_tensor_parallel::drafter`). A sharded group runs every pass tensor-parallel.

use super::error::{AmdPluginRefusal, AmdPluginResult, device_refusal, verify_refusal};
use super::resident::{LoadedModel, ResidentEngine, StepRequest, refused_before_moving};
use crate::kernels::chunk::{BatchStream, Seat};
use crate::kernels::group::{TensorMeeting, TensorPeer, admit_links, admit_targets, link_labels};
use crate::kernels::schedule::{RowAnswer, ScheduleEngine, VerifyRun};
use std::io;
use std::time::Duration;

/// **One encode pass's inputs**: each input's tokens and selected ids, and whether each answers its mean.
type EncodeGroup<'a> = (&'a [(&'a [u32], &'a [u32])], &'a [bool]);

/// Repeats of each startup measurement whose median is taken (ADR-0049 S24-9).
const PROBE_REPEATS: usize = 3;
/// Round trips of one ping-pong between two cards.
const PROBE_TRIPS: usize = 16;
/// All-reduces of one timed run at a step's and a verify pass's width.
const PROBE_ROUNDS: usize = 16;
/// All-reduces of one timed run at the widest pass's width, whose copies are a hundred times
/// larger.
const PROBE_CHUNK_ROUNDS: usize = 4;

/// **Refuses a tensor-parallel group no engine of this backend sums**, when the host asked for
/// one (`span_tensor`, or an emulated group): the dense engine (schedule class 0, slice S24-5) and the hybrid engine (class 1, slice
/// S24-6, its routed schedule class 4 since the ADR-0049 amendment of 2026-12-07) sum any group the
/// span admits by the rank tree, a pair's in the two-operand form. Asked
/// by `span_model` before any chunk is streamed, so a refused span costs nothing; a group whose
/// model's units cannot give every rank a share is refused by the residency rule at the cut,
/// before a weight byte is placed.
///
/// # Errors
///
/// Refused by name for a group of more than two cards of a schedule class no engine runs (the
/// manifest codec refuses such a class first today).
pub(super) fn admit_group_cards(
    requested: bool,
    cards: usize,
    schedule_class: u32,
) -> AmdPluginResult<()> {
    if requested && cards > 2 && !matches!(schedule_class, 0 | 1 | 4 | 5) {
        return Err(AmdPluginRefusal::SpanRefused(format!(
            "a tensor-parallel group of {cards} cards of schedule class {schedule_class}: no \
             engine of this backend runs that class"
        )));
    }
    // a routed stream's attention splits by its two key heads: past a pair it would stay whole (ADR-0049 amendment of
    // 2026-12-11), refused as its cut refuses it
    if requested && cards > 2 && schedule_class == 5 {
        return Err(AmdPluginRefusal::SpanRefused(
            crate::kernels::schedule::STREAM_WHOLE_ATTENTION_REFUSAL.to_owned(),
        ));
    }
    Ok(())
}

/// **The switches of emulated ranks** (ADR-0049 slice S24-E, `kernels::group::Emulation`): a
/// developer and test mode (`--diagnostics tp-emulate`), bug-finding only, no speed claims.
pub(crate) fn emulation() -> crate::kernels::group::Emulation {
    crate::kernels::group::Emulation::asked()
}

/// **Refuses a pool emulated ranks cannot share one card by** (S24-E): a pool fitted to the card
/// would be fitted by the first rank engine to everything the card has, and the second would find
/// nothing. Emulated ranks run with a declared pool (`run`'s whole cache, `serve --kv-positions`).
///
/// # Errors
///
/// Refused for a fitted pool, by name.
pub(super) fn admit_emulated_pool(pool: crate::kernels::chunk::KvPoolSize) -> AmdPluginResult<()> {
    use crate::kernels::chunk::KvPoolSize;
    if matches!(pool, KvPoolSize::FitDevice | KvPoolSize::FitBudget(_)) {
        let refusal = format!(
            "emulated ranks share one card and are cut with a declared pool (--kv-positions); a \
             pool fitted to the card is refused ({})",
            crate::kernels::group::EMULATION_LABEL
        );
        eprintln!("tenta-backend-amd emulation refused: {refusal}");
        return Err(AmdPluginRefusal::SpanRefused(refusal));
    }
    Ok(())
}

/// **Host memory an emulated group leaves free beyond its rank engines' host arenas** (S24-E):
/// the rest of the process — the drafter's tables, the staging, the host's own working set — and
/// the system's.
pub(super) const EMULATED_HOST_HEADROOM: u64 = 4 << 30;

/// **Refuses an emulated group whose later ranks' weights may not fit in host memory** (S24-E,
/// S24-4): every rank places its arena as the load asked, a rank after the first on a card fitting
/// what the ranks before it left the card and putting the rest in host memory — at most `needed`
/// bytes over all of them (their arenas: 12 GB a rank of Qwen 3.8's shards, 4.4 GB of Bielik's
/// whole model). The load is refused by name, before any arena is cut, when `MemAvailable` does not
/// hold that beside [`EMULATED_HOST_HEADROOM`].
///
/// # Errors
///
/// Refused, with the figures, when the arenas may not fit or `MemAvailable` cannot be read.
pub(super) fn admit_emulated_host_arenas(needed: u64) -> AmdPluginResult<()> {
    if needed == 0 {
        return Ok(());
    }
    admit_host_room(needed, host_memory_available())
}

/// The host memory a new allocation may take now, or none where the kernel does not say.
pub(super) fn host_memory_available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(mem_available)
}

/// [`admit_emulated_host_arenas`] on the bytes `needed` and the `MemAvailable` read.
fn admit_host_room(needed: u64, available: Option<u64>) -> AmdPluginResult<()> {
    let refuse = |why: String| {
        let refusal = format!("{why} ({})", crate::kernels::group::EMULATION_LABEL);
        eprintln!("tenta-backend-amd emulation refused: {refusal}");
        Err(AmdPluginRefusal::SpanRefused(refusal))
    };
    match available {
        None => refuse(format!(
            "emulated ranks after the first on a card may hold {needed} bytes of weights in \
             host memory, and MemAvailable could not be read"
        )),
        Some(free) if free < needed.saturating_add(EMULATED_HOST_HEADROOM) => refuse(format!(
            "emulated ranks after the first on a card may hold {needed} bytes of weights in \
             host memory; MemAvailable is {free} and {EMULATED_HOST_HEADROOM} more is kept free"
        )),
        Some(_) => Ok(()),
    }
}

/// `MemAvailable: <n> kB` of a `/proc/meminfo` text, in bytes.
fn mem_available(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?.trim();
        let kib: u64 = rest.strip_suffix("kB")?.trim().parse().ok()?;
        kib.checked_mul(1024)
    })
}

/// **Stage `rank` of a span of `ranks` as a card of a tensor-parallel group**, when the host asked
/// for one or the load is emulated (`group`): every card of the group is a rank of it, every layer
/// on each. `None` otherwise.
pub(super) fn stage_rank(
    rank: usize,
    ranks: usize,
    group: bool,
) -> AmdPluginResult<Option<crate::kernels::group::TensorRank>> {
    if !group {
        return Ok(None);
    }
    crate::kernels::group::TensorRank::new(rank, ranks)
        .map(Some)
        .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))
}

/// **Leaves a tensor-parallel group the room its exchange needs.** A pool fitted to the device takes
/// every byte the weights leave, and the exchange buffers are cut after it. A rank of either engine
/// holds its shards inside its arena (ADR-0049 slices S24-4 and S24-5), so its group asks the pool
/// for the exchange's [`tenta_tensor_parallel::residency::exchange_bytes`] less than the smallest
/// card has free; a group whose ranks held the whole model and repacked their steps of each
/// `ffn_down` beside it (`sharded` false) asks for `1/(3N)` of the weights. Any other pool is the
/// host's figure and is left alone.
pub(super) fn reserve_for_shards(
    extent: crate::kernels::chunk::CacheExtent,
    cards: &[&crate::submit::NativeContext],
    ranks: usize,
    arena_bytes: u64,
    group: bool,
    sharded: bool,
) -> io::Result<crate::kernels::chunk::CacheExtent> {
    use crate::kernels::chunk::KvPoolSize;
    if !group || !matches!(extent.pool, KvPoolSize::FitDevice) {
        return Ok(extent);
    }
    let mut free = u64::MAX;
    for card in cards {
        crate::kernels::chunk::settle_card(card);
        free = free.min(card.device_memory()?.available());
    }
    // the group's ranks, which a member of a group across plugin instances runs some of (ABI 25)
    let group_ranks = ranks.max(cards.len());
    let ranks = u64::try_from(group_ranks.max(1)).unwrap_or(u64::MAX);
    // **A bound, not the rank's figure** (2026-11-16): `residency::exchange_bytes` is the most a rank's
    // exchange takes for a pass of 2,048 rows of a hidden width up to 8,192 and a head of up to 262,144
    // rows, at least the hybrid engine's own buffers (`kernels::schedule::exchange_device_bytes`, which
    // group 25 answers and the one byte budget is cut beside); this reserve runs before the cut knows
    // the engine's figures, so it keeps the bound
    let reserved = if sharded {
        tenta_tensor_parallel::residency::exchange_bytes(group_ranks)
            .map_err(|error| io::Error::other(error.to_string()))?
    } else {
        arena_bytes / ranks.saturating_mul(3)
    };
    Ok(crate::kernels::chunk::CacheExtent {
        pool: KvPoolSize::FitBudget(free.saturating_sub(reserved)),
        ..extent
    })
}

/// **What a split draft's cards answer**: rank zero nothing, every other card the drafter's
/// proposals (`Some` on the drafter's card, the last, when not run ahead) or nothing.
type SplitDraftResults = (io::Result<()>, Vec<io::Result<Option<Vec<Vec<u32>>>>>);

/// **Bytes the first card of a pair keeps free beyond the drafter's halves** (TF-P02-095 S12,
/// review M1): its pool was fitted before the drafter attached, so the halves come out of what the
/// pool and the shards left, and leave this much for the card's own allocations and the driver.
pub(crate) const DRAFTER_HALVES_HEADROOM: u64 = 256 << 20;

/// **Where a tensor-parallel model's drafter computes its feed-forwards** (TF-P02-095 S12).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DrafterFeedForwards {
    /// Half on rank zero and half on the drafter's card (the last of `ranks`); rank zero holds
    /// `bytes` of the drafter's halves, charged to its placement as weights.
    Split { bytes: u64, ranks: usize },
    /// On the drafter's card alone, for this reason.
    OneCard(OneCardCause),
}

/// **Why a group's drafter keeps its feed-forwards on its own card.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OneCardCause {
    /// A member of a group across plugin instances (ADR-0049 slice S24-13b): it drafts on its own
    /// card, whose rank zero may run elsewhere.
    Member,
    /// The drafter's feed-forwards do not halve into whole tiles, or its rows do not fit the
    /// exchange buffers a split draft moves them through.
    Shape,
    /// The first card has not `needed` bytes free beyond the headroom: it had `free`.
    NoRoom { needed: u64, free: u64 },
    /// Cutting or filling the halves failed.
    Failed(String),
}

impl std::fmt::Display for DrafterFeedForwards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // the pair's spelling unchanged; past a pair the two cards it names
            Self::Split { bytes, ranks: 2 } => write!(f, "split=pair first_card_bytes={bytes}"),
            Self::Split { bytes, ranks } => write!(
                f,
                "split=ranks:0,{} first_card_bytes={bytes}",
                ranks.saturating_sub(1)
            ),
            Self::OneCard(OneCardCause::Member) => write!(f, "split=one-card reason=member"),
            Self::OneCard(OneCardCause::Shape) => write!(f, "split=one-card reason=shape"),
            Self::OneCard(OneCardCause::NoRoom { needed, free }) => write!(
                f,
                "split=one-card reason=no-room needed={needed} free={free} headroom={DRAFTER_HALVES_HEADROOM}"
            ),
            Self::OneCard(OneCardCause::Failed(error)) => {
                write!(f, "split=one-card reason=failed error={error}")
            }
        }
    }
}

/// **Whether the first card has the drafter's `needed` bytes of halves free**, beyond the
/// headroom, out of the `free` it reports.
pub(crate) fn admit_drafter_halves(needed: u64, free: u64) -> Result<(), OneCardCause> {
    if free.saturating_sub(DRAFTER_HALVES_HEADROOM) < needed {
        return Err(OneCardCause::NoRoom { needed, free });
    }
    Ok(())
}

/// **What a card of a group does the moment its own word fails** (S24-E): it lowers the handoff
/// signals the other cards' queues wait on and breaks the meeting, from its own thread, so that no
/// other card's queue stays stopped at a gate on it — and no other card's host thread waits at the
/// meeting — until a timeout runs out. The group is fenced afterwards as before (`settle_group`).
trait GroupCard: Send {
    fn release(&mut self);
}

impl GroupCard for ResidentEngine {
    fn release(&mut self) {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            Self::Dense(engine) => engine.tensor_break_up(),
            Self::Mixed(engine) => engine.tensor_break_up(),
        }
    }
}

/// **Runs `word` on `card`, and releases the card at once when the word fails after it may have
/// moved** ([`GroupCard`]): a panic, or an error that is not a refusal made before anything moved.
/// A refusal is not released: every card refuses a word alike, and the group stays as it was.
fn run_releasing<E: GroupCard, T>(
    card: &mut E,
    word: impl FnOnce(&mut E) -> io::Result<T>,
) -> io::Result<T> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| word(&mut *card)))
        .unwrap_or_else(|_| Err(io::Error::other("a card's thread panicked")));
    // (a prompt pass cut at a layer's end moved nothing: every rank stopped at the same layer, ABI 80)
    if let Err(error) = &result
        && !refused_before_moving(error)
        && !crate::kernels::gemma4::is_prompt_pass_cut(error)
    {
        card.release();
    }
    result
}

/// **Runs one word on every card of a group at once**: the lead's (rank zero's) on the calling
/// thread, each follower's on a thread of its own, joined before this answers. A card's thread that
/// panics answers an error for that card; the others still run their words. A card whose word
/// fails after it may have moved releases the others there and then ([`run_releasing`]).
///
/// **One thread is spawned a follower, not a card** (TF-P02-095 S18): for a pair that is the one
/// thread start a word it always was.
fn run_group<'e, E, A, B, F>(
    lead: &mut E,
    word: impl FnOnce(&mut E) -> io::Result<A>,
    followers: impl IntoIterator<Item = (&'e mut E, F)>,
) -> (io::Result<A>, Vec<io::Result<B>>)
where
    E: GroupCard + 'e,
    B: Send,
    F: FnOnce(&mut E) -> io::Result<B> + Send,
{
    let panicked = |_| io::Error::other("a card's thread panicked");
    std::thread::scope(|scope| {
        let handles: Vec<_> = followers
            .into_iter()
            .map(|(engine, follow)| scope.spawn(move || run_releasing(engine, follow)))
            .collect();
        let a = run_releasing(lead, word);
        let b = handles
            .into_iter()
            .map(|handle| handle.join().map_err(panicked).and_then(|result| result))
            .collect();
        (a, b)
    })
}

/// **Rehearses one pass on every card of an in-process group, on the calling thread and before any
/// card meets** (the ordinary `BUSY` contract, `plugin::error`): each card runs `word`'s admissions
/// and its pass's state pages, room and block mappings ([`ScheduleEngine::rehearse`]), rank after
/// rank, and nothing is written, cleared, met or settled. Answers every card's rehearsal in rank
/// order, or `None` where the group need not rehearse: a card of another engine (a dense group's
/// words keep their road), or no card whose pass over `rows` and `shadows` may take room
/// ([`ScheduleEngine::pass_takes_room`]), so no card can refuse it for room after another met.
fn rehearse_cards<'e>(
    cards: impl Iterator<Item = &'e mut ResidentEngine>,
    rows: &[(usize, usize)],
    shadows: &[usize],
    mut word: impl FnMut(usize, &mut ScheduleEngine) -> io::Result<()>,
) -> Option<Vec<io::Result<()>>> {
    let mut engines: Vec<&mut ScheduleEngine> = Vec::new();
    for card in cards {
        match card {
            ResidentEngine::Mixed(engine) => engines.push(engine.as_mut()),
            _ => return None,
        }
    }
    if !engines
        .iter()
        .any(|engine| engine.pass_takes_room(rows, shadows))
    {
        return None;
    }
    // **a tensor group's ranks back one map, all or none** (ADR-0069 slice 2b-6): the rehearsals'
    // room roads run under the group's caps, and a map left apart is given back on every rank
    let held = crate::kernels::schedule::hold_group_map(&mut engines);
    let mut answers: Vec<io::Result<()>> = engines
        .iter_mut()
        .enumerate()
        .map(|(rank, engine)| engine.rehearse(|engine| word(rank, engine)))
        .collect();
    if let Err(error) = crate::kernels::schedule::settle_group_map(&mut engines, held) {
        // a card that refused the give-back's wait or unmap: every card's answer is its fault
        answers = engines
            .iter()
            .map(|_| Err(io::Error::new(error.kind(), error.to_string())))
            .collect();
    }
    Some(answers)
}

/// **Rehearses one pass on every card of an in-process dense group before any card meets**
/// ([`rehearse_cards`] for the dense engine, ADR-0069 amendment of
/// 2026-11-25, its note of 2026-11-26): each card runs `word`'s admissions and its pass's room
/// ([`NativePrefillEngine::rehearse`]: the write's word, a block filled back or spilled inside the
/// word, the rows mapped), and nothing is dispatched or met. A rehearsal that takes room copies
/// blocks on its card and waits for them, so the cards rehearse side by side, each on its own
/// thread as their passes run (no rehearsal reaches a meeting or another card's pool). Answers
/// every card's rehearsal in rank order, or `None` where the group need not rehearse: a card of
/// another engine, or no card whose pass over `rows` (seat, first position, reach) may take room
/// ([`NativePrefillEngine::pass_takes_room`]: never on a pool without a store), so no card can
/// refuse it for room after another met.
fn rehearse_dense_cards<'e>(
    cards: impl Iterator<Item = &'e mut ResidentEngine>,
    rows: &[(usize, usize, usize)],
    word: impl Fn(&mut crate::kernels::chunk::NativePrefillEngine) -> io::Result<()> + Sync,
) -> Option<Vec<io::Result<()>>> {
    let mut engines: Vec<&mut ResidentEngine> = cards.collect();
    let takes_room = |card: &&mut ResidentEngine| match &**card {
        ResidentEngine::Dense(engine) => Some(engine.pass_takes_room(rows)),
        _ => None,
    };
    let takes: Option<Vec<bool>> = engines.iter().map(takes_room).collect();
    if !takes?.contains(&true) {
        return None;
    }
    let word = &word;
    // (a card is handed to its thread as the group's words hand it, `run_group`)
    let rehearse = move |card: &mut ResidentEngine| match card {
        ResidentEngine::Dense(engine) => engine.rehearse(word),
        _ => Err(io::Error::other("a dense group's card of another engine")),
    };
    let panicked = |_| io::Error::other("a card's thread panicked");
    let (lead, followers) = engines.split_first_mut()?;
    Some(std::thread::scope(|scope| {
        let handles: Vec<_> = followers
            .iter_mut()
            .map(|card| scope.spawn(move || rehearse(card)))
            .collect();
        // (a panic of the first card's rehearsal is its answer, as a follower's is: the group is
        // then settled as broken, never left unsettled)
        let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rehearse(lead)))
            .map_err(panicked)
            .and_then(|answer| answer);
        std::iter::once(first)
            .chain(
                handles
                    .into_iter()
                    .map(|handle| handle.join().map_err(panicked).and_then(|answer| answer)),
            )
            .collect()
    }))
}

/// **Whether a card's rehearsal answer is a refusal that moved nothing** (what a refused pass may
/// leave, `plugin::error`): the refusals an engine makes itself ([`refused_before_moving`]), a room
/// shortfall (`PoolRoomShort`, a verify shadow's included), a dry state pool and a block table's
/// refusal. Anything else (a driver's error, a failed copy) is a card's fault.
fn refused_in_rehearsal(error: &io::Error) -> bool {
    use crate::kernels::schedule::PoolRoomShort;
    if error.raw_os_error().is_some() {
        return false;
    }
    refused_before_moving(error)
        || error.get_ref().is_some_and(|inner| {
            inner.is::<PoolRoomShort>() || inner.is::<tenta_cache::CapacityRefusal>()
        })
        || (error.kind() == io::ErrorKind::OutOfMemory
            && error.to_string().starts_with("state pages:"))
}

/// **The refusal a card's rehearsal answer crosses as**: `refusal`'s, a dry state pool's by name.
fn rehearsal_refusal(
    refusal: fn(&io::Error) -> AmdPluginRefusal,
    error: &io::Error,
) -> AmdPluginRefusal {
    let answered = refusal(error);
    if matches!(answered, AmdPluginRefusal::Device(_)) && error.kind() == io::ErrorKind::OutOfMemory
    {
        return AmdPluginRefusal::StatePagesDry(error.to_string());
    }
    answered
}

/// **What a rehearsal on every card came to**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RehearsalOutcome {
    /// Every card rehearsed: the pass runs on every card, its rows mapped and its room made.
    Rehearsed,
    /// A card refused and every other card rehearsed or refused before anything moved: the word's
    /// refusal (an ordinary `BUSY` for a room shortfall), unfenced. No row moved on any card, but the
    /// cards that rehearsed keep what a rehearsal leaves (rows mapped through their reach, blocks
    /// spilled, extents backed) and the refusing card does not, so the cards' room figures may
    /// differ until the retry, whose rehearsal maps on every card again.
    Refused,
    /// A card failed past a refusal: the cards may not agree.
    Broken,
}

/// Settles the rehearsal answers of every card ([`RehearsalOutcome`]).
fn rehearsal_outcome(answers: &[io::Result<()>]) -> RehearsalOutcome {
    if answers.iter().all(Result::is_ok) {
        RehearsalOutcome::Rehearsed
    } else if answers
        .iter()
        .all(|answer| answer.as_ref().err().is_none_or(refused_in_rehearsal))
    {
        RehearsalOutcome::Refused
    } else {
        RehearsalOutcome::Broken
    }
}

/// **What a word run on every card of a group came to.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupOutcome {
    /// Every card answered.
    Answered,
    /// Every card refused before anything moved: the word's refusal, the group as it was.
    Refused,
    /// Anything else: the cards may no longer agree.
    Broken,
}

/// **Settles the answers of a word run on every card**: every card refusing before anything moved
/// is the word's refusal — every card checked the word before they met, so the group is as it was;
/// any other failure — one card failed while another ran or waited on it — leaves the cards where
/// they may not agree.
fn group_outcome<A, B>(lead: &io::Result<A>, followers: &[io::Result<B>]) -> GroupOutcome {
    let refused = |result: Option<&io::Error>| result.is_some_and(refused_before_moving);
    let cut =
        |result: Option<&io::Error>| result.is_some_and(crate::kernels::gemma4::is_prompt_pass_cut);
    // **a prompt pass cut at the same layer on every rank is the group's ordinary `BUSY`** (ABI 80): nothing committed
    if cut(lead.as_ref().err()) && followers.iter().all(|result| cut(result.as_ref().err())) {
        return GroupOutcome::Refused;
    }
    if lead.is_ok() && followers.iter().all(Result::is_ok) {
        GroupOutcome::Answered
    } else if refused(lead.as_ref().err())
        && followers
            .iter()
            .all(|result| refused(result.as_ref().err()))
    {
        GroupOutcome::Refused
    } else {
        GroupOutcome::Broken
    }
}

/// **Whether a Gemma 4 rank's error is a refusal that moved nothing**: one an engine makes itself, or a room shortfall
/// (`PoolRoomShort`) of the step's mapping, which runs before its first wave.
fn gemma4_refused_for_room(error: &io::Error) -> bool {
    refused_before_moving(error)
        || (error.raw_os_error().is_none()
            && error
                .get_ref()
                .is_some_and(|inner| inner.is::<crate::kernels::schedule::PoolRoomShort>()))
}

/// **The cause of a group's failure**: the first error in rank order that is not a card's answer to
/// a meeting another card broke (S24-E: a failing card breaks the meeting at once, so the cards
/// before it in rank order answer that) nor to a member's link another card released (a member's
/// failing card releases the link too, and the cards before it answer the link's break), else the
/// first error.
fn first_error<A, B>(lead: io::Result<A>, followers: Vec<io::Result<B>>) -> io::Error {
    let errors: Vec<io::Error> = lead
        .err()
        .into_iter()
        .chain(followers.into_iter().filter_map(Result::err))
        .collect();
    let cause = errors
        .iter()
        .position(|error| {
            !crate::kernels::group::broken_by_another(error)
                && !crate::kernels::remote::broken_link(error)
        })
        .unwrap_or(0);
    errors
        .into_iter()
        .nth(cause)
        .unwrap_or_else(|| io::Error::other("a card failed"))
}

/// **The attention layout's spelling on the startup line** (ADR-0049 slice S24-7): every card's
/// key heads and how its output projection is combined — `key-heads:2,2/gather` for a pair,
/// `key-heads:1,1,2/rank-tree` past it — or `whole:<reason>` when every card attends every head
/// (the first card's reason; the cut refuses a load whose cards would disagree). `output_splits` is the lead card's
/// answer from its model's shape (`residency::layered_output_splits`).
fn attention_label(
    layouts: &[Result<(usize, usize), &'static str>],
    ranks: usize,
    output_splits: bool,
) -> String {
    match layouts
        .iter()
        .copied()
        .collect::<Result<Vec<(usize, usize)>, &'static str>>()
    {
        // **A grid** (ADR-0049 S24-8): `grid:<key-head groups>x<slices>`, its output projection
        // always the rank tree's
        Ok(places) if places.iter().any(|(_, slices)| *slices > 1) => {
            let slices = places.first().map_or(1, |(_, slices)| *slices);
            format!("grid:{}x{slices}/rank-tree", ranks / slices.max(1))
        }
        Ok(places) => {
            let keys: Vec<String> = places.iter().map(|(keys, _)| keys.to_string()).collect();
            let output = if output_splits { "rank-tree" } else { "gather" };
            format!("key-heads:{}/{output}", keys.join(","))
        }
        Err(reason) => format!("whole:{reason}"),
    }
}

/// **One measured link as group 25 answers it** (ABI 23): the pair, its road — a peer mapping, host
/// memory, or two ranks on one card (`local`, emulated) — and, where the ping-pong gave figures,
/// one signalled hop in whole nanoseconds and the rate in bytes a second, each at least one.
fn measured_link(
    a: usize,
    b: usize,
    road: &str,
    figures: Option<&tenta_tensor_parallel::planner::LinkFigures>,
) -> tenta_device::plugin::repr::TensorLinkRepr {
    use tenta_device::plugin::repr::TensorLinkRepr as Link;
    let whole = |value: f64| {
        if value.is_finite() && value >= 1.0 {
            value.round().min(u64::MAX as f64) as u64
        } else {
            1
        }
    };
    let (measured, latency_ns, bytes_per_second) = match figures {
        Some(figures) => (
            1,
            whole(figures.latency_us * 1e3),
            whole(figures.bytes_per_us * 1e6),
        ),
        None => (0, 0, 0),
    };
    Link {
        struct_size: std::mem::size_of::<Link>(),
        rank_a: u32::try_from(a).unwrap_or(u32::MAX),
        rank_b: u32::try_from(b).unwrap_or(u32::MAX),
        road: match road {
            "host" => Link::ROAD_HOST,
            "local" => Link::ROAD_SAME_CARD,
            // two ranks in different plugin instances (ABI 25)
            "remote" => Link::ROAD_REMOTE,
            _ => Link::ROAD_PEER,
        },
        measured,
        latency_ns,
        bytes_per_second,
    }
}

/// **A tensor group's composition** (ABI 24 group 26) from what its connection settled: `ranks`,
/// every card's attention layout (`(key heads, slices)`, or the reason it stays whole — the first
/// card's decides, as the cut refuses cards that disagree), the measured exchange choice, the
/// canonical depth and what its partials cross as: E4M3 where the plan's E4M3 exchange runs on
/// this group, BF16 where the default wire runs (TF-P02-104, every group size), `f32` otherwise.
fn composition_of(
    ranks: usize,
    layouts: &[Result<(usize, usize), &'static str>],
    exchange: &tenta_tensor_parallel::exchange::ExchangeChoice,
    canonical_depth: u32,
    (compressed, bf16): (bool, bool),
) -> tenta_device::plugin::repr::TensorCompositionRepr {
    use tenta_device::plugin::repr::{
        TensorCompositionRepr as Composition, TensorPlacementRepr as Layout,
    };
    use tenta_tensor_parallel::exchange::PassClass;
    use tenta_tensor_parallel::partition::ExchangeAlgorithm;
    let (layout, key_groups, slices) = match layouts.first().copied() {
        Some(Ok((_, slices))) if slices > 1 => (Layout::LAYOUT_GRID, ranks / slices, slices),
        Some(Ok(_)) => (Layout::LAYOUT_KEY_HEADS, 1, 1),
        _ => (Layout::LAYOUT_WHOLE, 1, 1),
    };
    let pair = ranks == 2;
    let road = |class: PassClass| {
        if pair {
            Composition::EXCHANGE_PAIR
        } else {
            match exchange.of_class(class) {
                ExchangeAlgorithm::TwoShot => Composition::EXCHANGE_TWO_SHOT,
                ExchangeAlgorithm::OneShot => Composition::EXCHANGE_ONE_SHOT,
            }
        }
    };
    let (exchange_encoding, exchange_block) = if compressed {
        (Composition::ENCODING_E4M3, Composition::E4M3_BLOCK)
    } else if bf16 {
        (Composition::ENCODING_BF16, 0)
    } else {
        (Composition::ENCODING_F32, 0)
    };
    Composition {
        struct_size: std::mem::size_of::<Composition>(),
        ranks: u32::try_from(ranks).unwrap_or(u32::MAX),
        layout,
        key_groups: u32::try_from(key_groups).unwrap_or(u32::MAX),
        slices: u32::try_from(slices).unwrap_or(u32::MAX),
        sum_rule: if pair {
            Composition::SUM_PAIR
        } else {
            Composition::SUM_RANK_TREE
        },
        canonical_depth,
        step_exchange: road(PassClass::Step),
        verify_exchange: road(PassClass::Verify),
        chunk_exchange: road(PassClass::Chunk),
        exchange_encoding,
        exchange_block,
        reserved: 0,
    }
}

/// Makes `rows` hold `count` rows of `width` values: the scratch the second card answers into.
fn scratch(rows: &mut Vec<Vec<f32>>, count: usize, width: usize) {
    rows.resize_with(count.max(rows.len()), Vec::new);
    for row in rows.iter_mut().take(count) {
        row.resize(width, 0.0);
    }
}

impl LoadedModel {
    /// **Moves a spanned model onto the tensor-parallel road**: each card cuts its shards and
    /// slots against every other card of the group, and every card is connected to all of them. A
    /// model that cannot run so — one card, engines of two kinds, cards of mixed GPU targets, a
    /// group every pair of which refuses the peer mapping, a group wider than the engines' sums —
    /// is refused, because the host asked for a group.
    pub(super) fn with_tensor_road(mut self) -> AmdPluginResult<Self> {
        let local = self.stages.len() + 1;
        // **A member of a group across plugin instances** (ABI 25 group 27, ADR-0049 slice
        // S24-13a) runs `local` ranks from its first of the group's `ranks`; every other rank runs
        // in another plugin instance, reached through the member's link
        let member = self.member;
        let ranks = member.map_or(local, |member| member.ranks as usize);
        let first = member.map_or(0, |member| member.first_rank as usize);
        let refuse = |error: io::Error| {
            eprintln!("tenta-backend-amd span road=tensor refused: {error}");
            AmdPluginRefusal::SpanRefused(error.to_string())
        };
        if ranks < 2 {
            return Err(refuse(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a tensor-parallel group of one card",
            )));
        }
        let dense = matches!(self.engine, ResidentEngine::Dense(_));
        if !std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .all(|engine| matches!(engine, ResidentEngine::Dense(_)) == dense)
        {
            return Err(AmdPluginRefusal::SpanRefused(
                "the cards of a tensor-parallel group hold one kind of model".to_owned(),
            ));
        }
        let card = |engine: &ResidentEngine| match engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(engine) => engine.card().clone(),
            ResidentEngine::Mixed(engine) => engine.card().clone(),
        };
        let cards: Vec<crate::submit::NativeContext> = std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .map(card)
            .collect();
        admit_targets(
            &cards
                .iter()
                .map(crate::submit::NativeContext::gfx_target_version)
                .collect::<Vec<_>>(),
        )
        .map_err(refuse)?;
        let group: Vec<&crate::submit::NativeContext> = cards.iter().collect();
        // **The member's link** (ABI 25): connected to the host's relay and its key proved before
        // anything is cut against a remote rank
        let link = match member {
            Some(member) => Some(
                crate::kernels::remote::MemberLink::connect(&member, cards.clone())
                    .map_err(refuse)?,
            ),
            None => None,
        };
        // the one-time key has been proved: nothing reads it again (review L2)
        if let Some(member) = self.member.as_mut() {
            member.link_key.fill(0);
        }
        let meeting = match link.as_ref() {
            Some(link) => TensorMeeting::with_remote(local, link.remote_meeting()),
            None => TensorMeeting::new(ranks),
        };
        if let Some(link) = link.as_ref() {
            link.attach_meeting(&meeting);
        }
        self.tensor_meeting = Some(meeting.clone());
        let placed = match link.as_ref() {
            Some(link) => crate::kernels::group::GroupCards::member(
                (0..ranks)
                    .map(|rank| {
                        rank.checked_sub(first)
                            .and_then(|at| group.get(at).copied())
                    })
                    .collect(),
                link,
            ),
            None => crate::kernels::group::GroupCards::local(&group),
        };
        // every rank's answer: this member's own, and a place for each remote rank, which each
        // card's engine reads as its own view of that rank (`remote::RemoteSide::overlay`)
        let mut answers: Vec<TensorPeer> = (0..ranks)
            .map(|rank| TensorPeer {
                rank,
                signals: 0,
                received: vec![[0, 0]; ranks],
                roads: vec![crate::kernels::group::SlotRoad::Remote; ranks],
                logits: 0,
                flags: 0,
            })
            .collect();
        for (at, engine) in std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .enumerate()
        {
            let rank = first + at;
            answers[rank] = match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => engine.tensor_prepare_in(rank, &placed),
                ResidentEngine::Mixed(engine) => engine.tensor_prepare_in(rank, &placed),
            }
            .map_err(refuse)?;
        }
        // **Emulated ranks and forced host links are bug-finding modes** (S24-E): a group whose
        // pairs all run through the host is admitted only when the host roads were forced.
        let emulation = crate::kernels::group::Emulation::asked();
        admit_links(&answers, emulation.forces_any_in(ranks)).map_err(refuse)?;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => engine.tensor_connect(&answers, meeting.clone()),
                ResidentEngine::Mixed(engine) => engine.tensor_connect(&answers, meeting.clone()),
            }
            .map_err(refuse)?;
        }
        // **Every member states the group it cut** (ABI 25): the same model, group, pool and
        // layout, compared with every remote rank's before a sender starts — a group of two
        // different loads is refused by name at the seal, not at its first gate
        if let Some(link) = link.as_ref() {
            let digest = self.member_digest(ranks).map_err(refuse)?;
            link.agree(&digest).map_err(refuse)?;
            // **every rank states its pool and every member answers the least** (round 3): the
            // seat capacity the leader admits by is a pool every follower's cards hold
            let own = self.member_pool();
            let least = link.agree_pool(own).map_err(refuse)?;
            eprintln!(
                "tenta-backend-amd span road=tensor member pool card_blocks={} store_blocks={} \
                 least_card_blocks={} least_store_blocks={}",
                own.0, own.1, least.0, least.1
            );
            self.member_pool_least = Some(least);
            for (at, engine) in std::iter::once(&self.engine)
                .chain(self.stages.iter())
                .enumerate()
            {
                let bank = match engine {
                    ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!("a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"),
                    ResidentEngine::Dense(engine) => engine.tensor_bank(),
                    ResidentEngine::Mixed(engine) => engine.tensor_bank(),
                }
                .ok_or_else(|| refuse(io::Error::other("a member's card with no bank")))?;
                link.start_sender(first + at, bank).map_err(refuse)?;
            }
        }
        self.member_link = link;
        let blocks: Vec<String> = std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => engine.kv_pool().blocks(),
                ResidentEngine::Mixed(engine) => engine.kv_pool().blocks(),
            })
            .map(|blocks| blocks.to_string())
            .collect();
        let links = link_labels(&answers);
        // the pair is what the hardware here measured; ADR-0049 decision 1. An emulated group or
        // a forced host link is never: it runs to find bugs.
        let emulated = emulation.applies_to(ranks);
        // **The startup measurement** (ADR-0049 decision 9, slice S24-9): every pair's link timed,
        // and past a pair both exchange algorithms timed at every pass width, before the first pass
        let exchange = self.measure_exchange(ranks, &links, emulated)?;
        let verified = ranks == 2 && !emulated && links.iter().all(|link| link.ends_with(":peer"));
        let distinct = {
            let mut ids: Vec<u32> = cards
                .iter()
                .map(crate::submit::NativeContext::gpu_id)
                .collect();
            ids.sort_unstable();
            ids.dedup();
            ids.len()
        };
        // **What each card holds of the weights** (ADR-0049 slices S24-4, S24-5): its shards and
        // the replicated tensors, a rank of either engine
        let residency = "sharded";
        // **How the partials are summed** (ADR-0049 rule 2): a pair's `partial + received`, the
        // rank tree past it (both engines)
        let sum = if ranks == 2 { "pair" } else { "rank-tree" };
        // **How the group lays its attention out** (ADR-0049 slice S24-7): each card's share of the
        // key heads, the output projection gathered whole (a pair) or summed by the rank tree past
        // it; or whole on every card, by name (the grid's groups, a narrow cache, a diagnostic)
        let layouts: Vec<Result<(usize, usize), &'static str>> = std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => engine.attention_layout(ranks),
                ResidentEngine::Mixed(engine) => engine.attention_layout(ranks),
            })
            .collect();
        let output_splits = match &self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(engine) => engine.output_splits(ranks),
            ResidentEngine::Mixed(engine) => engine.output_splits(ranks),
        };
        let attention = attention_label(&layouts, ranks, output_splits);
        // **What the group is composed as** (ABI 24 group 26): the facts its load settled, which the
        // host records with the model's pinned versions
        let compressed = match &self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(engine) => engine.tensor_exchange_compressed(),
            ResidentEngine::Mixed(engine) => engine.tensor_exchange_compressed(),
        };
        let bf16 = self.engine.tensor_exchange_bf16();
        self.tensor_composition = Some(composition_of(
            ranks,
            &layouts,
            &exchange,
            crate::kernels::product::canonical_depth(),
            (compressed, bf16),
        ));
        let held: Vec<String> = std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => engine.weight_arena_bytes(),
                ResidentEngine::Mixed(engine) => engine.weight_arena_bytes(),
            })
            .map(|bytes| bytes.to_string())
            .collect();
        eprintln!(
            "tenta-backend-amd span road=tensor cards={ranks} devices={distinct} pool_blocks={} links={} sum={sum} exchange={} attention={attention} residency={residency} canonical_depth={} weights_held={} hardware={}{}",
            blocks.join(","),
            links.join(","),
            exchange.label(),
            // the depth the MXFP4 contraction splits are cut at (ADR-0049 S24-3)
            crate::kernels::product::canonical_depth(),
            held.join(","),
            if verified { "verified" } else { "unverified" },
            if emulated {
                format!(" mode=\"{}\"", crate::kernels::group::EMULATION_LABEL)
            } else {
                String::new()
            }
        );
        // **A member across plugin instances** (ABI 25): which ranks this process runs and the road
        // to the others — loopback or a network alike to this process, never a hardware claim
        if member.is_some() {
            eprintln!(
                "tenta-backend-amd span road=tensor member ranks={first}..{} of {ranks} link=relay \
                 exchange=host-staged hardware=unverified",
                first + local
            );
        }
        self.tensor = true;
        Ok(self)
    }

    /// **The startup measurement** (ADR-0049 decision 9, slice S24-9), run on every card of the
    /// connected group before its first pass:
    ///
    /// - **every pair's link**: a ping-pong of one row and one of the widest pass, each repeated
    ///   [`PROBE_REPEATS`] times, its median's figures printed as the topology description's own
    ///   `link` statement (`exchange::link_line`), which an operator hands the planner;
    /// - **past a pair, both algorithms at every pass width**: [`PROBE_REPEATS`] timed runs of each
    ///   algorithm's all-reduces at each `PassClass`'s rows, the slowest card's time a run, their
    ///   median the class's figure; the shared rule (`ExchangeChoice::measured`) chooses, and every
    ///   card is given the one choice.
    ///
    /// A pair keeps its mirrored one-shot road; its links are measured and printed. Figures taken
    /// on emulated ranks are labelled so and are no machine's (ADR-0049 decision 1).
    fn measure_exchange(
        &mut self,
        ranks: usize,
        links: &[String],
        emulated: bool,
    ) -> AmdPluginResult<tenta_tensor_parallel::exchange::ExchangeChoice> {
        use tenta_tensor_parallel::exchange::{
            ExchangeChoice, ExchangeTiming, PassClass, RoundTrips, link_figures, link_line,
            median_us,
        };
        use tenta_tensor_parallel::partition::ExchangeAlgorithm;
        let refuse = |error: String| {
            eprintln!("tenta-backend-amd span road=tensor refused: {error}");
            AmdPluginRefusal::SpanRefused(error)
        };
        let widest = match &self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(engine) => engine.tensor_widest_rows(),
            ResidentEngine::Mixed(engine) => engine.tensor_widest_rows(),
        };
        let started = std::time::Instant::now();
        // **A member's own pairs meet its own cards alone** (ADR-0049 slice S24-13b): a ping-pong
        // between two of its ranks takes no remote rank's part, so the members time their own
        // pairs at once, each on its own cards, and the pairs that cross over their links
        let local_meeting = self
            .member_link
            .as_ref()
            .map(|_| TensorMeeting::new(self.stages.len() + 1));
        let local_meeting = local_meeting.as_deref();
        // every pair's link: one row and the widest pass, each a median of repeats
        for (a, b) in (0..ranks).flat_map(|a| (a + 1..ranks).map(move |b| (a, b))) {
            // **A pair across plugin instances** (ABI 25) is timed over the member's link: a
            // ping-pong of the same bytes from this member's rank to the remote one, through the
            // relay and the host's connection, which is the road its partials take
            if let Some(link) = self.member_link.clone()
                && (link.is_remote(a) || link.is_remote(b))
            {
                self.measure_remote_link(&link, (a, b), widest, emulated)?;
                continue;
            }
            let mut measured = Vec::with_capacity(2);
            for rows in [1, widest] {
                let mut times = Vec::with_capacity(PROBE_REPEATS);
                let mut carried = 0;
                for _ in 0..PROBE_REPEATS {
                    let word = move |engine: &mut ResidentEngine| -> io::Result<_> {
                        match engine {
                            ResidentEngine::Whisper(_)
                            | ResidentEngine::Vision(_)
                            | ResidentEngine::PostNorm(_)
                            | ResidentEngine::Nano(_) => unreachable!(
                                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                            ),
                            ResidentEngine::Dense(engine) => engine.tensor_probe_round_trips(
                                (a, b),
                                rows,
                                PROBE_TRIPS,
                                local_meeting,
                            ),
                            ResidentEngine::Mixed(engine) => engine.tensor_probe_round_trips(
                                (a, b),
                                rows,
                                PROBE_TRIPS,
                                local_meeting,
                            ),
                        }
                    };
                    let (lead, followers) = self.probe_group(word)?;
                    if let Some((bytes, time)) =
                        std::iter::once(lead).chain(followers).flatten().next()
                    {
                        carried = bytes;
                        times.push(time.as_secs_f64() * 1e6);
                    }
                }
                let micros = median_us(&times).ok_or_else(|| {
                    refuse(format!(
                        "the ping-pong of ranks {a} and {b} answered no time"
                    ))
                })?;
                measured.push(RoundTrips {
                    bytes: carried,
                    trips: PROBE_TRIPS,
                    micros,
                });
            }
            let road = links
                .iter()
                .find_map(|label| label.strip_prefix(&format!("{a}-{b}:")))
                .unwrap_or("peer");
            let figures = link_figures(measured[0], measured[1]);
            self.tensor_links
                .push(measured_link(a, b, road, figures.as_ref().ok()));
            let line = match figures {
                Ok(figures) => {
                    let kind = if road == "local" { "peer" } else { road };
                    link_line(a, b, kind, &figures)
                }
                Err(error) => format!("# link {a}-{b}: {error}"),
            };
            eprintln!(
                "tenta-backend-amd span road=tensor measured {line} one_row_hop_us={:.1} widest_hop_us={:.1}{}",
                measured[0].one_way_us(),
                measured[1].one_way_us(),
                if emulated || road == "local" {
                    format!(" mode=\"{}\"", crate::kernels::group::EMULATION_LABEL)
                } else {
                    String::new()
                }
            );
        }
        let choice = match ranks {
            2 => ExchangeChoice::unmeasured(2),
            _ => {
                let mut timings = Vec::with_capacity(PassClass::ALL.len());
                for class in PassClass::ALL {
                    let rows = class.probe_rows(widest);
                    let rounds = if class == PassClass::Chunk {
                        PROBE_CHUNK_ROUNDS
                    } else {
                        PROBE_ROUNDS
                    };
                    let mut medians = [0.0; 2];
                    for (at, algorithm) in [ExchangeAlgorithm::OneShot, ExchangeAlgorithm::TwoShot]
                        .into_iter()
                        .enumerate()
                    {
                        let mut times = Vec::with_capacity(PROBE_REPEATS);
                        for _ in 0..PROBE_REPEATS {
                            let word = move |engine: &mut ResidentEngine| -> io::Result<_> {
                                match engine {
                                    ResidentEngine::Whisper(_)
                                    | ResidentEngine::Vision(_)
                                    | ResidentEngine::PostNorm(_)
                                    | ResidentEngine::Nano(_) => {
                                        unreachable!(
                                            "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                                        )
                                    }
                                    ResidentEngine::Dense(engine) => {
                                        engine.tensor_probe_exchange(rows, algorithm, rounds)
                                    }
                                    ResidentEngine::Mixed(engine) => {
                                        engine.tensor_probe_exchange(rows, algorithm, rounds)
                                    }
                                }
                            };
                            let (lead, followers) = self.probe_group(word)?;
                            // the slowest card's time; none when two-shot cannot cut the width
                            let slowest = std::iter::once(lead)
                                .chain(followers)
                                .map(|time| time.map(|time| time.as_secs_f64() * 1e6))
                                .collect::<Option<Vec<f64>>>()
                                .map(|cards| cards.into_iter().fold(0.0, f64::max));
                            if let Some(time) = slowest {
                                times.push(time / rounds as f64);
                            }
                        }
                        medians[at] = median_us(&times).unwrap_or(f64::NAN);
                    }
                    // a width two-shot cannot cut keeps one-shot: the tie
                    let [one, two] = medians;
                    let two = if two.is_finite() { two } else { one };
                    eprintln!(
                        "tenta-backend-amd span road=tensor measured exchange class={} rows={rows} one_shot_us={one:.1} two_shot_us={two:.1}{}",
                        class.name(),
                        if emulated {
                            format!(" mode=\"{}\"", crate::kernels::group::EMULATION_LABEL)
                        } else {
                            String::new()
                        }
                    );
                    timings.push(ExchangeTiming {
                        class,
                        rows,
                        one_shot_us: one,
                        two_shot_us: two,
                    });
                }
                // **Members choose by one measurement** (ADR-0049 slice S24-13b): each states its
                // own timings and every member folds every statement the same way, the slowest
                // member's time a class, so the members of one group never run two exchanges
                if let Some(link) = self.member_link.clone() {
                    timings = self.agree_timings(&link, &timings, emulated)?;
                }
                ExchangeChoice::measured(ranks, &timings)
                    .map_err(|error| refuse(error.to_string()))?
            }
        };
        // **What runs** (S24-9 review L5): a class whose width two-shot cannot cut stays one-shot
        let cuts = |rows: usize| match &self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(engine) => engine.tensor_two_shot_cuts(rows),
            ResidentEngine::Mixed(engine) => engine.tensor_two_shot_cuts(rows),
        };
        let choice = choice.one_shot_where(|class| !cuts(class.probe_rows(widest)));
        // **Every member runs the one exchange** (S24-13b): the choice compared before the first
        // pass, so members that forced or folded differently are refused by name, not at a gate
        if let Some(link) = self.member_link.clone() {
            let label = choice.label();
            for (rank, theirs) in link
                .agree_round(
                    crate::kernels::remote::AGREE_EXCHANGE_CHOICE,
                    label.as_bytes(),
                )
                .map_err(|error| refuse(error.to_string()))?
            {
                if theirs != label.as_bytes() {
                    return Err(refuse(format!(
                        "rank {rank} of the group chose the exchange {} and this member {label}: \
                         the members would run different exchanges",
                        String::from_utf8_lossy(&theirs)
                    )));
                }
            }
        }
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => engine.tensor_set_exchange(choice),
                ResidentEngine::Mixed(engine) => engine.tensor_set_exchange(choice),
            }
            .map_err(|error| refuse(error.to_string()))?;
        }
        eprintln!(
            "tenta-backend-amd span road=tensor measured startup_ms={:.1} exchange={}",
            started.elapsed().as_secs_f64() * 1e3,
            choice.label()
        );
        Ok(choice)
    }

    /// **The timings every member chooses by** (ADR-0049 slice S24-13b): this member's `own`
    /// stated to every remote rank (agreement round 1), every remote statement read back, and all
    /// of them folded into the slowest member's time a class (`exchange::slowest_member`), printed.
    fn agree_timings(
        &self,
        link: &crate::kernels::remote::MemberLink,
        own: &[tenta_tensor_parallel::exchange::ExchangeTiming],
        emulated: bool,
    ) -> AmdPluginResult<Vec<tenta_tensor_parallel::exchange::ExchangeTiming>> {
        use tenta_tensor_parallel::exchange::{
            decode_member_timings, encode_member_timings, slowest_member,
        };
        let refuse = |error: String| {
            eprintln!("tenta-backend-amd span road=tensor refused: {error}");
            AmdPluginRefusal::SpanRefused(error)
        };
        let stated = encode_member_timings(own).map_err(|error| refuse(error.to_string()))?;
        let mut others = Vec::new();
        for (rank, theirs) in link
            .agree_round(crate::kernels::remote::AGREE_EXCHANGE_TIMINGS, &stated)
            .map_err(|error| refuse(error.to_string()))?
        {
            others.push(
                decode_member_timings(&theirs)
                    .map_err(|error| refuse(format!("rank {rank}'s timings: {error}")))?,
            );
        }
        let folded = slowest_member(own, &others).map_err(|error| refuse(error.to_string()))?;
        for timing in &folded {
            eprintln!(
                "tenta-backend-amd span road=tensor agreed exchange class={} rows={} one_shot_us={:.1} two_shot_us={:.1} statements_read={}{}",
                timing.class.name(),
                timing.rows,
                timing.one_shot_us,
                timing.two_shot_us,
                others.len() + 1,
                if emulated {
                    format!(" mode=\"{}\"", crate::kernels::group::EMULATION_LABEL)
                } else {
                    String::new()
                }
            );
        }
        Ok(folded)
    }

    /// **The startup measurement of a pair across plugin instances** (ABI 25 group 27): a member
    /// that runs one of the two ranks times a ping-pong of one row and one of the widest pass to
    /// the other over its link, [`PROBE_REPEATS`] times each, and prints and answers the remote
    /// road's figures; a pair of two remote ranks is answered unmeasured (its own members time it).
    fn measure_remote_link(
        &mut self,
        link: &crate::kernels::remote::MemberLink,
        (a, b): (usize, usize),
        widest: usize,
        emulated: bool,
    ) -> AmdPluginResult<()> {
        use tenta_tensor_parallel::exchange::{RoundTrips, link_figures, link_line, median_us};
        let refuse = |error: String| {
            eprintln!("tenta-backend-amd span road=tensor refused: {error}");
            AmdPluginRefusal::SpanRefused(error)
        };
        let ends = match (link.is_remote(a), link.is_remote(b)) {
            (false, true) => Some((a, b)),
            (true, false) => Some((b, a)),
            _ => None,
        };
        let Some(ends) = ends else {
            self.tensor_links.push(measured_link(a, b, "remote", None));
            return Ok(());
        };
        let row_bytes = match &self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(engine) => engine.tensor_row_bytes(),
            ResidentEngine::Mixed(engine) => engine.tensor_row_bytes(),
        };
        let mut measured = Vec::with_capacity(2);
        for rows in [1, widest] {
            let bytes = rows * row_bytes;
            let mut times = Vec::with_capacity(PROBE_REPEATS);
            for _ in 0..PROBE_REPEATS {
                let elapsed = link
                    .ping(ends, bytes, PROBE_TRIPS)
                    .map_err(|error| refuse(format!("the link of ranks {a} and {b}: {error}")))?;
                times.push(elapsed.as_secs_f64() * 1e6);
            }
            let micros = median_us(&times)
                .ok_or_else(|| refuse(format!("the link of ranks {a} and {b} answered no time")))?;
            measured.push(RoundTrips {
                bytes,
                trips: PROBE_TRIPS,
                micros,
            });
        }
        let figures = link_figures(measured[0], measured[1]);
        self.tensor_links
            .push(measured_link(a, b, "remote", figures.as_ref().ok()));
        let line = match figures {
            Ok(figures) => link_line(a, b, "network", &figures),
            Err(error) => format!("# link {a}-{b}: {error}"),
        };
        eprintln!(
            "tenta-backend-amd span road=tensor measured {line} one_row_hop_us={:.1} widest_hop_us={:.1} road=remote{}",
            measured[0].one_way_us(),
            measured[1].one_way_us(),
            if emulated {
                format!(" mode=\"{}\"", crate::kernels::group::EMULATION_LABEL)
            } else {
                String::new()
            }
        );
        Ok(())
    }

    /// **The geometry a member states at the seal** (ABI 25): a digest of what every member of one
    /// group cuts alike — the model's snapshot, the group's size, the vocabulary, the seats, the
    /// window and pool, the canonical depth, the exchange precision and every local rank's attention
    /// layout — compared with every remote rank's (`remote::MemberLink::agree`).
    /// **This member's pool as round 3 states it**: the least `(card blocks, store blocks)` over its
    /// ranks, a card's blocks what its pool may reach (the KV ring's off it), the store's its host
    /// tier's slots (zero without one).
    fn member_pool(&self) -> (u64, u64) {
        std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => (0, 0),
                ResidentEngine::Dense(engine) => (engine.kv_pool().blocks() as u64, 0),
                ResidentEngine::Mixed(engine) => {
                    let store = engine.host_tier().map_or(0, |tier| tier.1 as u64);
                    (
                        (engine.kv_pool().blocks() as u64).saturating_sub(store),
                        store,
                    )
                }
            })
            .fold((u64::MAX, u64::MAX), |least, (card, store)| {
                (least.0.min(card), least.1.min(store))
            })
    }

    fn member_digest(&self, ranks: usize) -> io::Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(b"tentaforge-tensor-member/1");
        hash.update(self.snapshot.digest);
        for word in [
            ranks as u64,
            self.vocabulary as u64,
            self.seats as u64,
            self.window,
            u64::from(crate::kernels::product::canonical_depth()),
        ] {
            hash.update(word.to_le_bytes());
        }
        // **The group's geometry, once** (ADR-0049 slice S24-13b): every card of this member must
        // cut it alike, and it is hashed once, so members that run different numbers of ranks
        // state one digest for one group
        // **under the one byte budget, the pool kind and the host store's slots too** (ABI 50): every
        // rank spills the same blocks into the same store slots, so members whose stores hold
        // different counts, or whose pools are accounted differently, are not one group
        type Geometry = (usize, Result<usize, &'static str>, bool, Option<usize>);
        let geometry = |engine: &ResidentEngine| -> Geometry {
            let (blocks, layout, compressed, budget) = match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) => (
                    engine.kv_pool().blocks(),
                    engine.attention_layout(ranks),
                    engine.tensor_exchange_compressed(),
                    None,
                ),
                ResidentEngine::Mixed(engine) => (
                    engine.kv_pool().blocks(),
                    engine.attention_layout(ranks),
                    engine.tensor_exchange_compressed(),
                    engine
                        .record_budget()
                        .map(|_| engine.host_tier().map_or(0, |tier| tier.1)),
                ),
            };
            // a rank's own share of the key heads differs by rank; the group's layout is what
            // every member must cut alike
            (blocks, layout.map(|(_, slices)| slices), compressed, budget)
        };
        let first = geometry(&self.engine);
        if let Some(at) = self
            .stages
            .iter()
            .position(|engine| geometry(engine) != first)
        {
            return Err(io::Error::other(format!(
                "card {} of this member cut another geometry than its first (pool, layout, \
                 exchange precision, pool kind or host store)",
                at + 1
            )));
        }
        let (blocks, layout, compressed, budget) = first;
        hash.update((blocks as u64).to_le_bytes());
        hash.update(u64::from(compressed).to_le_bytes());
        // a pool cut at its size hashes nothing more, so its members' digest is unchanged
        if let Some(store_slots) = budget {
            hash.update(b"one-budget");
            hash.update((store_slots as u64).to_le_bytes());
        }
        // the wire the partials cross as (TF-P02-104): members on another wire are not one group
        hash.update(u64::from(self.engine.tensor_exchange_bf16()).to_le_bytes());
        match layout {
            Ok(slices) => {
                hash.update([1]);
                hash.update((slices as u64).to_le_bytes());
            }
            Err(reason) => {
                hash.update([0]);
                hash.update(reason.as_bytes());
            }
        }
        Ok(hash.finalize().into())
    }

    /// **The links of this tensor group as its startup measurement timed them** (ABI 23 group 25
    /// `get_tensor_links`): one a pair, `(0, 1), (0, 2), ..`; none for a model that is no group.
    #[must_use]
    pub fn tensor_links(&self) -> &[tenta_device::plugin::repr::TensorLinkRepr] {
        if self.tensor { &self.tensor_links } else { &[] }
    }

    /// **What this model is composed as** (ABI 24 group 26 `get_tensor_composition`): a tensor
    /// group's facts as its load settled them, the Nano pair's host sum (ADR-0049 amendment of 2026-12-23), or one rank —
    /// one card, or a span of layer stages, each layer whole on one card — at the backend's canonical depth.
    #[must_use]
    pub fn tensor_composition(&self) -> tenta_device::plugin::repr::TensorCompositionRepr {
        if matches!(self.engine, ResidentEngine::Nano(_)) {
            return tenta_device::plugin::repr::TensorCompositionRepr::NANO_HOST_PAIR;
        }
        match (self.tensor, self.tensor_composition) {
            (true, Some(composition)) => composition,
            _ => tenta_device::plugin::repr::TensorCompositionRepr::single(
                crate::kernels::product::canonical_depth(),
            ),
        }
    }

    /// **One probe word on every card** ([`run_group`]): every card's answer, or — when any card
    /// failed — every card released and the load refused.
    fn probe_group<T: Send>(
        &mut self,
        word: impl FnOnce(&mut ResidentEngine) -> io::Result<T> + Send + Copy,
    ) -> AmdPluginResult<(T, Vec<T>)> {
        let (lead, followers) = run_group(
            &mut self.engine,
            word,
            self.stages.iter_mut().map(|engine| (engine, word)),
        );
        match group_outcome(&lead, &followers) {
            GroupOutcome::Answered => Ok((
                lead.map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?,
                followers
                    .into_iter()
                    .collect::<io::Result<Vec<T>>>()
                    .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?,
            )),
            _ => {
                let error = first_error(lead, followers);
                for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
                    match engine {
                        ResidentEngine::Whisper(_)
                        | ResidentEngine::Vision(_)
                        | ResidentEngine::PostNorm(_)
                        | ResidentEngine::Nano(_) => unreachable!(
                            "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                        ),
                        ResidentEngine::Dense(engine) => engine.tensor_break_up(),
                        ResidentEngine::Mixed(engine) => engine.tensor_break_up(),
                    }
                }
                eprintln!(
                    "tenta-backend-amd span road=tensor refused: the startup measurement failed: {error}"
                );
                Err(AmdPluginRefusal::SpanRefused(format!(
                    "the startup measurement failed: {error}"
                )))
            }
        }
    }

    /// **Settles the answers of a word run on every card** ([`group_outcome`]): every card refusing
    /// alike before anything moved is the word's refusal, and the model is not fenced. Any other
    /// failure leaves the cards where they may not agree, so every card is released from waiting for
    /// the others and the model is fenced.
    fn settle_group<A, B>(
        &mut self,
        refusal: fn(&io::Error) -> AmdPluginRefusal,
        results: (io::Result<A>, Vec<io::Result<B>>),
    ) -> AmdPluginResult<(A, Vec<B>)> {
        let (lead, followers) = results;
        let mut outcome = group_outcome(&lead, &followers);
        // **a Gemma 4 group's room shortfall on every rank is its ordinary `BUSY`**, as one card's is: its step maps
        // every lane's rows before any wave runs or any rank meets, so ranks that all refused for room moved nothing
        // (the rows a rank mapped before its refusal stay, as a refused rehearsal's do)
        if matches!(outcome, GroupOutcome::Broken)
            && self.gemma4_group()
            && std::iter::once(lead.as_ref().err())
                .chain(followers.iter().map(|result| result.as_ref().err()))
                .all(|error| error.is_some_and(gemma4_refused_for_room))
        {
            outcome = GroupOutcome::Refused;
        }
        match outcome {
            GroupOutcome::Answered => {
                let lead = lead.map_err(|error| refusal(&error))?;
                let followers = followers
                    .into_iter()
                    .collect::<io::Result<Vec<B>>>()
                    .map_err(|error| refusal(&error))?;
                Ok((lead, followers))
            }
            GroupOutcome::Refused => Err(refusal(&first_error(lead, followers))),
            GroupOutcome::Broken => {
                let error = first_error(lead, followers);
                for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
                    match engine {
                        ResidentEngine::Whisper(_)
                        | ResidentEngine::Vision(_)
                        | ResidentEngine::PostNorm(_)
                        | ResidentEngine::Nano(_) => unreachable!(
                            "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                        ),
                        ResidentEngine::Dense(engine) => engine.tensor_break_up(),
                        ResidentEngine::Mixed(engine) => engine.tensor_break_up(),
                    }
                }
                let cause = format!("tensor-parallel word: {error}");
                eprintln!("tenta-backend-amd span road=tensor fenced: {cause}");
                self.fenced = Some(cause.clone());
                Err(AmdPluginRefusal::SpannedModelFenced(cause))
            }
        }
    }

    /// **Settles a rehearsal on every card** ([`rehearse_cards`]): every card rehearsed, or none
    /// needed to (`None`), runs the pass; a card that refused while every other rehearsed or
    /// refused before anything moved is the word's refusal, unfenced (a room shortfall on one rank is
    /// the whole group's ordinary `BUSY`, and no rank waited at a meeting). No row moved, though the
    /// cards that rehearsed keep their mapped rows, spills and backed extents and the refusing card
    /// does not, so their room figures may differ until the retry ([`RehearsalOutcome::Refused`]).
    /// Anything else breaks the group up and fences the model, as a word's failure does.
    fn settle_rehearsal(
        &mut self,
        refusal: fn(&io::Error) -> AmdPluginRefusal,
        answers: Option<Vec<io::Result<()>>>,
    ) -> AmdPluginResult<()> {
        let Some(answers) = answers else {
            return Ok(());
        };
        match rehearsal_outcome(&answers) {
            RehearsalOutcome::Rehearsed => Ok(()),
            RehearsalOutcome::Refused => {
                let error = answers
                    .into_iter()
                    .find_map(Result::err)
                    .unwrap_or_else(|| io::Error::other("a refused rehearsal"));
                let refused = rehearsal_refusal(refusal, &error);
                eprintln!("tenta-backend-amd span road=tensor rehearsal refused: {refused}");
                Err(refused)
            }
            RehearsalOutcome::Broken => {
                let mut answers = answers.into_iter();
                let lead = answers.next().unwrap_or(Ok(()));
                let followers: Vec<io::Result<()>> = answers.collect();
                // a card past a refusal: never every card's refusal, so the group is fenced
                let lead = match (lead, followers.iter().all(Result::is_ok)) {
                    (Ok(()), true) => Err(io::Error::other("a rehearsal broke on no card")),
                    (lead, _) => lead,
                };
                self.settle_group(refusal, (lead.map_err(super::resident::moved), followers))
                    .map(|_| ())
            }
        }
    }

    /// **Whether this group rehearses its passes** ([`rehearse_cards`]): an in-process group, every
    /// rank on a card of this process. A member of a group across processes states its words to the
    /// other hosts before it runs them, so a refusal of its own is the group's break as before.
    fn rehearses(&self) -> bool {
        self.member.is_none() && self.member_link.is_none()
    }

    /// **Whether this group is Gemma 4's program on every rank in this process**: its first rank answers a step's
    /// picks and rows as one card does (`resident::gemma4_answers`).
    fn gemma4_group(&self) -> bool {
        self.member.is_none()
            && self.member_link.is_none()
            && std::iter::once(&self.engine).chain(self.stages.iter()).all(
                |engine| matches!(engine, ResidentEngine::Dense(engine) if engine.runs_gemma4()),
            )
    }

    /// **Whether a Gemma 4 group drafts with its drafter split by key heads**: a rank's share attached to every rank's
    /// program (`split_gemma4_drafter`), so a draft runs on every rank in one frame.
    pub(super) fn gemma4_split_drafts(&self) -> bool {
        self.gemma4_group()
            && std::iter::once(&self.engine)
                .chain(self.stages.iter())
                .all(|engine| {
                    matches!(engine, ResidentEngine::Dense(engine)
                        if engine.gemma4_program().is_some_and(|program| program.dflash().is_some()))
                })
    }

    /// **Whether a routed stream's pair drafts with the shared DFlash 2 drafter split by key heads**: a rank's share
    /// attached to every rank's engine (`split_stream_drafter`), so a draft runs on every rank in one frame.
    pub(super) fn stream_split_drafts(&self) -> bool {
        self.member.is_none()
            && self.member_link.is_none()
            && !self.stages.is_empty()
            && std::iter::once(&self.engine).chain(self.stages.iter()).all(
                |engine| matches!(engine, ResidentEngine::Mixed(engine) if engine.drafts_shared()),
            )
    }

    /// **One draft word of a routed stream's pair whose shared DFlash 2 drafter is split by key heads** (as
    /// [`Self::gemma4_group_draft`]): every rank notes the ask and must hold the seat a verify shadow; rank zero, which
    /// runs the whole head and the selector, plans the passes and every other rank adopts its plan (its asks noted and
    /// its blocks mapped alike); every rank then runs the passes at once, its share of every layer summed with the
    /// other's in one frame, and rank zero answers. Where a rank cannot map a seat of the plan no rank drafts, and the
    /// seat proposes what kept drafts give; a draft that fails lets the seat's context go on every rank.
    fn stream_group_draft(
        &mut self,
        seat: usize,
        last_token: u32,
        want: usize,
    ) -> AmdPluginResult<Vec<u32>> {
        let failed = |error: io::Error| AmdPluginRefusal::DraftPassFailed(error.to_string());
        fn mixed(
            engine: &mut ResidentEngine,
        ) -> io::Result<&mut crate::kernels::schedule::ScheduleEngine> {
            match engine {
                ResidentEngine::Mixed(engine) => Ok(engine.as_mut()),
                _ => Err(io::Error::other(
                    "a routed stream group's rank of another engine",
                )),
            }
        }
        // (an ask keeps the seat feeding the drafter on every rank: the shared idle rule, fed alike)
        let mut lacks = None;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            let engine = mixed(engine).map_err(failed)?;
            if engine.lacks_verify_shadow(seat).map_err(failed)? && lacks.is_none() {
                lacks = Some(engine.verify_shadow_room_short(seat, 1).detail);
            }
            engine.note_draft_asked(seat);
        }
        if let Some(short) = lacks {
            return Err(AmdPluginRefusal::PoolRoomShort(short));
        }
        // (a parked seat catches up on every rank first, each over its own taps: `ScheduleEngine::shared_drafter_catch_up`)
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            let engine = mixed(engine).map_err(failed)?;
            let position = engine.folded_positions(Seat::admitted(seat));
            engine
                .shared_drafter_catch_up(seat, position)
                .map_err(failed)?;
        }
        let lead = mixed(&mut self.engine).map_err(failed)?;
        let position = lead.folded_positions(Seat::admitted(seat));
        let requests = [(seat, position, last_token)];
        let mut plan = lead.shared_plan_draft(&requests, want).map_err(failed)?;
        let mut plans = Vec::with_capacity(self.stages.len());
        let mut mapped = true;
        for engine in &mut self.stages {
            let (adopted, held) = mixed(engine)
                .and_then(|engine| engine.shared_adopt_draft(&requests, want, &plan.drafting))
                .map_err(failed)?;
            mapped &= held;
            plans.push(adopted);
        }
        if !mapped {
            plan.drafting.clear();
            for adopted in &mut plans {
                adopted.drafting.clear();
            }
        }
        let requests = &requests;
        let run = |engine: &mut ResidentEngine,
                   plan: tenta_pool_runtime::draft_contexts::DraftPlan,
                   answers: bool| {
            mixed(engine)
                .and_then(|engine| engine.shared_group_run_draft(requests, want, plan, answers))
        };
        let results = run_group(
            &mut self.engine,
            |engine| run(engine, plan, true),
            self.stages.iter_mut().zip(plans).map(|(engine, plan)| {
                (engine, move |engine: &mut ResidentEngine| {
                    run(engine, plan, false)
                })
            }),
        );
        // **A split draft settles as every word of the group does** (`settle_group`, the review of cbf15f7a4): every
        // rank refusing before it moved is the draft's refusal, and a rank that failed after the ranks met breaks the
        // group up and fences the model, as the target's words do; either way the seat's drafter context is let go
        match self.settle_group(
            |error| AmdPluginRefusal::DraftPassFailed(error.to_string()),
            results,
        ) {
            Ok((answers, _)) => Ok(answers.into_iter().next().unwrap_or_default()),
            Err(refusal) => {
                for engine in self.mixed_cards_mut() {
                    engine.shared_drafter_release(seat);
                }
                Err(refusal)
            }
        }
    }

    /// **One draft word of a Gemma 4 group whose drafter is split by key heads** (ADR-0049, the drafter's cache split as
    /// the target's): the drafter's card (the last rank) plans the passes, each other rank takes that plan (its asks
    /// noted and its blocks mapped alike, `Gemma4Engine::adopt_draft`), and every rank runs the passes at once, its share
    /// of every layer summed with the others' in one frame; the drafter's card answers. Where a rank cannot map a seat of
    /// the plan no rank drafts, and the seat proposes what kept drafts give.
    fn gemma4_group_draft(
        &mut self,
        seat: usize,
        last_token: u32,
        want: usize,
    ) -> AmdPluginResult<Vec<u32>> {
        let failed = |error: io::Error| AmdPluginRefusal::DraftPassFailed(error.to_string());
        fn program(
            engine: &mut ResidentEngine,
        ) -> io::Result<&mut crate::kernels::gemma4::Gemma4Engine> {
            match engine {
                ResidentEngine::Dense(engine) => engine
                    .gemma4_program_mut()
                    .ok_or_else(|| io::Error::other("a Gemma 4 rank without its program")),
                _ => Err(io::Error::other("a Gemma 4 group's rank of another engine")),
            }
        }
        if matches!(self.stages.last(), Some(ResidentEngine::Dense(engine)) if engine.gemma4_drafts_nothing())
        {
            return Ok(Vec::new());
        }
        // the positions a dense seat holds: the drafter drafts the block after them
        let position = self.written.get(seat).copied().flatten().unwrap_or(0) as usize;
        let requests = [(seat, position, last_token)];
        let last = self
            .stages
            .last_mut()
            .ok_or_else(|| failed(io::Error::other("a group of one card")))?;
        let plan = program(last).and_then(|program| program.plan_draft(&requests, want));
        let mut plan = plan.map_err(failed)?;
        let mut plans = Vec::with_capacity(self.stages.len() + 1);
        let mut mapped = true;
        let others = self.stages.len() - 1;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut().take(others)) {
            let (adopted, held) = program(engine)
                .and_then(|program| program.adopt_draft(&requests, want, &plan.drafting))
                .map_err(failed)?;
            mapped &= held;
            plans.push(adopted);
        }
        if !mapped {
            plan.drafting.clear();
            for adopted in &mut plans {
                adopted.drafting.clear();
            }
        }
        plans.push(plan);
        let mut plans = plans.into_iter();
        let lead = plans
            .next()
            .ok_or_else(|| failed(io::Error::other("no plan for the first rank")))?;
        let requests = &requests;
        fn run(
            engine: &mut ResidentEngine,
            requests: &[(usize, usize, u32)],
            want: usize,
            plan: tenta_pool_runtime::draft_contexts::DraftPlan,
        ) -> io::Result<Vec<Vec<u32>>> {
            match engine {
                ResidentEngine::Dense(engine) => {
                    engine.gemma4_group_run_draft(requests, want, plan)
                }
                _ => Err(io::Error::other("a Gemma 4 group's rank of another engine")),
            }
        }
        let (first, rest) = run_group(
            &mut self.engine,
            |engine| run(engine, requests, want, lead),
            self.stages.iter_mut().zip(plans).map(|(engine, plan)| {
                (engine, move |engine: &mut ResidentEngine| {
                    run(engine, requests, want, plan)
                })
            }),
        );
        first.map_err(failed)?;
        let mut answered = None;
        for result in rest {
            answered = Some(result.map_err(failed)?);
        }
        Ok(answered
            .and_then(|answers| answers.into_iter().next())
            .unwrap_or_default())
    }

    /// **One step of a tensor-parallel model on `seat`**: a decode of one token, as a batch of one
    /// on both cards, or a prompt's passes run alike on both. The first card answers the row.
    pub(super) fn tensor_step(
        &mut self,
        seat: usize,
        request: &StepRequest,
        into: Option<&mut [f32]>,
    ) -> AmdPluginResult<Duration> {
        let first = usize::try_from(request.first_position)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position past the host"))?;
        let chosen = Seat::admitted(seat);
        // **A hybrid model's single step is the one card's single step on every card**
        // (TF-P02-095 S9): one row through the single-token products, which read the weights as a
        // stream at a rate the sixteen-row tile of a batched step does not reach (`Mxfp4GemmF16T1`
        // against `T16`), and which answer the same row bit for bit (the row-exact rule).
        if let (Some(token), ResidentEngine::Mixed(_)) = (request.decode_token(), &self.engine) {
            let into = super::resident::decode_row(into)?;
            self.admit_unfenced()?;
            let vocabulary = self.vocabulary;
            scratch(&mut self.tensor_rows, self.stages.len(), vocabulary);
            if self.rehearses() {
                let held = &mut self.tensor_rows;
                let answers = rehearse_cards(
                    std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                    &[(seat, first + 1)],
                    &[],
                    |rank, engine| {
                        engine.select_seat(chosen)?;
                        let row = match rank.checked_sub(1) {
                            None => &mut *into,
                            Some(at) => held
                                .get_mut(at)
                                .map(Vec::as_mut_slice)
                                .ok_or_else(|| io::Error::other("a card's scratch row"))?,
                        };
                        engine.decode_logits_into(token, first, row).map(|_| ())
                    },
                );
                self.settle_rehearsal(device_refusal, answers)?;
            }
            let step = move |engine: &mut ResidentEngine, row: &mut [f32]| {
                engine.select(chosen)?;
                match engine {
                    ResidentEngine::Whisper(_)
                    | ResidentEngine::Vision(_)
                    | ResidentEngine::PostNorm(_)
                    | ResidentEngine::Nano(_) => unreachable!(
                        "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                    ),
                    ResidentEngine::Mixed(engine) => engine.decode_logits_into(token, first, row),
                    ResidentEngine::Dense(_) => {
                        Err(io::Error::other("a dense stage of a hybrid group"))
                    }
                }
            };
            // every card but the first answers into its own scratch row
            let results = run_group(
                &mut self.engine,
                |engine| step(engine, into),
                self.stages
                    .iter_mut()
                    .zip(self.tensor_rows.iter_mut())
                    .map(|(engine, held)| {
                        (engine, move |engine: &mut ResidentEngine| {
                            step(engine, held)
                        })
                    }),
            );
            let (elapsed, _) = self.settle_group(device_refusal, results)?;
            return Ok(elapsed);
        }
        if let Some(token) = request.decode_token() {
            let into = super::resident::decode_row(into)?;
            let at = u32::try_from(first).map_err(|_| {
                AmdPluginRefusal::MalformedStepPayload("a position past the device")
            })?;
            let tokens = [token];
            let streams = [BatchStream {
                position: at,
                region: u32::try_from(seat).map_err(|_| {
                    AmdPluginRefusal::MalformedStepPayload("a seat past the device")
                })?,
            }];
            let mut answers = [RowAnswer::Row(into)];
            let (elapsed, _) =
                self.decode_on_every_card(&tokens, &streams, &mut answers, chosen)?;
            return Ok(elapsed);
        }
        // (a lone prompt's joined words run as one pass on every rank of a Gemma 4 pair, the wide wave, where the cards'
        // rings may be promised for it: `prefill_chunk_run` asked that promise of every card before it joined them; and
        // on every rank of a routed stream's group, whose joined pass the engine takes from `set_joined_pass`)
        let joined = match &self.engine {
            ResidentEngine::Dense(engine) => engine.joined_prompt_words(),
            ResidentEngine::Mixed(engine) => engine.joined_prompt_words(),
            _ => None,
        };
        let chunk = joined.map_or(self.precision.pass, |(_, widest)| {
            widest.max(self.precision.pass)
        });
        // **The whole prompt's room is made on every card before any card writes a pass of it**
        // (the ordinary `BUSY` contract, `plugin::error`): rehearsed as one card's word over the
        // whole prompt, which makes its whole reach's room and maps its first pass on each card
        if self.rehearses() {
            self.admit_unfenced()?;
            let rows = match &self.engine {
                ResidentEngine::Mixed(engine) => engine.prompt_rows(request.tokens.len()),
                _ => request.tokens.len(),
            };
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &[(seat, first + rows)],
                &[],
                |_, engine| {
                    engine.select_seat(chosen)?;
                    engine
                        .prefill_span(&request.tokens, first, true)
                        .map(|_| ())
                },
            );
            self.settle_rehearsal(device_refusal, answers)?;
        }
        let mut elapsed = Duration::ZERO;
        let mut offset = 0_usize;
        let mut row = None;
        while offset < request.tokens.len() {
            let width = chunk.min(request.tokens.len() - offset);
            let piece = &request.tokens[offset..offset + width];
            let decide = into.is_some() && offset + width == request.tokens.len();
            let base = first + offset;
            let word = |engine: &mut ResidentEngine| {
                engine.select(chosen)?;
                match engine {
                    ResidentEngine::Whisper(_)
                    | ResidentEngine::Vision(_)
                    | ResidentEngine::PostNorm(_)
                    | ResidentEngine::Nano(_) => unreachable!(
                        "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                    ),
                    ResidentEngine::Dense(engine) => engine.prefill_span(piece, base, decide),
                    ResidentEngine::Mixed(engine) => engine.prefill_span(piece, base, decide),
                }
            };
            self.admit_unfenced()?;
            // a piece refused after an earlier one was written moved the seat: never a refusal
            // without effect (a lost device and a fenced group stay what they are)
            let partial = |refusal: AmdPluginRefusal| match refusal.status() {
                tenta_device::plugin::status::Status::DEVICE_LOST
                | tenta_device::plugin::status::Status::PARTIAL => refusal,
                _ if offset > 0 => AmdPluginRefusal::PromptPartial(format!(
                    "after {offset} tokens of the prompt were written: {refusal}"
                )),
                _ => refusal,
            };
            // **a dense group's piece is rehearsed on every card before any card meets** (its room
            // is made a piece at a time: a prompt past the card writes over its own spilled
            // blocks), so a pool short of room is the piece's refusal and no rank's fault
            if self.rehearses() {
                let reach = base + crate::kernels::chunk::dense_prompt_reach(width);
                let answers = rehearse_dense_cards(
                    std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                    &[(seat, base, reach)],
                    |engine| {
                        engine.set_sequence(chosen)?;
                        engine.prefill_span(piece, base, decide).map(|_| ())
                    },
                );
                self.settle_rehearsal(device_refusal, answers)
                    .map_err(partial)?;
            }
            // **a lone chunk under a cut budget** (ABI 80 on an in-process group): every rank runs the layers rank 0
            // chose, or every rank runs the pass whole
            if width == request.tokens.len() {
                self.order_group_cut(chosen, piece, base, decide)
                    .map_err(|error| device_refusal(&error))?;
            }
            let results = run_group(
                &mut self.engine,
                word,
                self.stages.iter_mut().map(|engine| (engine, word)),
            );
            // (an order no pass took, a word refused before its pass, is no order for the next word)
            for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
                if let ResidentEngine::Mixed(engine) = card {
                    engine.order_cut_layers(None);
                }
            }
            let ((answered, time), _) = self
                .settle_group(device_refusal, results)
                .map_err(partial)?;
            elapsed += time;
            if answered.is_some() {
                row = answered;
            }
            offset += width;
        }
        super::resident::answer_row(into, row)?;
        Ok(elapsed)
    }

    /// **Orders the layers a lone prompt pass of an in-process mixed group runs on every rank** (ABI 80, the pair
    /// scaling series of 2026-12-12, as NVIDIA's dense group does it): every rank is asked where its cut of the pass
    /// would start; where all answer one layer, rank 0 chooses the layers within the word's budget by its own layer time
    /// and every rank runs them, so their segments' exchanges meet and every rank stops at the same layer's end. Where
    /// the ranks disagree (a kept cut one of them gave up), every rank gives its kept cut up and runs the pass whole.
    /// Nothing for a group of another engine.
    fn order_group_cut(
        &mut self,
        chosen: Seat,
        piece: &[u32],
        base: usize,
        decide: bool,
    ) -> io::Result<()> {
        // (nothing to order where rank 0 holds no budget it can use: a word with no budget, a group that cuts nothing)
        if !matches!(&self.engine, ResidentEngine::Mixed(engine) if engine.offers_prompt_cut()) {
            return Ok(());
        }
        let mut starts = Vec::with_capacity(1 + self.stages.len());
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            let ResidentEngine::Mixed(engine) = card else {
                return Ok(());
            };
            engine.select_seat(chosen)?;
            starts.push(engine.cut_start(base, piece, decide));
        }
        let agreed = starts.windows(2).all(|pair| pair[0] == pair[1]);
        let layers = match &self.engine {
            ResidentEngine::Mixed(engine) if agreed => engine.group_cut_layers(base, piece, decide),
            _ => None,
        };
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = card {
                if !agreed {
                    engine.drop_cut_of(chosen.index());
                }
                engine.order_cut_layers(layers);
            }
        }
        Ok(())
    }

    /// Runs a batched decode on every card; the first writes `rows`, the others leave theirs on the
    /// card. Answers the first card's time and the number of rows written.
    fn decode_on_every_card(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        answers: &mut [RowAnswer<'_>],
        chosen: Seat,
    ) -> AmdPluginResult<(Duration, usize)> {
        self.admit_unfenced()?;
        if self.rehearses() {
            let rows: Vec<(usize, usize)> = streams
                .iter()
                .map(|stream| (stream.region as usize, stream.position as usize + 1))
                .collect();
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &rows,
                &[],
                |rank, engine| {
                    engine.select_seat(chosen)?;
                    if rank == 0 {
                        engine.decode_batch_answers(tokens, streams, &mut *answers)
                    } else {
                        engine.decode_batch_logits_rows(tokens, streams, &mut [])
                    }
                    .map(|_| ())
                },
            );
            self.settle_rehearsal(device_refusal, answers)?;
            // a dense group's ranks rehearse the step's room the same way (nothing on a pool
            // without a store, and nothing for a step no rank can refuse for room)
            let begun: Vec<(usize, usize, usize)> = rows
                .iter()
                .map(|&(seat, reach)| (seat, reach.saturating_sub(1), reach))
                .collect();
            let answers = rehearse_dense_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &begun,
                |engine| {
                    engine.set_sequence(chosen)?;
                    engine.decode_batch(tokens, streams).map(|_| ())
                },
            );
            self.settle_rehearsal(device_refusal, answers)?;
        }
        // The other cards leave their rows on the card and take no destinations (review L5).
        let n = tokens.len();
        // **a Gemma 4 group answers on its first rank** as one card does (`gemma4_answers`: a pick drawn on the card,
        // a row copied whole); every other rank draws its picks on its own card and answers nothing
        let gemma4 = self.gemma4_group();
        let follower_draws = gemma4_follower_draws(answers);
        let follower_draws = follower_draws.as_slice();
        let follow = |engine: &mut ResidentEngine| {
            engine.select(chosen)?;
            match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Dense(engine) if gemma4 => {
                    let began = std::time::Instant::now();
                    engine.gemma4_decode_drawn(tokens, streams, follower_draws)?;
                    Ok(began.elapsed())
                }
                ResidentEngine::Dense(engine) => engine.decode_batch(tokens, streams),
                ResidentEngine::Mixed(engine) => {
                    engine.decode_batch_logits_rows(tokens, streams, &mut [])
                }
            }
        };
        let results = run_group(
            &mut self.engine,
            |engine| {
                engine.select(chosen)?;
                match engine {
                    ResidentEngine::Whisper(_)
                    | ResidentEngine::Vision(_)
                    | ResidentEngine::PostNorm(_)
                    | ResidentEngine::Nano(_) => unreachable!(
                        "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                    ),
                    ResidentEngine::Dense(engine) if gemma4 => {
                        let began = std::time::Instant::now();
                        super::resident::gemma4_answers(engine, tokens, streams, answers, false)?;
                        Ok(began.elapsed())
                    }
                    ResidentEngine::Dense(engine) => engine.decode_batch(tokens, streams),
                    ResidentEngine::Mixed(engine) => {
                        engine.decode_batch_answers(tokens, streams, answers)
                    }
                }
            },
            self.stages.iter_mut().map(|engine| (engine, follow)),
        );
        let (elapsed, _) = self.settle_group(device_refusal, results)?;
        // A dense model's rows are read by its head, after every card finished the step.
        let written = match &mut self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(_) if gemma4 => n,
            ResidentEngine::Dense(engine) => {
                let mut rows = super::resident::rows_only(answers)?;
                engine
                    .run_output_head_batch_logits_rows(&mut rows)
                    .map_err(|error| device_refusal(&error))?
            }
            ResidentEngine::Mixed(_) => n,
        };
        Ok((elapsed, written))
    }

    /// **Commits a verify on every card at once** (TF-P02-095 S9): each card replays the kept
    /// positions over its own share of the recurrent state and exchanges nothing, so the cards run
    /// side by side rather than one after the other. Every commit was admitted on every card before
    /// this; a failure of any after it fences the model, as a stage's does.
    pub(super) fn tensor_commit(
        &mut self,
        planned: &[(Seat, usize)],
        pending: &[Option<(u64, u64)>],
    ) -> AmdPluginResult<()> {
        self.admit_unfenced()?;
        let word = |engine: &mut ResidentEngine| {
            super::resident::commit_on(engine, planned, pending).map_err(super::resident::moved)
        };
        let results = run_group(
            &mut self.engine,
            word,
            self.stages.iter_mut().map(|engine| (engine, word)),
        );
        self.settle_group(verify_refusal, results).map(|_| ())
    }

    /// **A draft of a tensor-parallel hybrid model with its head split over the group**
    /// (TF-P02-095 S12 for a pair, ADR-0049 slice S24-10 for any group): the drafter's body runs
    /// on the group's last rank, and every card computes its share of the vocabulary head over the
    /// proposal rows (`ScheduleEngine::draft_split` on the drafter's, `draft_assist` on every
    /// other), which answers exactly the proposals the drafter's card alone makes over the same
    /// head; rank zero also shares the drafter's feed-forwards where it holds their halves. A group
    /// that cannot split this model's drafts drafts on its last rank alone (ADR-0049 decision 7).
    pub(super) fn tensor_draft(
        &mut self,
        seat: usize,
        last_token: u32,
        want: usize,
    ) -> AmdPluginResult<Option<Vec<u32>>> {
        if self.gemma4_split_drafts() {
            return self.gemma4_group_draft(seat, last_token, want).map(Some);
        }
        if self.stream_split_drafts() {
            return self.stream_group_draft(seat, last_token, want).map(Some);
        }
        let failed = |error: io::Error| AmdPluginRefusal::DraftPassFailed(error.to_string());
        // **The ranks of a split drafter are held to one state before they draft** (TF-P02-104,
        // 2026-11-12): the draft run ahead read on the drafter's card, then any seat the ranks do
        // not hold alike forgotten on every card, so a split draft never names a seat one rank holds
        // no context of (which fenced the pair: `seat 6 holds None positions`)
        if let Some(ResidentEngine::Mixed(drafter)) = self.stages.last_mut()
            && drafter.drafts_split_only()
        {
            drafter.settle_ahead();
            self.heal_split_drafter();
        }
        {
            // the drafter's card: the last rank (the pair's second card)
            let (ResidentEngine::Mixed(_), Some(ResidentEngine::Mixed(drafter))) =
                (&self.engine, self.stages.last_mut())
            else {
                return Ok(None);
            };
            let position = drafter.folded_positions(Seat::admitted(seat));
            // a seat the ring pool left without a ring has no proposal: the empty answer, not a refusal
            if drafter.lacks_drafter_ring(seat) {
                return Ok(Some(Vec::new()));
            }
            if !drafter.can_draft(seat, position) {
                return Err(AmdPluginRefusal::VerifyRefused(format!(
                    "seat {seat} has no drafter context at position {position}"
                )));
            }
        }
        // **Every card notes the ask** (TF-P02-104, 2026-11-12): whether a pass feeds the drafter is
        // decided from these notes on each card, and a drafter split over the group must be fed alike
        // on every rank. Noted on the drafter's card alone, a seat that stopped asking (T = 1, the
        // adaptive draft length at zero) was forgotten there and kept with its ring on the others,
        // whose pools then ran dry for a later prompt the drafter's card did capture.
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = engine {
                engine.note_draft_asked(seat);
            }
        }
        // **a seat the budget holds no verify shadow for on any card has no proposal either**: every
        // card's verify takes one (the memory contract's C2.3, `draft_skipped=no-room`), asked on every
        // card (none holds one for the ask), after the ask is noted on every card so the drafter keeps
        // feeding the seat
        let mut lacks = None;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = engine
                && engine.lacks_verify_shadow(seat).map_err(failed)?
                && lacks.is_none()
            {
                lacks = Some(engine.verify_shadow_room_short(seat, 1).detail);
            }
        }
        // named as the pool's shortfall of one record, as the one-card draft word names it
        if let Some(short) = lacks {
            return Err(AmdPluginRefusal::PoolRoomShort(short));
        }
        let (requests, scanned, compact, mlp_rows, walks) = {
            let Some(ResidentEngine::Mixed(drafter)) = self.stages.last_mut() else {
                return Ok(None);
            };
            let position = drafter.folded_positions(Seat::admitted(seat));
            let requests = match drafter.draft_ask(seat, position, last_token, want) {
                crate::kernels::schedule::DraftAsk::Ready(tokens) => return Ok(Some(tokens)),
                crate::kernels::schedule::DraftAsk::Run(requests) => requests,
            };
            let Some((scanned, compact, mlp_rows, walks)) =
                drafter.draft_split_rows(requests.len(), want)
            else {
                // **A drafter split over the group drafts with the group or not at all**
                // (TF-P02-104 S4): no proposal, as for a seat without a ring
                if drafter.drafts_split_only() {
                    return Ok(Some(Vec::new()));
                }
                let proposals = drafter.draft(&requests, want).map_err(failed)?;
                return Ok(Some(drafter.draft_answer(&requests, proposals)));
            };
            (requests, scanned, compact, mlp_rows, walks)
        };
        let results =
            self.split_draft_on_every_card(&requests, want, (scanned, compact), mlp_rows, walks);
        // **A split draft settles as every word of the group does** (`settle_group`): every card
        // refusing before it moved is the draft's refusal, and anything else — one card failed
        // while the others ran, or waited on it — breaks the group up and fences the model, since
        // the cards may no longer hold one drafter state.
        let settled = self.settle_group(
            |error| AmdPluginRefusal::DraftPassFailed(error.to_string()),
            results,
        );
        let Some(ResidentEngine::Mixed(drafter)) = self.stages.last_mut() else {
            return Err(AmdPluginRefusal::DraftPassFailed(
                "a dense stage of a hybrid group".to_owned(),
            ));
        };
        match settled.and_then(|((), answers)| {
            answers
                .into_iter()
                .flatten()
                .next()
                .ok_or_else(|| AmdPluginRefusal::DraftPassFailed("no proposals".to_owned()))
        }) {
            Ok(proposals) => Ok(Some(drafter.draft_answer(&requests, proposals))),
            Err(refusal) => {
                // A split draft that did not complete on every card answers nothing it computed:
                // the seats lose their drafter context as after any failed draft — on every card,
                // each of which holds a rank of a drafter split over the group (TF-P02-104 S4).
                for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
                    if let ResidentEngine::Mixed(engine) = engine {
                        engine.draft_forget(&requests);
                    }
                }
                Err(refusal)
            }
        }
    }

    /// **Holds the ranks of a drafter split over the group to one state** (TF-P02-104, 2026-11-12):
    /// every seat whose context or ring the ranks do not hold alike ([`disagreeing_seats`]) is
    /// forgotten on every card, named on stderr. Such a seat proposes nothing until its sequence
    /// starts again (the request drafts by prompt lookup), and no split draft or draft run ahead
    /// names it; nothing else changes. A group whose drafter is not split is left alone.
    fn heal_split_drafter(&mut self) {
        let cards: Vec<&crate::kernels::schedule::ScheduleEngine> = std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .filter_map(|engine| match engine {
                ResidentEngine::Mixed(engine) if engine.drafts_split_only() => Some(&**engine),
                _ => None,
            })
            .collect();
        let contexts: Vec<Vec<(Option<usize>, bool)>> = cards
            .iter()
            .map(|engine| {
                (0..engine.seats())
                    .map(|seat| engine.drafter_seat_context(seat).unwrap_or((None, false)))
                    .collect()
            })
            .collect();
        // a seat whose verify waits for its commit is compared once it is committed
        let seats: Vec<usize> = disagreeing_seats(&contexts)
            .into_iter()
            .filter(|&seat| {
                cards
                    .iter()
                    .all(|engine| engine.drafter_seat_context(seat).is_some())
            })
            .collect();
        if seats.is_empty() {
            return;
        }
        eprintln!(
            "tenta-backend-amd drafter split ranks disagreed on seats {seats:?}: their drafter \
             contexts are forgotten on every card"
        );
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = engine {
                for &seat in &seats {
                    engine.forget_drafter_seat(seat);
                }
            }
        }
    }

    /// **Runs a split draft on every card of the group at once** (ADR-0049 slice S24-10): rank
    /// zero its share of the head and, with `mlp_rows`, its half of the drafter's feed-forwards;
    /// every card between it and the drafter its share of the head alone; the drafter's card (the
    /// last) the drafter's body, its share of the head and the scans, answering the proposals. A
    /// draft run ahead is the verify's word's ([`verify_then_ahead`]). The roles are the shared
    /// rule's (`tenta_tensor_parallel::drafter`).
    fn split_draft_on_every_card(
        &mut self,
        requests: &[crate::kernels::dflash::DraftRequest],
        want: usize,
        (scanned, compact): (usize, usize),
        mlp_rows: Option<usize>,
        walks: bool,
    ) -> SplitDraftResults {
        let drafter = tenta_tensor_parallel::drafter::drafter_rank(self.stages.len() + 1)
            .unwrap_or(self.stages.len());
        let dense = || io::Error::other("a dense stage of a hybrid group");
        run_group(
            &mut self.engine,
            |engine| match engine {
                ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!("a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"),
                ResidentEngine::Mixed(engine) => engine.draft_assist_on(
                    Some((requests, want)),
                    scanned,
                    compact,
                    mlp_rows,
                    walks,
                    false,
                ),
                ResidentEngine::Dense(_) => Err(dense()),
            },
            self.stages.iter_mut().enumerate().map(|(index, engine)| {
                let rank = index + 1;
                (engine, move |engine: &mut ResidentEngine| match engine {
                    ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!("a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"),
                    ResidentEngine::Mixed(engine) if rank == drafter => {
                        engine.draft_split(requests, want).map(Some)
                    }
                    ResidentEngine::Mixed(engine) => engine
                        .draft_assist_on(Some((requests, want)), scanned, compact, None, walks, false)
                        .map(|()| None),
                    ResidentEngine::Dense(_) => Err(dense()),
                })
            }),
        )
    }

    /// **A batched decode of a tensor-parallel model**: every card runs the batch, the first
    /// answers one row a step into `rows`.
    pub(super) fn tensor_batch(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<(usize, Duration)> {
        let mut answers: Vec<RowAnswer<'_>> =
            rows.iter_mut().map(|row| RowAnswer::Row(row)).collect();
        self.tensor_batch_answers(tokens, streams, &mut answers)
    }

    /// **[`Self::tensor_batch`] with a greedy pick in place of any row** (ADR-0063, ABI 32 group 33):
    /// every card runs the batch; the first card scans each picked row on the card into its record
    /// and copies no row out for it, the others leave their rows on their cards.
    pub(super) fn tensor_batch_answers(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<(usize, Duration)> {
        let chosen = Seat::admitted(streams.first().map_or(0, |stream| stream.region as usize));
        let (elapsed, written) = self.decode_on_every_card(tokens, streams, answers, chosen)?;
        Ok((written, elapsed))
    }

    /// **One decode step on `seat` answered as a greedy pick** (ADR-0063): the hybrid model's single
    /// step of [`Self::tensor_step`] on every card, the first card's row scanned into its record on
    /// the card and never copied out.
    pub(super) fn tensor_step_pick(
        &mut self,
        seat: usize,
        token: u32,
        position: u64,
        pick: &mut RowAnswer<'_>,
    ) -> AmdPluginResult<Duration> {
        let first = usize::try_from(position)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position past the host"))?;
        let chosen = Seat::admitted(seat);
        // **a Gemma 4 group's single pick is its batched step of one stream** (its first rank's pick)
        if self.gemma4_group() {
            let stream = BatchStream {
                position: u32::try_from(first).map_err(|_| {
                    AmdPluginRefusal::MalformedStepPayload("a position past the device")
                })?,
                region: u32::try_from(seat).map_err(|_| {
                    AmdPluginRefusal::MalformedStepPayload("a seat past the device")
                })?,
            };
            let (elapsed, _) =
                self.decode_on_every_card(&[token], &[stream], std::slice::from_mut(pick), chosen)?;
            return Ok(elapsed);
        }
        if !matches!(&self.engine, ResidentEngine::Mixed(_)) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a greedy pick asked of a model that answers rows only",
            ));
        }
        self.admit_unfenced()?;
        let vocabulary = self.vocabulary;
        scratch(&mut self.tensor_rows, self.stages.len(), vocabulary);
        if self.rehearses() {
            let held = &mut self.tensor_rows;
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &[(seat, first + 1)],
                &[],
                |rank, engine| {
                    engine.select_seat(chosen)?;
                    match rank.checked_sub(1) {
                        None => engine.decode_answer(token, first, &mut *pick),
                        Some(at) => {
                            let row = held
                                .get_mut(at)
                                .map(Vec::as_mut_slice)
                                .ok_or_else(|| io::Error::other("a card's scratch row"))?;
                            engine.decode_logits_into(token, first, row)
                        }
                    }
                    .map(|_| ())
                },
            );
            self.settle_rehearsal(device_refusal, answers)?;
        }
        let follow = move |engine: &mut ResidentEngine, row: &mut [f32]| {
            engine.select(chosen)?;
            match engine {
                ResidentEngine::Mixed(engine) => engine.decode_logits_into(token, first, row),
                _ => Err(io::Error::other("a non-hybrid stage of a hybrid group")),
            }
        };
        let results = run_group(
            &mut self.engine,
            |engine| {
                engine.select(chosen)?;
                match engine {
                    ResidentEngine::Mixed(engine) => engine.decode_answer(token, first, pick),
                    _ => Err(io::Error::other("a non-hybrid stage of a hybrid group")),
                }
            },
            self.stages
                .iter_mut()
                .zip(self.tensor_rows.iter_mut())
                .map(|(engine, held)| {
                    (engine, move |engine: &mut ResidentEngine| {
                        follow(engine, held)
                    })
                }),
        );
        let (elapsed, _) = self.settle_group(device_refusal, results)?;
        Ok(elapsed)
    }

    /// **Queues a chained greedy round on every card of the group** (ABI 44 group 41): each card
    /// runs its own chained pass of the round behind the one it holds, its `ChainIds` reading its
    /// own selection page — the first card's pick words, the other card's argmax words of the same
    /// whole rows — so no pick crosses between the cards. Every card is asked first whether it can
    /// chain, on this thread, so a card never meets another that has refused; a round every card
    /// refused before it moved is `BUSY` with no effect, and a card that failed after it met fences
    /// the model as any word of the group does.
    pub(super) fn tensor_enqueue_chained(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        sources: &[u32],
        draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
        behind: bool,
    ) -> AmdPluginResult<()> {
        use crate::kernels::gemma4::RowDraw;
        use crate::kernels::schedule::ChainRefused;
        self.admit_unfenced()?;
        // a seat's clearing a rank's card has already run refuses no round: every rank settles it before any
        // rank's rule is asked (each engine's own submit settles it too, but the rule is asked of every rank
        // before any rank moves). A settle that fails is a wait that failed on that rank's queue: the device's
        // refusal, never an ordinary `BUSY` the host would retry over it
        for (rank, engine) in std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .enumerate()
        {
            if let ResidentEngine::Mixed(engine) = engine
                && let Err(error) = engine.settle_finished_behind()
            {
                return Err(device_refusal(&io::Error::new(
                    error.kind(),
                    format!("rank {rank}: {error}"),
                )));
            }
        }
        for (rank, engine) in std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .enumerate()
        {
            // **a Gemma 4 group's ranks are asked the same** (ABI 44 group 41): every rank's own refusal before any
            // rank meets the others
            let refusal = match engine {
                ResidentEngine::Mixed(engine) => engine.chain_refusal(streams).map(str::to_owned),
                ResidentEngine::Dense(engine) if engine.runs_gemma4() => {
                    engine.gemma4_chain_refusal(streams)
                }
                _ => Some("a tensor group of another engine chains no greedy step".to_owned()),
            };
            if let Some(reason) = refusal {
                return Err(AmdPluginRefusal::ChainedRoundBusy(format!(
                    "rank {rank}: {reason}"
                )));
            }
        }
        // every rank draws from its own copy of the row, the same bits and the same parameters
        let gemma4_draws: Vec<RowDraw> = draws
            .iter()
            .map(|draw| draw.map_or(RowDraw::Greedy, RowDraw::Sampled))
            .collect();
        if self.rehearses() {
            let rows: Vec<(usize, usize)> = streams
                .iter()
                .map(|stream| (stream.region as usize, stream.position as usize + 1))
                .collect();
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &rows,
                &[],
                |_, engine| match engine
                    .decode_chained_submit(tokens, streams, sources, draws, behind)
                {
                    Ok(()) => Ok(()),
                    Err(ChainRefused::Refused(error) | ChainRefused::Failed(error)) => Err(error),
                },
            );
            self.settle_rehearsal(
                |error| AmdPluginRefusal::ChainedRoundBusy(error.to_string()),
                answers,
            )?;
        }
        let word = |engine: &mut ResidentEngine| -> io::Result<()> {
            match engine {
                ResidentEngine::Mixed(engine) => {
                    match engine.decode_chained_submit(tokens, streams, sources, draws, behind) {
                        Ok(()) => Ok(()),
                        Err(ChainRefused::Refused(error)) => Err(io::Error::new(
                            io::ErrorKind::ResourceBusy,
                            error.to_string(),
                        )),
                        Err(ChainRefused::Failed(error)) => Err(super::resident::moved(error)),
                    }
                }
                ResidentEngine::Dense(engine) if engine.runs_gemma4() => {
                    match engine.gemma4_chained_submit(tokens, streams, sources, &gemma4_draws) {
                        Ok(()) => Ok(()),
                        Err(ChainRefused::Refused(error)) => Err(io::Error::new(
                            io::ErrorKind::ResourceBusy,
                            error.to_string(),
                        )),
                        Err(ChainRefused::Failed(error)) => Err(super::resident::moved(error)),
                    }
                }
                _ => Err(io::Error::other(
                    "a card of another engine in a chained group",
                )),
            }
        };
        let results = run_group(
            &mut self.engine,
            word,
            self.stages.iter_mut().map(|engine| (engine, word)),
        );
        match group_outcome(&results.0, &results.1) {
            GroupOutcome::Answered => Ok(()),
            GroupOutcome::Refused => {
                let named: Vec<String> = std::iter::once(results.0.as_ref().err())
                    .chain(results.1.iter().map(|result| result.as_ref().err()))
                    .enumerate()
                    .filter_map(|(rank, error)| error.map(|error| format!("rank {rank}: {error}")))
                    .collect();
                Err(AmdPluginRefusal::ChainedRoundBusy(named.join("; ")))
            }
            GroupOutcome::Broken => self.settle_group(device_refusal, results).map(|_| ()),
        }
    }

    /// **A packed prompt pass of a tensor-parallel model** (TF-P02-100, ADR-0058): every card
    /// runs the same packed pass of the same chunks, each its own share of every product and of
    /// the recurrence; the first answers the rows, the others leave theirs on the card.
    pub(super) fn tensor_prefill_packed(
        &mut self,
        planned: &[(Seat, &[u32], usize, bool)],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<Duration> {
        self.admit_unfenced()?;
        if self.rehearses() {
            // each run maps its own padded width, as its chunk's own pass does
            let reach: Vec<(usize, usize)> = planned
                .iter()
                .map(|(seat, tokens, base, _)| {
                    let rows = match &self.engine {
                        ResidentEngine::Mixed(engine) => engine.prompt_rows(tokens.len()),
                        _ => tokens.len(),
                    };
                    (seat.index(), base + rows)
                })
                .collect();
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &reach,
                &[],
                |rank, engine| {
                    if rank == 0 {
                        engine.prefill_packed(planned, &mut *rows)
                    } else {
                        engine.prefill_packed(planned, &mut [])
                    }
                    .map(|_| ())
                },
            );
            self.settle_rehearsal(device_refusal, answers)?;
        }
        let follow = |engine: &mut ResidentEngine| match engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Mixed(engine) => engine.prefill_packed(planned, &mut []),
            ResidentEngine::Dense(_) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a dense card of a packed prompt pass",
            )),
        };
        let results = run_group(
            &mut self.engine,
            |engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => unreachable!(
                    "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
                ),
                ResidentEngine::Mixed(engine) => engine.prefill_packed(planned, rows),
                ResidentEngine::Dense(_) => Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "a dense card of a packed prompt pass",
                )),
            },
            self.stages.iter_mut().map(|engine| (engine, follow)),
        );
        let (elapsed, _) = self.settle_group(device_refusal, results)?;
        Ok(elapsed)
    }

    /// **One encode pass of a tensor-parallel model** (the reranker's split cache): every card selects the seat and runs
    /// the same pass (a packed group of inputs, or one input), its share of the heads and of the feed-forward, meeting
    /// the others at the exchanges; the first card writes the answers into `destinations`, the others into scratch of
    /// the same widths. Every card refusing alike before anything moved is the word's refusal; anything else breaks the
    /// group up and fences it, as any group word does.
    pub(super) fn tensor_encode_pass(
        &mut self,
        seat: Seat,
        (group, means): EncodeGroup<'_>,
        packed: bool,
        destinations: &mut [&mut [f32]],
    ) -> AmdPluginResult<()> {
        self.admit_unfenced()?;
        let widths: Vec<usize> = destinations.iter().map(|row| row.len()).collect();
        let pass = move |engine: &mut ResidentEngine, rows: &mut [&mut [f32]]| -> io::Result<()> {
            let ResidentEngine::Mixed(engine) = engine else {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "a card of a tensor group's encode word that is not the mixed engine",
                ));
            };
            engine.select_seat(seat)?;
            if packed {
                engine.encode_packed_into(group, means, rows)
            } else {
                engine.encode_into(group[0].0, group[0].1, means[0], &mut *rows[0])
            }
            .map(|_| ())
        };
        let follow = |engine: &mut ResidentEngine| -> io::Result<()> {
            let mut scratch: Vec<Vec<f32>> = widths.iter().map(|width| vec![0.0; *width]).collect();
            let mut rows: Vec<&mut [f32]> = scratch.iter_mut().map(Vec::as_mut_slice).collect();
            pass(engine, &mut rows)
        };
        // **Every card's room is made before any card runs the word** (the ordinary `BUSY` contract, `plugin::error`):
        // rehearsed as each card's own encode over the same inputs, so a card short of blocks is the group's `BUSY`,
        // not its break
        if self.rehearses() {
            let reach = match &self.engine {
                ResidentEngine::Mixed(engine) => engine.encode_reach(group, packed),
                _ => group.first().map_or(0, |(tokens, _)| tokens.len()),
            };
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &[(seat.index(), reach)],
                &[],
                |_, engine| {
                    let mut scratch: Vec<Vec<f32>> =
                        widths.iter().map(|width| vec![0.0; *width]).collect();
                    let mut rows: Vec<&mut [f32]> =
                        scratch.iter_mut().map(Vec::as_mut_slice).collect();
                    engine.select_seat(seat)?;
                    if packed {
                        engine.encode_packed_into(group, means, &mut rows)
                    } else {
                        engine.encode_into(group[0].0, group[0].1, means[0], &mut *rows[0])
                    }
                    .map(|_| ())
                },
            );
            self.settle_rehearsal(device_refusal, answers)?;
        }
        let results = run_group(
            &mut self.engine,
            |engine| pass(engine, destinations),
            self.stages.iter_mut().map(|engine| (engine, follow)),
        );
        self.settle_group(device_refusal, results).map(|_| ())
    }

    /// **A verify pass of a tensor-parallel model**: every row the single step's own, on both
    /// cards; the first answers the rows, and a row answered as a pick (ADR-0063, L12) is scanned
    /// into its record on that card, from the split head's whole row the row road copies out, and
    /// never leaves it.
    pub(super) fn tensor_verify(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        self.admit_unfenced()?;
        // the draft run ahead of this pass is computed on every rank from its own drafter: held to
        // one state first, or the ranks choose different drafts and the group breaks up
        self.heal_split_drafter();
        let total: usize = runs.iter().map(|(_, _, tokens)| tokens.len()).sum();
        let mut tokens = Vec::with_capacity(total);
        let mut streams = Vec::with_capacity(total);
        for (slot, first, run) in runs {
            for (step, token) in run.iter().enumerate() {
                tokens.push(*token);
                streams.push(BatchStream {
                    position: (*first + step as u64) as u32,
                    region: *slot,
                });
            }
        }
        let planned: Vec<VerifyRun<'_>> = runs
            .iter()
            .map(|(slot, first, tokens)| VerifyRun {
                seat: Seat::admitted(*slot as usize),
                first: *first as usize,
                tokens,
            })
            .collect();
        // **Every card's verify is rehearsed before any card meets** (the ordinary `BUSY` contract,
        // `plugin::error`): a shadow or a block one card cannot take now is the group's `BUSY`, before
        // the sampled presets and the deferred rows the pass itself takes are set
        if self.rehearses() {
            let reach: Vec<(usize, usize)> = runs
                .iter()
                .map(|(slot, first, tokens)| (*slot as usize, (*first as usize) + tokens.len()))
                .collect();
            let shadows: Vec<usize> = runs
                .iter()
                .filter(|(_, _, tokens)| tokens.len() > 1)
                .map(|(slot, _, _)| *slot as usize)
                .collect();
            let answers = rehearse_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &reach,
                &shadows,
                |rank, engine| {
                    if rank == 0 {
                        engine.verify_answers(&planned, &mut *answers)
                    } else {
                        engine.verify_rows(&planned, &mut [])
                    }
                    .map(|_| ())
                },
            );
            self.settle_rehearsal(verify_refusal, answers)?;
            // a dense group's ranks rehearse the verify's room (its rows' blocks; the dense engine
            // takes no shadow)
            let begun: Vec<(usize, usize, usize)> = runs
                .iter()
                .map(|(slot, first, tokens)| {
                    (
                        *slot as usize,
                        *first as usize,
                        (*first as usize) + tokens.len(),
                    )
                })
                .collect();
            let answers = rehearse_dense_cards(
                std::iter::once(&mut self.engine).chain(self.stages.iter_mut()),
                &begun,
                |engine| engine.verify_rows(&tokens, &streams).map(|_| ()),
            );
            self.settle_rehearsal(verify_refusal, answers)?;
        }
        // **The other cards draw the sampled streams the first card draws** (ABI 45 group 42): the
        // same rows under the same parameters, so the words their drafters read are its words.
        let preset: Vec<Option<crate::kernels::schedule::StreamDraw>> =
            answers.iter().map(RowAnswer::draw).collect();
        if preset.iter().any(Option::is_some) {
            for stage in &mut self.stages {
                if let ResidentEngine::Mixed(engine) = stage {
                    engine.preset_sampled(preset.clone());
                }
            }
        }
        // The other cards leave their rows on the card and take no destinations (review L5).
        let (tokens, streams, planned) = (&tokens, &streams, &planned);
        if let ResidentEngine::Mixed(engine) = &mut self.engine {
            engine.defer_verify_rows(true);
        }
        crate::kernels::round_clock::mark("verify.group", 0);
        let began = std::time::Instant::now();
        let times = std::sync::Mutex::new(vec![(0u128, 0u128); self.stages.len() + 1]);
        let times_ref = &times;
        let timed = |rank: usize, start: u128| {
            if let Ok(mut times) = times_ref.lock()
                && let Some(time) = times.get_mut(rank)
            {
                *time = (start, began.elapsed().as_micros());
            }
        };
        // **A hybrid group verifies and runs the next draft ahead in one word** (L11 slice 2):
        // each card's thread, its verify done, meets the others through an [`AheadMeeting`] and
        // enqueues its share of the draft there, so the drafter's card starts the draft without the
        // join, the second thread start and the second meeting a word of its own cost (about 0.15
        // ms of an idle drafter's card a round). The same plans on the same queues in the same
        // order: every committed token and every proposal is what it was.
        let ahead = self.member.is_none()
            && matches!(self.engine, ResidentEngine::Mixed(_))
            && self
                .stages
                .iter()
                .all(|engine| matches!(engine, ResidentEngine::Mixed(_)));
        let ranks = self.stages.len() + 1;
        let meeting = AheadMeeting::new(ranks);
        let meeting = &meeting;
        // **a Gemma 4 group verifies as its decode steps answer** (`decode_on_every_card`): its first rank's picks
        let gemma4 = self.gemma4_group();
        let follower_draws = gemma4_follower_draws(answers);
        let follower_draws = follower_draws.as_slice();
        let results = run_group(
            &mut self.engine,
            |engine| {
                let start = began.elapsed().as_micros();
                let result = match engine {
                    ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!("a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"),
                    ResidentEngine::Dense(engine) if gemma4 => {
                        let began = std::time::Instant::now();
                        super::resident::gemma4_answers(engine, tokens, streams, answers, true)
                            .map(|()| (began.elapsed(), AheadPart::default()))
                    }
                    ResidentEngine::Dense(engine) => engine
                        .verify_rows(tokens, streams)
                        .map(|elapsed| (elapsed, AheadPart::default())),
                    ResidentEngine::Mixed(engine) if ahead => verify_then_ahead(
                        engine,
                        0,
                        ranks,
                        meeting,
                        |engine| engine.verify_answers(planned, answers),
                    ),
                    ResidentEngine::Mixed(engine) => engine
                        .verify_answers(planned, answers)
                        .map(|elapsed| (elapsed, AheadPart::default())),
                };
                timed(0, start);
                result
            },
            self.stages.iter_mut().enumerate().map(|(index, engine)| {
                (engine, move |engine: &mut ResidentEngine| {
                    let start = began.elapsed().as_micros();
                    let result = match engine {
                        ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => unreachable!("a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"),
                        ResidentEngine::Dense(engine) if gemma4 => {
                            let began = std::time::Instant::now();
                            engine
                                .gemma4_verify_drawn(tokens, streams, follower_draws)
                                .map(|_| (began.elapsed(), AheadPart::default()))
                        }
                        ResidentEngine::Dense(engine) => engine
                            .verify_rows(tokens, streams)
                            .map(|elapsed| (elapsed, AheadPart::default())),
                        ResidentEngine::Mixed(engine) if ahead => verify_then_ahead(
                            engine,
                            index + 1,
                            ranks,
                            meeting,
                            |engine| engine.verify_rows(planned, &mut []),
                        ),
                        ResidentEngine::Mixed(engine) => engine
                            .verify_rows(planned, &mut [])
                            .map(|elapsed| (elapsed, AheadPart::default())),
                    };
                    timed(index + 1, start);
                    result
                })
            }),
        );
        if crate::diagnostics::on(crate::diagnostics::Instrument::TpTrace)
            && let Ok(times) = times.lock()
        {
            eprintln!(
                "tp-round verify first={:?} rest={:?} joined_us={}",
                times[0],
                &times[1..],
                began.elapsed().as_micros()
            );
        }
        crate::kernels::round_clock::mark("verify.joined", 0);
        // the verify and the draft run ahead settle each as a word of their own did
        let (lead, followers) = results;
        let mut parts = Vec::with_capacity(ranks);
        let lead = lead.map(|(elapsed, part)| {
            parts.push(part);
            elapsed
        });
        let followers: Vec<io::Result<Duration>> = followers
            .into_iter()
            .map(|result| {
                result.map(|(elapsed, part)| {
                    parts.push(part);
                    elapsed
                })
            })
            .collect();
        self.settle_group(verify_refusal, (lead, followers))?;
        if parts.len() == ranks && parts.iter().all(|part| part.split.is_some()) {
            let requests: Vec<crate::kernels::dflash::DraftRequest> = parts
                .iter()
                .flat_map(|part| part.requests.iter().copied())
                .collect();
            let mut splits = parts.into_iter().filter_map(|part| part.split);
            let lead = splits.next().unwrap_or(Ok(()));
            let settled = self.settle_group(
                |error| AmdPluginRefusal::DraftPassFailed(error.to_string()),
                (lead, splits.collect::<Vec<io::Result<()>>>()),
            );
            if settled.is_err()
                && let Some(ResidentEngine::Mixed(drafter)) = self.stages.last_mut()
            {
                drafter.draft_forget(&requests);
            }
        }
        match &mut self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => unreachable!(
                "a Whisper model or a vision tower is never spanned nor a tensor group: `plan_now` refuses both"
            ),
            ResidentEngine::Dense(_) if gemma4 => Ok(total),
            ResidentEngine::Dense(engine) => {
                let mut rows = super::resident::rows_only(answers)?;
                engine
                    .run_output_head_batch_logits_rows(&mut rows)
                    .map_err(|error| device_refusal(&error))
            }
            ResidentEngine::Mixed(engine) => {
                crate::kernels::round_clock::mark("verify.ahead", 0);
                // **The answers are read while the draft runs ahead** (TF-P02-095 S18): the rows
                // the pass copied behind it, and the pick records its scans wrote (L12)
                engine
                    .read_deferred_answers(answers)
                    .map_err(|error| device_refusal(&error))?;
                // the answers are read: the next verify pass defers its own
                engine.defer_verify_rows(false);
                crate::kernels::round_clock::mark("verify.rows", 0);
                Ok(total)
            }
        }
    }
}

/// **The draws a Gemma 4 group's ranks past the first make** (`decode_on_every_card`, `tensor_verify`): a greedy pick a
/// row the first rank reads, so no rank but the first copies a row out; the last rank's drafter reads its own greedy
/// picks for the draft it runs ahead (`Gemma4Engine::expect_drafts`), which a draft keeps only where its position and
/// anchor are the ones the host then asks for.
fn gemma4_follower_draws(answers: &[RowAnswer<'_>]) -> Vec<crate::kernels::gemma4::RowDraw> {
    vec![crate::kernels::gemma4::RowDraw::Greedy; answers.len()]
}

/// **What a card of a hybrid group did of the draft run ahead in the verify's word** (L11 slice 2):
/// its share's outcome when the group split the draft (`None` when nothing ran on it, or the
/// drafter's card drafted alone), and on the drafter's card the requests drafted.
#[derive(Debug, Default)]
struct AheadPart {
    split: Option<io::Result<()>>,
    requests: Vec<crate::kernels::dflash::DraftRequest>,
}

/// **What every card does of the next draft once the group's verify has run** (L11 slice 2), the
/// drafter's card's choice: nothing, the draft on its own card alone, or its split over the group
/// with the rows scanned, the compacted rows and rank zero's feed-forward rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AheadPlan {
    Nothing,
    Alone,
    Split {
        scanned: usize,
        compact: usize,
        mlp_rows: Option<usize>,
        /// A DSpine draft: each helper scans its share of the head for the host's walk.
        walks: bool,
    },
}

/// **The meeting of a group's cards between their verify and the draft run ahead** (L11 slice 2):
/// every card says whether its verify answered, rank zero with its runs' records; the drafter's card
/// (the last) waits for all of them, chooses the draft from rank zero's records ([`AheadPlan`]) and
/// tells the others, who wait for that choice. Nothing is drafted unless every verify answered,
/// exactly as a draft word after the verify word ran only once the group had answered. A card that
/// never arrives (its thread panicked) counts as failed, and a drafter that never chose as
/// [`AheadPlan::Nothing`], so no card waits for one that is gone ([`AheadArrival`]).
struct AheadMeeting {
    ranks: usize,
    state: std::sync::Mutex<AheadState>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct AheadState {
    answered: usize,
    failed: bool,
    records: Option<Vec<crate::kernels::schedule::AheadRecord>>,
    plan: Option<AheadPlan>,
    /// The drafter's card's requests and proposals asked, beside its plan: what a rank of a drafter
    /// split over the group computes again from the records and is held to (TF-P02-104 S4).
    drafted: Option<(Vec<crate::kernels::dflash::DraftRequest>, usize)>,
}

/// How long a card waits at the [`AheadMeeting`] before it takes the draft as not run ahead.
const AHEAD_MEETING_TIMEOUT: Duration = Duration::from_secs(120);

impl AheadMeeting {
    fn new(ranks: usize) -> Self {
        Self {
            ranks,
            state: std::sync::Mutex::new(AheadState::default()),
            changed: std::sync::Condvar::new(),
        }
    }

    fn arrive(&self, answered: bool, records: Option<Vec<crate::kernels::schedule::AheadRecord>>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if answered {
            state.answered += 1;
        } else {
            state.failed = true;
        }
        if records.is_some() {
            state.records = records;
        }
        self.changed.notify_all();
    }

    fn choose(
        &self,
        plan: AheadPlan,
        drafted: Option<(Vec<crate::kernels::dflash::DraftRequest>, usize)>,
    ) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.plan.is_none() {
            state.plan = Some(plan);
            state.drafted = drafted;
        }
        self.changed.notify_all();
    }

    /// The drafter's card's requests beside its choice (read once [`Self::plan`] answered).
    fn drafted(&self) -> Option<(Vec<crate::kernels::dflash::DraftRequest>, usize)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drafted
            .clone()
    }

    /// **Rank zero's records, once every card's verify answered**; `None` when one did not (or
    /// none came in time). Every card that asks reads the same records: the drafter's card, and a
    /// rank of a drafter split over the group (TF-P02-104 S4).
    fn records(&self) -> Option<Vec<crate::kernels::schedule::AheadRecord>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (state, _) = self
            .changed
            .wait_timeout_while(state, AHEAD_MEETING_TIMEOUT, |state| {
                !state.failed && state.answered < self.ranks
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.failed || state.answered < self.ranks {
            return None;
        }
        state.records.clone()
    }

    /// **The drafter's choice**, [`AheadPlan::Nothing`] when none came in time.
    fn plan(&self) -> AheadPlan {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (state, _) = self
            .changed
            .wait_timeout_while(state, AHEAD_MEETING_TIMEOUT, |state| state.plan.is_none())
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.plan.unwrap_or(AheadPlan::Nothing)
    }
}

/// **A card's place at the [`AheadMeeting`]**: dropped before it arrived (its thread unwinding),
/// it arrives as failed; a drafter's dropped before it chose chooses [`AheadPlan::Nothing`].
struct AheadArrival<'m> {
    meeting: &'m AheadMeeting,
    drafter: bool,
    arrived: bool,
    chosen: bool,
}

impl AheadArrival<'_> {
    fn arrive(
        &mut self,
        answered: bool,
        records: Option<Vec<crate::kernels::schedule::AheadRecord>>,
    ) {
        self.arrived = true;
        self.meeting.arrive(answered, records);
    }

    fn choose(
        &mut self,
        plan: AheadPlan,
        drafted: Option<(Vec<crate::kernels::dflash::DraftRequest>, usize)>,
    ) {
        self.chosen = true;
        self.meeting.choose(plan, drafted);
    }
}

impl Drop for AheadArrival<'_> {
    fn drop(&mut self) {
        if !self.arrived {
            self.meeting.arrive(false, None);
        }
        if self.drafter && !self.chosen {
            self.meeting.choose(AheadPlan::Nothing, None);
        }
    }
}

/// **The seats the ranks of a drafter split over a tensor group do not hold alike** (TF-P02-104,
/// 2026-11-12): each rank's `(context positions, holds a ring)` a seat, in rank order; a seat any rank
/// answers otherwise than the first, or does not answer, is named, in seat order. One rank or none
/// names nothing.
fn disagreeing_seats(ranks: &[Vec<(Option<usize>, bool)>]) -> Vec<usize> {
    let Some((first, others)) = ranks.split_first() else {
        return Vec::new();
    };
    let seats = ranks.iter().map(Vec::len).max().unwrap_or(0);
    (0..seats)
        .filter(|&seat| {
            let own = first.get(seat);
            own.is_none() || others.iter().any(|rank| rank.get(seat) != own)
        })
        .collect()
}

/// **A card's verify of a hybrid group, then its share of the next draft run ahead** (L11 slice 2):
/// what `tensor_verify` and the draft word after it did on this card, in that order on its queue.
/// A verify that fails after it may have moved releases the others at once, before the meeting, as
/// [`run_releasing`] would; its error is the card's answer, and nothing is drafted. The draft's
/// share answers in [`AheadPart`], released the same way when it fails after moving.
fn verify_then_ahead(
    engine: &mut crate::kernels::schedule::ScheduleEngine,
    rank: usize,
    ranks: usize,
    meeting: &AheadMeeting,
    verify: impl FnOnce(&mut crate::kernels::schedule::ScheduleEngine) -> io::Result<Duration>,
) -> io::Result<(Duration, AheadPart)> {
    let drafter = tenta_tensor_parallel::drafter::drafter_rank(ranks).unwrap_or(ranks - 1) == rank;
    let mut arrival = AheadArrival {
        meeting,
        drafter,
        arrived: false,
        chosen: false,
    };
    let verified = verify(engine);
    if let Err(error) = &verified
        && !refused_before_moving(error)
    {
        engine.tensor_break_up();
    }
    let records = if rank == 0 && verified.is_ok() {
        engine.take_ahead_record()
    } else {
        None
    };
    arrival.arrive(verified.is_ok(), records);
    let mut part = AheadPart::default();
    let mut drafted = None;
    let plan = if drafter {
        crate::kernels::round_clock::mark("ahead.group", 0);
        let mut plan = AheadPlan::Nothing;
        if let Some(records) = meeting.records()
            && let Some((requests, want)) = engine.ahead_requests(&records)
        {
            plan = match engine.draft_split_rows(requests.len(), want) {
                Some((scanned, compact, mlp_rows, walks)) => AheadPlan::Split {
                    scanned,
                    compact,
                    mlp_rows,
                    walks,
                },
                // a rank of a drafter split over the group never drafts alone (TF-P02-104 S4)
                None if engine.drafts_split_only() => AheadPlan::Nothing,
                None => AheadPlan::Alone,
            };
            drafted = Some((requests, want));
        }
        arrival.choose(
            plan,
            drafted
                .clone()
                .filter(|_| matches!(plan, AheadPlan::Split { .. })),
        );
        plan
    } else {
        meeting.plan()
    };
    let elapsed = verified?;
    let released = |engine: &mut crate::kernels::schedule::ScheduleEngine,
                    result: io::Result<()>| {
        if let Err(error) = &result
            && !refused_before_moving(error)
        {
            engine.tensor_break_up();
        }
        result
    };
    match (plan, drafted) {
        (AheadPlan::Split { .. }, Some((requests, want))) => {
            let result = engine.draft_split_ahead(&requests, want);
            part.split = Some(released(engine, result));
            part.requests = requests;
        }
        (
            AheadPlan::Split {
                scanned,
                compact,
                mlp_rows,
                walks,
            },
            None,
        ) => {
            let mlp_rows = mlp_rows.filter(|_| rank == 0);
            // **A rank of a drafter split over the group drafts the drafter's card's requests**
            // (TF-P02-104 S4): it computes them again from rank zero's records — which also cuts its
            // drafter's context to the rows kept, as on the drafter's card — and is held to them
            let own = engine.drafts_split_only().then(|| {
                let ours = meeting
                    .records()
                    .and_then(|records| engine.ahead_requests(&records));
                match (ours, meeting.drafted()) {
                    (Some(ours), Some(theirs)) if ours == theirs => Ok(ours),
                    (ours, theirs) => Err(io::Error::other(format!(
                        "rank {rank} of a split DSpine drafter computed the draft ahead {ours:?}; \
                         the drafter's card chose {theirs:?}"
                    ))),
                }
            });
            let result = match own {
                None => engine.draft_assist_on(None, scanned, compact, mlp_rows, walks, true),
                Some(Ok((requests, want))) => engine.draft_assist_on(
                    Some((&requests, want)),
                    scanned,
                    compact,
                    mlp_rows,
                    walks,
                    true,
                ),
                Some(Err(error)) => {
                    engine.tensor_break_up();
                    Err(error)
                }
            };
            part.split = Some(released(engine, result));
        }
        // a group that cannot split the draft runs it ahead on its last rank alone; a failure
        // leaves the seats without a drafter context, as any failed draft does
        (AheadPlan::Alone, Some((requests, want))) => {
            let _ = engine.draft_alone_ahead(&requests, want);
        }
        _ => {}
    }
    Ok((elapsed, part))
}

#[cfg(test)]
mod dense_rehearsal_tests {
    /// **A dense group's prompt piece, decode step and verify are rehearsed on every card before
    /// the cards meet** ([`super::rehearse_dense_cards`]; the behaviour needs the pair and is
    /// held by `a_dense_group_short_of_room_refuses_the_step_and_serves_on`): this pins the shape
    /// of the code that carries it. Each of the three words asks the rehearsal before its
    /// `run_group` and settles it as the mixed group's; the rehearsal is skipped only where no
    /// card's pass takes room, and that reading is the write's word's own first one and the
    /// card's mapping room; the dense pass answers `Rehearsed` after its room and never before.
    ///
    /// **Mutations (run 2026-11-26).** A word's rehearsal taken out, or asked after its
    /// `run_group`; the engine answering `Rehearsed` before its room: each fails. The room
    /// reading answering that no pass takes room fails the card test (the group is fenced).
    #[test]
    fn a_dense_groups_words_rehearse_their_room_before_the_cards_meet() {
        let squeeze = |text: &str| -> String {
            text.lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        let tensor = squeeze(include_str!("tensor.rs"));
        let tensor = &tensor[..tensor.find("mod dense_rehearsal_tests").expect("the tests")];
        for (word, rehearsed, settled) in [
            (
                "pub(super) fn tensor_step(",
                "&[(seat, base, reach)], |engine| { engine.set_sequence(chosen)?; \
                 engine.prefill_span(piece, base, decide).map(|_| ()) }, ); \
                 self.settle_rehearsal(device_refusal, answers) .map_err(partial)?; }",
                "let results = run_group( &mut self.engine, word,",
            ),
            (
                "fn decode_on_every_card(",
                "&begun, |engine| { engine.set_sequence(chosen)?; engine.decode_batch(tokens, \
                 streams).map(|_| ()) }, ); self.settle_rehearsal(device_refusal, answers)?; }",
                "let results = run_group( &mut self.engine, |engine| { engine.select(chosen)?;",
            ),
            (
                "fn tensor_verify(",
                "&begun, |engine| engine.verify_rows(&tokens, &streams).map(|_| ()), ); \
                 self.settle_rehearsal(verify_refusal, answers)?; }",
                "let results = run_group( &mut self.engine, |engine| { let start =",
            ),
        ] {
            let body = &tensor[tensor.find(word).unwrap_or_else(|| panic!("no {word}"))..];
            let ask = body
                .find(rehearsed)
                .unwrap_or_else(|| panic!("{word} does not rehearse its dense cards"));
            let helper = body[..ask]
                .rfind("let answers = rehearse_dense_cards(")
                .expect("the dense rehearsal");
            let gate = body[..helper]
                .rfind("if self.rehearses() {")
                .expect("the gate");
            let run = body
                .find(settled)
                .unwrap_or_else(|| panic!("{word} runs no group"));
            assert!(
                gate < helper && ask < run,
                "{word} rehearses its dense cards before they meet"
            );
        }
        let helper = &tensor[tensor.find("fn rehearse_dense_cards<").expect("the helper")..];
        let helper = &helper[..helper.find("fn refused_in_rehearsal(").expect("its end")];
        assert!(helper.contains(
            "ResidentEngine::Dense(engine) => Some(engine.pass_takes_room(rows)), _ => None, }; \
             let takes: Option<Vec<bool>> = engines.iter().map(takes_room).collect(); if \
             !takes?.contains(&true) { return None; }"
        ));
        assert!(helper.contains("ResidentEngine::Dense(engine) => engine.rehearse(word),"));
        let chunk = squeeze(include_str!("../kernels/chunk.rs"));
        let room = &chunk[chunk.find("fn ready_rows(").expect("the pass's room")..];
        let room = &room[..room.find("pub(crate) fn rehearse<").expect("its end")];
        let taken = room
            .find("let rehearsal = std::mem::take(&mut self.rehearse_next);")
            .expect("the rehearsal is taken whatever the room answers");
        let made = room
            .find("crate::kernels::schedule::room_for_pass(self, seat.index(), base, reach, &writes)?;")
            .expect("the room");
        let answered = room
            .find("if rehearsal { return Err(io::Error::other(crate::kernels::schedule::Rehearsed)); }")
            .expect("the rehearsed answer");
        assert!(taken < made && made < answered);
        let takes = &chunk[chunk
            .find("pub(crate) fn pass_takes_room(")
            .expect("the reading")..];
        let takes = &takes[..takes
            .find("pub(crate) fn settle_spill_jobs(")
            .expect("its end")];
        assert!(takes.contains("self.pool.lanes.pass_takes_room(&self.pool.table, rows)"));
        let lanes = squeeze(include_str!(
            "../../../../crates/pool-runtime/src/seat_lanes.rs"
        ));
        let shared = &lanes[lanes
            .find("pub fn pass_takes_room(")
            .expect("the shared reading")..];
        let shared = &shared[..shared.find("blocks > room }").expect("its end")];
        assert!(shared.contains("if !table.has_store() { return false; }"));
        assert!(shared.contains(
            "match table.writes_below_the_card(region, base) { Ok(writes) if writes == \
             tenta_cache::WritesBelow::default() => {} _ => return true, }"
        ));
        assert!(shared.contains(
            "blocks = blocks.saturating_add(reach.div_ceil(self.block).saturating_sub(held)); \
             room = room.min(free);"
        ));
    }
}

#[cfg(test)]
mod split_drafter_agreement_tests {
    use super::disagreeing_seats;

    /// **The seats the ranks of a split drafter hold apart are named** (TF-P02-104, 2026-11-12): a
    /// context one rank knows and another does not, a ring one holds alone, a seat a rank does not
    /// answer; the ranks agreeing, or one rank alone, name none. **Mutation caught:** comparing the
    /// positions alone, or the first rank's seats alone.
    #[test]
    fn the_seats_the_ranks_hold_apart_are_named() {
        let same = vec![(Some(8192), true), (Some(0), false), (None, false)];
        assert!(disagreeing_seats(&[same.clone(), same.clone()]).is_empty());
        assert!(disagreeing_seats(std::slice::from_ref(&same)).is_empty());
        assert!(disagreeing_seats(&[]).is_empty());
        let mut apart = same.clone();
        apart[0] = (None, false);
        apart[1] = (Some(0), true);
        assert_eq!(disagreeing_seats(&[same.clone(), apart]), [0, 1]);
        let mut longer = same.clone();
        longer.push((Some(4), true));
        assert_eq!(disagreeing_seats(&[same.clone(), longer.clone()]), [3]);
        assert_eq!(disagreeing_seats(&[longer, same.clone(), same]), [3]);
    }

    /// **A split draft and a verify pass hold the ranks to one state first, and every card notes a
    /// draft ask** (`tensor_draft`, `tensor_verify`): the behaviour needs the pair; this pins the
    /// shape of the code that carries it (the model-free rule is
    /// `every_rank_of_a_split_drafter_captures_the_same_seats`). **Mutation caught:** the heal after
    /// the split draft is planned, the ask noted on the drafter's card alone, or no heal before a
    /// verify's draft run ahead.
    #[test]
    fn a_split_draft_heals_the_ranks_and_notes_the_ask_on_every_card() {
        let source: String = include_str!("tensor.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let draft = source.find("fn tensor_draft(").expect("the tensor draft");
        let body = &source[draft..];
        let heal = body.find("self.heal_split_drafter();").expect("the heal");
        let note = body
            .find("engine.note_draft_asked(seat);")
            .expect("the note");
        let ask = body.find("drafter.draft_ask(").expect("the ask");
        let split = body
            .find("self.split_draft_on_every_card(")
            .expect("the split draft");
        assert!(heal < note && note < ask && ask < split);
        let looped = body[..note]
            .rfind("for engine in")
            .expect("the cards' loop");
        assert!(
            body[looped..note].contains("self.stages.iter_mut()"),
            "every card notes the ask"
        );
        let verify = source.find("fn tensor_verify(").expect("the verify");
        let body = &source[verify..];
        let heal = body
            .find("self.heal_split_drafter();")
            .expect("the verify's heal");
        let group = body.find("run_group(").expect("the verify's group");
        assert!(heal < group);
    }

    /// **A seat the budget holds no verify shadow for drafts nothing, its ask noted, on every card**
    /// (the memory contract's C2.3; the behaviour needs a card under a small `P`, this pins the code
    /// that carries it): on the pair the shadow is asked of every card after every card notes the ask
    /// and before the drafter's own ask; on one card the empty answer notes the ask first; the ask
    /// holds no shadow (it is given back whether or not it was backed); a card without the drafter
    /// counts its shadow (`verifies_take_shadows`, set on every card at the attach and cleared at the
    /// detach). **Mutation caught:** the check before the notes, the empty answer without its note,
    /// a shadow kept for the ask, a rank's shadow keyed to its own drafter, or the flag never set.
    #[test]
    fn a_seat_without_a_shadow_drafts_nothing_with_its_ask_noted_on_every_card() {
        let squeeze = |text: &str| -> String {
            text.lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let tensor = squeeze(include_str!("tensor.rs"));
        let body = &tensor[tensor.find("fn tensor_draft(").expect("the tensor draft")..];
        let note = body
            .find("engine.note_draft_asked(seat);")
            .expect("the note");
        let shadow = body.find("lacks_verify_shadow(seat)").expect("the shadow");
        let ask = body.find("drafter.draft_ask(").expect("the ask");
        assert!(note < shadow && shadow < ask);
        let looped = body[..shadow]
            .rfind("for engine in")
            .expect("the cards' loop");
        assert!(body[looped..shadow].contains("self.stages.iter_mut()"));
        let resident = squeeze(include_str!("resident.rs"));
        let word = &resident[resident.find("fn draft_word(").expect("the draft word")..];
        let shadow = word.find(".lacks_verify_shadow(seat)").expect("the shadow");
        let empty = shadow
            + word[shadow..]
                .find("verify_shadow_room_short(seat, 1)")
                .expect("the room refusal");
        assert!(word[shadow..empty].contains("engine.note_draft_asked(seat);"));
        let attach = &resident[resident.find("pub fn attach_drafter(").expect("attach")..];
        let end = attach.find("\n    }\n").expect("the attach's end");
        assert!(attach[..end].contains("self.set_group_drafts(true);"));
        let detach = &resident[resident
            .find("pub(crate) fn detach_drafter(")
            .expect("detach")..];
        assert!(
            detach[..detach.find("\n    }\n").expect("end")]
                .contains("self.set_group_drafts(false);")
        );
        let schedule = squeeze(include_str!("../kernels/schedule.rs"));
        let lacks = &schedule[schedule
            .find("pub fn lacks_verify_shadow(")
            .expect("the check")..];
        let lacks = &lacks[..lacks.find("\n    }\n").expect("its end")];
        let back = lacks.find("self.back_record(slot)?").expect("the backing");
        let give = lacks
            .find("self.give_back_shadows(&[seat]);")
            .expect("the give-back");
        let answered = lacks.find("if backed {").expect("the answer");
        assert!(back < give && give < answered, "the ask holds no shadow");
        assert!(lacks.contains("self.verifies_take_shadows()"));
        let budget = squeeze(include_str!("../kernels/schedule/kv_budget.rs"));
        // the shadows' charge of the one records table (ADR-0069 step 4's shared demand)
        let rule = &budget[budget.find("fn record_rule(").expect("the records' rule")..];
        let rule = &rule[..rule.find("\n    }\n").expect("its end")];
        assert!(rule.contains("self.verifies_take_shadows()"));
        assert!(!rule.contains("self.drafter.is_some()"));
    }
}

#[cfg(test)]
mod drafter_halves_tests {
    use super::*;

    /// **An emulated group's host arenas are admitted only where `MemAvailable` holds them beside
    /// the headroom** (S24-E review L4), and `MemAvailable` is read in kB.
    ///
    /// **Mutation caught:** the headroom dropped (a host left with nothing beside 18 GB of
    /// weights), or the kB not scaled.
    #[test]
    fn emulated_host_arenas_need_the_hosts_room() {
        let needed = 18 << 30;
        assert!(admit_host_room(needed, Some(needed + EMULATED_HOST_HEADROOM)).is_ok());
        let short = admit_host_room(needed, Some(needed + EMULATED_HOST_HEADROOM - 1))
            .expect_err("short")
            .to_string();
        assert!(short.contains("MemAvailable") && short.contains("bug-finding only"));
        assert!(admit_host_room(needed, None).is_err());
        assert!(admit_emulated_host_arenas(0).is_ok(), "no later rank");
        assert_eq!(
            mem_available("MemTotal: 10 kB\nMemAvailable:   61685 kB\nBuffers: 1 kB\n"),
            Some(61_685 * 1024)
        );
        assert_eq!(mem_available("MemAvailable: x kB"), None);
        assert_eq!(mem_available("MemFree: 5 kB"), None);
    }

    /// **The halves are cut only where the card keeps its headroom**, and a pair that cannot says
    /// so with the figures (review M1).
    #[test]
    fn the_drafters_halves_need_their_bytes_beyond_the_headroom() {
        let needed = 700 << 20;
        assert_eq!(
            admit_drafter_halves(needed, needed + DRAFTER_HALVES_HEADROOM),
            Ok(())
        );
        let free = needed + DRAFTER_HALVES_HEADROOM - 1;
        assert_eq!(
            admit_drafter_halves(needed, free),
            Err(OneCardCause::NoRoom { needed, free })
        );
        assert!(admit_drafter_halves(needed, 0).is_err());
        let said = DrafterFeedForwards::OneCard(OneCardCause::NoRoom { needed, free }).to_string();
        assert!(said.contains("reason=no-room") && said.contains(&format!("needed={needed}")));
        assert_eq!(
            DrafterFeedForwards::Split { bytes: 5, ranks: 2 }.to_string(),
            "split=pair first_card_bytes=5"
        );
        // past a pair the two cards it names: rank zero and the drafter's, the last
        assert_eq!(
            DrafterFeedForwards::Split { bytes: 5, ranks: 4 }.to_string(),
            "split=ranks:0,3 first_card_bytes=5"
        );
    }
}

#[cfg(test)]
mod ahead_meeting_tests {
    use super::*;

    fn record(seat: usize) -> crate::kernels::schedule::AheadRecord {
        (seat, 10, vec![1, 2], vec![2, 3])
    }

    /// **The drafter's card reads rank zero's records once every card answered, and every other
    /// card takes the drafter's choice** (L11 slice 2): the cards arrive in any order, on threads
    /// of their own, as the group's word runs them.
    ///
    /// **Mutation caught:** the drafter reading the records before the last card arrived (a draft
    /// beside a verify that may still fail), or a card taking a plan before the drafter chose.
    #[test]
    fn the_drafter_reads_the_records_once_every_card_answered() {
        for ranks in [2, 3, 4] {
            let meeting = AheadMeeting::new(ranks);
            let plan = AheadPlan::Split {
                scanned: 3,
                compact: 2,
                mlp_rows: Some(8),
                walks: false,
            };
            let (drafted, taken) = std::thread::scope(|scope| {
                let drafter = scope.spawn(|| {
                    let mut arrival = AheadArrival {
                        meeting: &meeting,
                        drafter: true,
                        arrived: false,
                        chosen: false,
                    };
                    arrival.arrive(true, None);
                    let records = meeting.records();
                    arrival.choose(plan, None);
                    records
                });
                let others: Vec<_> = (0..ranks - 1)
                    .map(|rank| {
                        let meeting = &meeting;
                        scope.spawn(move || {
                            std::thread::sleep(Duration::from_millis(5 * rank as u64));
                            let mut arrival = AheadArrival {
                                meeting,
                                drafter: false,
                                arrived: false,
                                chosen: false,
                            };
                            arrival.arrive(true, (rank == 0).then(|| vec![record(7)]));
                            meeting.plan()
                        })
                    })
                    .collect();
                (
                    drafter.join().expect("the drafter"),
                    others
                        .into_iter()
                        .map(|other| other.join().expect("a card"))
                        .collect::<Vec<_>>(),
                )
            });
            assert_eq!(drafted, Some(vec![record(7)]), "{ranks} cards");
            assert!(taken.iter().all(|taken| *taken == plan), "{ranks} cards");
        }
    }

    /// **A card whose verify failed, or whose thread unwound before it arrived, drafts nothing for
    /// anyone, and no card waits for it**: the drafter reads no records and chooses nothing, and a
    /// drafter that unwinds before it chose answers the others nothing.
    ///
    /// **Mutation caught:** a failed verify counted as answered (a draft ahead of a verify the group
    /// refused), or a dropped arrival that does not arrive (the group's word hangs to its timeout).
    #[test]
    fn a_failed_or_vanished_card_drafts_nothing_and_holds_nobody() {
        let meeting = AheadMeeting::new(2);
        meeting.arrive(false, None);
        meeting.arrive(true, Some(vec![record(1)]));
        assert_eq!(meeting.records(), None);
        let meeting = AheadMeeting::new(2);
        drop(AheadArrival {
            meeting: &meeting,
            drafter: false,
            arrived: false,
            chosen: false,
        });
        meeting.arrive(true, Some(vec![record(1)]));
        assert_eq!(meeting.records(), None);
        let meeting = AheadMeeting::new(2);
        meeting.arrive(true, Some(vec![record(1)]));
        drop(AheadArrival {
            meeting: &meeting,
            drafter: true,
            arrived: false,
            chosen: false,
        });
        assert_eq!(meeting.plan(), AheadPlan::Nothing);
        // a choice is made once: the first stands
        let meeting = AheadMeeting::new(1);
        meeting.choose(AheadPlan::Alone, None);
        meeting.choose(AheadPlan::Nothing, None);
        assert_eq!(meeting.plan(), AheadPlan::Alone);
        // **the drafter's requests travel with its choice, and every card reads the same records**
        // (TF-P02-104 S4: a rank of a split drafter computes them again and is held to them)
        let meeting = AheadMeeting::new(1);
        meeting.arrive(true, Some(vec![record(3)]));
        assert_eq!(meeting.records(), Some(vec![record(3)]));
        assert_eq!(meeting.records(), Some(vec![record(3)]), "read, not taken");
        let request = crate::kernels::dflash::DraftRequest {
            seat: 3,
            position: 9,
            anchor: 7,
        };
        meeting.choose(
            AheadPlan::Split {
                scanned: 15,
                compact: 16,
                mlp_rows: None,
                walks: true,
            },
            Some((vec![request], 15)),
        );
        meeting.choose(AheadPlan::Nothing, None);
        assert_eq!(meeting.drafted(), Some((vec![request], 15)));
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;

    /// **A Gemma 4 rank's room shortfall is a refusal that moved nothing** ([`gemma4_refused_for_room`]): the
    /// step's mapping refuses before its first wave, so a group whose every rank answered it is the ordinary `BUSY`;
    /// a driver's error or another card's break is not.
    ///
    /// **Mutation caught:** a room shortfall read as a fault (the group fenced where one card waits), or any `Other`
    /// error read as a refusal.
    #[test]
    fn a_gemma4_ranks_room_shortfall_moved_nothing() {
        let short = io::Error::other(crate::kernels::schedule::PoolRoomShort {
            detail: "pool_room_short: seat 1's step through 1280 needs 16 blocks".to_owned(),
        });
        assert!(gemma4_refused_for_room(&short));
        assert!(gemma4_refused_for_room(&io::Error::new(
            io::ErrorKind::InvalidInput,
            "a refusal"
        )));
        assert!(!gemma4_refused_for_room(&io::Error::other(
            "a card's fault"
        )));
        assert!(!gemma4_refused_for_room(&io::Error::from_raw_os_error(22)));
    }

    /// **A rehearsal refused on one rank is the group's refusal, a fault on one rank breaks it**
    /// ([`rehearsal_outcome`], the ordinary `BUSY` contract): a room shortfall (a verify shadow's
    /// included), a dry state pool and an engine's own refusal moved nothing on the card that
    /// answered it, while the other ranks rehearsed (what a refused pass may leave, their room figures
    /// apart from the refusing rank's until the retry), so the group answers the refusal, `BUSY` for a
    /// shortfall, unfenced; a driver's error is a card's fault.
    ///
    /// **Mutation.** Read a shortfall as a fault (drop the `PoolRoomShort` arm of
    /// `refused_in_rehearsal`): the one-rank shortfall breaks the group; read every error as a
    /// refusal: the driver's error does not.
    #[test]
    fn a_shortfall_on_one_rank_is_the_groups_busy_and_a_fault_breaks_it() {
        use crate::kernels::schedule::PoolRoomShort;
        let short = || {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                PoolRoomShort {
                    detail: "pool_room_short: seat 1's step needs 2 blocks bytes_short=64"
                        .to_owned(),
                },
            )
        };
        assert_eq!(
            rehearsal_outcome(&[Ok(()), Ok(())]),
            RehearsalOutcome::Rehearsed
        );
        assert_eq!(
            rehearsal_outcome(&[Ok(()), Err(short())]),
            RehearsalOutcome::Refused
        );
        let dry = io::Error::new(
            io::ErrorKind::OutOfMemory,
            "state pages: no recurrent-state page is free for seat 4",
        );
        assert_eq!(
            rehearsal_outcome(&[Err(dry), Ok(())]),
            RehearsalOutcome::Refused
        );
        assert_eq!(
            rehearsal_outcome(&[Ok(()), Err(io::Error::from_raw_os_error(12))]),
            RehearsalOutcome::Broken
        );
        assert_eq!(
            rehearsal_outcome(&[Err(short()), Err(io::Error::other("a copy failed"))]),
            RehearsalOutcome::Broken
        );
        let answered = rehearsal_refusal(device_refusal, &short());
        assert_eq!(
            answered.status(),
            tenta_device::plugin::status::Status::BUSY
        );
        assert!(matches!(answered, AmdPluginRefusal::PoolRoomShort(_)));
        let dry = io::Error::new(
            io::ErrorKind::OutOfMemory,
            "state pages: no recurrent-state page is free for seat 4",
        );
        assert!(matches!(
            rehearsal_refusal(device_refusal, &dry),
            AmdPluginRefusal::StatePagesDry(_)
        ));
    }

    impl GroupCard for usize {
        fn release(&mut self) {}
    }

    /// A card that counts its releases.
    struct Counted(usize);

    impl GroupCard for Counted {
        fn release(&mut self) {
            self.0 += 1;
        }
    }

    /// **A card releases the others the moment its word fails after it may have moved, or panics;
    /// a refusal made before anything moved releases nothing** — so a refusal every card makes
    /// alike leaves the group as it was (S24-E).
    ///
    /// **Mutation caught:** the release on every error (a refused word would break the group), or
    /// on none (a failed card leaves the others' queues stopped at its gates until a timeout).
    #[test]
    fn a_card_that_fails_after_it_moved_releases_the_others_at_once() {
        let mut card = Counted(0);
        assert!(run_releasing(&mut card, |_| Ok(())).is_ok());
        assert_eq!(card.0, 0);
        assert!(run_releasing(&mut card, |_| -> io::Result<()> { Err(refused("no")) }).is_err());
        assert_eq!(card.0, 0, "a refusal before moving releases nothing");
        assert!(
            run_releasing(&mut card, |_| -> io::Result<()> {
                Err(io::Error::other("moved"))
            })
            .is_err()
        );
        assert_eq!(card.0, 1);
        let panicked = run_releasing(&mut card, |_| -> io::Result<()> { panic!("card fails") });
        assert!(panicked.is_err());
        assert_eq!(card.0, 2, "a panic releases");
        // in a group, the failing follower releases itself and no other card
        let mut cards: Vec<Counted> = (0..4).map(|_| Counted(0)).collect();
        let (lead, rest) = cards.split_first_mut().expect("a lead");
        let (a, b) = run_group(
            lead,
            |_: &mut Counted| Ok(()),
            rest.iter_mut().enumerate().map(|(index, card)| {
                (card, move |_: &mut Counted| {
                    if index == 1 {
                        Err(io::Error::other("moved"))
                    } else {
                        Ok(())
                    }
                })
            }),
        );
        assert!(a.is_ok() && b[1].is_err());
        assert_eq!(
            cards.iter().map(|card| card.0).collect::<Vec<_>>(),
            [0, 0, 1, 0]
        );
    }

    /// **The startup line names the attention layout** (ADR-0049 slice S24-7): each card's key
    /// heads and the output projection's combination — the pair's gather, the rank tree past it —
    /// or the reason it stays whole on every card.
    ///
    /// **Mutation caught:** a pair labelled as summing by the rank tree (its bits are one card's
    /// gather), or a group with one whole card labelled as split.
    /// **The composition answers the wire the group's partials cross as** (TF-P02-104, ABI 24
    /// `exchange_encoding`): BF16 on a pair that runs the default wire, E4M3 where the E4M3
    /// exchange runs (it wins: the two never run together), `f32` otherwise; only E4M3 carries a
    /// block.
    ///
    /// **Mutation caught:** a BF16 pair composed as `f32` (a pin of the exact exchange would match
    /// a BF16 one), or the E4M3 group composed as BF16.
    #[test]
    fn the_composition_names_the_exchange_wire() {
        use tenta_device::plugin::repr::TensorCompositionRepr as Composition;
        let choice = tenta_tensor_parallel::exchange::ExchangeChoice::unmeasured(2);
        let layouts = [Ok((2, 1)), Ok((2, 1))];
        let of = |wire| composition_of(2, &layouts, &choice, 3, wire);
        assert_eq!(
            of((false, true)).exchange_encoding,
            Composition::ENCODING_BF16
        );
        assert_eq!(of((false, true)).exchange_block, 0);
        assert_eq!(
            of((false, false)).exchange_encoding,
            Composition::ENCODING_F32
        );
        assert_eq!(
            of((true, false)).exchange_encoding,
            Composition::ENCODING_E4M3
        );
        assert_eq!(of((true, false)).exchange_block, Composition::E4M3_BLOCK);
    }

    /// **A link answers the road it was measured over**, the remote road of a pair across plugin
    /// instances (ABI 25) among them, and its figures in whole units.
    #[test]
    fn a_measured_link_names_its_road() {
        use tenta_device::plugin::repr::TensorLinkRepr as Link;
        let figures = tenta_tensor_parallel::planner::LinkFigures {
            latency_us: 21.8,
            bytes_per_us: 458.2,
        };
        for (road, tag) in [
            ("peer", Link::ROAD_PEER),
            ("host", Link::ROAD_HOST),
            ("local", Link::ROAD_SAME_CARD),
            ("remote", Link::ROAD_REMOTE),
        ] {
            let link = measured_link(0, 1, road, Some(&figures));
            assert_eq!((link.road, link.measured), (tag, 1), "{road}");
        }
        let link = measured_link(0, 1, "remote", Some(&figures));
        assert_eq!(
            (link.latency_ns, link.bytes_per_second),
            (21_800, 458_200_000)
        );
        let unmeasured = measured_link(0, 2, "remote", None);
        assert_eq!(
            (unmeasured.road, unmeasured.measured, unmeasured.latency_ns),
            (Link::ROAD_REMOTE, 0, 0)
        );
        tenta_device::plugin::repr::admit_tensor_links(&[link]).expect("a pair's remote link");
    }

    #[test]
    fn the_startup_line_names_the_attention_layout() {
        assert_eq!(
            attention_label(&[Ok((2, 1)), Ok((2, 1))], 2, false),
            "key-heads:2,2/gather"
        );
        assert_eq!(
            attention_label(&[Ok((1, 1)), Ok((1, 1)), Ok((2, 1))], 3, true),
            "key-heads:1,1,2/rank-tree"
        );
        assert_eq!(
            attention_label(&[Err("grid-needs-half-cache"); 5], 5, true),
            "whole:grid-needs-half-cache"
        );
        assert_eq!(
            attention_label(&[Ok((1, 1)), Err("narrow-cache")], 2, false),
            "whole:narrow-cache"
        );
        // the grid (S24-8): Qwen 3.8 over five, six and eight cards, and the pair's diagnostic grid
        assert_eq!(
            attention_label(&[Ok((4, 5)); 5], 5, true),
            "grid:1x5/rank-tree"
        );
        assert_eq!(
            attention_label(&[Ok((2, 3)); 6], 6, true),
            "grid:2x3/rank-tree"
        );
        assert_eq!(
            attention_label(&[Ok((1, 2)); 8], 8, true),
            "grid:4x2/rank-tree"
        );
        assert_eq!(
            attention_label(&[Ok((4, 2)); 2], 2, false),
            "grid:1x2/rank-tree"
        );
        // the dense engine's (S24-7b): Bielik's eight key heads over a pair and over three cards
        assert_eq!(
            attention_label(&[Ok((4, 1)), Ok((4, 1))], 2, false),
            "key-heads:4,4/gather"
        );
        assert_eq!(
            attention_label(&[Ok((2, 1)), Ok((3, 1)), Ok((3, 1))], 3, true),
            "key-heads:2,3,3/rank-tree"
        );
        // a shape of layer kinds (Gemma 4, ADR-0049 amendment of 2026-12-06): its pair splits the output by its
        // contraction, as the shape answers it
        assert_eq!(
            attention_label(&[Ok((1, 1)), Ok((1, 1))], 2, true),
            "key-heads:1,1/rank-tree"
        );
    }

    /// **A group of any size the span admits is admitted for both engines, and refused by name
    /// for a schedule class no engine runs, before anything streams** (ADR-0049 slices S24-5 and
    /// S24-6); a pipeline span of any size is not asked.
    ///
    /// **Mutation caught:** the schedule class not read, or the hybrid engine's group of more than
    /// two cards still refused.
    #[test]
    fn a_group_of_either_engine_is_admitted_before_it_streams() {
        for cards in 2..=8 {
            assert!(admit_group_cards(true, cards, 1).is_ok(), "a hybrid group");
            assert!(admit_group_cards(true, cards, 0).is_ok(), "a dense group");
            assert!(
                admit_group_cards(false, cards, 7).is_ok(),
                "a pipeline span"
            );
        }
        for cards in 3..=8 {
            let refusal = admit_group_cards(true, cards, 7).unwrap_err().to_string();
            assert!(refusal.contains("schedule class 7"), "{refusal}");
            // a routed stream is a pair at most, refused in its cut's sentence (ADR-0049 amendment of 2026-12-11)
            let refusal = admit_group_cards(true, cards, 5).unwrap_err().to_string();
            assert!(
                refusal.contains(crate::kernels::schedule::STREAM_WHOLE_ATTENTION_REFUSAL),
                "{refusal}"
            );
        }
        assert!(
            admit_group_cards(true, 2, 5).is_ok(),
            "a routed stream's pair"
        );
    }

    fn refused(message: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, message)
    }

    /// **A word runs on every card of a group of two to eight, each on its card's own value, and
    /// every answer comes back in rank order** — the followers on threads of their own, at once:
    /// every follower waits at a barrier of the whole group, so a run that ran them one after
    /// another would never return.
    ///
    /// **Mutation caught:** the followers joined as they are spawned (the barrier never fills), or
    /// their answers collected out of rank order.
    #[test]
    fn a_word_runs_on_every_card_at_once() {
        for ranks in 2..=8 {
            let barrier = std::sync::Barrier::new(ranks);
            let mut cards: Vec<usize> = (0..ranks).map(|rank| rank * 10).collect();
            let (lead, rest) = cards.split_first_mut().expect("a lead");
            let (a, b) = run_group(
                lead,
                |card: &mut usize| {
                    barrier.wait();
                    *card += 1;
                    Ok(*card)
                },
                rest.iter_mut().map(|card| {
                    (card, |card: &mut usize| {
                        barrier.wait();
                        *card += 1;
                        Ok(*card)
                    })
                }),
            );
            assert_eq!(a.unwrap(), 1);
            let b: Vec<usize> = b.into_iter().map(Result::unwrap).collect();
            assert_eq!(b, (1..ranks).map(|rank| rank * 10 + 1).collect::<Vec<_>>());
            assert_eq!(
                cards,
                (0..ranks).map(|rank| rank * 10 + 1).collect::<Vec<_>>()
            );
        }
    }

    /// **A card whose thread panics answers an error for that card alone**; every other card still
    /// answers its word.
    #[test]
    fn a_panicking_card_answers_an_error_for_itself() {
        let mut cards = [0usize, 1, 2, 3];
        let (lead, rest) = cards.split_first_mut().expect("a lead");
        let (a, b) = run_group(
            lead,
            |_: &mut usize| Ok(0usize),
            rest.iter_mut().map(|card| {
                (card, |card: &mut usize| {
                    assert!(*card != 2, "card two fails");
                    Ok(*card)
                })
            }),
        );
        assert!(a.is_ok());
        assert!(b[0].is_ok() && b[1].is_err() && b[2].is_ok());
    }

    /// **Every card refusing before it moved is the word's refusal; anything else breaks the
    /// group**, for groups of two to eight: one card failing after it moved, one card answering
    /// while another refused, or the lead alone failing.
    ///
    /// **Mutation caught:** `all` read as `any` over the followers (a group one card of which moved
    /// would answer a plain refusal and stay unfenced).
    #[test]
    fn a_group_settles_as_every_card_refused_or_breaks() {
        for ranks in 2..=8 {
            let followers = ranks - 1;
            let ok = || -> Vec<io::Result<()>> { (0..followers).map(|_| Ok(())).collect() };
            let all_refused =
                || -> Vec<io::Result<()>> { (0..followers).map(|_| Err(refused("no"))).collect() };
            assert_eq!(group_outcome(&Ok(()), &ok()), GroupOutcome::Answered);
            assert_eq!(
                group_outcome::<(), ()>(&Err(refused("no")), &all_refused()),
                GroupOutcome::Refused
            );
            let mut moved = all_refused();
            moved[followers - 1] = Err(io::Error::other("moved"));
            assert_eq!(
                group_outcome::<(), ()>(&Err(refused("no")), &moved),
                GroupOutcome::Broken
            );
            let mut one_answered = all_refused();
            one_answered[0] = Ok(());
            assert_eq!(
                group_outcome::<(), ()>(&Err(refused("no")), &one_answered),
                GroupOutcome::Broken
            );
            assert_eq!(
                group_outcome::<(), ()>(&Err(io::Error::other("moved")), &ok()),
                GroupOutcome::Broken
            );
            assert_eq!(
                group_outcome::<(), ()>(&Ok(()), &all_refused()),
                GroupOutcome::Broken
            );
        }
        // the cause named is the first card's in rank order
        let error = first_error::<(), ()>(
            Ok(()),
            vec![Ok(()), Err(refused("second")), Err(refused("third"))],
        );
        assert_eq!(error.to_string(), "second");
        // a card's answer to a meeting another broke is a consequence, not the cause
        let broken = || io::Error::other(crate::kernels::group::GROUP_BROKEN);
        let error = first_error::<(), ()>(
            Err(broken()),
            vec![Err(broken()), Err(io::Error::other("the cause"))],
        );
        assert_eq!(error.to_string(), "the cause");
        let error = first_error::<(), ()>(Err(broken()), vec![Err(broken())]);
        assert_eq!(error.to_string(), crate::kernels::group::GROUP_BROKEN);
        // so is a card's answer to its member's link, which the failing card released: the cards
        // before it in rank order answer the link's break, and the cause is the card's own error
        let link = || {
            io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the member's exchange link is broken: rank 1 of the tensor-parallel group failed a word",
            )
        };
        assert!(crate::kernels::remote::broken_link(&link()));
        let error = first_error::<(), ()>(
            Err(link()),
            vec![Err(io::Error::other("rank 1's own failure"))],
        );
        assert_eq!(error.to_string(), "rank 1's own failure");
        // a link the far member broke is every card's answer and stays the cause named
        let error = first_error::<(), ()>(Err(link()), vec![Err(link())]);
        assert!(crate::kernels::remote::broken_link(&error));
        // another failure of the link (a peer that never answered) is a cause of its own
        let silent = io::Error::new(io::ErrorKind::BrokenPipe, "rank 2 answered no pong");
        assert!(!crate::kernels::remote::broken_link(&silent));
    }
}

/// **The `N`-generic exchange on a device** (ADR-0049 slice S24-E): `N` rank engines of the group
/// plumbing — each its own queue, its rank-addressed receive slots, its signal bank and its exchange
/// map — run several all-reduces through `run_group` and `TensorMeeting(N)`, gated by chained
/// barrier-AND packets (two packets at seven and eight ranks). The sum is the host's rank-order
/// `f32` sum, bit for bit, on every rank.
///
/// **Emulation, bug-finding only, no speed claims**: the ranks share one card (or are laid over the
/// two cards in blocks), so this proves the plumbing addresses, signals and orders right, and says
/// nothing about the speed or the correctness of a group of real cards past two.
///
/// Run by hand under the card locks, one GPU process at a time:
/// `cargo test -p tenta-backend-amd --features amd --lib --
/// --ignored emulated_exchange --nocapture --test-threads 1`
#[cfg(test)]
mod emulated_exchange {
    use super::*;
    use crate::discovery::Device;
    use crate::kernels::group::{
        Emulation, ExchangeMap, Gate, ReceiveSlots, SIGNAL_STRIDE, TensorRank, signal_bank,
    };
    use crate::kernels::program::{Dispatch, Program};
    use crate::kernels::qwen::{DispatchRunner, ElementwiseOp, elementwise_flat};
    use crate::kernels::stage::copy;
    use crate::memory::{MemoryBuffer, MemoryKind};
    use crate::submit::NativeContext;
    use std::mem::ManuallyDrop;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tenta_tensor_parallel::partition::TreeAdd;

    /// Rows by features of one partial: an 8-row pass of a 5,120-wide model.
    const ELEMENTS: usize = 8 * 5120;
    /// Exchanges a run makes: both parities of the slots, each twice and more.
    const EXCHANGES: usize = 6;

    /// One rank engine of the plumbing: what an engine's tensor state holds of the exchange.
    struct Rank {
        runner: DispatchRunner,
        group: TensorRank,
        _slots: ReceiveSlots,
        signals: ManuallyDrop<MemoryBuffer>,
        partial: MemoryBuffer,
        sum: MemoryBuffer,
        map: Option<ExchangeMap>,
        meeting: Option<Arc<TensorMeeting>>,
        /// The exchange this rank fails at, before it hands its partial over (the fault run).
        fails_at: Option<usize>,
        /// The negative control: no gate, so a sum may read a slot before its partial landed.
        ungated: bool,
        /// The control of the fault run: a failing rank does not release the others from its own
        /// thread, only after every thread joined (what `settle_group` alone did before S24-E).
        held: bool,
    }

    // SAFETY: as `ResidentEngine`'s: every buffer is a mapped KFD allocation of the process, and a
    // rank is used by one thread at a time, the one `run_group` hands it to.
    unsafe impl Send for Rank {}

    impl GroupCard for Rank {
        fn release(&mut self) {
            if !self.held {
                self.break_up();
            }
        }
    }

    impl Rank {
        /// What `tensor_break_up` does to an engine: its signals lowered, the meeting broken.
        fn break_up(&mut self) {
            crate::kernels::group::release_bank(
                &mut self.signals,
                EXCHANGES,
                self.meeting.as_deref(),
            );
        }
    }

    impl Drop for Rank {
        fn drop(&mut self) {
            // SAFETY: taken once, here; mapped into peers, so kept for the process (ADR-0032).
            crate::kernels::group::keep_mapped(unsafe { ManuallyDrop::take(&mut self.signals) });
        }
    }

    /// Rank `rank`'s partial of exchange `exchange`: values whose rank-order sum rounds.
    fn values(rank: usize, exchange: usize) -> Vec<f32> {
        (0..ELEMENTS)
            .map(|i| {
                let x = (i * 31 + rank * 1_009 + exchange * 7) as f32;
                (x * 0.37).sin() * (1.0 + rank as f32) + 1e-3 * (i % 97) as f32
            })
            .collect()
    }

    /// The host's sum of every rank's partial in rank order, as every rank adds them.
    fn host_sum(ranks: usize, exchange: usize) -> Vec<f32> {
        let mut sum = values(0, exchange);
        for rank in 1..ranks {
            for (total, value) in sum.iter_mut().zip(values(rank, exchange)) {
                *total += value;
            }
        }
        sum
    }

    fn add(output: u64, a: u64, b: u64) -> Dispatch {
        Dispatch {
            program: Program::Elementwise,
            workgroups: ELEMENTS.div_ceil(256) as u32,
            barrier: true,
            arguments: elementwise_flat(output, a, b, 0, ELEMENTS, ElementwiseOp::Add),
        }
    }

    impl Rank {
        /// One exchange: arm, meet, hand the partial to every peer's slot for this rank behind
        /// the handoff signal, then — gated on every peer's signal — sum the partials in rank
        /// order, wait, read, meet. Answers the rank's sum.
        fn exchange(&mut self, exchange: usize) -> io::Result<Vec<f32>> {
            let map = self
                .map
                .clone()
                .ok_or_else(|| io::Error::other("unconnected"))?;
            let meeting = self
                .meeting
                .clone()
                .ok_or_else(|| io::Error::other("unconnected"))?;
            self.partial
                .write_f32(0, &values(self.group.rank(), exchange))?;
            self.signals
                .write_u64_volatile(exchange * SIGNAL_STRIDE + 8, 1)?;
            meeting.wait()?;
            if self.fails_at == Some(exchange) {
                return Err(io::Error::other("this rank fails before its handoff"));
            }
            // **A late sender**: rank zero on even exchanges and the last rank on odd ones hands
            // its partial over 20 ms late, so a sum not held by its gate reads the slot's previous
            // partial (two exchanges back) and differs from the host's.
            let late = if exchange.is_multiple_of(2) {
                0
            } else {
                self.group.ranks() - 1
            };
            if self.group.rank() == late {
                std::thread::sleep(Duration::from_millis(20));
            }
            let bytes = ELEMENTS * 4;
            let parity = exchange & 1;
            let sends: Vec<Dispatch> = self
                .group
                .peers()
                .map(|peer| copy(map.slot_on[peer][parity], self.partial.va(), bytes))
                .collect();
            self.runner
                .enqueue_linked(&sends, 0, &[], &[map.out_signals[exchange]], false)?;
            let operand = |rank: usize| {
                if rank == self.group.rank() {
                    self.partial.va()
                } else {
                    map.slot_from[rank][parity]
                }
            };
            let mut sums = vec![add(self.sum.va(), operand(0), operand(1))];
            for rank in 2..self.group.ranks() {
                sums.push(add(self.sum.va(), self.sum.va(), operand(rank)));
            }
            let on = Gate::Exchange(exchange);
            let gate = if self.ungated { &[] } else { map.gate(&on)? };
            let submitted = self
                .runner
                .enqueue_linked(&sums, sends.len(), gate, &[], true)?;
            self.runner
                .wait_enqueued(submitted, Duration::from_secs(30))?;
            let sum = self.sum.read_f32(0, ELEMENTS)?;
            meeting.wait()?;
            Ok(sum)
        }
    }

    /// `ranks` rank engines over `cards` (in blocks: rank `r` on card `r · cards / ranks`), cut and
    /// connected as an engine's tensor state is, under `emulation`.
    fn group(
        cards: &[NativeContext],
        ranks: usize,
        emulation: &Emulation,
    ) -> io::Result<Vec<Rank>> {
        let placed: Vec<&NativeContext> = (0..ranks)
            .map(|rank| &cards[rank * cards.len() / ranks])
            .collect();
        let bytes = (ELEMENTS * 4) as u64;
        let mut built = Vec::with_capacity(ranks);
        let mut answers = Vec::with_capacity(ranks);
        for (rank, card) in placed.iter().enumerate() {
            let group = TensorRank::new(rank, ranks)?;
            let cards = crate::kernels::group::GroupCards::local(&placed);
            let slots = ReceiveSlots::open_with(card, group, &cards, bytes, emulation)?;
            let signals = signal_bank(card, EXCHANGES, group, &cards)?;
            answers.push(crate::kernels::group::TensorPeer {
                rank,
                signals: signals.va(),
                received: slots.addresses(),
                roads: slots.roads(),
                logits: 0,
                flags: 0,
            });
            built.push(Rank {
                runner: DispatchRunner::open_unprobed_on((*card).clone())?,
                group,
                _slots: slots,
                signals,
                partial: MemoryBuffer::allocate(card, bytes, MemoryKind::DeviceData)?,
                sum: MemoryBuffer::allocate(card, bytes, MemoryKind::DeviceData)?,
                map: None,
                meeting: None,
                fails_at: None,
                ungated: false,
                held: false,
            });
        }
        let meeting = TensorMeeting::with_timeout(ranks, Duration::from_secs(20));
        for rank in &mut built {
            rank.map = Some(ExchangeMap::of(rank.group, &answers, EXCHANGES)?);
            rank.meeting = Some(Arc::clone(&meeting));
        }
        println!(
            "emulated group ranks={ranks} cards={} links={}",
            cards.len(),
            crate::kernels::group::link_labels(&answers).join(",")
        );
        Ok(built)
    }

    /// One exchange's answers: the lead's sum and every follower's, in rank order.
    type Answers = (io::Result<Vec<f32>>, Vec<io::Result<Vec<f32>>>);

    /// Every exchange of a group, through `run_group`; answers each exchange's sums in rank order.
    fn run(ranks: &mut [Rank]) -> Vec<Answers> {
        let mut answers = Vec::with_capacity(EXCHANGES);
        for exchange in 0..EXCHANGES {
            let (lead, rest) = ranks.split_first_mut().expect("a lead");
            answers.push(run_group(
                lead,
                |rank: &mut Rank| rank.exchange(exchange),
                rest.iter_mut()
                    .map(|rank| (rank, move |rank: &mut Rank| rank.exchange(exchange))),
            ));
        }
        answers
    }

    fn mismatches(a: &[f32], b: &[f32]) -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
            + a.len().abs_diff(b.len())
    }

    /// Runs every exchange of `ranks` rank engines over `cards` and holds every rank's sum to the
    /// host's, bit for bit.
    fn holds(cards: &[NativeContext], ranks: usize, emulation: &Emulation) -> io::Result<()> {
        let mut group = group(cards, ranks, emulation)?;
        let began = Instant::now();
        for (exchange, (lead, rest)) in run(&mut group).into_iter().enumerate() {
            let expected = host_sum(ranks, exchange);
            for (rank, sum) in std::iter::once(lead).chain(rest).enumerate() {
                let sum = sum?;
                assert_eq!(
                    mismatches(&sum, &expected),
                    0,
                    "ranks={ranks} exchange={exchange} rank={rank}: the sum is not the host's"
                );
            }
        }
        println!(
            "emulated exchange ranks={ranks} cards={} exchanges={EXCHANGES} mismatches=0 \
             wall_ms={:.1} (emulation, bug-finding only, no speed claims)",
            cards.len(),
            began.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// **The startup measurement on the card, and two-shot's bits there** (ADR-0049 S24-9): for
    /// groups of three to eight rank engines on one card, one probe all-reduce by each algorithm
    /// over every rank's known partial leaves every rank's partial holding the rank tree's sum of
    /// them, bit for bit — the device's two-shot (exact copies of whole-block slices, owner sums,
    /// gathers behind their own signals) is one-shot's — and a ping-pong between the first and the
    /// last rank answers a time on the first rank alone. Emulation: no time here is a speed.
    #[test]
    #[ignore = "needs a card: emulated ranks on one card, run by hand under the card lock"]
    fn the_startup_measurement_runs_and_two_shot_is_one_shots_bits_on_the_card() -> io::Result<()> {
        use crate::kernels::group::ProbeCard;
        use tenta_tensor_parallel::partition::{ExchangeAlgorithm, rank_tree_adds, rank_tree_sum};
        let card = vec![NativeContext::open(Device::Second)?];
        let bytes = (ELEMENTS * 4) as u64;
        for ranks in 3..=8 {
            let mut group = group(&card, ranks, &Emulation::default())?;
            let adds =
                rank_tree_adds(ranks).map_err(|error| io::Error::other(error.to_string()))?;
            let trees: Vec<MemoryBuffer> = (0..ranks)
                .map(|_| {
                    MemoryBuffer::allocate(
                        &card[0],
                        bytes * (ranks as u64 - 2),
                        MemoryKind::DeviceData,
                    )
                })
                .collect::<io::Result<_>>()?;
            let expected: Vec<f32> = (0..ELEMENTS)
                .map(|at| {
                    let partials: Vec<f32> = (0..ranks).map(|rank| values(rank, 0)[at]).collect();
                    rank_tree_sum(&partials)
                })
                .collect();
            fn probe<'a>(rank: &'a mut Rank, tree: u64, adds: &'a [TreeAdd]) -> ProbeCard<'a> {
                let bytes = (ELEMENTS * 4) as u64;
                ProbeCard {
                    runner: &mut rank.runner,
                    signals: &mut rank.signals,
                    map: rank.map.as_ref().expect("connected"),
                    meeting: rank.meeting.as_deref().expect("connected"),
                    partial: rank.partial.va(),
                    tree,
                    stride: bytes,
                    adds,
                    exchanges: EXCHANGES / 2,
                    gathers: Some(EXCHANGES / 2),
                    slot_bytes: bytes,
                    remote: None,
                }
            }
            for algorithm in [ExchangeAlgorithm::OneShot, ExchangeAlgorithm::TwoShot] {
                for rank in &mut group {
                    let own = values(rank.group.rank(), 0);
                    rank.partial.write_f32(0, &own)?;
                }
                let (lead, rest) = group.split_first_mut().expect("a lead");
                let (lead_tree, rest_trees) = trees.split_first().expect("a tree");
                let adds = &adds;
                let (first, others) = run_group(
                    lead,
                    |rank: &mut Rank| {
                        probe(rank, lead_tree.va(), adds).time_all_reduces(ELEMENTS, algorithm, 1)
                    },
                    rest.iter_mut().zip(rest_trees).map(|(rank, tree)| {
                        let tree = tree.va();
                        (rank, move |rank: &mut Rank| {
                            probe(rank, tree, adds).time_all_reduces(ELEMENTS, algorithm, 1)
                        })
                    }),
                );
                assert!(first?.is_some(), "{ranks} {algorithm:?}");
                for time in others {
                    assert!(time?.is_some(), "{ranks} {algorithm:?}");
                }
                for rank in &group {
                    let sum = rank.partial.read_f32(0, ELEMENTS)?;
                    assert_eq!(
                        mismatches(&sum, &expected),
                        0,
                        "{ranks} cards {algorithm:?} rank {}: not the rank tree's sum",
                        rank.group.rank()
                    );
                }
            }
            let (lead, rest) = group.split_first_mut().expect("a lead");
            let (lead_tree, rest_trees) = trees.split_first().expect("a tree");
            let adds = &adds;
            let pair = (0, ranks - 1);
            let (first, others) = run_group(
                lead,
                |rank: &mut Rank| {
                    probe(rank, lead_tree.va(), adds).time_round_trips(pair, ELEMENTS * 4, 1)
                },
                rest.iter_mut().zip(rest_trees).map(|(rank, tree)| {
                    let tree = tree.va();
                    (rank, move |rank: &mut Rank| {
                        probe(rank, tree, adds).time_round_trips(pair, ELEMENTS * 4, 1)
                    })
                }),
            );
            let time = first?.expect("the first rank of the pair answers");
            for other in others {
                assert!(other?.is_none());
            }
            println!(
                "emulated startup measurement ranks={ranks} two_shot_equals_one_shot=true \
                 ping_pong_us={:.1} (emulation, bug-finding only, no speed claims)",
                time.as_secs_f64() * 1e6
            );
        }
        Ok(())
    }

    /// **Two to eight ranks on one card**: local slots, one signal bank mapped nowhere, gates of
    /// one packet up to six ranks and two at seven and eight.
    #[test]
    #[ignore = "needs a card: emulated ranks on one card, run by hand under the card lock"]
    fn emulated_exchange_on_one_card() -> io::Result<()> {
        let card = vec![NativeContext::open(Device::Second)?];
        for ranks in 2..=8 {
            holds(&card, ranks, &Emulation::default())?;
        }
        Ok(())
    }

    /// **The negative control: without its gate a sum reads a late sender's slot before the
    /// partial lands**, so the bit-for-bit check above is the gate's and not the timing's.
    #[test]
    #[ignore = "needs a card: the ungated control, run by hand under the card lock"]
    fn an_ungated_sum_reads_the_late_senders_old_partial() -> io::Result<()> {
        let card = vec![NativeContext::open(Device::Second)?];
        for ranks in [2, 4, 8] {
            let mut group = group(&card, ranks, &Emulation::default())?;
            for rank in &mut group {
                rank.ungated = true;
            }
            let mut wrong = 0;
            for (exchange, (lead, rest)) in run(&mut group).into_iter().enumerate().skip(2) {
                let expected = host_sum(ranks, exchange);
                for sum in std::iter::once(lead).chain(rest) {
                    wrong += mismatches(&sum?, &expected);
                }
            }
            println!("emulated ungated control ranks={ranks} mismatched_values={wrong}");
            assert!(
                wrong > 0,
                "ranks={ranks}: the control did not catch a missing gate"
            );
        }
        Ok(())
    }

    /// **The control of the fault run: released only after the join, a failing rank holds every
    /// other rank's queue at its gate until the queue wait gives up** — 30 s here, 120 s in an
    /// engine's step (`tensor_finish`) — which is what a failed card cost a group before S24-E.
    #[test]
    #[ignore = "needs a card: the held fault control (about 30 s), run by hand under the card lock"]
    fn a_failing_rank_released_after_the_join_holds_the_others() -> io::Result<()> {
        let card = vec![NativeContext::open(Device::Second)?];
        let ranks = 3;
        let mut group = group(&card, ranks, &Emulation::default())?;
        for rank in &mut group {
            rank.held = true;
        }
        group[ranks - 1].fails_at = Some(0);
        let began = Instant::now();
        let (lead, rest) = group.split_first_mut().expect("a lead");
        let (a, b) = run_group(
            lead,
            |rank: &mut Rank| rank.exchange(0),
            rest.iter_mut()
                .map(|rank| (rank, |rank: &mut Rank| rank.exchange(0))),
        );
        let held = began.elapsed();
        // what `settle_group` does once every thread joined
        for rank in &mut group {
            rank.break_up();
        }
        println!(
            "emulated held fault ranks={ranks} held_for_ms={:.1} answers={:?}",
            held.as_secs_f64() * 1e3,
            std::iter::once(&a)
                .chain(&b)
                .map(|answer| answer.as_ref().map(|_| ()).map_err(ToString::to_string))
                .collect::<Vec<_>>()
        );
        assert!(a.is_err() && b.iter().all(Result::is_err));
        assert!(
            held >= Duration::from_secs(20),
            "the control released early: {held:?}"
        );
        Ok(())
    }

    /// **Two to eight ranks on one card with chosen pairs forced through host slots** (the road a
    /// refused peer mapping falls back to): every pair, then the ring of neighbours.
    #[test]
    #[ignore = "needs a card: emulated ranks with host links, run by hand under the card lock"]
    fn emulated_exchange_through_host_links() -> io::Result<()> {
        let card = vec![NativeContext::open(Device::Second)?];
        for ranks in 2..=8 {
            let every: Vec<String> = (0..ranks)
                .flat_map(|a| ((a + 1)..ranks).map(move |b| format!("{a}-{b}")))
                .collect();
            holds(
                &card,
                ranks,
                &Emulation::parse(None, Some(&every.join(",")))?,
            )?;
            let ring: Vec<String> = (0..ranks)
                .map(|a| format!("{a}-{}", (a + 1) % ranks))
                .collect();
            holds(
                &card,
                ranks,
                &Emulation::parse(None, Some(&ring.join(",")))?,
            )?;
        }
        Ok(())
    }

    /// **Two to eight ranks laid over both cards in blocks**: peer slots for ranks on the other
    /// card, local ones for ranks on the same card, and every shared buffer mapped into the other
    /// card once; then the same with the cross-card pairs through host slots.
    #[test]
    #[ignore = "needs both cards: emulated ranks over two cards, run by hand under both card locks"]
    fn emulated_exchange_over_two_cards() -> io::Result<()> {
        let cards = vec![
            NativeContext::open(Device::First)?,
            NativeContext::open(Device::Second)?,
        ];
        for ranks in 2..=8 {
            holds(&cards, ranks, &Emulation::default())?;
            let across: Vec<String> = (0..ranks)
                .flat_map(|a| ((a + 1)..ranks).map(move |b| (a, b)))
                .filter(|(a, b)| a * 2 / ranks != b * 2 / ranks)
                .map(|(a, b)| format!("{a}-{b}"))
                .collect();
            holds(
                &cards,
                ranks,
                &Emulation::parse(None, Some(&across.join(",")))?,
            )?;
        }
        Ok(())
    }

    /// **A rank that fails before its handoff releases every other rank at once** (the fault run):
    /// its signals lowered and the meeting broken from its own thread, the others' gated sums run
    /// and their host threads leave the meeting, well inside the queue wait's 30 s and the
    /// meeting's 20 s.
    #[test]
    #[ignore = "needs a card: a failing emulated rank, run by hand under the card lock"]
    fn a_failing_rank_releases_every_waiter_on_the_device() -> io::Result<()> {
        let card = vec![NativeContext::open(Device::Second)?];
        for ranks in [2, 3, 5, 8] {
            for failing in [0, ranks - 1] {
                let mut group = group(&card, ranks, &Emulation::default())?;
                group[failing].fails_at = Some(2);
                let began = Instant::now();
                let answers = run(&mut group);
                let elapsed = began.elapsed();
                // the exchanges before the failure are the host's sums
                for (exchange, (lead, rest)) in answers.iter().take(2).enumerate() {
                    let expected = host_sum(ranks, exchange);
                    for sum in std::iter::once(lead).chain(rest) {
                        let sum = sum
                            .as_ref()
                            .map_err(|error| io::Error::other(error.to_string()))?;
                        assert_eq!(mismatches(sum, &expected), 0);
                    }
                }
                let (lead, rest) = &answers[2];
                let failed = std::iter::once(lead)
                    .chain(rest)
                    .nth(failing)
                    .expect("a rank");
                assert!(failed.is_err(), "the failing rank answers its failure");
                // every later exchange is refused at once: the meeting is broken for good
                for (lead, rest) in &answers[3..] {
                    assert!(std::iter::once(lead).chain(rest).all(Result::is_err));
                }
                println!(
                    "emulated fault ranks={ranks} failing={failing} released_in_ms={:.1}",
                    elapsed.as_secs_f64() * 1e3
                );
                assert!(
                    elapsed < Duration::from_secs(10),
                    "ranks={ranks}: a failed rank held the others for {elapsed:?}"
                );
            }
        }
        Ok(())
    }
}
