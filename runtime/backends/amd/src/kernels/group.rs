// =============================================================================
// File: group.rs
// Description: The device side of a tensor-parallel group of any number of cards (ADR-0049,
//              slice S24-2): a card's rank, the meeting every card of a step crosses, its
//              rank-addressed receive slots and handoff signals mapped into every peer (host
//              memory where a peer mapping is refused), and the addresses one step reads of them.
// Example: let slots = ReceiveSlots::open(&context, group, &cards, bytes)?;
// =============================================================================

//! **What a card of a group holds for the exchange, whatever the group's size.**
//!
//! - One pair of **receive slots a sender**, addressed by the sender's rank and a parity, in this
//!   card's memory and mapped into that sender's address space only: a sender writes its partial
//!   there, and two parities keep a partial from being written over the previous one before it has
//!   been read — **provided the parity alternates with every exchange a step cuts**, which is the
//!   engines' to keep: both count their cuts ([`slot_parity`]), since one of their layers may cut
//!   one exchange or two (a recurrent layer's mixer, an attention layer's gather on a pair or its
//!   output projection's all-reduce past a pair — the hybrid engine's since ADR-0049 S24-7, the
//!   dense engine's since S24-7b — beside every feed-forward's). A slot written for cut `k` is next
//!   written for cut `k + 2`, behind the gate of cut `k + 1`, which every receiver raises only after
//!   it read cut `k`. A pair of cards whose peer mapping is refused keeps that sender's slots
//!   in host memory instead (E2's host seam, [`SlotRoad::Host`]); a group whose every pair runs
//!   through the host is refused by the plugin.
//! - One **bank of handoff signals**, in host-coherent memory mapped into every peer: signal `e`
//!   falls when this card's partial of exchange `e` has landed on every peer, and every peer's gate
//!   for exchange `e` waits on it. A gate waits on `N − 1` signals; an AQL barrier-AND packet waits on
//!   at most five, so the runner chains packets beyond five
//!   (`tenta_tensor_parallel::partition::gate_packets`).
//! - The [`TensorMeeting`] every card of a step crosses before it arms its signals and after the
//!   step completes, which gives up rather than wait for a card that failed.
//!
//! Which partials are summed, and in which order, is the engines' (`kernels::chunk::tensor`,
//! `kernels::schedule::tensor`): both add a pair's two partials in the two-operand form and a
//! larger group's by the rank tree over the rank indices (ADR-0049 rule 2; the dense engine since
//! slice S24-5, the hybrid engine since S24-6).
//!
//! **Emulated ranks** (ADR-0049 slice S24-E, [`Emulation`]): a developer and test mode, labelled
//! *emulation, bug-finding only, no speed claims*. Several rank engines may run on one card: a
//! sender on the receiver's own card writes into the receiver's memory with no peer mapping
//! ([`SlotRoad::Local`]), and a buffer is mapped into another card once, however many ranks run
//! there ([`map_into_card`]). `--diagnostics tp-host-links` forces chosen pairs through host slots, so the
//! fallback for a refused peer mapping runs on a device.

#[cfg(test)]
mod flag_device_tests;
pub(crate) mod frame;

use crate::aql::FenceScope;
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::stage::{copy_exact, copy_list};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tenta_tensor_parallel::partition::{TreeAdd, TreeOperand};

/// **The receive slot a pass's `cut`-th exchange (counted from zero) moves its partials through**
/// (ADR-0049 S24-6 review; both engines since S24-7b, whose dense attention layer also cuts two): its parity, alternating with every exchange the pass cuts, so two
/// exchanges in a row never share a slot. A slot of parity `p` written for cut `k` is next written
/// for cut `k + 2`, by a segment its sender opens behind cut `k + 1`'s gate — which waits for every
/// receiver's handoff of cut `k + 1`, raised after the receiver's segment that read cut `k`'s slot
/// (its sum, or the normalization that folds it). Taken from the exchange's number instead, two
/// cuts in a row could share a slot wherever a layer cuts one exchange rather than two (an
/// attention layer whose attention is not split, a recurrent layer whose recurrence is whole), and
/// a sender's partial then landed on a slot its receiver had not yet summed.
pub(crate) const fn slot_parity(cut: usize) -> usize {
    cut & 1
}

/// A buffer mapped into another card's address space, kept for the life of the process: the
/// driver refuses to free a buffer another card still maps, so a state that is dropped hands its
/// mapped buffers here instead of freeing them (as the peer links of a pipeline span are).
struct Kept(#[allow(dead_code)] MemoryBuffer);
// SAFETY: as the pipeline links': nothing reads a kept buffer again.
unsafe impl Send for Kept {}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// Keeps `buffer` for the life of the process.
pub(crate) fn keep_mapped(buffer: MemoryBuffer) {
    KEPT.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Kept(buffer));
}

/// **Refuses by name a tensor-parallel pass that outgrows the argument arena** (ADR-0049 slice
/// S24-12b): a pass of a group of `ranks` cards publishes its segments one after another into one
/// arena of [`crate::kernels::program::MAX_DISPATCHES`] argument blocks, and its exchanges' copies
/// and rank-tree adds grow with the group, so a wide enough group (a dense pass of thirty-two cards
/// summing by `N − 1` adds an exchange; the copies are list copies, seven peers a dispatch) can
/// outgrow it. Asked before a segment is published at `next_block`; every card of the group builds
/// the same plan, so every card refuses at the same segment, and the failure releases the group as
/// any failure after a segment was published does. The bound is lifted by fusing a rank tree's adds,
/// not by this refusal.
///
/// # Errors
///
/// The pass's figures, when `next_block + dispatches` passes the arena.
pub(crate) fn admit_pass_blocks(
    next_block: usize,
    dispatches: usize,
    ranks: usize,
    width: usize,
) -> io::Result<()> {
    let arena = crate::kernels::program::MAX_DISPATCHES;
    if next_block.saturating_add(dispatches) > arena {
        // not a refusal before moving: the pass's earlier segments are published, so the group is
        // released and the model fenced as after any failure that may have moved state
        return Err(io::Error::other(format!(
            "a tensor-parallel pass of {ranks} cards and {width} rows needs more than the \
                 {arena} argument blocks one pass holds ({} by this segment): a group this wide is \
                 refused by name until a rank tree's adds are fused (ADR-0049 S24-12b)",
            next_block.saturating_add(dispatches)
        )));
    }
    Ok(())
}

#[cfg(test)]
mod arena_tests {
    /// **A pass that outgrows the arena is refused by name and not as a refusal before moving**:
    /// its earlier segments were published, so the group must be released and fenced.
    #[test]
    fn a_pass_past_the_arena_is_refused_by_name_and_fences() {
        let arena = crate::kernels::program::MAX_DISPATCHES;
        assert!(super::admit_pass_blocks(0, arena, 32, 1).is_ok());
        assert!(super::admit_pass_blocks(arena - 10, 10, 32, 1).is_ok());
        let refusal = super::admit_pass_blocks(arena - 10, 11, 32, 256).expect_err("past");
        assert!(
            refusal.to_string().contains("32 cards and 256 rows"),
            "{refusal}"
        );
        // `plugin::resident::refused_before_moving` reads only the refusal kinds as refusals
        assert_eq!(refusal.kind(), std::io::ErrorKind::Other);
    }
}

/// **What a card answers when another broke the group's meeting**: a consequence of that card's
/// failure, never its cause (`plugin::tensor` names the cause first).
pub(crate) const GROUP_BROKEN: &str = "the tensor-parallel group is broken";

/// Whether `error` is a card's answer to a meeting another card broke ([`GROUP_BROKEN`]).
pub(crate) fn broken_by_another(error: &io::Error) -> bool {
    error.to_string() == GROUP_BROKEN
}

/// How long a card waits for the others at a meeting before it gives the group up.
const MEETING_TIMEOUT: Duration = Duration::from_secs(60);

/// The bytes one handoff signal takes: kind, value, event mailbox and event id on a line.
pub(crate) const SIGNAL_STRIDE: usize = 64;
/// `AMD_SIGNAL_KIND_USER`.
pub(crate) const SIGNAL_KIND_USER: u64 = 1;

/// **The widest tensor-parallel group one process opens**: the plugin ABI's device span (ABI 21
/// group 23, `DEVICE_SPAN_MAX_STAGES`) — thirty-two since ABI 24 (ADR-0049 slice S24-12b), eight
/// before it. Every per-card table of the group runtime (a draft's tiles and signal banks, a head's
/// peer buffers, a gate's waits) is sized by it; what bounds a group further is real and refused by
/// name where it binds: the model's units (the residency rule), a grid merge's eight slices
/// (`residency::GRID_MERGE_SLICES`), and the argument arena a pass's dispatches fill
/// (`program::MAX_DISPATCHES`, refused by name when a pass outgrows it). A model across machines is
/// several plugin instances (ADR-0049 slice S24-13).
pub const MAX_GROUP_CARDS: usize = tenta_device::plugin::repr::DEVICE_SPAN_MAX_STAGES;

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// The words every startup line and refusal of emulation carries (ADR-0049 decision 1).
pub const EMULATION_LABEL: &str = "emulation, bug-finding only, no speed claims";

/// **The switches of emulated ranks** (ADR-0049 slice S24-E): diagnostics, never a serving mode,
/// and nothing measured under them is a speed or an `N > 2` correctness claim.
///
/// - `--diagnostics tp-emulate=N` ([`crate::diagnostics::tp_emulate`]): a model loaded on one card
///   (no `--devices` span) runs as a tensor-parallel group of `N` rank engines on that card, each
///   with its own queue. A dense model runs any `N` (its rank-tree sums, S24-5), and so does a
///   hybrid model (S24-6).
/// - `--diagnostics tp-host-links=a-b[+c-d]` ([`crate::diagnostics::tp_host_links`]): the slots of
///   each named rank pair (both directions) are cut in host memory, the road a refused peer mapping
///   falls back to, on emulated or real cards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Emulation {
    /// The ranks a one-card load runs as, when emulated.
    pub ranks: Option<usize>,
    /// The rank pairs forced through host slots, each `(low, high)`.
    pub host_links: Vec<(usize, usize)>,
}

/// The switches the host's `--diagnostics` set ([`Emulation::ask_ranks`],
/// [`Emulation::ask_host_links`]); none until it does.
static ASKED: Mutex<Emulation> = Mutex::new(Emulation {
    ranks: None,
    host_links: Vec::new(),
});

/// The fault [`crate::diagnostics::tp_fault`] asked for, `(rank, frame)`.
static FAULT: Mutex<Option<(usize, u64)>> = Mutex::new(None);

impl Emulation {
    /// The switches this process was asked for.
    pub fn asked() -> Self {
        ASKED.lock().map(|asked| asked.clone()).unwrap_or_default()
    }

    /// **Asks for `ranks` emulated rank engines** on a one-card load.
    ///
    /// # Errors
    ///
    /// Refused for a rank count outside 2 to [`MAX_GROUP_CARDS`].
    pub fn ask_ranks(ranks: usize) -> io::Result<()> {
        let parsed = Self::parse(Some(&ranks.to_string()), None)?;
        if let Ok(mut asked) = ASKED.lock() {
            asked.ranks = parsed.ranks;
        }
        Ok(())
    }

    /// **Forces the rank pairs `links` names through host slots**: pairs `a-b` separated by `+`
    /// (or `,`).
    ///
    /// # Errors
    ///
    /// Refused for a link that is not two distinct ranks of a group.
    pub fn ask_host_links(links: &str) -> io::Result<()> {
        let parsed = Self::parse(None, Some(&links.replace('+', ",")))?;
        if let Ok(mut asked) = ASKED.lock() {
            asked.host_links = parsed.host_links;
        }
        Ok(())
    }

    /// **Asks for the fault `rank:frame`** ([`injected_fault`]).
    ///
    /// # Errors
    ///
    /// Refused for anything but `rank:frame`.
    pub fn ask_fault(fault: &str) -> io::Result<()> {
        let parsed = parse_fault(fault).ok_or_else(|| {
            refused(format!(
                "tp-fault={fault}: a fault is `rank:frame` ({EMULATION_LABEL})"
            ))
        })?;
        if let Ok(mut asked) = FAULT.lock() {
            *asked = Some(parsed);
        }
        Ok(())
    }

    /// The switches from their two values.
    ///
    /// # Errors
    ///
    /// Refused for a rank count outside 2 to [`MAX_GROUP_CARDS`], or a host link that is not two
    /// distinct ranks of a group.
    pub fn parse(ranks: Option<&str>, host_links: Option<&str>) -> io::Result<Self> {
        let ranks = match ranks.map(str::trim).filter(|value| !value.is_empty()) {
            None => None,
            Some(value) => {
                let ranks: usize = value.parse().map_err(|_| {
                    refused(format!(
                        "tp-emulate={value}: the number of rank engines a one-card load runs as"
                    ))
                })?;
                if !(2..=MAX_GROUP_CARDS).contains(&ranks) {
                    return Err(refused(format!(
                        "tp-emulate={ranks}: a group is 2 to {MAX_GROUP_CARDS} ranks"
                    )));
                }
                Some(ranks)
            }
        };
        let mut links = Vec::new();
        for link in host_links
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|link| !link.is_empty())
        {
            let pair = link.split_once('-').and_then(|(a, b)| {
                Some((
                    a.trim().parse::<usize>().ok()?,
                    b.trim().parse::<usize>().ok()?,
                ))
            });
            match pair {
                Some((a, b)) if a != b && a.max(b) < MAX_GROUP_CARDS => {
                    links.push((a.min(b), a.max(b)));
                }
                _ => {
                    return Err(refused(format!(
                        "tp-host-links names `{link}`: a link is two distinct ranks `a-b` below \
                         {MAX_GROUP_CARDS}"
                    )));
                }
            }
        }
        links.sort_unstable();
        links.dedup();
        Ok(Self {
            ranks,
            host_links: links,
        })
    }

    /// Whether any switch is set.
    #[must_use]
    pub fn active(&self) -> bool {
        self.ranks.is_some() || !self.host_links.is_empty()
    }

    /// **Whether any forced host link is a pair of a group of `ranks`**: a link naming a rank past
    /// the group forces nothing in it, so it neither admits an all-host group nor labels a real
    /// group emulated.
    #[must_use]
    pub fn forces_any_in(&self, ranks: usize) -> bool {
        self.host_links.iter().any(|&(_, high)| high < ranks)
    }

    /// **Whether this group runs under a switch of emulation**: emulated ranks, or a forced host
    /// link of its own pairs.
    #[must_use]
    pub fn applies_to(&self, ranks: usize) -> bool {
        self.ranks.is_some() || self.forces_any_in(ranks)
    }

    /// Whether the slots between ranks `a` and `b` are forced through host memory.
    #[must_use]
    pub fn forces_host(&self, a: usize, b: usize) -> bool {
        self.host_links.contains(&(a.min(b), a.max(b)))
    }
}

/// **Whether two contexts run on one card**: one `gpu_id`, whichever context of the process opened
/// it.
#[must_use]
pub(crate) fn same_card(a: &NativeContext, b: &NativeContext) -> bool {
    a.gpu_id() == b.gpu_id()
}

/// **Maps `buffer`, allocated on `own`'s card, into `card` as well** — or does nothing when `card`
/// is that card: a rank engine on the allocating card already addresses it (emulated ranks,
/// S24-E), and a second `MAP_MEMORY_TO_GPU` on one card names no mapping this code could release.
///
/// # Errors
///
/// The peer mapping's own refusal.
pub(crate) fn map_into_card(
    buffer: &MemoryBuffer,
    own: &NativeContext,
    card: &NativeContext,
) -> io::Result<()> {
    if same_card(own, card) {
        return Ok(());
    }
    buffer.map_into_peer(card)
}

/// **A card's place in a tensor-parallel group**: its rank and the group's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorRank {
    rank: usize,
    ranks: usize,
}

impl TensorRank {
    /// Rank `rank` of a group of `ranks` cards.
    ///
    /// # Errors
    ///
    /// Refused for a group of fewer than two cards or more than [`MAX_GROUP_CARDS`], or a rank
    /// outside it.
    pub fn new(rank: usize, ranks: usize) -> io::Result<Self> {
        if !(2..=MAX_GROUP_CARDS).contains(&ranks) {
            return Err(refused(format!(
                "a tensor-parallel group of {ranks} cards: a group is 2 to {MAX_GROUP_CARDS} cards of one process"
            )));
        }
        if rank >= ranks {
            return Err(refused(format!("rank {rank} of a group of {ranks} cards")));
        }
        Ok(Self { rank, ranks })
    }

    #[must_use]
    pub const fn rank(self) -> usize {
        self.rank
    }

    #[must_use]
    pub const fn ranks(self) -> usize {
        self.ranks
    }

    /// The other ranks of the group, in rank order.
    pub fn peers(self) -> impl Iterator<Item = usize> {
        (0..self.ranks).filter(move |peer| *peer != self.rank)
    }

    /// **The one other card, when the group is a pair**: what the pair's own roads address — the
    /// engines' two-operand sums, the hybrid's mirrored partials, compressed exchange, split
    /// attention and split draft. A larger group sums by the rank tree.
    #[must_use]
    pub const fn pair_peer(self) -> Option<usize> {
        if self.ranks == 2 {
            Some(1 - self.rank)
        } else {
            None
        }
    }
}

/// **Refuses a group whose cards are not one GPU target** (ADR-0049 decision 8, ruling O5): the
/// kernels are per target and the row-exact rule needs one program a family. Mixed memory is
/// allowed: the pool and the shards follow the smallest card.
///
/// # Errors
///
/// Refused when two targets differ, naming both.
pub fn admit_targets(targets: &[u32]) -> io::Result<()> {
    match targets.iter().find(|target| **target != targets[0]) {
        Some(other) => Err(refused(format!(
            "a tensor-parallel group of mixed GPU targets ({:#x} and {other:#x}) is refused: one \
             program a family",
            targets[0]
        ))),
        None => Ok(()),
    }
}

/// **Where the cards of a group meet** before a step arms its signals and after it completes: a
/// barrier of `parties` cards that gives up. A card that failed before the meeting would leave the
/// others waiting forever on a plain barrier; here the wait times out, the meeting is broken for
/// good, and every card's next step is refused instead of hanging.
///
/// **A group composed across plugin instances** (ABI 25 group 27, ADR-0049 slice S24-13a) meets the
/// same way: the cards of this member wait here as before, and the ranks other members run arrive
/// as their meeting frames do (`kernels::remote`). The last of this member's cards to arrive asks
/// its link to announce the meeting, behind every cut its cards queued, and the meeting completes
/// once every remote rank has arrived at the same generation — with the same pass word, or the
/// members are refused as diverged. A broken link breaks the meeting.
pub struct TensorMeeting {
    /// The cards of this member that meet here.
    parties: usize,
    timeout: Duration,
    state: Mutex<MeetingState>,
    arrived: Condvar,
    /// The ranks other plugin instances run, when the group is composed across them.
    remote: Option<Arc<dyn crate::kernels::remote::RemoteMeeting>>,
    /// **The stamp of the word every pass of this group runs now** (ADR-0049 slice S24-13b review
    /// H1): a digest of the plugin word's own arguments (its seats, positions and tokens), set by the
    /// plugin before the word's cards run and carried in the high bits of every pass word, so two
    /// members meeting with passes of one width but of different words are refused by name.
    stamp: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for TensorMeeting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorMeeting")
            .field("parties", &self.parties)
            .field("remote", &self.remote_parties())
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct MeetingState {
    waiting: usize,
    generation: u64,
    broken: bool,
    /// The pass word this member met with at the current generation.
    word: Option<u64>,
    /// Remote arrivals at the current generation and the next (a remote rank may complete a
    /// meeting and arrive at the next before this member saw the first complete), with each
    /// arrival's word.
    remote: [Vec<(usize, u64)>; 2],
    /// Why the meeting broke, when a member's arrival broke it.
    cause: Option<String>,
}

impl TensorMeeting {
    /// A meeting of `parties` cards.
    #[must_use]
    pub fn new(parties: usize) -> Arc<Self> {
        Self::with_timeout(parties, MEETING_TIMEOUT)
    }

    /// A meeting of `parties` cards that gives up after `timeout`.
    #[must_use]
    pub fn with_timeout(parties: usize, timeout: Duration) -> Arc<Self> {
        Self::composed(parties, timeout, None)
    }

    /// **A meeting of this member's `parties` cards and the ranks `remote` stands for** (ABI 25).
    pub(crate) fn with_remote(
        parties: usize,
        remote: Arc<dyn crate::kernels::remote::RemoteMeeting>,
    ) -> Arc<Self> {
        Self::composed(parties, MEETING_TIMEOUT, Some(remote))
    }

    fn composed(
        parties: usize,
        timeout: Duration,
        remote: Option<Arc<dyn crate::kernels::remote::RemoteMeeting>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            parties,
            timeout,
            state: Mutex::new(MeetingState {
                waiting: 0,
                generation: 0,
                broken: false,
                word: None,
                remote: [Vec::new(), Vec::new()],
                cause: None,
            }),
            arrived: Condvar::new(),
            remote,
            stamp: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// **Stamps the passes of the word about to run** with `digest` (review H1): every pass word met
    /// from now on carries its high bits.
    pub(crate) fn stamp_word(&self, digest: u64) {
        self.stamp
            .store(digest, std::sync::atomic::Ordering::Release);
    }

    /// `word` with the current word's stamp in its high bits; zero (no pass) stays zero.
    fn stamped(&self, word: u64) -> u64 {
        if word == 0 {
            return 0;
        }
        word | (self.stamp.load(std::sync::atomic::Ordering::Acquire) & PASS_STAMP_BITS)
    }

    /// The ranks that meet here: this member's cards and every remote rank.
    #[must_use]
    pub fn parties(&self) -> usize {
        self.parties + self.remote_parties()
    }

    /// The ranks other plugin instances run.
    fn remote_parties(&self) -> usize {
        self.remote
            .as_ref()
            .map_or(0, |remote| remote.remote_parties())
    }

    /// Breaks the meeting: every wait, now and later, answers an error. A card that fails a step
    /// calls it so the others do not wait out the timeout.
    pub fn break_up(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.broken = true;
        self.arrived.notify_all();
    }

    /// **A remote rank's arrival** at the meeting of `generation`, with its pass `word` (the
    /// member link's reader, ABI 25): counted for the current generation or the next, and refused —
    /// the meeting broken, by name — for any other, or a word that is not this member's.
    pub(crate) fn remote_arrived(&self, rank: usize, generation: u64, word: u64) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let at = generation
            .checked_sub(state.generation)
            .filter(|at| *at < 2);
        match at {
            // **One arrival a rank** (ADR-0049 slice S24-13b): a remote rank announces its meeting
            // to every rank of this member, so a member of several ranks reads each arrival once a
            // rank of its own; the copies after the first are the same arrival
            Some(at) => {
                if let Some(arrivals) = state.remote.get_mut(at as usize) {
                    match arrivals.iter().find(|(held, _)| *held == rank) {
                        None => arrivals.push((rank, word)),
                        Some((_, first)) if *first == word => {}
                        Some((_, first)) => {
                            let first = *first;
                            state.broken = true;
                            state.cause = Some(format!(
                                "the members diverged: rank {rank} met at generation \
                                 {generation} for pass {first:#x} and for pass {word:#x}"
                            ));
                            // the cause on the log too (review H1): a word that fails for it answers only a status
                            if let Some(cause) = state.cause.as_ref() {
                                eprintln!(
                                    "tenta-backend-amd span road=tensor meeting broken: {cause}"
                                );
                            }
                        }
                    }
                }
            }
            None => {
                state.broken = true;
                state.cause = Some(format!(
                    "the members diverged: rank {rank} met at generation {generation} and this \
                     member is at {}",
                    state.generation
                ));
                // the cause on the log too (review H1): a word that fails for it answers only a status
                if let Some(cause) = state.cause.as_ref() {
                    eprintln!("tenta-backend-amd span road=tensor meeting broken: {cause}");
                }
            }
        }
        self.arrived.notify_all();
    }

    pub(crate) fn wait(&self) -> io::Result<()> {
        self.wait_word(0)
    }

    /// **Meets the others with this pass's `word`** (zero where no pass is about to run): every
    /// rank of a group composed across plugin instances must meet with the same word, so two
    /// members that would run different words are refused here rather than at a gate that never
    /// opens.
    pub(crate) fn wait_word(&self, word: u64) -> io::Result<()> {
        let word = self.stamped(word);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.broken {
            // a member's arrival that broke the meeting names why (S24-13b): that cause, not the
            // plain words another card's failure answers
            return Err(io::Error::other(
                state
                    .cause
                    .clone()
                    .unwrap_or_else(|| GROUP_BROKEN.to_owned()),
            ));
        }
        let generation = state.generation;
        state.waiting += 1;
        state.word.get_or_insert(word);
        if state.waiting == self.parties
            && let Some(remote) = self.remote.as_ref()
        {
            // every card of this member is here: the remote ranks are told, behind every cut
            remote.announce(generation, state.word.unwrap_or(word));
        }
        let deadline = Instant::now() + self.timeout;
        loop {
            if state.generation != generation {
                return Ok(());
            }
            if state.broken {
                return Err(io::Error::other(
                    state
                        .cause
                        .clone()
                        .unwrap_or_else(|| GROUP_BROKEN.to_owned()),
                ));
            }
            let remote = self.remote_parties();
            if state.waiting == self.parties && state.remote[0].len() >= remote {
                let ours = state.word.unwrap_or(0);
                if let Some((rank, theirs)) = state.remote[0]
                    .iter()
                    .find(|(_, theirs)| *theirs != ours)
                    .copied()
                {
                    state.broken = true;
                    state.cause = Some(format!(
                        "the members diverged: rank {rank} met at generation {generation} for pass \
                         {theirs:#x} and this member for pass {ours:#x}"
                    ));
                    // the cause on the log too (review H1): a word that fails for it answers only a status
                    if let Some(cause) = state.cause.as_ref() {
                        eprintln!("tenta-backend-amd span road=tensor meeting broken: {cause}");
                    }
                    self.arrived.notify_all();
                    continue;
                }
                state.waiting = 0;
                state.generation += 1;
                state.word = None;
                let next = std::mem::take(&mut state.remote[1]);
                state.remote = [next, Vec::new()];
                self.arrived.notify_all();
                return Ok(());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                state.broken = true;
                self.arrived.notify_all();
                return Err(io::Error::other(
                    "a card did not reach the meeting of a tensor-parallel step",
                ));
            }
            state = self
                .arrived
                .wait_timeout(state, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

/// **Through what a sender's partials reach this card.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRoad {
    /// The receiving card's own memory, mapped into the sender (E3's peer road).
    Peer,
    /// Host memory mapped into both, because the card refused the sender a peer mapping (E2's host
    /// seam), or because `tp-host-links` forced the pair there.
    Host,
    /// The receiving card's own memory, written by a rank engine on the same card: no mapping
    /// (emulated ranks, S24-E).
    Local,
    /// Host memory of this process the member's link writes, because the sender runs in another
    /// plugin instance (ABI 25 group 27, ADR-0049 slice S24-13a: `kernels::remote`).
    Remote,
}

impl SlotRoad {
    /// The word the startup line prints.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Peer => "peer",
            Self::Host => "host",
            Self::Local => "local",
            Self::Remote => "remote",
        }
    }
}

/// **The addresses a card gives every other card of its group** (plain values, so they cross
/// between the threads that own the engines): where its receive slots and its bank of handoff
/// signals are in every card's address space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorPeer {
    /// This card's rank.
    pub rank: usize,
    /// The first of this card's handoff signals, one `SIGNAL_STRIDE` apart.
    pub signals: u64,
    /// By sender rank, the two slots that sender writes its partial of an even and an odd exchange
    /// into. This card's own entry is zero.
    pub received: Vec<[u64; 2]>,
    /// By sender rank, through what that sender's slots are reached; this card's own entry is
    /// [`SlotRoad::Peer`].
    pub roads: Vec<SlotRoad>,
    /// Where the other card of a pair writes its half of the head's logits (a hybrid model's);
    /// zero for a model that does not split its head.
    pub logits: u64,
    /// **This card's flag block** (`tenta_tensor_parallel::flags`) in every card's address space, zero where the
    /// group hands off through its signals: every peer of a group whose blocks are all answered and whose pairs all
    /// run on the peer road raises into it, and the group's exchanges wait in the kernel instead of at a gate.
    pub flags: u64,
}

/// **Every pair of a group as `a-b:road`**, from the answers of every card in rank order: a pair
/// runs through the host when either direction does, and is local when both ranks share a card.
#[must_use]
pub fn link_labels(peers: &[TensorPeer]) -> Vec<String> {
    let mut labels = Vec::new();
    for (low, card) in peers.iter().enumerate() {
        for (high, other) in peers.iter().enumerate().skip(low + 1) {
            let either = |road: SlotRoad| {
                card.roads.get(high) == Some(&road) || other.roads.get(low) == Some(&road)
            };
            let road = if either(SlotRoad::Remote) {
                SlotRoad::Remote
            } else if either(SlotRoad::Host) {
                SlotRoad::Host
            } else if either(SlotRoad::Local) {
                SlotRoad::Local
            } else {
                SlotRoad::Peer
            };
            labels.push(format!("{low}-{high}:{}", road.label()));
        }
    }
    labels
}

/// **Refuses a group every pair of which runs through host memory** (ADR-0049 decision 5): a
/// host-observed hop costs milliseconds, so such a group is slower than one card. A group whose
/// host pairs were forced (`tp-host-links`, emulation) is admitted: it runs to find bugs.
///
/// # Errors
///
/// Refused when no pair has a peer mapping and the host roads were not forced.
pub fn admit_links(peers: &[TensorPeer], forced: bool) -> io::Result<()> {
    let labels = link_labels(peers);
    if !forced && !labels.is_empty() && labels.iter().all(|label| label.ends_with(":host")) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "every pair of the tensor-parallel group runs through host memory ({}): the cards \
                 refused each other the peer mapping",
                labels.join(",")
            ),
        ));
    }
    Ok(())
}

/// **The road a receiver first asks for a sender's slots**: host memory when the pair is forced
/// there, local memory when both ranks run on one card, the peer mapping otherwise (which falls back
/// to host memory when the card refuses it).
fn asked_road(receiver: usize, sender: usize, same_card: bool, emulation: &Emulation) -> SlotRoad {
    if emulation.forces_host(receiver, sender) {
        SlotRoad::Host
    } else if same_card {
        SlotRoad::Local
    } else {
        SlotRoad::Peer
    }
}

/// **The cards of a group, by rank** (ADR-0049 slice S24-13a): a card this process opened, or a
/// rank another plugin instance runs, which this member reaches through its link (ABI 25 group
/// 27, `kernels::remote`). A group in one process has a card at every rank and no link.
#[derive(Clone)]
pub(crate) struct GroupCards<'a> {
    cards: Vec<Option<&'a NativeContext>>,
    link: Option<&'a Arc<crate::kernels::remote::MemberLink>>,
}

impl<'a> GroupCards<'a> {
    /// Every rank a card of this process, in rank order.
    pub(crate) fn local(cards: &[&'a NativeContext]) -> Self {
        Self {
            cards: cards.iter().copied().map(Some).collect(),
            link: None,
        }
    }

    /// A member's ranks: its own cards where it runs the rank, `None` where another plugin
    /// instance does, reached through `link`.
    pub(crate) fn member(
        cards: Vec<Option<&'a NativeContext>>,
        link: &'a Arc<crate::kernels::remote::MemberLink>,
    ) -> Self {
        Self {
            cards,
            link: Some(link),
        }
    }

    /// The group's size.
    pub(crate) fn len(&self) -> usize {
        self.cards.len()
    }

    /// The card that runs `rank`, when this process runs it.
    pub(crate) fn card(&self, rank: usize) -> Option<&'a NativeContext> {
        self.cards.get(rank).copied().flatten()
    }

    /// The member's link, when some rank runs in another plugin instance.
    pub(crate) const fn link(&self) -> Option<&'a Arc<crate::kernels::remote::MemberLink>> {
        self.link
    }

    /// Whether any rank runs in another plugin instance.
    pub(crate) fn any_remote(&self) -> bool {
        self.cards.iter().any(Option::is_none)
    }

    /// The link of a group that has a remote rank, or a refusal naming `what` asked it.
    fn link_for(&self, what: &str) -> io::Result<&'a Arc<crate::kernels::remote::MemberLink>> {
        self.link
            .ok_or_else(|| refused(format!("{what}: a remote rank and no member link")))
    }
}

/// One sender's slots on this card.
enum SenderSlots {
    /// This card's own rank: none.
    Own,
    /// Two buffers this card holds.
    Held([ManuallyDrop<MemoryBuffer>; 2]),
    /// Two receive regions the member's link holds, for a sender in another plugin instance.
    Remote([u64; 2]),
}

/// **This card's receive slots**: two a sender, addressed by its rank.
pub(crate) struct ReceiveSlots {
    /// By sender rank.
    slots: Vec<SenderSlots>,
    roads: Vec<SlotRoad>,
}

impl ReceiveSlots {
    /// **Cuts two slots of `bytes` a sender on `context`'s card, each mapped into its sender**
    /// (`cards`, every card of the group in rank order). A sender the card refuses the peer
    /// mapping gets slots in host memory; the refused buffer is kept, never freed (ADR-0032). A
    /// sender on this same card writes slots in this card's memory with no mapping; a pair
    /// `tp-host-links` names gets host slots ([`Emulation`]). A sender in another plugin
    /// instance (ABI 25) gets two receive regions of the member's link, in host memory of this
    /// card that the link's reader writes.
    ///
    /// # Errors
    ///
    /// An allocation that fails, a sender that refuses the host slots' mapping too, or a switch of
    /// emulation set to something it does not read.
    pub(crate) fn open(
        context: &NativeContext,
        group: TensorRank,
        cards: &GroupCards<'_>,
        bytes: u64,
    ) -> io::Result<Self> {
        Self::open_with(context, group, cards, bytes, &Emulation::asked())
    }

    /// [`Self::open`] under the switches `emulation` sets.
    pub(crate) fn open_with(
        context: &NativeContext,
        group: TensorRank,
        cards: &GroupCards<'_>,
        bytes: u64,
        emulation: &Emulation,
    ) -> io::Result<Self> {
        let mut slots = Vec::with_capacity(group.ranks());
        let mut roads = vec![SlotRoad::Peer; group.ranks()];
        for (sender, road_of) in roads.iter_mut().enumerate() {
            if sender == group.rank() {
                slots.push(SenderSlots::Own);
                continue;
            }
            let Some(card) = cards.card(sender) else {
                let link = cards.link_for("a receive slot")?;
                let mut remote = [0; 2];
                for (parity, at) in remote.iter_mut().enumerate() {
                    *at = link.receive_region(
                        group.rank(),
                        &[sender],
                        crate::kernels::remote::slot_region(parity),
                        bytes,
                        &[],
                    )?;
                }
                *road_of = SlotRoad::Remote;
                slots.push(SenderSlots::Remote(remote));
                continue;
            };
            let asked = asked_road(group.rank(), sender, same_card(context, card), emulation);
            let (first, road) = Self::slot(context, card, bytes, asked)?;
            // the second slot goes the way the first went: a refused mapping is the pair's
            let (second, _) = Self::slot(context, card, bytes, road)?;
            *road_of = road;
            slots.push(SenderSlots::Held([first, second]));
        }
        Ok(Self { slots, roads })
    }

    /// One slot of `bytes` on `context`'s card mapped into `sender`, by `road` or, when that is the
    /// peer road and the mapping is refused, through host memory. A local slot is this card's
    /// memory, mapped nowhere else; a host slot on this card is mapped into nothing more.
    fn slot(
        context: &NativeContext,
        sender: &NativeContext,
        bytes: u64,
        road: SlotRoad,
    ) -> io::Result<(ManuallyDrop<MemoryBuffer>, SlotRoad)> {
        if road == SlotRoad::Local {
            let buffer = MemoryBuffer::allocate(context, bytes, MemoryKind::DeviceData)?;
            return Ok((ManuallyDrop::new(buffer), SlotRoad::Local));
        }
        if road == SlotRoad::Peer {
            let buffer = MemoryBuffer::allocate(context, bytes, MemoryKind::DeviceData)?;
            match buffer.map_into_peer(sender) {
                Ok(()) => return Ok((ManuallyDrop::new(buffer), SlotRoad::Peer)),
                Err(error) => {
                    // a buffer whose peer mapping entered and failed is kept (ADR-0032)
                    keep_mapped(buffer);
                    eprintln!(
                        "tenta-backend-amd span road=tensor peer mapping refused, host slots: {error}"
                    );
                }
            }
        }
        let buffer = MemoryBuffer::allocate(context, bytes, MemoryKind::HostData)?;
        if let Err(error) = map_into_card(&buffer, context, sender) {
            keep_mapped(buffer);
            return Err(error);
        }
        Ok((ManuallyDrop::new(buffer), SlotRoad::Host))
    }

    /// By sender rank, the two slots' addresses; zero for this card's own rank.
    pub(crate) fn addresses(&self) -> Vec<[u64; 2]> {
        self.slots
            .iter()
            .map(|slot| match slot {
                SenderSlots::Own => [0, 0],
                SenderSlots::Held([a, b]) => [a.va(), b.va()],
                SenderSlots::Remote(remote) => *remote,
            })
            .collect()
    }

    /// By sender rank, through what that sender's slots are reached.
    pub(crate) fn roads(&self) -> Vec<SlotRoad> {
        self.roads.clone()
    }

    /// **The charge of these slots in this card's memory**, one allocation per slot: the slots of a sender on the peer or the local road (a
    /// host road's and a remote rank's lie in host memory).
    pub(crate) fn card_bytes(&self) -> u64 {
        self.slots
            .iter()
            .zip(&self.roads)
            .map(|(slot, road)| match (slot, road) {
                (SenderSlots::Held([a, b]), SlotRoad::Peer | SlotRoad::Local) => {
                    super::chunk::CHARGE.charged(a.size() as u64)
                        + super::chunk::CHARGE.charged(b.size() as u64)
                }
                _ => 0,
            })
            .sum()
    }
}

impl Drop for ReceiveSlots {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let SenderSlots::Held(buffers) = slot {
                for buffer in buffers.iter_mut() {
                    // SAFETY: each buffer is taken once, here, and never used again.
                    keep_mapped(unsafe { ManuallyDrop::take(buffer) });
                }
            }
        }
    }
}

/// **A bank of `count` handoff signals on `context`'s card**, user signals in host-coherent memory,
/// all lowered, mapped into every other card of the group — once a card, however many of its ranks
/// run there, and not at all into this card (emulated ranks, S24-E), nor into a rank another plugin
/// instance runs, which reads it through the member's link (ABI 25).
///
/// # Errors
///
/// An allocation or a mapping that fails.
pub(crate) fn signal_bank(
    context: &NativeContext,
    count: usize,
    group: TensorRank,
    cards: &GroupCards<'_>,
) -> io::Result<ManuallyDrop<MemoryBuffer>> {
    let mut signals = ManuallyDrop::new(MemoryBuffer::allocate(
        context,
        (count * SIGNAL_STRIDE) as u64,
        MemoryKind::HostData,
    )?);
    signals.zero()?;
    for slot in 0..count {
        signals.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
    }
    for card in other_cards(context, group, cards) {
        signals.map_into_peer(card)?;
    }
    Ok(signals)
}

/// **The cards of `group` other than `context`'s, each once**, in the rank order of their first
/// rank: what a buffer every peer of this process reads is mapped into. A rank another plugin
/// instance runs has no card here.
pub(crate) fn other_cards<'a>(
    context: &NativeContext,
    group: TensorRank,
    cards: &GroupCards<'a>,
) -> Vec<&'a NativeContext> {
    let ids: Vec<Option<u32>> = (0..cards.len())
        .map(|rank| cards.card(rank).map(NativeContext::gpu_id))
        .collect();
    first_ranks_of_other_cards(context.gpu_id(), group, &ids)
        .into_iter()
        .filter_map(|rank| cards.card(rank))
        .collect()
}

/// [`other_cards`] on the cards' `gpu_id`s (`ids`, by rank, `None` for a remote rank): the first
/// rank of every card that is not `own`, in rank order.
fn first_ranks_of_other_cards(own: u32, group: TensorRank, ids: &[Option<u32>]) -> Vec<usize> {
    let mut seen = vec![own];
    let mut ranks = Vec::new();
    for peer in group.peers() {
        if let Some(id) = ids.get(peer).copied().flatten()
            && !seen.contains(&id)
        {
            seen.push(id);
            ranks.push(peer);
        }
    }
    ranks
}

/// **Releases a card's bank of `count` handoff signals and breaks its meeting**: what a card that
/// failed a step does, from its own thread (`plugin::tensor` `run_releasing`) and again when the
/// group is fenced. Every signal is lowered, so every peer's queue stopped at a gate on it moves
/// on, and every peer's host thread leaves the meeting. Both engines' `tensor_break_up` are this
/// over the count they allocated their bank with.
pub(crate) fn release_bank(
    signals: &mut MemoryBuffer,
    count: usize,
    meeting: Option<&TensorMeeting>,
) {
    for slot in 0..count {
        let _ = signals.write_u64_volatile(slot * SIGNAL_STRIDE + 8, 0);
    }
    if let Some(meeting) = meeting {
        meeting.break_up();
    }
}

/// **An injected fault** (`--diagnostics tp-fault=rank:frame`, emulation only, S24-E): the rank
/// engine of rank `rank` fails its `frame`-th tensor-parallel step (counted from zero) after it
/// armed its signals and met the others, and before it hands anything over — so the other ranks'
/// queues wait at their gates on it, which is what the release on failure exists to end. Honoured
/// only beside `tp-emulate` or `tp-host-links`, and said and ignored otherwise.
fn injected_fault() -> Option<(usize, u64)> {
    static SAID: std::sync::Once = std::sync::Once::new();
    let fault = FAULT.lock().ok().and_then(|fault| *fault)?;
    if Emulation::asked().active() {
        return Some(fault);
    }
    SAID.call_once(|| {
        eprintln!(
            "tenta-backend-amd tp-fault={}:{} ignored: a fault is injected only under emulation \
             ({EMULATION_LABEL})",
            fault.0, fault.1
        );
    });
    None
}

/// `rank:frame`.
fn parse_fault(value: &str) -> Option<(usize, u64)> {
    let (rank, frame) = value.trim().split_once(':')?;
    Some((rank.trim().parse().ok()?, frame.trim().parse().ok()?))
}

/// **Counts a rank engine's tensor-parallel step and fails it when it is the injected fault's**
/// ([`injected_fault`]). The error is not a refusal: the step had armed its signals and met.
///
/// # Errors
///
/// The injected fault.
pub(crate) fn count_frame(rank: usize, frames: &mut u64) -> io::Result<()> {
    let frame = *frames;
    *frames += 1;
    if injected_fault() == Some((rank, frame)) {
        return Err(io::Error::other(format!(
            "an injected fault at rank {rank}, step {frame} ({EMULATION_LABEL})"
        )));
    }
    Ok(())
}

/// **Holds the cards a group is prepared against to the group**: one a rank, and this card's own
/// entry the card the engine runs on.
///
/// # Errors
///
/// Refused when the list is not one card a rank or names another card at this card's rank.
pub(crate) fn admit_cards(
    own: &NativeContext,
    group: TensorRank,
    cards: &GroupCards<'_>,
) -> io::Result<()> {
    if cards.len() != group.ranks() {
        return Err(refused(format!(
            "a group of {} cards prepared against {} cards",
            group.ranks(),
            cards.len()
        )));
    }
    let Some(card) = cards.card(group.rank()) else {
        return Err(refused(format!(
            "rank {} of the group runs in another plugin instance, and this engine runs it",
            group.rank()
        )));
    };
    if card.gpu_id() != own.gpu_id() {
        return Err(refused(format!(
            "rank {} of the group is gpu_id {}, and this engine runs on gpu_id {}",
            group.rank(),
            card.gpu_id(),
            own.gpu_id()
        )));
    }
    Ok(())
}

/// **The word a pass meets with** (ABI 25): its width, marked as a pass, so two members of a group
/// composed across plugin instances that would run passes of different widths are refused at the
/// meeting rather than at a gate that never opens.
pub(crate) const fn pass_word(width: usize) -> u64 {
    (1 << 32) | (width as u64 & 0xFFFF_FFFF)
}

/// **The bits of a pass word that carry the word's stamp** ([`TensorMeeting::stamp_word`]): all but
/// the width's thirty-two and the pass mark.
const PASS_STAMP_BITS: u64 = !((1 << 33) - 1);

/// **The stamp of one plugin word** (review H1): a 64-bit FNV-1a digest of its arguments, which every
/// member computes alike from the same word.
#[must_use]
pub(crate) fn word_stamp(parts: impl IntoIterator<Item = u64>) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for byte in part.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// **What a gate waits on**: every peer's signal of one exchange, or one signal of this card's
/// own (a traced pass's host gate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gate {
    Exchange(usize),
    Signal(u64),
}

/// **The exchange's addresses as one card's step reads them**, from every card's answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExchangeMap {
    group: TensorRank,
    /// By sender rank, the slots on this card that sender writes into.
    pub(crate) slot_from: Vec<[u64; 2]>,
    /// By peer rank, the slots on that peer this card writes into (its slots for this card's rank).
    pub(crate) slot_on: Vec<[u64; 2]>,
    /// This card's handoff signals, one an exchange.
    pub(crate) out_signals: Vec<u64>,
    /// By rank, the first of every card's handoff signals.
    pub(crate) banks: Vec<u64>,
    /// Exchange-major, the peers' handoff signals in rank order: exchange `e`'s gate is
    /// `in_signals[e·(N − 1)..(e + 1)·(N − 1)]`.
    in_signals: Vec<u64>,
    /// **The in-kernel handoff** (`tenta_tensor_parallel::flags`): this card's flag block and every peer's, by peer
    /// in rank order, where every card answered one and every pair runs on the peer road; `None` where the group
    /// hands off through its signals.
    flags: Option<FlagRoad>,
}

/// **The flag blocks one card's handoff dispatch names** (`tenta_tensor_parallel::flags`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FlagRoad {
    /// This card's block.
    own: u64,
    /// By peer in rank order, `(rank, its block)`.
    peers: Vec<(usize, u64)>,
}

/// **The mode word's raise** of [`Program::ExchangeFlags`](crate::kernels::program::Program::ExchangeFlags).
pub(crate) const FLAGS_RAISE: u64 = 1;
/// **The mode word's wait**.
pub(crate) const FLAGS_WAIT: u64 = 2;

impl FlagRoad {
    /// **The handoff dispatch** of exchange `count`: `mode` ([`FLAGS_RAISE`], [`FLAGS_WAIT`] or both) over this
    /// card's block, whose table names its peers' blocks (`tenta_tensor_parallel::flags`).
    pub(crate) fn dispatch(&self, count: u32, mode: u64) -> Dispatch {
        self.bounded(count, mode, tenta_tensor_parallel::flags::WAIT_BUDGET)
    }

    /// [`Self::dispatch`] whose wait is bounded by `budget` (a test's).
    pub(crate) fn bounded(&self, count: u32, mode: u64, budget: std::time::Duration) -> Dispatch {
        let ticks = u64::try_from(budget.as_micros() * 100)
            .unwrap_or(u64::MAX)
            .min(u64::from(u32::MAX));
        let words = tenta_tensor_parallel::flags::HandoffWords {
            block: self.own,
            count,
        };
        let mut arguments = words.arguments(0).to_vec();
        arguments.push((16, mode | (ticks << 32)));
        Dispatch {
            program: Program::ExchangeFlags,
            barrier: true,
            workgroups: 1,
            arguments,
        }
    }

    /// By peer in rank order, `(rank, its block)`.
    pub(crate) fn peers(&self) -> &[(usize, u64)] {
        &self.peers
    }
}

/// **The fences around an in-kernel handoff** (`tenta_tensor_parallel::flags`), over a packet's `(acquire, release,
/// keeps its barrier)` as its runner chose them: the packet before the handoff releases at system scope, so the
/// partial its copies wrote into a peer's memory has left this card before the raise announces it (what the handoff
/// barrier's system release did); the handoff keeps its barrier; and the packet after it acquires at system scope and
/// keeps its barrier, so it starts behind the wait and reads the peers' partials past any line this card's caches held
/// of its slots (what the gate's system acquire did). `around` is whether the packet before, the packet itself and the
/// packet after are the handoff.
pub(crate) const fn handoff_fences(
    (before, own, after): (bool, bool, bool),
    (acquire, release, keeps): (FenceScope, FenceScope, bool),
) -> (FenceScope, FenceScope, bool) {
    let acquire = if before { FenceScope::System } else { acquire };
    let release = if after { FenceScope::System } else { release };
    (acquire, release, keeps || before || own)
}

/// **This card's flag block** (`tenta_tensor_parallel::flags`): uncached memory of the card, zeroed and mapped into
/// every other card of the group this process runs, which the raises of its peers write and its waits read. Its
/// host reads the failure record after a step and writes one where the card failed.
pub(crate) struct FlagBlock {
    buffer: ManuallyDrop<MemoryBuffer>,
    /// The block's first word in this process's mapping.
    host: std::ptr::NonNull<u64>,
    /// **The exchanges this card's published steps have made** (`tenta_tensor_parallel::flags::HandoffWords`): the
    /// host's count, never the card's, so many waiting workgroups need no shared word. A chained pass's lane is
    /// published on the same queue as the plain passes, so one count runs over both.
    issued: std::sync::atomic::AtomicU32,
    /// **The group's smallest resident grid** ([`crate::kernels::phases::card_grid`] of every card; every rank runs
    /// in this process), `None` where a card has none: every rank decides its segments' handoffs by it, so the ranks
    /// agree whatever each folds (`phases::ends_in_a_fold`).
    grid: Option<u32>,
}

// SAFETY: the host touches the block only through volatile reads and writes of whole aligned words of a mapping that
// lives as long as the block, the device's view of which is uncached; nothing hands out a reference into it.
unsafe impl Send for FlagBlock {}
// SAFETY: as above.
unsafe impl Sync for FlagBlock {}

impl FlagBlock {
    /// **Cuts this card's block** and maps it into every other card of `group` this process runs.
    ///
    /// # Errors
    ///
    /// An allocation or a mapping that fails.
    pub(crate) fn open(
        context: &NativeContext,
        group: TensorRank,
        cards: &GroupCards<'_>,
    ) -> io::Result<Self> {
        let mut buffer = ManuallyDrop::new(MemoryBuffer::allocate(
            context,
            tenta_tensor_parallel::flags::BLOCK_BYTES as u64,
            MemoryKind::DeviceSignals,
        )?);
        buffer.zero()?;
        for card in other_cards(context, group, cards) {
            if let Err(error) = buffer.map_into_peer(card) {
                // SAFETY: the buffer is taken once, here, and never used again.
                keep_mapped(unsafe { ManuallyDrop::take(&mut buffer) });
                return Err(error);
            }
        }
        let host = buffer.host_word(0)?;
        let grid = (0..cards.len())
            .map(|rank| cards.card(rank).and_then(crate::kernels::phases::card_grid))
            .try_fold(u32::MAX, |least, grid| grid.map(|grid| least.min(grid)));
        let block = Self {
            buffer,
            host,
            issued: std::sync::atomic::AtomicU32::new(0),
            grid,
        };
        block.set_word(
            tenta_tensor_parallel::flags::RANKS,
            u32::try_from(group.ranks()).unwrap_or(u32::MAX),
        );
        block.set_word(
            tenta_tensor_parallel::flags::OWN_RANK,
            u32::try_from(group.rank()).unwrap_or(u32::MAX),
        );
        Ok(block)
    }

    /// **The group's smallest resident grid** ([`Self::grid`]'s field), `None` where a card has none.
    pub(crate) const fn grid(&self) -> Option<u32> {
        self.grid
    }

    /// **Writes the peers' blocks into the table** (`tenta_tensor_parallel::flags::PEER_TABLE`), once every card
    /// answered.
    pub(crate) fn set_peers(&self, road: &FlagRoad) {
        for (rank, address) in road.peers() {
            let at = tenta_tensor_parallel::flags::PEER_TABLE + 8 * rank;
            let distance = address.wrapping_sub(road.own);
            self.set_word(at, distance as u32);
            self.set_word(at + 4, (distance >> 32) as u32);
        }
    }

    /// **The exchanges this card's published steps have made**: a step's `n`th exchange waits for count
    /// `issued() + n`.
    pub(crate) fn issued(&self) -> u32 {
        self.issued.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// **Commits a published step's `exchanges`**: a step that was cut but discarded commits none, so no count runs
    /// ahead of the peers'.
    pub(crate) fn commit(&self, exchanges: u32) {
        self.issued
            .fetch_add(exchanges, std::sync::atomic::Ordering::Relaxed);
    }

    /// One owning allocation. Frames on either queue share it through the rank's Arc.
    pub(crate) fn device_bytes(&self) -> u64 {
        self.buffer.size() as u64
    }

    /// The block's address on its card.
    pub(crate) fn va(&self) -> u64 {
        self.buffer.va()
    }

    /// The 32-bit word at byte `offset`, read through the host's mapping.
    pub(crate) fn word(&self, offset: usize) -> u32 {
        // SAFETY: `offset` is one of the protocol's words, inside the block and four-byte aligned
        unsafe {
            std::ptr::read_volatile(self.host.as_ptr().cast::<u8>().add(offset).cast::<u32>())
        }
    }

    /// Writes the 32-bit word at byte `offset` through the host's mapping.
    fn set_word(&self, offset: usize, value: u32) {
        // SAFETY: as [`Self::word`]
        unsafe {
            std::ptr::write_volatile(
                self.host.as_ptr().cast::<u8>().add(offset).cast::<u32>(),
                value,
            );
        }
    }

    /// **The failure record the block holds**.
    pub(crate) fn record(&self) -> tenta_tensor_parallel::flags::FailureRecord {
        use tenta_tensor_parallel::flags::{
            FAILURE_CODE, FAILURE_COUNT, FAILURE_RANK, FailureRecord,
        };
        FailureRecord::of_words(
            self.word(FAILURE_CODE),
            self.word(FAILURE_COUNT),
            self.word(FAILURE_RANK),
        )
    }

    /// **The group's fence by name**, where a wait of card `rank` left a failure record; `None` while none stands.
    pub(crate) fn refusal(&self, rank: usize) -> Option<String> {
        self.record().refusal(rank)
    }

    /// **The record of a card that failed its step** (rank `rank`): every peer's wait that reads it ends, so no queue
    /// spins on a raise this card will not make. A record already standing is kept.
    pub(crate) fn break_up(&self, rank: usize) {
        use tenta_tensor_parallel::flags::{
            FAILURE_BROKEN, FAILURE_CODE, FAILURE_COUNT, FAILURE_RANK,
        };
        if self.word(FAILURE_CODE) != 0 {
            return;
        }
        self.set_word(
            FAILURE_COUNT,
            self.issued
                .load(std::sync::atomic::Ordering::Relaxed)
                .wrapping_add(1),
        );
        self.set_word(FAILURE_RANK, u32::try_from(rank).unwrap_or(u32::MAX));
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.set_word(FAILURE_CODE, FAILURE_BROKEN);
    }
}

impl Drop for FlagBlock {
    fn drop(&mut self) {
        // SAFETY: the buffer is taken once, here, and never used again; peers mapped it, so it is kept (ADR-0032)
        keep_mapped(unsafe { ManuallyDrop::take(&mut self.buffer) });
    }
}

impl ExchangeMap {
    /// The map of `count` exchanges for `group`'s card from `peers`, every card's answer in rank
    /// order, this card's own included.
    ///
    /// # Errors
    ///
    /// Refused when the answers are not one a rank in rank order, or an answer does not address
    /// every sender.
    pub(crate) fn of(group: TensorRank, peers: &[TensorPeer], count: usize) -> io::Result<Self> {
        admit_answers(group.ranks(), peers)?;
        let own = &peers[group.rank()];
        let slot_on = peers
            .iter()
            .map(|peer| {
                if peer.rank == group.rank() {
                    [0, 0]
                } else {
                    peer.received[group.rank()]
                }
            })
            .collect();
        let signal = |base: u64, slot: usize| base + (slot * SIGNAL_STRIDE) as u64;
        let mut in_signals = Vec::with_capacity(count * (group.ranks() - 1));
        for exchange in 0..count {
            for peer in group.peers() {
                in_signals.push(signal(peers[peer].signals, exchange));
            }
        }
        // the in-kernel handoff where every card answered a block and every pair runs on the peer road
        let flags = (peers.iter().all(|peer| {
            peer.flags != 0
                && peer
                    .roads
                    .iter()
                    .enumerate()
                    .all(|(sender, road)| sender == peer.rank || *road == SlotRoad::Peer)
        }) && group.ranks() <= tenta_tensor_parallel::flags::MAX_RANKS.min(8))
        .then(|| FlagRoad {
            own: own.flags,
            peers: group
                .peers()
                .map(|peer| (peer, peers[peer].flags))
                .collect(),
        });
        Ok(Self {
            group,
            slot_from: own.received.clone(),
            slot_on,
            out_signals: (0..count).map(|slot| signal(own.signals, slot)).collect(),
            banks: peers.iter().map(|peer| peer.signals).collect(),
            in_signals,
            flags,
        })
    }

    /// **The in-kernel handoff of this card**, `None` where the group hands off through its signals.
    pub(crate) const fn flags(&self) -> Option<&FlagRoad> {
        self.flags.as_ref()
    }

    /// This card's rank and the group's size.
    pub(crate) const fn group(&self) -> TensorRank {
        self.group
    }

    /// The signals `gate` waits on.
    ///
    /// # Errors
    ///
    /// Refused for an exchange past the map: a gate on nothing would let the segment run before its
    /// partials landed.
    pub(crate) fn gate<'a>(&'a self, gate: &'a Gate) -> io::Result<&'a [u64]> {
        match gate {
            Gate::Exchange(exchange) => {
                let width = self.group.ranks() - 1;
                exchange
                    .checked_mul(width)
                    .and_then(|start| self.in_signals.get(start..start + width))
                    .ok_or_else(|| {
                        refused(format!(
                            "a gate on exchange {exchange} of a map of {} exchanges",
                            self.out_signals.len()
                        ))
                    })
            }
            Gate::Signal(signal) => Ok(std::slice::from_ref(signal)),
        }
    }

    /// **Where this card's attention gather lands**, both parities' slots (TF-P02-104, the W4A8
    /// narrow products' gather targets on every group size): a pair gathers every head's attended
    /// row into the slot the other card writes; past a pair no attention row is gathered (each card
    /// projects its own heads and the rank tree sums the projections, ADR-0049 S24-7), so none.
    pub(crate) fn gather_slots(&self) -> Vec<u64> {
        match self.group.pair_peer() {
            Some(peer) => self.slot_from[peer].to_vec(),
            None => Vec::new(),
        }
    }

    /// **The slot of parity `parity` on this card the pair's other card writes into**, zero when
    /// the group is not a pair.
    pub(crate) fn pair_from(&self, parity: usize) -> u64 {
        self.group
            .pair_peer()
            .map_or(0, |peer| self.slot_from[peer][parity & 1])
    }

    /// **The slot of parity `parity` on the pair's other card this card writes into**, zero when the
    /// group is not a pair.
    pub(crate) fn pair_on(&self, parity: usize) -> u64 {
        self.group
            .pair_peer()
            .map_or(0, |peer| self.slot_on[peer][parity & 1])
    }
}

/// One inner add of the rank tree as a dispatch addresses it: `(output, left, right)`.
pub(crate) type TreeStep = (u64, u64, u64);

/// **Where each add of the rank tree reads and writes**, in plan order: every add but the root as
/// `(output, left, right)` — a leaf is the partial of its rank at `leaves[rank]`, an intermediate sum
/// is slot `i` of `scratch` at `i · stride` — and the root's two operands, which the exchange's last
/// sum adds. `None` for a group of one, which has no add. Both engines' sums and the startup
/// measurement's are this one plan.
pub(crate) fn tree_addresses(
    adds: &[TreeAdd],
    leaves: &[u64],
    scratch: u64,
    stride: u64,
) -> Option<(Vec<TreeStep>, (u64, u64))> {
    let read = |operand: TreeOperand| match operand {
        TreeOperand::Leaf(rank) => leaves[rank],
        TreeOperand::Node(index) => scratch + index as u64 * stride,
    };
    let (root, inner) = adds.split_last()?;
    let inner = inner
        .iter()
        .enumerate()
        .map(|(index, add)| {
            (
                scratch + index as u64 * stride,
                read(add.left),
                read(add.right),
            )
        })
        .collect();
    Some((inner, (read(root.left), read(root.right))))
}

/// Bytes of one exchanged `f32` value.
const F32_BYTES: u64 = 4;
/// Bytes of one exchanged BF16 value (TF-P02-104).
const BF16_BYTES: u64 = 2;

/// **A card's two-shot all-reduce of one exchange** (ADR-0049 decision 5, slice S24-9): the slices
/// of the exchange's `elements` values each rank reduces (`exchange::two_shot_slices`, whole blocks
/// of sixteen, the one rule every side cuts by), and the copies that move them.
///
/// 1. **Reduce-scatter** ([`Self::scatter`]): this card copies slice `s` of its partial into card
///    `s`'s slot for this card's rank, at the slice's own offset, behind the exchange's handoff.
/// 2. Once every peer's has landed, this card adds its own slice of every card's partial by the
///    rank tree ([`Self::leaves`] are the tree's leaves at the slice's offset) — the same adds over
///    the same values one-shot runs for those elements, so the bits are one-shot's.
/// 3. **All-gather** ([`Self::gather`]): this card copies its slice of the sum into every peer's
///    slot of the next cut's parity, behind the gather's own handoff; once every peer's has landed
///    it copies each owner's slice into its own sum ([`Self::gathered`]).
///
/// Every copy is exact ([`copy_list`]: up to seven ranges a dispatch, so a group of eight moves its
/// slices in one dispatch a phase rather than seven), so a slice never writes over its neighbour's.
pub(crate) struct TwoShot {
    slices: Vec<Range<usize>>,
    rank: usize,
}

impl TwoShot {
    /// **The two-shot slices of an exchange of `elements` values for this card of `group`**, or
    /// `None` — such a pass runs one-shot, the same bits — when some rank's slice would be empty
    /// (an exchange of fewer blocks than cards), or when `elements` is not whole blocks of sixteen
    /// (S24-9 review L2): the copies move whole sixteen-byte quads, so the last slice of a width
    /// that is not would round up past its values, and a compressed exchange's codes (one byte a
    /// value) would too. Every served width is whole blocks (5,120 and 4,096 features a row).
    ///
    /// # Errors
    ///
    /// The partition core's refusal of the group.
    pub(crate) fn of(group: TensorRank, elements: usize) -> io::Result<Option<Self>> {
        if !elements.is_multiple_of(tenta_tensor_parallel::exchange::SLICE_BLOCK) {
            return Ok(None);
        }
        let slices = tenta_tensor_parallel::exchange::two_shot_slices(elements, group.ranks())
            .map_err(|error| refused(error.to_string()))?;
        Ok((!slices.iter().any(Range::is_empty)).then_some(Self {
            slices,
            rank: group.rank(),
        }))
    }

    /// This card's slice.
    pub(crate) fn mine(&self) -> Range<usize> {
        self.slices.get(self.rank).cloned().unwrap_or(0..0)
    }

    /// The values of the whole exchange, every slice's.
    pub(crate) fn elements(&self) -> usize {
        self.slices.last().map_or(0, |slice| slice.end)
    }

    /// **The reduce-scatter's copies of the BF16 exchange** (TF-P02-104): slice `s` of the packed
    /// BF16 values at `packed` (two bytes a value) into card `s`'s slot of `parity` for this card's
    /// rank, at the slice's own offset of two bytes a value; a slice is whole blocks of sixteen, so
    /// every copy is whole quads.
    pub(crate) fn scatter_bf16_ranges(
        &self,
        map: &ExchangeMap,
        parity: usize,
        packed: u64,
    ) -> Vec<(u64, u64, usize)> {
        map.group()
            .peers()
            .map(|peer| {
                let slice = &self.slices[peer];
                let start = slice.start as u64 * BF16_BYTES;
                (
                    map.slot_on[peer][parity & 1] + start,
                    packed + start,
                    slice.len() * BF16_BYTES as usize,
                )
            })
            .collect()
    }

    /// **A pair's BF16 reduce-scatter** (TF-P02-104, a two-shot forced on a pair): the other card's
    /// slice of this card's `f32` partial, `(its slot of parity` `parity` `at the slice's offset of two
    /// bytes a value, the slice in the partial, its values)`, which one `PackBf16` rounds straight
    /// into the slot.
    pub(crate) fn pair_bf16_slice(
        &self,
        map: &ExchangeMap,
        parity: usize,
        partial: u64,
    ) -> (u64, u64, usize) {
        let peer = 1 - self.rank;
        let slice = &self.slices[peer];
        (
            map.slot_on[peer][parity & 1] + slice.start as u64 * BF16_BYTES,
            Self::at(partial, slice),
            slice.len(),
        )
    }

    /// **The rank tree's leaves for this card's slice under the BF16 exchange**: its own `f32`
    /// partial at the slice's offset (read rounded) and every sender's BF16 values at the slice's
    /// offset of two bytes a value (read stored), in rank order.
    pub(crate) fn bf16_leaves(&self, map: &ExchangeMap, parity: usize, partial: u64) -> Vec<u64> {
        let mine = self.mine();
        (0..map.group().ranks())
            .map(|rank| {
                if rank == self.rank {
                    Self::at(partial, &mine)
                } else {
                    map.slot_from[rank][parity & 1] + mine.start as u64 * BF16_BYTES
                }
            })
            .collect()
    }

    /// The address of `slice` in a buffer of `f32` values at `base`.
    fn at(base: u64, slice: &Range<usize>) -> u64 {
        base + slice.start as u64 * F32_BYTES
    }

    fn bytes(slice: &Range<usize>) -> usize {
        slice.len() * F32_BYTES as usize
    }

    /// **The reduce-scatter's copies**: slice `s` of `partial` into card `s`'s slot of `parity`
    /// for this card's rank, in rank order.
    #[cfg(test)]
    pub(crate) fn scatter(&self, map: &ExchangeMap, parity: usize, partial: u64) -> Vec<Dispatch> {
        copy_list(&self.scatter_ranges(map, parity, partial))
    }

    /// [`Self::scatter`]'s copies as ranges `(destination, source, bytes)`, which a member's
    /// remote road records (ABI 25).
    pub(crate) fn scatter_ranges(
        &self,
        map: &ExchangeMap,
        parity: usize,
        partial: u64,
    ) -> Vec<(u64, u64, usize)> {
        map.group()
            .peers()
            .map(|peer| {
                let slice = &self.slices[peer];
                (
                    Self::at(map.slot_on[peer][parity & 1], slice),
                    Self::at(partial, slice),
                    Self::bytes(slice),
                )
            })
            .collect()
    }

    /// **The rank tree's leaves for this card's slice**: its own partial and every sender's slot of
    /// `parity`, each at the slice's offset, in rank order.
    pub(crate) fn leaves(&self, map: &ExchangeMap, parity: usize, partial: u64) -> Vec<u64> {
        let mine = self.mine();
        (0..map.group().ranks())
            .map(|rank| {
                let base = if rank == self.rank {
                    partial
                } else {
                    map.slot_from[rank][parity & 1]
                };
                Self::at(base, &mine)
            })
            .collect()
    }

    /// **The all-gather's copies** as ranges `(destination, source, bytes)`: this card's slice of
    /// `sum` into every peer's slot of `parity` for this card's rank, which [`copy_list`] copies
    /// and a member's remote road records (ABI 25).
    pub(crate) fn gather_ranges(
        &self,
        map: &ExchangeMap,
        parity: usize,
        sum: u64,
    ) -> Vec<(u64, u64, usize)> {
        let mine = self.mine();
        map.group()
            .peers()
            .map(|peer| {
                (
                    Self::at(map.slot_on[peer][parity & 1], &mine),
                    Self::at(sum, &mine),
                    Self::bytes(&mine),
                )
            })
            .collect()
    }

    /// **The reduce-scatter's copies of a compressed exchange** (ADR-0049 S24-9): slice `s`'s
    /// E4M3 codes (one byte a value, at the value's index) and its blocks' scales (four bytes a
    /// sixteen, from `layout.scales` on) of `partial` into card `s`'s slot of `parity` for this
    /// card's rank, at their own offsets. A slice is whole blocks, so it carries its own scales; a
    /// copy of scales rounds up to whole quads and so may carry the next slice's first scales
    /// into the receiver's slot, where nothing reads them (the last slice's, a few bytes past the
    /// last scale, inside the same buffer). **A slice's scales start on four bytes, not sixteen**
    /// (`start / 4` of a slice of whole blocks): the copy's `dwordx4` loads and stores rely on the
    /// card's global accesses at four-byte alignment, which the emulated E4M3 runs exercised (three
    /// cards' slices of eight rows put the scales at offsets that are not multiples of sixteen,
    /// and two-shot answered one-shot's bits). As ranges `(destination, source, bytes)`, which
    /// [`copy_list`] copies and a member's remote road records as well (ABI 25).
    pub(crate) fn scatter_compressed_ranges(
        &self,
        map: &ExchangeMap,
        parity: usize,
        partial: u64,
        layout: Compressed,
    ) -> Vec<(u64, u64, usize)> {
        map.group()
            .peers()
            .flat_map(|peer| {
                let slice = &self.slices[peer];
                let slot = map.slot_on[peer][parity & 1];
                let scales = layout.scales + (slice.start / 4) as u64;
                [
                    (
                        slot + slice.start as u64,
                        partial + slice.start as u64,
                        slice.len(),
                    ),
                    (slot + scales, partial + scales, slice.len() / 4),
                ]
            })
            .collect()
    }

    /// **This card's slice of every rank's compressed partial, decoded** (its own included,
    /// [`decode`]): into each leaf's own decoded area at the slice's offset, and the rank tree's
    /// leaves there.
    pub(crate) fn decode_slices(
        &self,
        map: &ExchangeMap,
        parity: usize,
        partial: u64,
        layout: Compressed,
    ) -> (Vec<Dispatch>, Vec<u64>) {
        let mine = self.mine();
        let start = mine.start as u64;
        (0..map.group().ranks())
            .map(|rank| {
                let base = if rank == self.rank {
                    partial
                } else {
                    map.slot_from[rank][parity & 1]
                };
                let out = base + layout.decoded + start * F32_BYTES;
                // the program finds a code at its base plus the value's index and its scale at
                // the base plus the scales' argument plus a sixteen's four bytes: from the
                // slice's first code, the scales' argument is their offset less three quarters of
                // the slice's start
                (
                    decode(out, base + start, mine.len(), layout.scales - 3 * start / 4),
                    out,
                )
            })
            .unzip()
    }

    /// **Every other owner's slice, from its slot of `parity`, into `sum`.**
    pub(crate) fn gathered(&self, map: &ExchangeMap, parity: usize, sum: u64) -> Vec<Dispatch> {
        let ranges: Vec<(u64, u64, usize)> = map
            .group()
            .peers()
            .map(|owner| {
                let slice = &self.slices[owner];
                (
                    Self::at(sum, slice),
                    Self::at(map.slot_from[owner][parity & 1], slice),
                    Self::bytes(slice),
                )
            })
            .collect();
        copy_list(&ranges)
    }
}

/// **Where a compressed exchange keeps its parts in a partial and every slot** (TF-P02-095 S19's
/// layout; ADR-0049 S24-9 past a pair): the codes at the value's index from the start, the scales
/// from `scales` on (four bytes a sixteen), and from `decoded` on the `f32` values a group past a
/// pair decodes each card's codes into before it sums them — all inside one slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Compressed {
    pub(crate) scales: u64,
    pub(crate) decoded: u64,
}

/// **Decodes `count` compressed values at `codes` into `f32` at `out`** (the elementwise pass's
/// operation 9): each code at `codes` plus its index times its sixteen's scale at `codes +
/// scales + index / 16 · 4` — what operation 8 adds, alone.
pub(crate) fn decode(out: u64, codes: u64, count: usize, scales: u64) -> Dispatch {
    use crate::kernels::qwen::{ELEMENTWISE_EXCHANGE_ARGUMENT, ElementwiseOp, elementwise_flat};
    let mut arguments = elementwise_flat(out, codes, codes, 0, count, ElementwiseOp::Decode);
    arguments.push((ELEMENTWISE_EXCHANGE_ARGUMENT, scales));
    Dispatch {
        program: crate::kernels::program::Program::Elementwise,
        barrier: true,
        workgroups: count.div_ceil(256) as u32,
        arguments,
    }
}

/// **What the startup measurement drives on one card** (ADR-0049 decision 9, slice S24-9): the
/// card's runner, its bank of handoff signals (armed here as a pass arms them), the group's
/// addresses and meeting, its partial and rank-tree scratch, and how many of the bank's exchanges
/// (and their gather twins, a group past a pair's) it may cut. It runs before the first pass, on
/// the buffers the passes use, and leaves nothing a pass reads: every pass arms its signals and
/// writes every slot before it reads one.
pub(crate) struct ProbeCard<'a> {
    pub(crate) runner: &'a mut crate::kernels::qwen::DispatchRunner,
    pub(crate) signals: &'a mut MemoryBuffer,
    pub(crate) map: &'a ExchangeMap,
    pub(crate) meeting: &'a TensorMeeting,
    pub(crate) partial: u64,
    pub(crate) tree: u64,
    pub(crate) stride: u64,
    pub(crate) adds: &'a [TreeAdd],
    /// The pass exchanges of the bank, `0..exchanges`.
    pub(crate) exchanges: usize,
    /// The first gather signal: exchange `e`'s is this plus `e`.
    pub(crate) gathers: Option<usize>,
    /// The bytes a slot and the partial hold.
    pub(crate) slot_bytes: u64,
    /// **What the probe's segments write for remote peers** (ABI 25, ADR-0049 slice S24-13b): a
    /// member's all-reduces cross to every remote rank as a pass's do, each segment held to the
    /// writes it recorded; `None` for a group in one process.
    pub(crate) remote: Option<crate::kernels::remote::RemoteCuts>,
}

/// **The host gate a ping-pong's first send waits on** (ADR-0049 S24-9): a user signal in host
/// memory of this card, raised when cut. **Every exit opens it** (S24-9 review L1): a ping-pong that
/// fails after its segments were published — a broken meeting, a failed publication — would
/// otherwise leave this card's queue parked at the gate until the engine is destroyed. A gate
/// whose queue was not seen to finish is kept for the life of the process rather than freed under
/// a queue that may still read it (ADR-0032).
struct HostGate {
    buffer: Option<MemoryBuffer>,
    /// The queue behind the gate was seen to finish: the buffer may be freed.
    settled: bool,
}

impl HostGate {
    fn closed(context: &NativeContext) -> io::Result<Self> {
        let mut buffer = MemoryBuffer::allocate(context, 64, MemoryKind::HostData)?;
        buffer.zero()?;
        buffer.write_u64_volatile(0, SIGNAL_KIND_USER)?;
        buffer.write_u64_volatile(8, 1)?;
        Ok(Self {
            buffer: Some(buffer),
            settled: false,
        })
    }

    fn va(&self) -> u64 {
        self.buffer.as_ref().map_or(0, MemoryBuffer::va)
    }

    fn open(&mut self) -> io::Result<()> {
        match self.buffer.as_mut() {
            Some(buffer) => buffer.write_u64_volatile(8, 0),
            None => Ok(()),
        }
    }

    /// Whether the gate stands open (its value lowered).
    #[cfg(test)]
    fn is_open(&mut self) -> io::Result<bool> {
        match self.buffer.as_mut() {
            Some(buffer) => Ok(buffer.read_u64_volatile(8)? == 0),
            None => Ok(true),
        }
    }
}

impl Drop for HostGate {
    fn drop(&mut self) {
        let _ = self.open();
        if let Some(buffer) = self.buffer.take()
            && !self.settled
        {
            keep_mapped(buffer);
        }
    }
}

/// How long a probe's card waits for its own completion before it gives the group up.
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

impl ProbeCard<'_> {
    fn arm(&mut self, slots: Range<usize>) -> io::Result<()> {
        for slot in slots {
            self.signals
                .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
        }
        Ok(())
    }

    /// The address of the `slot`-th signal of rank `rank`'s bank.
    fn signal_of(&self, rank: usize, slot: usize) -> u64 {
        self.map.banks[rank] + (slot * SIGNAL_STRIDE) as u64
    }

    /// **`rounds` all-reduces of `elements` values by `algorithm`, timed** on this card from its
    /// first segment's publication to its last segment's completion: the copies, handoffs, gates
    /// and rank-tree adds a pass's exchange runs (the root's sum written over this card's partial,
    /// whose values nothing reads). Every card of the group calls it alike; the group's time is the
    /// slowest card's. `None` when two-shot cannot cut the width (a slice would be empty).
    ///
    /// # Errors
    ///
    /// A width past the slots, a broken meeting, or the device's own failure.
    pub(crate) fn time_all_reduces(
        &mut self,
        elements: usize,
        algorithm: tenta_tensor_parallel::partition::ExchangeAlgorithm,
        rounds: usize,
    ) -> io::Result<Option<Duration>> {
        use crate::kernels::qwen::{ElementwiseOp, elementwise_flat};
        use tenta_tensor_parallel::partition::ExchangeAlgorithm;
        if (elements as u64) * F32_BYTES > self.slot_bytes {
            return Err(refused(format!(
                "a probe of {elements} values past slots of {} bytes",
                self.slot_bytes
            )));
        }
        let group = self.map.group();
        let two = match algorithm {
            ExchangeAlgorithm::OneShot => None,
            ExchangeAlgorithm::TwoShot => match (TwoShot::of(group, elements)?, self.gathers) {
                (Some(two), Some(_)) => Some(two),
                _ => return Ok(None),
            },
        };
        let rounds = rounds.clamp(1, self.exchanges);
        self.arm(0..rounds)?;
        if let Some(first) = self.gathers {
            self.arm(first..first + rounds)?;
        }
        // a member arms every remote rank's proxies of the same signals before it meets (ABI 25)
        if let Some(remote) = self.remote.as_ref() {
            let mut slots: Vec<usize> = (0..rounds).collect();
            if let Some(first) = self.gathers {
                slots.extend(first..first + rounds);
            }
            remote.arm(&slots)?;
        }
        self.meeting.wait()?;
        let add = |output: u64, left: u64, right: u64, count: usize| Dispatch {
            program: crate::kernels::program::Program::Elementwise,
            barrier: true,
            workgroups: count.div_ceil(256) as u32,
            arguments: elementwise_flat(output, left, right, 0, count, ElementwiseOp::Add),
        };
        let started = Instant::now();
        let (mut plan, mut block, mut gate, mut cuts) = (Vec::new(), 0, None::<Gate>, 0);
        let mut cut = |card: &mut Self,
                       plan: &mut Vec<Dispatch>,
                       exchange: usize,
                       cuts: &mut usize|
         -> io::Result<()> {
            let waits = match gate.as_ref() {
                Some(gate) => card.map.gate(gate)?.to_vec(),
                None => Vec::new(),
            };
            // a member's cut crosses to every remote rank, held to its dispatches (ABI 25)
            if let Some(remote) = card.remote.as_mut() {
                remote.check(plan)?;
                remote.cut(exchange)?;
            }
            card.runner.enqueue_linked(
                plan,
                block,
                &waits,
                &[card.map.out_signals[exchange]],
                false,
            )?;
            block += plan.len();
            plan.clear();
            gate = Some(Gate::Exchange(exchange));
            *cuts += 1;
            Ok(())
        };
        for round in 0..rounds {
            let parity = slot_parity(cuts);
            match two.as_ref() {
                None => {
                    let ranges: Vec<(u64, u64, usize)> = group
                        .peers()
                        .map(|peer| {
                            (
                                self.map.slot_on[peer][parity],
                                self.partial,
                                elements * F32_BYTES as usize,
                            )
                        })
                        .collect();
                    for (destination, source, bytes) in &ranges {
                        plan.push(copy_exact(*destination, *source, *bytes));
                    }
                    if let Some(remote) = self.remote.as_mut() {
                        remote.wrote_ranges(&ranges)?;
                    }
                    cut(self, &mut plan, round, &mut cuts)?;
                    let leaves: Vec<u64> = (0..group.ranks())
                        .map(|rank| {
                            if rank == group.rank() {
                                self.partial
                            } else {
                                self.map.slot_from[rank][parity]
                            }
                        })
                        .collect();
                    let (inner, (left, right)) =
                        tree_addresses(self.adds, &leaves, self.tree, self.stride)
                            .ok_or_else(|| refused("a rank tree of no adds"))?;
                    for (output, a, b) in inner {
                        plan.push(add(output, a, b, elements));
                    }
                    plan.push(add(self.partial, left, right, elements));
                }
                Some(two) => {
                    let scatter = two.scatter_ranges(self.map, parity, self.partial);
                    plan.extend(copy_list(&scatter));
                    if let Some(remote) = self.remote.as_mut() {
                        remote.wrote_ranges(&scatter)?;
                    }
                    cut(self, &mut plan, round, &mut cuts)?;
                    let mine = two.mine();
                    let offset = mine.start as u64 * F32_BYTES;
                    let leaves = two.leaves(self.map, parity, self.partial);
                    let (inner, (left, right)) =
                        tree_addresses(self.adds, &leaves, self.tree + offset, self.stride)
                            .ok_or_else(|| refused("a rank tree of no adds"))?;
                    for (output, a, b) in inner {
                        plan.push(add(output, a, b, mine.len()));
                    }
                    plan.push(add(self.partial + offset, left, right, mine.len()));
                    let gathered = slot_parity(cuts);
                    let gathering = two.gather_ranges(self.map, gathered, self.partial);
                    plan.extend(copy_list(&gathering));
                    if let Some(remote) = self.remote.as_mut() {
                        remote.wrote_ranges(&gathering)?;
                    }
                    let first = self.gathers.unwrap_or(0);
                    cut(self, &mut plan, first + round, &mut cuts)?;
                    plan.extend(two.gathered(self.map, gathered, self.partial));
                }
            }
        }
        let waits = match gate.as_ref() {
            Some(gate) => self.map.gate(gate)?.to_vec(),
            None => Vec::new(),
        };
        // a last segment has no handoff: nothing in it may write a remote peer's outbox
        if let Some(remote) = self.remote.as_ref() {
            remote.check(&plan)?;
        }
        let submitted = self
            .runner
            .enqueue_linked(&plan, block, &waits, &[], true)?;
        self.runner.wait_enqueued(submitted, PROBE_TIMEOUT)?;
        let elapsed = started.elapsed();
        self.meeting.wait()?;
        Ok(Some(elapsed))
    }

    /// **A timed ping-pong between ranks `a` and `b`** (the startup link measurement): `a` sends
    /// `bytes` into `b`'s slot behind a handoff signal, `b`'s queue waits on it and sends `bytes`
    /// back, `trips` times, every segment published before a host gate on `a`'s card opens. Every
    /// card of the group calls it alike (the others only meet); `a` answers the time from the
    /// gate's opening to its last arrival, everyone else `None`.
    ///
    /// # Errors
    ///
    /// Ranks that are not two of the group, a size past the slots, too many trips for the bank, a
    /// broken meeting, or the device's own failure.
    pub(crate) fn time_round_trips(
        &mut self,
        (a, b): (usize, usize),
        bytes: usize,
        trips: usize,
    ) -> io::Result<Option<Duration>> {
        let group = self.map.group();
        if a == b || a.max(b) >= group.ranks() {
            return Err(refused(format!(
                "a ping-pong between ranks {a} and {b} of a group of {}",
                group.ranks()
            )));
        }
        if bytes as u64 > self.slot_bytes || trips == 0 || 2 * trips > self.exchanges {
            return Err(refused(format!(
                "a ping-pong of {trips} trips of {bytes} bytes over slots of {} bytes and {} \
                 signals",
                self.slot_bytes, self.exchanges
            )));
        }
        // **A ping-pong is one process's** (ADR-0049 slice S24-13b): its copies record nothing for
        // a remote peer, so a pair with a rank in another plugin instance is timed over the
        // member's link instead (`MemberLink::ping`), and a member meets its own cards alone here
        if let Some(remote) = self.remote.as_ref()
            && (remote.is_remote(a) || remote.is_remote(b))
        {
            return Err(refused(format!(
                "a ping-pong between ranks {a} and {b} on the device, and one of them runs in \
                 another plugin instance: the member's link times that pair"
            )));
        }
        let rank = group.rank();
        self.arm(0..2 * trips)?;
        self.meeting.wait()?;
        let mut submitted = None;
        let mut host_gate = None;
        if rank == a {
            // held by a guard from here on: every exit opens it (S24-9 review L1)
            let gate = host_gate.insert(HostGate::closed(self.runner.context())?);
            let gate_at = gate.va();
            for trip in 0..trips {
                let waits = if trip == 0 {
                    vec![gate_at]
                } else {
                    vec![self.signal_of(b, 2 * trip - 1)]
                };
                let plan = [copy_exact(self.map.slot_on[b][0], self.partial, bytes)];
                self.runner.enqueue_linked(
                    &plan,
                    trip,
                    &waits,
                    &[self.map.out_signals[2 * trip]],
                    false,
                )?;
            }
            // the last arrival: a sixteen-byte copy of this card's own partial onto itself
            let last = [copy_exact(self.partial, self.partial, 16)];
            submitted = Some(self.runner.enqueue_linked(
                &last,
                trips,
                &[self.signal_of(b, 2 * trips - 1)],
                &[],
                true,
            )?);
        } else if rank == b {
            for trip in 0..trips {
                let plan = [copy_exact(self.map.slot_on[a][0], self.partial, bytes)];
                submitted = Some(self.runner.enqueue_linked(
                    &plan,
                    trip,
                    &[self.signal_of(a, 2 * trip)],
                    &[self.map.out_signals[2 * trip + 1]],
                    trip + 1 == trips,
                )?);
            }
        }
        self.meeting.wait()?;
        let started = Instant::now();
        if let Some(gate) = host_gate.as_mut() {
            gate.open()?;
        }
        if let Some(submitted) = submitted {
            self.runner.wait_enqueued(submitted, PROBE_TIMEOUT)?;
        }
        if let Some(gate) = host_gate.as_mut() {
            gate.settled = true;
        }
        let elapsed = started.elapsed();
        self.meeting.wait()?;
        Ok((rank == a).then_some(elapsed))
    }
}

/// Holds the answers of a group to one a rank, in rank order, each addressing every sender.
fn admit_answers(ranks: usize, peers: &[TensorPeer]) -> io::Result<()> {
    if peers.len() != ranks {
        return Err(refused(format!(
            "a group of {ranks} cards connected with {} answers",
            peers.len()
        )));
    }
    for (rank, peer) in peers.iter().enumerate() {
        if peer.rank != rank || peer.received.len() != ranks || peer.roads.len() != ranks {
            return Err(refused(format!(
                "the answer at rank {rank} names rank {} and {} senders",
                peer.rank,
                peer.received.len()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_tensor_parallel::partition::{BARRIER_AND_DEPENDENCIES, gate_packets};

    /// Every card's answer of a group of `ranks`, with slot and signal addresses that name their
    /// card and sender, so a wrong lookup lands on a visibly wrong address.
    fn answers(ranks: usize) -> Vec<TensorPeer> {
        (0..ranks)
            .map(|rank| TensorPeer {
                rank,
                signals: 0x1000_0000 * (rank as u64 + 1),
                received: (0..ranks)
                    .map(|sender| {
                        if sender == rank {
                            [0, 0]
                        } else {
                            let base =
                                0x100_0000_0000 * (rank as u64 + 1) + 0x10_0000 * sender as u64;
                            [base, base + 0x8000]
                        }
                    })
                    .collect(),
                roads: vec![SlotRoad::Peer; ranks],
                logits: 0,
                flags: 0,
            })
            .collect()
    }

    /// **Every card writes each peer's slot for its own rank, and reads its own slots by sender**,
    /// for every group of two to eight cards: no two senders share a slot on any card, and the
    /// slot a card writes on a peer is the one that peer reads as that card's.
    ///
    /// **Mutation caught:** `slot_on` taken from the peer's slots for the peer's own rank (every
    /// sender would write the zero address), or from this card's slots.
    #[test]
    fn every_card_writes_each_peers_slot_for_its_own_rank() {
        for ranks in 2..=MAX_GROUP_CARDS {
            let peers = answers(ranks);
            let maps: Vec<ExchangeMap> = (0..ranks)
                .map(|rank| {
                    ExchangeMap::of(TensorRank::new(rank, ranks).unwrap(), &peers, 4).unwrap()
                })
                .collect();
            for (sender, map) in maps.iter().enumerate() {
                for (receiver, other) in maps.iter().enumerate() {
                    if sender == receiver {
                        assert_eq!(map.slot_on[receiver], [0, 0]);
                        continue;
                    }
                    assert_eq!(map.slot_on[receiver], other.slot_from[sender]);
                    assert_ne!(map.slot_on[receiver][0], 0);
                }
                let mut written: Vec<u64> = map.slot_from.iter().flatten().copied().collect();
                written.retain(|address| *address != 0);
                let count = written.len();
                written.sort_unstable();
                written.dedup();
                assert_eq!(
                    written.len(),
                    count,
                    "{ranks} cards: a slot shared by two senders"
                );
                assert_eq!(count, 2 * (ranks - 1));
            }
        }
    }

    /// **A gate waits on every peer's signal of its exchange and on nothing of its own**, and the
    /// barrier-AND packets it takes are the partition core's fan-in: one up to six cards, two at
    /// seven and eight. For a pair it is the one signal the pair's gate always waited on.
    ///
    /// **Mutation caught:** the gate's window taken at `e·N` (every exchange after the first reads
    /// the next one's signals), or the own signal included.
    #[test]
    fn a_gate_waits_on_every_peers_signal_of_its_exchange() {
        for ranks in 2..=MAX_GROUP_CARDS {
            let peers = answers(ranks);
            for rank in 0..ranks {
                let map =
                    ExchangeMap::of(TensorRank::new(rank, ranks).unwrap(), &peers, 5).unwrap();
                for exchange in 0..5 {
                    let on = Gate::Exchange(exchange);
                    let gate = map.gate(&on).unwrap();
                    let expected: Vec<u64> = (0..ranks)
                        .filter(|peer| *peer != rank)
                        .map(|peer| peers[peer].signals + (exchange * SIGNAL_STRIDE) as u64)
                        .collect();
                    assert_eq!(gate, expected.as_slice());
                    assert_eq!(
                        gate.chunks(BARRIER_AND_DEPENDENCIES).count(),
                        gate_packets(ranks - 1)
                    );
                    assert_eq!(
                        map.out_signals[exchange],
                        peers[rank].signals + (exchange * 64) as u64
                    );
                }
                assert_eq!(map.gate(&Gate::Signal(0x40)).unwrap(), &[0x40]);
                assert!(map.gate(&Gate::Exchange(5)).is_err(), "past the map");
            }
        }
        let peers = answers(2);
        let first = ExchangeMap::of(TensorRank::new(0, 2).unwrap(), &peers, 3).unwrap();
        assert_eq!(
            first.gate(&Gate::Exchange(2)).unwrap(),
            &[peers[1].signals + 128]
        );
        assert_eq!(first.pair_from(3), peers[0].received[1][1]);
        assert_eq!(first.pair_on(2), peers[1].received[0][0]);
        assert_eq!(gate_packets(5), 1);
        assert_eq!(gate_packets(7), 2);
    }

    /// Answers that are not one a rank in rank order, or do not address every sender, are refused.
    #[test]
    fn answers_that_are_not_the_groups_are_refused() {
        let group = TensorRank::new(0, 3).unwrap();
        let mut peers = answers(3);
        assert!(ExchangeMap::of(group, &peers[..2], 1).is_err());
        peers.swap(1, 2);
        assert!(ExchangeMap::of(group, &peers, 1).is_err());
        let mut peers = answers(3);
        peers[2].received.pop();
        assert!(ExchangeMap::of(group, &peers, 1).is_err());
        assert!(TensorRank::new(0, 1).is_err());
        assert!(TensorRank::new(0, MAX_GROUP_CARDS + 1).is_err());
        assert!(TensorRank::new(3, 3).is_err());
        assert_eq!(TensorRank::new(1, 2).unwrap().pair_peer(), Some(0));
        assert_eq!(TensorRank::new(1, 3).unwrap().pair_peer(), None);
        assert_eq!(
            TensorRank::new(2, 4).unwrap().peers().collect::<Vec<_>>(),
            [0, 1, 3]
        );
    }

    /// **Mixed GPU targets are refused, one target is admitted** (ruling O5).
    #[test]
    fn mixed_targets_are_refused() {
        assert!(admit_targets(&[0x1201, 0x1201, 0x1201]).is_ok());
        let refusal = admit_targets(&[0x1201, 0x1201, 0x1100])
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("0x1201") && refusal.contains("0x1100"));
    }

    /// **A pair runs through the host when either direction does; a group of host pairs alone is
    /// refused, one peer pair is enough.**
    #[test]
    fn a_group_of_host_pairs_alone_is_refused() {
        let mut peers = answers(3);
        assert_eq!(link_labels(&peers), ["0-1:peer", "0-2:peer", "1-2:peer"]);
        peers[2].roads[0] = SlotRoad::Host;
        assert_eq!(link_labels(&peers), ["0-1:peer", "0-2:host", "1-2:peer"]);
        assert!(admit_links(&peers, false).is_ok());
        peers[0].roads[1] = SlotRoad::Host;
        peers[1].roads[2] = SlotRoad::Host;
        assert!(admit_links(&peers, false).is_err());
        assert!(
            admit_links(&peers, true).is_ok(),
            "host roads forced to find bugs are admitted"
        );
        let mut pair = answers(2);
        pair[1].roads[0] = SlotRoad::Host;
        assert!(
            admit_links(&pair, false).is_err(),
            "a pair through the host is refused"
        );
        // two ranks on one card are a local pair, and a local group is no host group
        let mut local = answers(2);
        local[0].roads[1] = SlotRoad::Local;
        local[1].roads[0] = SlotRoad::Local;
        assert_eq!(link_labels(&local), ["0-1:local"]);
        assert!(admit_links(&local, false).is_ok());
        // host beats local beats peer, whichever direction says it
        let mut mixed = answers(3);
        mixed[0].roads[1] = SlotRoad::Local;
        mixed[2].roads[1] = SlotRoad::Host;
        mixed[1].roads[2] = SlotRoad::Local;
        assert_eq!(link_labels(&mixed), ["0-1:local", "0-2:peer", "1-2:host"]);
    }

    /// **The switches of emulation read what they say and refuse anything else** (S24-E).
    ///
    /// **Mutation caught:** a host link stored as written (`1-0` would not force `0-1`), a rank
    /// count outside the group bounds accepted, or a malformed link ignored rather than refused.
    #[test]
    fn the_emulation_switches_read_ranks_and_host_links() {
        assert_eq!(Emulation::parse(None, None).unwrap(), Emulation::default());
        assert!(!Emulation::parse(Some(""), Some(" ")).unwrap().active());
        let emulation = Emulation::parse(Some("2"), Some("1-0, 2-3,0-1")).unwrap();
        assert_eq!(emulation.ranks, Some(2));
        assert_eq!(emulation.host_links, [(0, 1), (2, 3)]);
        assert!(emulation.active());
        assert!(emulation.forces_host(0, 1) && emulation.forces_host(1, 0));
        assert!(emulation.forces_host(3, 2) && !emulation.forces_host(0, 2));
        // ABI 24: groups of nine to thirty-two ranks are emulated too
        assert_eq!(
            Emulation::parse(Some("32"), Some("0-31")).unwrap().ranks,
            Some(32)
        );
        for bad in ["1", "33", "two", "-3"] {
            assert!(Emulation::parse(Some(bad), None).is_err(), "{bad}");
        }
        for bad in ["0-0", "0", "0-32", "a-b", "0-1-2"] {
            assert!(Emulation::parse(None, Some(bad)).is_err(), "{bad}");
        }
        let links = Emulation::parse(None, Some("0-1")).unwrap();
        assert!(links.active() && links.ranks.is_none());
        // a link past the group forces nothing in it (review L5)
        let elsewhere = Emulation::parse(None, Some("5-6")).unwrap();
        assert!(!elsewhere.forces_any_in(2) && !elsewhere.applies_to(2));
        assert!(elsewhere.forces_any_in(7) && elsewhere.applies_to(7));
        assert!(links.forces_any_in(2) && links.applies_to(2));
        assert!(
            emulation.applies_to(2),
            "emulated ranks apply to their group"
        );
    }

    /// **A fault is `rank:frame` and nothing else.**
    #[test]
    fn a_fault_names_a_rank_and_a_step() {
        assert_eq!(parse_fault("1:20"), Some((1, 20)));
        assert_eq!(parse_fault(" 0 : 3 "), Some((0, 3)));
        for bad in ["1", "a:2", "1:-2", "", ":"] {
            assert_eq!(parse_fault(bad), None, "{bad}");
        }
    }

    /// **A receiver asks for host slots where a pair is forced, local slots where both ranks run on
    /// one card, and the peer mapping otherwise.**
    ///
    /// **Mutation caught:** the same-card test taken before the forced link (a forced pair on one
    /// card would never run the host road), or a same-card sender asked for a peer mapping.
    #[test]
    fn a_receiver_asks_for_the_road_its_sender_runs_on() {
        let none = Emulation::default();
        assert_eq!(asked_road(0, 1, false, &none), SlotRoad::Peer);
        assert_eq!(asked_road(0, 1, true, &none), SlotRoad::Local);
        let forced = Emulation::parse(None, Some("0-1")).unwrap();
        assert_eq!(asked_road(1, 0, true, &forced), SlotRoad::Host);
        assert_eq!(asked_road(0, 1, false, &forced), SlotRoad::Host);
        assert_eq!(asked_road(0, 2, true, &forced), SlotRoad::Local);
    }

    /// The remote half of a meeting, for a test: how many remote ranks, and every announcement.
    struct Remote {
        parties: usize,
        announced: Mutex<Vec<(u64, u64)>>,
    }

    impl crate::kernels::remote::RemoteMeeting for Remote {
        fn remote_parties(&self) -> usize {
            self.parties
        }

        fn announce(&self, generation: u64, word: u64) {
            self.announced.lock().unwrap().push((generation, word));
        }
    }

    /// **A meeting of a group across plugin instances** (ABI 25) completes only once every remote
    /// rank has arrived at the same generation with the same pass word: this member's last card
    /// announces it once, a remote rank a generation ahead is kept for the next meeting, a word that
    /// is not this member's breaks it as diverged, and a remote arrival two generations off breaks
    /// it too.
    ///
    /// **Mutation caught:** a meeting completing on the local cards alone, an announcement a card,
    /// an early arrival dropped, or a diverged word met.
    #[test]
    fn a_meeting_across_plugin_instances_waits_for_its_remote_ranks() {
        let remote = Arc::new(Remote {
            parties: 1,
            announced: Mutex::new(Vec::new()),
        });
        let meeting = TensorMeeting::composed(1, Duration::from_millis(300), Some(remote.clone()));
        assert_eq!(meeting.parties(), 2);
        // alone, the local card waits out the timeout: the remote rank never came
        let lonely = TensorMeeting::composed(
            1,
            Duration::from_millis(100),
            Some(Arc::new(Remote {
                parties: 1,
                announced: Mutex::new(Vec::new()),
            })),
        );
        assert!(lonely.wait_word(7).is_err());
        // the remote rank arrives first, and once more a generation ahead
        meeting.remote_arrived(1, 0, 7);
        meeting.remote_arrived(1, 1, 0);
        meeting.wait_word(7).expect("generation 0 met");
        meeting
            .wait_word(0)
            .expect("generation 1 met with the early arrival");
        assert_eq!(*remote.announced.lock().unwrap(), [(0, 7), (1, 0)]);
        // another pass word at generation 2: the members diverged
        meeting.remote_arrived(1, 2, 9);
        let diverged = meeting.wait_word(7).expect_err("diverged");
        assert!(diverged.to_string().contains("diverged"), "{diverged}");
        // and a remote arrival two generations off breaks a fresh meeting
        let fresh = TensorMeeting::composed(1, Duration::from_millis(300), Some(remote));
        fresh.remote_arrived(1, 5, 0);
        assert!(fresh.wait_word(0).is_err());
    }

    /// **A remote rank's arrival counts once however many of this member's ranks it reached**
    /// (ADR-0049 slice S24-13b): a remote rank announces its meeting to every rank of a member, so
    /// a member of two ranks reads two copies of it; the meeting of two remote ranks waits for the
    /// second rank rather than counting the first twice, and a copy with another word diverges.
    ///
    /// **Mutation caught:** arrivals counted by frame, not by rank (the S24-13b first run's
    /// `rank 3 met at generation 1 and this member is at 2`).
    #[test]
    fn a_remote_rank_arrives_once_whatever_it_reached() {
        let remote = Arc::new(Remote {
            parties: 2,
            announced: Mutex::new(Vec::new()),
        });
        let meeting = TensorMeeting::composed(1, Duration::from_millis(200), Some(remote.clone()));
        // rank 2's two copies (one to each of a member's ranks): not yet rank 3's
        meeting.remote_arrived(2, 0, 5);
        meeting.remote_arrived(2, 0, 5);
        let alone = meeting.wait_word(5).expect_err("rank 3 never came");
        assert!(!alone.to_string().contains("diverged"), "{alone}");
        let meeting = TensorMeeting::composed(1, Duration::from_millis(500), Some(remote));
        meeting.remote_arrived(2, 0, 5);
        meeting.remote_arrived(2, 0, 5);
        meeting.remote_arrived(3, 0, 5);
        meeting.wait_word(5).expect("met once both ranks came");
        // a copy of an arrival with another word: diverged, by name
        meeting.remote_arrived(2, 1, 5);
        meeting.remote_arrived(2, 1, 6);
        let diverged = meeting.wait_word(5).expect_err("diverged");
        assert!(diverged.to_string().contains("diverged"), "{diverged}");
    }

    /// **Two members meeting with passes of one width but of different words are refused by name**
    /// (ADR-0049 slice S24-13b review H1): a leader whose word failed before its meeting runs its
    /// next word of the same width while a follower still waits at the meeting with the first; the
    /// stamp each word puts in the pass word tells them apart, so the meeting diverges instead of
    /// summing one word's partials with another's. The same word meets.
    ///
    /// **Mutation caught:** the stamp left out of the pass word (the width alone met).
    #[test]
    fn passes_of_one_width_but_two_words_do_not_meet() {
        let remote = || {
            Arc::new(Remote {
                parties: 1,
                announced: Mutex::new(Vec::new()),
            })
        };
        let ours = remote();
        let meeting = TensorMeeting::composed(1, Duration::from_millis(300), Some(ours.clone()));
        let (seat0, seat1) = (word_stamp([0, 300, 9]), word_stamp([1, 300, 9]));
        assert_ne!(seat0 & PASS_STAMP_BITS, seat1 & PASS_STAMP_BITS);
        // the remote rank (the follower) meets with the orphaned word's pass
        meeting.stamp_word(seat0);
        let theirs = meeting.stamped(pass_word(1));
        // this member (the leader) has gone on to another word of the same width
        meeting.stamp_word(seat1);
        meeting.remote_arrived(1, 0, theirs);
        let refused = meeting.wait_word(pass_word(1)).expect_err("two words");
        assert!(refused.to_string().contains("diverged"), "{refused}");
        // the same word, stamped alike on both, meets
        let fresh = TensorMeeting::composed(1, Duration::from_millis(300), Some(remote()));
        fresh.stamp_word(seat1);
        fresh.remote_arrived(1, 0, fresh.stamped(pass_word(1)));
        fresh.wait_word(pass_word(1)).expect("one word");
        assert_eq!(fresh.stamped(0), 0, "no pass, no stamp");
    }

    /// **A buffer every peer reads is mapped into each other card once**, in the order of its first
    /// rank, and never into its own card: four ranks over two cards map once; eight ranks on one
    /// card map nothing.
    ///
    /// **Mutation caught:** one mapping a peer rank (a card mapped twice), or the own card mapped.
    #[test]
    fn a_shared_buffer_is_mapped_into_each_other_card_once() {
        let rank = |rank, ranks| TensorRank::new(rank, ranks).unwrap();
        let ids = |ids: &[u32]| ids.iter().copied().map(Some).collect::<Vec<_>>();
        assert_eq!(
            first_ranks_of_other_cards(7, rank(0, 4), &ids(&[7, 7, 9, 9])),
            [2]
        );
        assert_eq!(
            first_ranks_of_other_cards(9, rank(3, 4), &ids(&[7, 7, 9, 9])),
            [0]
        );
        assert!(first_ranks_of_other_cards(7, rank(5, 8), &ids(&[7; 8])).is_empty());
        assert_eq!(
            first_ranks_of_other_cards(7, rank(0, 2), &ids(&[7, 9])),
            [1]
        );
        assert_eq!(
            first_ranks_of_other_cards(5, rank(1, 6), &ids(&[3, 5, 3, 8, 5, 8])),
            [0, 3]
        );
        // a rank another plugin instance runs has no card here, and nothing is mapped into it
        assert_eq!(
            first_ranks_of_other_cards(7, rank(0, 3), &[Some(7), None, Some(9)]),
            [2]
        );
        assert!(first_ranks_of_other_cards(7, rank(0, 2), &[Some(7), None]).is_empty());
    }

    /// **A meeting of `N` cards lets all through together, generation after generation, and gives
    /// up for every card when one never comes or breaks it** — on threads, for groups of two to
    /// eight.
    ///
    /// **Mutation caught:** the last arrival not counted (`waiting == parties - 1` releasing one
    /// card early), or a broken meeting answering a later wait.
    /// **A ping-pong's host gate opens on every exit** (ADR-0049 S24-9 review L1): a queue parked
    /// behind the gate finishes once the gate is dropped unopened — what an error after the
    /// publication drops it as — and the gate's buffer is kept, not freed under that queue.
    ///
    /// **Mutation caught:** a guard that does not lower the gate on drop (the queue waits out the
    /// timeout and the test fails).
    #[test]
    #[ignore = "needs a card: run by hand under the second card's lock"]
    fn a_dropped_host_gate_releases_its_queue() -> io::Result<()> {
        let card = NativeContext::open(crate::discovery::Device::Second)?;
        let mut runner = crate::kernels::qwen::DispatchRunner::open_unprobed_on(card.clone())?;
        let mut target = MemoryBuffer::allocate(&card, 64, MemoryKind::DeviceData)?;
        target.zero()?;
        let mut gate = HostGate::closed(&card)?;
        assert!(!gate.is_open()?);
        let plan = [copy_exact(target.va(), target.va(), 16)];
        let submitted = runner.enqueue_linked(&plan, 0, &[gate.va()], &[], true)?;
        std::thread::sleep(Duration::from_millis(50));
        assert!(!gate.is_open()?, "nothing but the guard opens the gate");
        drop(gate);
        runner.wait_enqueued(submitted, Duration::from_secs(5))?;
        Ok(())
    }

    #[test]
    fn a_meeting_of_n_cards_meets_and_gives_up() {
        for parties in 2..=MAX_GROUP_CARDS {
            let meeting = TensorMeeting::new(parties);
            let passed = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..parties {
                    scope.spawn(|| {
                        for _ in 0..20 {
                            meeting.wait().expect("every card meets");
                            passed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        }
                    });
                }
            });
            assert_eq!(passed.into_inner(), parties * 20);
            assert_eq!(meeting.parties(), parties);
            // one card short: every waiter gives up, and the meeting stays broken
            let meeting = TensorMeeting::with_timeout(parties, Duration::from_millis(50));
            let outcomes: Vec<io::Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..parties - 1)
                    .map(|_| scope.spawn(|| meeting.wait()))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().unwrap())
                    .collect()
            });
            assert!(outcomes.iter().all(Result::is_err));
            assert!(meeting.wait().is_err());
            // a card that breaks the meeting releases the others at once
            let meeting = TensorMeeting::new(parties);
            let began = Instant::now();
            let outcomes: Vec<io::Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..parties - 1)
                    .map(|_| scope.spawn(|| meeting.wait()))
                    .collect();
                std::thread::sleep(Duration::from_millis(20));
                meeting.break_up();
                handles
                    .into_iter()
                    .map(|handle| handle.join().unwrap())
                    .collect()
            });
            assert!(outcomes.iter().all(Result::is_err));
            assert!(began.elapsed() < Duration::from_secs(10));
        }
    }
}
