// =============================================================================
// File: staged_legs.rs
// Description: A spill or a fill whose two ends no one queue reaches (a one-memory device whose card blocks the host cannot address, with a disk tier as its store): the job cut into pairs of legs through the device's spill sets, card <-> set on the card's queue and set <-> tier on the tier's, and what moves the pairs on.
// Example: let legs = Legs::cut(&moves, true, &staging, &arenas, &resolve, most, first_id)?; legs.advance(&mut queue, &mut pool.spill_sets);
// =============================================================================

//! **A move in two legs** (ADR-0069's amendment of 2026-11-23, the one-depth tier of a device whose
//! card memory the host cannot address: NVIDIA's GB10). A spill job's copies go from a card block
//! to a store slot ([`crate::expand_moves`]), and one queue runs them: the card's, where the store
//! is host memory the card maps, or the host's hands, where the card is host memory. Where the
//! store is the disk tier and the card's blocks are the card's alone, neither queue reaches both
//! ends, so each move crosses staging memory both queues address, a *spill set*:
//!
//! - a spill: card -> set on the card's queue ([`JobWay::Card`], out), then set -> tier on the
//!   tier's queue ([`JobWay::Tier`]);
//! - a fill: tier -> set on the tier's queue, then set -> card on the card's queue (in).
//!
//! **What is shared**: the cut of a job's moves into pairs of legs (`Legs::cut`: a pair is as
//! many blocks of as many *loads*, two arenas a set holds side by side, as a set's two sides
//! hold, so a device buys fewer legs a job with larger sets), the order (`Legs::advance`: a
//! pair's second leg is enqueued once its first landed; a pair holds its set from its first leg's
//! enqueue to its second's landing, and the pool hands the sets out, so no two pairs of any jobs
//! share one), and the job's state for the pool's roads (pending while a leg is in flight or a
//! pair waits, done after its last leg, failed once a leg failed and nothing of it is in flight).
//! **What a device supplies**: the sets, where each lies and the bytes a side holds, and
//! which two arenas make a load ([`TierStaging`], from `SpillQueue::tier_staging`); its queues
//! resolve a set's place, and the tier's takes a copy between a set and a tier id.
//!
//! **Why sets of the road's own.** A pass that reads the tier holds both of its staging sets on
//! every load, so a spill for a step's room that borrowed them would move one load between two
//! passes. The spill sets are allocated, pinned and priced at start beside them.
//!
//! **A pair moves on where the pool polls its jobs**: at a word's settle, and continuously under
//! a wait for room (`SeatPool::land_spill_jobs`). A spill ahead of need therefore lands one leg a
//! set a word; how many words a job takes is the device's choice of the sets' size.
//!
//! **Nothing to undo.** A spill's first leg reads card blocks the rows still name and its second
//! writes store slots no row names before the commit; a fill's legs read store slots the rows
//! still name and write card blocks reserved for it. A job that fails is cancelled as any spill
//! job is, once no leg of it is in flight.

use crate::device::Resolve;
use crate::expand::{UnresolvedRun, move_runs};
use crate::jobs::{JobState, JobWay};
use crate::place::{ArenaId, CopyOp, DeviceAddr, Loc};
use crate::refusal::PoolRefusal;
use crate::spill_roads::SpillQueue;
use crate::transfer::CopyDirection;
use std::collections::VecDeque;

/// **The spill road's sets**: two, so one drains to the tier while the other fills from the card
/// (a fill: the mirror).
pub const SPILL_SETS: usize = 2;

/// **The staging a device's two-leg moves cross** (`SpillQueue::tier_staging`): each set's first
/// byte of its two sides as places both of the device's queues resolve (a side one piece of
/// `side_bytes` there), and the device's loads, each the two arenas a set holds side by side (a
/// layer's keys and values). Every arena whose blocks hold bytes is in exactly one load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierStaging {
    pub sets: [[Loc; 2]; SPILL_SETS],
    pub side_bytes: u64,
    pub loads: Vec<[ArenaId; 2]>,
}

/// **Why a job could not be cut into legs**: nothing of it is enqueued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutRefused {
    /// A run one side of which the device does not resolve, or whose sides hold different bytes
    /// (as the one expansion refuses it).
    Unresolved(UnresolvedRun),
    /// An arena whose blocks hold bytes and that no load names: its bytes would be left behind.
    NoLoad(UnresolvedRun),
    /// An arena the loads name twice: its bytes would be moved twice.
    NamedTwice(ArenaId),
    /// One block of an arena past a side of a set.
    PastTheSet {
        arena: ArenaId,
        block_bytes: u64,
        side_bytes: u64,
    },
}

impl std::fmt::Display for CutRefused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unresolved(run) => write!(formatter, "{run}"),
            Self::NoLoad(run) => write!(
                formatter,
                "arena {} holds blocks and is in no load of the device's spill sets ({run})",
                run.arena.0
            ),
            Self::NamedTwice(arena) => write!(
                formatter,
                "arena {} is in two places of the loads of the device's spill sets",
                arena.0
            ),
            Self::PastTheSet {
                arena,
                block_bytes,
                side_bytes,
            } => write!(
                formatter,
                "a block of arena {} is {block_bytes} bytes and a side of a spill set holds \
                 {side_bytes}",
                arena.0
            ),
        }
    }
}

/// One side of a leg's copy that lies in a set: the side, and the bytes into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InSet {
    side: usize,
    at: u64,
}

/// **A copy of a leg before its set is known**: the block side as the device resolves it, and
/// where in a set the bytes lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LegCopy {
    block: Loc,
    set: InSet,
    bytes: u64,
}

/// One leg: the queue it is of, its copies and the device ranges of its block side.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Leg {
    copies: Vec<LegCopy>,
    touches: Vec<(DeviceAddr, DeviceAddr)>,
}

/// A pair in flight: the set it holds, its leg's engine job, and the second leg while the first
/// runs.
#[derive(Debug)]
struct Running {
    set: usize,
    id: u64,
    second: Option<Leg>,
}

/// **A job's pairs of legs and where they stand** (the module's doc).
#[derive(Debug)]
pub(crate) struct Legs {
    /// Whether the moves go to the tier (a spill) or come from it (a fill).
    to_tier: bool,
    sets: [[Loc; 2]; SPILL_SETS],
    /// The pairs not started, in order: `[first leg, second leg]`.
    pairs: VecDeque<[Leg; 2]>,
    running: Vec<Running>,
    /// The id the next leg's engine job takes, of the ids the pool reserved for this job.
    next_id: u64,
    failed: bool,
}

impl Legs {
    /// **The pairs of `moves`** (`(from, to)` block ids, a spill's card -> store with `to_tier`, a
    /// fill's store -> card without) over `staging`: load by load and run by run, as many blocks
    /// of as many loads a pair as both sides of a set hold (a load's two arenas go to the two
    /// sides, each laid after what the pair already holds there), each run's block side cut where
    /// the device's pieces end and at that leg's queue's most bytes (`most`: the card's, the
    /// tier's). Nothing is enqueued.
    ///
    /// # Errors
    /// [`CutRefused`]: an arena the loads name twice, an arena holding bytes in no load, a run
    /// whose ends differ or whose blocks do not hold the same bytes each, a block past a side.
    pub(crate) fn cut<R: Resolve + ?Sized>(
        moves: &[(u32, u32)],
        to_tier: bool,
        staging: &TierStaging,
        arenas: &[ArenaId],
        resolve: &R,
        (card_most, tier_most): (u64, u64),
    ) -> Result<Self, CutRefused> {
        // the first leg of a spill and the second of a fill are the card's
        let most = if to_tier {
            [card_most.max(1), tier_most.max(1)]
        } else {
            [tier_most.max(1), card_most.max(1)]
        };
        let runs = move_runs(moves);
        let held = |pieces: &[(DeviceAddr, u64)]| {
            pieces
                .iter()
                .fold(0_u64, |sum, (_, bytes)| sum.saturating_add(*bytes))
        };
        // an arena in two places of the loads would be moved twice
        let named: Vec<ArenaId> = staging.loads.iter().flatten().copied().collect();
        for (at, arena) in named.iter().enumerate() {
            if named.iter().skip(at + 1).any(|other| other == arena) {
                return Err(CutRefused::NamedTwice(*arena));
            }
        }
        // an arena that holds bytes and is in no load would be left behind
        for &arena in arenas {
            if staging.loads.iter().flatten().any(|named| *named == arena) {
                continue;
            }
            for &(from, to, count) in &runs {
                if !resolve.pieces(arena, from, count).is_empty()
                    || !resolve.pieces(arena, to, count).is_empty()
                {
                    return Err(CutRefused::NoLoad(UnresolvedRun {
                        arena,
                        from,
                        to,
                        count,
                    }));
                }
            }
        }
        let mut pairs = VecDeque::new();
        let mut pair = [Leg::default(), Leg::default()];
        let mut used = [0_u64; 2];
        for load in &staging.loads {
            for &(from, to, count) in &runs {
                // each side's bytes a block, from the run's two ends
                let mut block_bytes = [0_u64; 2];
                for (side, &arena) in load.iter().enumerate() {
                    let ends = [
                        held(&resolve.pieces(arena, from, count)),
                        held(&resolve.pieces(arena, to, count)),
                    ];
                    let each = ends[0] / u64::from(count.max(1));
                    if ends[0] != ends[1] || each * u64::from(count) != ends[0] {
                        return Err(CutRefused::Unresolved(UnresolvedRun {
                            arena,
                            from,
                            to,
                            count,
                        }));
                    }
                    if each > staging.side_bytes {
                        return Err(CutRefused::PastTheSet {
                            arena,
                            block_bytes: each,
                            side_bytes: staging.side_bytes,
                        });
                    }
                    if let Some(bytes) = block_bytes.get_mut(side) {
                        *bytes = each;
                    }
                }
                let mut done = 0_u32;
                while done < count {
                    // the blocks both sides still hold
                    let fit = block_bytes
                        .iter()
                        .zip(used)
                        .filter(|(each, _)| **each > 0)
                        .map(|(each, used)| staging.side_bytes.saturating_sub(used) / each)
                        .min();
                    let Some(fit) = fit else {
                        // a load whose arenas hold no bytes
                        break;
                    };
                    if fit == 0 {
                        pairs.push_back(std::mem::take(&mut pair));
                        used = [0; 2];
                        continue;
                    }
                    let part = u32::try_from(fit).unwrap_or(u32::MAX).min(count - done);
                    for (side, &arena) in load.iter().enumerate() {
                        let at = used.get(side).copied().unwrap_or(0);
                        let ends = [
                            (resolve.pieces(arena, from + done, part), from + done),
                            (resolve.pieces(arena, to + done, part), to + done),
                        ];
                        // every block of the run holds the same bytes, at both ends
                        let whole = block_bytes
                            .get(side)
                            .map_or(0, |each| each.saturating_mul(u64::from(part)));
                        if ends.iter().any(|(pieces, _)| held(pieces) != whole) {
                            return Err(CutRefused::Unresolved(UnresolvedRun {
                                arena,
                                from: from + done,
                                to: to + done,
                                count: part,
                            }));
                        }
                        for ((leg, (pieces, block)), most) in pair.iter_mut().zip(ends).zip(most) {
                            let mut laid = 0_u64;
                            for (address, piece) in pieces {
                                leg.touches
                                    .push((address, DeviceAddr(address.0.saturating_add(piece))));
                                let mut left = piece;
                                while left > 0 {
                                    let bytes = left.min(most);
                                    leg.copies.push(LegCopy {
                                        block: Loc::Block {
                                            arena,
                                            block,
                                            offset: laid,
                                        },
                                        set: InSet {
                                            side,
                                            at: at.saturating_add(laid),
                                        },
                                        bytes,
                                    });
                                    laid += bytes;
                                    left -= bytes;
                                }
                            }
                        }
                        if let (Some(used), Some(each)) =
                            (used.get_mut(side), block_bytes.get(side))
                        {
                            *used = used.saturating_add(each.saturating_mul(u64::from(part)));
                        }
                    }
                    done += part;
                }
            }
        }
        if pair.iter().any(|leg| !leg.copies.is_empty()) {
            pairs.push_back(pair);
        }
        Ok(Self {
            to_tier,
            sets: staging.sets,
            pairs,
            running: Vec::new(),
            next_id: 0,
            failed: false,
        })
    }

    /// **The engine job ids this job's legs take**: two a pair.
    #[must_use]
    pub(crate) fn ids(&self) -> u64 {
        2 * self.pairs.len() as u64
    }

    /// Its legs numbered from `first` (ids the pool reserved, [`Self::ids`] of them).
    #[must_use]
    pub(crate) const fn numbered(mut self, first: u64) -> Self {
        self.next_id = first;
        self
    }

    /// The engine jobs of its legs in flight.
    pub(crate) fn in_flight(&self) -> impl Iterator<Item = u64> + '_ {
        self.running.iter().map(|pair| pair.id)
    }

    /// The queue a leg is of: the first of a spill and the second of a fill are the card's.
    const fn way(&self, second: bool) -> JobWay {
        match (self.to_tier, second) {
            (true, false) => JobWay::Card(Some(CopyDirection::Out)),
            (false, true) => JobWay::Card(Some(CopyDirection::In)),
            _ => JobWay::Tier,
        }
    }

    /// A leg's copies through `set`: the first leg of a pair writes the set, the second reads it.
    fn copies(&self, leg: &Leg, set: usize, second: bool) -> Option<Vec<CopyOp>> {
        let sides = self.sets.get(set)?;
        leg.copies
            .iter()
            .map(|copy| {
                let staged = sides.get(copy.set.side)?.past(copy.set.at)?;
                let (src, dst) = if second {
                    (staged, copy.block)
                } else {
                    (copy.block, staged)
                };
                Some(CopyOp {
                    dst,
                    src,
                    bytes: copy.bytes,
                })
            })
            .collect()
    }

    /// Enqueues `leg` through `set` under the next id.
    ///
    /// # Errors
    /// The queue's refusal, or a set that is no place (the pool manager's fault by name).
    fn enqueue<Q: SpillQueue>(
        &mut self,
        queue: &mut Q,
        leg: Leg,
        set: usize,
        second: bool,
    ) -> Result<u64, Q::Error> {
        let copies = self.copies(&leg, set, second).ok_or_else(|| {
            Q::pool_refusal(PoolRefusal::Fault {
                detail: format!("spill set {set} of a two-leg move is no place"),
            })
        })?;
        let id = self.next_id;
        self.next_id += 1;
        queue.enqueue_engine_job(id, self.way(second), copies, leg.touches)?;
        Ok(id)
    }

    /// **Starts the next pair through a free set**: its first leg enqueued, the set the pair's
    /// (`busy`, the pool's) until its second leg lands. `Ok(false)` with no pair left or no set
    /// free.
    ///
    /// # Errors
    /// The queue's refusal of the leg: nothing of the pair is in flight and no set is taken.
    pub(crate) fn start<Q: SpillQueue>(
        &mut self,
        queue: &mut Q,
        busy: &mut [bool; SPILL_SETS],
    ) -> Result<bool, Q::Error> {
        let Some(set) = busy.iter().position(|held| !held) else {
            return Ok(false);
        };
        let Some([first, second]) = self.pairs.pop_front() else {
            return Ok(false);
        };
        let id = self.enqueue(queue, first, set, false)?;
        if let Some(held) = busy.get_mut(set) {
            *held = true;
        }
        self.running.push(Running {
            set,
            id,
            second: Some(second),
        });
        Ok(true)
    }

    /// **Moves the pairs on without waiting** and answers the job's state (the queue's jobs moved
    /// on by the caller first, `SpillQueue::advance_jobs`, as every word does): each leg seen landed
    /// is retired and its pair's second leg enqueued through the same set (or the set given back,
    /// `busy` the pool's), then, while a set is free and no leg failed, the next pair's first leg
    /// is enqueued through it. A leg the queue failed, cancelled or refused fails the job: no
    /// further leg starts, and the job is [`JobState::Pending`] until none of it is in flight.
    /// A failed leg's set is given back at once: the table answers `Failed` only for a queue that
    /// is gone, with none of its copies in flight (`Jobs::fail_all`), so nothing writes the set
    /// behind the next pair.
    pub(crate) fn advance<Q: SpillQueue>(
        &mut self,
        queue: &mut Q,
        busy: &mut [bool; SPILL_SETS],
    ) -> JobState {
        let mut running = std::mem::take(&mut self.running);
        running.retain_mut(|pair| {
            match queue.engine_job(pair.id).map(|progress| progress.state) {
                Some(JobState::Pending) => return true,
                Some(JobState::Done) => {
                    let _ = queue.retire_engine_job(pair.id);
                    if let Some(second) = pair.second.take().filter(|_| !self.failed) {
                        if let Ok(id) = self.enqueue(queue, second, pair.set, true) {
                            pair.id = id;
                            return true;
                        }
                        self.failed = true;
                    }
                }
                _ => {
                    let _ = queue.retire_engine_job(pair.id);
                    self.failed = true;
                }
            }
            if let Some(held) = busy.get_mut(pair.set) {
                *held = false;
            }
            false
        });
        self.running = running;
        while !self.failed {
            match self.start(queue, busy) {
                Ok(true) => {}
                Ok(false) => break,
                Err(_) => self.failed = true,
            }
        }
        if !self.running.is_empty() {
            JobState::Pending
        } else if self.failed {
            JobState::Failed
        } else if self.pairs.is_empty() {
            JobState::Done
        } else {
            JobState::Pending
        }
    }
}
