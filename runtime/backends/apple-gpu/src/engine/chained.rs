// =============================================================================
// File: engine/chained.rs
// Description: ABI 44 group 41 `ChainedGreedy` on the dense engine (ADR-0013 amendments of 2026-11-06): a greedy decode
//              round left on the device behind the one before it, whose picks it reads there (`chain_tokens_u32`), and
//              its completion. Gemma 4's program; every other answers a chained round `BUSY`.
// Example: let pass = engine.enqueue_chained(device, &arena, &steps, lane)?; let (records, _) = engine.complete_chained(pass)?;
// =============================================================================

//! **What a round owns.** A round runs Gemma 4's pass ([`DenseEngine::gemma4_pass`]) with the host's words of the pass
//! (its tokens, its two angle tables), its pick buffers and the sources of its rows in a lane of its own, two lanes taken
//! in turn: the round behind reads the lane before it on the device, and a lane is written again only once its round
//! was collected (the shared book holds two rounds at most). Every other buffer a round names is the engine's (the
//! caches, the scratch, the weights), ordered by the queue's hazard tracking; the scratch holds what it would let go of
//! while a round is on the device ([`crate::pass_scratch::PassScratch::hold_dropped`]), since a command buffer holds
//! no reference to its buffers. **The bits are the unchained step's**: the same programs, `chain_tokens_u32` the only
//! one added, writing the token the step would have been given.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::picks::PickBuffers;
use super::{ArenaView, DenseEngine};
use crate::device::{MetalBuffer, MetalDevice, MetalEvent, MetalInFlight};
use crate::kernels::CHAIN_SOURCE_GIVEN;
use crate::platform::{PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use tenta_pool_runtime::RunKind;

/// The lanes a model's rounds take in turn: a lane a round the shared book holds live.
pub(crate) const CHAIN_LANES: usize = crate::executor::APPLE_TICKET_LIMITS.chained;

/// The pass roles a round writes from the host and keeps in its lane: the tokens and the sliding and full layers' angle
/// tables (`gemma4_pass_scratch_buffers`' roles 11, 12 and 15).
pub(crate) const LANE_ROLES: [usize; 3] = [11, 12, 15];

/// What a pass answers: its rows, or a chained round's command buffers still on the device.
pub(crate) enum PassOutcome {
    Answered(PassAnswers),
    Chained(MetalInFlight),
}

/// **A chained round's lane and the source of each row**: the record of the round before it the row reads its token
/// from, or [`CHAIN_SOURCE_GIVEN`]. A prompt pass left on the device behind the one before it (`prompt`,
/// [`DenseEngine::prefill`]) takes a lane of the engine's prompt lanes, never one a decode round's picks may still be
/// read from.
pub(crate) struct ChainRound {
    pub(crate) lane: usize,
    pub(crate) sources: Vec<u32>,
    pub(crate) prompt: bool,
}

/// One lane: the sources of its round's rows, the host's words of its pass (each by its pass role: the dense engine's
/// [`LANE_ROLES`], the Stream program's `hybrid::chained::STREAM_LANE_ROLES`), its pick buffers, and the event its
/// round's pass waits on for side rows staged behind it (ABI 79) with the value it last waited for.
#[derive(Default)]
pub(crate) struct ChainLane {
    sources: Option<MetalBuffer>,
    kept: Vec<(usize, MetalBuffer)>,
    pub(crate) picks: Option<PickBuffers>,
    event: Option<Arc<MetalEvent>>,
    waited: u64,
}

/// **A wait a chained round's pass holds on the device for its side rows** (ABI 79): the lane's event and the value the
/// pass waits for. Dropped before its rows were staged, it lets the pass go (the pass then reads rows that were never
/// staged and its round fails at its collect), so a round is never left waiting on the device for a host that is gone.
pub(crate) struct BehindWait {
    event: Arc<MetalEvent>,
    value: u64,
    /// Let go with no rows staged ([`Self::cancel`]): the pass read rows that were never written.
    cancelled: std::sync::atomic::AtomicBool,
}

impl BehindWait {
    /// The event and the value the pass waits for (the pass encodes its wait with them).
    pub(crate) fn event(&self) -> (&MetalEvent, u64) {
        (&self.event, self.value)
    }

    /// Whether the wait was let go (its rows staged, or the round cancelled).
    pub(crate) fn let_go(&self) -> bool {
        self.event.signaled() >= self.value
    }

    /// Whether the rows were staged: let go, and not cancelled.
    pub(crate) fn staged(&self) -> bool {
        self.let_go() && !self.cancelled.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Lets the pass go: its rows are staged.
    pub(crate) fn release(&self) {
        self.event.signal(self.value);
    }

    /// **Lets the pass go with no rows staged**: its round fails at its collect (a teardown, a pass that stopped after
    /// its wait was encoded).
    pub(crate) fn cancel(&self) {
        if !self.let_go() {
            self.cancelled
                .store(true, std::sync::atomic::Ordering::Relaxed);
            self.release();
        }
    }
}

impl Drop for BehindWait {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// A model's lanes, cut at its first chained round.
#[derive(Default)]
pub(crate) struct ChainLanes {
    lanes: Vec<ChainLane>,
}

impl ChainLanes {
    /// Lane `lane`, cut where it is new.
    pub(crate) fn lane(&mut self, lane: usize) -> AppleResult<&mut ChainLane> {
        if lane >= CHAIN_LANES {
            return Err(AppleRefusal::OutOfRange);
        }
        while self.lanes.len() <= lane {
            self.lanes.push(ChainLane::default());
        }
        self.lanes.get_mut(lane).ok_or(AppleRefusal::OutOfRange)
    }

    /// **`role`'s buffer of `lane` holding `bytes` at its start** (the round's own words: the round before it never
    /// reads them, and the round that last wrote them was collected).
    pub(crate) fn upload(
        &mut self,
        device: &MetalDevice,
        lane: usize,
        role: usize,
        bytes: &[u8],
    ) -> AppleResult<MetalBuffer> {
        let kept = &mut self.lane(lane)?.kept;
        let held = kept
            .iter()
            .position(|(at, _)| *at == role)
            .map(|index| kept.swap_remove(index).1);
        let mut buffer = match held {
            Some(kept) if kept.byte_len() >= bytes.len().max(4) => kept,
            _ => device.allocate(bytes.len().max(4))?,
        };
        buffer
            .as_bytes_mut()
            .get_mut(..bytes.len())
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(bytes);
        Ok(buffer)
    }

    /// Gives `role`'s buffer back to `lane` after its pass encoded.
    pub(crate) fn keep(&mut self, lane: usize, role: usize, buffer: MetalBuffer) {
        if let Ok(lane) = self.lane(lane) {
            lane.kept.retain(|(at, _)| *at != role);
            lane.kept.push((role, buffer));
        }
    }

    /// **`role`'s buffer `lane` keeps**, for the host to write before the round's pass reads it (ABI 79: the side rows
    /// staged behind a round waiting for them, `BehindWait`).
    pub(crate) fn kept_mut(&mut self, lane: usize, role: usize) -> AppleResult<&mut MetalBuffer> {
        self.lane(lane)?
            .kept
            .iter_mut()
            .find(|(at, _)| *at == role)
            .map(|(_, buffer)| buffer)
            .ok_or(AppleRefusal::OutOfRange)
    }

    /// **The wait `lane`'s next round holds on the device for its side rows** (ABI 79), the lane's event made at its
    /// first: the value one past the last the lane waited for.
    pub(crate) fn behind_wait(
        &mut self,
        device: &MetalDevice,
        lane: usize,
    ) -> AppleResult<BehindWait> {
        let lane = self.lane(lane)?;
        let event = match &lane.event {
            Some(event) => Arc::clone(event),
            None => {
                let event = Arc::new(device.shared_event()?);
                lane.event = Some(Arc::clone(&event));
                event
            }
        };
        lane.waited = lane.waited.max(event.signaled()) + 1;
        Ok(BehindWait {
            event,
            value: lane.waited,
            cancelled: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Writes the sources of `round`'s rows into its lane.
    pub(crate) fn write_sources(
        &mut self,
        device: &MetalDevice,
        round: &ChainRound,
    ) -> AppleResult<()> {
        let bytes: Vec<u8> = round
            .sources
            .iter()
            .flat_map(|source| source.to_le_bytes())
            .collect();
        let slot = &mut self.lane(round.lane)?.sources;
        let mut buffer = match slot.take() {
            Some(kept) if kept.byte_len() >= bytes.len().max(4) => kept,
            _ => device.allocate(bytes.len().max(4))?,
        };
        buffer
            .as_bytes_mut()
            .get_mut(..bytes.len())
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(&bytes);
        *slot = Some(buffer);
        Ok(())
    }

    /// **What `round`'s token copy reads**: its sources and the other lane's records, where a row reads the pick of the
    /// round before it; `None` where every row's token is the host's.
    pub(crate) fn reads_previous(
        &self,
        round: &ChainRound,
    ) -> AppleResult<Option<(&MetalBuffer, &MetalBuffer)>> {
        if round
            .sources
            .iter()
            .all(|source| *source == CHAIN_SOURCE_GIVEN)
        {
            return Ok(None);
        }
        let other = (round.lane + 1) % CHAIN_LANES;
        let missing = || {
            AppleRefusal::NotComputed(
                "a chained round that reads the picks of a round no lane holds".to_owned(),
            )
        };
        let sources = self
            .lanes
            .get(round.lane)
            .and_then(|lane| lane.sources.as_ref())
            .ok_or_else(missing)?;
        let records = self
            .lanes
            .get(other)
            .and_then(|lane| lane.picks.as_ref())
            .map(PickBuffers::records)
            .ok_or_else(missing)?;
        Ok(Some((sources, records)))
    }

    /// The first `rows` pick records `lane`'s round wrote, `[token, candidates, value, reserved]` each.
    pub(crate) fn records(&self, lane: usize, rows: usize) -> AppleResult<Vec<[u32; 4]>> {
        let records = self
            .lanes
            .get(lane)
            .and_then(|lane| lane.picks.as_ref())
            .map(PickBuffers::records)
            .ok_or(AppleRefusal::OutOfRange)?;
        let bytes = records
            .as_bytes()
            .get(..rows * 16)
            .ok_or(AppleRefusal::OutOfRange)?;
        Ok(bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect())
    }
}

/// **A chained round on the device**: the wait it holds for side rows staged behind it (ABI 79; dropped first, so a
/// pass waiting on the device is let go before its command buffers are waited for), its command buffers, its lane, its
/// rows and when it was enqueued.
pub(crate) struct ChainPass {
    pub(crate) behind: Option<BehindWait>,
    pub(crate) flight: MetalInFlight,
    pub(crate) lane: usize,
    pub(crate) rows: usize,
    pub(crate) started: Instant,
}

impl ChainPass {
    /// Whether its pass waits on the device for side rows staged behind it (ABI 79).
    pub(crate) fn waits_behind(&self) -> bool {
        self.behind.as_ref().is_some_and(|wait| !wait.let_go())
    }

    /// **Lets its pass go with no rows staged** (a teardown): the round fails at its collect.
    pub(crate) fn cancel_behind(&self) {
        if let Some(wait) = &self.behind {
            wait.cancel();
        }
    }

    /// The lane it holds.
    pub(crate) const fn lane(&self) -> usize {
        self.lane
    }

    /// **Lets its pass go on**: the side rows staged behind it were written (ABI 79).
    pub(crate) fn release_behind(&self) {
        if let Some(wait) = &self.behind {
            wait.release();
        }
    }

    /// Where its command buffers stand, with no wait: `None` while they run, then whether they completed.
    pub(crate) fn state(&self) -> Option<bool> {
        self.flight.state()
    }
}

impl DenseEngine {
    /// The lanes `round` takes: the decode rounds' or the prompt passes'.
    pub(super) fn lanes_of(&mut self, round: &ChainRound) -> &mut ChainLanes {
        if round.prompt {
            &mut self.prompt_lanes
        } else {
            &mut self.chain_lanes
        }
    }

    /// **Why this engine cannot take a chained round of steps reaching `reaches` now**, or `None`: a program other than
    /// Gemma 4's, a pool with a store below the device (its steps may fill or spill blocks on the host), a pool that
    /// would have to back more blocks (the host runs that round unchained, and the next one chains), and a seat the
    /// drafter's gate keeps plain (`DenseEngine::drafter_chain_refusal`).
    pub(crate) fn chain_refusal(&self, reaches: &[(usize, usize)]) -> Option<&'static str> {
        if !matches!(self.program, super::EngineProgram::Gemma4(_)) {
            return Some("this model takes no chained step");
        }
        if self.pool.jobs().has_store() {
            return Some("a pool with a store below the device takes no chained step");
        }
        if self.pool.backing_for(reaches).is_some() {
            return Some("a chained step would back more of the pool");
        }
        // a ring breaks its chain every `RING_CHAIN` chained steps, so its head drops (decision 4)
        if self
            .pool
            .chain_refused(reaches.iter().map(|&(seat, _)| seat))
        {
            return Some("a ring's chain waits for its rounds to drain");
        }
        self.drafter_chain_refusal(reaches)
    }

    /// **Enqueues a chained round** (`enqueue_step_greedy`): each step `(seat, position, token, source)` stands at its
    /// position (a step the host gave may rewind its seat, as `step_batch`'s), reads its token from record `source` of
    /// the round before it where one is named, and answers its greedy pick into lane `lane`; the seats hold their new
    /// positions at once and the command buffers stay on the device.
    ///
    /// # Errors
    /// `BUSY` ([`AppleRefusal::ChainWaits`]) for a round this engine cannot take now; what a decode pass refuses.
    pub(crate) fn enqueue_chained(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        steps: &[(usize, usize, u32, Option<usize>)],
        lane: usize,
    ) -> AppleResult<ChainPass> {
        let reaches: Vec<(usize, usize)> = steps
            .iter()
            .map(|&(seat, position, _, _)| (seat, position + 1))
            .collect();
        if let Some(why) = self.chain_refusal(&reaches) {
            return Err(AppleRefusal::ChainWaits(why));
        }
        let capacity = self.pool.window();
        for (index, &(seat, position, token, _)) in steps.iter().enumerate() {
            self.pool.admit(seat)?;
            if self.verify_pending(seat) {
                return Err(AppleRefusal::StillHeld(
                    crate::refusal::AppleHandleKind::Model,
                ));
            }
            let held = self.pool.held(seat);
            if position > held || position + 1 > capacity {
                return Err(AppleRefusal::NotComputed(format!(
                    "a chained step at position {position} of a seat that holds {held} in {capacity} positions"
                )));
            }
            if token as usize >= self.vocabulary() {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    self.vocabulary()
                )));
            }
            if steps[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a chained round that names one seat twice".to_owned(),
                ));
            }
        }
        let round = ChainRound {
            lane,
            sources: steps
                .iter()
                .map(|step| {
                    step.3.map_or(Ok(CHAIN_SOURCE_GIVEN), |row| {
                        u32::try_from(row).map_err(|_| AppleRefusal::OutOfRange)
                    })
                })
                .collect::<AppleResult<_>>()?,
            prompt: false,
        };
        self.chain_lanes.write_sources(device, &round)?;
        // what the scratch lets go of from here is held until every round has completed
        self.scratch.hold_dropped(true);
        let rewound: Vec<(usize, usize)> = steps
            .iter()
            .map(|&(seat, _, _, _)| (seat, self.pool.held(seat)))
            .collect();
        for &(seat, position, _, _) in steps {
            self.pool.step_at(seat, position)?;
        }
        let tokens: Vec<[u32; 1]> = steps.iter().map(|step| [step.2]).collect();
        let runs: Vec<(usize, &[u32], RunKind)> = steps
            .iter()
            .zip(&tokens)
            .map(|(step, token)| (step.0, token.as_slice(), RunKind::Decode))
            .collect();
        let picked = vec![Pick::Greedy; steps.len()];
        let started = Instant::now();
        match self.gemma4_pass(device, arena, &runs, false, &picked, Some(&round)) {
            Ok(PassOutcome::Chained(flight)) => Ok(ChainPass {
                behind: None,
                flight,
                lane,
                rows: steps.len(),
                started,
            }),
            Ok(PassOutcome::Answered(_)) => Err(AppleRefusal::NotComputed(
                "a chained round answered on the host".to_owned(),
            )),
            Err(refusal) => {
                // a pass refused before it encoded leaves its seats where they stood
                for (seat, held) in rewound {
                    // (a ring seat started again at zero holds nothing to stand back at)
                    if self.pool.held(seat) < held
                        && !(self.pool.laned() && self.pool.held_blocks(seat) == 0)
                    {
                        self.pool.set_held(seat, held);
                    }
                }
                Err(refusal)
            }
        }
    }

    /// **Completes a chained round**: waits for its command buffers and answers its pick records, one a step in its
    /// steps' order, and its device time (its wall time since the enqueue where the device answers none).
    ///
    /// # Errors
    /// A command buffer that did not complete.
    pub(crate) fn complete_chained(
        &mut self,
        pass: ChainPass,
    ) -> AppleResult<(Vec<[u32; 4]>, Duration)> {
        let ChainPass {
            flight,
            lane,
            rows,
            started,
            ..
        } = pass;
        let report = flight.finish();
        // a round that did not complete commits none of its marks
        self.pool.chain_completed(report.is_ok());
        let report = report?;
        let records = self.chain_lanes.records(lane, rows)?;
        let elapsed = if report.gpu_seconds > 0.0 {
            Duration::from_secs_f64(report.gpu_seconds)
        } else {
            started.elapsed()
        };
        Ok((records, elapsed))
    }

    /// Every chained round of this engine has completed: what the scratch held for them goes.
    pub(crate) fn chains_completed(&mut self) {
        self.scratch.hold_dropped(false);
        // every round has completed: the rings drop to the marks of the rounds that ran
        self.pool.chains_drained();
    }
}
