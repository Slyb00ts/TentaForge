// =============================================================================
// File: hybrid/chained.rs
// Description: ABI 44 group 41 `ChainedGreedy` on the hybrid engine's Stream program (ADR-0013 amendments of 2026-11-06
//              and 2026-12-09): a greedy decode round left on the device behind the one before it, whose picks it reads
//              there (`chain_tokens_u32`), and, where it reads them, its side rows staged behind it while its pass waits
//              on the device before the first n-gram layer (ABI 79, `stage_side_rows_behind`).
// Example: let pass = engine.enqueue_chained(device, &arena, &steps, lane)?; let (records, _) = engine.complete_chained(pass)?;
// =============================================================================

//! **What a round owns.** A round runs the Stream program's pass ([`HybridEngine::stream_pass_round`]) with the host's
//! words of the pass ([`STREAM_LANE_ROLES`]: its rows, its turns, its angle table, its side rows and its tokens), its pick
//! buffers and the sources of its rows in a lane of its own, two lanes taken in turn, as the dense engine's rounds do
//! (`engine::chained`). Every other buffer a round names is the engine's (the caches, the seats' records, the two
//! scratches, the weights), ordered by the queue; the scratches hold what they would let go of while a round is on the
//! device. **The bits are the unchained step's**: the same programs, `chain_tokens_u32` the only one added, writing the
//! token the step would have been given.
//!
//! **A round that reads its tokens on the device** (a `PREVIOUS_PICK` step) cannot have its side rows decoded at its
//! enqueue (they are keyed by the token): its pass commits the embedding and the layers before the n-gram layer, then
//! waits on its lane's event ([`crate::engine::BehindWait`]) until the host stages the rows behind it
//! ([`HybridEngine::stage_side_rows_behind`] writes them into the lane's side-row words and the executor lets the wait
//! go). A round whose rows were never staged is let go at its collect and fails there.

use std::time::{Duration, Instant};

use super::HybridEngine;
use super::stream::PassAnswered;
use crate::device::MetalDevice;
use crate::engine::{ArenaView, BehindWait, ChainPass, ChainRound, PassOutcome};
use crate::hybrid::DflashDrive as _;
use crate::kernels::CHAIN_SOURCE_GIVEN;
use crate::platform::Pick;
use crate::refusal::{AppleHandleKind, AppleRefusal, AppleResult};
use crate::stream_program::pass_role::{EMBEDDED, ROTARY, RUN_ROWS, TOKENS, TURNS};
use tenta_device::plugin::repr::{SideRowKey, StepSideRows};

/// The pass roles a Stream round writes from the host and keeps in its lane.
pub(crate) const STREAM_LANE_ROLES: [usize; 5] = [RUN_ROWS, TURNS, ROTARY, EMBEDDED, TOKENS];

/// **A chained round as the Stream pass reads it**: its lane and its rows' sources (one a stream row: each step's source
/// once a branch), and the wait its pass holds for side rows staged behind it, where it reads its tokens on the device.
#[derive(Clone, Copy)]
pub(crate) struct StreamRound<'a> {
    pub(crate) round: &'a ChainRound,
    pub(crate) behind: Option<&'a BehindWait>,
}

impl HybridEngine {
    /// **Why this engine cannot take a chained round of steps reaching `reaches` now**, or `None`: an engine with no
    /// Stream program, an MTP head, a DSpine drafter or a feature dump attached (each follows a pass on the host), a DFlash drafter
    /// whose follows of the round would have to run first, weights or a
    /// seat streamed, a pool with a store below the device, a pool of rings, and a pool that would have to back more
    /// blocks (the host runs that round unchained, and the next one chains).
    pub(crate) fn chain_refusal(&self, reaches: &[(usize, usize)]) -> Option<&'static str> {
        if self.program.is_none() {
            return Some("this model takes no chained step");
        }
        if self.mtp.is_some() || self.dspine.is_some() || self.dump.is_some() {
            return Some("a model with a drafter or a feature dump attached takes no chained step");
        }
        // **A DFlash drafter takes the chain** (2026-12-15): a round none of whose seats feeds it (each let go by the
        // shared idle rule) captures no tap, and a round that feeds it captures into its stash and has its follows planned
        // after the enqueue (`follow_drafter_chained`), run with the stash outside a chain; a round whose follows would have
        // to run first, which waits on the device behind rounds the host has not collected, runs unchained
        if self.dflash.is_some()
            && self.dflash_pass_feeds(
                reaches
                    .iter()
                    .map(|&(seat, reach)| (seat, reach.saturating_sub(1))),
            )
            && !self.dflash_chain_follows_unwaited(
                &reaches
                    .iter()
                    .map(|&(seat, reach)| (seat, reach.saturating_sub(1)))
                    .collect::<Vec<_>>(),
            )
        {
            return Some("a round whose drafter follows would run first takes no chained step");
        }
        if self.stream.is_some() || self.stream_window.is_some() {
            return Some("a model whose weights or blocks stream takes no chained step");
        }
        if self.pool.jobs().has_store() {
            return Some("a pool with a store below the device takes no chained step");
        }
        if self.pool.laned() {
            return Some("a pool of rings takes no chained step");
        }
        if self.pool.backing_for(reaches).is_some() {
            return Some("a chained step would back more of the pool");
        }
        // these two diagnostics commit a command buffer a dispatch or a barrier: a round waiting for its side rows would
        // hold the queue's uncompleted buffers past its limit, and the host thread that stages the rows would block opening
        // the next one
        if crate::device::profiling() || crate::device::segmenting() {
            return Some(
                "a profiled pass (a command buffer a dispatch or a barrier) takes no chained step",
            );
        }
        None
    }

    /// **Enqueues a chained round** (`enqueue_step_greedy`): each step `(seat, position, token, source)` stands where its
    /// seat does, reads its token from record `source` of the round before it where one is named (its side rows then
    /// staged behind it), and answers its greedy pick into lane `lane`; the seats hold their new positions at once and
    /// the command buffers stay on the device.
    ///
    /// # Errors
    /// `BUSY` ([`AppleRefusal::ChainWaits`]) for a round this engine cannot take now (a seat that starts again or owns
    /// no record yet among them); what a decode step refuses.
    pub(crate) fn enqueue_chained(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        steps: &[(usize, usize, u32, Option<usize>)],
        lane: usize,
    ) -> AppleResult<ChainPass> {
        if steps.is_empty() {
            return Err(AppleRefusal::NotComputed("a round of no steps".to_owned()));
        }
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
            if self.pending.get(seat).is_some_and(Option::is_some) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            if position == 0 || !self.owned.get(seat).copied().unwrap_or(false) {
                return Err(AppleRefusal::ChainWaits(
                    "a seat that starts again runs its step unchained",
                ));
            }
            let held = self.pool.held(seat);
            if position != held {
                return Err(AppleRefusal::NotComputed(format!(
                    "a chained step at position {position} of a recurrent seat that holds {held}: a recurrent seat \
                     continues where it stands"
                )));
            }
            self.admit_unfrozen(seat, position)?;
            if position + 1 > capacity {
                return Err(AppleRefusal::NotComputed(format!(
                    "a chained step at position {position} is past a seat of {capacity} positions"
                )));
            }
            if token as usize >= self.widths.vocabulary {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    self.widths.vocabulary
                )));
            }
            if steps[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a chained round that names one seat twice".to_owned(),
                ));
            }
        }
        self.admit_stream(arena)?;
        // every seat's block demand at once, before any effect: a pool short of room is the ordinary `BUSY`, nothing
        // mapped
        self.pool.admit_batch(&reaches)?;
        let branches = self
            .program
            .as_deref()
            .ok_or(AppleRefusal::OutOfRange)?
            .branches()?;
        // each step's source once a stream row (the pass's tokens are its rows' tokens once a branch)
        let mut sources = Vec::with_capacity(steps.len() * branches);
        for step in steps {
            let source = step.3.map_or(Ok(CHAIN_SOURCE_GIVEN), |row| {
                u32::try_from(row).map_err(|_| AppleRefusal::OutOfRange)
            })?;
            sources.extend(std::iter::repeat_n(source, branches));
        }
        let round = ChainRound {
            lane,
            sources,
            prompt: false,
        };
        // (ABI 79) a round that reads its tokens on the device has its side rows staged behind it
        let behind = if steps.iter().any(|step| step.3.is_some()) {
            Some(self.chain_lanes.behind_wait(device, lane)?)
        } else {
            None
        };
        self.chain_lanes.write_sources(device, &round)?;
        for &(seat, position, _, _) in steps {
            if let Err(refusal) = self.map_seat(device, seat, position, position + 1) {
                // a map that fails part-way takes back what the steps before it mapped
                self.pool.unmap_past_held(steps.iter().map(|step| step.0));
                return Err(refusal);
            }
        }
        // what the scratches let go of from here is held until every round has completed
        self.hold_dropped(true);
        let tokens: Vec<[u32; 1]> = steps.iter().map(|step| [step.2]).collect();
        let runs: Vec<super::PassRun<'_>> = steps
            .iter()
            .zip(&tokens)
            .map(|(step, token)| super::PassRun {
                images: None,
                seat: step.0,
                tokens: token,
            })
            .collect();
        let picked = vec![Pick::Greedy; steps.len()];
        let started = Instant::now();
        let chain = StreamRound {
            round: &round,
            behind: behind.as_ref(),
        };
        match self.stream_pass_round(
            device,
            arena,
            &runs,
            false,
            PassAnswered::All,
            &picked,
            Some(chain),
        ) {
            Ok((PassOutcome::Chained(flight), _)) => {
                // the DFlash drafter follows the round from its stash, planned now and run outside a chain
                let followed: Vec<(usize, usize, usize, usize)> = steps
                    .iter()
                    .enumerate()
                    .map(|(row, &(seat, position, _, _))| (seat, position, 1, row))
                    .collect();
                self.follow_drafter_chained(device, &followed);
                Ok(ChainPass {
                    behind,
                    flight,
                    lane,
                    rows: steps.len(),
                    started,
                })
            }
            Ok((PassOutcome::Answered(_), _)) => Err(AppleRefusal::NotComputed(
                "a chained round answered on the host".to_owned(),
            )),
            Err(refusal) if !self.pass_encoded => {
                // nothing ran: every seat stands where it stood, past it unmapped again
                self.pool.unmap_past_held(steps.iter().map(|step| step.0));
                Err(refusal)
            }
            Err(refusal) => {
                for &(seat, _, _, _) in steps {
                    self.pool.set_held(seat, 0);
                }
                Err(refusal)
            }
        }
    }

    /// **Completes a chained round**: lets a pass still waiting for side rows go (they were never staged: the round
    /// fails), waits for its command buffers and answers its pick records, one a step in its steps' order, and its device
    /// time (its wall time since the enqueue where the device answers none).
    ///
    /// # Errors
    /// A command buffer that did not complete; a round whose side rows were never staged behind it.
    pub(crate) fn complete_chained(
        &mut self,
        pass: ChainPass,
    ) -> AppleResult<(Vec<[u32; 4]>, Duration)> {
        let ChainPass {
            behind,
            flight,
            lane,
            rows,
            started,
        } = pass;
        let staged = behind.as_ref().is_none_or(BehindWait::staged);
        // a wait never answered is let go here, before the command buffers are waited for
        drop(behind);
        let report = flight.finish()?;
        if !staged {
            return Err(AppleRefusal::NotComputed(
                "a chained round whose side rows were never staged behind it".to_owned(),
            ));
        }
        let records = self.chain_lanes.records(lane, rows)?;
        let elapsed = if report.gpu_seconds > 0.0 {
            Duration::from_secs_f64(report.gpu_seconds)
        } else {
            started.elapsed()
        };
        Ok((records, elapsed))
    }

    /// Every chained round of this engine has completed: what the scratches held for them goes.
    pub(crate) fn chains_completed(&mut self) {
        self.hold_dropped(false);
    }

    /// The two scratches hold what they let go of (`hold`), or let it go.
    fn hold_dropped(&mut self, hold: bool) {
        self.scratch.hold_dropped(hold);
        if let Some(program) = self.program.as_deref_mut() {
            program.hold_dropped(hold);
        }
    }

    /// **Writes the side rows staged behind the round in lane `lane`** (ABI 79, group 50 `stage_side_rows_behind`):
    /// each key's rows decoded into its row's place of the lane's side-row words (a key that is `None`, a row whose
    /// previous pick was no token, leaves its place zero: the row answers no token). The caller lets the round's wait go
    /// once they are written. Nothing is written on a refusal.
    ///
    /// # Errors
    /// A model with no Stream program; rows of another shape than the n-gram table's, or that miss a key.
    pub(crate) fn stage_side_rows_behind(
        &mut self,
        lane: usize,
        keys: &[Option<SideRowKey>],
        rows: &StepSideRows,
    ) -> AppleResult<()> {
        let program = self.program.as_deref().ok_or_else(|| {
            AppleRefusal::NotComputed(
                "side rows staged for a model whose steps read none".to_owned(),
            )
        })?;
        let mut embedded = vec![0.0_f32; keys.len() * program.side_values()];
        program.decode_side_rows(rows, keys, &mut embedded)?;
        let words = self.chain_lanes.kept_mut(lane, EMBEDDED)?;
        let bytes = words
            .as_bytes_mut()
            .get_mut(..embedded.len() * 4)
            .ok_or(AppleRefusal::OutOfRange)?;
        for (place, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&embedded) {
            *place = value.to_le_bytes();
        }
        Ok(())
    }
}
