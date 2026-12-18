// =============================================================================
// File:        backends/amd/src/kernels/schedule/shared_drafter.rs
// Owner:       tenta-backend-amd
// Purpose:     The mixed engine's shared DFlash 2 drafter: Qwen4-35B-A3B's (ADR-0016 amendment of 2026-12-09) attached
//              to a routed stream on one card, its taps copied inside the target's passes, its appends and drafts on
//              the target's own queue, over the program's word table and head.
// Example:     ScheduleEngine::attach_shared_drafter, then ScheduleEngine::shared_draft
// =============================================================================
//! **The mixed engine's shared DFlash 2 drafter.**
//!
//! The drafter is `kernels::gemma4::dflash::Gemma4Drafter` fed by passes (`Feed::Passes`): every layer slides, so each
//! seat's context is a ring of the shared plan (`draft_contexts::ring_count`, one a seat), its extents records of this
//! card's `P` drawn on the engine's ledger. **Tap `k` is layer `k + 1`'s attention read** (the routed stream's `x`, the
//! mixer's input), copied into the drafter's capture right after that read, inside the pass: a packed prompt pass, a
//! chunk run, a decode, chained or verify pass all capture as they run. **The append runs behind the pass on the same
//! queue** ([`ScheduleEngine::shared_drafter_append`]), so a draft queued after it reads what every pass before it
//! wrote. A pass cut at a layer's end (ABI 80) captures into the drafter's second capture, which the passes run between
//! its segments leave alone, and appends at its last segment.
//!
//! NVIDIA's `stream/dflash.rs` is the reference; it differs here in two ways. Its draft runs the proposals' head over
//! Q8 activations, where this one runs the program's own head product over the half tile the target's head reads (the
//! product the target's decode runs, so a proposal's logits are the target's own over the drafter's hidden row). And
//! NVIDIA's capture is a stash of the pass's residual rows its stream copies at a layer's end; AMD's stream read
//! already leaves `x` in the rows the hybrid's norm writes, so the capture copies those.

use std::io;

use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    Pass, ScheduleEngine, copy_dispatch, drafter_runs, embedding_gather, gemm, refused, tensor,
};
use crate::kernels::gemma4::dflash::Gemma4Drafter;
use crate::kernels::product::pass_width_admitted;
use crate::kernels::program::Dispatch;

/// **Catch-ups of a parked seat submitted** ([`ScheduleEngine::shared_drafter_catch_up`]): a card test reads it, so it
/// cannot pass on a road that never parked.
pub(crate) static PARKED_CATCH_UPS: AtomicU64 = AtomicU64::new(0);

/// **The last one-seat draft's proposal logits** ([`ScheduleEngine::shared_draft`], its drafter block's rows): a card
/// test compares a parked seat's with a fed seat's, bit for bit.
#[cfg(test)]
pub(crate) static LAST_DRAFT_LOGITS: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

impl ScheduleEngine {
    /// **Why the shared drafter `drafter` cannot attach to this engine now**, `None` where it can: a routed stream whole
    /// on one card that verifies, the drafter's width, vocabulary and taps this model's (each tap's next layer read
    /// inside the pass), its capture as wide as this engine's passes, no other drafter attached, no seat holding
    /// positions and no prompt pass cut. Asked before anything moves (ABI 20).
    pub(crate) fn shared_drafter_refusal(&self, drafter: &Gemma4Drafter) -> Option<io::Error> {
        self.shared_drafter_refusal_of(drafter.shape(), |rows| drafter.captures_pass(rows))
    }

    /// [`Self::shared_drafter_refusal`] of a drafter of `shape` capturing the passes `captures` answers: a tensor group
    /// asks it with a rank's share's shape before the whole drafter is cut.
    pub(crate) fn shared_drafter_refusal_of(
        &self,
        shape: &tenta_execution_artifact::DFlashShape,
        captures: impl Fn(usize) -> bool,
    ) -> Option<io::Error> {
        if self.attention.require_vocabulary_head().is_err() || self.verify_rows == 0 {
            return Some(refused(
                io::ErrorKind::Unsupported,
                "a drafter needs a model this engine verifies on",
            ));
        }
        // (a tensor group's rank takes its share of a drafter split by key heads, and nothing else; one card the whole
        // drafter)
        let rank_share = crate::kernels::gemma4::dflash::stream_rank_geometry(shape);
        if self.stream.is_none()
            // (a tensor rank holds a port over every layer: only a pipeline stage is refused)
            || self.pipeline_stage()
            || self.tensor.is_some() != rank_share
            || self.tensor.as_ref().is_some_and(|tensor| tensor.ranks() != 2)
        {
            return Some(refused(
                io::ErrorKind::Unsupported,
                "the shared DFlash 2 drafter drafts beside a routed stream whole on one card, or split over a pair by \
                 its key heads",
            ));
        }
        if shape.model_dim != self.shape.hidden
            || shape.vocabulary as usize != self.vocabulary
            || shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize + 1 >= self.shape.layers)
            || !captures(self.pass.max(super::PACKED_PROMPT_ROWS))
        {
            return Some(refused(
                io::ErrorKind::InvalidInput,
                "the drafter does not read this target's width, vocabulary, layers or passes",
            ));
        }
        if self.drafter.is_some() || self.shared_drafter.is_some() {
            return Some(refused(
                io::ErrorKind::ResourceBusy,
                "a drafter is attached already",
            ));
        }
        // (a held cut of first chunks holds no positions yet, and its last segment would append a drafter that never
        // saw its first)
        if self.state_positions.iter().any(|held| *held != 0) || self.pass_cut.is_some() {
            return Some(refused(
                io::ErrorKind::ResourceBusy,
                "a drafter attaches while every seat holds no positions and no prompt pass is cut",
            ));
        }
        None
    }

    /// **Attaches the shared drafter** (group 22's `attach_drafter`): its contexts draw on this card's one budget from
    /// now on (backed whole beside a pool cut at its size). Answers the drafter back with the refusal.
    pub(crate) fn attach_shared_drafter(
        &mut self,
        mut drafter: Box<Gemma4Drafter>,
    ) -> Result<(), (io::Error, Box<Gemma4Drafter>)> {
        if let Some(refusal) = self.shared_drafter_refusal(&drafter) {
            return Err((refusal, drafter));
        }
        // **its rings are records of the one budget** (the review of cbf15f7a4): beside a pool cut at its size every ring
        // would be backed at the attach, 6 MiB a seat a rank no placement prices, so a card with no budget takes none
        if self.record_ledger.is_none() && drafter.shape().every_layer_slides() {
            return Err((
                refused(
                    io::ErrorKind::Unsupported,
                    "the shared DFlash 2 drafter's rings are records of the one budget: a card whose pool is cut at its \
                     size takes no such drafter",
                ),
                drafter,
            ));
        }
        let drawn = self
            .runner
            .wait_behind()
            .and_then(|()| drafter.draw_contexts_on(self.record_ledger.clone()));
        if let Err(error) = drawn {
            return Err((error, drafter));
        }
        // (a step kept before the attach carries no drafter tap: it is planned again)
        self.prebuilt = None;
        self.shared_drafter = Some(drafter);
        Ok(())
    }

    /// **Detaches this rank's share of the shared drafter split over a pair and keeps it here** (the review of cbf15f7a4,
    /// as `keep_detached_rank` keeps a split DSpine drafter's rank): its contexts are given back at the detach, the share
    /// itself (its image and buffers) stays on this card, so the same drafter attaches again to this model with nothing
    /// made or copied. Answers whether a share was kept; one card's whole drafter is never kept.
    pub(crate) fn keep_detached_share(&mut self) -> bool {
        if self.tensor.is_none() {
            return false;
        }
        let Some(share) = self.detach_shared_drafter() else {
            return false;
        };
        self.kept_shared_drafter = Some(share);
        true
    }

    /// **Why the share kept here cannot attach again now** (asked before anything moves): `None` where no share is kept,
    /// else the engine's own checks of the share ([`Self::shared_drafter_refusal_of`]).
    pub(crate) fn kept_share_refusal(&self) -> Option<Option<io::Error>> {
        let share = self.kept_shared_drafter.as_deref()?;
        Some(self.shared_drafter_refusal_of(share.shape(), |rows| share.captures_pass(rows)))
    }

    /// Whether a share of the split shared drafter is kept here.
    pub(crate) const fn keeps_a_share(&self) -> bool {
        self.kept_shared_drafter.is_some()
    }

    /// **Attaches the share kept here again** ([`Self::attach_shared_drafter`] over it). A refused attach keeps it here.
    ///
    /// # Errors
    ///
    /// No share kept, or the attach's refusal.
    pub(crate) fn attach_kept_share(&mut self) -> io::Result<()> {
        let share = self.kept_shared_drafter.take().ok_or_else(|| {
            refused(
                io::ErrorKind::Unsupported,
                "no share of the split shared drafter is kept on this card",
            )
        })?;
        self.attach_shared_drafter(share).map_err(|(error, share)| {
            self.kept_shared_drafter = Some(share);
            error
        })
    }

    /// **Drops the share kept here** (its drafter is released, or another drafter attaches in its place), the card's
    /// queue waited first. Answers whether one was.
    pub(crate) fn drop_kept_share(&mut self) -> bool {
        let Some(share) = self.kept_shared_drafter.take() else {
            return false;
        };
        let _ = self.runner.wait_behind();
        drop(share);
        true
    }

    /// **Detaches the shared drafter**, if one is attached, the card's queue waited first (its extents are unmapped as
    /// it drops).
    pub(crate) fn detach_shared_drafter(&mut self) -> Option<Box<Gemma4Drafter>> {
        let drafter = self.shared_drafter.take()?;
        // (a step kept with the drafter's append names its rows: it is planned again)
        self.prebuilt = None;
        self.group_drafts = false;
        if let Err(error) = self
            .runner
            .finish_pending()
            .and_then(|()| self.runner.wait_behind())
        {
            eprintln!("tenta-backend-amd shared_drafter_detach_wait_failed {error}");
        }
        Some(drafter)
    }

    /// Whether the shared drafter is attached.
    pub(crate) fn drafts_shared(&self) -> bool {
        self.shared_drafter.is_some()
    }

    /// **The copy of layer `layer`'s attention read into the drafter's tap** (`read`: the `count` rows of `x` the read
    /// left), where layer `layer - 1` is a tap; a cut pass's into its own capture. Nothing elsewhere. A pass wider than the
    /// capture copies the capture's rows: its rows past them are padding where its real rows fit, and where they do not
    /// its seats let their contexts go at the append ([`Self::shared_drafter_append`]).
    pub(super) fn shared_drafter_tap(
        &self,
        layer: usize,
        count: usize,
        read: u64,
        cut: bool,
    ) -> Option<Dispatch> {
        let drafter = self.shared_drafter.as_deref()?;
        let (slot, rows) = drafter.pass_tap(layer.checked_sub(1)?, cut)?;
        Some(copy_dispatch(
            slot,
            read,
            count.min(rows) * self.shape.hidden * 4,
            true,
        ))
    }

    /// **The drafter's append of the pass's real rows**, queued behind the pass: each run of a seat's consecutive rows
    /// continues its context (a run from position zero starts it). **A seat whose append cannot be planned lets its
    /// context go**: a pass wider than the capture, a budget that maps no extent for its blocks or ring (the shared
    /// `DraftContexts::plan_append` forgets it), or an append the image's planes refuse. Its ring and blocks go back, and
    /// it drafts nothing (its draft is the empty answer, so it steps plain and its text is the same) until a run from
    /// position zero starts it again; the target's pass is never refused for it.
    pub(super) fn shared_drafter_append(
        &mut self,
        pass: Pass<'_>,
        real: usize,
        cut: bool,
        feeding: bool,
    ) -> Vec<Dispatch> {
        // **a seat that stopped feeding lets its context go** (the shared idle rule, [`Self::shared_drafter_feeds`]): it
        // appends nothing more and drafts nothing until a run from position zero starts it again
        let (runs, unfed): (Vec<(usize, usize, usize, usize)>, Vec<_>) = drafter_runs(pass, real)
            .into_iter()
            .map(|run| (run.seat, run.first, run.length, run.row))
            .partition(|&(seat, first, ..)| feeding && self.shared_drafter_feeds(seat, first));
        // (a lone seat past its idle passes parks its row instead, `draft_contexts::ParkedLane`)
        let parking = if cut {
            None
        } else {
            self.shared_drafter_parks_pass(pass, real)
        };
        let Some(drafter) = self.shared_drafter.as_deref_mut() else {
            return Vec::new();
        };
        // (an append planned for a pass that never ran moves nothing)
        drafter.settle_pass_append(false);
        let mut parked = Vec::new();
        for (seat, _, _, row) in unfed {
            if let Some((_, position, lane_row)) = parking.filter(|parking| parking.0 == seat) {
                drafter.park(seat, position);
                parked.extend(
                    drafter
                        .park_copies(0, row, lane_row)
                        .into_iter()
                        .map(|(to, from, bytes)| copy_dispatch(to, from, bytes, true)),
                );
                continue;
            }
            // (a parked seat's row past its lane is let go once the pass has run, `Self::shared_drafter_note_pass`, never
            // here: a plan built ahead may be dropped for a draft, which catches the lane up)
            if drafter.held(seat).is_some() && !drafter.parks(seat) {
                drafter.release(seat);
            }
        }
        // (a parked seat fed again without its catch-up would continue a context standing behind it: it goes)
        for &(seat, ..) in &runs {
            if drafter.parks(seat) {
                drafter.release(seat);
            }
        }
        if runs.is_empty() {
            return parked;
        }
        // (no tap was copied for a pass past the capture: its seats' contexts cannot continue)
        if !drafter.captures_pass(real) {
            for (seat, ..) in runs {
                drafter.release(seat);
            }
            return Vec::new();
        }
        match drafter.pass_append(&runs, cut) {
            Ok(mut plan) => {
                plan.extend(parked);
                plan
            }
            Err(error) => {
                eprintln!("tenta-backend-amd shared_drafter_append_failed {error}");
                for (seat, ..) in runs {
                    drafter.release(seat);
                }
                parked
            }
        }
    }

    /// **The lone row a pass of `real` rows parks** (`draft_contexts::ParkedLane`): `(seat, position, lane row)` where the
    /// pass carries one row of a seat that drafts but no longer feeds (past its idle passes, or let go by a chained
    /// step), and the lane takes it; `None` otherwise. Such a pass copies its taps (the parked step's whole cost: 7.93
    /// against 7.90 ms a held step on the R9700 pair at 32K) and appends nothing.
    fn shared_drafter_parks_pass(
        &self,
        pass: Pass<'_>,
        real: usize,
    ) -> Option<(usize, usize, usize)> {
        if real != 1 {
            return None;
        }
        let (seat, position) = (pass.seat(0), pass.position(0));
        if !self.seat_drafts(seat) || self.shared_drafter_feeds(seat, position) {
            return None;
        }
        let row = self
            .shared_drafter
            .as_deref()?
            .parked_row_of(seat, position, true)?;
        Some((seat, position, row))
    }

    /// **A parked seat catches up before its draft at `position`** (`draft_contexts::ParkedLane::catch_up`): its parked
    /// rows are copied into the capture and appended in one append on this card's queue, so its context stands at
    /// `position` as a seat fed throughout would, bit for bit, and the draft queued behind it reads it. Nothing where the
    /// seat does not park. A catch-up that cannot be planned or submitted lets the seat's context go, and its draft is
    /// the empty answer.
    ///
    /// # Errors
    /// None: a failed catch-up is the seat's context let go.
    pub(crate) fn shared_drafter_catch_up(
        &mut self,
        seat: usize,
        position: usize,
    ) -> io::Result<()> {
        let Some(drafter) = self.shared_drafter.as_deref_mut() else {
            return Ok(());
        };
        let planned = match drafter.catch_up_plan(seat, position) {
            Ok(Some(planned)) => planned,
            Ok(None) => return Ok(()),
            Err(error) => {
                eprintln!("tenta-backend-amd shared_drafter_catch_up_failed {error}");
                drafter.release(seat);
                return Ok(());
            }
        };
        let (copies, append, appends) = planned;
        let mut plan: Vec<Dispatch> = copies
            .into_iter()
            .map(|(to, from, bytes)| copy_dispatch(to, from, bytes, true))
            .collect();
        plan.extend(append);
        let submitted = self.runner.submit(&plan);
        let Some(drafter) = self.shared_drafter.as_deref_mut() else {
            return Ok(());
        };
        match submitted {
            Ok(_) => {
                drafter.settle_appends(&appends, true);
                PARKED_CATCH_UPS.fetch_add(1, Ordering::Relaxed);
                // (its context stands current: its idle passes count from zero, so the pass after the draft feeds it
                // and parks nothing more; the ask is noted only once that pass ran)
                if let Some(note) = self.asked.get_mut(seat) {
                    note.2 = 0;
                }
            }
            Err(error) => {
                eprintln!("tenta-backend-amd shared_drafter_catch_up_failed {error}");
                drafter.release(seat);
            }
        }
        Ok(())
    }

    /// **Whether `seat`'s run from `first` feeds the shared drafter** (the shared idle rule,
    /// `draft_contexts::feeds_drafter`, as the hybrid drafter's and Gemma 4's): a run from position zero starts a context,
    /// and any other continues one only while the seat holds it and has not gone `DRAFTER_IDLE_PASSES` decode passes
    /// without asking a draft (a seat the host's gate holds plain or let go). `false` with no drafter.
    pub(super) fn shared_drafter_feeds(&self, seat: usize, first: usize) -> bool {
        // (a seat whose request drafts nothing, `seat_drafts`, was promised no ring: it captures and appends nothing, so
        // it never takes a ring its promise did not price; the review of cbf15f7a4)
        self.seat_drafts(seat)
            && self.shared_drafter.as_deref().is_some_and(|drafter| {
                first == 0
                    || tenta_pool_runtime::draft_contexts::feeds_drafter(
                        &self.asked,
                        seat,
                        drafter.held(seat),
                    )
            })
    }

    /// **Whether a pass of `real` rows feeds the shared drafter**: one of its seats does ([`Self::shared_drafter_feeds`]).
    /// A pass none of whose seats feeds copies no tap and appends nothing, so it runs as a pass with no drafter.
    pub(super) fn shared_drafter_feeds_pass(&self, pass: Pass<'_>, real: usize) -> bool {
        self.shared_drafter.is_some()
            && ((0..real).any(|row| self.shared_drafter_feeds(pass.seat(row), pass.position(row)))
                || self.shared_drafter_parks_pass(pass, real).is_some())
    }

    /// **A pass of `real` rows ran on the card**: each of its seats' idle passes counted (`draft_contexts::after_pass`,
    /// a decode step one more for a seat that asked nothing since its last pass, an ask counting again from zero).
    /// **A one-row sequence is a decode step** (`decode_logits_dispatch`'s pass, a kept chained step's, and a one-token
    /// prompt tail, run as a decode step): read as a prompt it counted nothing, so a lone seat on one card never went idle
    /// and fed the drafter every step to its end (Qwen4-35B-A3B's prose held at zero drafts, 9.7 ms a token against 8.8).
    pub(super) fn shared_drafter_note_pass(&mut self, pass: Pass<'_>, real: usize) {
        let prompt = pass.is_prompt() && !(real == 1 && pass.is_sequence());
        // **a parked seat whose row this pass did not park lets its context go, now that the pass ran** (past the lane's
        // rows, or beside other rows): its lane no longer reaches the position its context would continue from
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            for run in drafter_runs(pass, real) {
                if drafter.parks(run.seat)
                    && drafter
                        .parked_row_of(run.seat, run.first, real == 1)
                        .is_none()
                {
                    drafter.release(run.seat);
                }
            }
        }
        for run in drafter_runs(pass, real) {
            // (a context that begins here has asked nothing yet)
            if run.first == 0
                && let Some(once) = self.asked_once.get_mut(run.seat)
            {
                *once = false;
            }
            if let Some(state) = self.asked.get_mut(run.seat) {
                *state = tenta_pool_runtime::draft_contexts::after_pass(*state, run.length, prompt);
            }
        }
    }

    /// **A chained step of `real` rows lets go the contexts of the seats the host holds plain** (the shared rule, `draft_contexts::chained_step_lets_go`): on this engine a seat cannot rewind where the model has
    /// recurrent layers, and a prompt cut at a layer stands while [`Self::pass_cut`] does. Such a seat's idle passes are
    /// set at the drafter's idle limit, so the pass feeds nothing of it and its append gives its ring back
    /// ([`Self::shared_drafter_append`]); a pass none of whose seats feeds then captures no tap.
    pub(super) fn shared_drafter_chain_lets_go(&mut self, pass: Pass<'_>, real: usize) {
        if self.shared_drafter.is_none() {
            return;
        }
        let rewinds = self.recurrent_layers == 0;
        let beside_cut = self.pass_cut.is_some();
        // (notes cut for the seats as `draft_contexts::note_asked` cuts them, so a seat that never asked has one)
        let seats = self.seats();
        if self.asked.len() != seats {
            self.asked = vec![(false, false, 0); seats];
        }
        for row in 0..real {
            let seat = pass.seat(row);
            let asked_once = self.asked_once.get(seat).copied().unwrap_or(false);
            if tenta_pool_runtime::draft_contexts::chained_step_lets_go(
                asked_once, real, rewinds, beside_cut,
            ) && let Some(note) = self.asked.get_mut(seat)
            {
                note.2 = note
                    .2
                    .max(tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES);
            }
        }
    }

    /// **`seat` lets its drafter context go** (a cut to nothing, a release, an image imported into it): its ring and
    /// blocks go back to the drafter's free lists, and the extents that leaves spare are the room roads' to give back
    /// ([`Self::give_back_shared_drafter_extents`]), as Gemma 4's are on the dense engine. The seat drafts nothing until a
    /// run from position zero starts it again.
    /// **The host's gate let `seat`'s request go** (ABI 86's `let_go_drafting`): its feed note stands idle
    /// (`draft_contexts::note_let_go`), so no pass feeds the hybrid drafter or the shared one its rows and none chains
    /// behind a tail that feeds them, and the shared drafter lets its context go now (`Gemma4Drafter::let_go_for_good`);
    /// the hybrid drafter forgets it at the next pass that carries it, as it forgets a seat past its idle passes.
    ///
    /// The seat is marked let go ([`Self::drafting_let_go`]) until it is cut to nothing, so no draft of it is made,
    /// asked or made ahead beside another seat's while the hybrid drafter still holds its context, and a draft made
    /// ahead for it is dropped (the review of 736e5e318).
    pub(crate) fn let_go_drafting(&mut self, seat: usize) {
        let seats = self.seats();
        if self.drafting_let_go.len() != seats {
            self.drafting_let_go.resize(seats, false);
        }
        if let Some(gone) = self.drafting_let_go.get_mut(seat) {
            *gone = true;
        }
        if let Some(slot) = self.prefetched.get_mut(seat) {
            *slot = None;
        }
        tenta_pool_runtime::draft_contexts::note_let_go(&mut self.asked, seats, seat);
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.let_go_for_good(seat);
        }
    }

    /// **Whether the host's gate let `seat`'s request go** ([`Self::let_go_drafting`]): it drafts nothing until it is cut
    /// to nothing.
    #[must_use]
    pub(crate) fn drafting_let_go(&self, seat: usize) -> bool {
        self.drafting_let_go.get(seat).copied().unwrap_or(false)
    }

    pub(crate) fn shared_drafter_release(&mut self, seat: usize) {
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.release(seat);
        }
    }

    /// **`seat` starts its next request** (cut to nothing): a seat the host's gate let go ([`Self::let_go_drafting`]) may
    /// draft again, so the shared drafter takes it back in (`Gemma4Drafter::take_in`), as the dense engine's Gemma 4
    /// drafter does at the seat's release.
    pub(crate) fn shared_drafter_take_in(&mut self, seat: usize) {
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.take_in(seat);
        }
    }

    /// **A prefix published from `seat`'s first `positions`** (`publish_prefix`, ADR-0054's handles): the shared drafter
    /// keeps its bookkeeping of them under `handle` and copies the window behind the end from the seat's ring into the
    /// handle's (`Gemma4Drafter::publish`, as Gemma 4's on the dense engine), once this card's queue has run every pass
    /// that wrote the ring (the appends ride the passes); the ring blocks the window takes are backed first
    /// (`Gemma4Drafter::back_window`), so a pool backed for its seats' reach still keeps the window. A wait that fails
    /// keeps no window: the seats that attach the handle then draft once they have written a radius.
    pub(crate) fn shared_drafter_publish(&mut self, seat: usize, handle: u64, positions: usize) {
        if self.shared_drafter.is_none() {
            return;
        }
        if let Err(error) = self.runner.wait_left_work() {
            eprintln!("tenta-backend-amd shared_drafter_publish_wait_failed {error}");
            return;
        }
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.back_window(seat, positions);
            drafter.publish(seat, handle, positions);
        }
    }

    /// **A prefix attached to the empty `seat`** (`attach_prefix`, an in-device hit): the shared drafter adopts the handle's
    /// context, and where the handle keeps its window (attached at its end) the seat takes a ring and the handle's ring is
    /// copied into it, so the seat drafts from its first decode round (`Gemma4Drafter::attach`); anywhere else the seat's
    /// context is let go and it drafts once it starts again. Every pass queued before is run first: a ring block the
    /// seat takes may have been read by one.
    pub(crate) fn shared_drafter_attach(&mut self, seat: usize, handle: u64, positions: usize) {
        if self.shared_drafter.is_none() {
            return;
        }
        let waited = self.runner.wait_left_work();
        let Some(drafter) = self.shared_drafter.as_deref_mut() else {
            return;
        };
        match waited {
            Ok(()) => drafter.attach(seat, handle, positions),
            Err(error) => {
                eprintln!("tenta-backend-amd shared_drafter_attach_wait_failed {error}");
                drafter.release(seat);
            }
        }
    }

    /// **A prefix handle dropped** (`drop_prefix`): the shared drafter's bookkeeping of it and its window's ring given back.
    pub(crate) fn shared_drafter_drop_prefix(&mut self, handle: u64) {
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.drop_prefix(handle);
        }
    }

    /// **Whether the shared drafter keeps `seat`'s context at exactly `positions`** (an image's drafter part adopted);
    /// `false` with no drafter.
    pub(crate) fn shared_drafter_holds(&self, seat: usize, positions: usize) -> bool {
        self.shared_drafter
            .as_deref()
            .is_some_and(|drafter| drafter.holds_context_at(seat, positions))
    }

    // ---- the drafter's part of a prefix, seat or parked image (ADR-0054 amendment of 2026-12-11) ----------------------

    /// **The records arenas the shared drafter's part of an image lies in, as a transfer names them**: arena
    /// `DRAFTER_RINGS + k` is the drafter's `k`-th image arena (`Gemma4Drafter::image_arenas`: the table's layers' keys,
    /// their values, then the sliding layers' keys, their values), a block `b` its slot `b`. Records, not blocks of the
    /// pool's arenas: a block id of the drafter's is no id of the pool's, and a pool with a disk tier reads its own ids
    /// past the card's as the tier's. None without the shared drafter (the hybrid drafter's rings take those ids).
    pub(super) fn shared_drafter_records(
        &self,
    ) -> Vec<(tenta_pool_runtime::ArenaId, super::RecordArena)> {
        let Some(drafter) = self.shared_drafter.as_deref() else {
            return Vec::new();
        };
        drafter
            .image_arenas()
            .into_iter()
            .enumerate()
            .filter_map(|(index, (base, stride))| {
                let arena = super::DRAFTER_RINGS
                    .0
                    .checked_add(u32::try_from(index).ok()?)?;
                Some((
                    tenta_pool_runtime::ArenaId(arena),
                    super::RecordArena::Strided {
                        base,
                        stride,
                        slots: u64::from(u32::MAX),
                    },
                ))
            })
            .collect()
    }

    /// **The shared drafter's part of `handle`'s prefix image** (`(bytes, drafter positions)` of the card's header record,
    /// past its page): the window the handle keeps behind its end; `(0, 0)` with no drafter or a handle that keeps none.
    pub(crate) fn shared_drafter_part(&mut self, handle: u64) -> (u64, u32) {
        let Some(drafter) = self.shared_drafter.as_deref_mut() else {
            return (0, 0);
        };
        let Some(image) = drafter.image_of(handle) else {
            return (0, 0);
        };
        match u32::try_from(image.positions) {
            Ok(positions) => (drafter.image_bytes(image.positions) as u64, positions),
            Err(_) => (0, 0),
        }
    }

    /// **The shared drafter's part of `seat`'s own image at `positions`** (a seat image or a park): its context from zero
    /// and the window behind its end; `None` with no drafter or a seat whose context does not stand at `positions` whole
    /// from zero (the image then carries the target alone, and the seat that takes it drafts once it has written a window).
    ///
    /// **Only the drafter's own work is waited** (the review of `cf7e23048`, its M2): its append in flight, the one plan
    /// that writes a context (`Gemma4Drafter::seat_image` settles it). Every road that then copies the part out waits the
    /// card's compute queue before its first copy (`begin_seat_stream`, `enqueue_pieces`; a park's copies are a plan of
    /// that queue), so no chained round is drained here, inside a tier word.
    pub(super) fn shared_drafter_seat_image(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> Option<tenta_pool_runtime::draft_contexts::DraftContextImage> {
        self.shared_drafter
            .as_deref_mut()?
            .seat_image(seat)
            .filter(|image| image.positions == positions)
    }

    /// Whether a shared DFlash 2 drafter is attached to this card (its images carry its part).
    pub(crate) fn shared_drafter_attached(&self) -> bool {
        self.shared_drafter.is_some()
    }

    /// The bytes of the shared drafter's part of an image of `positions` positions; zero with no drafter.
    pub(super) fn shared_drafter_image_bytes(&self, positions: usize) -> usize {
        self.shared_drafter
            .as_deref()
            .map_or(0, |drafter| drafter.image_bytes(positions))
    }

    /// **The pieces of the shared drafter's part of an image**, from `at` in the card's part, and their bytes: every table
    /// layer's keys of `image.blocks` then its values, layer by layer, then every sliding layer's keys of `image.window`
    /// then its values, in runs of blocks that lie together ([`Self::shared_drafter_records`]). Refused where the bytes are
    /// not the part's.
    pub(super) fn shared_drafter_pieces(
        &self,
        image: &tenta_pool_runtime::draft_contexts::DraftContextImage,
        at: usize,
    ) -> io::Result<(Vec<crate::kernels::transfer::ImagePiece>, usize)> {
        let drafter = self
            .shared_drafter
            .as_deref()
            .ok_or_else(|| io::Error::other("a drafter part on a card with no drafter"))?;
        let (full, sliding) = drafter.image_layers();
        let arenas = drafter.image_arenas();
        let mut pieces = Vec::new();
        let mut bytes = 0_usize;
        for (first, layers, blocks) in
            [(0, full, &image.blocks), (2 * full, sliding, &image.window)]
        {
            let runs = crate::kernels::transfer::block_runs(blocks);
            for layer in 0..layers {
                for index in [first + layer, first + layers + layer] {
                    let (_, block) = arenas
                        .get(index)
                        .copied()
                        .ok_or_else(|| io::Error::other("a drafter part past its arenas"))?;
                    let arena = u32::try_from(index)
                        .ok()
                        .and_then(|index| super::DRAFTER_RINGS.0.checked_add(index))
                        .ok_or_else(|| io::Error::other("a drafter arena past an id"))?;
                    for (block_first, length) in &runs {
                        let length = *length * usize::try_from(block).map_err(io::Error::other)?;
                        pieces.push(crate::kernels::transfer::ImagePiece {
                            image: at + bytes,
                            place: tenta_pool_runtime::Loc::Record {
                                arena: tenta_pool_runtime::ArenaId(arena),
                                slot: *block_first,
                                offset: 0,
                            },
                            bytes: length,
                        });
                        bytes += length;
                    }
                }
            }
        }
        if bytes != drafter.image_bytes(image.positions) {
            return Err(io::Error::other(format!(
                "a drafter part of {bytes} bytes where its positions take {}",
                drafter.image_bytes(image.positions)
            )));
        }
        Ok((pieces, bytes))
    }

    /// **An image's shared drafter part of `part` bytes adopted by the empty `seat` at `positions`**: where `part` is this
    /// drafter's part of those positions, the seat's context from zero and a ring reaching the window are mapped, and the
    /// answer names the blocks the part lands in, so the seat drafts from its first row as the seat the image left would
    /// have. Anything else (no drafter, a part of another size, a pool that cannot hold it) lets the seat's context go and
    /// answers `None`: the part is passed over and the seat drafts once it has written a window.
    ///
    /// **Only the drafter's own work is waited** (its append in flight, `Gemma4Drafter::adopt_image`): a ring block the seat
    /// takes may still be read by a pass queued before, and every road that writes the part waits the card's compute
    /// queue before its first copy (`begin_seat_stream`, `enqueue_pieces`, an import chain's window, the unpark's plan on
    /// that queue), so the copies land after it. No chained round is drained here, inside a tier word.
    pub(super) fn shared_drafter_adopt(
        &mut self,
        seat: usize,
        positions: usize,
        part: usize,
    ) -> Option<tenta_pool_runtime::draft_contexts::DraftContextImage> {
        let drafter = self.shared_drafter.as_deref()?;
        if part == 0 || part != drafter.image_bytes(positions) {
            self.shared_drafter_release(seat);
            return None;
        }
        self.shared_drafter
            .as_deref_mut()?
            .adopt_image(seat, positions)
    }

    /// The bytes of `P` the shared drafter's backed context extents no block or ring holds take (a room road's to give).
    pub(super) fn shared_drafter_spare_bytes(&self) -> u64 {
        self.shared_drafter
            .as_deref()
            .map_or(0, Gemma4Drafter::spare_context_bytes)
    }

    /// **The shared drafter's context extents no block or ring holds, given back** (beside the engine's spare records, the
    /// card's queue waited first: a pass queued before may still write a ring let go since): the bytes they held.
    ///
    /// # Errors
    /// A wait the card refuses.
    pub(super) fn give_back_shared_drafter_extents(&mut self) -> io::Result<u64> {
        let bytes = self.shared_drafter_spare_bytes();
        if bytes == 0 {
            return Ok(0);
        }
        self.runner.wait_behind()?;
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.give_back_spare_extents(0);
        }
        Ok(bytes)
    }

    /// **A verify's commit on the shared drafter**: `seat` keeps `positions` of its context.
    pub(crate) fn shared_drafter_keep(&mut self, seat: usize, positions: usize) {
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.keep(seat, positions);
        }
    }

    /// **One draft of `seat` at `position` after `anchor`**: up to `want` proposals, the empty answer where its context
    /// does not stand at `position` (a seat that started before the attach, a gap, a pool that could not map it). The
    /// draft runs on this card's queue behind every pass queued before it: the program's gather of the block's words,
    /// the drafter's layers, this program's head over its proposal rows and the selector's top sixteen, then the
    /// selector's walk on the host.
    ///
    /// # Errors
    /// No drafter attached, or a draft pass that failed.
    pub(crate) fn shared_draft(
        &mut self,
        seat: usize,
        position: usize,
        anchor: u32,
        want: usize,
    ) -> io::Result<Vec<u32>> {
        // (a parked seat catches up first: the draft reads its context at `position`)
        self.shared_drafter_catch_up(seat, position)?;
        let mut drafter = self
            .shared_drafter
            .take()
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "no drafter is attached"))?;
        let drafted =
            drafter.draft_with(&[(seat, position, anchor)], want, |drafter, chunk, want| {
                self.shared_draft_pass(drafter, chunk, want)
            });
        #[cfg(test)]
        if drafted
            .as_ref()
            .is_ok_and(|answers| answers.iter().any(|answer| !answer.is_empty()))
        {
            let rows = drafter.shape().block_size;
            if let Ok(bytes) = drafter.proposal_logits(rows) {
                *LAST_DRAFT_LOGITS.lock().expect("the logits' lock") = bytes;
            }
        }
        self.shared_drafter = Some(drafter);
        Ok(drafted?.into_iter().next().unwrap_or_default())
    }

    /// **A split draft's plan on the drafter's card** (rank zero of a pair whose drafter is split by key heads): the
    /// answers kept drafts give and the passes to run, each drafted seat's block mapped
    /// (`Gemma4Drafter::plan_draft`).
    ///
    /// # Errors
    /// No drafter attached.
    pub(crate) fn shared_plan_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<tenta_pool_runtime::draft_contexts::DraftPlan> {
        let drafter = self
            .shared_drafter
            .as_deref_mut()
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "no drafter is attached"))?;
        Ok(drafter.plan_draft(requests, want))
    }

    /// **Another rank takes the drafter's card's plan** (`Gemma4Drafter::adopt_draft_plan`): its plan and whether every
    /// seat of `drafting` stands mapped here.
    ///
    /// # Errors
    /// No drafter attached.
    pub(crate) fn shared_adopt_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        drafting: &[(usize, usize, u32)],
    ) -> io::Result<(tenta_pool_runtime::draft_contexts::DraftPlan, bool)> {
        let drafter = self
            .shared_drafter
            .as_deref_mut()
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "no drafter is attached"))?;
        Ok(drafter.adopt_draft_plan(requests, want, drafting))
    }

    /// **Runs a split draft's passes on this rank** (the drafter split over a pair by key heads, every rank at once): each
    /// pass in one frame of the group, this rank's share of every layer summed with the other's before the residual
    /// reads it (`TensorStep::draft_sum`), so both ranks hold the same rows; the drafter's card (`answers`, rank zero)
    /// then runs this program's whole head over the proposal rows, the selector and its walk, and answers every request
    /// as [`Self::shared_draft`] does. Another rank answers nothing.
    ///
    /// # Errors
    /// No drafter attached, a group that frames no pass of the draft's width, or a pass that failed.
    pub(crate) fn shared_group_run_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        mut plan: tenta_pool_runtime::draft_contexts::DraftPlan,
        answers: bool,
    ) -> io::Result<Vec<Vec<u32>>> {
        let mut drafter = self
            .shared_drafter
            .take()
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "no drafter is attached"))?;
        let want = want.clamp(1, drafter.shape().block_size - 1);
        let drafting = std::mem::take(&mut plan.drafting);
        let mut ran = Ok(());
        for chunk in drafting.chunks(tenta_pool_runtime::draft_contexts::DRAFT_REQUESTS) {
            match self.shared_group_draft_pass(&mut drafter, chunk, want, answers) {
                Ok(picked) => drafter.note_drafted(requests, chunk, picked, &mut plan.answers),
                Err(error) => {
                    ran = Err(error);
                    break;
                }
            }
        }
        self.shared_drafter = Some(drafter);
        ran.map(|()| plan.answers)
    }

    /// **One pass of a split draft on this rank** (the group's frame at the pass's width): the program's gather of the
    /// block's words, the drafter's layers with each reduce point's sum, and on the drafter's card (`answers`) the head,
    /// the selector and the walk.
    fn shared_group_draft_pass(
        &mut self,
        drafter: &mut Gemma4Drafter,
        drafting: &[(usize, usize, u32)],
        want: usize,
        answers: bool,
    ) -> io::Result<Vec<Vec<u32>>> {
        let pass = drafter.draft_pass_rows(drafting.len());
        let table = self.weights.address(self.embedding_offset)?;
        let head_base = self.weights.base_for(self.head.offset)?;
        let head = self.head;
        let (plane, base) = self.draft_head_plane(&head, head_base);
        let vocabulary = self.vocabulary;
        let hidden = self.shape.hidden;
        let (ids, hidden_rows, rows) =
            drafter.write_block_ids(drafting.iter().map(|(_, _, anchor)| *anchor))?;
        let mut segment = vec![embedding_gather(
            self.embedding_kind,
            self.embedding_group_shift,
            hidden_rows,
            table,
            ids,
            rows,
            hidden,
            self.embedding_row_bytes,
        )?];
        let placed: Vec<(usize, usize)> = drafting
            .iter()
            .map(|(seat, position, _)| (*seat, *position))
            .collect();
        let mut step = self.tensor_frame(pass, None)?.ok_or_else(|| {
            refused(
                io::ErrorKind::Unsupported,
                "the group frames no pass of a split draft's width",
            )
        })?;
        step.draft_frame();
        let (layers, points) =
            drafter.draft_layers_plan(&placed, want, Some(step.stream_partial()))?;
        let projected = drafter.projected_rows();
        let mut at = 0;
        for (cut, exchange) in points {
            segment.extend_from_slice(&layers[at..cut]);
            at = cut;
            step.draft_sum(
                &mut self.runner,
                &mut segment,
                exchange,
                (projected, hidden),
                pass,
            )?;
        }
        segment.extend_from_slice(&layers[at..]);
        let scanned = drafting.len() * want;
        if answers {
            segment.extend(drafter.proposals_plan(scanned, |logits, tile, rows| {
                pass_width_admitted(rows)?;
                Ok(tensor::with_output_stride(
                    gemm(&plane, logits, tile, base, rows),
                    vocabulary,
                ))
            })?);
        }
        step.finish(&mut self.runner, &segment, self.tensor.as_mut())?;
        if !answers {
            return Ok(vec![Vec::new(); drafting.len()]);
        }
        let requests: Vec<crate::kernels::dflash::DraftRequest> = drafting
            .iter()
            .map(
                |&(seat, position, anchor)| crate::kernels::dflash::DraftRequest {
                    seat,
                    position,
                    anchor,
                },
            )
            .collect();
        drafter.walk_proposals(&requests, want)
    }

    /// **One draft pass** over `drafting` (`(seat, position, anchor)`, each seat's context standing at its position and
    /// its block mapped), submitted on this card's queue and waited: `want` proposals each, in order.
    fn shared_draft_pass(
        &mut self,
        drafter: &mut Gemma4Drafter,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let table = self.weights.address(self.embedding_offset)?;
        let head_base = self.weights.base_for(self.head.offset)?;
        let head = self.head;
        let (plane, base) = self.draft_head_plane(&head, head_base);
        let vocabulary = self.vocabulary;
        let (ids, hidden_rows, rows) =
            drafter.write_block_ids(drafting.iter().map(|(_, _, anchor)| *anchor))?;
        let mut plan = vec![embedding_gather(
            self.embedding_kind,
            self.embedding_group_shift,
            hidden_rows,
            table,
            ids,
            rows,
            self.shape.hidden,
            self.embedding_row_bytes,
        )?];
        let placed: Vec<(usize, usize)> = drafting
            .iter()
            .map(|(seat, position, _)| (*seat, *position))
            .collect();
        plan.extend(drafter.draft_layers_plan(&placed, want, None)?.0);
        let scanned = drafting.len() * want;
        plan.extend(drafter.proposals_plan(scanned, |logits, tile, rows| {
            pass_width_admitted(rows)?;
            Ok(tensor::with_output_stride(
                gemm(&plane, logits, tile, base, rows),
                vocabulary,
            ))
        })?);
        self.runner.submit(&plan)?;
        let requests: Vec<crate::kernels::dflash::DraftRequest> = drafting
            .iter()
            .map(
                |&(seat, position, anchor)| crate::kernels::dflash::DraftRequest {
                    seat,
                    position,
                    anchor,
                },
            )
            .collect();
        drafter.walk_proposals(&requests, want)
    }
}
