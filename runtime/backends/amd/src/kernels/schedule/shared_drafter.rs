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

use super::{
    Pass, ScheduleEngine, copy_dispatch, drafter_runs, embedding_gather, gemm, refused, tensor,
};
use crate::kernels::gemma4::dflash::Gemma4Drafter;
use crate::kernels::product::pass_width_admitted;
use crate::kernels::program::Dispatch;

impl ScheduleEngine {
    /// **Why the shared drafter `drafter` cannot attach to this engine now**, `None` where it can: a routed stream whole
    /// on one card that verifies, the drafter's width, vocabulary and taps this model's (each tap's next layer read
    /// inside the pass), its capture as wide as this engine's passes, no other drafter attached and no seat holding
    /// positions. Asked before anything moves (ABI 20).
    pub(crate) fn shared_drafter_refusal(&self, drafter: &Gemma4Drafter) -> Option<io::Error> {
        let shape = drafter.shape();
        if self.attention.require_vocabulary_head().is_err() || self.verify_rows == 0 {
            return Some(refused(
                io::ErrorKind::Unsupported,
                "a drafter needs a model this engine verifies on",
            ));
        }
        if self.stream.is_none() || self.tensor.is_some() || self.stage.is_some() {
            return Some(refused(
                io::ErrorKind::Unsupported,
                "the shared DFlash 2 drafter drafts beside a routed stream whole on one card",
            ));
        }
        if shape.model_dim != self.shape.hidden
            || shape.vocabulary as usize != self.vocabulary
            || shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize + 1 >= self.shape.layers)
            || !drafter.captures_pass(self.pass.max(super::PACKED_PROMPT_ROWS))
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
        if self.state_positions.iter().any(|held| *held != 0) {
            return Some(refused(
                io::ErrorKind::ResourceBusy,
                "a drafter attaches while every seat holds no positions",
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
        let drawn = self
            .runner
            .wait_behind()
            .and_then(|()| drafter.draw_contexts_on(self.record_ledger.clone()));
        if let Err(error) = drawn {
            return Err((error, drafter));
        }
        self.shared_drafter = Some(drafter);
        Ok(())
    }

    /// **Detaches the shared drafter**, if one is attached, the card's queue waited first (its extents are unmapped as
    /// it drops).
    pub(crate) fn detach_shared_drafter(&mut self) -> Option<Box<Gemma4Drafter>> {
        let drafter = self.shared_drafter.take()?;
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
        let Some(drafter) = self.shared_drafter.as_deref_mut() else {
            return Vec::new();
        };
        for (seat, ..) in unfed {
            if drafter.held(seat).is_some() {
                drafter.release(seat);
            }
        }
        if runs.is_empty() {
            return Vec::new();
        }
        // (no tap was copied for a pass past the capture: its seats' contexts cannot continue)
        if !drafter.captures_pass(real) {
            for (seat, ..) in runs {
                drafter.release(seat);
            }
            return Vec::new();
        }
        match drafter.pass_append(&runs, cut) {
            Ok(plan) => plan,
            Err(error) => {
                eprintln!("tenta-backend-amd shared_drafter_append_failed {error}");
                for (seat, ..) in runs {
                    drafter.release(seat);
                }
                Vec::new()
            }
        }
    }

    /// **Whether `seat`'s run from `first` feeds the shared drafter** (the shared idle rule,
    /// `draft_contexts::feeds_drafter`, as the hybrid drafter's and Gemma 4's): a run from position zero starts a context,
    /// and any other continues one only while the seat holds it and has not gone `DRAFTER_IDLE_PASSES` decode passes
    /// without asking a draft (a seat the host's gate holds plain or let go). `false` with no drafter.
    pub(super) fn shared_drafter_feeds(&self, seat: usize, first: usize) -> bool {
        self.shared_drafter.as_deref().is_some_and(|drafter| {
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
            && (0..real).any(|row| self.shared_drafter_feeds(pass.seat(row), pass.position(row)))
    }

    /// **A pass of `real` rows ran on the card**: each of its seats' idle passes counted (`draft_contexts::after_pass`,
    /// a decode step one more for a seat that asked nothing since its last pass, an ask counting again from zero).
    pub(super) fn shared_drafter_note_pass(&mut self, pass: Pass<'_>, real: usize) {
        for run in drafter_runs(pass, real) {
            // (a context that begins here has asked nothing yet)
            if run.first == 0
                && let Some(once) = self.asked_once.get_mut(run.seat)
            {
                *once = false;
            }
            if let Some(state) = self.asked.get_mut(run.seat) {
                *state = tenta_pool_runtime::draft_contexts::after_pass(
                    *state,
                    run.length,
                    pass.is_prompt(),
                );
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
    pub(crate) fn shared_drafter_release(&mut self, seat: usize) {
        if let Some(drafter) = self.shared_drafter.as_deref_mut() {
            drafter.release(seat);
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
        let mut drafter = self
            .shared_drafter
            .take()
            .ok_or_else(|| refused(io::ErrorKind::Unsupported, "no drafter is attached"))?;
        let drafted =
            drafter.draft_with(&[(seat, position, anchor)], want, |drafter, chunk, want| {
                self.shared_draft_pass(drafter, chunk, want)
            });
        self.shared_drafter = Some(drafter);
        Ok(drafted?.into_iter().next().unwrap_or_default())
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
        plan.extend(drafter.draft_layers_plan(&placed, want)?);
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
