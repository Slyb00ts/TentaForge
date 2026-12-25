// =============================================================================
// File: drafter.rs
// Description: The drafter a target engine drafts with, whichever kind (TF-P02-104 S4b): a DFlash drafter or a DSpine drafter behind one type, so the engine's one drafter field, its capture inside the target's passes, its ring bookkeeping and its verify commits are the same words for both, and only the draft pass and its head branch.
// Example: let drafter = Drafter::DSpine(dspine); engine.attach_drafter(Box::new(drafter))?;
// =============================================================================

//! **What differs between the kinds** (`evidence/TF-P02-104/amd-dspine-s4-20261109.md`): the draft
//! pass and its head (a DFlash selector over the MXFP4 draft head, split over a pair; the DSpine
//! drafter's walk over the target's BF16 head on its own card), the early projection inside a
//! tensor pair's pass and the snapshot's drafter section (DFlash only: a DSpine seat restored from a
//! snapshot starts its context empty at the snapshot's positions, which costs acceptance and no
//! answer). Every word below answers what the kind has, and a DSpine drafter answers "none" to the
//! DFlash-only ones.

use std::io;

use crate::kernels::dflash::{AppendRun, DFlashDrafter, DraftRequest, MlpShardPlan};
use crate::kernels::dspine::DSpineDrafter;
use crate::kernels::program::Dispatch;
use crate::submit::NativeContext;

/// **A draft's proposals and, for each request walked under a draw, its proposal records**
/// ([`Drafter::read_drawn`], ABI 46).
pub type DrawnProposals = (
    Vec<Vec<u32>>,
    Vec<Option<Vec<tenta_device::plugin::repr::DraftProposalRepr>>>,
);

/// **The drafter resident beside a target**, of either kind. It is held boxed wherever it lives, so
/// the variants' sizes do not matter.
#[allow(clippy::large_enum_variant)]
pub enum Drafter {
    DFlash(DFlashDrafter),
    DSpine(DSpineDrafter),
}

fn refused(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.to_owned())
}

macro_rules! both {
    ($self:expr, $drafter:ident => $body:expr) => {
        match $self {
            Drafter::DFlash($drafter) => $body,
            Drafter::DSpine($drafter) => $body,
        }
    };
}

impl Drafter {
    /// The DFlash drafter, for the words only it has (the split over a pair, its trace).
    #[must_use]
    pub const fn dflash(&self) -> Option<&DFlashDrafter> {
        match self {
            Self::DFlash(drafter) => Some(drafter),
            Self::DSpine(_) => None,
        }
    }

    /// **The buffers a transfer may copy this drafter's rings through**, as records arenas
    /// `(base, stride, regions)`: a DFlash drafter's ([`DFlashDrafter::ring_arenas`]), the rings a
    /// state restore writes; none for a DSpine drafter, whose snapshot carries no positions.
    #[must_use]
    pub fn ring_arenas(&self) -> Vec<(u64, u64, u64)> {
        match self {
            Self::DFlash(drafter) => drafter.ring_arenas(),
            Self::DSpine(_) => Vec::new(),
        }
    }

    /// The DSpine drafter, read.
    #[must_use]
    pub const fn dspine(&self) -> Option<&DSpineDrafter> {
        match self {
            Self::DFlash(_) => None,
            Self::DSpine(drafter) => Some(drafter),
        }
    }

    /// **Whether this drafter is a rank of a DSpine drafter split over a tensor group**: it drafts
    /// only beside the group's other ranks, never alone.
    #[must_use]
    pub const fn is_split_rank(&self) -> bool {
        match self {
            Self::DFlash(_) => false,
            Self::DSpine(drafter) => drafter.is_rank(),
        }
    }

    /// The DSpine drafter, for its draft pass and walk.
    pub const fn dspine_mut(&mut self) -> Option<&mut DSpineDrafter> {
        match self {
            Self::DFlash(_) => None,
            Self::DSpine(drafter) => Some(drafter),
        }
    }

    /// **Whether every draft of this drafter is its whole block** (TF-P02-104 S4, the owner's
    /// decision of 2026-11-09 that a DSpine draft is not limited): a DSpine draft pass runs every
    /// block row through its layers whatever is asked, and its proposals past the asked width cost
    /// only head rows and the host's walk, so a draft run ahead drafts the whole block and answers
    /// any width asked of it; a narrower one answered no wider ask and made every seat draft again,
    /// one pass a seat (window a49-dspine-seats). A DFlash draft keeps the width its runs verified.
    #[must_use]
    pub const fn drafts_whole_block(&self) -> bool {
        matches!(self, Self::DSpine(_))
    }

    /// The target layers whose residuals the drafter reads.
    #[must_use]
    pub fn target_layers(&self) -> &[u32] {
        both!(self, drafter => &drafter.shape().target_layers)
    }

    /// Rows of a draft block: the anchor and the proposal rows.
    #[must_use]
    pub fn block_size(&self) -> usize {
        both!(self, drafter => drafter.shape().block_size)
    }

    /// The target's width the drafter reads.
    #[must_use]
    pub fn model_dim(&self) -> usize {
        both!(self, drafter => drafter.shape().model_dim)
    }

    /// The target's vocabulary the drafter proposes over.
    #[must_use]
    pub fn vocabulary(&self) -> u32 {
        both!(self, drafter => drafter.shape().vocabulary)
    }

    pub fn reset(&mut self) {
        both!(self, drafter => drafter.reset());
    }

    /// **The rings no seat holds that still hold memory, given back to the one byte budget** (the
    /// memory plan's S4b; nothing where the rings are backed at the load). The caller has waited
    /// every queue that could read them. Answers the rings unmapped.
    ///
    /// # Errors
    ///
    /// A ring past the range.
    pub fn give_back_spare_rings(&mut self) -> io::Result<usize> {
        both!(self, drafter => drafter.give_back_spare_rings())
    }

    /// **The rings draw on `ledger` from now on** (the target card's one byte budget), or are all
    /// backed now where the target has none.
    ///
    /// # Errors
    ///
    /// A ring the card refuses, or one not yet retired.
    pub(crate) fn draw_rings_on(
        &mut self,
        ledger: Option<crate::memory::PoolLedger>,
    ) -> io::Result<()> {
        both!(self, drafter => drafter.draw_rings_on(ledger))
    }

    /// The rings' housing.
    #[must_use]
    pub const fn ring_cache(&self) -> &crate::kernels::ring_cache::RingCache {
        both!(self, drafter => drafter.ring_cache())
    }

    /// The rings' housing, for the target engine's zeroing of the rings a take mapped.
    pub fn ring_cache_mut(&mut self) -> &mut crate::kernels::ring_cache::RingCache {
        both!(self, drafter => drafter.ring_cache_mut())
    }

    /// The bytes the rings of `runs` must map from the one byte budget (zero for rings backed at
    /// the load).
    #[must_use]
    pub fn ring_bytes_wanted(&self, runs: &[AppendRun]) -> u64 {
        both!(self, drafter => drafter.ring_bytes_wanted(runs))
    }

    /// **Lends the rings to the target engine's one table** (the attach, ADR-0069 step 4): from now
    /// the target's records and this drafter's rings are one table, which the target's demand reads;
    /// `false`, nothing moved, where its id bound is not this drafter's.
    pub(crate) fn lend_rings_to(
        &mut self,
        records: &crate::kernels::schedule::SharedRecords,
    ) -> bool {
        both!(self, drafter => drafter.lend_rings_to(records))
    }

    /// **Takes the rings back from the target's table** (the detach): a table of the drafter's own.
    pub(crate) fn take_rings_back(&mut self) {
        both!(self, drafter => drafter.take_rings_back());
    }

    /// **Notes whether `seat`'s ring rides its promise** (the ring rule of 2026-11-19): the target
    /// held a ring's bytes ahead beside the seat's promise, so the ring is a mandatory record until
    /// the seat's first append takes it.
    pub fn hold_ring_ahead(&mut self, seat: usize, held: bool) {
        both!(self, drafter => drafter.hold_ring_ahead(seat, held));
    }

    /// **Whether `seat`'s ring rides its promise and is still to be taken** (its context known, no
    /// ring held yet).
    #[must_use]
    pub fn ring_held_ahead(&self, seat: usize) -> bool {
        both!(self, drafter => drafter.ring_held_ahead(seat))
    }

    /// Rings no seat holds now: the rings a seat's take finds free by count.
    #[must_use]
    pub fn free_rings(&self) -> usize {
        both!(self, drafter => drafter.free_rings())
    }

    /// The free rings with memory behind them (a take reuses them without mapping).
    #[must_use]
    pub fn spare_backed_rings(&self) -> usize {
        both!(self, drafter => drafter.spare_backed_rings())
    }

    /// `seat`'s ring read back (a card test's comparison).
    #[cfg(test)]
    pub(crate) fn seat_ring_bytes(&self, seat: usize) -> io::Result<Vec<u8>> {
        both!(self, drafter => drafter.seat_ring_bytes(seat))
    }

    #[must_use]
    pub fn held(&self, seat: usize) -> Option<usize> {
        both!(self, drafter => drafter.held(seat))
    }

    #[must_use]
    pub fn has_ring(&self, seat: usize) -> bool {
        both!(self, drafter => drafter.has_ring(seat))
    }

    /// What `--diagnostics seat-trace` prints of `seat`: its window's base, its ring and the rings free.
    #[must_use]
    pub fn traced(&self, seat: usize) -> (usize, Option<usize>, usize) {
        both!(self, drafter => drafter.traced(seat))
    }

    /// Whether a draft at `position` fits: always, since a seat's window slides.
    #[must_use]
    pub const fn fits(&self, _position: usize) -> bool {
        true
    }

    #[must_use]
    pub fn seats(&self) -> usize {
        both!(self, drafter => drafter.seats())
    }

    #[must_use]
    pub fn draft_seats(&self) -> usize {
        both!(self, drafter => drafter.draft_seats())
    }

    #[must_use]
    pub fn ring_dry(&self) -> u64 {
        both!(self, drafter => drafter.ring_dry())
    }

    pub fn truncate(&mut self, seat: usize, positions: usize) {
        both!(self, drafter => drafter.truncate(seat, positions));
    }

    pub fn commit(&mut self, seat: usize, first: usize, kept: usize) {
        both!(self, drafter => drafter.commit(seat, first, kept));
    }

    pub fn forget(&mut self, runs: &[AppendRun]) {
        both!(self, drafter => drafter.forget(runs));
    }

    pub fn forget_seat(&mut self, seat: usize) {
        both!(self, drafter => drafter.forget_seat(seat));
    }

    /// **Pins or unpins `seat`'s ring against reclaim**: a transfer in flight writes or names it.
    pub fn pin_ring(&mut self, seat: usize, pinned: bool) {
        both!(self, drafter => drafter.pin_ring(seat, pinned));
    }

    /// A target pass that fed this drafter nothing ran: its ring pool counts it.
    pub fn pass_unfed(&mut self) {
        both!(self, drafter => drafter.pass_unfed());
    }

    pub fn settle_appended(&mut self, runs: &[AppendRun]) {
        both!(self, drafter => drafter.settle_appended(runs));
    }

    pub fn start_at(&mut self, seat: usize, position: usize) {
        both!(self, drafter => drafter.start_at(seat, position));
    }

    #[must_use]
    pub fn captures(&self, count: usize) -> bool {
        both!(self, drafter => drafter.captures(count))
    }

    /// **Whether a prompt run may be passed over for a prompt ending at `prompt_end`** (ABI 48):
    /// its seat's context stands at the run's start and nothing it would append is in the window
    /// once the prompt ends (`dflash::passes_over` over the kind's ring).
    #[must_use]
    pub fn passes_over(&self, run: &AppendRun, prompt_end: usize) -> bool {
        both!(self, drafter => drafter.passes_over(run, prompt_end))
    }

    /// **A prompt pass whose runs are passed over** (ABI 48): the ring bookkeeping an append moves,
    /// moved, with nothing captured or appended; settled as an append is.
    pub fn pass_over(&mut self, runs: &[AppendRun]) -> io::Result<()> {
        both!(self, drafter => drafter.pass_over(runs))
    }

    /// **Houses the append's rows for the target it attaches to** (owner decision of 2026-11-13): in
    /// the target's `lent` rows where it lends them and they hold them (answers `true`), else in
    /// buffers of the drafter's own (`false`).
    ///
    /// # Errors
    ///
    /// A buffer of its own refused: nothing housed.
    pub(crate) fn house(
        &mut self,
        native: &NativeContext,
        lent: Option<&crate::kernels::append_room::TargetRows>,
    ) -> io::Result<bool> {
        if lent.is_some_and(|lent| both!(self, drafter => drafter.house_lent(lent))) {
            return Ok(true);
        }
        both!(self, drafter => drafter.house_own(native))?;
        Ok(false)
    }

    /// Gives the append's rows back at detach.
    pub(crate) fn unhouse(&mut self) {
        both!(self, drafter => drafter.unhouse());
    }

    /// Gives every ring back and draws them on no ledger ([`crate::kernels::ring_cache::RingCache::undraw`]).
    pub(crate) fn undraw_rings(&mut self) -> io::Result<()> {
        both!(self, drafter => drafter.undraw_rings())
    }

    /// The device bytes its attach allocated for the append's rows: none where its target lends them.
    pub(crate) fn own_rows_bytes(&self) -> u64 {
        both!(self, drafter => drafter.own_rows_bytes())
    }

    /// Every layer's ring keys then values, read back (a card test's comparison).
    #[cfg(test)]
    pub(crate) fn ring_bytes(&self) -> io::Result<Vec<u8>> {
        both!(self, drafter => drafter.ring_bytes())
    }

    /// Whether a pass's capture projects early, inside a tensor pair's pass: a DFlash word.
    #[must_use]
    pub fn projects_early(&self, count: usize) -> bool {
        self.dflash()
            .is_some_and(|drafter| drafter.projects_early(count))
    }

    /// The capture of a target layer's rows received through a stage's seam: a DFlash word (a
    /// DSpine drafter is not loaded beside a spanned target).
    pub fn capture_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Vec<Dispatch>> {
        match self {
            Self::DFlash(drafter) => drafter.capture_plan(target_layer, hidden, count),
            Self::DSpine(_) => Err(refused(
                "a DSpine drafter captures no rows through a stage's seam",
            )),
        }
    }

    pub fn stash_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Vec<Dispatch>> {
        both!(self, drafter => drafter.stash_plan(target_layer, hidden, count))
    }

    /// **What a prompt pass of `count` rows keeps between two captured layers** (its projected context's address and
    /// bytes), or `None` where its captures wait in the stash.
    #[must_use]
    pub(crate) fn context_between_captures(&self, count: usize) -> Option<(u64, usize)> {
        both!(self, drafter => drafter.context_between_captures(count))
    }

    pub fn early_capture_plan(
        &self,
        target_layer: usize,
        hidden: u64,
        count: usize,
    ) -> io::Result<Option<(Dispatch, Vec<Dispatch>)>> {
        match self {
            Self::DFlash(drafter) => drafter.early_capture_plan(target_layer, hidden, count),
            Self::DSpine(_) => Ok(None),
        }
    }

    pub fn early_projection_sums(&self, count: usize) -> io::Result<Vec<Dispatch>> {
        match self {
            Self::DFlash(drafter) => drafter.early_projection_sums(count),
            Self::DSpine(_) => Ok(Vec::new()),
        }
    }

    pub fn stashed_capture_plan(&self, count: usize) -> io::Result<Vec<Dispatch>> {
        both!(self, drafter => drafter.stashed_capture_plan(count))
    }

    pub fn append_plan(&mut self, count: usize, runs: &[AppendRun]) -> io::Result<Vec<Dispatch>> {
        both!(self, drafter => drafter.append_plan(count, runs))
    }

    /// The DFlash drafter's norm folding over one of its plans; a DSpine plan is left as it is.
    pub fn fold_plan(&self, plan: &mut Vec<Dispatch>) {
        if let Self::DFlash(drafter) = self {
            drafter.fold_plan(plan);
        }
    }

    pub fn enable_trace(&mut self, native: &NativeContext) -> io::Result<()> {
        both!(self, drafter => drafter.enable_trace(native))
    }

    /// The rows of a draft pass of `requests` seats: a power of two of blocks, at least sixteen.
    #[must_use]
    pub fn draft_rows(&self, requests: usize) -> usize {
        (requests.next_power_of_two() * self.block_size()).max(16)
    }

    /// **The bytes of a snapshot page's drafter section**: [`crate::kernels::dflash::RING_SNAPSHOT_POSITIONS`] positions of a
    /// DFlash drafter's every layer; none for a DSpine drafter, whose seats restart their context.
    #[must_use]
    pub fn ring_snapshot_bytes(&self) -> usize {
        match self {
            Self::DFlash(drafter) => drafter.ring_snapshot_bytes(),
            Self::DSpine(_) => 0,
        }
    }

    #[must_use]
    pub fn ring_snapshot_positions(&self, seat: usize, positions: usize) -> usize {
        match self {
            Self::DFlash(drafter) => drafter.ring_snapshot_positions(seat, positions),
            Self::DSpine(_) => 0,
        }
    }

    pub fn ring_snapshot_plan(
        &self,
        seat: usize,
        positions: usize,
        carried: usize,
        section: u64,
    ) -> io::Result<Vec<Dispatch>> {
        match self {
            Self::DFlash(drafter) => drafter.ring_snapshot_plan(seat, positions, carried, section),
            Self::DSpine(_) => Ok(Vec::new()),
        }
    }

    pub fn ring_restore_plan(
        &mut self,
        seat: usize,
        positions: usize,
        carried: usize,
        section: u64,
    ) -> io::Result<Option<Vec<Dispatch>>> {
        match self {
            Self::DFlash(drafter) => drafter.ring_restore_plan(seat, positions, carried, section),
            Self::DSpine(_) => Err(refused("a DSpine drafter's snapshot carries no positions")),
        }
    }

    pub fn ring_restored(&mut self, seat: usize, positions: usize, carried: usize) {
        match self {
            Self::DFlash(drafter) => drafter.ring_restored(seat, positions, carried),
            Self::DSpine(drafter) => drafter.start_at(seat, positions),
        }
    }

    /// Whether a draft splits over a pair whose head is split: a DFlash word.
    #[must_use]
    pub fn split_rows(
        &self,
        requests: usize,
        want: usize,
        link_rows: usize,
    ) -> Option<(usize, usize, usize)> {
        self.dflash()
            .and_then(|drafter| drafter.split_rows(requests, want, link_rows))
    }

    #[must_use]
    pub fn splits_mlp(&self, rows: usize) -> bool {
        self.dflash()
            .is_some_and(|drafter| drafter.splits_mlp(rows))
    }

    pub(crate) fn mlp_shard_layout(&self) -> io::Result<MlpShardPlan> {
        match self {
            Self::DFlash(drafter) => drafter.mlp_shard_layout(),
            Self::DSpine(_) => Err(refused("a DSpine drafter splits no feed-forward")),
        }
    }

    pub(crate) fn weights_va(&self) -> u64 {
        match self {
            Self::DFlash(drafter) => drafter.weights_va(),
            Self::DSpine(drafter) => drafter.weights_va(),
        }
    }

    /// **The proposals of the last draft pass, each request walked under its draw** (ABI 46): a
    /// request with `Some` draw (the counter of its first proposal) has each proposal drawn from its
    /// candidates (`DraftProposalRepr::drawn`) and answers its records; one with `None` is walked
    /// greedily, as [`Self::read_proposals`] walks it, and answers no records. A drafter that proposes
    /// without candidates (a plain DFlash drafter) answers its argmax tokens as point records.
    pub fn read_drawn(
        &self,
        requests: &[DraftRequest],
        want: usize,
        draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
    ) -> io::Result<DrawnProposals> {
        if draws.iter().all(Option::is_none) {
            let tokens = self.read_proposals(requests, want)?;
            let records = vec![None; tokens.len()];
            return Ok((tokens, records));
        }
        match self {
            Self::DFlash(drafter) => drafter.read_drawn(requests, want, draws),
            Self::DSpine(drafter) => {
                let walked = drafter.read_walk_drawn(requests, want, draws)?;
                let mut tokens = Vec::with_capacity(walked.len());
                let mut records = Vec::with_capacity(walked.len());
                for (walked, draw) in walked.into_iter().zip(draws) {
                    records.push(draw.map(|_| {
                        walked
                            .proposals
                            .iter()
                            .zip(walked.candidates.iter().zip(&walked.scores))
                            .map(|(token, (ids, scores))| {
                                let mut record = tenta_device::plugin::repr::DraftProposalRepr {
                                    token: *token,
                                    count: ids.len() as u32,
                                    ..Default::default()
                                };
                                record.ids = *ids;
                                record.scores = *scores;
                                record
                            })
                            .collect()
                    }));
                    tokens.push(walked.proposals);
                }
                Ok((tokens, records))
            }
        }
    }

    /// The proposals of the last draft pass: the first `want` of each request's block.
    pub fn read_proposals(
        &self,
        requests: &[DraftRequest],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        match self {
            Self::DFlash(drafter) => drafter.read_proposals(requests, want),
            Self::DSpine(drafter) => {
                crate::kernels::round_clock::mark("dspine.walk.enter", 0);
                let walked = drafter.read_walk(requests, want);
                crate::kernels::round_clock::mark("dspine.walk.exit", 0);
                Ok(walked?.into_iter().map(|walked| walked.proposals).collect())
            }
        }
    }
}
