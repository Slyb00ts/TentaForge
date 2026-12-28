// =============================================================================
// File: nano_cards.rs
// Description: A Nano target over its cards, cut by layers or by tensors, as the engine of the serving words asks it.
// Example: let picks = cards.step(&[SpanRow { seat, position, token }])?;
// =============================================================================

//! [`NanoSpan`] runs some layers on every card and [`NanoGroup`] every layer over a card's share of the matrices. The words
//! are the same. A group says no to those that it has no part for.

use crate::driver::{Card, DeviceBuffer, PinnedBuffer};
use crate::engine::pages::PageTake;
use crate::engine::{EngineError, PromptReturn};
use crate::nano_arena::{
    HeadInput, HeadPick, NanoSpan, PageCopy, Readout, SeatRows, SpanRow, SpanRun,
};
use crate::nano_group::NanoGroup;
use crate::nano_seats::{SeatMemory, block_bytes};
use std::sync::{Arc, MutexGuard};
use std::time::Duration;
use tenta_device::plugin::repr::SamplingParamsRepr;
use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::HeadSeat;
use tenta_pool_runtime::transfer::CopyDirection;

pub(crate) enum NanoCards {
    Layers(Box<NanoSpan>),
    Tensors(Box<NanoGroup>),
}

use NanoCards::{Layers, Tensors};

/// The first words of what NemoChonk Nano has no part for. It is said before any effect, so it crosses as a refusal
/// ([`crate::dense::refused_road`]) and no card is lost.
pub(crate) const NANO_ROAD_REFUSED: &str = "NemoChonk Nano has no";

/// What a group has no part for.
fn none(what: &str) -> EngineError {
    EngineError(format!("{NANO_ROAD_REFUSED} {what} over a tensor group"))
}

/// A word that both kinds have, with the same arguments and the same answer.
macro_rules! both {
    ($self:ident.$word:ident($($own:expr),*)) => {
        match $self {
            Layers(cards) => cards.$word($($own),*),
            Tensors(cards) => cards.$word($($own),*),
        }
    };
}

impl NanoCards {
    pub(crate) fn card(&self, card: usize) -> Option<&Arc<Card>> {
        both!(self.card(card))
    }

    /// Why nobody goes on from what the cards have, `None` while they run.
    pub(crate) fn lost(&self) -> Option<String> {
        both!(self.lost()).map(|error| error.0)
    }

    /// The tokens that no later pick answers.
    pub(crate) fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        match self {
            Layers(cards) => cards.suppress(tokens),
            Tensors(_) if tokens.is_empty() => Ok(()),
            Tensors(_) => Err(none("mask of suppressed tokens")),
        }
    }

    /// Whether a prompt may have a picture's rows, which lie on the card of the first layer. A group reads words alone.
    pub(crate) const fn takes_pictures(&self) -> bool {
        matches!(self, Layers(_))
    }

    pub(crate) fn memory(&self) -> MutexGuard<'_, SeatMemory> {
        both!(self.memory())
    }

    pub(crate) fn memory_mut(&mut self) -> &mut SeatMemory {
        both!(self.memory_mut())
    }

    pub(crate) fn cache(&self) -> Option<&DeviceBuffer> {
        both!(self.cache())
    }

    pub(crate) fn take(&self, seat: usize) -> Result<PageTake, EngineError> {
        both!(self.take(seat))
    }

    pub(crate) fn trim(&self) -> Result<usize, EngineError> {
        match self {
            Layers(cards) => cards.trim(),
            Tensors(_) => Ok(0),
        }
    }

    pub(crate) fn idle(&self) -> Result<(), EngineError> {
        both!(self.idle())
    }

    pub(crate) fn give_back(&mut self, seat: usize) -> Result<(), EngineError> {
        both!(self.give_back(seat))
    }

    pub(crate) fn place_seat(&mut self, seat: usize, blocks: &[u32]) -> Result<(), EngineError> {
        both!(self.place_seat(seat, blocks))
    }

    pub(crate) fn reset(&mut self, seat: usize) -> Result<(), EngineError> {
        both!(self.reset(seat))
    }

    pub(crate) fn position(&self, seat: usize) -> usize {
        both!(self.position(seat))
    }

    pub(crate) fn first_passes(&mut self) -> Result<(), EngineError> {
        both!(self.first_passes())
    }

    /// The rows of a lone prompt's run that read the experts together.
    pub(crate) fn run_rows(&self) -> usize {
        match self {
            Layers(cards) => cards.run_rows(),
            Tensors(cards) => cards.run_rows(),
        }
    }

    pub(crate) fn step(&mut self, rows: &[SpanRow]) -> Result<Vec<[u32; 4]>, EngineError> {
        both!(self.step(rows))
    }

    /// Whether a round may be queued behind one whose picks the host has not read.
    pub(crate) const fn chains(&self) -> bool {
        match self {
            Layers(_) => true,
            Tensors(cards) => cards.chains(),
        }
    }

    pub(crate) fn submit(
        &mut self,
        rows: &[SpanRow],
        draws: &[(u32, SamplingParamsRepr)],
        round: usize,
    ) -> Result<(), EngineError> {
        both!(self.submit(rows, draws, round))
    }

    pub(crate) fn all_done(&self) -> Result<bool, EngineError> {
        both!(self.all_done())
    }

    pub(crate) fn collect(&self, round: usize) -> Result<Vec<[u32; 4]>, EngineError> {
        both!(self.collect(round))
    }

    /// The draws from kept rows. None: the host draws from the scores.
    pub(crate) fn sampled(
        &mut self,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        match self {
            Layers(cards) => cards.sampled(picks).map(Some),
            Tensors(cards) => cards.sampled(picks).map(Some),
        }
    }

    pub(crate) fn scores(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        both!(self.scores(row))
    }

    pub(crate) fn prompt(
        &mut self,
        chunks: &[SeatRows<'_>],
        scored: &[usize],
        budget: Option<Duration>,
    ) -> Result<PromptReturn, EngineError> {
        both!(self.prompt(chunks, scored, budget)).map(PromptReturn::of)
    }

    pub(crate) fn prompt_picks(&mut self) -> Result<Vec<[u32; 4]>, EngineError> {
        both!(self.prompt_picks())
    }

    pub(crate) fn takes(&self, first: usize, rows: usize) -> bool {
        both!(self.takes(first, rows))
    }

    pub(crate) fn goes_on(&self, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        both!(self.goes_on(chunks, scored))
    }

    pub(crate) fn leave_prompt(&mut self, seat: usize) -> Result<(), EngineError> {
        both!(self.leave_prompt(seat))
    }

    /// Make the room for rows that may be taken back, or give it back. A group has it from the load on.
    pub(crate) fn tries(&mut self, on: bool) -> Result<(), EngineError> {
        match self {
            Layers(cards) => cards.tries(on),
            Tensors(_) => Ok(()),
        }
    }

    pub(crate) fn verify(&mut self, runs: &[SpanRun<'_>]) -> Result<Vec<[u32; 4]>, EngineError> {
        both!(self.verify(runs))
    }

    pub(crate) fn keep(&mut self, keeps: &[(usize, usize)]) -> Result<(), EngineError> {
        both!(self.keep(keeps))
    }

    pub(crate) fn drop_run(&mut self, seat: usize) {
        both!(self.drop_run(seat));
    }

    pub(crate) fn attach_head(
        &mut self,
        head: &NanoMtpHead,
        image: &[u8],
    ) -> Result<(), EngineError> {
        match self {
            Layers(cards) => cards.attach_head(head, image),
            Tensors(cards) => cards.attach_head(head, image),
        }
    }

    pub(crate) fn detach_head(&mut self) -> Result<(), EngineError> {
        match self {
            Layers(cards) => cards.detach_head(),
            Tensors(cards) => cards.detach_head(),
        }
    }

    pub(crate) fn has_head(&self) -> bool {
        match self {
            Layers(cards) => cards.has_head(),
            Tensors(cards) => cards.has_head(),
        }
    }

    pub(crate) fn has_ring(&self, seat: usize) -> bool {
        match self {
            Layers(cards) => cards.has_ring(seat),
            Tensors(cards) => cards.drafts().is_some_and(|own| own.ring(seat).is_some()),
        }
    }

    pub(crate) fn give_ring(&mut self, seat: usize) {
        match self {
            Layers(cards) => cards.give_ring(seat),
            Tensors(cards) => {
                if let Some(drafts) = cards.drafts_mut() {
                    drafts.give_ring(seat);
                }
            }
        }
    }

    pub(crate) fn joins_head(&mut self, seat: usize, own: &mut HeadSeat<Readout>) -> bool {
        match self {
            Layers(cards) => cards.joins_head(seat, own),
            Tensors(cards) => cards
                .drafts_mut()
                .is_some_and(|drafts| drafts.joins(seat, own)),
        }
    }

    pub(crate) fn readouts(&self, rows: usize, spare: usize) -> Vec<Readout> {
        match self {
            Layers(cards) => cards.readouts(rows, spare),
            Tensors(cards) => {
                let drafts = cards.drafts();
                drafts.map_or(Vec::new(), |drafts| drafts.readouts(rows, spare))
            }
        }
    }

    pub(crate) fn free_readouts(&self) -> usize {
        match self {
            Layers(cards) => cards.free_readouts(),
            Tensors(cards) => cards.drafts().map_or(0, |drafts| drafts.free()),
        }
    }

    pub(crate) fn leave(&mut self, seat: usize, places: Vec<Readout>) {
        match self {
            Layers(cards) => cards.leave(seat, places),
            Tensors(cards) => {
                if let Some(drafts) = cards.drafts_mut() {
                    drafts.leave(seat, places);
                }
            }
        }
    }

    pub(crate) fn run_head(
        &mut self,
        runs: &[(usize, usize, Vec<HeadInput<'_>>)],
        asks: bool,
    ) -> Result<Vec<(HeadPick, Readout)>, EngineError> {
        match self {
            Layers(cards) => cards.run_head(runs, asks),
            Tensors(cards) => cards.run_head(runs, asks),
        }
    }

    pub(crate) fn page_bytes(&self) -> usize {
        both!(self.page_bytes())
    }

    pub(crate) fn page(&self, seat: usize) -> Result<Vec<u8>, EngineError> {
        both!(self.page(seat))
    }

    pub(crate) fn read_page(
        &self,
        seat: usize,
        into: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        both!(self.read_page(seat, into))
    }

    pub(crate) fn keeps_at(&mut self, seat: usize, at: Option<usize>) {
        both!(self.keeps_at(seat, at));
    }

    /// Whether the state behind the seat's last row is the one that a longer prompt has there.
    pub(crate) fn stands_in_a_prompt(&self, seat: usize) -> bool {
        match self {
            Layers(_) => true,
            Tensors(cards) => cards.stands_in_a_prompt(seat),
        }
    }

    /// The state of a seat that came back is not the one that a longer prompt has there. Over a span it always is.
    pub(crate) fn ends_decoded(&mut self, seat: usize) -> Result<(), EngineError> {
        match self {
            Layers(_) => Ok(()),
            Tensors(cards) => cards.ends_decoded(seat),
        }
    }

    pub(crate) fn has_kept(&self, seat: usize, at: usize) -> bool {
        both!(self.has_kept(seat, at))
    }

    pub(crate) fn kept_page(&self, seat: usize, at: usize) -> Result<Vec<u8>, EngineError> {
        both!(self.kept_page(seat, at))
    }

    pub(crate) fn read_kept_page(
        &self,
        kept: (usize, usize),
        into: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        both!(self.read_kept_page(kept, into))
    }

    pub(crate) fn start_at(
        &mut self,
        seat: usize,
        position: usize,
    ) -> Result<PageTake, EngineError> {
        both!(self.start_at(seat, position))
    }

    pub(crate) fn put_page(&self, seat: usize, page: &[u8]) -> Result<(), EngineError> {
        both!(self.put_page(seat, page))
    }

    pub(crate) fn write_page(
        &self,
        seat: usize,
        from: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        both!(self.write_page(seat, from))
    }

    pub(crate) fn seat_bytes(&self, blocks: usize) -> usize {
        self.page_bytes() + blocks * block_bytes(&crate::nano_arena::every_layer())
    }

    pub(crate) fn move_seat(
        &self,
        seat: usize,
        blocks: &[u32],
        store: (&Arc<PinnedBuffer>, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        both!(self.move_seat(seat, blocks, store, way))
    }
}
