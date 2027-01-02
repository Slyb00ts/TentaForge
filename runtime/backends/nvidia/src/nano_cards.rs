// =============================================================================
// File: nano_cards.rs
// Description: A Nano target over its cards, cut by layers or by tensors, as the engine of the serving words asks it.
// Example: let picks = cards.step(&[SpanRow { seat, position, token }])?;
// =============================================================================

//! [`NanoSpan`] runs some layers on every card and [`NanoGroup`] every layer over a card's share of the matrices. The words
//! are the same. A group says no to those that it has no part for.

use crate::driver::{Card, DeviceBuffer, GrowableBuffer, PinnedBuffer, Stream};
use crate::engine::copy_queue::CopyRefused;
use crate::engine::pages::PageTake;
use crate::engine::{EngineError, PromptReturn};
use crate::nano_arena::{
    HeadInput, HeadPick, NanoSpan, PageCopy, Readout, SeatRows, SpanRow, SpanRun,
};
use crate::nano_group::NanoGroup;
use crate::nano_seats::block_bytes;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;
use tenta_cache::device_ledger::Account;
use tenta_device::plugin::repr::SamplingParamsRepr;
use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::HeadSeat;
use tenta_pool_runtime::state_slots::StateSlots;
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

/// A count of a group's slots, none where the group ended.
fn slots(cards: &NanoGroup, count: impl FnOnce(&StateSlots) -> usize) -> usize {
    cards.slots(count).unwrap_or(0)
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

    /// The memory behind the cache of each card, for the pool that gives it. None where the cache is whole.
    pub(crate) fn take_caches(&mut self) -> Vec<GrowableBuffer> {
        match self {
            Layers(cards) => cards.memory_mut().take_cache(),
            Tensors(cards) => cards.take_caches(),
        }
    }

    /// Charge the records of each card to its account, those that it has among them.
    pub(crate) fn attach(&mut self, accounts: &[Arc<Account>]) -> Result<(), EngineError> {
        match self {
            Layers(cards) => {
                let own = accounts.first().ok_or("no account of a Nano card")?;
                Ok(cards.memory_mut().attach(own)?)
            }
            Tensors(cards) => cards.attach(accounts),
        }
    }

    /// How many of these seats have no record.
    pub(crate) fn records_missing(&self, seats: &[usize]) -> usize {
        let has = |seat: usize| match self {
            Layers(cards) => cards.memory().records().page(seat).is_some(),
            Tensors(cards) => cards.holds(seat),
        };
        seats.iter().filter(|&&seat| !has(seat)).count()
    }

    /// How many of so many seats may still take a record, by the count alone.
    pub(crate) fn records_free(&self, seats: usize) -> usize {
        match self {
            Layers(cards) => cards.memory().records().free_pages(),
            Tensors(cards) => seats.saturating_sub(slots(cards, StateSlots::seats)),
        }
    }

    /// The records with memory that no seat has. A group counts its own in [`Self::takes_map_bytes`] alone.
    pub(crate) fn records_spare(&self) -> usize {
        match self {
            Layers(cards) => cards.memory().records().spare_pages(),
            Tensors(_) => 0,
        }
    }

    /// The bytes that a seat which comes first takes for its record: over every stage, or on each card of a group, with the
    /// slots that its work needs beside it.
    pub(crate) fn record_bytes(&self) -> u64 {
        match self {
            Layers(cards) => cards.memory().records().page_bytes(),
            Tensors(cards) => StateSlots::most(1, 0) as u64 * cards.slot_bytes(),
        }
    }

    /// The bytes that go back with the record of the seat.
    pub(crate) fn bytes_of(&self, seat: usize) -> u64 {
        match self {
            Layers(cards) => {
                let memory = cards.memory();
                let held = memory.records().page(seat);
                held.map_or(0, |_| memory.records().page_bytes())
            }
            Tensors(cards) if cards.holds(seat) => {
                slots(cards, StateSlots::of_one_seat) as u64 * cards.slot_bytes()
            }
            Tensors(_) => 0,
        }
    }

    /// The bytes that the records of the seats of `promised` still map.
    pub(crate) fn records_wanted(&self, promised: &[usize]) -> u64 {
        match self {
            Layers(cards) => {
                let memory = cards.memory();
                let records = memory.records();
                records.records_still_wanted(|seat| promised.contains(&seat))
            }
            Tensors(_) => self.takes_map_bytes(self.records_missing(promised)),
        }
    }

    /// The bytes that the records have mapped on each card, none where they are whole, and those of a group's room for prompts.
    pub(crate) fn records_mapped(&self) -> u64 {
        match self {
            Layers(cards) => cards.memory().mapped_bytes(),
            Tensors(cards) => {
                let records = slots(cards, StateSlots::mapped) as u64 * cards.slot_bytes();
                records + cards.prompt_room()[0]
            }
        }
    }

    /// What a group's room for the prompts of seats that were promised so many positions takes of a card.
    pub(crate) fn prompt_room_bytes(&self, promised: &[usize]) -> u64 {
        match self {
            Layers(_) => 0,
            Tensors(cards) => cards.prompt_room_bytes(promised),
        }
    }

    /// The bytes of a card that this room has, and those of them that a prompt which stands may not lose.
    pub(crate) fn prompt_room(&self) -> [u64; 2] {
        match self {
            Layers(_) => [0; 2],
            Tensors(cards) => cards.prompt_room(),
        }
    }

    /// Give this room so many bytes, or take what is past them back. `false`: a card has no place for them.
    pub(crate) fn size_prompt_room(&mut self, bytes: u64) -> Result<bool, EngineError> {
        match self {
            Layers(_) => Ok(true),
            Tensors(cards) => cards.size_prompt_room(bytes),
        }
    }

    /// The bytes that `takes` more records map.
    pub(crate) fn takes_map_bytes(&self, takes: usize) -> u64 {
        match self {
            Layers(cards) => cards.memory().takes_map_bytes(takes),
            Tensors(cards) => {
                slots(cards, |table| table.missing(takes)) as u64 * cards.slot_bytes()
            }
        }
    }

    /// The bytes that the next record maps.
    pub(crate) fn next_map_bytes(&self) -> u64 {
        match self {
            Layers(cards) => cards.memory().next_map_bytes(),
            Tensors(cards) => {
                slots(cards, StateSlots::missing_for_acquire) as u64 * cards.slot_bytes()
            }
        }
    }

    /// The next rows of a group may keep states in so many bytes of each card, which nobody was promised.
    pub(crate) fn lends(&mut self, bytes: u64) {
        if let Tensors(cards) = self {
            cards.lends(bytes);
        }
    }

    pub(crate) fn cache(&self) -> Option<&DeviceBuffer> {
        both!(self.cache())
    }

    pub(crate) fn take(&self, seat: usize) -> Result<PageTake, EngineError> {
        both!(self.take(seat))
    }

    pub(crate) fn trim(&self) -> Result<usize, EngineError> {
        both!(self.trim())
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

    /// Make the room for rows that may be taken back, or give it back. A group promises it to every seat with its record.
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

    /// Whether the head has a row for every position of a seat, in the seat's own blocks, and reads prompts as their passes
    /// end. A tensor group keeps the last rows of a seat in a ring.
    pub(crate) const fn heads_every_row(&self) -> bool {
        matches!(self, Layers(_))
    }

    /// Whether the head has room for rows of the seat.
    pub(crate) fn has_ring(&self, seat: usize) -> bool {
        match self {
            Layers(cards) => cards.has_head(),
            Tensors(cards) => cards.drafts().is_some_and(|own| own.ring(seat).is_some()),
        }
    }

    pub(crate) fn give_ring(&mut self, seat: usize) {
        match self {
            Layers(_) => {}
            Tensors(cards) => {
                if let Some(drafts) = cards.drafts_mut() {
                    drafts.give_ring(seat);
                }
            }
        }
    }

    pub(crate) fn joins_head(&mut self, seat: usize, own: &mut HeadSeat<Readout>) -> bool {
        match self {
            Layers(cards) => cards.has_head(),
            Tensors(cards) => cards
                .drafts_mut()
                .is_some_and(|drafts| drafts.joins(seat, own)),
        }
    }

    /// The positions of the seat that the head has room for.
    pub(crate) fn placed(&self, seat: usize) -> usize {
        match self {
            Layers(cards) => cards.placed(seat),
            Tensors(_) => usize::MAX,
        }
    }

    /// Let the head read the seat's next prompt chunk as its passes end ([`Self::heads_every_row`]).
    pub(crate) fn reads_next(&mut self, seat: usize, before: Option<Readout>) {
        if let Layers(cards) = self {
            cards.reads_next(seat, before);
        }
    }

    /// Make zeros of the head's rows of some positions of the seat.
    pub(crate) fn clear_head(
        &self,
        seat: usize,
        positions: Range<usize>,
    ) -> Result<(), EngineError> {
        match self {
            Layers(cards) => cards.clear_head(seat, positions),
            Tensors(_) => Ok(()),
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

    /// The cards of a tensor group as the copies of its prefixes find them ([`NanoGroup::image_cards`]). The prefixes of a
    /// span by layers stay on its cards.
    pub(crate) fn image_cards(&self) -> impl Iterator<Item = (&Arc<Card>, &Stream, u64)> {
        let group = match self {
            Layers(_) => None,
            Tensors(cards) => Some(cards),
        };
        group.into_iter().flat_map(|cards| cards.image_cards())
    }

    /// Where each card of a tensor group has its part of the seat's record.
    pub(crate) fn record_spots(&self, seat: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        match self {
            Layers(_) => Err("a prefix image over a span of Nano's layers".into()),
            Tensors(cards) => cards.record_spots(seat),
        }
    }

    pub(crate) fn seat_bytes(&self, blocks: usize) -> usize {
        let cards = match self {
            Layers(_) => 1,
            Tensors(cards) => cards.ranks(),
        };
        self.page_bytes() + blocks * block_bytes(&crate::nano_arena::every_layer()) * cards
    }

    pub(crate) fn move_seat(
        &self,
        seat: usize,
        blocks: &[u32],
        store: (&Arc<PinnedBuffer>, usize),
        way: CopyDirection,
    ) -> Result<(), CopyRefused> {
        both!(self.move_seat(seat, blocks, store, way))
    }
}
