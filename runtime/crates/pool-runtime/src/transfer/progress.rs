// =============================================================================
// File: progress.rs
// Description: The transfer engine's progress words over a model's cards (ADR-0069 step 3, slice 3a-3's card half, moved from AMD's plugin/transfer_async.rs): every move advanced on every card, a move's state folded from each card's job, poll, cancel and collect with every move kind's landing and roll-back, an import chain's end and a seat export chain's end, over the two traits a backend implements, TransferModel (the model's book, records, fence and seat effects) and TransferCards (one card's job table).
// Example: let (state, record) = transfer::poll(&mut model, ticket)?;
// =============================================================================

//! **The two traits** (the step 3 note's §2):
//! - [`TransferCards`], one card in rank order: its job table's advance, a ticket's progress,
//!   cancel, retire and abandon, and whether its queue was lost without a certain retirement.
//! - [`TransferModel`], once a model: its [`Book`], its cards, the backend's refusals and records
//!   (so every sentence stays the backend's), its fence, and the seat effects a collect makes (the
//!   positions a seat stands at, its give-back, the landing of an import chain on every card).
//!
//! **What moved, byte for byte**: AMD's `advance_transfers`, `move_state`, `poll_transfer`,
//! `cancel_transfer`, `collect_transfer`, `collect_import_window`, `abandon_import_chain`,
//! `abandon_and_hold` and `end_export_chain` bodies, every decision the same and every card or seat
//! call the backend's, in the same order.

use crate::jobs::{JobProgress, JobState};
use crate::transfer::book::{
    Book, BookRefusal, ImportChain, Move, MoveKind, fold_state, move_record,
};
use tenta_device::plugin::Status;
use tenta_device::plugin::repr::{
    TRANSFER_DONE, TRANSFER_FAILED, TransferAnswerRepr, TransferStateRepr,
};

/// **One card's job table, as the transfer engine reads it** (a card in rank order; a card that
/// moves no image answers no job and moves nothing).
pub trait TransferCards {
    /// Every job of the card moved on without waiting: completions read once, what the queue takes
    /// submitted.
    fn advance(&mut self);
    /// `ticket`'s job on this card, `None` for a card that holds none.
    fn progress(&mut self, ticket: u64) -> Option<JobProgress>;
    /// No more of `ticket` is fed on this card; what was submitted drains.
    fn cancel(&mut self, ticket: u64);
    /// `ticket`'s job retired, answering how it ended (an import's state landing where it is done).
    fn retire(&mut self, ticket: u64) -> Option<JobProgress>;
    /// `ticket`'s job given up now: no more fed, every copy waited.
    fn abandon(&mut self, ticket: u64);
    /// Whether the card lost its copy queue without a certain retirement.
    fn uncertain(&mut self) -> bool;
}

/// **A model as the transfer engine drives it.** Every call that is not the book's is the
/// backend's own, so its sentences, records and seat effects stay its own.
pub trait TransferModel {
    /// The backend's miss record (ABI 42 group 39).
    type Miss: Clone;
    /// The backend's refusal.
    type Error: From<BookRefusal>;
    /// One card of the model.
    type Card: TransferCards + ?Sized;

    /// The model's book.
    fn book(&mut self) -> &mut Book<Self::Miss>;
    /// The model's book, read.
    fn book_ref(&self) -> &Book<Self::Miss>;
    /// Every card of the model, in rank order.
    fn cards(&mut self) -> Vec<&mut Self::Card>;

    /// The refusal of a ticket this model holds no move of.
    fn unknown_ticket(ticket: u64) -> Self::Error;
    /// The refusal of a window collected out of its chain's order (`first` the chain's first
    /// window still to collect, by ticket and offset).
    fn window_out_of_order(
        ticket: u64,
        slot: u32,
        offset: u64,
        first: Option<(u64, Option<u64>)>,
    ) -> Self::Error;
    /// The record of an import whose copies failed on a card.
    fn copies_failed(ticket: u64) -> Self::Miss;
    /// The record of an import whose copies landed into a seat the cards could not stand at.
    fn not_landed(ticket: u64) -> Self::Miss;
    /// **Fences the model by `cause`**, answering the refusal every later word sees.
    fn fence(&mut self, cause: String) -> Self::Error;
    /// The model's fence, if it has one.
    ///
    /// # Errors
    /// The fence's refusal.
    fn admit_unfenced(&self) -> Result<(), Self::Error>;

    /// A move collected undone, named (its kind, whether it missed, its state).
    fn note_undone(&mut self, ticket: u64, kind: MoveKind, missed: bool, state: &TransferStateRepr);
    /// An import chain ended unlanded, named.
    fn note_chain_ended(&mut self, slot: u32, chain: &ImportChain);

    /// The seat stands at `positions` on every card (`Some(0)` empty, `None` unknown).
    fn mark_written(&mut self, slot: u32, positions: Option<u64>);
    /// An import's seat given back empty on every card, its promise kept.
    fn give_import_seat_back(&mut self, slot: u32);
    /// A seat image's seat stands at `positions`.
    fn note_imported(&mut self, slot: u32, positions: u64);
    /// A seat image's seat cut to nothing on every card; `false` where a card could not.
    fn empty_seat(&mut self, slot: u32) -> bool;
    /// A whole seat image written: every card's seat standing at `positions`; `false` where a card
    /// could not.
    fn seat_image_written(&mut self, slot: u32, positions: u64) -> bool;
    /// An import chain's last window landed on every card (`seat_image` also standing the seat at
    /// `positions`); `false` where a card could not or the model lands no chain.
    fn land_import_chain(&mut self, slot: u32, seat_image: bool, positions: u64) -> bool;
    /// Every card forgets `slot`'s import chain.
    fn drop_import_chain(&mut self, slot: u32);
    /// Every card holds `slot` for its export chain, or lets it go.
    fn hold_seat_for_export(&mut self, slot: u32, held: bool);
}

/// **Moves every transfer of the model on without waiting**: each card's completions read once,
/// what its queue takes submitted; nothing where no move is in flight.
pub fn advance<T: TransferModel + ?Sized>(model: &mut T) {
    if !model.book_ref().any() {
        return;
    }
    for card in model.cards() {
        card.advance();
    }
}

/// Each card's progress of `ticket`, `None` for a card that holds no job of it.
pub fn card_progress<T: TransferModel + ?Sized>(
    model: &mut T,
    ticket: u64,
) -> Vec<Option<JobProgress>> {
    model
        .cards()
        .into_iter()
        .map(|card| card.progress(ticket))
        .collect()
}

/// Whether a card of the model lost its copy queue without a certain retirement.
pub fn uncertain<T: TransferModel + ?Sized>(model: &mut T) -> bool {
    model.cards().into_iter().any(|card| card.uncertain())
}

/// **Where the move at `at` stands** over every card ([`fold_state`]); a card that stopped while
/// others still feed stops them all. A miss or a window whose chain ended reads no card.
pub fn move_state<T: TransferModel + ?Sized>(model: &mut T, at: usize) -> TransferStateRepr {
    let Some(each) = model.book_ref().moves.get(at).cloned() else {
        return TransferStateRepr::of(TRANSFER_FAILED, Status::INVALID.0, 0);
    };
    let progress = if each.missed || each.ended {
        Vec::new()
    } else {
        card_progress(model, each.ticket)
    };
    let (state, stop) = fold_state(&each, &progress);
    if stop {
        // a card that stopped stops the others: nothing more of the move is fed
        for card in model.cards() {
            card.cancel(each.ticket);
        }
    }
    state
}

fn move_at<T: TransferModel + ?Sized>(model: &T, ticket: u64) -> Result<usize, T::Error> {
    model
        .book_ref()
        .move_at(ticket)
        .ok_or_else(|| T::unknown_ticket(ticket))
}

/// **`poll_transfer`**: the move advanced and where it stands, beside the group 39 record the poll
/// hands over ([`move_record`]: an import's miss or failure, at the first poll answering `FAILED`).
///
/// # Errors
/// A ticket the model holds no move of.
pub fn poll<T: TransferModel + ?Sized>(
    model: &mut T,
    ticket: u64,
) -> Result<(TransferStateRepr, Option<T::Miss>), T::Error> {
    let at = move_at(model, ticket)?;
    advance(model);
    let state = move_state(model, at);
    let record = model
        .book()
        .moves
        .get_mut(at)
        .and_then(|each| move_record(each, &state, T::copies_failed));
    Ok((state, record))
}

/// **`cancel_transfer`**: no more of the move is fed on any card; a window of an import chain
/// cancels every window of its chain in flight ([`Book::cancel_tickets`]).
///
/// # Errors
/// A ticket the model holds no move of.
pub fn cancel<T: TransferModel + ?Sized>(model: &mut T, ticket: u64) -> Result<(), T::Error> {
    let at = move_at(model, ticket)?;
    let tickets = model.book_ref().cancel_tickets(at);
    if tickets.is_empty() {
        return Ok(());
    }
    for card in model.cards() {
        for ticket in &tickets {
            card.cancel(*ticket);
        }
    }
    Ok(())
}

/// **The first `cards` cards' jobs of `ticket` given up now**; where a card's queue was lost
/// without a certain retirement, `regions` are held for good.
pub fn abandon_and_hold<T: TransferModel + ?Sized>(
    model: &mut T,
    ticket: u64,
    cards: usize,
    regions: &[u64],
) {
    for card in model.cards().into_iter().take(cards) {
        card.abandon(ticket);
    }
    if uncertain(model) {
        model.book().hold(regions);
    }
}

/// **Ends `slot`'s import chain unlanded**: every window of it still in flight given up on every
/// card and marked ended, every card's chain forgotten, the chain named, and the seat given back
/// empty on every card; then the model's fence, if a card could not give it back.
///
/// # Errors
/// The model's fence.
pub fn abandon_import_chain<T: TransferModel + ?Sized>(
    model: &mut T,
    slot: u32,
) -> Result<(), T::Error> {
    let Some((chain, windows)) = model.book().end_import_chain(slot) else {
        return Ok(());
    };
    let cards = model.cards().len();
    for (ticket, regions) in &windows {
        abandon_and_hold(model, *ticket, cards, regions);
        model.book().mark_ended(*ticket);
    }
    model.drop_import_chain(slot);
    model.note_chain_ended(slot, &chain);
    model.give_import_seat_back(slot);
    model.mark_written(slot, Some(0));
    model.admit_unfenced()
}

/// **Ends `slot`'s export chain**; `BUSY` while a window of it is in flight.
///
/// # Errors
/// As above.
pub fn end_export_chain<T: TransferModel + ?Sized>(
    model: &mut T,
    slot: u32,
) -> Result<(), T::Error> {
    model.book_ref().admit_ending(slot)?;
    if model.book().chains.remove(&slot).is_some() {
        model.hold_seat_for_export(slot, false);
    }
    Ok(())
}

/// **`collect_transfer`**: retires a move that is no longer pending (`BUSY` while it is) and
/// answers what it did, beside the group 39 record of an import that did not land where no poll
/// handed it over. A window of an import chain is collected in order; a card whose queue was lost
/// uncertainly fences the model by name and holds what the move named.
///
/// # Errors
/// An unknown ticket, a window out of order, a pending move, the model's fence.
pub fn collect<T: TransferModel + ?Sized>(
    model: &mut T,
    ticket: u64,
) -> Result<(TransferAnswerRepr, Option<T::Miss>), T::Error> {
    let at = move_at(model, ticket)?;
    if let Some((slot, offset, first)) = model.book_ref().out_of_order(at) {
        // the chain's first window still to collect, by its ticket and offset
        return Err(T::window_out_of_order(ticket, slot, offset, first));
    }
    advance(model);
    let state = move_state(model, at);
    Book::<T::Miss>::admit_collect(ticket, &state)?;
    let mut each = model.book().moves.remove(at);
    let mut record = move_record(&mut each, &state, T::copies_failed);
    // a move collected undone is named: what it was, whether it missed, and its state
    if state.state != TRANSFER_DONE {
        model.note_undone(ticket, each.kind, each.missed, &state);
    }
    if !each.missed && uncertain(model) {
        // the copies may still write what they named: the regions stay registered, the
        // importing seat keeps its blocks, and the model takes no more words
        model.book().hold(&each.regions);
        return Err(model.fence(format!(
            "transfer {ticket}'s copy queue was lost without a certain retirement; what it \
             named is held"
        )));
    }
    // every card's job retired (an import's state landing where it is done)
    let mut done = state.state == TRANSFER_DONE;
    if !each.missed {
        for card in model.cards() {
            if card
                .retire(ticket)
                .is_some_and(|progress| progress.state != JobState::Done)
            {
                done = false;
            }
        }
    }
    let mut answer = TransferAnswerRepr {
        struct_size: std::mem::size_of::<TransferAnswerRepr>(),
        kind: each.kind.kind(),
        landed: 0,
        image_bytes: each.image_bytes,
        positions: 0,
        offset: each.offset,
        length: each.window,
        reserved: 0,
    };
    match each.kind {
        // a window of an import chain: in order, the seat landing at the last one (ABI 60)
        MoveKind::ImportPrefix { slot } | MoveKind::ImportSeat { slot } if each.chained => {
            if !each.ended {
                collect_import_window(model, slot, &each, done, &mut answer)?;
            }
        }
        MoveKind::ExportPrefix { .. } => {
            answer.landed = u32::from(done);
        }
        MoveKind::ExportSeat { slot } => {
            answer.landed = u32::from(done);
            // the chain ends at its last window's collect, or at a failed or cancelled one's
            if !done || each.offset + each.window == each.image_bytes {
                let _ = end_export_chain(model, slot);
            }
        }
        MoveKind::ImportPrefix { slot } => {
            if done {
                model.mark_written(slot, Some(each.positions));
                answer.landed = 1;
                answer.positions = each.positions;
            } else if !each.missed {
                model.give_import_seat_back(slot);
                model.admit_unfenced()?;
            }
        }
        MoveKind::ImportSeat { slot } => {
            let landed = done && model.seat_image_written(slot, each.positions);
            if landed {
                model.note_imported(slot, each.positions);
                answer.landed = 1;
                answer.positions = each.positions;
            } else if !each.missed {
                // the seat goes back empty on every card, its promise kept (A1 review M5)
                if !model.empty_seat(slot) {
                    return Err(model.fence(format!(
                        "a seat image's seat {slot} could not be given back"
                    )));
                }
            }
        }
    }
    // an import that did not land and whose record no poll handed over: its copies failed on a
    // card at their retirement, or landed into a seat the cards could not stand at the image
    if each.kind.importing().is_some()
        && answer.landed == 0
        && record.is_none()
        && !each.noted
        && !each.ended
    {
        each.noted = true;
        record = Some(if state.state == TRANSFER_DONE {
            T::not_landed(ticket)
        } else {
            T::copies_failed(ticket)
        });
    }
    Ok((answer, record))
}

/// **A window of `slot`'s import chain collected** (`done` whether every card's job of it
/// landed): it leaves the chain's windows in flight; one that did not land ends the chain; the
/// last one lands the seat on every card at the image's positions.
fn collect_import_window<T: TransferModel + ?Sized>(
    model: &mut T,
    slot: u32,
    each: &Move<T::Miss>,
    done: bool,
    answer: &mut TransferAnswerRepr,
) -> Result<(), T::Error> {
    if let Some(chain) = model.book().imports.get_mut(&slot) {
        chain.windows.retain(|window| *window != each.ticket);
    }
    if !done {
        return abandon_import_chain(model, slot);
    }
    answer.landed = 1;
    if each.offset + each.window < each.image_bytes {
        return Ok(());
    }
    let Some(chain) = model.book().imports.remove(&slot) else {
        answer.landed = 0;
        return Ok(());
    };
    if !model.land_import_chain(slot, chain.seat_image, chain.positions) {
        answer.landed = 0;
        model.give_import_seat_back(slot);
        model.mark_written(slot, Some(0));
        return model.admit_unfenced();
    }
    if chain.seat_image {
        model.note_imported(slot, chain.positions);
    } else {
        model.mark_written(slot, Some(chain.positions));
    }
    answer.positions = chain.positions;
    Ok(())
}
