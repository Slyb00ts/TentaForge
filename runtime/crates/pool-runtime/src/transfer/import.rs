// =============================================================================
// File: import.rs
// Description: The transfer engine's prefix import (ADR-0069 step 3, slice 3a-5, moved from AMD's plugin/transfer_async.rs and plugin/transfer_image.rs): the import across a model's cards (every card admits, then prepares, then maps, a later card's failure fencing), the begin of an asynchronous import (the header read and admitted, the dense engine's whole image or the mixed engine's chain opened), the import chain's windows, and group 44's enqueue_import_prefix, every check in AMD's order and every card call the backend's.
// Example: let began = transfer::enqueue_import_prefix(&mut model, &transfer, &segments, ticket)?;
// =============================================================================

//! **One name for a card's import calls**: AMD's `transfer_image::TransferCard` is deleted; its four
//! calls are [`ImportCards`], implemented by the engine that holds a card's part (AMD: the mixed
//! engine of each card), and [`import_across`] is the one ordering rule, for group 30's banks and
//! group 44's chains alike. Its outcome names the stage that refused ([`ImportStage`]), so the
//! backend's records stay its own sentences.

use crate::transfer::book::{ImportChain, ImportChainStep, Move, MoveKind};
use crate::transfer::codec::{HostSpan, card_ranges, part_spans};
use crate::transfer::image::{CardLayout, ImageLayout};
use crate::transfer::progress::{abandon_and_hold, abandon_import_chain};
use crate::transfer::words::{
    CardPart, Sharing, TransferWords, admit_unheld, card_spans, device_window_part,
};
use tenta_device::plugin::repr::{PrefixShareRepr, PrefixTransferRepr, TransferSegmentRepr};

/// **Where an import's copies go**: through the device's staged banks (group 30's windows) or a
/// chain of windows of group 44.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportRoad {
    Banks,
    Chain,
}

/// **What one card of a model answers to an import** (the four calls [`import_across`] makes).
pub trait ImportCards {
    /// The card's seat.
    type Seat: Copy;
    /// The card's refusal.
    type Error: std::fmt::Display;
    /// Whether `seat` may take an image part of `layout` at `positions` now, asked before any card
    /// moves.
    ///
    /// # Errors
    /// The card's refusal.
    fn admit_import(
        &self,
        seat: Self::Seat,
        positions: usize,
        layout: &CardLayout,
    ) -> Result<(), Self::Error>;
    /// Makes what the import's copies go through on `road`, asked of every card after every card
    /// admitted and before any card maps: a failure moved nothing.
    ///
    /// # Errors
    /// The card's refusal.
    fn prepare_import(&mut self, layout: &CardLayout, road: ImportRoad) -> Result<(), Self::Error>;
    /// Maps the seat's blocks and begins its part's import into them on `road`, answering the
    /// blocks mapped.
    ///
    /// # Errors
    /// The card's refusal.
    fn map_import(
        &mut self,
        seat: Self::Seat,
        positions: usize,
        layout: &CardLayout,
        road: ImportRoad,
    ) -> Result<Vec<u32>, Self::Error>;
    /// Gives the seat back to nothing, the copies of `road` in flight waited first.
    ///
    /// # Errors
    /// The card's refusal.
    fn release_seat(&mut self, seat: Self::Seat, road: ImportRoad) -> Result<(), Self::Error>;
}

/// **What [`import_across`] did**, by the stage that answered.
#[derive(Debug)]
pub enum ImportStage<E> {
    /// Every card mapped the seat and began its part.
    Done,
    /// The cards are not the layout's (or the roads not the cards').
    Unmatched,
    /// Card `index` refused its part before anything moved.
    AdmitRefused(usize, E),
    /// Card `index` could not prepare its queue, banks or page; nothing moved.
    PrepareRefused(usize, E),
    /// Card 0 could not map the seat and gave it back (its refusal: the room, or a miss).
    FirstMapRefused(E),
    /// The cards no longer hold one state: the model is fenced by this cause.
    Fenced(String),
}

/// **Maps the empty `seat` for an image's parts on every card** and begins each card's import:
/// every card admits its part, then every card prepares, before any card moves; then each card maps
/// in turn. A first card that fails gives its seat back (a first card that cannot fences); a later
/// card that fails, or that mapped other blocks than the first, fences.
pub fn import_across<C: ImportCards + ?Sized>(
    cards: &mut [&mut C],
    seat: C::Seat,
    positions: usize,
    layout: &ImageLayout,
    roads: &[ImportRoad],
) -> ImportStage<C::Error> {
    if cards.is_empty() || cards.len() != layout.cards.len() || roads.len() != cards.len() {
        return ImportStage::Unmatched;
    }
    for (index, (card, part)) in cards.iter().zip(&layout.cards).enumerate() {
        if let Err(error) = card.admit_import(seat, positions, part) {
            return ImportStage::AdmitRefused(index, error);
        }
    }
    for (index, ((card, part), road)) in cards.iter_mut().zip(&layout.cards).zip(roads).enumerate()
    {
        if let Err(error) = card.prepare_import(part, *road) {
            return ImportStage::PrepareRefused(index, error);
        }
    }
    let mut first: Option<Vec<u32>> = None;
    for (index, ((card, part), road)) in cards.iter_mut().zip(&layout.cards).zip(roads).enumerate()
    {
        match (index, card.map_import(seat, positions, part, *road)) {
            (0, Ok(blocks)) => first = Some(blocks),
            (0, Err(error)) => {
                return match card.release_seat(seat, *road) {
                    Ok(()) => ImportStage::FirstMapRefused(error),
                    Err(error) => ImportStage::Fenced(format!(
                        "card 0 could not give an import's seat back: {error}"
                    )),
                };
            }
            (_, Ok(blocks)) if first.as_ref() == Some(&blocks) => {}
            (_, Ok(_)) => {
                return ImportStage::Fenced(format!(
                    "card {index} mapped other blocks than card 0"
                ));
            }
            (_, Err(error)) => return ImportStage::Fenced(format!("card {index}: {error}")),
        }
    }
    ImportStage::Done
}

/// **What [`map_on_every_rank`] did.**
#[derive(Debug, PartialEq, Eq)]
pub enum RanksMapped<E> {
    /// Every rank mapped the seat, all to one map.
    Done,
    /// Rank `rank` refused its map: every rank that mapped before it, and its own partial claim, were given back, so no
    /// rank holds anything of the image and the word has no effect (ADR-0069 section 3's all or none).
    Refused { rank: usize, error: E },
    /// The ranks no longer hold one state: a rank mapped other blocks than rank 0 (their tables left lockstep), or a map
    /// could not be given back. The model is fenced by its caller.
    Fenced(String),
}

/// **Maps an empty seat for a whole image on every rank of a tensor group, all or none** (ADR-0069 amendment of
/// 2026-12-08, a group's prefix image): `map` claims rank `index`'s blocks for the image and enqueues its part's copy,
/// answering the block runs it claimed (`(first block, blocks)`); `give_back` returns a rank's claim and abandons its copy.
/// The ranks map in rank order and hold one block table each in lockstep, so every rank must claim rank 0's runs. A rank
/// that refuses has every claim up to and including its own given back, last first, and the word is the ordinary refusal
/// with nothing held; a rank that claims other runs, or a claim that cannot be given back, fences. A group of one rank is
/// one card's import, unchanged.
pub fn map_on_every_rank<R, E: std::fmt::Display>(
    ranks: &mut [R],
    mut map: impl FnMut(usize, &mut R) -> Result<Vec<(u32, usize)>, E>,
    mut give_back: impl FnMut(usize, &mut R) -> Result<(), E>,
) -> RanksMapped<E> {
    let mut first: Option<Vec<(u32, usize)>> = None;
    // the first rank that refused or claimed other runs, and what it answered
    let mut stopped = None;
    for (index, rank) in ranks.iter_mut().enumerate() {
        match map(index, rank) {
            Ok(runs) if first.as_ref().is_none_or(|first| *first == runs) => {
                first.get_or_insert(runs);
            }
            mapped => {
                stopped = Some((index, mapped));
                break;
            }
        }
    }
    let Some((index, mapped)) = stopped else {
        return RanksMapped::Done;
    };
    // every claim through this rank's goes back, last first
    for (back, rank) in ranks.iter_mut().enumerate().take(index + 1).rev() {
        if let Err(error) = give_back(back, rank) {
            return RanksMapped::Fenced(format!(
                "rank {back}'s claim of an image could not be given back: {error}"
            ));
        }
    }
    match mapped {
        Err(error) => RanksMapped::Refused { rank: index, error },
        Ok(_) => RanksMapped::Fenced(format!("rank {index} mapped other blocks than rank 0")),
    }
}

/// **How an asynchronous prefix import began.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Began<M> {
    /// The whole image is enqueued on its cards (their count): the dense engine.
    Copying(usize),
    /// The seat is mapped on every card, its import chain open and its first window enqueued on the
    /// cards it reaches (their count).
    Chained(usize),
    /// Every card mapped the seat (a device's answer before the chain opens).
    Mapped,
    /// Nothing moved: a miss, answered `FAILED` at the move's poll, its reason kept in the move.
    Missed(M),
    /// The pool cannot give the image's blocks now: nothing taken, refused `BUSY` at the enqueue,
    /// the bytes the card's account lacks named.
    NoRoom { bytes_short: u64 },
}

/// **The device's calls the prefix import makes** (slice 3a-5), beside [`TransferWords`].
pub trait PrefixImport: TransferWords {
    /// Refuses a slot outside the workspace's seats.
    ///
    /// # Errors
    /// As above.
    fn admit_seat(&self, slot: u32) -> Result<(), Self::Error>;
    /// Refuses a seat another word holds (a verify waiting, a step in flight).
    ///
    /// # Errors
    /// As above.
    fn admit_not_pending(&self, slot: u32) -> Result<(), Self::Error>;
    /// The seat a windowed import through the staged banks is receiving, if any.
    fn receiving_slot(&self) -> Option<u32>;
    /// Whether any card's seat `slot` holds positions.
    fn seat_holds_positions(&self, slot: u32) -> bool;
    /// The refusal of an import into a seat that holds positions.
    fn seat_held(why: &'static str) -> Self::Error;
    /// Whether the model's imports come in chains of windows.
    fn imports_in_windows(&self) -> bool;
    /// Takes the seat's id, if the workspace's seat lifecycle has not, and answers whether this call did.
    ///
    /// # Errors
    /// The pools' refusal.
    fn ensure_seat(&mut self, slot: u32) -> Result<bool, Self::Error>;
    /// Gives a seat [`Self::ensure_seat`] took back, with its id: it holds nothing.
    fn give_made_seat_back(&mut self, slot: u32);
    /// Reads the image's first bytes into `into` through the regions' host slices, answering the
    /// bytes read.
    fn read_header(&mut self, spans: &[HostSpan], into: &mut [u8]) -> usize;
    /// The miss of an image of positions no layout holds.
    fn miss_no_layout(positions: u64) -> Self::Miss;
    /// The miss of a header that is not this model's.
    fn miss_header(positions: u64) -> Self::Miss;
    /// The miss of an image of another length.
    fn miss_length(image_bytes: u64, expected: Option<u64>, positions: u64) -> Self::Miss;
    /// The miss of a model that shares no prefix.
    fn miss_no_sharing() -> Self::Miss;
    /// The refusal of a pool that cannot give the image's blocks now (`BUSY`, the bytes named).
    fn pools_short(bytes_short: u64) -> Self::Error;
    /// **The whole image's import on the dense engine** (`parts` each card's spans): its seat
    /// selected, the image's fit, the queue, the job enqueued, a refusal given back.
    ///
    /// # Errors
    /// A refusal no miss answers (a seat that cannot be given back fences).
    fn begin_whole_import(
        &mut self,
        slot: u32,
        positions: usize,
        parts: &[Vec<HostSpan>],
        ticket: u64,
    ) -> Result<Began<Self::Miss>, Self::Error>;
    /// **The seat mapped on every card for the image** (the mixed engine): the image's fit on every
    /// card, the room, the split and [`import_across`], answering [`Began::Mapped`], a miss or the
    /// room short.
    ///
    /// # Errors
    /// A room short now (`BUSY`, nothing held) or a fence.
    fn map_import_cards(
        &mut self,
        slot: u32,
        positions: usize,
        parsed: &ImageLayout,
    ) -> Result<Began<Self::Miss>, Self::Error>;
    /// **Every card's job of a window of `slot`'s import chain** (`parts` each card's share, `None`
    /// a card the window does not reach): the cards that began and the first card's refusal; fewer
    /// cards than `parts` with no refusal is a model of no chain.
    fn import_window_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[CardPart],
    ) -> (usize, Option<Self::Error>);
}

fn invalid<E: From<crate::transfer::book::BookRefusal>>(why: &'static str) -> E {
    crate::transfer::book::BookRefusal::Invalid(why).into()
}

/// **Enqueues the window `(offset, window)` of `slot`'s import chain on every card it reaches**,
/// answering the cards given a job; a card that refuses gives up the jobs the cards before it took
/// and refuses.
///
/// # Errors
/// As above, and a seat no chain holds.
pub fn enqueue_chain_window<T: PrefixImport + ?Sized>(
    model: &mut T,
    ticket: u64,
    slot: u32,
    (segments, regions): (&[TransferSegmentRepr], &[u64]),
    (offset, window): (u64, u64),
) -> Result<usize, T::Error> {
    let ranges = model
        .book_ref()
        .imports
        .get(&slot)
        .map(|chain| chain.ranges.clone())
        .ok_or_else(|| invalid::<T::Error>("an import window of a seat no chain holds"))?;
    let (from, bytes) = (
        usize::try_from(offset).map_err(|_| invalid::<T::Error>("an offset past a size"))?,
        usize::try_from(window).map_err(|_| invalid::<T::Error>("a window past a size"))?,
    );
    let parts = ranges
        .iter()
        .map(|range| device_window_part(model, segments, (from, bytes), *range))
        .collect::<Result<Vec<_>, T::Error>>()?;
    let jobs = parts.iter().filter(|part| part.is_some()).count();
    let (begun, mut failed) = model.import_window_cards(ticket, slot, &parts);
    if begun != parts.len() && failed.is_none() {
        failed = Some(invalid("an import chain over a model of no mixed engine"));
    }
    if let Some(refusal) = failed {
        abandon_and_hold(model, ticket, begun, regions);
        return Err(refusal);
    }
    Ok(jobs)
}

/// **Opens `slot`'s import chain** with its first window `(0, window)` enqueued; a card that
/// refuses the window ends the chain, the seat given back empty.
///
/// # Errors
/// The window's refusal.
pub fn open_import_chain<T: PrefixImport + ?Sized>(
    model: &mut T,
    slot: u32,
    ticket: u64,
    chain: ImportChain,
    (segments, regions): (&[TransferSegmentRepr], &[u64]),
) -> Result<usize, T::Error> {
    let window = chain.next;
    model.book().imports.insert(slot, chain);
    match enqueue_chain_window(model, ticket, slot, (segments, regions), (0, window)) {
        Ok(jobs) => {
            if let Some(chain) = model.book().imports.get_mut(&slot) {
                chain.windows.push(ticket);
            }
            Ok(jobs)
        }
        Err(refusal) => {
            let _ = abandon_import_chain(model, slot);
            Err(refusal)
        }
    }
}

/// **The next window of `slot`'s import chain**: enqueued on every card its range reaches, the
/// chain moved on, the window's move recorded. A card that refuses gives the window's jobs up and
/// refuses the word; the chain stands as it stood.
///
/// # Errors
/// As above.
pub fn continue_import_chain<T: PrefixImport + ?Sized>(
    model: &mut T,
    slot: u32,
    ticket: u64,
    (segments, regions): (&[TransferSegmentRepr], Vec<u64>),
    (offset, window): (u64, u64),
) -> Result<(), T::Error> {
    let jobs = enqueue_chain_window(model, ticket, slot, (segments, &regions), (offset, window))?;
    let chain = model
        .book()
        .imports
        .get_mut(&slot)
        .ok_or_else(|| invalid::<T::Error>("an import window of a seat no chain holds"))?;
    chain.next = offset + window;
    chain.windows.push(ticket);
    let (kind, image_bytes, positions) = (
        if chain.seat_image {
            MoveKind::ImportSeat { slot }
        } else {
            MoveKind::ImportPrefix { slot }
        },
        chain.image_bytes,
        chain.positions,
    );
    let mut each = Move::new(
        ticket,
        kind,
        (image_bytes, offset, window),
        (jobs, positions),
        regions,
        0,
    );
    each.chained = true;
    model.book().moves.push(each);
    Ok(())
}

/// **The import's header checked against this model's layout and its room made on every card**:
/// the dense engine's whole image enqueued as one job, or the mixed engine's seat mapped on every
/// card and its import chain opened with its first window, `window` bytes from offset zero.
///
/// # Errors
/// A room short now, a fence, a refusal the device answers.
#[allow(clippy::too_many_arguments)]
pub fn begin_async_import<T: PrefixImport + ?Sized>(
    model: &mut T,
    share: &PrefixShareRepr,
    (image_bytes, window, segments): (u64, u64, &[TransferSegmentRepr]),
    (spans, regions): (&[HostSpan], &[u64]),
    ticket: u64,
) -> Result<Began<T::Miss>, T::Error> {
    let Ok(positions) = usize::try_from(share.positions) else {
        return Ok(Began::Missed(T::miss_no_layout(share.positions)));
    };
    let Some(expected) = model.layout(positions)? else {
        return Ok(Began::Missed(T::miss_no_layout(share.positions)));
    };
    // the header lies in the first window (a window short of the image ends at a page at least)
    let mut first = vec![0_u8; expected.header_bytes().min(window as usize)];
    if model.read_header(spans, &mut first) != first.len() {
        return Ok(Began::Missed(T::miss_header(share.positions)));
    }
    let Some(parsed) = ImageLayout::parse_header(&first).filter(|parsed| parsed.admits(&expected))
    else {
        return Ok(Began::Missed(T::miss_header(share.positions)));
    };
    if parsed.image_bytes() != Some(image_bytes) {
        return Ok(Began::Missed(T::miss_length(
            image_bytes,
            expected.image_bytes(),
            share.positions,
        )));
    }
    let sizes: Vec<usize> = parsed
        .cards
        .iter()
        .map(|card| usize::try_from(card.bytes()).unwrap_or(usize::MAX))
        .collect();
    let ranges = card_ranges(parsed.header_bytes(), &sizes);
    match model.sharing() {
        Some(Sharing::Blocks) => {
            let spans = card_spans(model, segments, image_bytes)?;
            let parts: Vec<_> = ranges
                .iter()
                .map(|range| part_spans(&spans, range.0, range.1))
                .collect();
            model.begin_whole_import(share.slot, positions, &parts, ticket)
        }
        Some(Sharing::Snapshots) => match model.map_import_cards(share.slot, positions, &parsed)? {
            Began::Mapped => {
                let chain = ImportChain {
                    seat_image: false,
                    image_bytes,
                    range: (share.positions, share.handle),
                    next: window,
                    positions: share.positions,
                    ranges,
                    windows: Vec::new(),
                };
                let jobs =
                    open_import_chain(model, share.slot, ticket, chain, (segments, regions))?;
                Ok(Began::Chained(jobs))
            }
            other => Ok(other),
        },
        None => Ok(Began::Missed(T::miss_no_sharing())),
    }
}

/// **`enqueue_import_prefix`**: the image in `segments` into the empty seat the transfer names,
/// under `ticket`, whole or as one window of a chain. The window at offset zero holds the header:
/// there the image is admitted, the cards' room made and every block mapped; each later window
/// starts where the last ended. An image that is not this model's is a move that answers `FAILED`
/// with the seat holding nothing; no room is `BUSY` with nothing taken, the seat's id among it where this word took it; a
/// seat that holds
/// positions, a seat another word holds, a window the chain does not take is refused with no effect.
///
/// # Errors
/// As above.
pub fn enqueue_import_prefix<T: PrefixImport + ?Sized>(
    model: &mut T,
    transfer: &PrefixTransferRepr,
    segments: &[TransferSegmentRepr],
    ticket: u64,
) -> Result<(), T::Error> {
    let share = &transfer.share;
    model.book_ref().admit_ticket(ticket)?;
    let window = model
        .book_ref()
        .import_window(segments, transfer.offset, transfer.image_bytes)?;
    let (spans, regions) = model.book_ref().host_spans(segments, window)?;
    admit_unheld(model, &regions)?;
    model.admit_seat(share.slot)?;
    let step = model.book_ref().import_step(
        share.slot,
        (false, transfer.image_bytes, (share.positions, share.handle)),
        (transfer.offset, window),
    )?;
    if step == ImportChainStep::Continue {
        model.admit_unfenced()?;
        return continue_import_chain(
            model,
            share.slot,
            ticket,
            (segments, regions),
            (transfer.offset, window),
        );
    }
    model.admit_not_pending(share.slot)?;
    if model
        .receiving_slot()
        .is_some_and(|slot| slot == share.slot)
    {
        return Err(crate::transfer::book::BookRefusal::Busy(format!(
            "seat {} is receiving a windowed import",
            share.slot
        ))
        .into());
    }
    if model.seat_holds_positions(share.slot) {
        return Err(T::seat_held(
            "an image is imported into a seat that holds positions",
        ));
    }
    model.admit_unfenced()?;
    // the window rule is the limits' (`imports_in_windows`)
    if window != transfer.image_bytes && !model.imports_in_windows() {
        return Err(invalid(
            "an import window short of its image on a model whose imports are whole",
        ));
    }
    let made = model.ensure_seat(share.slot)?;
    let began = begin_async_import(
        model,
        share,
        (transfer.image_bytes, window, segments),
        (&spans, &regions),
        ticket,
    );
    let began = began.and_then(|began| match began {
        Began::Copying(jobs) => Ok((jobs, None, false)),
        Began::Chained(jobs) => Ok((jobs, None, true)),
        Began::Missed(miss) => Ok((0, Some(miss), false)),
        // a device's answer before the chain opens never reaches here (begin opens the chain); a
        // device that answered it for a whole import is refused, no move recorded with no job
        Began::Mapped => Err(invalid(
            "an import a device mapped with no chain to carry it",
        )),
        // nothing taken, the host's to retry, the bytes the card's account lacks named
        Began::NoRoom { bytes_short } => Err(T::pools_short(bytes_short)),
    });
    let (jobs, miss, chained) = match began {
        Ok(began) => began,
        // **a refused word has no effect**: a seat nobody acquired goes back with its id and its record
        Err(refusal) => {
            if made {
                model.give_made_seat_back(share.slot);
            }
            return Err(refusal);
        }
    };
    let mut each = Move::new(
        ticket,
        MoveKind::ImportPrefix { slot: share.slot },
        (transfer.image_bytes, 0, window),
        (jobs, share.positions),
        regions,
        0,
    );
    each.missed = miss.is_some();
    each.miss = miss;
    each.chained = chained;
    model.book().moves.push(each);
    Ok(())
}
