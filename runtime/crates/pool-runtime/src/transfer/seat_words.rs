// =============================================================================
// File: seat_words.rs
// Description: The transfer engine's seat words (ADR-0069 step 3, slice 3a-6, moved from AMD's plugin/transfer_async.rs): group 44's enqueue_export_seat (whole or a chain of windows, the seat held between windows), enqueue_import_seat (whole or a chain of windows opened at the first), the end of a seat's export chain by a release, retire or truncate, and every card's job of a seat image's parts, every check in AMD's order and every card call the backend's.
// Example: transfer::enqueue_export_seat(&mut model, &image, &segments, ticket)?;
// =============================================================================

//! **What moved, byte for byte**: AMD's `enqueue_export_seat`, `enqueue_import_seat`,
//! `ending_export_chain` and `enqueue_seat_parts`. **One failure path changed**: a seat export's
//! header write that fails after the cards' jobs began gives them up, as a card's refusal does
//! (the review of slice 3a-4 found the same shape on the prefix export).

use crate::transfer::book::{
    BookRefusal, ExportChainStep, ImportChain, ImportChainStep, Move, MoveKind, SeatChain,
};
use crate::transfer::codec::card_ranges;
use crate::transfer::import::{PrefixImport, continue_import_chain, open_import_chain};
use crate::transfer::progress::{abandon_and_hold, abandon_import_chain, end_export_chain};
use crate::transfer::seat::{
    SEAT_IMAGE_HEADER_BYTES, SeatImageRange, admit_seat_image_range, seat_image_bytes,
    seat_image_end, seat_image_header,
};
use crate::transfer::words::{CardPart, admit_unheld, device_window_part};
use tenta_device::plugin::repr::{SeatImageRepr, TransferSegmentRepr};

/// **What taking a seat image's parts answered** (the first window of a seat import).
#[derive(Debug)]
pub enum SeatTaken<P, M, E> {
    /// Every card took the seat's blocks and record: its part a card.
    Parts(Vec<P>),
    /// A pool could not give: nothing taken, the word's refusal (the host's to retry).
    Short(E),
    /// The image is not this model's for the range: a move that answers `FAILED`, its record.
    Missed(M),
}

/// **The device's calls the seat words make** (slice 3a-6), beside [`PrefixImport`].
pub trait SeatWords: PrefixImport {
    /// A card's part of a seat image.
    type Part;
    /// A part's positions, key/value bytes and state bytes.
    fn part_figures(part: &Self::Part) -> (usize, u64, u64);
    /// Whether `slot` is an acquired seat.
    fn seat_acquired(&self, slot: u32) -> bool;
    /// Every card's part of `slot`'s image now, `None` for a seat that moves as no image now;
    /// `flags` the image's own (`SeatImageRepr::flags`: whether the export carries the drafter's
    /// section, as group 43's does), so both groups write one image for one ask.
    ///
    /// # Errors
    /// The device's refusal.
    fn seat_parts(&mut self, slot: u32, flags: u32)
    -> Result<Option<Vec<Self::Part>>, Self::Error>;
    /// **Every card's job of a seat export window** (`spans` each card's share, `None` a card the
    /// window does not reach): the cards that began and the first card's refusal.
    fn export_seat_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[Self::Part],
        spans: &[CardPart],
    ) -> (usize, Option<Self::Error>);
    /// **Every card takes `slot`'s blocks and record for the image whose header is `first`**.
    ///
    /// # Errors
    /// A refusal no miss answers.
    #[allow(clippy::type_complexity)]
    fn take_seat_parts(
        &mut self,
        slot: u32,
        image: &SeatImageRepr,
        first: &[u8],
    ) -> Result<SeatTaken<Self::Part, Self::Miss, Self::Error>, Self::Error>;
    /// The miss of a seat image whose header the spans cannot hold.
    fn miss_seat_header(len: u64) -> Self::Miss;
    /// Whether this model's seats rewind (a seat image moves by a block-aligned range), a device
    /// fact: `false` for a model whose shape declares a recurrence.
    fn seats_rewind(&self) -> bool;
    /// The miss of a seat image whose range the seat does not take (`seat-image-range`).
    fn miss_seat_range(range: SeatImageRange) -> Self::Miss;
    /// Every card opens `slot`'s import chain over its part.
    ///
    /// # Errors
    /// The first card's refusal.
    fn open_seat_cards(&mut self, slot: u32, parts: &[Self::Part]) -> Result<(), Self::Error>;
}

fn invalid<E: From<BookRefusal>>(why: &'static str) -> E {
    BookRefusal::Invalid(why).into()
}

fn figures<T: SeatWords + ?Sized>(parts: &[T::Part]) -> Vec<(u64, u64)> {
    parts
        .iter()
        .map(|part| {
            let (_, kv, state) = T::part_figures(part);
            (kv, state)
        })
        .collect()
}

/// **Every card's job of a seat image's parts, after the header**: each card's share of the window,
/// a card that refuses giving the earlier cards' jobs up (held where a queue's retirement was
/// uncertain); answers the cards the window reaches.
///
/// # Errors
/// A card's refusal, or a model of no card that moves a seat image.
pub fn enqueue_seat_parts<T: SeatWords + ?Sized>(
    model: &mut T,
    ticket: u64,
    slot: u32,
    parts: &[T::Part],
    (segments, regions): (&[TransferSegmentRepr], &[u64]),
    (offset, window): (u64, u64),
) -> Result<usize, T::Error> {
    let sizes: Vec<usize> = figures::<T>(parts)
        .iter()
        .map(|(kv, state)| (kv + state) as usize)
        .collect();
    let ranges = card_ranges(SEAT_IMAGE_HEADER_BYTES, &sizes);
    let spans = ranges
        .iter()
        .map(|range| {
            device_window_part(model, segments, (offset as usize, window as usize), *range)
        })
        .collect::<Result<Vec<_>, T::Error>>()?;
    let jobs = spans.iter().filter(|spans| spans.is_some()).count();
    let (begun, mut failed) = model.export_seat_cards(ticket, slot, parts, &spans);
    if begun != parts.len() && failed.is_none() {
        failed = Some(invalid("a seat image over a model of no mixed engine"));
    }
    if let Some(refusal) = failed {
        abandon_and_hold(model, ticket, begun, regions);
        return Err(refusal);
    }
    Ok(jobs)
}

/// **`enqueue_export_seat`**: the seat's image (group 43's), or a window of it (ABI 55), into
/// `segments` under `ticket`; the seat is export-pending until collect. A window short of the whole
/// opens the seat's export chain at offset zero, each later window starts where the last ended, and
/// the chain holds the seat between windows. Refused with no effect for a range a seat does not
/// move, an image of another length, a window the chain does not take, or a model that moves no
/// seat image; the header's part the window covers is written once every card's job is enqueued.
///
/// # Errors
/// As above, and a card's refusal (its jobs given up first).
pub fn enqueue_export_seat<T: SeatWords + ?Sized>(
    model: &mut T,
    image: &SeatImageRepr,
    segments: &[TransferSegmentRepr],
    ticket: u64,
) -> Result<(), T::Error> {
    model.book_ref().admit_ticket(ticket)?;
    let window = model
        .book_ref()
        .export_window(segments, image.offset, image.image_bytes)?;
    let (spans, regions) = model.book_ref().host_spans(segments, window)?;
    admit_unheld(model, &regions)?;
    let slot = image.seat.slot;
    if !model.seat_acquired(slot) {
        return Err(invalid("a seat image names a seat nobody acquired"));
    }
    // a seat with a window in flight takes no other; its chain, if one stands, decides
    model.book_ref().admit_seat_window(slot)?;
    let step = model.book_ref().chain_step(
        slot,
        (image.image_bytes, image.start, image.len),
        (image.offset, window),
    )?;
    if step != ExportChainStep::Continue {
        model.admit_not_pending(slot)?;
    }
    model.admit_unfenced()?;
    let parts = model
        .seat_parts(slot, image.flags)?
        .ok_or_else(|| invalid::<T::Error>("a seat that moves as no image now"))?;
    let end = parts.first().map_or(0, |part| T::part_figures(part).0) as u64;
    let figures = figures::<T>(&parts);
    if image.start != 0
        || image.start.checked_add(image.len) != Some(end)
        || seat_image_bytes(&figures) != image.image_bytes
    {
        return Err(invalid("a seat image of another range or length"));
    }
    let jobs = enqueue_seat_parts(
        model,
        ticket,
        slot,
        &parts,
        (segments, &regions),
        (image.offset, window),
    )?;
    let (offset, window_bytes) = (image.offset as usize, window as usize);
    let header = match model.write_header(
        &spans,
        &seat_image_header(image.len, &figures),
        (offset, window_bytes),
    ) {
        Ok(header) => header,
        // **a header that cannot be written after the cards began** gives their jobs up, as a card's
        // refusal does: no job runs against a move that is never recorded
        Err(refusal) => {
            abandon_and_hold(model, ticket, parts.len(), &regions);
            return Err(refusal);
        }
    };
    match step {
        ExportChainStep::Whole => {}
        ExportChainStep::Open => {
            model.book().chains.insert(
                slot,
                SeatChain {
                    image_bytes: image.image_bytes,
                    start: image.start,
                    len: image.len,
                    next: window,
                },
            );
            model.hold_seat_for_export(slot, true);
        }
        ExportChainStep::Continue => {
            if let Some(chain) = model.book().chains.get_mut(&slot) {
                chain.next = image.offset + window;
            }
        }
    }
    model.book().moves.push(Move::new(
        ticket,
        MoveKind::ExportSeat { slot },
        (image.image_bytes, image.offset, window),
        (jobs, 0),
        regions,
        header,
    ));
    Ok(())
}

/// **Runs `word` (a release, retire or truncate of `slot`) as the end of the seat's export chain
/// between windows** (ABI 55, the host's way to abandon one): `BUSY` while a window or an import is
/// in flight; otherwise the word runs its own refusals first, past the chain's hold, and the chain
/// ends only once the word succeeded. **An import chain between its windows** (ABI 60): `admit`, the
/// word's own refusals of the seat as the chain leaves it (empty), runs first, so a refused word has
/// no effect and the chain stands; then the chain ends, the seat given back empty on every card, and
/// the word acts on the empty seat.
///
/// # Errors
/// As above, and the word's own.
pub fn ending_export_chain<T: SeatWords + ?Sized, R>(
    model: &mut T,
    slot: u32,
    admit: impl FnOnce(&T) -> Result<(), T::Error>,
    word: impl FnOnce(&mut T) -> Result<R, T::Error>,
) -> Result<R, T::Error> {
    model.book_ref().admit_ending(slot)?;
    if model.book_ref().import_chain_holds(slot) {
        admit(model)?;
        abandon_import_chain(model, slot)?;
    }
    let chained = model.book_ref().chains_seat(slot);
    model.book().ending = chained.then_some(slot);
    let answered = word(model);
    model.book().ending = None;
    if answered.is_ok() && chained {
        end_export_chain(model, slot)?;
    }
    answered
}

/// **`enqueue_import_seat`**: the image in `segments` into the acquired, empty seat under `ticket`,
/// whole or as one window of a chain: the window at offset zero holds the header, and there every
/// card takes the seat's blocks and record and opens the seat's import chain; each later window
/// starts where the last ended. An image that is not this model's for the range, or whose range
/// the seat does not take ([`admit_seat_image_range`]), is a move that answers `FAILED` with nothing
/// taken; a pool that cannot give is refused with nothing taken; a
/// window the chain does not take is refused with no effect, the chain standing.
///
/// # Errors
/// As above.
pub fn enqueue_import_seat<T: SeatWords + ?Sized>(
    model: &mut T,
    image: &SeatImageRepr,
    segments: &[TransferSegmentRepr],
    ticket: u64,
) -> Result<(), T::Error> {
    model.book_ref().admit_ticket(ticket)?;
    let window = model
        .book_ref()
        .import_window(segments, image.offset, image.image_bytes)?;
    let (spans, regions) = model.book_ref().host_spans(segments, window)?;
    admit_unheld(model, &regions)?;
    let slot = image.seat.slot;
    if !model.seat_acquired(slot) {
        return Err(invalid("a seat image names a seat nobody acquired"));
    }
    let step = model.book_ref().import_step(
        slot,
        (true, image.image_bytes, (image.start, image.len)),
        (image.offset, window),
    )?;
    if step == ImportChainStep::Continue {
        model.admit_unfenced()?;
        return continue_import_chain(
            model,
            slot,
            ticket,
            (segments, regions),
            (image.offset, window),
        );
    }
    model.admit_not_pending(slot)?;
    model.admit_unfenced()?;
    let mut first = vec![0_u8; SEAT_IMAGE_HEADER_BYTES];
    let taken = if model.read_header(&spans, &mut first) == first.len() {
        // the range is admitted before any card takes anything (a header of no magic is the
        // take's own miss)
        let range = seat_image_end(&first).map_or(Ok(()), |end| {
            admit_seat_image_range(end, (image.start, image.len), model.seats_rewind())
        });
        match range {
            Ok(()) => model.take_seat_parts(slot, image, &first)?,
            Err(range) => SeatTaken::Missed(T::miss_seat_range(range)),
        }
    } else {
        SeatTaken::Missed(T::miss_seat_header(image.len))
    };
    let mut positions = 0;
    let mut jobs = 0;
    let miss = match taken {
        SeatTaken::Parts(parts) => {
            positions = parts.first().map_or(0, |part| T::part_figures(part).0) as u64;
            // every card's chain opens over its part (its copies after the take's plans), then the
            // first window goes
            let opened = model.open_seat_cards(slot, &parts);
            let sizes: Vec<usize> = figures::<T>(&parts)
                .iter()
                .map(|(kv, state)| (kv + state) as usize)
                .collect();
            let chain = ImportChain {
                seat_image: true,
                image_bytes: image.image_bytes,
                range: (image.start, image.len),
                next: window,
                positions,
                ranges: card_ranges(SEAT_IMAGE_HEADER_BYTES, &sizes),
                windows: Vec::new(),
            };
            if let Err(refusal) = opened {
                // the take goes back; the seat keeps its promise
                model.book().imports.insert(slot, chain);
                let _ = abandon_import_chain(model, slot);
                return Err(refusal);
            }
            jobs = open_import_chain(model, slot, ticket, chain, (segments, &regions))?;
            None
        }
        // a pool that could not give: nothing taken, the host's to retry
        SeatTaken::Short(refusal) => return Err(refusal),
        SeatTaken::Missed(miss) => Some(miss),
    };
    let missed = miss.is_some();
    let mut each = Move::new(
        ticket,
        MoveKind::ImportSeat { slot },
        (image.image_bytes, 0, window),
        (jobs, positions),
        regions,
        0,
    );
    each.missed = missed;
    each.miss = miss;
    each.chained = !missed;
    model.book().moves.push(each);
    Ok(())
}
