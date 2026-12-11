// =============================================================================
// File: words.rs
// Description: The transfer engine's enqueue words over a model (ADR-0069 step 3, slices 3a-4 to 3a-7, moved from AMD's plugin/transfer_async.rs): the shared parts every word takes (the held-region check, a card's part of a window's spans), and the prefix export (group 44's enqueue_export_prefix, whole and windowed), every check in AMD's order and every card call the backend's through TransferModel.
// Example: transfer::enqueue_export_prefix(&mut model, &transfer, &segments, ticket)?;
// =============================================================================

//! **What moved, byte for byte**: AMD's `enqueue_export_prefix` (slice 3a-4), `admit_unheld` and
//! `device_window_part`. The handle's scope check is the ABI's own
//! (`PrefixShareRepr::scope_admits`), as AMD's was.

use crate::transfer::book::{BookRefusal, Move, MoveKind};
use crate::transfer::codec::{HostSpan, card_ranges, window_cut};
use crate::transfer::image::ImageLayout;
use crate::transfer::progress::{TransferModel, abandon_and_hold};
use tenta_device::plugin::repr::{PrefixShareRepr, PrefixTransferRepr, TransferSegmentRepr};

/// **How a model's seats share prefixes** (ADR-0052, ADR-0053).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sharing {
    /// Blocks alone: seats that rewind (AMD's dense engine of an unspanned model).
    Blocks,
    /// Blocks and a recurrent snapshot on every card: seats that fold a recurrence (AMD's mixed
    /// engine, on one card or on every rank of an in-process tensor group).
    Snapshots,
}

/// **A prefix handle the model holds** (its group 28 table's row): its blocks, positions, scope,
/// owner and whether it holds a snapshot page on every card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixHeld {
    pub blocks: Vec<u32>,
    pub positions: u64,
    pub scope: u32,
    pub owner: (u64, u64),
    pub snapshot: bool,
}

/// A card's share of a window: its spans and the range of its own part they cover.
pub type CardPart = Option<(Vec<HostSpan>, (usize, usize))>;

/// **Refuses a move naming a region a queue lost uncertainly may still write** (held for good):
/// its header could not be written or read through the region's host slice, so the move is
/// refused before any card's job; a fenced model answers its fence first.
///
/// # Errors
/// The fence, or `BUSY` for a held region.
pub fn admit_unheld<T: TransferModel + ?Sized>(model: &T, regions: &[u64]) -> Result<(), T::Error> {
    match regions
        .iter()
        .find(|region| model.book_ref().held.contains(region))
    {
        Some(region) => {
            model.admit_unfenced()?;
            Err(BookRefusal::Busy(format!(
                "region {region} is held after a transfer queue was lost"
            ))
            .into())
        }
        None => Ok(()),
    }
}

/// **The spans the segments name**, by region: one list for every card (each card's queue resolves
/// a region at its own address, so a card's part is cut from the same spans).
///
/// # Errors
/// The book's refusals of the segments.
pub fn card_spans<T: TransferWords + ?Sized>(
    model: &T,
    segments: &[TransferSegmentRepr],
    image_bytes: u64,
) -> Result<Vec<HostSpan>, T::Error> {
    Ok(model.book_ref().host_spans(segments, image_bytes)?.0)
}

/// **A card's share `[start, end)` of the image a window of it covers** (ABI 55): the window's
/// spans resolved for the card and cut by the codec; `None` for a card the window does not reach,
/// whose spans are not resolved.
///
/// # Errors
/// The book's refusals of the segments.
pub fn device_window_part<T: TransferWords + ?Sized>(
    model: &T,
    segments: &[TransferSegmentRepr],
    (offset, window): (usize, usize),
    range: (usize, usize),
) -> Result<CardPart, T::Error> {
    if window_cut(range, (offset, window)).is_none() {
        return Ok(None);
    }
    let spans = card_spans(model, segments, window as u64)?;
    Ok(crate::transfer::codec::device_window_part(
        &spans,
        (offset, window),
        range,
    ))
}

/// **The device's calls the enqueue words make** (slices 3a-4 to 3a-7), beside [`TransferModel`].
pub trait TransferWords: TransferModel {
    /// Every shared block renamed where a step moved it, before a handle's blocks are read.
    ///
    /// # Errors
    /// The device's refusal.
    fn rename_shared_blocks(&mut self) -> Result<(), Self::Error>;
    /// The prefix handle `handle`, `None` for one the model does not hold.
    fn prefix(&self, handle: u64) -> Option<PrefixHeld>;
    /// The layout this model writes for `positions` positions, `None` for a model that moves no
    /// image.
    ///
    /// # Errors
    /// The device's refusal.
    fn layout(&self, positions: usize) -> Result<Option<ImageLayout>, Self::Error>;
    /// How the model's seats share prefixes, `None` for not at all.
    fn sharing(&self) -> Option<Sharing>;
    /// Each card's drafter positions of `handle`'s snapshot, in rank order; `None` for a model of no
    /// snapshot cards.
    fn snapshot_rings(&mut self, handle: u64) -> Option<Vec<u32>>;
    /// **Each card's drafter part of `handle`'s image**, `(bytes, drafter positions)` in rank order, past the card's state
    /// part (a dense card's whole state part, a mixed card's after its page; [`ImageLayout::admits`], ADR-0054 amendment of
    /// 2026-12-11); `(0, 0)` a card that carries none, and `None` where no card carries one (the default).
    fn drafter_parts(&mut self, _handle: u64) -> Option<Vec<(u64, u32)>> {
        None
    }
    /// The export the group 30 query began through the device's staged road is replaced.
    fn forget_staged(&mut self);
    /// **Every card's job of the export**: `parts` each card's share (`None` a card the window does
    /// not reach), `ranges` each card's part in the image; the cards that began and the first
    /// card's refusal. A refusal answered before any card is asked is the word's.
    ///
    /// # Errors
    /// A model with no card to export from.
    fn export_cards(
        &mut self,
        ticket: u64,
        held: &PrefixHeld,
        handle: u64,
        sharing: Sharing,
        parts: (&[CardPart], &[(usize, usize)]),
    ) -> Result<(usize, Option<Self::Error>), Self::Error>;
    /// **Writes the part of `header` a window covers into the window's host spans**, answering its
    /// bytes.
    ///
    /// # Errors
    /// The device's refusal of a slice, or a header past the spans.
    fn write_header(
        &mut self,
        spans: &[HostSpan],
        header: &[u8],
        window: (usize, usize),
    ) -> Result<u64, Self::Error>;
}

fn refused<E: From<BookRefusal>>(why: &'static str) -> E {
    BookRefusal::Invalid(why).into()
}

/// **`enqueue_export_prefix`**: the whole image of a held handle (group 30's, `image_bytes` its
/// query's answer), or a window of it (ABI 55), into `segments` under `ticket`; the handle stays
/// held until collect. Refused with no effect for a handle this model does not hold or the asker's
/// scope does not admit, an image of another length, or a model that does not transfer: every check
/// is made before anything moves, and the header is written into the host's segment only once every
/// card's job is enqueued.
///
/// # Errors
/// As above, and a card's refusal (its jobs given up first).
pub fn enqueue_export_prefix<T: TransferWords + ?Sized>(
    model: &mut T,
    transfer: &PrefixTransferRepr,
    segments: &[TransferSegmentRepr],
    ticket: u64,
) -> Result<(), T::Error> {
    model.book_ref().admit_ticket(ticket)?;
    let window = model
        .book_ref()
        .export_window(segments, transfer.offset, transfer.image_bytes)?;
    let (spans, regions) = model.book_ref().host_spans(segments, window)?;
    admit_unheld(model, &regions)?;
    let share = &transfer.share;
    model.rename_shared_blocks()?;
    let asking = (share.owner_tenant, share.owner_context);
    let held = model
        .prefix(share.handle)
        .ok_or_else(|| refused("an export of a handle this model does not hold"))?;
    if !PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
        || held.positions != share.positions
    {
        return Err(refused(
            "an export the handle's scope or positions do not admit",
        ));
    }
    let positions =
        usize::try_from(held.positions).map_err(|_| refused::<T::Error>("a handle past a size"))?;
    let mut layout = model
        .layout(positions)?
        .ok_or_else(|| refused("an export of a model that moves no image"))?;
    model.admit_unfenced()?;
    let sharing = model.sharing();
    match sharing {
        Some(Sharing::Blocks) => {}
        Some(Sharing::Snapshots) if held.snapshot => {
            let rings = model
                .snapshot_rings(share.handle)
                .ok_or_else(|| refused("an export of a model that moves no image"))?;
            for (ring, card) in rings.into_iter().zip(layout.cards.iter_mut()) {
                card.ring = ring;
            }
        }
        _ => return Err(refused("an export of a model that moves no image")),
    }
    // each card's drafter part past its state part (a dense card's is its whole state part; a mixed card's follows its
    // page), its positions the handle's ([`ImageLayout::admits`])
    for ((bytes, ring), card) in model
        .drafter_parts(share.handle)
        .unwrap_or_default()
        .into_iter()
        .zip(layout.cards.iter_mut())
    {
        if ring > 0 {
            card.state_bytes += bytes;
            card.ring = ring;
        }
    }
    if layout.image_bytes() != Some(transfer.image_bytes) {
        return Err(refused("an export of another image length"));
    }
    let sizes: Vec<usize> = layout
        .cards
        .iter()
        .map(|card| usize::try_from(card.bytes()).unwrap_or(usize::MAX))
        .collect();
    let ranges = card_ranges(layout.header_bytes(), &sizes);
    let (offset, window_bytes) = (
        usize::try_from(transfer.offset)
            .map_err(|_| refused::<T::Error>("an offset past a size"))?,
        usize::try_from(window).map_err(|_| refused::<T::Error>("a window past a size"))?,
    );
    let parts = ranges
        .iter()
        .map(|range| device_window_part(model, segments, (offset, window_bytes), *range))
        .collect::<Result<Vec<_>, T::Error>>()?;
    // the cards the window reaches, each given a job
    let jobs = parts.iter().filter(|part| part.is_some()).count();
    // every check made: the export the group 30 query began through the staged road is replaced
    model.forget_staged();
    let sharing = sharing.unwrap_or(Sharing::Blocks);
    let (begun, failed) =
        model.export_cards(ticket, &held, share.handle, sharing, (&parts, &ranges))?;
    if let Some(refusal) = failed {
        abandon_and_hold(model, ticket, begun, &regions);
        return Err(refusal);
    }
    // the header's part the window covers goes into the host's segment once the move is the
    // host's: no copy writes there
    let header = match model.write_header(&spans, &layout.header(), (offset, window_bytes)) {
        Ok(header) => header,
        // **a header that cannot be written after the cards began** gives their jobs up, as a card's
        // refusal does: no job runs against a move that is never recorded
        Err(refusal) => {
            abandon_and_hold(model, ticket, begun, &regions);
            return Err(refusal);
        }
    };
    model.book().moves.push(Move::new(
        ticket,
        MoveKind::ExportPrefix {
            handle: share.handle,
        },
        (transfer.image_bytes, transfer.offset, window),
        (jobs, 0),
        regions,
        header,
    ));
    Ok(())
}
