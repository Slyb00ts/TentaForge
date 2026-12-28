// =============================================================================
// File: book.rs
// Description: The transfer engine's book of a model's moves (ABI 54 group 44, windowed since ABI 55 and 60; ADR-0069 step 3, slices 3a-2 and 3a-3, moved from AMD's plugin/transfer_async.rs byte for byte): regions, moves, tickets, the export and import chains, the holds every word asks, the segments' resolution, the header's write and read through HostRegions, the fold of every card's job progress into a move's state, the group 39 record a move hands over once, and the limits fold.
// Example: let mut book = Book::<Refusal>::new(limits); book.admit_ticket(7)?; let (spans, regions) = book.host_spans(&segments, window)?;
// =============================================================================

//! **What the book is.** A model's group 44 state, device-free: the regions the host registered
//! (an id, the host address and the bytes; each card's registration is the device's), the moves
//! in flight under their tickets, the seats an export chain or an import chain holds between
//! windows, and the regions a queue lost uncertainly may still write. A backend's words read and
//! write it; every rule a word asks of it (a ticket in flight, the in-flight bound, a window the
//! chain takes, a seat a move holds) answers here, one source a rule.
//!
//! **Refusals are the backend's own.** The book answers a [`BookRefusal`]: `Invalid` with a fixed
//! sentence (AMD's `MalformedStepPayload`, status `INVALID`) or `Busy` with a formatted one (AMD's
//! `TransferPending`, status `BUSY`, retryable). Every sentence is AMD's as it was, so its group 39
//! records and goldens do not move. A move's miss record is the backend's type `M`.
//!
//! **No `unsafe` here.** The header an export writes and an import reads goes through
//! [`HostRegions::host_slice`] ([`write_header_window`], [`read_regions`]); the device's own
//! `unsafe` backs it.

use crate::device::HostRegions;
use crate::jobs::{JobProgress, JobState};
use crate::place::HostRegionId;
use crate::transfer::codec::{HostSpan, part_spans, window_cut};
use std::collections::{BTreeMap, BTreeSet};
use tenta_device::plugin::Status;
use tenta_device::plugin::repr::{
    TRANSFER_DONE, TRANSFER_FAILED, TRANSFER_KIND_EXPORT, TRANSFER_KIND_IMPORT,
    TRANSFER_MAX_SEGMENTS, TRANSFER_PENDING, TransferAsyncLimitsRepr, TransferSegmentRepr,
    TransferStateRepr,
};

/// **Why the book refused**, with no effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BookRefusal {
    /// A word the book never takes (status `INVALID`): its sentence.
    Invalid(&'static str),
    /// A word the book takes later (status `BUSY`, retryable): its sentence.
    Busy(String),
}

/// **The figures a device states for its book**: the moves a model holds in flight, the windows of
/// one import a seat may have in flight (ABI 60; zero where imports are whole), a region's and a
/// segment's alignment, and the largest segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookLimits {
    pub in_flight: usize,
    pub windows_a_seat: u64,
    pub alignment: u64,
    pub segment_bytes: u64,
}

/// **What a move moves.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    ExportPrefix { handle: u64 },
    ImportPrefix { slot: u32 },
    ExportSeat { slot: u32 },
    ImportSeat { slot: u32 },
}

impl MoveKind {
    /// The kind a `TransferAnswerRepr` names.
    #[must_use]
    pub const fn kind(self) -> u32 {
        match self {
            Self::ExportPrefix { .. } | Self::ExportSeat { .. } => TRANSFER_KIND_EXPORT,
            Self::ImportPrefix { .. } | Self::ImportSeat { .. } => TRANSFER_KIND_IMPORT,
        }
    }

    /// The seat an import moves into, `None` for an export.
    #[must_use]
    pub const fn importing(self) -> Option<u32> {
        match self {
            Self::ImportPrefix { slot } | Self::ImportSeat { slot } => Some(slot),
            Self::ExportPrefix { .. } | Self::ExportSeat { .. } => None,
        }
    }
}

/// **A move in flight**: its ticket, what it moves, the image's bytes and (an import) the positions
/// the seat stands at once it lands, the regions it names, the header bytes the host side moved,
/// and a miss decided at the enqueue (an image that is not this model's: nothing moves, the move
/// answers `FAILED` and collects with nothing to roll back).
#[derive(Clone, Debug)]
pub struct Move<M> {
    pub ticket: u64,
    pub kind: MoveKind,
    pub image_bytes: u64,
    /// The window of the image the move covers (ABI 55): where it starts and its bytes (the whole
    /// image for an import and for a whole export).
    pub offset: u64,
    pub window: u64,
    /// The cards given a job of the move: fewer jobs than this is a lost one, `FAILED`.
    pub jobs: usize,
    pub positions: u64,
    pub regions: Vec<u64>,
    pub header: u64,
    pub missed: bool,
    /// **Why an import missed or failed, noted once** (ABI 42 group 39): a miss decided at the
    /// enqueue carries its reason from there; the poll that first answers the move `FAILED`, or its
    /// collect where no poll did, hands the record to the word's device ([`move_record`]).
    pub miss: Option<M>,
    /// Whether the move's record was handed over (once).
    pub noted: bool,
    /// **A window of an import chain** (ABI 54 group 44, windowed since ABI 60): the seat lands at
    /// the collect of the chain's last window, and a window that does not land ends the chain.
    pub chained: bool,
    /// **A window whose chain ended at an earlier window** (a cancel, a failed window): its copies
    /// waited and given up, it answers `FAILED` and its collect rolls nothing back.
    pub ended: bool,
}

impl<M> Move<M> {
    /// **A move of `kind` over the window `(offset, window)` of an image of `image_bytes`**, its
    /// `jobs` cards, the `positions` an import stands at, the `regions` it names and the `header`
    /// bytes the host side moved; no miss, nothing noted, no chain.
    #[must_use]
    pub const fn new(
        ticket: u64,
        kind: MoveKind,
        (image_bytes, offset, window): (u64, u64, u64),
        (jobs, positions): (usize, u64),
        regions: Vec<u64>,
        header: u64,
    ) -> Self {
        Self {
            ticket,
            kind,
            image_bytes,
            offset,
            window,
            jobs,
            positions,
            regions,
            header,
            missed: false,
            miss: None,
            noted: false,
            chained: false,
            ended: false,
        }
    }
}

/// **The group 39 record an import move hands to its device, once** (ABI 42): at the first word
/// that answers it `FAILED` (its poll, or its collect where no poll did), the miss decided at the
/// enqueue (an image that is not this model's, with its reason), else copies that failed on a card
/// (`copies_failed`, the backend's record of the ticket); nothing for an export, a move still moving
/// or done, a cancel (the host's own) or a window whose chain ended at an earlier window (noted at
/// the window that failed), nor a second time.
pub fn move_record<M: Clone>(
    each: &mut Move<M>,
    state: &TransferStateRepr,
    copies_failed: impl FnOnce(u64) -> M,
) -> Option<M> {
    if each.noted || each.kind.importing().is_none() || state.state != TRANSFER_FAILED {
        return None;
    }
    each.noted = true;
    if let Some(miss) = &each.miss {
        return Some(miss.clone());
    }
    if each.ended || state.code == Status::CANCELLED.0 {
        return None;
    }
    Some(copies_failed(each.ticket))
}

/// **Where a move stands over every card's progress of it** (`progress` a card in rank order, `None`
/// for a card that holds no job of it): `PENDING` while any card's copies are in flight, then
/// `FAILED` (a miss, a cancel or a lost queue) or `DONE`; the second answer is whether the move's
/// jobs must stop on every card now (a card that failed or was cancelled while others still feed:
/// nothing more of the move is fed).
#[must_use]
pub fn fold_state<M>(
    each: &Move<M>,
    progress: &[Option<JobProgress>],
) -> (TransferStateRepr, bool) {
    if each.missed {
        return (
            TransferStateRepr::of(TRANSFER_FAILED, Status::INVALID.0, 0),
            false,
        );
    }
    // a window whose chain ended at an earlier window: its copies were waited and given up
    if each.ended {
        return (
            TransferStateRepr::of(TRANSFER_FAILED, Status::CANCELLED.0, 0),
            false,
        );
    }
    let jobs: Vec<_> = progress.iter().flatten().collect();
    let moved = jobs
        .iter()
        .map(|job| job.bytes_moved)
        .sum::<u64>()
        .saturating_add(each.header)
        .min(each.window);
    // a window no card's part reaches (the header alone) has no job and is done at once
    let failed = jobs.iter().any(|job| job.state == JobState::Failed) || jobs.len() < each.jobs;
    let cancelled = jobs.iter().any(|job| job.state == JobState::Cancelled);
    if jobs.iter().any(|job| job.state == JobState::Pending) {
        return (
            TransferStateRepr::of(TRANSFER_PENDING, 0, moved),
            failed || cancelled,
        );
    }
    if failed {
        return (
            TransferStateRepr::of(TRANSFER_FAILED, Status::DEVICE_LOST.0, moved),
            false,
        );
    }
    if cancelled {
        return (
            TransferStateRepr::of(TRANSFER_FAILED, Status::CANCELLED.0, moved),
            false,
        );
    }
    (TransferStateRepr::of(TRANSFER_DONE, 0, each.window), false)
}

/// **A seat's export chain** (ABI 55): the image its windows lay, and where the next window starts.
/// While it stands the seat is held: its step, prefill, verify, publish and attach words answer
/// `BUSY`, between windows too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatChain {
    pub image_bytes: u64,
    pub start: u64,
    pub len: u64,
    pub next: u64,
}

/// **What a seat export window does to the seat's chain.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportChainStep {
    /// The whole image at once: no chain.
    Whole,
    /// The first window short of the whole: the chain opens.
    Open,
    /// The next window of the chain, starting where the last one ended.
    Continue,
}

/// Whether a window ends short of its image at a point no later window can start at.
fn unaligned_end(offset: u64, window: u64, image_bytes: u64, alignment: u64) -> bool {
    let end = offset.saturating_add(window);
    end < image_bytes && !end.is_multiple_of(alignment)
}

/// **A seat's import chain** (ABI 54 group 44, in windows since ABI 60): what its windows lay (a seat
/// image or a prefix, the image's bytes, and the prefix's positions and handle or the seat range),
/// where the next window starts, the positions the seat stands at once the last window lands, each
/// card's part in the image, and the tickets of its windows not yet collected, in order. A whole
/// import is a chain of one window. While it stands the seat is import-pending, between windows too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportChain {
    pub seat_image: bool,
    pub image_bytes: u64,
    pub range: (u64, u64),
    pub next: u64,
    pub positions: u64,
    pub ranges: Vec<(usize, usize)>,
    pub windows: Vec<u64>,
}

impl ImportChain {
    /// **Whether `ticket` is the chain's window to collect now**: its windows are collected in order,
    /// so a window collected while an earlier one of its chain is in flight is refused.
    #[must_use]
    pub fn collects(&self, ticket: u64) -> bool {
        self.windows.first() == Some(&ticket)
    }
}

/// **What an import window does to the seat's chain.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportChainStep {
    /// The window at offset zero: the chain opens (a whole image is a chain of one window).
    Open,
    /// The next window of the chain, starting where the last one ended.
    Continue,
}

/// **Why a header's write failed.**
#[derive(Debug, PartialEq, Eq)]
pub enum HeaderIo<E> {
    /// The device refused a slice of a region.
    Device(E),
    /// The header runs past the spans.
    PastSpans,
    /// The window's cut of the header runs past it.
    PastHeader,
}

/// **Copies `bytes` into the image at `at`**, through the host's spans: the header an export writes,
/// once every card's job is enqueued and before the move is the host's (no copy writes there).
///
/// # Errors
/// A slice the device refuses, or a header past the spans.
pub fn write_regions<H: HostRegions + ?Sized>(
    regions: &mut H,
    spans: &[HostSpan],
    at: usize,
    bytes: &[u8],
) -> Result<(), HeaderIo<H::Error>> {
    let mut done = 0;
    for span in part_spans(spans, at, at + bytes.len()) {
        let from = bytes
            .get(done..done + span.bytes)
            .ok_or(HeaderIo::PastSpans)?;
        regions
            .host_slice(span.region, span.offset..span.offset + span.bytes as u64)
            .map_err(HeaderIo::Device)?
            .copy_from_slice(from);
        done += span.bytes;
    }
    if done == bytes.len() {
        Ok(())
    } else {
        Err(HeaderIo::PastSpans)
    }
}

/// **Writes the part of `header` a window `[offset, offset + window)` of the image covers** into the
/// window's spans (which begin at the image's `offset`), answering its bytes.
///
/// # Errors
/// As [`write_regions`], and a window's cut past the header.
pub fn write_header_window<H: HostRegions + ?Sized>(
    regions: &mut H,
    spans: &[HostSpan],
    header: &[u8],
    (offset, window): (usize, usize),
) -> Result<u64, HeaderIo<H::Error>> {
    let Some((from, to)) = window_cut((0, header.len()), (offset, window)) else {
        return Ok(0);
    };
    let bytes = header.get(from..to).ok_or(HeaderIo::PastHeader)?;
    write_regions(regions, spans, from - offset, bytes)?;
    Ok((to - from) as u64)
}

/// **Copies the image's bytes at `at` into `into`**, through the host's spans, answering the bytes
/// read: the header an import reads before any copy of it is submitted. A slice the device refuses
/// ends the read short.
pub fn read_regions<H: HostRegions + ?Sized>(
    regions: &mut H,
    spans: &[HostSpan],
    at: usize,
    into: &mut [u8],
) -> usize {
    let mut done = 0;
    for span in part_spans(spans, at, at + into.len()) {
        let Some(to) = into.get_mut(done..done + span.bytes) else {
            break;
        };
        let Ok(from) =
            regions.host_slice(span.region, span.offset..span.offset + span.bytes as u64)
        else {
            break;
        };
        to.copy_from_slice(from);
        done += span.bytes;
    }
    done
}

/// **A registered region as the book holds it**: the host address of its first byte (never
/// dereferenced here) and its bytes; each card's registration is the device's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookRegion {
    pub address: u64,
    pub bytes: u64,
}

/// **A model's regions and moves** (ABI 54 group 44), its miss record `M`.
#[derive(Clone, Debug)]
pub struct Book<M> {
    pub limits: BookLimits,
    pub regions: BTreeMap<u64, BookRegion>,
    pub next_region: u64,
    pub moves: Vec<Move<M>>,
    /// Regions a queue whose retirement was uncertain may still write: never unregistered.
    pub held: BTreeSet<u64>,
    /// **The seats an export chain holds** (ABI 55), by slot.
    pub chains: BTreeMap<u32, SeatChain>,
    /// The seat whose release, retire or truncate is ending its chain now: its hold lets that
    /// word's own admission through.
    pub ending: Option<u32>,
    /// **The seats an import chain holds** (ABI 54 group 44, windowed since ABI 60), by slot.
    pub imports: BTreeMap<u32, ImportChain>,
}

impl<M> Book<M> {
    /// An empty book under the device's figures.
    #[must_use]
    pub const fn new(limits: BookLimits) -> Self {
        Self {
            limits,
            regions: BTreeMap::new(),
            next_region: 0,
            moves: Vec::new(),
            held: BTreeSet::new(),
            chains: BTreeMap::new(),
            ending: None,
            imports: BTreeMap::new(),
        }
    }

    // ---- regions -------------------------------------------------------------------------------

    /// **A region registered on every card**: numbered here, its id answered.
    pub fn add_region(&mut self, address: u64, bytes: u64) -> u64 {
        self.next_region += 1;
        let id = self.next_region;
        self.regions.insert(id, BookRegion { address, bytes });
        id
    }

    /// **Whether `id` may begin to be given back**: `BUSY` while a move names it or a queue lost
    /// uncertainly may still write it, `INVALID` for a region this model never registered.
    ///
    /// # Errors
    /// As above.
    pub fn admit_unregister(&self, id: u64) -> Result<(), BookRefusal> {
        if self.held.contains(&id) || self.moves.iter().any(|each| each.regions.contains(&id)) {
            return Err(BookRefusal::Busy(format!(
                "region {id} is named by a transfer in flight"
            )));
        }
        if !self.regions.contains_key(&id) {
            return Err(BookRefusal::Invalid("a region this model never registered"));
        }
        Ok(())
    }

    /// The bytes every region registered now holds.
    #[must_use]
    pub fn registered(&self) -> u64 {
        self.regions.values().map(|region| region.bytes).sum()
    }

    // ---- holds ---------------------------------------------------------------------------------

    /// Whether a move in flight imports into `slot` (every word naming it answers `BUSY`); a window
    /// whose chain ended earlier moves nothing more into it.
    #[must_use]
    pub fn imports_into(&self, slot: u32) -> bool {
        self.moves
            .iter()
            .any(|each| !each.ended && each.kind.importing() == Some(slot))
    }

    /// **Whether a move is in flight or a chain stands between two of its windows**: what an image is laid out over does not
    /// change under either (a drafter that joins or goes moves the parts of a later window).
    #[must_use]
    pub fn carries(&self) -> bool {
        self.any() || !self.imports.is_empty() || !self.chains.is_empty()
    }

    /// **Refuses a word that would take from `slot` what an import copies into**, while a window of it moves and between two:
    /// the end of a promise (`reserve_seat` of nothing), which every other hold lets by.
    ///
    /// # Errors
    /// `BUSY` for a seat an import holds.
    pub fn admit_not_importing(&self, slot: u32) -> Result<(), BookRefusal> {
        if self.imports_into(slot) || self.import_chain_holds(slot) {
            return Err(Self::named(slot));
        }
        Ok(())
    }

    /// Whether an import chain holds `slot`, between its windows too (ABI 60).
    #[must_use]
    pub fn import_chain_holds(&self, slot: u32) -> bool {
        self.imports.contains_key(&slot)
    }

    /// Whether a move in flight exports `slot` as a seat image.
    #[must_use]
    pub fn exports_seat(&self, slot: u32) -> bool {
        self.moves
            .iter()
            .any(|each| each.kind == MoveKind::ExportSeat { slot })
    }

    /// Whether an export chain holds `slot` between its windows (ABI 55).
    #[must_use]
    pub fn chains_seat(&self, slot: u32) -> bool {
        self.chains.contains_key(&slot)
    }

    /// Whether a move in flight exports the prefix handle `handle` (its drop answers `BUSY`).
    #[must_use]
    pub fn exports_handle(&self, handle: u64) -> bool {
        self.moves
            .iter()
            .any(|each| each.kind == MoveKind::ExportPrefix { handle })
    }

    /// Whether any move is in flight.
    #[must_use]
    pub fn any(&self) -> bool {
        !self.moves.is_empty()
    }

    /// **Refuses a word naming a seat a move holds**: an import-pending seat takes no word, an
    /// export-pending one no word that would change what its copies read.
    ///
    /// # Errors
    /// `BUSY` for a seat a move or a chain holds.
    pub fn admit_not_moving(&self, slot: u32) -> Result<(), BookRefusal> {
        if self.imports_into(slot)
            || self.import_chain_holds(slot)
            || self.exports_seat(slot)
            || (self.chains_seat(slot) && self.ending != Some(slot))
        {
            return Err(Self::named(slot));
        }
        Ok(())
    }

    /// **Refuses a word that ends `slot`'s chain while a window of it moves** (a release, retire or
    /// truncate between windows; the collect that ends it): `BUSY` while an import or a seat export
    /// is in flight.
    ///
    /// # Errors
    /// As above.
    pub fn admit_ending(&self, slot: u32) -> Result<(), BookRefusal> {
        if self.imports_into(slot) || self.exports_seat(slot) {
            return Err(Self::named(slot));
        }
        Ok(())
    }

    fn named(slot: u32) -> BookRefusal {
        BookRefusal::Busy(format!(
            "seat {slot} is named by a transfer in flight; collect it first"
        ))
    }

    /// **A seat export window may begin**: no window of the seat in flight (`BUSY`).
    ///
    /// # Errors
    /// As above.
    pub fn admit_seat_window(&self, slot: u32) -> Result<(), BookRefusal> {
        if self.imports_into(slot) || self.exports_seat(slot) {
            return Err(BookRefusal::Busy(format!(
                "seat {slot} has a transfer in flight; collect it first"
            )));
        }
        Ok(())
    }

    // ---- tickets and windows -------------------------------------------------------------------

    /// **A ticket an enqueue may take**: not one in flight (`INVALID`), and room for one more move
    /// (`BUSY`, retryable).
    ///
    /// # Errors
    /// As above.
    pub fn admit_ticket(&self, ticket: u64) -> Result<(), BookRefusal> {
        if self.moves.iter().any(|each| each.ticket == ticket) {
            return Err(BookRefusal::Invalid(
                "a transfer ticket already in flight on this model",
            ));
        }
        if self.moves.len() >= self.limits.in_flight {
            return Err(BookRefusal::Busy(format!(
                "{} transfers are in flight on this model; collect one first",
                self.limits.in_flight
            )));
        }
        Ok(())
    }

    /// **The collect a move takes now**: `BUSY` while it is pending.
    ///
    /// # Errors
    /// As above.
    pub fn admit_collect(ticket: u64, state: &TransferStateRepr) -> Result<(), BookRefusal> {
        if state.state == TRANSFER_PENDING {
            return Err(BookRefusal::Busy(format!(
                "transfer {ticket} is still moving; poll it until it is done"
            )));
        }
        Ok(())
    }

    /// The move under `ticket`, its index.
    #[must_use]
    pub fn move_at(&self, ticket: u64) -> Option<usize> {
        self.moves.iter().position(|each| each.ticket == ticket)
    }

    /// **The window an export's segments carry** (ABI 55): its offset at the alignment below
    /// `image_bytes`, the segments' bytes between one and the rest of the image.
    ///
    /// # Errors
    /// `INVALID` past those.
    pub fn export_window(
        &self,
        segments: &[TransferSegmentRepr],
        offset: u64,
        image_bytes: u64,
    ) -> Result<u64, BookRefusal> {
        let window = segments
            .iter()
            .try_fold(0_u64, |total, segment| total.checked_add(segment.length))
            .unwrap_or(u64::MAX);
        if !offset.is_multiple_of(self.limits.alignment)
            || offset >= image_bytes
            || window == 0
            || window > image_bytes - offset
        {
            return Err(BookRefusal::Invalid(
                "an export window off the alignment or past its image",
            ));
        }
        Ok(window)
    }

    /// **The window an import's segments carry** (ABI 60): an export window's rule
    /// ([`Self::export_window`]), and its end at the alignment unless it is the image's.
    ///
    /// # Errors
    /// `INVALID` past those.
    pub fn import_window(
        &self,
        segments: &[TransferSegmentRepr],
        offset: u64,
        image_bytes: u64,
    ) -> Result<u64, BookRefusal> {
        let window = self.export_window(segments, offset, image_bytes)?;
        if unaligned_end(offset, window, image_bytes, self.limits.alignment) {
            return Err(BookRefusal::Invalid(
                "an import window that ends short of its image off the alignment",
            ));
        }
        Ok(window)
    }

    /// **Where a seat export window stands against the seat's chain**: a whole image with no chain,
    /// a first window at offset zero short of the whole, or the window that starts where the
    /// chain's last ended over the same image and range; anything else is refused.
    ///
    /// # Errors
    /// `INVALID`, with its sentence.
    pub fn chain_step(
        &self,
        slot: u32,
        (image_bytes, start, len): (u64, u64, u64),
        (offset, window): (u64, u64),
    ) -> Result<ExportChainStep, BookRefusal> {
        chain_step(
            self.chains.get(&slot),
            (image_bytes, start, len),
            (offset, window),
            self.limits.alignment,
        )
        .map_err(BookRefusal::Invalid)
    }

    /// **Where an import window stands against the seat's chain** (`named` the word's `(seat image,
    /// image bytes, range)`): with no chain only a window at offset zero, which opens one; with one,
    /// only the window starting where its last ended over the same image and range, and only while
    /// the seat has fewer than [`BookLimits::windows_a_seat`] windows in flight. A window ending
    /// short of its image off the alignment is refused either way.
    ///
    /// # Errors
    /// `INVALID` for a window the chain never takes, `BUSY` for one past the seat's windows.
    pub fn import_step(
        &self,
        slot: u32,
        named: (bool, u64, (u64, u64)),
        window: (u64, u64),
    ) -> Result<ImportChainStep, BookRefusal> {
        import_step(self.imports.get(&slot), named, window, self.limits)
    }

    // ---- segments ------------------------------------------------------------------------------

    /// **The host's spans the segments name**, in order, each inside its registered region, by
    /// region, and the regions they name. Refused `INVALID` for a segment of no region of this
    /// model, past its region, or empty, and for segments that are not `image_bytes` in all (the
    /// window's bytes for an export window).
    ///
    /// # Errors
    /// As above.
    pub fn host_spans(
        &self,
        segments: &[TransferSegmentRepr],
        image_bytes: u64,
    ) -> Result<(Vec<HostSpan>, Vec<u64>), BookRefusal> {
        let mut spans = Vec::with_capacity(segments.len());
        let regions = self.resolve(segments, image_bytes, |segment, bytes| {
            spans.push(HostSpan {
                region: HostRegionId(segment.region),
                offset: segment.offset,
                bytes,
            });
            Ok(())
        })?;
        Ok((spans, regions))
    }

    /// Every segment checked inside its region and handed to `each` with its bytes, the sum the
    /// image's; the regions named answered.
    fn resolve(
        &self,
        segments: &[TransferSegmentRepr],
        image_bytes: u64,
        mut each: impl FnMut(&TransferSegmentRepr, usize) -> Result<(), BookRefusal>,
    ) -> Result<Vec<u64>, BookRefusal> {
        let malformed = BookRefusal::Invalid;
        if segments.is_empty() || segments.len() as u64 > TRANSFER_MAX_SEGMENTS {
            return Err(malformed(
                "a transfer of no segment or more than a move names",
            ));
        }
        let mut regions = Vec::new();
        let mut total = 0_u64;
        for segment in segments {
            let region = self.regions.get(&segment.region).ok_or(malformed(
                "a transfer segment of a region this model never registered",
            ))?;
            segment
                .offset
                .checked_add(segment.length)
                .filter(|end| *end <= region.bytes && segment.length > 0)
                .ok_or(malformed("a transfer segment past its region"))?;
            let bytes = usize::try_from(segment.length)
                .map_err(|_| malformed("a transfer segment past this host's word"))?;
            each(segment, bytes)?;
            total = total
                .checked_add(segment.length)
                .ok_or(malformed("transfer segments past a size"))?;
            if !regions.contains(&segment.region) {
                regions.push(segment.region);
            }
        }
        if total != image_bytes {
            return Err(malformed(
                "transfer segments that are not the image's bytes",
            ));
        }
        Ok(regions)
    }

    // ---- moves ---------------------------------------------------------------------------------

    /// **The tickets a cancel of the move at `at` stops**: a window of an import chain cancels every
    /// window of its chain in flight; any other move itself; none for a miss or a window whose
    /// chain ended.
    #[must_use]
    pub fn cancel_tickets(&self, at: usize) -> Vec<u64> {
        let Some(each) = self.moves.get(at) else {
            return Vec::new();
        };
        if each.missed || each.ended {
            return Vec::new();
        }
        match each.kind.importing() {
            Some(slot) if each.chained => self
                .imports
                .get(&slot)
                .map_or_else(|| vec![each.ticket], |chain| chain.windows.clone()),
            _ => vec![each.ticket],
        }
    }

    /// **A window collected out of its chain's order** (ABI 60): the seat, the window's offset, and
    /// the chain's first window still to collect, by its ticket and offset (`None` for a chain that
    /// holds none, an offset `None` where that window's move is missing); `None` where the window
    /// is the one to collect now, or no standing chain holds it.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn out_of_order(&self, at: usize) -> Option<(u32, u64, Option<(u64, Option<u64>)>)> {
        let each = self.moves.get(at)?;
        if !each.chained || each.ended {
            return None;
        }
        let slot = each.kind.importing()?;
        let chain = self.imports.get(&slot)?;
        if chain.collects(each.ticket) {
            return None;
        }
        let first = chain.windows.first().copied().map(|first| {
            let offset = self
                .moves
                .iter()
                .find(|other| other.ticket == first)
                .map(|other| other.offset);
            (first, offset)
        });
        Some((slot, each.offset, first))
    }

    /// **Ends `slot`'s import chain in the book**: the chain taken out, every window of it still in
    /// flight marked ended (its copies given up by the caller first), answered with each window's
    /// ticket and the regions it names; `None` for no chain.
    #[allow(clippy::type_complexity)]
    pub fn end_import_chain(&mut self, slot: u32) -> Option<(ImportChain, Vec<(u64, Vec<u64>)>)> {
        let chain = self.imports.remove(&slot)?;
        let windows = chain
            .windows
            .iter()
            .map(|ticket| {
                let regions = self
                    .moves
                    .iter()
                    .find(|each| each.ticket == *ticket)
                    .map(|each| each.regions.clone())
                    .unwrap_or_default();
                (*ticket, regions)
            })
            .collect();
        Some((chain, windows))
    }

    /// **Marks the window `ticket` ended**: its chain ended at an earlier window.
    pub fn mark_ended(&mut self, ticket: u64) {
        if let Some(each) = self.moves.iter_mut().find(|each| each.ticket == ticket) {
            each.ended = true;
        }
    }

    /// **The stretch of a registered region the host bytes `[address, address + bytes)` are**,
    /// `None` where they do not lie whole in one region, or lie in one a lost queue may still
    /// write: what tells a synchronous window word that its buffer is memory the card's copy
    /// engine reaches ([`super::land_export`]). The address is compared, never dereferenced.
    #[must_use]
    pub fn span_of(&self, address: u64, bytes: usize) -> Option<HostSpan> {
        let end = address.checked_add(bytes as u64)?;
        let (&id, region) = self.regions.iter().find(|(_, region)| {
            region.address <= address
                && region
                    .address
                    .checked_add(region.bytes)
                    .is_some_and(|last| end <= last)
        })?;
        (bytes != 0 && !self.held.contains(&id)).then_some(HostSpan {
            region: HostRegionId(id),
            offset: address - region.address,
            bytes,
        })
    }

    /// **The regions a queue lost uncertainly may still write**, held for good.
    pub fn hold(&mut self, regions: &[u64]) {
        self.held.extend(regions.iter().copied());
    }

    // ---- limits --------------------------------------------------------------------------------

    /// **The bytes a model's regions may hold at once**: those `registered` now and the share of
    /// `registrable` (the device's bound less what the process holds, `None` for no bound) one
    /// region's object on each of `cards` cards may still take, whole pages, at least one page so
    /// the answer admits.
    #[must_use]
    pub const fn registered_bytes_most(
        &self,
        registrable: Option<u64>,
        registered: u64,
        cards: u64,
    ) -> u64 {
        registered_bytes_most(self.limits, registrable, registered, cards)
    }

    /// **The limits word** (`get_transfer_async_limits`): the moves in flight, the alignment, the
    /// segments a move names, the bytes a segment and the regions may hold (the regions registered
    /// now and what may still register beside them over `cards` cards), and the windows of an import
    /// a seat may have in flight where `windowed`, 0 otherwise.
    #[must_use]
    pub fn limits_word(
        &self,
        registrable: Option<u64>,
        cards: u64,
        windowed: bool,
    ) -> TransferAsyncLimitsRepr {
        let held = self.registered_bytes_most(registrable, self.registered(), cards);
        TransferAsyncLimitsRepr {
            struct_size: std::mem::size_of::<TransferAsyncLimitsRepr>(),
            max_in_flight: self.limits.in_flight as u64,
            alignment: self.limits.alignment,
            max_segments: TRANSFER_MAX_SEGMENTS,
            max_segment_bytes: self.limits.segment_bytes.min(held),
            max_registered_bytes: held,
            max_import_windows_per_seat: if windowed {
                self.limits.windows_a_seat
            } else {
                0
            },
            reserved: 0,
        }
    }
}

/// [`Book::registered_bytes_most`] over the figures alone.
#[must_use]
pub const fn registered_bytes_most(
    limits: BookLimits,
    registrable: Option<u64>,
    registered: u64,
    cards: u64,
) -> u64 {
    let Some(registrable) = registrable else {
        return limits.segment_bytes;
    };
    let cards = if cards == 0 { 1 } else { cards };
    let most = registered.saturating_add(registrable / cards) & !(limits.alignment - 1);
    if most < limits.alignment {
        limits.alignment
    } else if most > limits.segment_bytes {
        limits.segment_bytes
    } else {
        most
    }
}

/// **Where a seat export window stands against the seat's chain** (`chain` the seat's, if one
/// stands): see [`Book::chain_step`].
///
/// # Errors
/// The sentence of the window's refusal.
pub fn chain_step(
    chain: Option<&SeatChain>,
    (image_bytes, start, len): (u64, u64, u64),
    (offset, window): (u64, u64),
    alignment: u64,
) -> Result<ExportChainStep, &'static str> {
    match chain {
        Some(chain) => {
            if (chain.image_bytes, chain.start, chain.len) != (image_bytes, start, len) {
                Err("a seat window of another image than its chain's")
            } else if offset != chain.next {
                Err("a seat window that does not start where its chain's last ended")
            } else if unaligned_end(offset, window, image_bytes, alignment) {
                Err("a seat window that ends short of its image off the alignment")
            } else {
                Ok(ExportChainStep::Continue)
            }
        }
        None if offset != 0 => Err("a seat window past offset zero with no chain open"),
        None if window == image_bytes => Ok(ExportChainStep::Whole),
        // the next window must start where this one ends, at the alignment
        None if unaligned_end(offset, window, image_bytes, alignment) => {
            Err("a seat window that ends short of its image off the alignment")
        }
        None => Ok(ExportChainStep::Open),
    }
}

/// **Where an import window stands against the seat's chain** (`chain` the seat's, if one
/// stands): see [`Book::import_step`].
///
/// # Errors
/// As [`Book::import_step`].
pub fn import_step(
    chain: Option<&ImportChain>,
    (seat_image, image_bytes, range): (bool, u64, (u64, u64)),
    (offset, window): (u64, u64),
    limits: BookLimits,
) -> Result<ImportChainStep, BookRefusal> {
    let invalid = BookRefusal::Invalid;
    if unaligned_end(offset, window, image_bytes, limits.alignment) {
        return Err(invalid(
            "an import window that ends short of its image off the alignment",
        ));
    }
    match chain {
        None if offset != 0 => Err(invalid(
            "an import window past offset zero with no chain open",
        )),
        None => Ok(ImportChainStep::Open),
        Some(chain)
            if (chain.seat_image, chain.image_bytes, chain.range)
                != (seat_image, image_bytes, range) =>
        {
            Err(invalid(
                "an import window of another image than its chain's",
            ))
        }
        Some(chain) if offset != chain.next => Err(invalid(
            "an import window that does not start where its chain's last ended",
        )),
        Some(chain) if chain.windows.len() as u64 >= limits.windows_a_seat => {
            Err(BookRefusal::Busy(format!(
                "the seat has {} import windows in flight; collect one first",
                limits.windows_a_seat
            )))
        }
        Some(_) => Ok(ImportChainStep::Continue),
    }
}
