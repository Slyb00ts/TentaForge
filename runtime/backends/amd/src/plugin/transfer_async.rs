// =============================================================================
// File: transfer_async.rs
// Description: ABI 54 group 44 on AMD (ADR-0013 amendment of 2026-11-17, the async tier-move
//              design's A1): host regions registered on every card of a model, and prefix and seat
//              images moved straight between the cards and those regions by each card's copy
//              engine, enqueued, advanced by any word, polled, cancelled and collected. The book of
//              moves, tickets, chains and holds is the shared crate's (ADR-0069 step 3, slices 3a-2
//              and 3a-3, `tenta_pool_runtime::transfer::Book`); the cards' registrations and every
//              card call stay AMD's.
// Example: let id = model.register_region(region)?; model.enqueue_export_prefix(&transfer, &segments, 7)?;
// =============================================================================

//! **A region** is host memory the host allocated and keeps (whole 4 KiB pages): registered on
//! every card of the model as user pages (`USERPTR`, [`MemoryBuffer::register_host_pages`]) until
//! it is unregistered, never cached by address. **A move** is a whole image over the segments the
//! host names, laid end to end: the header the host side writes or reads through the region's host
//! slice ([`AmdRegions`]), then each card's part, which that card's copy engine moves straight
//! between the part's blocks, its store blocks and its state record (or a held snapshot page) and
//! the segments, with no staging and no bank
//! ([`crate::kernels::transfer::CardTransfer::enqueue_job`]). One ticket covers every card.
//!
//! **The book is shared** (`tenta_pool_runtime::transfer::Book`): the regions' ids, host addresses
//! and bytes, the moves in flight, the export and import chains, the held regions, the in-flight
//! bound and every hold a word asks, the segments' resolution, the fold of every card's progress
//! into a move's state and the group 39 record a move hands over once. Its refusals convert to
//! AMD's byte for byte ([`From<BookRefusal>`]: `INVALID` the `MalformedStepPayload` sentence, `BUSY`
//! the `TransferPending` one). What stays here: each card's registration and its retirement, and
//! every card call (the per-card jobs, the take and map of an import, the landing, the roll-back).
//!
//! **What runs beside a move.** An export reads frozen blocks and a held page no word writes, and
//! its handle cannot be dropped while it is in flight; an import writes the blocks and the state of
//! an import-pending seat, which every word naming it refuses `BUSY`; a seat export reads a seat
//! whose step, prefill, verify, truncate and release words are refused `BUSY`. So the other seats'
//! steps run beside the copies; a word that moves blocks (a spill to the host store, a relocation)
//! lands every copy first (`order_before_block_moves`). No word waits on a move otherwise: every
//! word of the model advances them (`LoadedModel::settle_in_flight`), reading each completion once
//! and submitting what the ring takes.
//!
//! **A failure.** A card whose copy queue fails gives it up; the move fails on every card, the other
//! cards stop feeding, and the collect rolls back once nothing is in flight: an import's seat is
//! cut to nothing on every card, an export's handle is as it was. A queue whose retirement was
//! uncertain (ADR-0032) holds what its copies named: the model is fenced by name, the importing
//! seat keeps its blocks and the regions stay registered, all charged and out of reuse.

use std::ptr::NonNull;

use super::error::{AmdPluginRefusal, AmdPluginResult};
use super::resident::{LoadedModel, ResidentEngine};
use crate::kernels::transfer::{CopyDirection, HostSpan, ImagePiece};
use crate::memory::MemoryBuffer;
use tenta_device::plugin::repr::{
    PrefixTransferRepr, SeatImageRepr, TransferAnswerRepr, TransferAsyncLimitsRepr,
    TransferSegmentRepr, TransferStateRepr,
};
use tenta_pool_runtime::transfer::{
    Began, Book, BookLimits, BookRefusal, BookRegion, HeaderIo, ImportChain, MoveKind,
    read_regions, registered_bytes_most, write_header_window,
};

/// **The alignment of a region's address and length**: a host page. KFD registers user pages
/// (`USERPTR`) at page granularity, and the host's regions are whole 4 KiB pages.
pub(crate) const TRANSFER_ALIGNMENT: u64 = 4096;
/// **Moves a model holds in flight at once**: eight. A card's copy engine runs every move in
/// submission order on one queue; nothing of a card grows with the moves in flight but its job list
/// (a `Vec`) and the copies the SDMA ring takes, whose room is the ring's backpressure (a submission
/// that finds the ring full waits for the engine to read on), every submission fenced by one
/// monotonic word; the regions a move names are the host's, registered before it. So eight moves in
/// flight are a deeper queue, nothing more (card test: eight across three seats, exports and imports,
/// every one landing).
pub(crate) const TRANSFER_IN_FLIGHT: usize = 8;
/// **The windows of one import a seat may have in flight** (ABI 60): half the model's moves, so the
/// copy engine moves several windows while the host reads the next, and one seat's chain always leaves
/// [`TRANSFER_IN_FLIGHT`] less this for every other move. Fairness between chains is the host's
/// (it schedules them).
pub(crate) const IMPORT_WINDOWS_PER_SEAT: u64 = 4;
/// **The largest segment: no bound of the backend's own**, the largest whole number of pages a
/// `u64` holds. A segment is cut into copy packets of at most 1 GiB (`COPY_BYTES_MOST`) and at its
/// edges, so its length costs packets and nothing else, and it lies inside one region the kernel
/// registered whole.
pub(crate) const TRANSFER_SEGMENT_BYTES: u64 = !(TRANSFER_ALIGNMENT - 1);

/// **AMD's figures for the shared book**: the four constants above.
const BOOK_LIMITS: BookLimits = BookLimits {
    in_flight: TRANSFER_IN_FLIGHT,
    windows_a_seat: IMPORT_WINDOWS_PER_SEAT,
    alignment: TRANSFER_ALIGNMENT,
    segment_bytes: TRANSFER_SEGMENT_BYTES,
};

/// **The book's refusals are AMD's own, byte for byte**: a word the book never takes is the
/// `MalformedStepPayload` sentence (`INVALID`), one it takes later the `TransferPending` one
/// (`BUSY`, retryable), each sentence the one AMD's book answered when it was AMD's.
impl From<BookRefusal> for AmdPluginRefusal {
    fn from(refusal: BookRefusal) -> Self {
        match refusal {
            BookRefusal::Invalid(why) => Self::MalformedStepPayload(why),
            BookRefusal::Busy(why) => Self::TransferPending(why),
        }
    }
}

/// **A header's write refused**: the device's slice refusal as it is; the header past its spans
/// as the `io::Error` AMD's write answered; a window's cut past the header as its sentence.
fn header_refusal(error: HeaderIo<AmdPluginRefusal>) -> AmdPluginRefusal {
    match error {
        HeaderIo::Device(refusal) => refusal,
        HeaderIo::PastSpans => {
            super::error::device_refusal(&std::io::Error::other("a header past its spans"))
        }
        HeaderIo::PastHeader => {
            AmdPluginRefusal::MalformedStepPayload("a header window past the header")
        }
    }
}

/// **A registered region's registration on each card**: one `MemoryBuffer` a card that transfers,
/// in rank order (the book holds the region's id, host address and bytes). **A region the backend
/// lent** (ABI 76): its one `GTT` allocation, on the first card, mapped into every other card of the
/// model at the same address (`peers`).
#[derive(Debug)]
struct RegionCards {
    cards: Vec<MemoryBuffer>,
    /// The address each card that transfers reads the region at, in rank order.
    card_vas: Vec<u64>,
    /// **The cards a lent region's allocation is mapped into past its own** (ABI 76), unmapped at its
    /// give-back before the allocation retires.
    peers: Vec<crate::submit::NativeContext>,
    /// **Whether the region is the backend's memory lent to the host** (ABI 76): never given back but
    /// by its unregister, so a released model keeps it mapped for the process (the host may still
    /// hold it as a reader).
    lent: bool,
    /// **A registration given back and not retired yet** (A1 review M4): each card's retention owner
    /// and the card address its unit sits at. The region answers `BUSY` to its unregister until every
    /// one has retired, so the host never unmaps pages a card still maps.
    retiring: Vec<(
        std::sync::Arc<crate::memory::retention::AllocationRetention>,
        u64,
    )>,
}

// SAFETY: the argument `unsafe impl Send for ResidentEngine` makes for a mapped KFD allocation —
// the registration, the KFD handle and the file descriptors behind it belong to the process, not to
// the thread that made them; the host pages are the host's, reached only by the model's words, which
// the executor's one lock serialises.
unsafe impl Send for RegionCards {}

impl Drop for RegionCards {
    fn drop(&mut self) {
        // **a lent region outlives its model** (ABI 76): the host frees no lent memory and gives it
        // back only through its unregister, which a released model can no longer answer. The adapter
        // gives every lent region back before the model's last workspace goes and refuses that
        // release while anything still holds one, so a region reaches this drop only where its
        // give-back was held for good (a peer's unmap that was not certain) or the host broke the
        // contract: the allocation is kept for the process, never unmapped, never retired.
        if self.lent {
            for card in self.cards.drain(..) {
                std::mem::forget(card);
            }
        }
    }
}

/// **A model's regions and moves** (ABI 54 group 44): the shared book, and each region's
/// registration on the cards.
#[derive(Debug)]
pub(crate) struct AsyncTransfers {
    book: Book<AmdPluginRefusal>,
    cards: std::collections::BTreeMap<u64, RegionCards>,
}

impl Default for AsyncTransfers {
    fn default() -> Self {
        Self {
            book: Book::new(BOOK_LIMITS),
            cards: std::collections::BTreeMap::new(),
        }
    }
}

impl AsyncTransfers {
    /// Whether a move in flight exports the prefix handle `handle` (its drop answers `BUSY`).
    #[must_use]
    pub(crate) fn exports_handle(&self, handle: u64) -> bool {
        self.book.exports_handle(handle)
    }

    /// Whether any move is in flight.
    #[must_use]
    pub(crate) fn any(&self) -> bool {
        self.book.any()
    }

    /// Whether a move is in flight or a chain stands between two of its windows.
    pub(crate) fn carries(&self) -> bool {
        self.book.carries()
    }

    /// **The stretch of a registered region the host bytes `[address, address + bytes)` are**
    /// (`Book::span_of`), `None` where they lie whole in no region the cards may write (one whose
    /// card registrations were given back is none: its unregister is waiting for them to retire):
    /// what a synchronous export window asks before its cards copy straight into it.
    #[must_use]
    pub(crate) fn span_of(&self, address: u64, bytes: usize) -> Option<HostSpan> {
        self.book.span_of(address, bytes).filter(|span| {
            self.cards
                .get(&span.region.0)
                .is_some_and(|held| !held.cards.is_empty())
        })
    }

    /// **Holds `region` for good** (`Book::hold`): a card's queue went without a certain
    /// retirement under a copy that named it, and may still write it.
    pub(crate) fn hold_region(&mut self, region: u64) {
        self.book.hold(&[region]);
    }

    /// **The address card `card` reads byte `offset` of region `region` at**: that card's
    /// registration's own ([`region_card_address`]), `None` for a region or card that does not map it.
    fn card_address(&self, card: usize, region: u64, offset: u64) -> Option<u64> {
        let held: &BookRegion = self.book.regions.get(&region)?;
        let bytes = held.bytes;
        region_card_address(
            bytes,
            self.cards
                .get(&region)
                .and_then(|cards| cards.card_vas.get(card))
                .copied(),
            offset,
        )
    }
}

/// **Writes the part of `header` a window covers into the window's host spans**, through this
/// model's regions' host slices, answering its bytes.
fn write_header(
    model: &mut LoadedModel,
    spans: &[HostSpan],
    header: &[u8],
    window: (usize, usize),
) -> AmdPluginResult<u64> {
    write_header_window(&mut AmdRegions::new(model), spans, header, window).map_err(header_refusal)
}

/// **Reads the image's first bytes into `into`** through this model's regions' host slices,
/// answering the bytes read: the header an import reads before any copy of it is submitted.
fn read_header(model: &mut LoadedModel, spans: &[HostSpan], into: &mut [u8]) -> usize {
    read_regions(&mut AmdRegions::new(model), spans, 0, into)
}

impl ResidentEngine {
    /// **The cards this engine moves images with**, in rank order: its own one, every card of an engine over several
    /// (NemoChonk Nano), none for an engine that moves no image.
    fn transfer_contexts(&self) -> Vec<crate::submit::NativeContext> {
        match self {
            Self::Mixed(engine) => vec![engine.transfer_context()],
            Self::Dense(engine) => vec![engine.transfer_context()],
            Self::Nano(pair) => pair.image_contexts().collect(),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) => Vec::new(),
        }
    }

    /// The copy engine of each of [`Self::transfer_contexts`].
    fn card_transfers(&mut self) -> Vec<&mut crate::kernels::transfer::CardTransfer> {
        match self {
            Self::Mixed(engine) => vec![engine.card_transfer()],
            Self::Dense(engine) => vec![engine.card_transfer()],
            Self::Nano(pair) => pair.image_transfers().collect(),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) => Vec::new(),
        }
    }
}

impl LoadedModel {
    /// Every card's copy engine of this model, in rank order.
    fn card_transfers(&mut self) -> Vec<&mut crate::kernels::transfer::CardTransfer> {
        self.transfer_cards()
            .into_iter()
            .flat_map(ResidentEngine::card_transfers)
            .collect()
    }

    /// Every card's engine of this model, in rank order.
    fn transfer_cards(&mut self) -> Vec<&mut ResidentEngine> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .collect()
    }

    // ---- regions -------------------------------------------------------------------------------

    /// **`register_region`**: the `bytes` at `address` (whole pages at a page boundary) registered
    /// on every card of this model that transfers, answering its id. A refusal registers nothing
    /// anywhere.
    ///
    /// # Safety
    ///
    /// The region is the caller's readable, writable memory, and stays mapped, and is neither freed nor remapped, until [`Self::unregister_region`]
    /// answered `OK` for its id (the ABI's region rule): the cards' copy engines write and read it
    /// past this call.
    pub unsafe fn register_region(
        &mut self,
        address: NonNull<u8>,
        bytes: u64,
    ) -> AmdPluginResult<u64> {
        // SAFETY: this function's own contract is the grant's
        let grant = unsafe { AmdRegionGrant::new(address, bytes) }.ok_or(
            AmdPluginRefusal::MalformedStepPayload(
                "a region that is not whole pages at a page boundary",
            ),
        )?;
        tenta_pool_runtime::transfer::register_region(self, &grant)
    }

    /// **`unregister_region`**: the region's registration given back on every card, answering `OK`
    /// only once every card has retired it (UNMAP and FREE through its retention owner, which needs
    /// the card quiescent, ADR-0032), so the host may unmap the pages at once. `BUSY` (retryable)
    /// while a move names the region or a card still has a transfer job pending, while a card is not
    /// quiescent, and while a registration given back has not retired yet; for good once a queue
    /// whose retirement was uncertain may still write it.
    pub fn unregister_region(&mut self, id: u64) -> AmdPluginResult<()> {
        tenta_pool_runtime::transfer::unregister_region(self, id)
    }

    // ---- moves ---------------------------------------------------------------------------------

    /// **`enqueue_export_prefix`**: the whole image of a held handle (group 30's, `image_bytes` its
    /// query's answer) into `segments` under `ticket`. The handle stays held until collect.
    /// Refused with no effect for a handle this model does not hold or the asker's scope does not
    /// admit, an image of another length, or a model that does not transfer: every check is made
    /// before anything moves, and the header is written into the host's segment only once every
    /// card's job is enqueued.
    pub fn enqueue_export_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AmdPluginResult<()> {
        tenta_pool_runtime::transfer::enqueue_export_prefix(self, transfer, segments, ticket)
    }

    /// **`enqueue_import_prefix`**: the image in `segments` into the empty seat the transfer names,
    /// under `ticket`, whole or (ABI 60, the mixed engine) as one window of a chain. **The window at
    /// offset zero** holds the header: there the image is admitted, the cards' room made and split,
    /// and every block, store slot, state record and drafter ring of the seat mapped, so the seat is
    /// import-pending from then on, its blocks charged; each later window starts where the last
    /// ended and writes its range of the image where the first window planned it. The seat stands at
    /// the image's positions at the collect of the window reaching the image's end. An image that is
    /// not this model's for the positions is a move that answers `FAILED` with the seat holding
    /// nothing (group 30's miss); no room is `BUSY` with nothing taken; a seat that holds positions,
    /// a seat another word holds, a window the chain does not take (a gap, a reorder, another image)
    /// is refused with no effect, the chain standing. The dense engine's imports are whole.
    pub fn enqueue_import_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AmdPluginResult<()> {
        tenta_pool_runtime::transfer::enqueue_import_prefix(self, transfer, segments, ticket)
    }

    /// **`enqueue_export_seat`**: the seat's image (group 43's, `image_bytes` its query's answer),
    /// or a window of it (ABI 55), into `segments` under `ticket`; the seat is export-pending until
    /// collect. **A window short of the whole opens the seat's export chain** at offset zero, and each
    /// later window starts where the last ended, over the same image and range; the chain holds the
    /// seat between windows (`admit_not_moving`) and ends at the collect of the window reaching the
    /// image's end, at a failed or cancelled window's collect, or at a release, retire or truncate
    /// between windows. Refused with no effect for a range a hybrid seat does not move, an image of
    /// another length, a window the chain does not take, or a model that moves no seat image; the
    /// header's part the window covers is written once every card's job is enqueued.
    pub fn enqueue_export_seat(
        &mut self,
        image: &SeatImageRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AmdPluginResult<()> {
        tenta_pool_runtime::transfer::enqueue_export_seat(self, image, segments, ticket)
    }

    /// **Every card holds `slot` for its export chain, or lets it go**: no spill chooses its blocks
    /// between windows (a later window reads them where they lie on the card).
    fn hold_seat_for_export(&mut self, slot: u32, held: bool) {
        for card in self.image_cards().into_iter().flatten() {
            card.hold_seat_for_export(slot as usize, held);
        }
    }

    /// **Runs `word` (a release, retire or truncate of `slot`) as the end of the seat's export chain
    /// between windows** (ABI 55, the host's way to abandon one): `BUSY` while a window or an import
    /// is in flight; otherwise the word runs its own refusals first, past the chain's hold, and the
    /// chain ends only once the word succeeded, so a refused word has no effect. **An import chain
    /// between its windows** (ABI 60): `admit`, the word's own refusals of the seat as the chain
    /// leaves it (empty), runs first, so a refused word has no effect and the chain stands; then the
    /// chain ends, the seat given back empty on every card, and the word acts on the empty seat.
    pub(crate) fn ending_export_chain<T>(
        &mut self,
        slot: u32,
        admit: impl FnOnce(&Self) -> AmdPluginResult<()>,
        word: impl FnOnce(&mut Self) -> AmdPluginResult<T>,
    ) -> AmdPluginResult<T> {
        tenta_pool_runtime::transfer::ending_export_chain(self, slot, admit, word)
    }

    /// **`enqueue_import_seat`**: the image in `segments` into the acquired, empty seat under
    /// `ticket`, whole or (ABI 60) as one window of a chain: the window at offset zero holds the header,
    /// and there every card takes the seat's blocks and record and opens the seat's import chain; each
    /// later window starts where the last ended; the seat is import-pending from the first window to
    /// the collect of the last, where it stands at the range's end. An image that is not this model's
    /// for the range, or one a card can never hold (asked of every card before any takes, record
    /// `OTHER` `import-never-fits: ..`), is a move that answers `FAILED` with nothing taken (landed
    /// 0); a pool that cannot give is
    /// refused `BUSY` (retryable) with nothing taken; a window the chain does not take is refused with
    /// no effect, the chain standing.
    pub fn enqueue_import_seat(
        &mut self,
        image: &SeatImageRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AmdPluginResult<()> {
        tenta_pool_runtime::transfer::enqueue_import_seat(self, image, segments, ticket)
    }

    // ---- progress ------------------------------------------------------------------------------

    /// **Moves every transfer of this model on without waiting**: each card's completions read
    /// once, what its ring takes submitted. What every word of the model does first; nothing any
    /// other word sees changes.
    pub(crate) fn advance_transfers(&mut self) {
        tenta_pool_runtime::transfer::advance(self);
    }

    /// **`ticket`'s jobs stop on every card as a failed window's would**, nothing else of its chain
    /// touched (a card test's stand-in for one window's copy failing while later windows are in
    /// flight): its collect then answers it undone.
    #[cfg(test)]
    pub(crate) fn fail_window_for_a_test(&mut self, ticket: u64) {
        for transfer in self.card_transfers() {
            transfer.cancel_job(ticket);
        }
    }

    /// Whether no card of this model has a job of a move pending (a bank's copy is none:
    /// `CardTransfer::moves_idle`).
    #[cfg(test)]
    pub(crate) fn transfer_jobs_idle(&mut self) -> bool {
        self.card_transfers()
            .into_iter()
            .all(|transfer| transfer.moves_idle())
    }

    /// Whether a card of this model lost its copy queue without a certain retirement.
    pub(super) fn transfer_uncertain(&mut self) -> bool {
        tenta_pool_runtime::transfer::uncertain(self)
    }

    /// **`poll_transfer`**: the move advanced (every card's completions read, what the rings take
    /// submitted) and where it stands; nothing any other word sees changes. **Beside it the group 39
    /// record the poll hands the model's device** ([`move_record`]): an import's miss or failure, at
    /// the first poll that answers it `FAILED`.
    pub fn poll_transfer(
        &mut self,
        ticket: u64,
    ) -> AmdPluginResult<(TransferStateRepr, Option<AmdPluginRefusal>)> {
        tenta_pool_runtime::transfer::poll(self, ticket)
    }

    /// **`cancel_transfer`**: no more of the move is fed on any card; what was submitted drains,
    /// and the move then answers `FAILED`.
    ///
    /// **A window of an import chain** (ABI 60) cancels every window of its chain in flight: the
    /// chain ends at the first of their collects, the seat given back empty.
    pub fn cancel_transfer(&mut self, ticket: u64) -> AmdPluginResult<()> {
        tenta_pool_runtime::transfer::cancel(self, ticket)
    }

    /// **`collect_transfer`**: retires a move that is no longer pending (`BUSY` while it is) and
    /// answers what it did. A done export's segments hold the image; a done import's seat stands at
    /// the image's positions as after group 30's or 43's import; a failed or cancelled move answers
    /// `landed` 0 with an import's seat cut to nothing on every card. A card whose queue was lost
    /// without a certain retirement fences the model by name and holds what the move named.
    ///
    /// **A window of an import chain** (ABI 60) is collected in order (refused while an earlier window
    /// of its chain is uncollected): one short of the image's end answers `landed` 1 with no positions,
    /// the last one lands the seat at the image's positions, and one that did not land ends the chain
    /// with the seat given back empty on every card.
    ///
    /// **Beside the answer the group 39 record of an import that did not land**, where no poll
    /// handed it over ([`move_record`]); copies that landed into a seat the cards could not stand at
    /// the image are named too ([`super::import_miss::not_landed`]).
    pub fn collect_transfer(
        &mut self,
        ticket: u64,
    ) -> AmdPluginResult<(TransferAnswerRepr, Option<AmdPluginRefusal>)> {
        tenta_pool_runtime::transfer::collect(self, ticket)
    }

    /// **`get_transfer_async_limits`**: the moves in flight a model takes, the page alignment of a
    /// region, the segments a move names and the bytes a segment and the regions may hold.
    ///
    /// **The bytes the regions may hold** are KFD's bound of every object's system memory
    /// ([`crate::memory::system_bound`]: 15/16 of `MemTotal`) less what this process's KFD objects
    /// hold that are not this model's regions, over the cards a region registers on (one object a
    /// card): the regions registered now and what may still register beside them, read at each call.
    /// A segment lies inside one region, so it is held to the same figure. Where `MemTotal` cannot
    /// be read no bound is stated, and KFD's own refusal is the only one.
    #[must_use]
    pub fn transfer_async_limits(&self) -> TransferAsyncLimitsRepr {
        tenta_pool_runtime::transfer::transfer_async_limits(self)
    }

    /// **Whether this model's imports come in chains of windows** (ABI 60): every card the mixed
    /// engine, or NemoChonk Nano's one engine over its cards, and no member across processes. Both words take a window short of the image exactly
    /// where this holds (a prefix image a model that shares no snapshots does not move is a miss
    /// whole or windowed), and the limits state [`IMPORT_WINDOWS_PER_SEAT`] then, 0 otherwise.
    pub(crate) fn imports_in_windows(&self) -> bool {
        self.member.is_none()
            && self
                .cards()
                .all(|engine| matches!(engine, ResidentEngine::Mixed(_) | ResidentEngine::Nano(_)))
    }

    /// **Refuses a word naming a seat a move holds**: an import-pending seat takes no word, an
    /// export-pending one no word that would change what its copies read.
    pub(crate) fn admit_not_moving(&self, slot: u32) -> AmdPluginResult<()> {
        Ok(self.transfers.book.admit_not_moving(slot)?)
    }

    /// **Refuses the end of a promise whose seat an import copies into**, between two of its windows too.
    pub(crate) fn admit_not_importing(&self, slot: u32) -> AmdPluginResult<()> {
        Ok(self.transfers.book.admit_not_importing(slot)?)
    }
}

// ---- the shared transfer engine's two traits (ADR-0069 step 3, slice 3a-3) ---------------------

/// **One card's job table as the shared engine reads it**: the mixed engine's own advance (which
/// also notes its export phases) and retire (which lands an import's state), the dense engine's
/// `CardTransfer`; Whisper and the vision tower hold no job, and NemoChonk Nano's cards are read one by one
/// (`ImageRank`).
impl tenta_pool_runtime::transfer::TransferCards for ResidentEngine {
    fn advance(&mut self) {
        match self {
            Self::Mixed(engine) => engine.advance_transfer(),
            Self::Dense(engine) => engine.advance_card_jobs(),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => {}
        }
    }

    fn progress(&mut self, ticket: u64) -> Option<crate::kernels::transfer::JobProgress> {
        match self {
            Self::Mixed(engine) => engine.card_transfer().job(ticket),
            Self::Dense(engine) => engine.card_transfer().job(ticket),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => None,
        }
    }

    fn cancel(&mut self, ticket: u64) {
        match self {
            Self::Mixed(engine) => {
                engine.card_transfer().cancel_job(ticket);
            }
            Self::Dense(engine) => {
                engine.card_transfer().cancel_job(ticket);
            }
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => {}
        }
    }

    fn retire(&mut self, ticket: u64) -> Option<crate::kernels::transfer::JobProgress> {
        match self {
            Self::Mixed(engine) => engine.retire_transfer_job(ticket),
            Self::Dense(engine) => engine.retire_card_job(ticket),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => None,
        }
    }

    fn abandon(&mut self, ticket: u64) {
        match self {
            Self::Mixed(engine) => engine.abandon_import(ticket),
            Self::Dense(engine) => {
                engine.abandon_card_job(ticket);
            }
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => {}
        }
    }

    fn uncertain(&mut self) -> bool {
        match self {
            Self::Mixed(engine) => engine.card_transfer().uncertain(),
            Self::Dense(engine) => engine.card_transfer().uncertain(),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => false,
        }
    }
}

/// **The model as the shared engine drives it**: its book, its cards in rank order, AMD's own
/// refusals, records and lines, its fence, and its seat effects, each the call AMD's words made.
impl tenta_pool_runtime::transfer::TransferModel for LoadedModel {
    type Miss = AmdPluginRefusal;
    type Error = AmdPluginRefusal;
    type Card = dyn tenta_pool_runtime::transfer::TransferCards;

    fn book(&mut self) -> &mut Book<AmdPluginRefusal> {
        &mut self.transfers.book
    }

    fn book_ref(&self) -> &Book<AmdPluginRefusal> {
        &self.transfers.book
    }

    fn cards(&mut self) -> Vec<&mut (dyn tenta_pool_runtime::transfer::TransferCards + 'static)> {
        use tenta_pool_runtime::transfer::TransferCards;
        let cards = self.transfer_cards().into_iter();
        cards
            .flat_map(|engine| match engine {
                ResidentEngine::Nano(pair) => pair
                    .image_ranks()
                    .map(|rank| rank as &mut dyn TransferCards)
                    .collect(),
                engine => vec![engine as &mut dyn TransferCards],
            })
            .collect()
    }

    fn unknown_ticket(ticket: u64) -> AmdPluginRefusal {
        super::import_miss::unknown_ticket(ticket)
    }

    fn window_out_of_order(
        ticket: u64,
        slot: u32,
        offset: u64,
        first: Option<(u64, Option<u64>)>,
    ) -> AmdPluginRefusal {
        super::import_miss::window_out_of_order(ticket, slot, offset, first)
    }

    fn copies_failed(ticket: u64) -> AmdPluginRefusal {
        super::import_miss::copies_failed(ticket)
    }

    fn not_landed(ticket: u64) -> AmdPluginRefusal {
        super::import_miss::not_landed(ticket)
    }

    fn fence(&mut self, cause: String) -> AmdPluginRefusal {
        self.fenced = Some(cause.clone());
        AmdPluginRefusal::SpannedModelFenced(cause)
    }

    fn admit_unfenced(&self) -> AmdPluginResult<()> {
        LoadedModel::admit_unfenced(self)
    }

    fn note_undone(
        &mut self,
        ticket: u64,
        kind: MoveKind,
        missed: bool,
        state: &TransferStateRepr,
    ) {
        // **a move collected undone is named** (the RAM cell's dropped restore of 2026-11-18 printed
        // nothing): what it was, whether it missed, and its state
        eprintln!(
            "tenta-backend-amd transfer_undone ticket={ticket} kind={kind:?} missed={missed} state={state:?}"
        );
    }

    fn note_chain_ended(&mut self, slot: u32, chain: &ImportChain) {
        eprintln!(
            "tenta-backend-amd import_chain_ended slot={slot} next={} of={} windows_in_flight={}",
            chain.next,
            chain.image_bytes,
            chain.windows.len()
        );
    }

    fn mark_written(&mut self, slot: u32, positions: Option<u64>) {
        LoadedModel::mark_written(self, slot as usize, positions);
    }

    fn give_import_seat_back(&mut self, slot: u32) {
        LoadedModel::give_import_seat_back(self, slot);
    }

    fn note_imported(&mut self, slot: u32, positions: u64) {
        LoadedModel::note_imported(self, slot as usize, positions);
    }

    fn empty_seat(&mut self, slot: u32) -> bool {
        self.truncate_seat(slot, 0).is_ok()
    }

    fn seat_image_written(&mut self, slot: u32, positions: u64) -> bool {
        let positions = usize::try_from(positions).unwrap_or(0);
        let mut landed = true;
        for card in self.image_cards().into_iter().flatten() {
            landed &= card.seat_image_written(slot as usize, positions).is_ok();
        }
        landed
    }

    fn land_import_chain(&mut self, slot: u32, seat_image: bool, positions: u64) -> bool {
        let index = slot as usize;
        let at = usize::try_from(positions).unwrap_or(0);
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            return !seat_image && pair.image_landed(index, at);
        }
        let Some(engines) = self.snapshot_engines() else {
            return false;
        };
        let mut landed = true;
        for engine in engines {
            landed &= engine.land_import_chain(index);
            if seat_image {
                landed &= engine.seat_image_written(index, at).is_ok();
            }
        }
        landed
    }

    fn drop_import_chain(&mut self, slot: u32) {
        if let Some(engines) = self.snapshot_engines() {
            for engine in engines {
                engine.drop_import_chain(slot as usize);
            }
        }
    }

    fn hold_seat_for_export(&mut self, slot: u32, held: bool) {
        LoadedModel::hold_seat_for_export(self, slot, held);
    }
}

/// **The device's calls of the shared enqueue words** (slices 3a-4 to 3a-7), each the call AMD's
/// word made.
impl tenta_pool_runtime::transfer::TransferWords for LoadedModel {
    fn rename_shared_blocks(&mut self) -> AmdPluginResult<()> {
        LoadedModel::rename_shared_blocks(self)
    }

    fn prefix(&self, handle: u64) -> Option<tenta_pool_runtime::transfer::PrefixHeld> {
        self.shares
            .get(&handle)
            .map(|held| tenta_pool_runtime::transfer::PrefixHeld {
                blocks: held.blocks.clone(),
                positions: held.positions,
                scope: held.scope,
                owner: held.owner,
                snapshot: held.snapshot,
            })
    }

    fn layout(
        &self,
        positions: usize,
    ) -> AmdPluginResult<Option<tenta_pool_runtime::transfer::ImageLayout>> {
        self.transfer_layout(positions)
    }

    fn sharing(&self) -> Option<tenta_pool_runtime::transfer::Sharing> {
        LoadedModel::sharing(self)
    }

    fn snapshot_rings(&mut self, handle: u64) -> Option<Vec<u32>> {
        // (the drafter of NemoChonk Nano reads the cache's own blocks: a page carries none of its positions)
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            return Some(pair.image_ranks().map(|_| 0).collect());
        }
        let engines = self.snapshot_engines()?;
        Some(
            engines
                .into_iter()
                .map(|engine| u32::try_from(engine.snapshot_ring(handle)).unwrap_or(0))
                .collect(),
        )
    }

    fn drafter_parts(&mut self, handle: u64) -> Option<Vec<(u64, u32)>> {
        // a dense rank's whole state part, or the shared drafter's part past a mixed card's page
        if let Some(ranks) = self.dense_ranks() {
            return Some(
                ranks
                    .into_iter()
                    .map(|rank| rank.drafter_part(handle))
                    .collect(),
            );
        }
        let engines = self.snapshot_engines()?;
        Some(
            engines
                .into_iter()
                .map(|engine| engine.shared_drafter_part(handle))
                .collect(),
        )
    }

    fn forget_staged(&mut self) {
        self.transfer_forget_staged();
    }

    fn export_cards(
        &mut self,
        ticket: u64,
        held: &tenta_pool_runtime::transfer::PrefixHeld,
        handle: u64,
        sharing: tenta_pool_runtime::transfer::Sharing,
        (parts, ranges): (&[tenta_pool_runtime::transfer::CardPart], &[(usize, usize)]),
    ) -> AmdPluginResult<(usize, Option<AmdPluginRefusal>)> {
        let refused = AmdPluginRefusal::MalformedStepPayload;
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            let (begun, failed) = pair.export_image(ticket, (&held.blocks, handle), parts);
            return Ok((
                begun,
                failed.map(|error| super::error::device_refusal(&error)),
            ));
        }
        let mut failed = None;
        let mut begun = 0;
        if sharing == tenta_pool_runtime::transfer::Sharing::Blocks {
            // one card's part, or each rank's of a tensor group's handle (ADR-0069 amendment of 2026-12-08)
            let ranks = self
                .dense_ranks()
                .ok_or(refused("an export of a model that moves no image"))?;
            for ((rank, (start, end)), part) in ranks.into_iter().zip(ranges).zip(parts) {
                // a rank the window does not reach holds no job of it
                let Some((part, within)) = part else {
                    begun += 1;
                    continue;
                };
                match rank.enqueue_export(ticket, (&held.blocks, handle), part, *within) {
                    Ok(bytes) if bytes == end - start => begun += 1,
                    Ok(_) => {
                        failed = Some(refused("a rank's part is not its share of the image"));
                        begun += 1;
                        break;
                    }
                    Err(error) => {
                        failed = Some(super::error::device_refusal(&error));
                        break;
                    }
                }
            }
        } else if let Some(engines) = self.snapshot_engines() {
            for ((engine, (start, end)), part) in engines.into_iter().zip(ranges).zip(parts) {
                // a card the window does not reach holds no job of it
                let Some((part, within)) = part else {
                    begun += 1;
                    continue;
                };
                match engine.enqueue_export(ticket, &held.blocks, handle, part, *within) {
                    Ok(bytes) if bytes == end - start => begun += 1,
                    Ok(_) => {
                        failed = Some(refused("a card's part is not its share of the image"));
                        begun += 1;
                        break;
                    }
                    Err(error) => {
                        failed = Some(super::error::device_refusal(&error));
                        break;
                    }
                }
            }
        }
        Ok((begun, failed))
    }

    fn write_header(
        &mut self,
        spans: &[HostSpan],
        header: &[u8],
        window: (usize, usize),
    ) -> AmdPluginResult<u64> {
        write_header(self, spans, header, window)
    }
}

/// **The device's calls of the shared prefix import** (slice 3a-5), each the call AMD's word made:
/// the dense engine's whole image (`begin_whole_import`) and the mixed engine's map across every
/// card (`map_import_cards`) are AMD's bodies as they were.
impl tenta_pool_runtime::transfer::PrefixImport for LoadedModel {
    fn admit_seat(&self, slot: u32) -> AmdPluginResult<()> {
        self.seat_of(slot).map(|_| ())
    }

    fn admit_not_pending(&self, slot: u32) -> AmdPluginResult<()> {
        LoadedModel::admit_not_pending(self, slot)
    }

    fn receiving_slot(&self) -> Option<u32> {
        self.transfer_receiving_slot()
    }

    fn seat_holds_positions(&self, slot: u32) -> bool {
        let Ok(seat) = self.seat_of(slot) else {
            return false;
        };
        self.cards().any(|engine| match engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => false,
            // (a seat that stores nothing may have the blocks of a promise)
            ResidentEngine::Nano(pair) => pair.position(seat.index()) != 0,
            ResidentEngine::Dense(engine) => engine.held_blocks(seat) != 0,
            ResidentEngine::Mixed(engine) => engine.held_blocks(seat) != 0,
        })
    }

    fn seat_held(why: &'static str) -> AmdPluginRefusal {
        super::import_miss::seat_held(why)
    }

    fn imports_in_windows(&self) -> bool {
        LoadedModel::imports_in_windows(self)
    }

    fn ensure_seat(&mut self, slot: u32) -> AmdPluginResult<bool> {
        let had = self.seat_acquired(slot);
        LoadedModel::ensure_seat(self, slot)?;
        Ok(!had)
    }

    fn give_made_seat_back(&mut self, slot: u32) {
        // (the refused word left it holding nothing; a refusal here keeps its id taken, and is told)
        if let Err(refusal) = self.retire_seat(slot) {
            eprintln!("tenta-backend-amd import_seat_kept seat={slot} reason=\"{refusal}\"");
        }
    }

    fn read_header(&mut self, spans: &[HostSpan], into: &mut [u8]) -> usize {
        read_header(self, spans, into)
    }

    fn miss_no_layout(positions: u64) -> AmdPluginRefusal {
        super::import_miss::no_layout(positions)
    }

    fn miss_header(positions: u64) -> AmdPluginRefusal {
        super::import_miss::header(positions)
    }

    fn miss_length(image_bytes: u64, expected: Option<u64>, positions: u64) -> AmdPluginRefusal {
        super::import_miss::length(image_bytes, expected, positions)
    }

    fn miss_no_sharing() -> AmdPluginRefusal {
        super::import_miss::no_sharing()
    }

    fn pools_short(bytes_short: u64) -> AmdPluginRefusal {
        // the pool could not give the image's blocks: nothing taken, the host's to retry (as a
        // seat import answers; group 30's windowed import keeps answering it a miss), the bytes
        // the card's account lacks named, so the record reads a room miss
        super::import_miss::pools_short(
            tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_BLOCKS,
            bytes_short,
        )
    }

    fn begin_whole_import(
        &mut self,
        slot: u32,
        positions: usize,
        parts: &[Vec<HostSpan>],
        ticket: u64,
    ) -> AmdPluginResult<Began<AmdPluginRefusal>> {
        use super::import_miss;
        use tenta_pool_runtime::transfer::{RanksMapped, map_on_every_rank};
        let seat = self.seat_of(slot)?;
        // **one card, or every rank of a tensor group** (ADR-0069 amendment of 2026-12-08): the image's part of each rank
        // is that rank's own key/value bytes of one map, so every rank selects the seat, admits its fit and makes its
        // queue before any rank claims a block, and the ranks then claim all or none
        let Some(mut ranks) = self.dense_ranks() else {
            return Ok(Began::Missed(import_miss::no_sharing()));
        };
        if parts.len() != ranks.len() {
            return Ok(Began::Missed(import_miss::no_sharing()));
        }
        for rank in &mut ranks {
            rank.set_sequence(seat)
                .map_err(|error| super::error::device_refusal(&error))?;
        }
        // **an image a rank's pool can never hold is a miss before anything moves**: a move that answers `FAILED`
        // (landed 0, code `OTHER`: no room the host could make cures it), as a header that is not this model's
        let blocks = positions / crate::kernels::chunk::KV_BLOCK_POSITIONS;
        if let Some(never) =
            import_miss::never_fits_on("group-44", ranks.iter().map(|rank| rank.import_fit(blocks)))
        {
            return Ok(Began::Missed(never));
        }
        for rank in &mut ranks {
            if let Err(error) = rank.prepare_transfer_queue() {
                return Ok(Began::Missed(import_miss::card_refused(
                    "the import's queue",
                    &error,
                )));
            }
        }
        let block_bytes = ranks
            .iter()
            .map(|rank| {
                let pool = rank.kv_pool();
                pool.bytes() / (pool.blocks().max(1) as u64)
            })
            .sum::<u64>();
        let mapped = map_on_every_rank(
            &mut ranks,
            |index, rank| rank.enqueue_import(ticket, positions, &parts[index]),
            |_, rank| {
                rank.abandon_card_job(ticket);
                rank.truncate_sequence(seat, 0).map(|_| ())
            },
        );
        drop(ranks);
        match mapped {
            RanksMapped::Done => Ok(Began::Copying(self.transfer_cards().len())),
            RanksMapped::Fenced(cause) => {
                let cause = format!("an import's seat {slot}: {cause}");
                self.fenced = Some(cause.clone());
                Err(AmdPluginRefusal::SpannedModelFenced(cause))
            }
            // nothing is held on any rank: a pool short of the image's blocks waits (the group's bytes named, a block's
            // bytes summed over its ranks), any other refusal of the claim is a miss
            RanksMapped::Refused { error, .. } => match error.kind() {
                std::io::ErrorKind::OutOfMemory => Ok(Began::NoRoom {
                    bytes_short: super::resident::dense_bytes_short(block_bytes, &error),
                }),
                std::io::ErrorKind::InvalidInput => Ok(Began::Missed(import_miss::card_refused(
                    "the image's blocks",
                    &error,
                ))),
                _ if error
                    .get_ref()
                    .is_some_and(|inner| inner.is::<tenta_cache::CapacityRefusal>()) =>
                {
                    Ok(Began::NoRoom {
                        bytes_short: super::resident::dense_bytes_short(block_bytes, &error),
                    })
                }
                _ => Err(super::error::device_refusal(&error)),
            },
        }
    }

    fn map_import_cards(
        &mut self,
        slot: u32,
        positions: usize,
        parsed: &tenta_pool_runtime::transfer::ImageLayout,
    ) -> AmdPluginResult<Began<AmdPluginRefusal>> {
        use super::import_miss;
        let seat = self.seat_of(slot)?;
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            // (a prefix longer than the whole pool is a miss no room cures)
            let wanted = positions / crate::kernels::chunk::KV_BLOCK_POSITIONS;
            if wanted > pair.kv_pool().blocks() {
                return Ok(Began::Missed(import_miss::card_refused(
                    "the image's blocks",
                    &format!("{wanted} of a pool of {}", pair.kv_pool().blocks()),
                )));
            }
            let short = pair.await_image(seat.index(), positions);
            let short = super::nano::fencing(&mut self.fenced, short)?;
            return Ok(short.map_or(Began::Mapped, |bytes_short| Began::NoRoom { bytes_short }));
        }
        let Some(mut engines) = self.snapshot_engines() else {
            return Ok(Began::Missed(import_miss::no_sharing()));
        };
        // **an image a card can never hold is a miss before anything moves** (a move that answers
        // `FAILED`, landed 0, code `OTHER`), never answered as the room the next check waits for
        let blocks = positions / crate::kernels::chunk::KV_BLOCK_POSITIONS;
        if let Some(never) = import_miss::never_fits_on(
            "group-44",
            engines.iter().map(|engine| engine.import_fit(blocks, true)),
        ) {
            return Ok(Began::Missed(never));
        }
        // a pool that cannot give the image's blocks: the most bytes any card lacks
        if let Some(bytes_short) = engines
            .iter()
            .filter_map(|engine| engine.import_bytes_short(seat, positions))
            .max()
        {
            return Ok(Began::NoRoom { bytes_short });
        }
        // an image the cards cannot place now waits (`BUSY`: `bytes_short` named, or the idle
        // seats' spills still landing), nothing mapped for the seat
        let split = super::resident::split_import(&mut engines, seat, positions, false);
        drop(engines);
        match split {
            Ok(()) => {}
            // asked above already; a miss if a card answers it here
            Err(never @ AmdPluginRefusal::ImportNeverFits(_)) => {
                return Ok(Began::Missed(never));
            }
            Err(refusal) => return Err(refusal),
        }
        let Some(mut engines) = self.snapshot_engines() else {
            return Ok(Began::Missed(import_miss::no_sharing()));
        };
        let roads = vec![super::transfer_image::ImportRoad::Chain; engines.len()];
        let across =
            super::transfer_image::import_across(&mut engines, seat, positions, parsed, &roads);
        drop(engines);
        if !matches!(across, super::transfer_image::ImportAcross::Done) {
            // whatever any card holds of the chain ends now (the first card that failed gave its
            // seat back; a later one fences)
            if let Some(engines) = self.snapshot_engines() {
                for engine in engines {
                    engine.drop_import_chain(seat.index());
                }
            }
        }
        // **a first card's room short waits** (`BUSY`, nothing held: the room road makes room and
        // the host asks again), every other miss answers `FAILED` at the poll
        match self.settle_import_across(across)? {
            Ok(()) => Ok(Began::Mapped),
            Err(room) if import_miss::is_room(&room) => Err(room),
            Err(miss) => Ok(Began::Missed(miss)),
        }
    }

    fn import_window_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[tenta_pool_runtime::transfer::CardPart],
    ) -> (usize, Option<AmdPluginRefusal>) {
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            let (begun, failed) = pair.import_image(ticket, slot as usize, parts);
            return (
                begun,
                failed.map(|error| super::error::device_refusal(&error)),
            );
        }
        let mut begun = 0;
        let mut failed = None;
        if let Some(engines) = self.snapshot_engines() {
            for (engine, part) in engines.into_iter().zip(parts) {
                // a card the window does not reach holds no job of it
                let Some((spans, within)) = part else {
                    begun += 1;
                    continue;
                };
                match engine.enqueue_import_window(ticket, slot as usize, spans, *within) {
                    Ok(()) => begun += 1,
                    Err(error) => {
                        failed = Some(super::error::device_refusal(&error));
                        break;
                    }
                }
            }
        }
        (begun, failed)
    }
}

/// **A card's part of a seat image as the shared seat words carry it**: the engine's `SeatPart`'s
/// fields (positions, blocks, key/value bytes, state bytes, segments), a tuple of public types so
/// no type of the engine's reaches the public trait.
type SeatImagePart = (
    usize,
    Vec<u32>,
    u64,
    u64,
    Vec<(u64, tenta_pool_runtime::Loc, u64)>,
);

fn seat_image_part(part: crate::kernels::schedule::seat_image::SeatPart) -> SeatImagePart {
    (
        part.positions,
        part.blocks,
        part.kv_bytes,
        part.state_bytes,
        part.segments,
    )
}

fn engine_seat_part(part: &SeatImagePart) -> crate::kernels::schedule::seat_image::SeatPart {
    crate::kernels::schedule::seat_image::SeatPart {
        positions: part.0,
        blocks: part.1.clone(),
        kv_bytes: part.2,
        state_bytes: part.3,
        segments: part.4.clone(),
    }
}

/// **The device's calls of the shared seat words** (slice 3a-6), each the call AMD's word made.
impl tenta_pool_runtime::transfer::SeatWords for LoadedModel {
    type Part = SeatImagePart;

    fn part_figures(part: &Self::Part) -> (usize, u64, u64) {
        (part.0, part.2, part.3)
    }

    fn seat_acquired(&self, slot: u32) -> bool {
        self.seat_ids.get(slot as usize).copied().unwrap_or(false)
    }

    /// AMD's image carries the drafter's section whatever the flags ask (its group 43's too).
    fn seat_parts(&mut self, slot: u32, flags: u32) -> AmdPluginResult<Option<Vec<Self::Part>>> {
        let with_drafter = flags & SeatImageRepr::FLAG_WITH_DRAFTER != 0;
        Ok(self
            .seat_image_parts(slot as usize, with_drafter)?
            .map(|parts| parts.into_iter().map(seat_image_part).collect()))
    }

    fn export_seat_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[Self::Part],
        spans: &[tenta_pool_runtime::transfer::CardPart],
    ) -> (usize, Option<AmdPluginRefusal>) {
        let mut begun = 0;
        let mut failed = None;
        if let Some(cards) = self.image_cards() {
            for ((card, part), spans) in cards.into_iter().zip(parts).zip(spans) {
                // a card the window does not reach holds no job of it
                let Some((spans, within)) = spans else {
                    begun += 1;
                    continue;
                };
                let whole: Vec<ImagePiece> = part
                    .4
                    .iter()
                    .map(|(offset, place, bytes)| ImagePiece {
                        image: *offset as usize,
                        place: *place,
                        bytes: *bytes as usize,
                    })
                    .collect();
                let pieces = match crate::kernels::transfer::clip_pieces(&whole, *within) {
                    Ok(pieces) => pieces,
                    Err(error) => {
                        failed = Some(super::error::device_refusal(&std::io::Error::from(error)));
                        break;
                    }
                };
                match card.enqueue_pieces(ticket, slot as usize, &pieces, spans, CopyDirection::Out)
                {
                    Ok(()) => begun += 1,
                    Err(error) => {
                        failed = Some(super::error::device_refusal(&error));
                        break;
                    }
                }
            }
        }
        (begun, failed)
    }

    fn take_seat_parts(
        &mut self,
        slot: u32,
        image: &SeatImageRepr,
        first: &[u8],
    ) -> AmdPluginResult<
        tenta_pool_runtime::transfer::SeatTaken<Self::Part, AmdPluginRefusal, AmdPluginRefusal>,
    > {
        use tenta_pool_runtime::transfer::SeatTaken;
        Ok(
            match self.take_seat_image_parts(slot as usize, image, first)? {
                Ok(parts) => SeatTaken::Parts(parts.into_iter().map(seat_image_part).collect()),
                // a pool that could not give: nothing taken, the host's to retry (the room or the
                // records it waits for named where they are why)
                Err(short) if short.exhausted != 0 => SeatTaken::Short(short.enqueue_refusal()),
                Err(short) => SeatTaken::Missed(short.record),
            },
        )
    }

    fn miss_seat_header(len: u64) -> AmdPluginRefusal {
        super::seat_images::ImageShort::miss(super::import_miss::seat_header(len)).record
    }

    fn seats_rewind(&self) -> bool {
        super::seat_images::SEATS_REWIND
    }

    fn miss_seat_range(range: tenta_pool_runtime::transfer::SeatImageRange) -> AmdPluginRefusal {
        eprintln!("tenta-backend-amd {range}");
        super::seat_images::ImageShort::miss(super::import_miss::seat_range(range)).record
    }

    fn open_seat_cards(&mut self, slot: u32, parts: &[Self::Part]) -> AmdPluginResult<()> {
        if let Some(cards) = self.image_cards() {
            for (card, part) in cards.into_iter().zip(parts) {
                card.open_seat_import_chain(slot as usize, &engine_seat_part(part))
                    .map_err(|error| super::error::device_refusal(&error))?;
            }
        }
        Ok(())
    }
}

/// **The device's calls of the shared region words** (slice 3a-7): KFD's bound, each card's user
/// pages and their retirement, AMD's bodies as they were.
impl tenta_pool_runtime::transfer::RegionWords for LoadedModel {
    type Grant = AmdRegionGrant;
    type Cards = Vec<MemoryBuffer>;

    fn grant_extent(grant: &AmdRegionGrant) -> (u64, u64) {
        (grant.address.as_ptr() as u64, grant.bytes)
    }

    fn register_cards(&mut self, grant: &AmdRegionGrant) -> AmdPluginResult<Vec<MemoryBuffer>> {
        let malformed = AmdPluginRefusal::MalformedStepPayload;
        let (address, bytes) = (grant.address, grant.bytes);
        let contexts: Vec<crate::submit::NativeContext> = self
            .cards()
            .flat_map(ResidentEngine::transfer_contexts)
            .collect();
        if contexts.is_empty() || self.member.is_some() {
            return Err(malformed("a region for a model that moves no image"));
        }
        // one object a card under KFD's bound of every object's system memory: refused before any
        // card registers, as the kernel's refusal is (the host's to retry once it gave regions back)
        if let Err(error) = crate::memory::system_bound::admit(bytes, contexts.len()) {
            eprintln!("tenta-backend-amd register_region refused bytes={bytes} cause=\"{error}\"");
            return Err(AmdPluginRefusal::TransferPending(format!(
                "the region could not be registered: {error}"
            )));
        }
        let mut cards = Vec::with_capacity(contexts.len());
        for context in &contexts {
            // SAFETY: the grant's constructor carries `register_region`'s contract: the caller keeps
            // the pages mapped until they are unregistered; the registration holds no reservation,
            // so its retirement never unmaps the host's pages.
            match unsafe { MemoryBuffer::register_host_pages(context, address, bytes) } {
                Ok(buffer) => cards.push(buffer),
                Err(error) => {
                    // the cards registered already give theirs back (dropped: retired once quiescent);
                    // a registration the kernel refuses is the host's to retry, never a lost device,
                    // and a refusal the bound admitted teaches the bound
                    if crate::memory::system_bound::refused_by_kfd(&error) {
                        crate::memory::system_bound::learn_from_refusal();
                    }
                    eprintln!(
                        "tenta-backend-amd register_region refused bytes={bytes} held={} \
                         errno={} cause=\"{error}\"",
                        crate::memory::system_bound::held(),
                        error
                            .raw_os_error()
                            .map_or_else(|| "none".to_owned(), |errno| errno.to_string())
                    );
                    drop(cards);
                    return Err(AmdPluginRefusal::TransferPending(format!(
                        "the region could not be registered on a card: {error}"
                    )));
                }
            }
        }
        // the model's move pool promised to KFD's bound registers: its promise taken off (one object a
        // card), never past what is left
        if let Some(promise) = self.move_pool_promise.as_mut() {
            promise.redeem(bytes.saturating_mul(contexts.len() as u64));
        }
        Ok(cards)
    }

    fn keep_cards(&mut self, id: u64, cards: Vec<MemoryBuffer>) {
        // every card's queue resolves the region at its own registration's address
        let bytes = self
            .transfers
            .book
            .regions
            .get(&id)
            .map_or(0, |region| region.bytes);
        let addresses: Vec<u64> = cards.iter().map(MemoryBuffer::va).collect();
        self.hold_region_on_cards(id, &addresses, bytes);
        self.transfers.cards.insert(
            id,
            RegionCards {
                cards,
                card_vas: addresses,
                peers: Vec::new(),
                lent: false,
                retiring: Vec::new(),
            },
        );
    }

    fn give_back_cards(&mut self, id: u64) -> AmdPluginResult<()> {
        self.give_back_region_cards(id)
    }

    fn registrable(&self) -> Option<u64> {
        crate::memory::system_bound::registrable()
    }

    fn region_cards(&self) -> u64 {
        self.region_card_count()
    }
}

impl LoadedModel {
    /// **Every card's copy queue resolves region `id` at its own address** (`addresses`, rank order).
    fn hold_region_on_cards(&mut self, id: u64, addresses: &[u64], bytes: u64) {
        let transfers = self.card_transfers().into_iter();
        for (transfer, address) in transfers.zip(addresses.iter().copied()) {
            transfer.hold_region(id, address, bytes);
        }
    }

    /// **`lend_region`** (ABI 76, group 49; ADR-0013 amendment of 2026-12-08 on lent regions): `bytes`
    /// (whole pages) of driver-owned system memory (`GTT`, [`MemoryKind::HostRegion`]) allocated on
    /// the model's first card that transfers, mapped into the process and that card at one address and
    /// into every other card of the model at the same address, kept as a group 44 region; answers its
    /// id and that address. The kernel's reclaim never takes the pages, so memory pressure never has
    /// KFD evict the process's queues over them (a registered host region's could:
    /// `evidence/TF-P02-104/amd-registered-store-evictions-20261208.md`). The memory stays mapped until
    /// [`Self::unregister_region`] answered `OK`, or for the process where the model goes first. A
    /// refusal allocates nothing.
    pub fn lend_region(&mut self, bytes: u64) -> AmdPluginResult<(u64, u64)> {
        let malformed = AmdPluginRefusal::MalformedStepPayload;
        if bytes == 0 || !bytes.is_multiple_of(TRANSFER_ALIGNMENT) {
            return Err(malformed("a lent region that is not whole pages"));
        }
        let contexts: Vec<crate::submit::NativeContext> = self
            .cards()
            .flat_map(ResidentEngine::transfer_contexts)
            .collect();
        let Some((first, peers)) = contexts.split_first() else {
            return Err(malformed("a region for a model that moves no image"));
        };
        if self.member.is_some() {
            return Err(malformed("a region for a model that moves no image"));
        }
        // KFD's bound of system memory: one allocation, charged once whatever cards it is mapped into
        // (a peer's map takes no system memory of its own)
        if let Err(error) = crate::memory::system_bound::admit(bytes, 1) {
            eprintln!("tenta-backend-amd lend_region refused bytes={bytes} cause=\"{error}\"");
            return Err(AmdPluginRefusal::TransferPending(format!(
                "the region could not be lent: {error}"
            )));
        }
        let buffer = MemoryBuffer::allocate(first, bytes, crate::memory::MemoryKind::HostRegion)
            .map_err(|error| {
                if crate::memory::system_bound::refused_by_kfd(&error) {
                    crate::memory::system_bound::learn_from_refusal();
                }
                eprintln!("tenta-backend-amd lend_region refused bytes={bytes} cause=\"{error}\"");
                AmdPluginRefusal::TransferPending(format!("the region could not be lent: {error}"))
            })?;
        let mut mapped: Vec<crate::submit::NativeContext> = Vec::with_capacity(peers.len());
        for peer in peers {
            if let Err(error) = buffer.map_into_peer(peer) {
                eprintln!(
                    "tenta-backend-amd lend_region refused bytes={bytes} peer={} cause=\"{error}\"",
                    peer.gpu_id()
                );
                // the peers mapped already, and the peer whose map failed (its state is not certain),
                // are unmapped and the allocation given back; an unmap that is not certain keeps it
                // for the process, since KFD refuses to free an object still mapped anywhere
                let unmapped = mapped
                    .iter()
                    .chain(std::iter::once(peer))
                    .filter(|card| buffer.unmap_from_peer(card).is_err())
                    .count()
                    == 0;
                if !unmapped {
                    std::mem::forget(buffer);
                }
                return Err(AmdPluginRefusal::TransferPending(format!(
                    "the region could not be mapped into every card: {error}"
                )));
            }
            mapped.push(peer.clone());
        }
        // the model's move pool promised to KFD's bound is taken off by the one allocation's bytes
        if let Some(promise) = self.move_pool_promise.as_mut() {
            promise.redeem(bytes);
        }
        let address = buffer.va();
        let id = self.transfers.book.add_region(address, bytes);
        let addresses = vec![address; contexts.len()];
        self.hold_region_on_cards(id, &addresses, bytes);
        self.transfers.cards.insert(
            id,
            RegionCards {
                cards: vec![buffer],
                card_vas: addresses,
                peers: mapped,
                lent: true,
                retiring: Vec::new(),
            },
        );
        Ok((id, address))
    }

    /// **Region `id`'s registration given back on every card** (`RegionWords::give_back_cards`): a
    /// registered region's card registrations, a lent region's peer maps and then its allocation,
    /// answering once every card retired them.
    fn give_back_region_cards(&mut self, id: u64) -> AmdPluginResult<()> {
        let busy = |why: String| Err(AmdPluginRefusal::TransferPending(why));
        let registered = self
            .transfers
            .cards
            .get(&id)
            .is_some_and(|region| !region.cards.is_empty());
        if registered {
            // every copy a card's queue still holds (an export's forgotten bank fills) is waited, and
            // a card with a job of any move pending keeps the region
            let mut pending = false;
            for transfer in self.card_transfers() {
                pending |= !transfer.moves_idle();
                transfer.settle();
            }
            if pending {
                return busy(format!(
                    "a card has a transfer job pending beside region {id}"
                ));
            }
            let Some(region) = self.transfers.cards.get_mut(&id) else {
                return busy(format!("region {id} went while it was given back"));
            };
            let quiescent = region.cards.iter().all(|card| {
                !matches!(
                    card.retention().retire_parked(),
                    crate::memory::retention::DrainOutcome::NotQuiescent { .. }
                )
            });
            if !quiescent {
                return busy(format!("a card is not quiescent to give region {id} back"));
            }
            // a lent region's peers first (no job of any card names it: settled above), so its own
            // card's unmap and FREE can retire it; a peer whose unmap is uncertain holds it for good
            while let Some(peer) = region.peers.last() {
                let unmapped = region.cards.first().map(|card| card.unmap_from_peer(peer));
                if let Some(Err(error)) = unmapped {
                    eprintln!(
                        "tenta-backend-amd unregister_region held region={id} peer={} cause=\"{error}\"",
                        peer.gpu_id()
                    );
                    self.transfers.book.hold(&[id]);
                    return busy(format!(
                        "region {id} could not be unmapped from a card: {error}"
                    ));
                }
                region.peers.pop();
            }
            let lent = std::mem::replace(&mut region.lent, false);
            for card in region.cards.drain(..) {
                region
                    .retiring
                    .push((std::sync::Arc::clone(card.retention()), card.va()));
                drop(card);
            }
            // no card's queue resolves the region past its registration
            for transfer in self.card_transfers() {
                transfer.drop_region(id);
            }
            if lent {
                // a lent region is the backend's own memory: no card's queue names it any more and
                // the retention owner frees it once the card is quiescent, so it is given back now;
                // answering `BUSY` here would leave the host a live region whose pages a later drain
                // frees (the host frees nothing of a lent region, so nothing waits on the retire)
                self.transfers.cards.remove(&id);
                return Ok(());
            }
        }
        let Some(region) = self.transfers.cards.get_mut(&id) else {
            return busy(format!("region {id} went while it was given back"));
        };
        region.retiring.retain(|(retention, address)| {
            let _ = retention.retire_parked();
            retention.retains_at(*address)
        });
        if !region.retiring.is_empty() {
            return busy(format!("region {id}'s registration has not retired yet"));
        }
        self.transfers.cards.remove(&id);
        Ok(())
    }

    /// The cards a region registers on: every card of an engine that moves images, at least one.
    fn region_card_count(&self) -> u64 {
        self.cards()
            .map(|engine| engine.transfer_contexts().len())
            .sum::<usize>()
            .max(1) as u64
    }
}

// ---- the shared pool manager's host regions (ADR-0069 step 2b-1) -------------------------------

/// **A region admitted for registration** (`tenta_pool_runtime::HostRegions::Grant`): whole pages at
/// a page boundary the caller keeps mapped until it is unregistered. Its constructor carries
/// [`LoadedModel::register_region`]'s contract, so registering it is safe.
pub struct AmdRegionGrant {
    address: NonNull<u8>,
    bytes: u64,
}

impl AmdRegionGrant {
    /// The `bytes` at `address`, refused unless they are whole pages at a page boundary.
    ///
    /// # Safety
    ///
    /// [`LoadedModel::register_region`]'s: the region is the caller's readable, writable memory and
    /// stays mapped, neither freed nor remapped, until its unregister answered `OK`.
    pub(crate) unsafe fn new(address: NonNull<u8>, bytes: u64) -> Option<Self> {
        (bytes > 0
            && bytes.is_multiple_of(TRANSFER_ALIGNMENT)
            && (address.as_ptr() as u64).is_multiple_of(TRANSFER_ALIGNMENT))
        .then_some(Self { address, bytes })
    }
}

/// **This model's registered host regions as the pool sees them**: `register_region` and
/// `unregister_region` on every card that transfers, KFD's bound shared over those cards.
pub(crate) struct AmdRegions<'a> {
    model: &'a mut LoadedModel,
}

impl<'a> AmdRegions<'a> {
    pub(crate) fn new(model: &'a mut LoadedModel) -> Self {
        Self { model }
    }
}

/// **What one more region may still register**: the most the model's regions may hold
/// ([`registered_bytes_most`], the one formula `transfer_async_limits` answers) less the `registered`
/// regions it holds now; `None` for no bound.
#[allow(dead_code)] // the transfer engine registers through it in step 3
fn registrable_share(registrable: Option<u64>, registered: u64, cards: u64) -> Option<u64> {
    registrable.map(|_| {
        registered_bytes_most(BOOK_LIMITS, registrable, registered, cards)
            .saturating_sub(registered)
    })
}

/// **The address a card reads byte `offset` of a region at**: each card's registration reserves a
/// card address of its own (`card`, that card's `MemoryBuffer::va`), never the pages' host address;
/// `None` past the region (of `bytes`) or for a card that does not map it (`card` `None`). A pure
/// lookup over the region's recorded card address, as [`AsyncTransfers::card_spans`] reads it.
fn region_card_address(bytes: u64, card: Option<u64>, offset: u64) -> Option<u64> {
    (offset < bytes)
        .then(|| card?.checked_add(offset))
        .flatten()
}

impl tenta_pool_runtime::DeviceErrors for AmdRegions<'_> {
    type Error = AmdPluginRefusal;

    fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> AmdPluginRefusal {
        crate::plugin::error::device_refusal(&crate::kernels::schedule::pool_refusal_error(refusal))
    }

    fn is_ordinary_busy(error: &AmdPluginRefusal) -> bool {
        error.refusal_class() == tenta_device::plugin::refusal::RefusalClass::Busy
    }

    /// AMD's refusal as it is (no cut runs over the regions).
    fn torn(error: AmdPluginRefusal) -> AmdPluginRefusal {
        error
    }
}

impl tenta_pool_runtime::HostRegions for AmdRegions<'_> {
    type Grant = AmdRegionGrant;

    fn registrable(&self) -> Option<u64> {
        let cards = self.model.region_card_count();
        let registered = self.model.transfers.book.registered();
        registrable_share(
            crate::memory::system_bound::registrable(),
            registered,
            cards,
        )
    }

    fn register(
        &mut self,
        grant: AmdRegionGrant,
    ) -> AmdPluginResult<tenta_pool_runtime::HostRegionId> {
        tenta_pool_runtime::transfer::register_region(self.model, &grant)
            .map(tenta_pool_runtime::HostRegionId)
    }

    fn device_addr(
        &self,
        card: usize,
        region: tenta_pool_runtime::HostRegionId,
        offset: u64,
    ) -> Option<tenta_pool_runtime::DeviceAddr> {
        self.model
            .transfers
            .card_address(card, region.0, offset)
            .map(tenta_pool_runtime::DeviceAddr)
    }

    fn host_slice(
        &mut self,
        region: tenta_pool_runtime::HostRegionId,
        range: std::ops::Range<u64>,
    ) -> AmdPluginResult<&mut [u8]> {
        let malformed = |what: &str| {
            crate::plugin::error::device_refusal(&std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                what,
            ))
        };
        // a region a queue lost uncertainly may still write is never handed out (ADR-0032)
        if self.model.transfers.book.held.contains(&region.0) {
            return Err(AmdPluginRefusal::TransferPending(format!(
                "region {} is held after a transfer queue was lost",
                region.0
            )));
        }
        let region = self
            .model
            .transfers
            .book
            .regions
            .get(&region.0)
            .ok_or_else(|| malformed("a region this model never registered"))?;
        if range.start > range.end || range.end > region.bytes {
            return Err(malformed("a range past its region"));
        }
        let start =
            usize::try_from(range.start).map_err(|_| malformed("a range past this host's word"))?;
        let length = usize::try_from(range.end - range.start)
            .map_err(|_| malformed("a range past this host's word"))?;
        // SAFETY: the region's pages are the caller's readable, writable memory, mapped until its
        // unregister answered `OK` (`register_region`'s contract), and the range lies inside them;
        // the `&mut self` borrow is the only view this model hands out while it lives. **The
        // caller's precondition** (the transfer engine's, 3a-2): no copy submitted and not yet
        // complete reads or writes `range` (an export's header range, which its copies never
        // cover and which is written once every card's job is enqueued, or an import's header,
        // read before any copy of it is submitted, as `write_spans`/`read_spans` hold today); a
        // region held after an uncertain loss is refused above.
        Ok(unsafe {
            std::slice::from_raw_parts_mut((region.address as usize + start) as *mut u8, length)
        })
    }

    fn unregister(&mut self, region: tenta_pool_runtime::HostRegionId) -> AmdPluginResult<()> {
        self.model.unregister_region(region.0)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use tenta_device::plugin::Status;
    use tenta_device::plugin::refusal::RefusalClass;
    use tenta_device::plugin::repr::{TRANSFER_FAILED, TRANSFER_PENDING};
    use tenta_pool_runtime::transfer::{ImportChain, Move, move_record};

    /// **An import move hands its device AMD's own record once** (the book's rule, the crate's
    /// `an_import_move_hands_its_true_record_once`, over AMD's records): a header miss decided at the
    /// enqueue keeps its reason (`OTHER`: no room cures it), copies that failed on a card name
    /// themselves with AMD's `copies_failed`, a second word hands none.
    #[test]
    fn an_import_move_hands_amds_own_record_once() {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        let header = super::super::import_miss::header(2048);
        let mut each = Move::new(
            19,
            MoveKind::ImportPrefix { slot: 3 },
            (4096, 0, 4096),
            (1, 2048),
            vec![1],
            0,
        );
        each.missed = true;
        each.miss = Some(header.clone());
        let failed = TransferStateRepr::of(TRANSFER_FAILED, Status::INVALID.0, 0);
        let copies = super::super::import_miss::copies_failed;
        assert_eq!(
            move_record(&mut each, &failed, copies),
            Some(header.clone())
        );
        assert_eq!(move_record(&mut each, &failed, copies), None);
        assert_eq!(
            super::super::reason::record_of(&header).map(|record| record.code),
            Some(Reason::OTHER),
            "a header miss is no room"
        );
        let mut each = Move::<AmdPluginRefusal>::new(
            19,
            MoveKind::ImportSeat { slot: 3 },
            (4096, 0, 4096),
            (1, 0),
            vec![1],
            0,
        );
        let lost = TransferStateRepr::of(TRANSFER_FAILED, Status::DEVICE_LOST.0, 0);
        assert_eq!(
            move_record(&mut each, &lost, copies),
            Some(super::super::import_miss::copies_failed(19))
        );
    }

    /// **The book's refusals are AMD's, byte for byte, at every site** (the step 3 note's "which
    /// words answer BUSY", AMD's half): each `BUSY` site of the shared book converts to
    /// `TransferPending` with the sentence AMD's book answered (status `BUSY`, class `Busy`), and each
    /// `INVALID` one to `MalformedStepPayload` (status `INVALID`); the header's refusals keep their
    /// texts and kinds.
    ///
    /// **Mutation.** Convert `Busy` to `MalformedStepPayload`, or change one sentence of the book: a
    /// row fails.
    #[test]
    fn every_busy_site_of_the_book_is_amds_transfer_pending() {
        let mut transfers = AsyncTransfers::default();
        let region = transfers.book.add_region(0x7000_0000, 8192);
        let of = |ticket, kind| {
            Move::<AmdPluginRefusal>::new(ticket, kind, (8192, 0, 8192), (1, 0), vec![region], 0)
        };
        for ticket in 1..=TRANSFER_IN_FLIGHT as u64 {
            transfers.book.moves.push(of(
                ticket,
                MoveKind::ImportSeat {
                    slot: ticket as u32,
                },
            ));
        }
        let pending = |refusal: AmdPluginRefusal, text: &str| {
            assert_eq!(refusal.status(), Status::BUSY, "{text}");
            assert_eq!(refusal.refusal_class(), RefusalClass::Busy, "{text}");
            assert_eq!(refusal, AmdPluginRefusal::TransferPending(text.to_owned()));
        };
        pending(
            transfers.book.admit_ticket(99).unwrap_err().into(),
            "8 transfers are in flight on this model; collect one first",
        );
        pending(
            transfers.book.admit_unregister(region).unwrap_err().into(),
            &format!("region {region} is named by a transfer in flight"),
        );
        pending(
            transfers.book.admit_not_moving(1).unwrap_err().into(),
            "seat 1 is named by a transfer in flight; collect it first",
        );
        pending(
            transfers.book.admit_ending(2).unwrap_err().into(),
            "seat 2 is named by a transfer in flight; collect it first",
        );
        pending(
            transfers.book.admit_seat_window(3).unwrap_err().into(),
            "seat 3 has a transfer in flight; collect it first",
        );
        pending(
            Book::<AmdPluginRefusal>::admit_collect(
                5,
                &TransferStateRepr::of(TRANSFER_PENDING, 0, 0),
            )
            .unwrap_err()
            .into(),
            "transfer 5 is still moving; poll it until it is done",
        );
        transfers.book.imports.insert(
            40,
            ImportChain {
                seat_image: false,
                image_bytes: 10 * 4096,
                range: (64, 7),
                next: 4096,
                positions: 64,
                ranges: Vec::new(),
                windows: vec![11, 12, 13, 14],
            },
        );
        pending(
            transfers
                .book
                .import_step(40, (false, 10 * 4096, (64, 7)), (4096, 4096))
                .unwrap_err()
                .into(),
            "the seat has 4 import windows in flight; collect one first",
        );
        // a held region's move is refused before any card's job, with the host slice's sentence
        transfers.book.hold(&[region]);
        pending(
            transfers.book.admit_unregister(region).unwrap_err().into(),
            &format!("region {region} is named by a transfer in flight"),
        );
        // the INVALID ones
        let invalid: AmdPluginRefusal = transfers.book.admit_ticket(1).unwrap_err().into();
        assert_eq!(invalid.status(), Status::INVALID);
        assert_eq!(
            invalid,
            AmdPluginRefusal::MalformedStepPayload(
                "a transfer ticket already in flight on this model"
            )
        );
        let segments = [TransferSegmentRepr {
            region: 99,
            offset: 0,
            length: 10,
        }];
        let invalid: AmdPluginRefusal =
            transfers.book.host_spans(&segments, 10).unwrap_err().into();
        assert_eq!(
            invalid,
            AmdPluginRefusal::MalformedStepPayload(
                "a transfer segment of a region this model never registered"
            )
        );
        // the header's refusals
        assert_eq!(
            header_refusal(HeaderIo::PastHeader),
            AmdPluginRefusal::MalformedStepPayload("a header window past the header")
        );
        assert_eq!(
            header_refusal(HeaderIo::PastSpans).status(),
            super::super::error::device_refusal(&std::io::Error::other("a header past its spans"))
                .status()
        );
    }

    /// **The pool's host regions answer the address each card maps a region at, and a card's share
    /// of the bound** (ADR-0069 step 2b-1, `AmdRegions`; fixed in slice 3a-0): every card's
    /// registration reserves a card address of its own, so byte `offset` of a region read by card
    /// `c` is card `c`'s address plus it, never the pages' host address and never another card's;
    /// nothing past the region or for a card that does not map it. A region's share of what may still
    /// register is the bound over the cards that each register one object of it.
    ///
    /// **Mutation.** Answer the host's address (the dead implementation before 3a-0), card 0's for
    /// every card, or an offset at the region's end: this fails.
    #[test]
    fn the_pools_regions_answer_each_cards_own_address_and_a_cards_share() {
        // recorded addresses of a region registered on the pair: the host's pages and each card's
        let (host, bytes) = (0x7f00_0000_0000_u64, 2 * TRANSFER_ALIGNMENT);
        let cards = [0x8000_1000_0000_u64, 0x8000_3000_0000];
        let card = |index: usize| cards.get(index).copied();
        let last = bytes - 1;
        assert_eq!(region_card_address(bytes, card(0), 0), Some(cards[0]));
        assert_eq!(
            region_card_address(bytes, card(1), last),
            Some(cards[1] + last)
        );
        for offset in [0, 4096, last] {
            let one = region_card_address(bytes, card(1), offset).unwrap();
            assert_ne!(
                one,
                host + offset,
                "card 1 reads at its own address, not the host's"
            );
            assert_ne!(
                Some(one),
                region_card_address(bytes, card(0), offset),
                "card 1's address is not card 0's"
            );
        }
        assert_eq!(region_card_address(bytes, card(0), bytes), None);
        assert_eq!(
            region_card_address(bytes, card(2), 0),
            None,
            "no third card"
        );
        // a card's share of the bound, past the regions held, as the limits answer it
        assert_eq!(registrable_share(Some(8 << 30), 0, 2), Some(4 << 30));
        assert_eq!(registrable_share(Some(8 << 30), 1 << 30, 2), Some(4 << 30));
        assert_eq!(
            registrable_share(Some(8 << 30), 1 << 30, 2).map(|more| more + (1 << 30)),
            Some(registered_bytes_most(
                BOOK_LIMITS,
                Some(8 << 30),
                1 << 30,
                2
            ))
        );
        assert_eq!(registrable_share(Some(8 << 30), 0, 0), Some(8 << 30));
        assert_eq!(registrable_share(None, 0, 2), None);
        // the book's figures are AMD's constants, and its limits fold them as AMD did
        assert_eq!(
            registered_bytes_most(BOOK_LIMITS, None, 1 << 30, 2),
            TRANSFER_SEGMENT_BYTES
        );
        assert_eq!(registered_bytes_most(BOOK_LIMITS, Some(8191), 0, 1), 4096);
        // a grant is whole pages at a page boundary
        let page = NonNull::new(TRANSFER_ALIGNMENT as usize as *mut u8).unwrap();
        // SAFETY: the grant is only checked, never registered
        assert!(unsafe { AmdRegionGrant::new(page, TRANSFER_ALIGNMENT) }.is_some());
        // SAFETY: as above
        assert!(unsafe { AmdRegionGrant::new(page, TRANSFER_ALIGNMENT + 1) }.is_none());
        let odd = NonNull::new((TRANSFER_ALIGNMENT + 8) as usize as *mut u8).unwrap();
        // SAFETY: as above
        assert!(unsafe { AmdRegionGrant::new(odd, TRANSFER_ALIGNMENT) }.is_none());
    }
}
