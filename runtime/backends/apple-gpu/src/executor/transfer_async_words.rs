// =============================================================================
// File: transfer_async_words.rs
// Description: ABI 54 group 44 `PrefixTransferAsync` on Metal (ADR-0069 step 3, the Apple GPU's A6): group 30's prefix
//              images and group 43's seat images moved between the shared-storage caches and host regions the host
//              registered, over the shared book and words (`tenta_pool_runtime::transfer`) and one card's job table
//              (`CardJobs`) whose queue copies at the submit. This file is the device side alone.
// Example: let id = backend.register_region(&workspace, grant)?; backend.enqueue_export_prefix(&t, &segs, 7)?;
// =============================================================================

//! **A copy is a `memcpy` on shared storage, done at the submit** (the adoption plan's 2.4): the queue's
//! [`CopyQueue::try_submit`] copies every copy of its submission inside the call and answers [`Submitted::Done`], a poll
//! is always done, nothing waits behind compute (every pass completes under the backend's lock before the word that
//! follows it runs), and nothing is ever in flight, so the queue is never lost uncertainly. A region is bookkeeping:
//! an id for the host's address and length ([`AppleRegions`]).
//!
//! **A copy resolves its place when it is submitted, never earlier**: the arenas move at every re-cut, map and unmap,
//! so a copy's card side names the image's body (a [`Loc::Record`] of [`BODY`], its offset the body's byte) and the
//! queue reads or writes it through the engine's own calls under the backend's lock, the same calls groups 30 and 43
//! make (`read_prefix_kv`, the handle's snapshot page, `read_seat_body`, `write_seat_body`), so the bytes group 44
//! moves are exactly the images those groups write and read (`TFPXFER1` v2, `TFSIAM01`). Every copy of a move is done
//! inside the word that enqueues it, so no copy spans a re-cut.
//!
//! **What a move holds between words**: an exported handle (its drop is `BUSY`), a seat an import, an export or a
//! chain names (every seat word asks [`AsyncMoves::admit_not_moving`]; a release, truncate or retire ends a chain), and
//! an import's mapped blocks ([`ImportPlan`], renamed where a cut moved them, `trim_released`). An import maps its
//! seat's blocks at the window that holds the header and writes each window into them as it is enqueued; the seat
//! stands at the image's positions only at the collect that lands it (`finish_seat_import`), and a give-back unmaps
//! what the import mapped (`abandon_seat_import`).
//!
//! **Worker hosting**: the bridge declares the group absent for a worker-hosted plugin (a region is the host's own
//! memory), so only an in-process plugin answers these words.

use super::seat_image_words::{admitted_body, seat_layout};
use super::seat_words::slot;
use super::share_words::SharedPrefix;
use super::transfer_words::{Missed, expected_layout, land};
use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult, EngineRecord};
use crate::error::MetalError;
use crate::ffi::HostRegion;
use crate::platform::{PlatformDevice, PlatformEngine};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Duration;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    PrefixTransferRepr, SeatContextRepr, SeatImageRepr, TransferAnswerRepr,
    TransferAsyncLimitsRepr, TransferSegmentRepr, TransferStateRepr,
};
use tenta_pool_runtime::transfer::{
    Began, Book, BookLimits, BookRefusal, CardPart, CodecError, CopyDirection, HeaderIo, HostSpan,
    ImageLayout, ImagePiece, ImportChain, MoveKind, PrefixHeld, SEAT_IMAGE_HEADER_BYTES,
    SeatImageRange, SeatTaken, Sharing, clip_pieces, part_spans, read_regions, seat_image_end,
    span_copies, write_header_window,
};
use tenta_pool_runtime::{
    ArenaId, BatchAt, CardJobs, CopyOp, CopyQueue, DeviceAddr, DeviceErrors, Failure, Fence,
    FenceState, HostRegionId, HostRegions, JobProgress, Loc, PoolRefusal, Resolve, Submitted,
};

/// **The host page a region is cut in** (16 KiB on this machine): a region is whole pages at a page boundary, and a
/// window of an image starts and, short of the image's end, ends on one.
pub(crate) const TRANSFER_PAGE_BYTES: usize = 16 * 1024;

/// **The Apple GPU's figures for the shared book**: eight moves in flight (a move holds nothing in flight, so the
/// bound is the host's bookkeeping, not the device's), one window of an import a seat in flight, regions and windows
/// of whole host pages, and no segment bound of the backend's own (the host's move pool, under `--ram`, bounds what
/// it registers).
const BOOK_LIMITS: BookLimits = BookLimits {
    in_flight: 8,
    windows_a_seat: 1,
    alignment: TRANSFER_PAGE_BYTES as u64,
    segment_bytes: !(TRANSFER_PAGE_BYTES as u64 - 1),
};

/// **The place a copy's card side names**: the image's body (its key/value bytes, then its state), read and written
/// through the engine's calls at the submit. Never an address: the arenas move.
const BODY: ArenaId = ArenaId(0);

/// A prefix export's key/value part (`read_prefix_kv`); a seat's body is one part.
const KV_PART: u32 = 0;

/// A prefix export's snapshot page (the handle's own host bytes).
const PAGE_PART: u32 = 1;

/// **The copies one call of the queue takes at most**: a `memcpy` has no device batch, so this bounds only the host's
/// bookkeeping of one call (the list of copies it holds while it copies them).
const MEMCPY_COPIES_A_CALL: usize = 1024;

/// **The most bytes one copy carries**: a `memcpy` has no cut of its own, so a copy is cut only where a span ends.
const COPY_BYTES_MOST: u64 = u64::MAX;

/// The miss of an image that is not this model's layout for its positions (group 30's sentence).
fn not_this_layout() -> String {
    "the image is not this model's layout for its positions".to_owned()
}

/// **The book's refusals as this backend's**: a word the book never takes is `INVALID` with its sentence, one it takes
/// later `BUSY` ([`AppleRefusal::TransferPending`]) with its sentence.
impl From<BookRefusal> for AppleRefusal {
    fn from(refusal: BookRefusal) -> Self {
        match refusal {
            BookRefusal::Invalid(why) => Self::MalformedStepPayload(why),
            BookRefusal::Busy(why) => Self::TransferPending(why),
        }
    }
}

fn header_refusal(error: HeaderIo<AppleRefusal>) -> AppleRefusal {
    match error {
        HeaderIo::Device(refusal) => refusal,
        HeaderIo::PastSpans => AppleRefusal::MalformedStepPayload("a header past its spans"),
        HeaderIo::PastHeader => {
            AppleRefusal::MalformedStepPayload("a header window past the header")
        }
    }
}

fn codec_refusal(_: CodecError) -> AppleRefusal {
    AppleRefusal::MalformedStepPayload("an image's pieces that do not match its spans")
}

fn no_transfer() -> AppleRefusal {
    AppleRefusal::NotComputed(
        "this model's engine moves no image asynchronously (an encoder, a speech model, a voice or a vision tower)"
            .to_owned(),
    )
}

// ---- the device's errors -------------------------------------------------------------------------------------------

/// The pool manager's refusals never reach this road (no block moves here); one that did is the manager's, by name.
fn pool_refusal_of(refusal: PoolRefusal) -> AppleRefusal {
    AppleRefusal::NotComputed(format!("the transfer queue refused: {refusal:?}"))
}

fn ordinary_busy(error: &AppleRefusal) -> bool {
    error.refusal_class() == tenta_device::plugin::refusal::RefusalClass::Busy
}

/// The lost class (`DEVICE_LOST`): no cut runs on this road, so nothing tears here.
fn torn_of(error: AppleRefusal) -> AppleRefusal {
    match error {
        lost @ AppleRefusal::Device(MetalError::Execution(_)) => lost,
        other => AppleRefusal::Device(MetalError::Execution(format!(
            "a transfer failed after it moved: {other:?}"
        ))),
    }
}

// ---- regions -------------------------------------------------------------------------------------------------------

/// **A region the host admitted for registration** (`register_region`): its host address and bytes, and the region
/// itself until the registration takes it.
pub(crate) struct AppleRegionGrant {
    address: u64,
    bytes: u64,
    region: Cell<Option<HostRegion>>,
}

impl AppleRegionGrant {
    /// The grant of an admitted region ([`HostRegion::admitted`]).
    pub(crate) fn new(region: HostRegion) -> Self {
        Self {
            address: region.address() as u64,
            bytes: region.len() as u64,
            region: Cell::new(Some(region)),
        }
    }
}

/// **A model's registered regions**: bookkeeping, an id for each region's address and length, counted from one as the
/// book counts them and never reused. On unified memory no card maps a region, so no card address is answered.
#[derive(Debug, Default)]
pub(super) struct AppleRegions {
    held: BTreeMap<u64, HostRegion>,
    next: u64,
}

impl AppleRegions {
    /// **The bytes of `region` from `offset`**, refused for a region this model never registered or a span past it.
    fn span(&mut self, region: HostRegionId, offset: u64, bytes: usize) -> AppleResult<&mut [u8]> {
        let offset = usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?;
        self.held
            .get_mut(&region.0)
            .ok_or(AppleRefusal::MalformedStepPayload(
                "a region this model never registered",
            ))?
            .bytes_mut(offset, bytes)
            .ok_or(AppleRefusal::OutOfRange)
    }
}

impl DeviceErrors for AppleRegions {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        pool_refusal_of(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        torn_of(error)
    }
}

impl HostRegions for AppleRegions {
    type Grant = HostRegion;

    /// No bound of the device's own: the host's move pool is under `--ram`, on the one memory.
    fn registrable(&self) -> Option<u64> {
        None
    }

    fn register(&mut self, grant: HostRegion) -> AppleResult<HostRegionId> {
        self.next += 1;
        self.held.insert(self.next, grant);
        Ok(HostRegionId(self.next))
    }

    /// No card maps a region: a copy reaches it through its host bytes.
    fn device_addr(&self, _card: usize, _region: HostRegionId, _offset: u64) -> Option<DeviceAddr> {
        None
    }

    fn host_slice(
        &mut self,
        region: HostRegionId,
        range: std::ops::Range<u64>,
    ) -> AppleResult<&mut [u8]> {
        let bytes = range
            .end
            .checked_sub(range.start)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(AppleRefusal::OutOfRange)?;
        self.span(region, range.start, bytes)
    }

    /// Nothing is ever in flight, so a registration goes back at once.
    fn unregister(&mut self, region: HostRegionId) -> AppleResult<()> {
        self.held
            .remove(&region.0)
            .map(|_| ())
            .ok_or(AppleRefusal::MalformedStepPayload(
                "a region this model never registered",
            ))
    }
}

// ---- the copy queue ------------------------------------------------------------------------------------------------

/// **What a job's copies read or write**, resolved at the submit.
#[derive(Clone, Debug)]
enum Body {
    /// No job is fed (an advance, a retire, an abandon).
    Idle,
    /// A handle's image: its blocks' key/value bytes ([`KV_PART`]) and its snapshot page ([`PAGE_PART`]).
    Prefix { handle: u64 },
    /// A seat's whole image, `[0, end)`: its blocks as they stand at the submit, then its state.
    SeatOut { seat: usize, end: usize },
    /// An import's seat, the range it lands and the blocks it mapped.
    SeatIn {
        seat: usize,
        range: (usize, usize),
        blocks: Vec<u32>,
    },
}

/// **The copy queue of one word**: the engine, the handles and the regions lent for the call, and what the job being
/// enqueued reads or writes. Every submission is done inside [`CopyQueue::try_submit`]; the first refusal is kept so
/// the enqueue answers it.
struct AppleCopies<'a> {
    engine: &'a mut PlatformEngine,
    shares: &'a BTreeMap<u64, SharedPrefix>,
    regions: &'a mut AppleRegions,
    body: Body,
    refused: Option<AppleRefusal>,
}

/// **Reads the body's bytes at `offset` of `part` into `into`** through the engine's calls (group 30's and 43's).
fn read_body(
    engine: &mut PlatformEngine,
    shares: &BTreeMap<u64, SharedPrefix>,
    body: &Body,
    (part, offset): (u32, u64),
    into: &mut [u8],
) -> AppleResult<()> {
    let offset = usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?;
    match body {
        Body::Prefix { handle } => {
            let held = shares
                .get(handle)
                .ok_or(AppleRefusal::MalformedStepPayload(
                    "an export of a handle this model no longer holds",
                ))?;
            if part == KV_PART {
                return engine.read_prefix_kv(&held.blocks, offset, into);
            }
            let page = held
                .page
                .as_ref()
                .and_then(|page| page.bytes().get(offset..offset + into.len()))
                .ok_or(AppleRefusal::OutOfRange)?;
            into.copy_from_slice(page);
            Ok(())
        }
        Body::SeatOut { seat, end } => {
            let blocks = engine.seat_range_blocks(*seat, 0, *end)?.ok_or(
                AppleRefusal::MalformedStepPayload(
                    "a seat export of a seat that no longer holds its image",
                ),
            )?;
            engine.read_seat_body(*seat, &blocks, offset, into)
        }
        Body::Idle | Body::SeatIn { .. } => Err(AppleRefusal::MalformedStepPayload(
            "a copy toward the host on a job that writes the device",
        )),
    }
}

/// **Writes `from` at `offset` of an import's body**, its blocks checked to be still the seat's first.
fn write_body(
    engine: &mut PlatformEngine,
    body: &Body,
    offset: u64,
    from: &[u8],
) -> AppleResult<()> {
    let offset = usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?;
    match body {
        Body::SeatIn {
            seat,
            range,
            blocks,
        } => {
            if !engine.seat_import_holds(*seat, *range, blocks)? {
                return Err(AppleRefusal::MalformedStepPayload(
                    "an import into a seat released or cut while its image was received",
                ));
            }
            engine.write_seat_body(*seat, blocks, offset, from)
        }
        Body::Idle | Body::Prefix { .. } | Body::SeatOut { .. } => Err(
            AppleRefusal::MalformedStepPayload("a copy toward the device on a job that reads it"),
        ),
    }
}

impl DeviceErrors for AppleCopies<'_> {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        pool_refusal_of(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        torn_of(error)
    }
}

/// **No place of this queue is an address**: a copy names the image's body, which the engine reads and writes.
impl Resolve for AppleCopies<'_> {
    fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
        Vec::new()
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl CopyQueue for AppleCopies<'_> {
    fn copy_bytes_most(&self) -> u64 {
        COPY_BYTES_MOST
    }

    fn copies_a_submission(&self) -> usize {
        MEMCPY_COPIES_A_CALL
    }

    /// Nothing is held in flight: a submission is done in its call.
    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        0
    }

    /// Every pass completes under the backend's lock before the word that follows it, so a copy reads and writes its
    /// places as the compute work left them, with no wait.
    fn after_compute(&mut self) -> AppleResult<()> {
        Ok(())
    }

    /// **Copies every copy now** between the host's region and the image's body, answering [`Submitted::Done`]; the
    /// first refusal is the queue's failure (kept for the enqueue's answer).
    fn try_submit(&mut self, copies: &[CopyOp]) -> AppleResult<Submitted> {
        let copied = (|| {
            if copies.len() > MEMCPY_COPIES_A_CALL {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a submission past the copies it carries",
                ));
            }
            let Self {
                engine,
                shares,
                regions,
                body,
                ..
            } = self;
            for copy in copies {
                let bytes = usize::try_from(copy.bytes).map_err(|_| AppleRefusal::OutOfRange)?;
                match (copy.src, copy.dst) {
                    (
                        Loc::Record {
                            arena,
                            slot,
                            offset,
                        },
                        Loc::Region { region, offset: at },
                    ) if arena == BODY => {
                        let into = regions.span(region, at, bytes)?;
                        read_body(engine, shares, body, (slot, offset), into)?;
                    }
                    (Loc::Region { region, offset: at }, Loc::Record { arena, offset, .. })
                        if arena == BODY =>
                    {
                        let from = regions.span(region, at, bytes)?;
                        write_body(engine, body, offset, from)?;
                    }
                    _ => {
                        return Err(AppleRefusal::MalformedStepPayload(
                            "a copy between places this device does not move",
                        ));
                    }
                }
            }
            Ok(Submitted::Done)
        })();
        if let Err(refusal) = &copied {
            self.refused.get_or_insert_with(|| refusal.clone());
        }
        copied
    }

    fn poll(&mut self, _fence: Fence) -> FenceState {
        FenceState::Done
    }

    fn wait(&mut self, _fence: Fence, _timeout: Duration) -> AppleResult<()> {
        Ok(())
    }

    fn stall_is_loss(&self) -> Duration {
        Duration::from_secs(60)
    }

    /// **A failure is certain**: nothing of a copy runs after its call returned.
    fn lose(&mut self) -> Failure {
        Failure::MoveFailed
    }

    fn settle_staging(&mut self) -> AppleResult<()> {
        Ok(())
    }
}

// ---- a model's moves -----------------------------------------------------------------------------------------------

/// **What an import took** at the window that holds the header: the seat, the range it lands at, the blocks it mapped
/// and the body's bytes the copies write (the key/value bytes and the state; a drafter section another writer carried
/// is skipped).
#[derive(Debug)]
struct ImportPlan {
    seat: usize,
    range: (usize, usize),
    blocks: Vec<u32>,
    body: usize,
}

/// **A model's group 44 state**: the shared book, the registered regions, the imports that took seats, and the
/// model's fence. The card's one job table is the engine's seat pool's (`crate::pool_copies::PoolJobs`: the pool's
/// spills and fills are jobs of it too); `cardless` is the table of an engine with no seat pool, which moves nothing.
#[derive(Debug)]
pub(super) struct AsyncMoves {
    book: Book<Missed>,
    cardless: crate::pool_copies::PoolJobs,
    regions: AppleRegions,
    imports: BTreeMap<u32, ImportPlan>,
    fenced: Option<String>,
}

impl Default for AsyncMoves {
    fn default() -> Self {
        Self {
            book: Book::new(BOOK_LIMITS),
            cardless: crate::pool_copies::PoolJobs::default(),
            regions: AppleRegions::default(),
            imports: BTreeMap::new(),
            fenced: None,
        }
    }
}

impl AsyncMoves {
    /// Whether a move in flight exports the prefix handle `handle` (its drop answers `BUSY`).
    pub(super) fn exports_handle(&self, handle: u64) -> bool {
        self.book.exports_handle(handle)
    }

    /// **Refuses a word naming a seat a move holds** (`BUSY`): an import-pending seat takes no word, an export-pending
    /// one no word that would change what its copies read.
    pub(super) fn admit_not_moving(&self, seat: usize) -> AppleResult<()> {
        let slot = u32::try_from(seat).map_err(|_| AppleRefusal::OutOfRange)?;
        Ok(self.book.admit_not_moving(slot)?)
    }

    /// **Renames the blocks every import took** where a cut moved them below it (`trim_released`): the windows still to
    /// come, and the landing, find them where the seat's row now names them.
    pub(super) fn rename_blocks(&mut self, rename: impl Fn(&mut [u32])) {
        for plan in self.imports.values_mut() {
            rename(&mut plan.blocks);
        }
    }
}

/// **One model's group 44 moves, lent for one word**: its record (engine, handles, group 30 and 43 state, moves) and
/// its device. It is the shared traits' model and its own one card.
pub(super) struct AppleTransfer<'a> {
    record: &'a mut EngineRecord,
    device: &'a PlatformDevice,
    model: u64,
}

/// **The word's end refreshes the holds** (the book may have changed after the last copy).
impl Drop for AppleTransfer<'_> {
    fn drop(&mut self) {
        self.refresh_holds();
    }
}

/// The pieces of a prefix image's body: its key/value bytes, then its snapshot page where it holds one.
fn prefix_pieces(kv_bytes: usize, state_bytes: usize) -> Vec<ImagePiece> {
    let mut pieces = vec![ImagePiece {
        image: 0,
        place: Loc::Record {
            arena: BODY,
            slot: KV_PART,
            offset: 0,
        },
        bytes: kv_bytes,
    }];
    if state_bytes > 0 {
        pieces.push(ImagePiece {
            image: kv_bytes,
            place: Loc::Record {
                arena: BODY,
                slot: PAGE_PART,
                offset: 0,
            },
            bytes: state_bytes,
        });
    }
    pieces
}

/// A seat image's body (or an import's) as one piece.
fn body_piece(bytes: usize) -> Vec<ImagePiece> {
    vec![ImagePiece {
        image: 0,
        place: Loc::Record {
            arena: BODY,
            slot: KV_PART,
            offset: 0,
        },
        bytes,
    }]
}

fn usize_of(bytes: u64) -> AppleResult<usize> {
    usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)
}

impl AppleTransfer<'_> {
    /// **Runs `call` over the card's one job table and its queue lent for it** (the engine's seat pool's,
    /// `crate::pool_copies::PoolJobs`: a body copy is done in the call behind every block copy already queued), `body`
    /// what the job being enqueued moves; the body copies' first refusal answered beside. The table is taken out of the
    /// engine for the call (the body copies read and write through the engine) and put back with what the moves hold
    /// now (the seats they name, the blocks an import took), which the pool's spill roads read.
    fn with_queue<R>(
        &mut self,
        body: Body,
        call: impl FnOnce(&mut CardJobs, &mut crate::pool_copies::PoolCardQueue<'_>) -> R,
    ) -> (R, Option<AppleRefusal>) {
        let EngineRecord {
            engine,
            shares,
            moves,
            ..
        } = &mut *self.record;
        let mut jobs = match engine.pool_jobs_mut() {
            Some(jobs) => std::mem::take(jobs),
            None => std::mem::take(&mut moves.cardless),
        };
        let AsyncMoves {
            regions,
            book,
            imports,
            ..
        } = moves;
        let mut copies = AppleCopies {
            engine,
            shares,
            regions,
            body,
            refused: None,
        };
        let answer = jobs.lend_with_body(
            &mut |list: &[CopyOp]| copies.try_submit(list).map(|_| ()),
            call,
        );
        let refused = copies.refused;
        let _ = (book, imports);
        match engine.pool_jobs_mut() {
            Some(slot) => *slot = jobs,
            None => moves.cardless = jobs,
        }
        self.refresh_holds();
        (answer, refused)
    }

    /// **Writes what the moves hold now into the pool** (the seats the book names, the blocks an import took), which the
    /// pool's spill roads read as `MoveHolds`: after every enqueue, advance or retire, before an import maps its
    /// seat's blocks, and when the word ends (the lend's drop), so no road in or after the word reads a stale hold.
    fn refresh_holds(&mut self) {
        let EngineRecord { engine, moves, .. } = &mut *self.record;
        let seats = (0..engine.seat_count())
            .filter(|&seat| {
                u32::try_from(seat).is_ok_and(|slot| {
                    moves.book.imports_into(slot)
                        || moves.book.exports_seat(slot)
                        || moves.book.chains_seat(slot)
                })
            })
            .collect();
        let blocks = moves
            .imports
            .values()
            .flat_map(|plan| plan.blocks.iter().copied())
            .collect();
        if let Some(jobs) = engine.pool_jobs_mut() {
            jobs.set_moving(seats, blocks);
        }
    }

    /// The card's one job table, read where it is now (the engine's seat pool's, or the cardless one).
    fn card_jobs(&mut self) -> &mut CardJobs {
        let EngineRecord { engine, moves, .. } = &mut *self.record;
        match engine.pool_jobs_mut() {
            Some(jobs) => jobs.table_mut(),
            None => moves.cardless.table_mut(),
        }
    }

    /// **Enqueues `ticket`'s job of one card part going `toward` the device or the host**: the part's `pieces` cut to
    /// `within`, the window's share of the part, and laid into `spans`; every copy is done in the call. A copy the
    /// device refuses gives the job up and answers its refusal (the shared table fails every job of the card with it,
    /// its rule for a queue that fails). Bytes of the part past its pieces (a drafter section) are no copy's.
    fn enqueue_part(
        &mut self,
        ticket: u64,
        toward: CopyDirection,
        (body, pieces): (Body, Vec<ImagePiece>),
        (spans, (from, to)): (&[HostSpan], (usize, usize)),
    ) -> AppleResult<()> {
        let total: usize = pieces.iter().map(|piece| piece.bytes).sum();
        let upto = to.min(total);
        let copies = if from < upto {
            let clipped = clip_pieces(&pieces, (from, upto)).map_err(codec_refusal)?;
            span_copies(
                &clipped,
                &part_spans(spans, 0, upto - from),
                toward,
                COPY_BYTES_MOST,
            )
            .map_err(codec_refusal)?
        } else {
            Vec::new()
        };
        let (enqueued, refused) = self.with_queue(body, |jobs, queue| {
            jobs.enqueue(
                queue,
                BatchAt::Elsewhere,
                ticket,
                Some(toward),
                copies,
                Vec::new(),
            )
        });
        enqueued?;
        if let Some(refusal) = refused {
            let _ = self.with_queue(Body::Idle, |jobs, queue| jobs.abandon(queue, ticket));
            return Err(refusal);
        }
        Ok(())
    }

    /// **Maps the seat's fresh blocks for a prefix image of `positions`** (group 30's room and miss rules), keeping the
    /// plan; a miss of room answers the bytes the pool lacks.
    fn take_prefix_seat(
        &mut self,
        slot_id: u32,
        positions: usize,
        layout: &ImageLayout,
    ) -> AppleResult<Began<Missed>> {
        let seat = slot(slot_id)?;
        let card = layout
            .cards
            .first()
            .copied()
            .ok_or(AppleRefusal::OutOfRange)?;
        match land(self.record, self.device, seat, positions, card.kv_bytes)? {
            Ok(blocks) => {
                self.record.moves.imports.insert(
                    slot_id,
                    ImportPlan {
                        seat,
                        range: (0, positions),
                        blocks,
                        body: usize_of(card.kv_bytes + card.state_bytes)?,
                    },
                );
                Ok(Began::Mapped)
            }
            Err(miss) => Ok(match miss.bytes_short() {
                Some(bytes_short) => Began::NoRoom { bytes_short },
                None => Began::Missed(miss),
            }),
        }
    }

    /// **An import's landing**: the seat stands at its range's end where its blocks are still its own; `false` (the
    /// import's blocks given back) otherwise.
    fn land_plan(&mut self, slot_id: u32) -> bool {
        let Some(plan) = self.record.moves.imports.remove(&slot_id) else {
            return false;
        };
        let landed =
            self.record
                .engine
                .finish_seat_import(self.device, plan.seat, plan.range, &plan.blocks);
        if landed.is_ok_and(|landed| landed) {
            return true;
        }
        let _ = self.record.engine.abandon_seat_import(
            self.device,
            plan.seat,
            plan.range,
            &plan.blocks,
        );
        false
    }

    /// **An import's seat given back** as it stood before the import took it, its plan forgotten; `false` where the
    /// engine could not.
    fn give_plan_back(&mut self, slot_id: u32) -> bool {
        match self.record.moves.imports.remove(&slot_id) {
            Some(plan) => self
                .record
                .engine
                .abandon_seat_import(self.device, plan.seat, plan.range, &plan.blocks)
                .is_ok(),
            None => true,
        }
    }

    fn holds_images(&self) -> bool {
        self.record.engine.shares_prefixes()
    }
}

// ---- the shared traits ---------------------------------------------------------------------------------------------

/// **The model is its own one card**: its job table, a queue lent per call.
impl tenta_pool_runtime::transfer::TransferCards for AppleTransfer<'_> {
    fn advance(&mut self) {
        let _ = self.with_queue(Body::Idle, |jobs, queue| {
            jobs.advance(queue, BatchAt::Elsewhere)
        });
    }

    fn progress(&mut self, ticket: u64) -> Option<JobProgress> {
        self.card_jobs().job(ticket)
    }

    fn cancel(&mut self, ticket: u64) {
        self.card_jobs().cancel(ticket);
    }

    fn retire(&mut self, ticket: u64) -> Option<JobProgress> {
        self.with_queue(Body::Idle, |jobs, queue| jobs.retire(queue, ticket))
            .0
    }

    fn abandon(&mut self, ticket: u64) {
        let _ = self.with_queue(Body::Idle, |jobs, queue| jobs.abandon(queue, ticket));
    }

    /// Only where the pool's copy thread was lost with a copy running: a body copy is done in its call.
    fn uncertain(&mut self) -> bool {
        self.card_jobs().uncertain()
    }
}

impl<'a> tenta_pool_runtime::transfer::TransferModel for AppleTransfer<'a> {
    type Miss = Missed;
    type Error = AppleRefusal;
    type Card = Self;

    fn book(&mut self) -> &mut Book<Missed> {
        &mut self.record.moves.book
    }

    fn book_ref(&self) -> &Book<Missed> {
        &self.record.moves.book
    }

    fn cards(&mut self) -> Vec<&mut Self> {
        vec![self]
    }

    fn unknown_ticket(_ticket: u64) -> AppleRefusal {
        AppleRefusal::MalformedStepPayload("a ticket this model holds no move of")
    }

    fn window_out_of_order(
        ticket: u64,
        slot: u32,
        offset: u64,
        first: Option<(u64, Option<u64>)>,
    ) -> AppleRefusal {
        AppleRefusal::TransferPending(format!(
            "ticket {ticket} is the window at {offset} of seat {slot}'s import chain; its first window still to \
             collect is {first:?}"
        ))
    }

    fn copies_failed(_ticket: u64) -> Missed {
        Missed::Other("the import's copies failed on the device".to_owned())
    }

    fn not_landed(_ticket: u64) -> Missed {
        Missed::Other(
            "the import's copies landed into a seat the device could not stand at".to_owned(),
        )
    }

    fn fence(&mut self, cause: String) -> AppleRefusal {
        self.record.moves.fenced = Some(cause.clone());
        AppleRefusal::NotComputed(format!("the model is fenced: {cause}"))
    }

    fn admit_unfenced(&self) -> AppleResult<()> {
        match &self.record.moves.fenced {
            Some(cause) => Err(AppleRefusal::NotComputed(format!(
                "the model is fenced: {cause}"
            ))),
            None => Ok(()),
        }
    }

    fn note_undone(
        &mut self,
        ticket: u64,
        kind: MoveKind,
        missed: bool,
        state: &TransferStateRepr,
    ) {
        eprintln!(
            "tenta-backend-apple-gpu transfer_undone model={} ticket={ticket} kind={kind:?} missed={missed} \
             state={state:?}",
            self.model
        );
    }

    fn note_chain_ended(&mut self, slot: u32, chain: &ImportChain) {
        eprintln!(
            "tenta-backend-apple-gpu import_chain_ended model={} slot={slot} next={} of={} windows_in_flight={}",
            self.model,
            chain.next,
            chain.image_bytes,
            chain.windows.len()
        );
    }

    /// **A whole import's landing** where it is done (`positions` past zero; a chain landed already): a seat that
    /// cannot stand at its image fences the model (the move held it, so nothing should have moved it).
    fn mark_written(&mut self, slot: u32, positions: Option<u64>) {
        if positions.is_some_and(|positions| positions > 0)
            && self.record.moves.imports.contains_key(&slot)
            && !self.land_plan(slot)
        {
            let _ = self.fence(format!(
                "seat {slot}'s import landed into blocks it no longer holds"
            ));
        }
    }

    fn give_import_seat_back(&mut self, slot: u32) {
        if !self.give_plan_back(slot) {
            let _ = self.fence(format!("an import's seat {slot} could not be given back"));
        }
    }

    fn note_imported(&mut self, _slot: u32, _positions: u64) {}

    fn empty_seat(&mut self, slot: u32) -> bool {
        self.give_plan_back(slot)
    }

    fn seat_image_written(&mut self, slot: u32, _positions: u64) -> bool {
        self.land_plan(slot)
    }

    fn land_import_chain(&mut self, slot: u32, _seat_image: bool, _positions: u64) -> bool {
        self.land_plan(slot)
    }

    /// The plan stays for the give-back that follows (the book gives the seat back next).
    fn drop_import_chain(&mut self, _slot: u32) {}

    /// The book's chain is the hold: every seat word asks it ([`AsyncMoves::admit_not_moving`]).
    fn hold_seat_for_export(&mut self, _slot: u32, _held: bool) {}
}

impl tenta_pool_runtime::transfer::TransferWords for AppleTransfer<'_> {
    /// A cut renames every handle itself (`trim_released`).
    fn rename_shared_blocks(&mut self) -> AppleResult<()> {
        Ok(())
    }

    fn prefix(&self, handle: u64) -> Option<PrefixHeld> {
        self.record.shares.get(&handle).map(|held| PrefixHeld {
            blocks: held.blocks.clone(),
            positions: held.positions,
            scope: held.scope,
            owner: held.owner,
            snapshot: held.page.is_some(),
        })
    }

    fn layout(&self, positions: usize) -> AppleResult<Option<ImageLayout>> {
        Ok(expected_layout(&self.record.engine, positions as u64))
    }

    fn sharing(&self) -> Option<Sharing> {
        let engine = &self.record.engine;
        if !engine.shares_prefixes() {
            None
        } else if engine.folds_recurrence() {
            Some(Sharing::Snapshots)
        } else {
            Some(Sharing::Blocks)
        }
    }

    /// A handle's snapshot page carries no drafter section here.
    fn snapshot_rings(&mut self, handle: u64) -> Option<Vec<u32>> {
        self.record
            .shares
            .get(&handle)
            .filter(|held| held.page.is_some())
            .map(|_| vec![0])
    }

    /// Group 30 stages nothing on this backend.
    fn forget_staged(&mut self) {}

    fn export_cards(
        &mut self,
        ticket: u64,
        held: &PrefixHeld,
        handle: u64,
        _sharing: Sharing,
        (parts, _ranges): (&[CardPart], &[(usize, usize)]),
    ) -> AppleResult<(usize, Option<AppleRefusal>)> {
        // the handle's blocks and page must be the layout's (group 30's `exported` rule), checked before any copy
        let card = expected_layout(&self.record.engine, held.positions)
            .and_then(|layout| layout.cards.first().copied())
            .ok_or_else(no_transfer)?;
        let page = self
            .record
            .shares
            .get(&handle)
            .and_then(|share| share.page.as_ref())
            .map_or(0, |page| page.bytes().len()) as u64;
        if page != card.state_bytes
            || held.blocks.len() as u64 * crate::placement::METAL_BLOCK_POSITIONS != held.positions
        {
            return Err(AppleRefusal::MalformedStepPayload(
                "a handle whose image is not this model's layout",
            ));
        }
        let Some(Some((spans, within))) = parts.first() else {
            return Ok((0, None));
        };
        let pieces = prefix_pieces(usize_of(card.kv_bytes)?, usize_of(card.state_bytes)?);
        match self.enqueue_part(
            ticket,
            CopyDirection::Out,
            (Body::Prefix { handle }, pieces),
            (spans, *within),
        ) {
            Ok(()) => Ok((1, None)),
            Err(refusal) => Ok((0, Some(refusal))),
        }
    }

    fn write_header(
        &mut self,
        spans: &[HostSpan],
        header: &[u8],
        window: (usize, usize),
    ) -> AppleResult<u64> {
        write_header_window(&mut self.record.moves.regions, spans, header, window)
            .map_err(header_refusal)
    }
}

impl tenta_pool_runtime::transfer::PrefixImport for AppleTransfer<'_> {
    fn admit_seat(&self, slot_id: u32) -> AppleResult<()> {
        self.record.engine.seat_figures(slot(slot_id)?).map(|_| ())
    }

    /// **A seat another word holds is `BUSY`**: a verify to commit, a step an enqueued ticket names (group 35), a
    /// group 30 or 43 image being received into it, or a group 44 move.
    fn admit_not_pending(&self, slot_id: u32) -> AppleResult<()> {
        let seat = slot(slot_id)?;
        if self.record.engine.verify_pending(seat)
            || super::async_words::seat_in_flight(self.model, seat)
        {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if self.record.transfer.receiving_slot() == Some(slot_id)
            || self.record.transfer.seat_imports.contains_key(&slot_id)
        {
            return Err(AppleRefusal::TransferPending(format!(
                "seat {slot_id} is receiving a group 30 or group 43 image"
            )));
        }
        self.record.moves.admit_not_moving(seat)
    }

    fn receiving_slot(&self) -> Option<u32> {
        self.record.transfer.receiving_slot()
    }

    fn seat_holds_positions(&self, slot_id: u32) -> bool {
        slot(slot_id).is_ok_and(|seat| !self.record.engine.seat_stands_at(seat, 0))
    }

    fn seat_held(why: &'static str) -> AppleRefusal {
        AppleRefusal::MalformedStepPayload(why)
    }

    /// The hybrid engine's imports come in windows; the dense engine's are whole.
    fn imports_in_windows(&self) -> bool {
        self.holds_images() && self.record.engine.folds_recurrence()
    }

    /// A prefix import's seat need not be acquired first (group 30's rule).
    fn ensure_seat(&mut self, _slot: u32) -> AppleResult<bool> {
        Ok(false)
    }

    /// (no import takes a seat here)
    fn give_made_seat_back(&mut self, _slot: u32) {}

    fn read_header(&mut self, spans: &[HostSpan], into: &mut [u8]) -> usize {
        read_regions(&mut self.record.moves.regions, spans, 0, into)
    }

    fn miss_no_layout(_positions: u64) -> Missed {
        Missed::Other("this model writes no image for those positions".to_owned())
    }

    fn miss_header(_positions: u64) -> Missed {
        Missed::Other(not_this_layout())
    }

    fn miss_length(_image_bytes: u64, _expected: Option<u64>, _positions: u64) -> Missed {
        Missed::Other(not_this_layout())
    }

    fn miss_no_sharing() -> Missed {
        Missed::Other("this model's engine shares no prefix".to_owned())
    }

    fn pools_short(bytes_short: u64) -> AppleRefusal {
        AppleRefusal::BudgetShort {
            asked: bytes_short,
            free: 0,
        }
    }

    fn begin_whole_import(
        &mut self,
        slot_id: u32,
        positions: usize,
        parts: &[Vec<HostSpan>],
        ticket: u64,
    ) -> AppleResult<Began<Missed>> {
        let Some(layout) = expected_layout(&self.record.engine, positions as u64) else {
            return Ok(Began::Missed(Self::miss_no_layout(positions as u64)));
        };
        match self.take_prefix_seat(slot_id, positions, &layout)? {
            Began::Mapped => {}
            other => return Ok(other),
        }
        let Some(plan) = self.record.moves.imports.get(&slot_id) else {
            return Ok(Began::Missed(Missed::Other(not_this_layout())));
        };
        let (body, pieces) = (
            Body::SeatIn {
                seat: plan.seat,
                range: plan.range,
                blocks: plan.blocks.clone(),
            },
            body_piece(plan.body),
        );
        let whole = plan.body;
        let spans = parts.first().map_or(&[][..], Vec::as_slice);
        if let Err(refusal) = self.enqueue_part(
            ticket,
            CopyDirection::In,
            (body, pieces),
            (spans, (0, whole)),
        ) {
            let _ = self.give_plan_back(slot_id);
            return Err(refusal);
        }
        Ok(Began::Copying(1))
    }

    fn map_import_cards(
        &mut self,
        slot_id: u32,
        positions: usize,
        parsed: &ImageLayout,
    ) -> AppleResult<Began<Missed>> {
        let Some(card) = parsed.cards.first() else {
            return Ok(Began::Missed(Missed::Other(not_this_layout())));
        };
        if card.ring != 0 {
            return Ok(Began::Missed(Missed::Other(
                "the image carries a drafter section this model does not take".to_owned(),
            )));
        }
        self.take_prefix_seat(slot_id, positions, parsed)
    }

    fn import_window_cards(
        &mut self,
        ticket: u64,
        slot_id: u32,
        parts: &[CardPart],
    ) -> (usize, Option<AppleRefusal>) {
        let Some(Some((spans, within))) = parts.first() else {
            return (parts.len(), None);
        };
        let Some(plan) = self.record.moves.imports.get(&slot_id) else {
            return (
                0,
                Some(AppleRefusal::MalformedStepPayload(
                    "an import window of a seat no import took",
                )),
            );
        };
        let moved = (
            Body::SeatIn {
                seat: plan.seat,
                range: plan.range,
                blocks: plan.blocks.clone(),
            },
            body_piece(plan.body),
        );
        match self.enqueue_part(ticket, CopyDirection::In, moved, (spans, *within)) {
            Ok(()) => (1, None),
            Err(refusal) => (0, Some(refusal)),
        }
    }
}

/// **A card's part of a seat image** as the shared seat words carry it: the positions it stands at, its key/value
/// bytes, its state bytes (a drafter section another writer carried included) and the body's bytes this backend moves.
#[derive(Debug)]
pub(super) struct AppleSeatPart {
    positions: usize,
    kv_bytes: u64,
    state_bytes: u64,
    body: usize,
}

impl tenta_pool_runtime::transfer::SeatWords for AppleTransfer<'_> {
    type Part = AppleSeatPart;

    fn part_figures(part: &AppleSeatPart) -> (usize, u64, u64) {
        (part.positions, part.kv_bytes, part.state_bytes)
    }

    fn seat_acquired(&self, slot_id: u32) -> bool {
        slot(slot_id).is_ok_and(|seat| self.record.engine.seat_acquired(seat))
    }

    /// **The whole seat** (`[0, held)`): its image as group 43 writes it, no drafter section (this backend writes none,
    /// whatever `flags` ask); `None` for a seat that moves as no image now.
    fn seat_parts(&mut self, slot_id: u32, _flags: u32) -> AppleResult<Option<Vec<AppleSeatPart>>> {
        let seat = slot(slot_id)?;
        let engine = &self.record.engine;
        if !engine.shares_prefixes() {
            return Ok(None);
        }
        let end = engine.seat_figures(seat)?.held_positions;
        let Some(layout) = seat_layout(engine, 0, end) else {
            return Ok(None);
        };
        if engine.seat_range_blocks(seat, 0, usize_of(end)?)?.is_none() {
            return Ok(None);
        }
        Ok(Some(vec![AppleSeatPart {
            positions: usize_of(end)?,
            kv_bytes: layout.kv_bytes,
            state_bytes: layout.state_bytes,
            body: usize_of(layout.kv_bytes + layout.state_bytes)?,
        }]))
    }

    fn export_seat_cards(
        &mut self,
        ticket: u64,
        slot_id: u32,
        parts: &[AppleSeatPart],
        spans: &[CardPart],
    ) -> (usize, Option<AppleRefusal>) {
        let (Some(part), Some(Some((spans, within)))) = (parts.first(), spans.first()) else {
            return (parts.len(), None);
        };
        let seat = match slot(slot_id) {
            Ok(seat) => seat,
            Err(refusal) => return (0, Some(refusal)),
        };
        let moved = (
            Body::SeatOut {
                seat,
                end: part.positions,
            },
            body_piece(part.body),
        );
        match self.enqueue_part(ticket, CopyDirection::Out, moved, (spans, *within)) {
            Ok(()) => (1, None),
            Err(refusal) => (0, Some(refusal)),
        }
    }

    /// **The seat's blocks for the image whose header is `first`** (group 43's rules): the seat standing at exactly
    /// the range's start, the header this model's for the range (a drafter section another writer carried is skipped),
    /// then the range's fresh blocks mapped, or the pool's shortage with nothing taken.
    fn take_seat_parts(
        &mut self,
        slot_id: u32,
        image: &SeatImageRepr,
        first: &[u8],
    ) -> AppleResult<SeatTaken<AppleSeatPart, Missed, AppleRefusal>> {
        let seat = slot(slot_id)?;
        let engine = &self.record.engine;
        if !engine.shares_prefixes() {
            return Ok(SeatTaken::Missed(Missed::Other(
                "this model's engine moves no seat image".to_owned(),
            )));
        }
        let start = usize_of(image.start)?;
        if !engine.seat_stands_at(seat, start) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a seat image imported into a seat that does not stand at its start",
            ));
        }
        let not_this = || {
            SeatTaken::Missed(Missed::Other(
                "the seat image is not this model's layout for its range".to_owned(),
            ))
        };
        let Some(end) = seat_image_end(first) else {
            return Ok(not_this());
        };
        let end_at = usize_of(end)?;
        let (Some(body), Some(bare)) = (
            admitted_body(engine, image, end_at, first),
            seat_layout(engine, image.start, end),
        ) else {
            return Ok(not_this());
        };
        // the card's state part as the header names it: the state, then a drafter section another writer carried
        let state_bytes = image
            .image_bytes
            .saturating_sub(SEAT_IMAGE_HEADER_BYTES as u64 + bare.kv_bytes);
        let range = (start, end_at);
        // the book's holds as they stand before the import's room road may spill another seat
        self.refresh_holds();
        match self
            .record
            .engine
            .begin_seat_import(self.device, seat, range)?
        {
            Ok(blocks) => {
                self.record.moves.imports.insert(
                    slot_id,
                    ImportPlan {
                        seat,
                        range,
                        blocks,
                        body,
                    },
                );
                Ok(SeatTaken::Parts(vec![AppleSeatPart {
                    positions: end_at,
                    kv_bytes: bare.kv_bytes,
                    state_bytes,
                    body,
                }]))
            }
            Err(_pool) => {
                // nothing taken: a shortage the host waits on, unless the image can never be placed
                let engine = &self.record.engine;
                let blocks = image
                    .len
                    .div_ceil(crate::placement::METAL_BLOCK_POSITIONS)
                    .max(1);
                let fit = engine.import_fit(blocks);
                if fit.never() {
                    return Ok(SeatTaken::Missed(Missed::NeverFits(fit.detail())));
                }
                if engine.batch_room(&[(seat, end_at)]) == crate::placement::BatchRoom::Never {
                    return Ok(SeatTaken::Missed(Missed::Other(
                        "the seat image does not fit the seat's window at any room".to_owned(),
                    )));
                }
                Ok(SeatTaken::Short(
                    <Self as tenta_pool_runtime::transfer::PrefixImport>::pools_short(body as u64),
                ))
            }
        }
    }

    fn miss_seat_header(_len: u64) -> Missed {
        Missed::Other("a seat image whose header the spans cannot hold".to_owned())
    }

    fn seats_rewind(&self) -> bool {
        !self.record.engine.folds_recurrence()
    }

    fn miss_seat_range(range: SeatImageRange) -> Missed {
        Missed::Range(range.to_string())
    }

    /// The take mapped the seat's blocks already.
    fn open_seat_cards(&mut self, _slot: u32, _parts: &[AppleSeatPart]) -> AppleResult<()> {
        Ok(())
    }
}

impl tenta_pool_runtime::transfer::RegionWords for AppleTransfer<'_> {
    type Grant = AppleRegionGrant;
    type Cards = HostRegionId;

    fn grant_extent(grant: &AppleRegionGrant) -> (u64, u64) {
        (grant.address, grant.bytes)
    }

    fn register_cards(&mut self, grant: &AppleRegionGrant) -> AppleResult<HostRegionId> {
        if !self.holds_images() {
            return Err(no_transfer());
        }
        let region = grant
            .region
            .take()
            .ok_or(AppleRefusal::MalformedStepPayload(
                "a region registered twice",
            ))?;
        self.record.moves.regions.register(region)
    }

    /// **The registration is numbered as the book numbers the region** (both count successful registrations from one,
    /// never reused): a span names the book's id; a model where they part is fenced.
    fn keep_cards(&mut self, id: u64, cards: HostRegionId) {
        if cards.0 != id {
            let _ = tenta_pool_runtime::transfer::TransferModel::fence(
                self,
                format!("region {id} was registered on the device as {}", cards.0),
            );
        }
    }

    fn give_back_cards(&mut self, id: u64) -> AppleResult<()> {
        self.record.moves.regions.unregister(HostRegionId(id))
    }

    fn registrable(&self) -> Option<u64> {
        self.record.moves.regions.registrable()
    }

    fn region_cards(&self) -> u64 {
        1
    }
}

// ---- the words -----------------------------------------------------------------------------------------------------

impl AppleBackend {
    /// **The model's moves lent for one word**, every move advanced first (what every group 44 word does).
    fn transfer_of(&mut self, model: u64) -> AppleResult<AppleTransfer<'_>> {
        let device = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let device = &self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?
            .device;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let mut transfer = AppleTransfer {
            record,
            device,
            model,
        };
        tenta_pool_runtime::transfer::advance(&mut transfer);
        // the word's round boundary: the pool's landed spill jobs committed (their table moves read by this word)
        transfer.record.engine.settle_spill_jobs(transfer.device)?;
        Ok(transfer)
    }

    /// **Refuses a seat word while a group 44 move holds the seat** (`BUSY`): the steps, prompts, verifies, drafts,
    /// publishes, attaches, reservations, grafts, parks and group 30 and 43 moves of a seat ask it. It is each such
    /// word's round boundary too: the pool's spill jobs that landed are committed first (NVIDIA's every-word settle,
    /// `crate::pool_spill::settle`), so the word reads the table as the landed jobs left it.
    pub(super) fn admit_unmoved(&mut self, model: u64, seat: usize) -> AppleResult<()> {
        self.settle_spill_jobs(model)?;
        self.admit_unmoved_settled(model, seat)
    }

    /// [`Self::admit_unmoved`] in a word that settled the spill jobs already (a batch's loop over its seats).
    pub(super) fn admit_unmoved_settled(&self, model: u64, seat: usize) -> AppleResult<()> {
        match self.engines.get(&model) {
            Some(record) => {
                // a seat a live chained round holds takes no other word but the round's own (ABI 44 group 41,
                // ADR-0013 amendment of 2026-11-06: `BUSY`, no effect)
                if record.chained.holds_seat(seat) {
                    return Err(AppleRefusal::ChainWaits(
                        tenta_pool_runtime::tickets::CHAINED_ROUND_IN_FLIGHT,
                    ));
                }
                record.moves.admit_not_moving(seat)
            }
            None => Ok(()),
        }
    }

    /// **Commits the model's landed spill jobs** (`PlatformEngine::settle_spill_jobs`): nothing for a model with no
    /// engine, device or disk store; a queue lost uncertainly under a job is the word's refusal, which fences the model.
    pub(super) fn settle_spill_jobs(&mut self, model: u64) -> AppleResult<()> {
        let Some(device) = self.models.get(&model).map(|held| held.device) else {
            return Ok(());
        };
        let Some(device) = self.devices.get(&device).map(|held| &held.device) else {
            return Ok(());
        };
        match self.engines.get_mut(&model) {
            Some(record) => record.engine.settle_spill_jobs(device),
            None => Ok(()),
        }
    }

    /// **Runs `word` (a release, retire or truncate of `slot`) as the end of the seat's export or import chain**
    /// between windows (the book's rule): `BUSY` while a window of it is in flight; an import chain is given back
    /// after `admit`, the word's own refusals, so a refused word changes nothing.
    pub(super) fn ending_chain<R>(
        &mut self,
        model: u64,
        slot_id: u32,
        admit: impl FnOnce(&PlatformEngine) -> AppleResult<()>,
        word: impl FnOnce(&mut PlatformEngine, &PlatformDevice) -> AppleResult<R>,
    ) -> AppleResult<R> {
        let mut transfer = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::ending_export_chain(
            &mut transfer,
            slot_id,
            |transfer| admit(&transfer.record.engine),
            |transfer| word(&mut transfer.record.engine, transfer.device),
        )
    }

    /// The model a group 44 word naming the workspace is for.
    fn admit_transfer_workspace(
        &mut self,
        workspace: &SeatContextRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_workspace_seat(workspace, function)
    }

    /// **`register_region`**: the admitted region registered for the model, answering its id; a refusal registers
    /// nothing.
    pub(crate) fn register_region(
        &mut self,
        workspace: &SeatContextRepr,
        grant: AppleRegionGrant,
    ) -> AppleResult<u64> {
        let model = self.admit_transfer_workspace(workspace, GroupFunction::RegisterRegion)?;
        let mut transfer = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::register_region(&mut transfer, &grant)
    }

    /// **`unregister_region`**: `OK` once the registration is given back (at once: nothing is ever in flight); `BUSY`
    /// while a move names the region.
    pub(crate) fn unregister_region(
        &mut self,
        workspace: &SeatContextRepr,
        id: u64,
    ) -> AppleResult<()> {
        let model = self.admit_transfer_workspace(workspace, GroupFunction::UnregisterRegion)?;
        let mut transfer = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::unregister_region(&mut transfer, id)
    }

    fn admit_prefix_move(
        &mut self,
        transfer: &PrefixTransferRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        transfer
            .admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("PrefixTransferRepr"))?;
        self.admit_share_seat(&transfer.share, function)
    }

    fn admit_seat_move(
        &mut self,
        image: &SeatImageRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        image
            .admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("SeatImageRepr"))?;
        self.admit_seat(&image.seat, function)
    }

    /// **`enqueue_export_prefix`** (the book's word): a held handle's image, or a window of it, copied into the
    /// segments now.
    pub(crate) fn enqueue_export_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AppleResult<()> {
        let model = self.admit_prefix_move(transfer, GroupFunction::EnqueueExportPrefix)?;
        let mut moves = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::enqueue_export_prefix(&mut moves, transfer, segments, ticket)
    }

    /// **`enqueue_import_prefix`** (the book's word): the dense engine's whole image, or the hybrid engine's window,
    /// written into the empty seat now; the seat stands at the image's positions at the collect that lands it.
    pub(crate) fn enqueue_import_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AppleResult<()> {
        let model = self.admit_prefix_move(transfer, GroupFunction::EnqueueImportPrefix)?;
        let mut moves = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::enqueue_import_prefix(&mut moves, transfer, segments, ticket)
    }

    /// **`enqueue_export_seat`** (the book's word): the seat's whole image, or a window of a chain, copied now.
    pub(crate) fn enqueue_export_seat(
        &mut self,
        image: &SeatImageRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AppleResult<()> {
        let model = self.admit_seat_move(image, GroupFunction::EnqueueExportSeat)?;
        let mut moves = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::enqueue_export_seat(&mut moves, image, segments, ticket)
    }

    /// **`enqueue_import_seat`** (the book's word): a window of a seat image written into the seat now.
    pub(crate) fn enqueue_import_seat(
        &mut self,
        image: &SeatImageRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> AppleResult<()> {
        let model = self.admit_seat_move(image, GroupFunction::EnqueueImportSeat)?;
        let mut moves = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::enqueue_import_seat(&mut moves, image, segments, ticket)
    }

    /// **`poll_transfer`**: where the move stands, an import's miss or failure said in the device's record at the first
    /// poll that answers it `FAILED`.
    pub(crate) fn poll_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> AppleResult<TransferStateRepr> {
        let model = self.admit_transfer_workspace(workspace, GroupFunction::PollTransfer)?;
        let mut moves = self.transfer_of(model)?;
        let (state, record) = tenta_pool_runtime::transfer::poll(&mut moves, ticket)?;
        if let Some(miss) = record {
            miss.note();
        }
        Ok(state)
    }

    /// **`cancel_transfer`**: nothing more of the move is fed (every copy of it is done already).
    pub(crate) fn cancel_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> AppleResult<()> {
        let model = self.admit_transfer_workspace(workspace, GroupFunction::CancelTransfer)?;
        let mut moves = self.transfer_of(model)?;
        tenta_pool_runtime::transfer::cancel(&mut moves, ticket)
    }

    /// **`collect_transfer`**: the move retired and what it did, an import that did not land said in the device's
    /// record where no poll said it.
    pub(crate) fn collect_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> AppleResult<TransferAnswerRepr> {
        let model = self.admit_transfer_workspace(workspace, GroupFunction::CollectTransfer)?;
        let mut moves = self.transfer_of(model)?;
        let (answer, record) = tenta_pool_runtime::transfer::collect(&mut moves, ticket)?;
        if let Some(miss) = record {
            miss.note();
        }
        Ok(answer)
    }

    /// **`get_transfer_async_limits`**: the book's fold of [`BOOK_LIMITS`] over one card and no registration bound.
    pub(crate) fn get_transfer_async_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> AppleResult<TransferAsyncLimitsRepr> {
        let model =
            self.admit_transfer_workspace(workspace, GroupFunction::GetTransferAsyncLimits)?;
        let moves = self.transfer_of(model)?;
        Ok(tenta_pool_runtime::transfer::transfer_async_limits(&moves))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::repr::MutSliceRepr;

    /// Whole pages of host memory at a page boundary, owned by the test.
    struct Pages {
        bytes: Vec<u8>,
        at: usize,
        len: usize,
    }

    impl Pages {
        fn new(pages: usize) -> Self {
            let len = pages * TRANSFER_PAGE_BYTES;
            let bytes = vec![0_u8; len + TRANSFER_PAGE_BYTES];
            let at = (bytes.as_ptr() as usize).next_multiple_of(TRANSFER_PAGE_BYTES)
                - bytes.as_ptr() as usize;
            Self { bytes, at, len }
        }

        fn slice(&mut self, from: usize, len: usize) -> MutSliceRepr<u8> {
            MutSliceRepr {
                ptr: self.bytes[self.at + from..].as_mut_ptr(),
                len,
            }
        }
    }

    /// **A region is admitted only as whole pages at a page boundary** (the limits' alignment), never empty or null.
    ///
    /// **Mutation.** Drop the alignment check of `HostRegion::admitted`: the half-page region is admitted and this
    /// fails.
    #[test]
    fn a_region_is_admitted_as_whole_pages_only() {
        let mut pages = Pages::new(2);
        let page = TRANSFER_PAGE_BYTES;
        assert!(HostRegion::admitted(pages.slice(0, 2 * page), page).is_some());
        assert!(HostRegion::admitted(pages.slice(0, page / 2), page).is_none());
        assert!(HostRegion::admitted(pages.slice(page / 2, page), page).is_none());
        assert!(HostRegion::admitted(pages.slice(0, 0), page).is_none());
        let null = MutSliceRepr {
            ptr: std::ptr::null_mut(),
            len: page,
        };
        assert!(HostRegion::admitted(null, page).is_none());
    }

    /// **A region registers, answers its bytes and is given back without a device**: the registration is numbered as
    /// the book numbers it (from one, never reused), the header's slice writes the host's bytes, a span past the region
    /// and an unknown region are refused, and a region given back is gone.
    ///
    /// **Mutation.** Number the registrations from zero: the ids part from the book's and the first assertion fails.
    #[test]
    fn a_region_registers_and_unregisters_without_a_device() {
        let mut pages = Pages::new(2);
        let mut regions = AppleRegions::default();
        let mut book = Book::<Missed>::new(BOOK_LIMITS);
        for _ in 0..2 {
            let region = HostRegion::admitted(pages.slice(0, pages.len), TRANSFER_PAGE_BYTES)
                .expect("whole pages");
            let (address, bytes) = (region.address() as u64, region.len() as u64);
            let id = regions.register(region).expect("registered");
            assert_eq!(id.0, book.add_region(address, bytes));
        }
        regions
            .host_slice(HostRegionId(1), 8..12)
            .expect("inside the region")
            .copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(&pages.bytes[pages.at + 8..pages.at + 12], &[1, 2, 3, 4]);
        let past = pages.len as u64 + 1;
        assert!(regions.host_slice(HostRegionId(1), 0..past).is_err());
        assert!(regions.host_slice(HostRegionId(3), 0..1).is_err());
        regions.unregister(HostRegionId(1)).expect("given back");
        assert!(regions.unregister(HostRegionId(1)).is_err());
        assert!(regions.host_slice(HostRegionId(1), 0..1).is_err());
        assert!(regions.host_slice(HostRegionId(2), 0..1).is_ok());
    }

    /// **The limits word answers this device's figures without a device**: eight moves, the 16 KiB page as the
    /// alignment, no segment bound of its own (whole pages), the regions unbounded, one import window a seat for a
    /// model whose imports come in windows and none for one whose imports are whole.
    ///
    /// **Mutation.** State the alignment as 4 KiB: the host's windows would end off this machine's page and the
    /// alignment assertion fails.
    #[test]
    fn the_limits_word_answers_without_a_device() {
        let book = Book::<Missed>::new(BOOK_LIMITS);
        let windowed = book.limits_word(None, 1, true);
        assert_eq!(windowed.max_in_flight, 8);
        assert_eq!(windowed.alignment, 16 * 1024);
        assert_eq!(windowed.max_segment_bytes, !(16 * 1024 - 1));
        assert_eq!(windowed.max_registered_bytes, !(16 * 1024 - 1));
        assert_eq!(windowed.max_import_windows_per_seat, 1);
        assert_eq!(
            book.limits_word(None, 1, false).max_import_windows_per_seat,
            0
        );
    }

    /// **The book's refusals cross as this backend's**: `INVALID` with the book's sentence, and `BUSY` recording
    /// `OTHER` (a move's collect clears it, never memory).
    #[test]
    fn the_books_refusals_cross_as_invalid_and_busy() {
        use tenta_device::plugin::status::Status;
        let invalid = AppleRefusal::from(BookRefusal::Invalid("a word the book never takes"));
        assert_eq!(invalid.status(), Status::INVALID);
        let busy = AppleRefusal::from(BookRefusal::Busy("seat 3 is named".to_owned()));
        assert_eq!(busy.status(), Status::BUSY);
        assert_eq!(busy.to_string(), "a transfer in flight: seat 3 is named");
    }
}
