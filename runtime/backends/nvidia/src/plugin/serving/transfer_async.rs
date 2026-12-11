// =============================================================================
// File: transfer_async.rs
// Description: ABI 54 group 44 on NVIDIA (ADR-0069 step 3, the group 44 note's N4): prefix and seat images moved
//              between the card and host regions the host registered, by the card's transfer stream, over the shared
//              book and words (`tenta_pool_runtime::transfer`). This file is NVIDIA's device side alone: what a card
//              part is made of (its pool blocks and its state page's card ranges), the seat's room and landing, and
//              the regions' registration; every rule of tickets, holds, windows and roll-backs is the book's.
// Example: let id = unsafe { served.register_region(address, bytes) }?; served.enqueue_export_prefix(&t, &segs, 7)?;
// =============================================================================

//! **One card a model** (a tensor group refuses `register_region` by name until its ranks supply their device side):
//! the model is its own one card of the shared traits, and the card's jobs live on its engine
//! ([`crate::engine::transfer::TransferJobs`], lent per word by [`StepEngine::card_transfer`]).
//!
//! **A card part** is the image's key/value bytes (every cached layer's keys of the blocks, then its values: the
//! codec's `image_pieces` over the engine's resolve) and then its state part. The state part is a handle's page (one
//! piece: a page-locked page or a card record) for a prefix export, the seat's own state page ranges (every delta
//! layer's window, then its state: `Engine::snapshot_slot`'s order) for a seat export or any import, and, past those,
//! the drafter's context section where an image carries it: no card place holds that section whole, so an import
//! reads it from the region's host slice as its window is enqueued and imports it at the landing (a few MB on the
//! loop), and a seat image of this backend carries none.
//!
//! **An import takes before it copies**: the seat's blocks are mapped and its table row written, its state page taken
//! and the seat pinned at the window that holds the header; the seat stands at the image's positions only at the
//! landing, after the last job retired; a give-back releases it (or cuts it back to the range's start).

use super::transfer::IMAGE_ROWS;
use super::{SeatTaken as Taken, ServedModel, StepEngine};
use crate::engine::CUDA_POOL_BLOCK_POSITIONS;
use crate::engine::pool_device::{NvidiaResolve, SNAPSHOT_PAGES};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use std::collections::BTreeMap;
use tenta_device::plugin::repr::{
    PrefixTransferRepr, SeatImageRepr, TransferAnswerRepr, TransferAsyncLimitsRepr,
    TransferSegmentRepr, TransferStateRepr,
};
use tenta_pool_runtime::transfer::{
    Began, Book, BookLimits, BookRefusal, CardPart, CopyDirection, HeaderIo, HostSpan, ImageLayout,
    ImagePiece, ImportChain, MoveKind, PrefixHeld, SeatImageRange, SeatTaken, Sharing, block_runs,
    clip_pieces, image_pieces, part_spans, read_regions, seat_image_end, seat_image_header,
    span_copies, write_header_window, write_regions,
};
use tenta_pool_runtime::{ArenaId, DeviceAddr, HostRegionId, HostRegions, Loc, Resolve};

/// The positions in one pool block.
const BLOCK: usize = CUDA_POOL_BLOCK_POSITIONS as usize;

/// **NVIDIA's figures for the shared book** (the group 44 note §2.7): eight moves in flight (the card's one batch in the
/// driver bounds the copies, not this), one window of an import a seat in flight, regions of whole host pages, and no
/// segment bound of the backend's own (the host's move pool, under `--ram`, bounds what it registers).
const BOOK_LIMITS: BookLimits = BookLimits {
    in_flight: 8,
    windows_a_seat: 1,
    alignment: 4096,
    segment_bytes: !(4096 - 1),
};

/// The miss of an image that is not this model's layout for its positions or range.
const NOT_THIS_LAYOUT: &str = "the image is not this model's layout for its positions";

/// **The book's refusals as NVIDIA's**: a word the book never takes is `INVALID` (`InvalidCall`), one it takes later
/// `BUSY` (`PoolShort`, the ordinary retryable class), each with the book's sentence.
impl From<BookRefusal> for NvidiaRefusal {
    fn from(refusal: BookRefusal) -> Self {
        match refusal {
            BookRefusal::Invalid(why) => Self::InvalidCall(why),
            BookRefusal::Busy(why) => Self::pool_short(why),
        }
    }
}

fn header_refusal(error: HeaderIo<NvidiaRefusal>) -> NvidiaRefusal {
    match error {
        HeaderIo::Device(refusal) => refusal,
        HeaderIo::PastSpans => NvidiaRefusal::InvalidCall("a header past its spans"),
        HeaderIo::PastHeader => NvidiaRefusal::InvalidCall("a header window past the header"),
    }
}

fn codec_refusal(_: tenta_pool_runtime::transfer::CodecError) -> NvidiaRefusal {
    NvidiaRefusal::InvalidCall("an image's pieces that do not match its spans")
}

fn no_transfer() -> NvidiaRefusal {
    NvidiaRefusal::NotComputed(
        "this model's engine moves no image asynchronously (a tensor group, an encoder, a tower or a speech model)"
            .to_owned(),
    )
}

/// **What an import into one seat took** at the window that holds the header: the seat, the range it lands at, the
/// blocks of the range, the state page's card ranges, the card part's bytes the copies write (`dma`) and its whole
/// bytes, and the drafter's section read from the regions window by window.
struct ImportPlan {
    seat: usize,
    start: usize,
    end: usize,
    blocks: Vec<u32>,
    state: Vec<(u64, u64)>,
    dma: usize,
    section: Vec<u8>,
}

/// **A model's group 44 state**: the shared book and the imports it took seats for, and its fence.
pub(crate) struct NvidiaTransfers {
    book: Book<NvidiaRefusal>,
    imports: BTreeMap<u32, ImportPlan>,
    fenced: Option<String>,
}

impl Default for NvidiaTransfers {
    fn default() -> Self {
        Self {
            book: Book::new(BOOK_LIMITS),
            imports: BTreeMap::new(),
            fenced: None,
        }
    }
}

impl NvidiaTransfers {
    /// **The stretch of a registered region the host bytes `[address, address + bytes)` are** (`Book::span_of`): where a
    /// synchronous window word's buffer is memory the card's copy engine reaches.
    pub(crate) fn span_of(
        &self,
        address: u64,
        bytes: usize,
    ) -> Option<tenta_pool_runtime::transfer::HostSpan> {
        self.book.span_of(address, bytes)
    }

    /// **Holds `region` for good**: a copy of a queue given up without a certain retirement may still write it.
    pub(crate) fn hold_region(&mut self, region: u64) {
        self.book.hold(&[region]);
    }

    /// **Whether a group 44 move holds `seat`** (AMD `transfer_holds_seat`): an import took it or is being received
    /// for it, an import chain or an export names it. The room and spill roads pass it by; no relocation moves its
    /// blocks ([`Self::chain_blocks`]).
    pub(crate) fn holds_seat(&self, seat: usize) -> bool {
        let Ok(slot) = u32::try_from(seat) else {
            return false;
        };
        self.imports.values().any(|plan| plan.seat == seat)
            || self.book.imports_into(slot)
            || self.book.import_chain_holds(slot)
            || self.book.exports_seat(slot)
            || self.book.chains_seat(slot)
    }

    /// **The card blocks the imports in flight took** (AMD `import_chain_blocks`): a later window's copies write them
    /// where they stand, so a relocation leaves every one where it is.
    pub(crate) fn chain_blocks(&self) -> std::collections::BTreeSet<u32> {
        self.imports
            .values()
            .flat_map(|plan| plan.blocks.iter().copied())
            .collect()
    }

    /// Whether a move in flight exports the prefix handle `handle` (its drop answers `BUSY`).
    pub(crate) fn exports_handle(&self, handle: u64) -> bool {
        self.book.exports_handle(handle)
    }

    /// **Refuses a word naming a seat a move holds** (`BUSY`): an import-pending seat takes no word, an export-pending
    /// one no word that would change what its copies read.
    pub(crate) fn admit_not_moving(&self, slot: u32) -> NvidiaResult<()> {
        Ok(self.book.admit_not_moving(slot)?)
    }
}

/// **A region the host admitted for registration** ([`crate::plugin::ffi::region_range`]): its host address and bytes,
/// and the range itself until the card's registration takes it.
pub(crate) struct NvidiaRegionGrant {
    address: u64,
    bytes: u64,
    range: std::cell::Cell<Option<crate::driver::HostRange>>,
}

/// **A card's part of a seat image** as the shared seat words carry it: the positions it stands at, the blocks of its
/// range, its key/value bytes, its state bytes and its state page's card ranges.
pub(crate) struct NvidiaSeatPart {
    positions: usize,
    blocks: Vec<u32>,
    kv_bytes: u64,
    state_bytes: u64,
    state: Vec<(u64, u64)>,
    /// The drafter's context section the image carries at the state part's tail (zero for none).
    section: u64,
}

/// **The pieces of a card part**: the key/value bytes of `blocks` over the engine's resolve (cached layer `l`'s keys
/// in arena `2l`, its values in `2l + 1`), then each state range `(slot, bytes)` named in `SNAPSHOT_PAGES`.
fn part_pieces(
    resolve: &NvidiaResolve,
    layers: usize,
    (key, value): (u64, u64),
    blocks: &[u32],
    state: &[(u32, u64)],
) -> NvidiaResult<Vec<ImagePiece>> {
    let arenas: Vec<(ArenaId, ArenaId)> = (0..layers)
        .map(|layer| {
            let at = u32::try_from(2 * layer).unwrap_or(u32::MAX);
            (ArenaId(at), ArenaId(at.saturating_add(1)))
        })
        .collect();
    let (key, value) = (
        usize::try_from(key).map_err(|_| NvidiaRefusal::TooLarge)?,
        usize::try_from(value).map_err(|_| NvidiaRefusal::TooLarge)?,
    );
    let (mut pieces, mut at) = if blocks.is_empty() {
        (Vec::new(), 0)
    } else {
        image_pieces(resolve, &arenas, &block_runs(blocks), (key, value)).map_err(codec_refusal)?
    };
    for (slot, bytes) in state {
        let bytes = usize::try_from(*bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
        pieces.push(ImagePiece {
            image: at,
            place: Loc::Record {
                arena: SNAPSHOT_PAGES,
                slot: *slot,
                offset: 0,
            },
            bytes,
        });
        at += bytes;
    }
    Ok(pieces)
}

impl<E: StepEngine> ServedModel<E> {
    /// Whether this model's engine moves images at all: a pool of exported blocks, with no region beside it.
    fn moves_images(&self) -> bool {
        !self.engine.region_pooled()
            && self.engine.speech_region().is_none()
            && self.engine.export_blocks(&[], 0, &mut []).is_ok()
    }

    /// **Every transfer of this model moved on without waiting** (each completion read once, what the card's slot
    /// takes submitted): what every group 44 word does first.
    pub(crate) fn advance_transfers(&mut self) {
        tenta_pool_runtime::transfer::advance(self);
    }

    /// **Enqueues `ticket`'s job of one card part** going `toward` the card or the host: the part's pieces (the blocks'
    /// key/value bytes, then the state ranges `state`) cut to `within`, the window's share of the part, and laid into
    /// `spans`. Bytes of the part past its pieces (a drafter section) are no copy's.
    fn enqueue_part(
        &mut self,
        ticket: u64,
        toward: CopyDirection,
        (blocks, state): (&[u32], &[(u64, u64)]),
        (spans, (from, to)): (&[HostSpan], (usize, usize)),
    ) -> NvidiaResult<usize> {
        let layers = self.engine.cached_layers();
        let kv = self.engine.kv_block_bytes();
        let mut lender = self.engine.card_transfer().ok_or_else(no_transfer)?;
        let slots = lender.name_pages(ticket, state);
        let named: Vec<(u32, u64)> = slots
            .into_iter()
            .zip(state.iter().map(|(_, bytes)| *bytes))
            .collect();
        let built = (|| {
            let pieces = part_pieces(&lender.resolve, layers, kv, blocks, &named)?;
            let dma: usize = pieces.iter().map(|piece| piece.bytes).sum();
            let upto = to.min(dma);
            let mut touches = Vec::new();
            let copies = if from < upto {
                let clipped = clip_pieces(&pieces, (from, upto)).map_err(codec_refusal)?;
                for piece in &clipped {
                    if let Loc::Block { .. } = piece.place
                        && let Some(first) = lender.resolve.resolve(piece.place)
                    {
                        touches.push((first, DeviceAddr(first.0 + piece.bytes as u64)));
                    }
                }
                span_copies(
                    &clipped,
                    &part_spans(spans, 0, upto - from),
                    toward,
                    lender.copy_cut(),
                )
                .map_err(codec_refusal)?
            } else {
                Vec::new()
            };
            Ok::<_, NvidiaRefusal>((dma, copies, touches))
        })();
        match built {
            Ok((dma, copies, touches)) => {
                lender.enqueue(ticket, toward, copies, touches)?;
                Ok(dma)
            }
            Err(refusal) => {
                lender.forget_pages(ticket);
                Err(refusal)
            }
        }
    }

    /// **Reads the drafter's section bytes a window carries into `slot`'s plan** (`spans` the window's share of the
    /// card part from `from`): the part's bytes past its pieces, read through the regions' host slices.
    fn read_section(&mut self, slot: u32, spans: &[HostSpan], (from, to): (usize, usize)) {
        let Some(plan) = self.transfers.imports.get(&slot) else {
            return;
        };
        let (dma, end) = (plan.dma, plan.dma + plan.section.len());
        let (a, b) = (from.max(dma), to.min(end));
        if a >= b {
            return;
        }
        let mut bytes = vec![0_u8; b - a];
        let read = match self
            .engine
            .card_transfer()
            .as_mut()
            .map(|lender| lender.regions())
        {
            Some(regions) => read_regions(
                regions,
                &part_spans(spans, a - from, b - from),
                0,
                &mut bytes,
            ),
            None => 0,
        };
        if let Some(plan) = self.transfers.imports.get_mut(&slot)
            && read == bytes.len()
        {
            plan.section[a - dma..b - dma].copy_from_slice(&bytes);
        }
    }

    /// **Writes the drafter's section bytes a seat export window carries** (`spans` the window's share of the card part
    /// from `from`): the part's tail past its key/value bytes and state page, read as group 43's export reads it.
    fn write_section(
        &mut self,
        slot: u32,
        part: &NvidiaSeatPart,
        spans: &[HostSpan],
        (from, to): (usize, usize),
    ) -> NvidiaResult<()> {
        let at = usize::try_from(part.kv_bytes + part.state_bytes - part.section)
            .map_err(|_| NvidiaRefusal::TooLarge)?;
        let end = at + usize::try_from(part.section).map_err(|_| NvidiaRefusal::TooLarge)?;
        let (a, b) = (from.max(at), to.min(end));
        if a >= b {
            return Ok(());
        }
        let mut bytes = vec![0_u8; b - a];
        self.engine
            .context_export_window(slot as usize, a - at, &mut bytes)
            .map_err(|_| NvidiaRefusal::Driver {
                call: "engine-export-seat",
                code: -1,
            })?;
        let mut lender = self.engine.card_transfer().ok_or_else(no_transfer)?;
        let regions = lender.regions();
        write_regions(regions, spans, a - from, &bytes).map_err(header_refusal)
    }

    /// **The seat's room, blocks, row and state page for an image reaching `end` from `start`**, nothing written to the
    /// blocks: a room short answers the bytes the pool lacks (`Ok(Err(bytes))`), a miss its refusal.
    fn take_import_seat(
        &mut self,
        slot: u32,
        (start, end): (usize, usize),
        section: usize,
    ) -> NvidiaResult<Result<(), Result<u64, NvidiaRefusal>>> {
        let seat = self.seat_admitted(slot)?;
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            return Ok(Err(Err(NvidiaRefusal::ImportMissed(IMAGE_ROWS))));
        }
        match self.image_room(seat, end, false) {
            Ok(()) => {}
            Err(NvidiaRefusal::PoolBlocksShort { bytes_short }) => return Ok(Err(Ok(bytes_short))),
            Err(
                refusal @ (NvidiaRefusal::Driver { .. }
                | NvidiaRefusal::NotComputed(_)
                | NvidiaRefusal::SeatPoisoned
                | NvidiaRefusal::RecordsShort { .. }
                | NvidiaRefusal::StatePagesDry
                | NvidiaRefusal::StepInFlight(_)),
            ) => return Err(refusal),
            Err(miss) => return Ok(Err(Err(miss))),
        }
        // an image of the whole range claims the empty seat (a ring's lanes from the heads its end begins them at); a seat
        // image past its start continues a seat of one lane's row
        let claimed = if start == 0 {
            self.seats.claim_image(seat, end)
        } else {
            self.seats.map_and_row(seat, end).map(|row| {
                let blocks = row
                    .get(start / BLOCK..end.div_ceil(BLOCK))
                    .map(<[u32]>::to_vec)
                    .unwrap_or_default();
                (
                    vec![crate::plugin::seats::LaneRow {
                        region: seat,
                        row,
                        origin: 0,
                    }],
                    blocks,
                )
            })
        };
        let (rows, blocks) = match claimed {
            Ok(claimed) => claimed,
            // what the room mapped (an image's lead placed in store slots) is given back with the answer
            Err(NvidiaRefusal::OutOfDeviceMemory) => {
                let short = match self.blocks_short(seat, end) {
                    NvidiaRefusal::PoolBlocksShort { bytes_short } => bytes_short,
                    _ => self.seats.block_bytes().max(1),
                };
                let _ = self.seats.truncate(seat, start);
                return Ok(Err(Ok(short)));
            }
            Err(refusal) => {
                let _ = self.seats.truncate(seat, start);
                return Ok(Err(Err(refusal)));
            }
        };
        let state = if self.engine.snapshot_page_bytes() == 0 {
            Ok(Vec::new())
        } else {
            self.engine.take_state_page_spots(seat)
        };
        let taken = super::write_lane_rows(&mut self.engine, &rows, self.seats.lanes() > 1)
            .map_err(|(_, error)| error)
            .and(state);
        let state = match taken {
            Ok(state) => state,
            Err(_) => {
                self.give_seat_back(seat, start);
                return Err(NvidiaRefusal::Driver {
                    call: "engine-import-seat",
                    code: -1,
                });
            }
        };
        let kv = usize::try_from(self.engine.kv_image_bytes(blocks.len()))
            .map_err(|_| NvidiaRefusal::TooLarge)?;
        let dma = kv
            + state
                .iter()
                .map(|(_, bytes)| *bytes as usize)
                .sum::<usize>();
        // the drafter's ring is room the landing needs: made at the take, as the sync roads make it before they write
        if let Err(refusal) = self.make_ring_room([seat]) {
            self.give_seat_back(seat, start);
            return Ok(Err(Err(refusal)));
        }
        let _ = self.seats.pin(seat, true);
        self.transfers.imports.insert(
            slot,
            ImportPlan {
                seat,
                start,
                end,
                blocks,
                state,
                dma,
                section: vec![0; section],
            },
        );
        Ok(Ok(()))
    }

    /// The seat given back as it stood before an import took it: released from zero, or cut back to `start`.
    fn give_seat_back(&mut self, seat: usize, start: usize) {
        let _ = self.seats.pin(seat, false);
        if start == 0 {
            let _ = self.seats.release(seat);
            self.engine.dflash_admitted(self.seats.admitted());
            self.engine.dflash_release(seat);
        } else {
            let _ = self.seats.truncate(seat, start);
        }
    }

    /// **An import's landing**: the seat stands at its range's end, the drafter's section the image carried imported
    /// (its ring's room first) or the drafter started where the seat stands; `false` where the engine refused, the seat
    /// given back. A whole import (`whole`, whose landing the book answers before asking) keeps its seat where the
    /// drafter finds no ring: the seat stands undrafted, which costs draft acceptance, never a token.
    fn land_import(&mut self, slot: u32, whole: bool) -> bool {
        let Some(plan) = self.transfers.imports.remove(&slot) else {
            return false;
        };
        let (seat, end) = (plan.seat, plan.end);
        let _ = self.seats.pin(seat, false);
        self.seats.set_held(seat, end);
        let carried =
            !plan.section.is_empty() && plan.section.len() as u64 == self.engine.context_bytes();
        let ring = self.make_ring_room([seat]).is_ok();
        if carried && !(ring && self.engine.context_import(seat, &plan.section).is_ok()) && !whole {
            self.give_seat_back(seat, plan.start);
            return false;
        }
        if !carried || !self.engine.dflash_can_draft(seat, end) {
            if ring {
                self.engine.dflash_start_at(seat, end);
            } else if whole {
                eprintln!(
                    "tenta-backend-nvidia import_landed seat={seat} positions={end} drafter=no-ring"
                );
            } else {
                self.give_seat_back(seat, plan.start);
                return false;
            }
        }
        true
    }

    /// An import's seat given back, its plan forgotten; nothing where no plan holds the seat.
    fn give_import_back(&mut self, slot: u32) -> bool {
        match self.transfers.imports.remove(&slot) {
            Some(plan) => {
                self.give_seat_back(plan.seat, plan.start);
                true
            }
            None => true,
        }
    }

    // ---- the words -----------------------------------------------------------------------------------------------

    /// **`register_region`**: the admitted region registered on the model's card, answering its id; a refusal
    /// registers nothing.
    pub(crate) fn register_region(
        &mut self,
        (address, bytes, range): (u64, u64, crate::driver::HostRange),
    ) -> NvidiaResult<u64> {
        self.advance_transfers();
        let grant = NvidiaRegionGrant {
            address,
            bytes,
            range: std::cell::Cell::new(Some(range)),
        };
        tenta_pool_runtime::transfer::register_region(self, &grant)
    }

    /// **`unregister_region`**: `OK` once the card gave the registration back; `BUSY` while a move or a batch in the
    /// driver names it.
    pub(crate) fn unregister_region(&mut self, id: u64) -> NvidiaResult<()> {
        self.advance_transfers();
        tenta_pool_runtime::transfer::unregister_region(self, id)
    }

    /// **`enqueue_export_prefix`** (the book's word).
    pub(crate) fn enqueue_export_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> NvidiaResult<()> {
        self.advance_transfers();
        tenta_pool_runtime::transfer::enqueue_export_prefix(self, transfer, segments, ticket)
    }

    /// **`enqueue_import_prefix`** (the book's word).
    pub(crate) fn enqueue_import_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> NvidiaResult<()> {
        self.drop_prompt_cut(transfer.share.slot);
        self.advance_transfers();
        tenta_pool_runtime::transfer::enqueue_import_prefix(self, transfer, segments, ticket)
    }

    /// **`enqueue_export_seat`** (the book's word).
    pub(crate) fn enqueue_export_seat(
        &mut self,
        image: &SeatImageRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> NvidiaResult<()> {
        self.advance_transfers();
        tenta_pool_runtime::transfer::enqueue_export_seat(self, image, segments, ticket)
    }

    /// **`enqueue_import_seat`** (the book's word).
    pub(crate) fn enqueue_import_seat(
        &mut self,
        image: &SeatImageRepr,
        segments: &[TransferSegmentRepr],
        ticket: u64,
    ) -> NvidiaResult<()> {
        self.drop_prompt_cut(image.seat.slot);
        self.advance_transfers();
        tenta_pool_runtime::transfer::enqueue_import_seat(self, image, segments, ticket)
    }

    /// **`poll_transfer`**, beside the group 39 record the poll hands over.
    pub(crate) fn poll_transfer(
        &mut self,
        ticket: u64,
    ) -> NvidiaResult<(TransferStateRepr, Option<NvidiaRefusal>)> {
        tenta_pool_runtime::transfer::poll(self, ticket)
    }

    /// **`cancel_transfer`**.
    pub(crate) fn cancel_transfer(&mut self, ticket: u64) -> NvidiaResult<()> {
        self.advance_transfers();
        tenta_pool_runtime::transfer::cancel(self, ticket)
    }

    /// **`collect_transfer`**, beside the group 39 record of an import that did not land.
    pub(crate) fn collect_transfer(
        &mut self,
        ticket: u64,
    ) -> NvidiaResult<(TransferAnswerRepr, Option<NvidiaRefusal>)> {
        tenta_pool_runtime::transfer::collect(self, ticket)
    }

    /// **`get_transfer_async_limits`**.
    pub(crate) fn transfer_async_limits(&self) -> TransferAsyncLimitsRepr {
        tenta_pool_runtime::transfer::transfer_async_limits(self)
    }

    /// **Runs `word` (a release, retire or truncate of `slot`) as the end of the seat's export or import chain**
    /// between windows (the book's rule).
    pub(crate) fn ending_export_chain<T>(
        &mut self,
        slot: u32,
        admit: impl FnOnce(&Self) -> NvidiaResult<()>,
        word: impl FnOnce(&mut Self) -> NvidiaResult<T>,
    ) -> NvidiaResult<T> {
        tenta_pool_runtime::transfer::ending_export_chain(self, slot, admit, word)
    }
}

// ---- the shared traits ---------------------------------------------------------------------------------------------

/// **The model is its own one card**: its engine's job table, lent per call.
impl<E: StepEngine> tenta_pool_runtime::transfer::TransferCards for ServedModel<E> {
    fn advance(&mut self) {
        if let Some(mut lender) = self.engine.card_transfer() {
            lender.advance();
        }
    }

    fn progress(&mut self, ticket: u64) -> Option<tenta_pool_runtime::JobProgress> {
        self.engine
            .card_transfer()
            .and_then(|lender| lender.transfer.job(ticket))
    }

    fn cancel(&mut self, ticket: u64) {
        if let Some(lender) = self.engine.card_transfer() {
            lender.transfer.cancel(ticket);
        }
    }

    fn retire(&mut self, ticket: u64) -> Option<tenta_pool_runtime::JobProgress> {
        self.engine
            .card_transfer()
            .and_then(|mut lender| lender.retire(ticket))
    }

    fn abandon(&mut self, ticket: u64) {
        if let Some(mut lender) = self.engine.card_transfer() {
            lender.abandon(ticket);
        }
    }

    fn uncertain(&mut self) -> bool {
        self.engine
            .card_transfer()
            .is_some_and(|lender| lender.transfer.uncertain())
    }
}

impl<E: StepEngine> tenta_pool_runtime::transfer::TransferModel for ServedModel<E> {
    type Miss = NvidiaRefusal;
    type Error = NvidiaRefusal;
    type Card = Self;

    fn book(&mut self) -> &mut Book<NvidiaRefusal> {
        &mut self.transfers.book
    }

    fn book_ref(&self) -> &Book<NvidiaRefusal> {
        &self.transfers.book
    }

    fn cards(&mut self) -> Vec<&mut Self> {
        vec![self]
    }

    fn unknown_ticket(_ticket: u64) -> NvidiaRefusal {
        NvidiaRefusal::InvalidCall("a ticket this model holds no move of")
    }

    fn window_out_of_order(
        ticket: u64,
        slot: u32,
        offset: u64,
        first: Option<(u64, Option<u64>)>,
    ) -> NvidiaRefusal {
        NvidiaRefusal::pool_short(format!(
            "ticket {ticket} is the window at {offset} of seat {slot}'s import chain; its first window still to \
             collect is {first:?}"
        ))
    }

    fn copies_failed(_ticket: u64) -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed("the import's copies failed on the card")
    }

    fn not_landed(_ticket: u64) -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed(
            "the import's copies landed into a seat the card could not stand at",
        )
    }

    fn fence(&mut self, cause: String) -> NvidiaRefusal {
        self.transfers.fenced = Some(cause.clone());
        NvidiaRefusal::NotComputed(format!("the model is fenced: {cause}"))
    }

    fn admit_unfenced(&self) -> NvidiaResult<()> {
        match &self.transfers.fenced {
            Some(cause) => Err(NvidiaRefusal::NotComputed(format!(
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
            "tenta-backend-nvidia transfer_undone ticket={ticket} kind={kind:?} missed={missed} state={state:?}"
        );
    }

    fn note_chain_ended(&mut self, slot: u32, chain: &ImportChain) {
        eprintln!(
            "tenta-backend-nvidia import_chain_ended slot={slot} next={} of={} windows_in_flight={}",
            chain.next,
            chain.image_bytes,
            chain.windows.len()
        );
    }

    /// A whole import's landing where it is done (`positions` past zero); nothing else (a chain landed already).
    fn mark_written(&mut self, slot: u32, positions: Option<u64>) {
        if positions.is_some_and(|positions| positions > 0)
            && self.transfers.imports.contains_key(&slot)
        {
            let _ = self.land_import(slot, true);
        }
    }

    fn give_import_seat_back(&mut self, slot: u32) {
        let _ = self.give_import_back(slot);
    }

    fn note_imported(&mut self, _slot: u32, _positions: u64) {}

    fn empty_seat(&mut self, slot: u32) -> bool {
        self.give_import_back(slot)
    }

    fn seat_image_written(&mut self, slot: u32, _positions: u64) -> bool {
        self.land_import(slot, false)
    }

    fn land_import_chain(&mut self, slot: u32, _seat_image: bool, _positions: u64) -> bool {
        self.land_import(slot, false)
    }

    /// The plan stays for the give-back that follows (the book gives the seat back next).
    fn drop_import_chain(&mut self, _slot: u32) {}

    fn hold_seat_for_export(&mut self, slot: u32, held: bool) {
        let _ = self.seats.pin(slot as usize, held);
    }
}

impl<E: StepEngine> tenta_pool_runtime::transfer::TransferWords for ServedModel<E> {
    /// The spills' commits renamed (`ServedModel::rename_spilled_blocks`); a compaction renames the handles itself.
    fn rename_shared_blocks(&mut self) -> NvidiaResult<()> {
        self.rename_spilled_blocks();
        Ok(())
    }

    fn prefix(&self, handle: u64) -> Option<PrefixHeld> {
        self.shares.held_prefix(handle)
    }

    fn layout(&self, positions: usize) -> NvidiaResult<Option<ImageLayout>> {
        if !self.moves_images() {
            return Ok(None);
        }
        Ok(super::transfer::image_layout(
            &self.engine,
            &self.seats,
            positions as u64,
            0,
        ))
    }

    fn sharing(&self) -> Option<Sharing> {
        if !self.moves_images() {
            None
        } else if self.engine.snapshot_page_bytes() == 0 {
            Some(Sharing::Blocks)
        } else {
            Some(Sharing::Snapshots)
        }
    }

    fn snapshot_rings(&mut self, handle: u64) -> Option<Vec<u32>> {
        self.handle_ring(handle).map(|ring| vec![ring])
    }

    fn forget_staged(&mut self) {
        self.transfer.forget_query();
    }

    fn export_cards(
        &mut self,
        ticket: u64,
        held: &PrefixHeld,
        handle: u64,
        _sharing: Sharing,
        (parts, _ranges): (&[CardPart], &[(usize, usize)]),
    ) -> NvidiaResult<(usize, Option<NvidiaRefusal>)> {
        // a page no copy reads is the word's refusal, named, before the card is asked
        let page = self
            .shares
            .page_spot(handle)
            .map_err(|why| NvidiaRefusal::NotComputed(why.to_owned()))?;
        let Some(Some((spans, within))) = parts.first() else {
            return Ok((0, None));
        };
        let state: Vec<(u64, u64)> = page.into_iter().collect();
        match self.enqueue_part(
            ticket,
            CopyDirection::Out,
            (&held.blocks, &state),
            (spans, *within),
        ) {
            Ok(_) => Ok((1, None)),
            Err(refusal) => Ok((0, Some(refusal))),
        }
    }

    fn write_header(
        &mut self,
        spans: &[HostSpan],
        header: &[u8],
        window: (usize, usize),
    ) -> NvidiaResult<u64> {
        let mut lender = self.engine.card_transfer().ok_or_else(no_transfer)?;
        let regions = lender.regions();
        write_header_window(regions, spans, header, window).map_err(header_refusal)
    }
}

impl<E: StepEngine> tenta_pool_runtime::transfer::PrefixImport for ServedModel<E> {
    fn admit_seat(&self, slot: u32) -> NvidiaResult<()> {
        self.seat_admitted(slot).map(|_| ())
    }

    fn admit_not_pending(&self, slot: u32) -> NvidiaResult<()> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        if self.flight.holds_seat(seat) {
            return Err(NvidiaRefusal::StepInFlight(
                "a step ticket of this seat is outstanding; collect it first",
            ));
        }
        Ok(())
    }

    fn receiving_slot(&self) -> Option<u32> {
        self.transfer.receiving_slot()
    }

    fn seat_holds_positions(&self, slot: u32) -> bool {
        self.seat_admitted(slot)
            .is_ok_and(|seat| self.seats.held(seat) != 0 || self.seats.held_blocks(seat) != 0)
    }

    fn seat_held(why: &'static str) -> NvidiaRefusal {
        NvidiaRefusal::InvalidCall(why)
    }

    /// The hybrid engine's imports come in windows; the dense engine's are whole.
    fn imports_in_windows(&self) -> bool {
        self.moves_images() && self.engine.snapshot_page_bytes() > 0
    }

    /// A seat of group 30's and 44's prefix imports need not be acquired first.
    fn ensure_seat(&mut self, _slot: u32) -> NvidiaResult<()> {
        Ok(())
    }

    fn read_header(&mut self, spans: &[HostSpan], into: &mut [u8]) -> usize {
        match self
            .engine
            .card_transfer()
            .as_mut()
            .map(|lender| lender.regions())
        {
            Some(regions) => read_regions(regions, spans, 0, into),
            None => 0,
        }
    }

    fn miss_no_layout(_positions: u64) -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed(NOT_THIS_LAYOUT)
    }

    fn miss_header(_positions: u64) -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed(NOT_THIS_LAYOUT)
    }

    fn miss_length(_image_bytes: u64, _expected: Option<u64>, _positions: u64) -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed("the image is not this model's length for its positions")
    }

    fn miss_no_sharing() -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed("this model's engine shares no prefix")
    }

    fn pools_short(bytes_short: u64) -> NvidiaRefusal {
        NvidiaRefusal::PoolBlocksShort { bytes_short }
    }

    fn begin_whole_import(
        &mut self,
        slot: u32,
        positions: usize,
        parts: &[Vec<HostSpan>],
        ticket: u64,
    ) -> NvidiaResult<Began<NvidiaRefusal>> {
        match self.take_import_seat(slot, (0, positions), 0)? {
            Ok(()) => {}
            Err(Ok(bytes_short)) => return Ok(Began::NoRoom { bytes_short }),
            Err(Err(miss)) => return Ok(Began::Missed(miss)),
        }
        let Some(plan) = self.transfers.imports.get(&slot) else {
            return Ok(Began::Missed(NvidiaRefusal::ImportMissed(NOT_THIS_LAYOUT)));
        };
        let (blocks, state, dma) = (plan.blocks.clone(), plan.state.clone(), plan.dma);
        let spans = parts.first().map_or(&[][..], Vec::as_slice);
        if let Err(refusal) = self.enqueue_part(
            ticket,
            CopyDirection::In,
            (&blocks, &state),
            (spans, (0, dma)),
        ) {
            let _ = self.give_import_back(slot);
            return Err(refusal);
        }
        Ok(Began::Copying(1))
    }

    fn map_import_cards(
        &mut self,
        slot: u32,
        positions: usize,
        parsed: &ImageLayout,
    ) -> NvidiaResult<Began<NvidiaRefusal>> {
        let Some(card) = parsed.cards.first() else {
            return Ok(Began::Missed(NvidiaRefusal::ImportMissed(NOT_THIS_LAYOUT)));
        };
        if u64::from(card.ring) > self.engine.context_positions() {
            return Ok(Began::Missed(NvidiaRefusal::ImportMissed(
                "the image's drafter positions are past this model's section",
            )));
        }
        let section = usize::try_from(
            card.state_bytes
                .saturating_sub(self.engine.snapshot_page_bytes()),
        )
        .map_err(|_| NvidiaRefusal::TooLarge)?;
        Ok(
            match self.take_import_seat(slot, (0, positions), section)? {
                Ok(()) => Began::Mapped,
                Err(Ok(bytes_short)) => Began::NoRoom { bytes_short },
                Err(Err(miss)) => Began::Missed(miss),
            },
        )
    }

    fn import_window_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[CardPart],
    ) -> (usize, Option<NvidiaRefusal>) {
        let Some(Some((spans, within))) = parts.first() else {
            return (parts.len(), None);
        };
        let Some(plan) = self.transfers.imports.get(&slot) else {
            return (
                0,
                Some(NvidiaRefusal::InvalidCall(
                    "an import window of a seat no import took",
                )),
            );
        };
        let (blocks, state) = (plan.blocks.clone(), plan.state.clone());
        self.read_section(slot, spans, *within);
        match self.enqueue_part(
            ticket,
            CopyDirection::In,
            (&blocks, &state),
            (spans, *within),
        ) {
            Ok(_) => (1, None),
            Err(refusal) => (0, Some(refusal)),
        }
    }
}

impl<E: StepEngine> tenta_pool_runtime::transfer::SeatWords for ServedModel<E> {
    type Part = NvidiaSeatPart;

    fn part_figures(part: &NvidiaSeatPart) -> (usize, u64, u64) {
        (part.positions, part.kv_bytes, part.state_bytes)
    }

    fn seat_acquired(&self, slot: u32) -> bool {
        self.taken
            .get(slot as usize)
            .is_some_and(|taken| *taken != Taken::Free)
    }

    /// The whole seat (`[0, held)`), its blocks and its live state page; `None` for a seat that moves as no image now
    /// (an engine that moves none, image rows, nothing held, blocks of the host store).
    fn seat_parts(&mut self, slot: u32, flags: u32) -> NvidiaResult<Option<Vec<NvidiaSeatPart>>> {
        let seat = self.seat_admitted(slot)?;
        // a seat of ring lanes moves by its prefix image and its park (`RING_SEAT_IMAGE`)
        if !self.moves_images() || self.seat_has_images(seat) || self.seats.lanes() > 1 {
            return Ok(None);
        }
        let held = self.seats.held(seat);
        if held == 0 || self.seats.held_blocks(seat) < held.div_ceil(BLOCK) {
            return Ok(None);
        }
        let blocks = self.seats.blocks_of(seat, held.div_ceil(BLOCK))?;
        if let Some(base) = self.seats.store_base()
            && blocks.iter().any(|block| *block >= base)
        {
            return Ok(None);
        }
        let (state, state_bytes) = if self.engine.snapshot_page_bytes() == 0 {
            (Vec::new(), 0)
        } else {
            match self.engine.state_page_spots(seat) {
                Some(state) => (state, self.engine.snapshot_page_bytes()),
                None => return Ok(None),
            }
        };
        // the drafter's context section where the image asks for it, as group 43's export writes it
        let section = if flags & SeatImageRepr::FLAG_WITH_DRAFTER != 0 {
            self.engine.context_bytes()
        } else {
            0
        };
        Ok(Some(vec![NvidiaSeatPart {
            positions: held,
            kv_bytes: self.engine.kv_image_bytes(blocks.len()),
            blocks,
            state_bytes: state_bytes + section,
            state,
            section,
        }]))
    }

    fn export_seat_cards(
        &mut self,
        ticket: u64,
        slot: u32,
        parts: &[NvidiaSeatPart],
        spans: &[CardPart],
    ) -> (usize, Option<NvidiaRefusal>) {
        let (Some(part), Some(Some((spans, within)))) = (parts.first(), spans.first()) else {
            return (parts.len(), None);
        };
        // the window's share of the drafter's section, read from the seat's ring and written by the host before the
        // window's job is enqueued (no copy writes it); the seat's words wait while the move holds it
        if let Err(refusal) = self.write_section(slot, part, spans, *within) {
            return (0, Some(refusal));
        }
        let (blocks, state) = (part.blocks.clone(), part.state.clone());
        match self.enqueue_part(
            ticket,
            CopyDirection::Out,
            (&blocks, &state),
            (spans, *within),
        ) {
            Ok(_) => (1, None),
            Err(refusal) => (0, Some(refusal)),
        }
    }

    /// **The seat's blocks and state page for the image whose header is `first`**: the seat acquired and standing at
    /// exactly the range's start, the header this model's for the range (a state part of the state page, and the
    /// drafter's section where it carries one), then the room taken.
    fn take_seat_parts(
        &mut self,
        slot: u32,
        image: &SeatImageRepr,
        first: &[u8],
    ) -> NvidiaResult<SeatTaken<NvidiaSeatPart, NvidiaRefusal, NvidiaRefusal>> {
        let seat = self.seat_admitted(slot)?;
        if !self.moves_images() || self.seat_has_images(seat) {
            return Ok(SeatTaken::Missed(NvidiaRefusal::ImportMissed(
                "this model's engine moves no seat image",
            )));
        }
        if self.seats.lanes() > 1 {
            return Ok(SeatTaken::Missed(NvidiaRefusal::ImportMissed(
                super::seat_image::RING_SEAT_IMAGE,
            )));
        }
        let start = usize::try_from(image.start).map_err(|_| NvidiaRefusal::TooLarge)?;
        if self.seats.held(seat) != start || self.seats.held_blocks(seat) != start.div_ceil(BLOCK) {
            return Err(NvidiaRefusal::InvalidCall(
                "a seat image is imported into a seat that does not stand at its start",
            ));
        }
        let Some(end) = seat_image_end(first) else {
            return Ok(SeatTaken::Missed(NvidiaRefusal::ImportMissed(
                NOT_THIS_LAYOUT,
            )));
        };
        let end_at = usize::try_from(end).map_err(|_| NvidiaRefusal::TooLarge)?;
        if end_at <= start {
            return Ok(SeatTaken::Missed(NvidiaRefusal::ImportMissed(
                NOT_THIS_LAYOUT,
            )));
        }
        let kv_bytes = self
            .engine
            .kv_image_bytes(end_at.div_ceil(BLOCK) - start / BLOCK);
        let snapshot = self.engine.snapshot_page_bytes();
        let drafter = self.engine.context_bytes();
        let Some(state_bytes) = [snapshot, snapshot + drafter]
            .into_iter()
            .find(|state| first == &seat_image_header(end, &[(kv_bytes, *state)])[..])
        else {
            return Ok(SeatTaken::Missed(NvidiaRefusal::ImportMissed(
                NOT_THIS_LAYOUT,
            )));
        };
        if let Some(base) = self.seats.store_base()
            && self
                .seats
                .blocks_of(seat, self.seats.held_blocks(seat))?
                .iter()
                .any(|block| *block >= base)
        {
            return Ok(SeatTaken::Short(NvidiaRefusal::PoolBlocksShort {
                bytes_short: self.seats.block_bytes().max(1),
            }));
        }
        let section =
            usize::try_from(state_bytes - snapshot).map_err(|_| NvidiaRefusal::TooLarge)?;
        match self.take_import_seat(slot, (start, end_at), section) {
            Ok(Ok(())) => {}
            Ok(Err(Ok(bytes_short))) => {
                return Ok(SeatTaken::Short(NvidiaRefusal::PoolBlocksShort {
                    bytes_short,
                }));
            }
            Ok(Err(Err(miss))) => return Ok(SeatTaken::Missed(miss)),
            Err(
                short @ (NvidiaRefusal::RecordsShort { .. }
                | NvidiaRefusal::StatePagesDry
                | NvidiaRefusal::StepInFlight(_)),
            ) => {
                return Ok(SeatTaken::Short(short));
            }
            Err(refusal) => return Err(refusal),
        }
        Ok(SeatTaken::Parts(vec![NvidiaSeatPart {
            positions: end_at,
            blocks: Vec::new(),
            kv_bytes,
            state_bytes,
            state: Vec::new(),
            section: section as u64,
        }]))
    }

    fn miss_seat_header(_len: u64) -> NvidiaRefusal {
        NvidiaRefusal::ImportMissed("a seat image whose header the spans cannot hold")
    }

    fn seats_rewind(&self) -> bool {
        ServedModel::seats_rewind(self)
    }

    fn miss_seat_range(range: SeatImageRange) -> NvidiaRefusal {
        NvidiaRefusal::NotComputed(range.to_string())
    }

    /// The take opened the seat's import already.
    fn open_seat_cards(&mut self, _slot: u32, _parts: &[NvidiaSeatPart]) -> NvidiaResult<()> {
        Ok(())
    }
}

impl<E: StepEngine> tenta_pool_runtime::transfer::RegionWords for ServedModel<E> {
    type Grant = NvidiaRegionGrant;
    type Cards = HostRegionId;

    fn grant_extent(grant: &NvidiaRegionGrant) -> (u64, u64) {
        (grant.address, grant.bytes)
    }

    fn register_cards(&mut self, grant: &NvidiaRegionGrant) -> NvidiaResult<HostRegionId> {
        let mut lender = self.engine.card_transfer().ok_or_else(no_transfer)?;
        let range = grant
            .range
            .take()
            .ok_or(NvidiaRefusal::InvalidCall("a region registered twice"))?;
        lender.regions().register(range)
    }

    /// **The card's registration is numbered as the book numbers the region** (both count successful registrations
    /// from one, never reused): a span names the book's id, which the card resolves; a model where they part is fenced.
    fn keep_cards(&mut self, id: u64, cards: HostRegionId) {
        if cards.0 != id {
            let _ = tenta_pool_runtime::transfer::TransferModel::fence(
                self,
                format!("region {id} was registered on the card as {}", cards.0),
            );
        }
    }

    fn give_back_cards(&mut self, id: u64) -> NvidiaResult<()> {
        let mut lender = self.engine.card_transfer().ok_or_else(no_transfer)?;
        lender.regions().unregister(HostRegionId(id))
    }

    fn registrable(&self) -> Option<u64> {
        None
    }

    fn region_cards(&self) -> u64 {
        1
    }
}

#[cfg(test)]
mod card_tests;
