// =============================================================================
// File: seat_image.rs
// Description: ABI 49 group 43 on NVIDIA (ADR-0013 amendment of 2026-11-14 on seat images): a seat's context for
//              the positions [start, start + len) (its key/value blocks, the recurrent state at the range's end and,
//              where the engine has one, the drafter's context) read out in windows straight from the card for the
//              host's memory and disk tiers, and written back in windows into a seat standing at `start`, under the
//              shared codec's one form (TFSIAM01).
// Example: let length = served.export_seat(&query, &mut [])?; let answer = served.import_seat(&window, bytes)?;
// =============================================================================

//! **An export's key/value bytes come through the card's banks.** The query answers the image's length, a function of
//! the range, the engine's block image and its state page known without reading a byte; each read takes its window's
//! key/value bytes from the card's two staging banks (the shared `BankStream`,
//! [`tenta_pool_runtime::transfer::StreamOf::Seat`]: the next bank fills while the host reads this one), its live recurrent
//! state from [`StepEngine::snapshot_slot_window`] and the drafter's context from [`StepEngine::context_export_window`].
//! A bank's fill is ordered after the work the compute stream has queued: a window is the seat's bytes as its last step
//! left them, never ordered behind that one seat alone (`seat_reads_unfenced` is 0).
//!
//! **An import takes before it writes.** The window that completes the header takes the seat: it must be acquired and
//! stand at exactly `start`, the header must be this model's layout for the range, and the blocks and the state page
//! are admitted and mapped before a byte is written. A pool that cannot give answers its code at the completing window
//! with nothing taken. Each window's key/value bytes are written into the seat's blocks bank by bank as they arrive;
//! only the state part is kept on the host until the image is whole. The blocks mapped are the seat's own: nothing is
//! shared again.
//!
//! **Ranges.** A seat of the dense engine rewinds, so it moves by any block-aligned range (`start` on a block, the
//! end on a block or where the seat stands). A seat that folds a recurrence moves only whole (`start == 0`, the end
//! where it stands); any other range is the miss named `seat-image-range`. Engines with no exported cache (a tower's
//! region, a speech model's cross region, a tensor group, the encoder) answer every word a miss.

use super::transfer::{IMAGE_ROWS, import_missed, missed};
use super::transfer::{KvRead, Miss};
use super::{SeatTaken, ServedModel, StepEngine, engine_failed, index, malformed};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use tenta_device::plugin::repr::{
    PREFIX_TRANSFER_WINDOW_BYTES, SeatAcquireRepr, SeatImageAnswerRepr, SeatImageLimitsRepr,
    SeatImageRepr,
};
use tenta_pool_runtime::transfer::HostSpan;
use tenta_pool_runtime::transfer::StreamOf;
use tenta_pool_runtime::transfer::{
    ImportWindows, SEAT_IMAGE_HEADER_BYTES, seat_image_end, seat_image_header, superseded_header,
};

/// **What a seat image of one range is made of** for one model, under the shared codec's one form (`TFSIAM01`, 192
/// bytes): the header names the range's end (the start is the word's own, [`SeatImageRepr::start`]; a range from zero, the
/// only one a seat that cannot rewind moves, ends at its length) and the one card's key/value bytes and state bytes, the
/// state part the recurrent state at the range's end and then, where carried, the drafter's context section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SeatImageLayout {
    start: u64,
    end: u64,
    /// The positions of a block of the engine's table.
    block: usize,
    /// The key/value bytes of the blocks from `start`'s through `end`'s last.
    kv_bytes: u64,
    /// The recurrent state at `end` (zero for an engine that rewinds).
    state_bytes: u64,
    /// The drafter's context section (zero when none is carried), the tail of the card's state part.
    drafter_bytes: u64,
}

impl SeatImageLayout {
    /// The layout this engine writes for `[start, end)`, with a drafter section when `drafter`; `None` for a range
    /// whose start is not on a block or that is empty.
    fn of<E: StepEngine>(engine: &E, start: u64, end: u64, drafter: bool) -> Option<Self> {
        let first = usize::try_from(start).ok()?;
        let last = usize::try_from(end).ok()?;
        let block = engine.table_block_positions();
        if last <= first || !first.is_multiple_of(block) {
            return None;
        }
        Some(Self {
            start,
            end,
            block,
            kv_bytes: engine.kv_image_bytes(last.div_ceil(block) - first / block),
            state_bytes: engine.snapshot_page_bytes(),
            drafter_bytes: if drafter { engine.context_bytes() } else { 0 },
        })
    }

    /// The card's part as the header names it: `(key/value bytes, state bytes)`, the drafter's section inside the state.
    const fn card(&self) -> (u64, u64) {
        (
            self.kv_bytes,
            self.state_bytes.saturating_add(self.drafter_bytes),
        )
    }

    /// The first block of the seat the range starts in.
    fn first_block(&self) -> usize {
        self.start as usize / self.block
    }

    /// The seat's blocks the range reaches through.
    fn end_block(&self) -> usize {
        (self.end as usize).div_ceil(self.block)
    }

    /// The image's parts, in order: the header, the key/value bytes, the state, the drafter's context.
    fn parts(&self) -> Option<[usize; 4]> {
        Some([
            SEAT_IMAGE_HEADER_BYTES,
            usize::try_from(self.kv_bytes).ok()?,
            usize::try_from(self.state_bytes).ok()?,
            usize::try_from(self.drafter_bytes).ok()?,
        ])
    }

    /// The whole image's length, the header and the card's part (the codec's `seat_image_bytes`), `None` past a `u64`.
    fn image_bytes(&self) -> Option<u64> {
        (SEAT_IMAGE_HEADER_BYTES as u64)
            .checked_add(self.kv_bytes)?
            .checked_add(self.state_bytes)?
            .checked_add(self.drafter_bytes)
    }

    /// The header an image of this layout starts with (the codec's): the range's end and the card's part.
    fn header(&self) -> [u8; SEAT_IMAGE_HEADER_BYTES] {
        seat_image_header(self.end, &[self.card()])
    }

    /// The layout `header` names when it is this engine's for `[start, end)` and the image is `image_bytes` long: the
    /// range's end, the card's key/value bytes and a state part of the state and a drafter section of any length
    /// (one this engine cannot use is skipped), the rest of the header the codec's zeros.
    fn admitted<E: StepEngine>(
        engine: &E,
        (start, end): (u64, u64),
        image_bytes: u64,
        header: &[u8],
    ) -> Option<Self> {
        let bare = Self::of(engine, start, end, false)?;
        let layout = Self {
            drafter_bytes: image_bytes.checked_sub(bare.image_bytes()?)?,
            ..bare
        };
        (seat_image_end(header) == Some(end)
            && header == &layout.header()[..]
            && layout.image_bytes() == Some(image_bytes))
        .then_some(layout)
    }
}

/// The last export query: what it named and what the seat was when it answered.
struct Queried {
    slot: u32,
    start: u64,
    len: u64,
    flags: u32,
    length: u64,
    /// The pool blocks of the range at the query, renamed by a compaction ([`NvidiaSeatImageState::renumber`]): a read of
    /// a seat whose blocks changed otherwise since is a miss.
    blocks: Vec<u32>,
    /// **The seat's drafter context at the query** ([`StepEngine::dflash_context_mark`]: its ring, the position its
    /// context ends at and its base): a later window reads the section from the seat's ring as it stands then, so a ring
    /// reclaimed by another seat between windows (the victim's context forgotten) or a context moved would tear the
    /// image's drafter section, and that read is a miss instead.
    drafter: Option<[usize; 3]>,
}

/// An image being received for one seat.
struct Receiving {
    /// The windows taken in order, under the seat, the range's start and its length every window names.
    windows: ImportWindows<(u32, u64, u64)>,
    /// The header's bytes as they arrive (it may be split over windows).
    header: Vec<u8>,
    /// What the window that completed the header took: `None` before it; else the seat mapped and its stream begun, or
    /// the answer the completing window gives (a miss or a pool's code, with nothing taken) and its record.
    landing: Option<Result<SeatLanding, (Miss, SeatImageAnswerRepr)>>,
}

/// **The seat an import writes into**, taken at the header's window.
struct SeatLanding {
    layout: SeatImageLayout,
    /// The seat's blocks of the range, the ones the stream's pieces were planned on: a word between two windows that
    /// moved them ends the import.
    blocks: Vec<u32>,
    /// The state part (the recurrent state, then the drafter's section where carried), kept until the image is whole.
    state: Vec<u8>,
}

/// **The seat image a model has in flight**: the last export query (one a model, replaced by the next) and one
/// import being received.
#[derive(Default)]
pub(crate) struct NvidiaSeatImageState {
    queried: Option<Queried>,
    receiving: Option<Receiving>,
}

impl NvidiaSeatImageState {
    /// **The seat a synchronous seat image import is being received into and the blocks its stream writes**: held
    /// against every room, spill and relocation road until the import completes or is dropped.
    pub(crate) fn receiving_into(&self) -> Option<(usize, &[u32])> {
        let pending = self.receiving.as_ref()?;
        let Some(Ok(landing)) = pending.landing.as_ref() else {
            return None;
        };
        Some((pending.windows.key.0 as usize, &landing.blocks))
    }

    /// **Renames the blocks the standing export query names** by a compaction's `moves` (`(from, to)`), as the prefix
    /// handles are, so an export read out across a compaction stays the seat's.
    pub(crate) fn renumber(&mut self, moves: &[(u32, u32)]) {
        let Some(queried) = self.queried.as_mut() else {
            return;
        };
        let renamed: std::collections::HashMap<u32, u32> = moves.iter().copied().collect();
        for block in &mut queried.blocks {
            if let Some(to) = renamed.get(block) {
                *block = *to;
            }
        }
    }
}

/// Records the named miss of a range a seat cannot move, as `get_refusal_reason` answers it.
fn name_range_miss(detail: &str) {
    crate::plugin::reason::note(&NvidiaRefusal::NotComputed(format!(
        "seat-image-range: {detail}"
    )));
}

/// **The miss of a seat image on a pool of ring lanes** (group 43, and group 44's seat words): the image's header names one
/// row a seat and no lane, so a seat of ring lanes moves by its prefix image and its park, whose headers name each lane's
/// head (ADR-0013 amendment of 2026-12-05, ring images), as AMD's dense ring seats do; its limits answer no image.
pub(super) const RING_SEAT_IMAGE: &str =
    "a seat of ring lanes moves by its prefix image and its park, never by a seat image";

/// **The wait of an image that finds too little on the card**: the code the host makes room by, so blocks for blocks and a
/// record for a record. A page the room is there for while work still holds the blocks, and every page held by a seat, keep
/// the image for the request's next seat as a page the budget lacks does. None for a refusal that no room cures.
const fn wait_of(refusal: &NvidiaRefusal) -> Option<u32> {
    match refusal {
        NvidiaRefusal::PoolBlocksShort { .. } | NvidiaRefusal::PoolShort { .. } => {
            Some(SeatAcquireRepr::EXHAUSTED_BLOCKS)
        }
        NvidiaRefusal::RecordsShort { .. }
        | NvidiaRefusal::StatePagesDry
        | NvidiaRefusal::StepInFlight(_) => Some(SeatAcquireRepr::EXHAUSTED_STATE_PAGES),
        _ => None,
    }
}

/// The answer of a completing window whose pool could not give: its code, nothing taken.
const fn exhausted(code: u32) -> SeatImageAnswerRepr {
    SeatImageAnswerRepr {
        exhausted: code,
        ..SeatImageAnswerRepr::nothing()
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// Whether this model's seats move as images at all: an engine whose cache is a pool of exported blocks, with no
    /// region beside it (a tower's rows, a speech model's cross region) that an image does not carry, laid out by one
    /// lane ([`RING_SEAT_IMAGE`]).
    fn seat_images_served(&self) -> bool {
        self.seats.lanes() == 1
            && !self.engine.region_pooled()
            && self.engine.speech_region().is_none()
            && self.engine.export_blocks(&[], 0, &mut []).is_ok()
    }

    /// **The seat of a group 43 transfer word**, refused `BUSY` with no effect while a verify waits for its commit, a
    /// chained step holds it (group 41) or the model's step ticket names it (group 35).
    fn seat_image_seat(&self, slot: u32) -> NvidiaResult<usize> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        if self.flight.holds_seat(seat) {
            return Err(NvidiaRefusal::StepInFlight(
                "a step ticket of this seat is outstanding; collect it first",
            ));
        }
        Ok(seat)
    }

    /// Refuses `INVALID` a seat nobody acquired (`retire_seat`'s rule).
    fn seat_image_acquired(&self, seat: usize) -> NvidiaResult<()> {
        if self.taken[seat] == SeatTaken::Free {
            return Err(malformed("a seat image names a seat nobody acquired"));
        }
        Ok(())
    }

    /// **The layout and the pool blocks of seat `seat`'s range**, or `None` for a miss: an engine whose seats move as
    /// no image, a seat with image rows, a seat holding blocks of the host key/value store, or a range the seat cannot
    /// give (named `seat-image-range`).
    fn seat_image_range(
        &self,
        seat: usize,
        image: &SeatImageRepr,
    ) -> NvidiaResult<Option<(SeatImageLayout, Vec<u32>)>> {
        if self.seats.lanes() > 1 {
            name_range_miss(RING_SEAT_IMAGE);
            return Ok(None);
        }
        if !self.seat_images_served() || self.seat_has_images(seat) {
            return Ok(None);
        }
        let Some(end) = image.end() else {
            return Ok(None);
        };
        let held = self.seats.held(seat) as u64;
        let block = self.seats.block() as u64;
        let readable = if self.seats_rewind() {
            end <= held
                && image.start.is_multiple_of(block)
                && (end.is_multiple_of(block) || end == held)
        } else {
            image.start == 0 && end == held
        };
        if !readable {
            name_range_miss(&format!(
                "the seat stands at {held} and cannot give [{}, {end})",
                image.start
            ));
            return Ok(None);
        }
        let drafter = image.flags & SeatImageRepr::FLAG_WITH_DRAFTER != 0;
        let Some(layout) = SeatImageLayout::of(&self.engine, image.start, end, drafter) else {
            return Ok(None);
        };
        if self.seats.held_blocks(seat) < layout.end_block() {
            return Ok(None);
        }
        let blocks = self.seats.blocks_of(seat, layout.end_block())?;
        // a block of the host key/value store is no block of the card's pool: a seat that streams moves as no image (the
        // 3090: an idle streamed seat's export read a store id out of the pool and poisoned the backend)
        if let Some(base) = self.seats.store_base()
            && blocks.iter().any(|block| *block >= base)
        {
            name_range_miss("the seat holds blocks of the host key/value store");
            return Ok(None);
        }
        Ok(Some((layout, blocks[layout.first_block()..].to_vec())))
    }

    /// **`export_seat`**: a query (`image_bytes == 0`, an empty destination) answers the image's length for the
    /// acquired seat's range, 0 for a miss, reading nothing; a read fills its window straight from the seat's blocks,
    /// state and drafter context and answers `image_bytes`, or 0 when no such query was made or the seat no longer
    /// holds that range at that length (it stepped, was released, or its blocks moved). The seat is never changed.
    pub(crate) fn export_seat(
        &mut self,
        image: &SeatImageRepr,
        destination: &mut [u8],
    ) -> NvidiaResult<u64> {
        let seat = self.seat_image_seat(image.seat.slot)?;
        self.seat_image_acquired(seat)?;
        if image.image_bytes == 0 {
            self.seat_image.queried = None;
            let Some((layout, blocks)) = self.seat_image_range(seat, image)? else {
                return Ok(0);
            };
            let Some(length) = layout.image_bytes() else {
                return Ok(0);
            };
            self.seat_image.queried = Some(Queried {
                slot: image.seat.slot,
                start: image.start,
                len: image.len,
                flags: image.flags,
                length,
                blocks,
                drafter: self.engine.dflash_context_mark(seat),
            });
            return Ok(length);
        }
        let asked = self.seat_image.queried.as_ref().is_some_and(|queried| {
            queried.slot == image.seat.slot
                && queried.start == image.start
                && queried.len == image.len
                && queried.flags == image.flags
                && queried.length == image.image_bytes
        });
        if !asked {
            return Ok(0);
        }
        let Some((layout, blocks)) = self.seat_image_range(seat, image)? else {
            return Ok(0);
        };
        // the drafter's context is the image's only where the image carries its section
        let with_drafter = image.flags & SeatImageRepr::FLAG_WITH_DRAFTER != 0;
        let drafter = self.engine.dflash_context_mark(seat);
        let unchanged = self.seat_image.queried.as_ref().is_some_and(|queried| {
            queried.blocks == blocks && (!with_drafter || queried.drafter == drafter)
        });
        if !unchanged || layout.image_bytes() != Some(image.image_bytes) {
            return Ok(0);
        }
        let parts = layout.parts().ok_or(NvidiaRefusal::TooLarge)?;
        let offset = usize::try_from(image.offset).map_err(|_| NvidiaRefusal::TooLarge)?;
        let header = layout.header();
        // **a window that lies in a registered region is copied by the card straight into it** (the host's sink lent the
        // image's own span in the move pool's chunks, `Book::span_of`): no bank and no copy by the host, the key/value
        // part's stretch found by where its bytes lie in the window
        let window = destination.as_ptr() as usize;
        let landing = self.transfers.span_of(window as u64, destination.len());
        // an export whose stream could not begin moved nothing: a miss, never a lost device
        let mut began = true;
        let read =
            crate::engine::read_page_window(&parts, offset, destination, |part, from, into| {
                match part {
                    0 => {
                        into.copy_from_slice(&header[from..from + into.len()]);
                        Ok(())
                    }
                    1 => self
                        .read_kv(
                            StreamOf::Seat,
                            (&blocks, parts[1]),
                            (
                                from,
                                landing.map(|span| HostSpan {
                                    offset: span.offset + (into.as_ptr() as usize - window) as u64,
                                    bytes: into.len(),
                                    ..span
                                }),
                            ),
                            into,
                        )
                        .map_err(|read| {
                            let (KvRead::Miss(error) | KvRead::Failed(error)) = &read;
                            began = !matches!(read, KvRead::Miss(_));
                            crate::engine::EngineError(error.to_string())
                        }),
                    2 => self.engine.snapshot_slot_window(seat, from, into),
                    _ => self.engine.context_export_window(seat, from, into),
                }
            });
        if !began {
            return Ok(0);
        }
        if let Err(error) = &read {
            // a card whose queue went without a certain retirement under a landing may still write the region: it is held
            // for good, as a region a lost move named (a miss enqueued nothing)
            if let Some(span) = landing
                && self
                    .engine
                    .image_stream()
                    .is_some_and(|lender| lender.uncertain())
            {
                self.transfers.hold_region(span.region.0);
            }
            // (the status alone names no cause: a window the card could not read, on either road)
            eprintln!(
                "tenta-backend-nvidia seat-export refused slot={} offset={} landing={}: {}",
                image.seat.slot,
                image.offset,
                landing.is_some(),
                error.0
            );
        }
        read.map_err(engine_failed("engine-export-seat"))?;
        Ok(image.image_bytes)
    }

    /// **`import_seat`**: one window, in order, of an image for a seat. Every window but the completing one answers
    /// nothing; that one answers the seat standing at `start + len`, a miss (an image that is not this model's for the
    /// range, a range a seat that cannot rewind does not take), or the code of the pool that could not give with nothing taken
    /// (`EXHAUSTED_BLOCKS` too for a seat holding blocks of the host key/value store); every miss and every such code records
    /// why in group 39. A window out of order, a seat nobody acquired or one not standing at exactly `start` is refused,
    /// and what the import took is given back.
    pub(crate) fn import_seat(
        &mut self,
        image: &SeatImageRepr,
        source: &[u8],
    ) -> NvidiaResult<SeatImageAnswerRepr> {
        self.drop_prompt_cut(image.seat.slot);
        let seat = self.seat_image_seat(image.seat.slot)?;
        if !self.seat_images_served() {
            missed(if self.seats.lanes() > 1 {
                RING_SEAT_IMAGE
            } else {
                "this model's engine moves no seat image"
            });
            return Ok(SeatImageAnswerRepr::nothing());
        }
        if self.seat_has_images(seat) {
            missed(IMAGE_ROWS);
            return Ok(SeatImageAnswerRepr::nothing());
        }
        let key = (image.seat.slot, image.start, image.len);
        if image.offset == 0 {
            // an import the host left half written gives back what it took before another begins
            self.drop_seat_receiving();
            self.seat_image.receiving = Some(Receiving {
                windows: ImportWindows::open(key, image.image_bytes),
                header: Vec::with_capacity(SEAT_IMAGE_HEADER_BYTES),
                landing: None,
            });
        }
        let taken = self.seat_image.receiving.as_mut().and_then(|pending| {
            pending
                .windows
                .take(&key, image.image_bytes, image.offset, source.len() as u64)
        });
        let Some(at) = taken else {
            // nothing half-received is kept past a refusal, and nothing it took stays taken
            self.drop_seat_receiving();
            return Err(malformed(
                "a seat image window out of order or past its image",
            ));
        };
        let at = usize::try_from(at).map_err(|_| NvidiaRefusal::TooLarge)?;
        if let Err(refusal) = self.receive_seat_window(seat, at, source) {
            self.drop_seat_receiving();
            return Err(refusal);
        }
        if !self
            .seat_image
            .receiving
            .as_ref()
            .is_some_and(|pending| pending.windows.complete())
        {
            return Ok(SeatImageAnswerRepr::nothing());
        }
        let Some(pending) = self.seat_image.receiving.take() else {
            missed("no import is being received");
            return Ok(SeatImageAnswerRepr::nothing());
        };
        self.finish_seat_import(seat, pending)
    }

    /// **Drops the seat image being received**, what it took given back.
    fn drop_seat_receiving(&mut self) {
        if let Some(pending) = self.seat_image.receiving.take()
            && let Some(Ok(landing)) = &pending.landing
        {
            self.give_seat_image_back(pending.windows.key.0 as usize, landing.layout.start);
        }
    }

    /// **Drops the seat image being received into `seat`**, its stream ended: what a release of the seat does first.
    pub(crate) fn drop_seat_import(&mut self, seat: usize) {
        let receiving = self
            .seat_image
            .receiving
            .as_ref()
            .is_some_and(|pending| pending.windows.key.0 as usize == seat);
        if receiving
            && self
                .seat_image
                .receiving
                .take()
                .is_some_and(|pending| matches!(pending.landing, Some(Ok(_))))
        {
            self.end_kv(StreamOf::Seat);
        }
    }

    /// **Gives back what an import took for `seat` standing at `start`**, its stream ended first: a seat taken from
    /// zero released, one taken past its start cut back to it.
    fn give_seat_image_back(&mut self, seat: usize, start: u64) {
        self.end_kv(StreamOf::Seat);
        if start == 0 {
            let _ = self.seats.release(seat);
            self.engine.dflash_admitted(self.seats.admitted());
            self.engine.dflash_release(seat);
        } else if let Ok(start) = usize::try_from(start) {
            let _ = self.seats.truncate(seat, start);
        }
    }

    /// **One window's bytes at `at` of the image being received into `seat`**: the header's gathered, and the window
    /// that completes it takes the seat ([`Self::take_for_seat_image`]); past it the key/value bytes are written through
    /// the banks into the seat's blocks (which must be the blocks the stream was planned on) and the state part's kept.
    fn receive_seat_window(&mut self, seat: usize, at: usize, source: &[u8]) -> NvidiaResult<()> {
        let end = at + source.len();
        let header_done = {
            let Some(pending) = self.seat_image.receiving.as_mut() else {
                return Ok(());
            };
            if at < SEAT_IMAGE_HEADER_BYTES {
                let upto = end.min(SEAT_IMAGE_HEADER_BYTES);
                pending.header.extend_from_slice(&source[..upto - at]);
            }
            pending.landing.is_none() && pending.header.len() == SEAT_IMAGE_HEADER_BYTES
        };
        if header_done {
            let landing = self.take_for_seat_image(seat)?;
            if let Some(pending) = self.seat_image.receiving.as_mut() {
                pending.landing = Some(landing);
            }
        }
        let Some(Some(Ok(landing))) = self
            .seat_image
            .receiving
            .as_ref()
            .map(|pending| pending.landing.as_ref())
        else {
            return Ok(());
        };
        let parts = landing.layout.parts().ok_or(NvidiaRefusal::TooLarge)?;
        let kv_end = parts[0] + parts[1];
        let blocks = landing.blocks.clone();
        let (from, upto) = (at.max(parts[0]), end.min(kv_end));
        if from < upto {
            let first = landing.layout.first_block();
            let now = self.seats.blocks_of(seat, landing.layout.end_block())?;
            let written = if now.get(first..) == Some(&blocks[..]) {
                self.write_kv(
                    StreamOf::Seat,
                    &blocks,
                    from - parts[0],
                    &source[from - at..upto - at],
                )
            } else {
                Err(std::io::Error::other(
                    "the importing seat's blocks moved between two windows",
                ))
            };
            if written.is_err() {
                return Err(NvidiaRefusal::Driver {
                    call: "engine-import-seat",
                    code: -1,
                });
            }
        }
        if end > kv_end
            && let Some(Some(Ok(landing))) = self
                .seat_image
                .receiving
                .as_mut()
                .map(|pending| pending.landing.as_mut())
        {
            let from = at.max(kv_end);
            landing.state[from - kv_end..end - kv_end].copy_from_slice(&source[from - at..]);
        }
        Ok(())
    }

    /// **The take of the window that completes the header**: the seat acquired and standing at exactly `start`, the
    /// range one the seat takes, the image this model's, then the blocks and the state page admitted and mapped, the row
    /// written and the stream begun into the blocks, before a byte of the part is written. A miss or a pool that cannot
    /// give is the answer the completing window gives, with nothing taken.
    fn take_for_seat_image(
        &mut self,
        seat: usize,
    ) -> NvidiaResult<Result<SeatLanding, (Miss, SeatImageAnswerRepr)>> {
        let Some(pending) = self.seat_image.receiving.take() else {
            return Ok(Err((
                Miss::Named("no import is being received"),
                SeatImageAnswerRepr::nothing(),
            )));
        };
        let taken = self.take_for_seat_image_of(seat, &pending);
        self.seat_image.receiving = Some(pending);
        taken
    }

    /// [`Self::take_for_seat_image`] for the image `pending` receives.
    fn take_for_seat_image_of(
        &mut self,
        seat: usize,
        pending: &Receiving,
    ) -> NvidiaResult<Result<SeatLanding, (Miss, SeatImageAnswerRepr)>> {
        let nothing = SeatImageAnswerRepr::nothing();
        self.seat_image_acquired(seat)?;
        let (_, image_start, image_len) = pending.windows.key;
        let image_bytes = pending.windows.image_bytes;
        let header = pending.header.clone();
        // the shared rule of a seat image's range (group 44's word asks it before its take): the header's end where
        // the image carries one, the range's own end otherwise (a header that is no layout is missed below)
        let end = seat_image_end(&header).unwrap_or_else(|| image_start.saturating_add(image_len));
        if let Err(range) = tenta_pool_runtime::transfer::admit_seat_image_range(
            end,
            (image_start, image_len),
            self.seats_rewind(),
        ) {
            return Ok(Err((
                Miss::Noted(NvidiaRefusal::NotComputed(range.to_string())),
                nothing,
            )));
        }
        let start = usize::try_from(image_start).map_err(|_| NvidiaRefusal::TooLarge)?;
        let block = self.seats.block();
        if self.seats.held(seat) != start || self.seats.held_blocks(seat) != start.div_ceil(block) {
            return Err(malformed(
                "a seat image is imported into a seat that does not stand at its start",
            ));
        }
        // the image is written into the card's pool: a seat holding blocks of the host key/value store (spilled there
        // before the range; a seat the host emptied holds none) takes none, nothing taken, and is answered as the blocks
        // being dry, which keeps the image for the request's next seat; the record names the seat, not the room
        if let Some(base) = self.seats.store_base()
            && self
                .seats
                .blocks_of(seat, self.seats.held_blocks(seat))?
                .iter()
                .any(|block| *block >= base)
        {
            return Ok(Err((
                Miss::Named("the seat holds blocks of the host key/value store"),
                exhausted(SeatAcquireRepr::EXHAUSTED_BLOCKS),
            )));
        }
        // an image longer than any this model gives is a miss
        if image_bytes
            > self
                .seat_image_limits(pending.windows.key.0)?
                .max_image_bytes
        {
            return Ok(Err((
                Miss::Named("the image is longer than any this model gives"),
                nothing,
            )));
        }
        // an image under a header the one form replaced is a clean miss, named and counted
        if seat_image_end(&header).is_none()
            && let Some(name) = superseded_header(&header)
        {
            return Ok(Err((Miss::Named(self.transfer.superseded(name)), nothing)));
        }
        let Some(layout) = image_start.checked_add(image_len).and_then(|end| {
            SeatImageLayout::admitted(&self.engine, (image_start, end), image_bytes, &header)
        }) else {
            return Ok(Err((
                Miss::Named("the image is not this model's layout for its range"),
                nothing,
            )));
        };
        let (Ok(end), Some(parts)) = (usize::try_from(layout.end), layout.parts()) else {
            return Ok(Err((
                Miss::Named("the image is not this model's layout for its range"),
                nothing,
            )));
        };
        // Taken before a byte is written; a pool that cannot give answers its code with nothing taken, and the room it
        // lacks as the miss's record.
        match self.image_room(seat, end, true) {
            Ok(()) => {}
            // past the window: no seat of this workspace holds the range
            Err(miss @ NvidiaRefusal::ImportMissed(_)) => {
                return Ok(Err((Miss::Room(miss), nothing)));
            }
            Err(refusal) => {
                return match wait_of(&refusal) {
                    Some(code) => Ok(Err((Miss::Room(refusal), exhausted(code)))),
                    None => Err(refusal),
                };
            }
        }
        let row = match self.seats.map_and_row(seat, end) {
            Ok(row) => row,
            // what the room mapped (an image's lead placed in store slots) is given back with the answer
            Err(NvidiaRefusal::OutOfDeviceMemory) => {
                let short = self.blocks_short(seat, end);
                let _ = self.seats.truncate(seat, start);
                return Ok(Err((
                    Miss::Room(short),
                    exhausted(SeatAcquireRepr::EXHAUSTED_BLOCKS),
                )));
            }
            Err(refusal) => {
                let _ = self.seats.truncate(seat, start);
                return Err(refusal);
            }
        };
        let Some(blocks) = row.get(layout.first_block()..layout.end_block()) else {
            return Ok(Err((
                Miss::Named("the image's parts do not match its layout"),
                nothing,
            )));
        };
        let blocks = blocks.to_vec();
        let begun = self
            .engine
            .set_table_row(seat, &row)
            .map_err(|error| std::io::Error::other(error.to_string()))
            .and_then(|()| self.begin_kv_import(StreamOf::Seat, (&blocks, parts[1])));
        if begun.is_err() {
            self.give_seat_image_back(seat, image_start);
            return Err(NvidiaRefusal::Driver {
                call: "engine-import-seat",
                code: -1,
            });
        }
        Ok(Ok(SeatLanding {
            layout,
            blocks,
            state: vec![0; parts[2] + parts[3]],
        }))
    }

    /// **The completing window**: a miss or a pool's code is answered with its record; otherwise the last drains are
    /// waited, the state and the drafter's context put, and the seat stands at the range's end. A seat that cannot
    /// stand is given back.
    fn finish_seat_import(
        &mut self,
        seat: usize,
        pending: Receiving,
    ) -> NvidiaResult<SeatImageAnswerRepr> {
        let landing = match pending.landing {
            Some(Ok(landing)) => landing,
            Some(Err((miss, answer))) => {
                miss.note();
                return Ok(answer);
            }
            // an image shorter than a header is asked what the seat answers before its layout (which it cannot be)
            None => {
                let (miss, answer) = match self.take_for_seat_image_of(seat, &pending)? {
                    Err(missed) => missed,
                    Ok(landing) => {
                        self.give_seat_image_back(seat, landing.layout.start);
                        (
                            Miss::Named("the image is not this model's layout for its range"),
                            SeatImageAnswerRepr::nothing(),
                        )
                    }
                };
                miss.note();
                return Ok(answer);
            }
        };
        let layout = landing.layout;
        let (Ok(end), Some(parts)) = (usize::try_from(layout.end), layout.parts()) else {
            self.give_seat_image_back(seat, layout.start);
            missed("the image is not this model's layout for its range");
            return Ok(SeatImageAnswerRepr::nothing());
        };
        let (state, drafter) = landing.state.split_at(parts[2]);
        let carried = !drafter.is_empty() && drafter.len() as u64 == self.engine.context_bytes();
        let failed = engine_failed("engine-import-seat");
        let written = self
            .finish_kv_import(StreamOf::Seat, &landing.blocks)
            .map_err(|error| crate::engine::EngineError(error.to_string()))
            .and_then(|()| {
                if state.is_empty() {
                    Ok(())
                } else {
                    self.engine.restore_slot(seat, state)
                }
            })
            .map_err(&failed)
            .and_then(|()| {
                if carried {
                    // the drafter's context takes a ring: its room first, the row's blocks written
                    self.make_ring_room([seat])?;
                    self.engine.context_import(seat, drafter).map_err(&failed)
                } else {
                    Ok(())
                }
            });
        // A drafter's context the image did not carry (or one of another size, skipped) starts where the seat stands:
        // the cost is draft acceptance, never a token.
        let written = written.and_then(|()| {
            if !carried || !self.engine.dflash_can_draft(seat, end) {
                self.make_ring_room([seat])?;
                self.engine.dflash_start_at(seat, end);
            }
            Ok(())
        });
        if let Err(refusal) = written {
            self.give_seat_image_back(seat, layout.start);
            // the seat's blocks are mapped by now: what the card could not map is its page
            let refusal = match refusal {
                NvidiaRefusal::OutOfDeviceMemory => self.one_page_short(),
                refusal => refusal,
            };
            return match wait_of(&refusal) {
                Some(code) => {
                    import_missed(&refusal);
                    Ok(exhausted(code))
                }
                None => Err(refusal),
            };
        }
        self.seats.set_held(seat, end);
        Ok(SeatImageAnswerRepr {
            positions: layout.end,
            ..SeatImageAnswerRepr::nothing()
        })
    }

    /// **`get_seat_image_limits`**: group 30's window, the largest image a seat of this model gives (every block of a
    /// window, the state page and the drafter's context), ranged for a seat that rewinds, a drafter section where the
    /// engine has a drafter's context, reads that wait behind the card's one stream (`seat_reads_unfenced` 0), and a
    /// host tier that frees card memory (a discrete card). A model whose seats move as no image answers a bound of 0.
    pub(crate) fn seat_image_limits(&self, slot: u32) -> NvidiaResult<SeatImageLimitsRepr> {
        self.seats.admit(index(slot)?)?;
        let served = self.seat_images_served();
        let widest = (SEAT_IMAGE_HEADER_BYTES as u64)
            .saturating_add(self.engine.kv_image_bytes(self.seats.window_blocks()))
            .saturating_add(self.engine.snapshot_page_bytes())
            .saturating_add(self.engine.context_bytes())
            .min(SeatImageRepr::MAX_IMAGE_BYTES);
        Ok(SeatImageLimitsRepr {
            struct_size: std::mem::size_of::<SeatImageLimitsRepr>(),
            window_bytes: PREFIX_TRANSFER_WINDOW_BYTES as u64,
            max_image_bytes: if served { widest } else { 0 },
            ranged: u32::from(served && self.seats_rewind()),
            carries_drafter: u32::from(served && self.engine.context_bytes() > 0),
            seat_reads_unfenced: 0,
            host_tier_reachable: 1,
            reserved: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, EngineLimits};
    use tenta_device::plugin::repr::{
        BatchedStepRepr, ModelHandle, SeatContextRepr, SecurityEnvelope, WorkspaceHandle,
    };

    fn image_of(slot: u32, len: u64, offset: u64, image_bytes: u64) -> SeatImageRepr {
        SeatImageRepr {
            struct_size: std::mem::size_of::<SeatImageRepr>(),
            seat: SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security: SecurityEnvelope {
                    security_context: 1,
                    tenant: 1,
                },
                device_incarnation: 1,
                model: ModelHandle::new(1, 1),
                workspace: WorkspaceHandle::new(1, 1),
                slot,
                waiting: 0,
            },
            start: 0,
            len,
            offset,
            image_bytes,
            flags: 0,
            reserved: 0,
        }
    }

    fn step(slot: u32, token: u32, position: u64) -> BatchedStepRepr {
        BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position,
        }
    }

    /// **The window reader is the page byte for byte**: windows of any size read from the page's parts concatenate to
    /// the page, and a window past it is refused.
    #[test]
    fn page_windows_of_any_size_concatenate_to_the_page() {
        let parts = [5_usize, 0, 17, 3, 64];
        let page: Vec<u8> = (0..parts.iter().sum::<usize>())
            .map(|at| (at * 7 + 3) as u8)
            .collect();
        let starts: Vec<usize> = parts
            .iter()
            .scan(0, |at, len| {
                let start = *at;
                *at += len;
                Some(start)
            })
            .collect();
        for window in [1, 2, 4, 16, 63, 89, 200] {
            let mut read = vec![0u8; page.len()];
            for (index, chunk) in read.chunks_mut(window).enumerate() {
                crate::engine::read_page_window(
                    &parts,
                    index * window,
                    chunk,
                    |part, from, into| {
                        let at = starts[part] + from;
                        assert!(from + into.len() <= parts[part], "inside its part");
                        into.copy_from_slice(&page[at..at + into.len()]);
                        Ok(())
                    },
                )
                .expect("a window inside the page");
            }
            assert_eq!(read, page, "windows of {window}");
        }
        let mut past = [0u8; 2];
        assert!(
            crate::engine::read_page_window(&parts, page.len() - 1, &mut past, |_, _, _| Ok(()))
                .is_err()
        );
    }

    /// **A hybrid seat leaves as an image and comes back bit for bit** on the first 8 layers of the bench's Qwen 3.8
    /// 27B MXFP4 on card 0 of the process (pin it with `CUDA_VISIBLE_DEVICES`): the state window reader concatenates to
    /// `snapshot_slot`'s page; seat 0's image, read in windows, imported into an acquired empty seat and read again is
    /// the same bytes; and the next row of the imported seat, alone and inside a batch, is the row of a seat that took
    /// the same prompt and never left, as is the next row of the exported seat itself.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn an_imported_hybrid_seat_steps_the_rows_of_a_seat_that_never_left() {
        fn model_file() -> &'static str {
            tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
        }
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let mut file = crate::loader::GgufFile::open(model_file()).expect("the model file");
        let shape = Engine::shape_of(&file).expect("a hybrid shape");
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 4 * 8,
            max_blocks: 8,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = Engine::from_gguf(&card, &mut file, limits, Some(8)).expect("the engine");
        let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
        let row = served.row_bytes();
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let prompt: Vec<u32> = (0..37).map(|t| 1000 + (t * 131 + 17) % 4000).collect();
        // seat 0 leaves; seat 3 takes the same prompt and never leaves
        for slot in [0, 3] {
            served.prefill(slot, 0, &prompt, row).expect("a prompt");
        }
        let page = served.engine.snapshot_slot(0).expect("the page");
        for window in [1_usize, 4093, 1 << 20, page.len()] {
            let mut read = vec![0u8; page.len()];
            for (index, chunk) in read.chunks_mut(window).enumerate() {
                served
                    .engine
                    .snapshot_slot_window(0, index * window, chunk)
                    .expect("a window");
            }
            assert!(read == page, "state windows of {window} are the page");
        }
        let len = prompt.len() as u64;
        let length = served
            .export_seat(&image_of(0, len, 0, 0), &mut [])
            .expect("a query");
        let window = 1 << 20;
        let mut image = vec![0u8; length as usize];
        for (index, chunk) in image.chunks_mut(window).enumerate() {
            let read = image_of(0, len, (index * window) as u64, length);
            assert_eq!(served.export_seat(&read, chunk), Ok(length));
        }
        let seat = served.acquire_seat().expect("a seat").seat;
        let mut at = 0;
        let mut answer = SeatImageAnswerRepr::nothing();
        for chunk in image.chunks(window) {
            answer = served
                .import_seat(&image_of(seat, len, at, length), chunk)
                .expect("a window");
            at += chunk.len() as u64;
        }
        assert_eq!(
            answer.positions, len,
            "the imported seat stands at the image's end"
        );
        let mut again = vec![0u8; length as usize];
        assert_eq!(
            served.export_seat(&image_of(seat, len, 0, 0), &mut []),
            Ok(length)
        );
        assert_eq!(
            served.export_seat(&image_of(seat, len, 0, length), &mut again),
            Ok(length)
        );
        assert!(again == image, "the imported seat exports the same image");

        let mut presence = [0_u8; 1];
        let token = 2024;
        let never_left = served
            .decode_batched(&[step(3, token, len)], &mut presence, row)
            .expect("the reference row");
        let imported = served
            .decode_batched(&[step(seat, token, len)], &mut presence, row)
            .expect("the imported seat's row");
        let exported = served
            .decode_batched(&[step(0, token, len)], &mut presence, row)
            .expect("the exported seat's row");
        assert!(bits(&imported) == bits(&never_left), "alone");
        assert!(
            bits(&exported) == bits(&never_left),
            "the exported seat is unchanged"
        );
        let mut presences = [0_u8; 2];
        let together = served
            .decode_batched(
                &[step(3, 77, len + 1), step(seat, 77, len + 1)],
                &mut presences,
                2 * row,
            )
            .expect("a batch");
        let width = row / 4;
        assert!(
            bits(&together[..width]) == bits(&together[width..]),
            "inside a batch"
        );
    }
}
