// =============================================================================
// File: seat_image_words.rs
// Description: ABI 49 group 43 `SeatImage` on Metal: a seat's context for the positions
//              `[start, start + len)` — its key/value blocks and, for a hybrid model, its
//              recurrent state — read out in windows straight from the seat and written back, in
//              windows, into a seat standing at `start`.
// Example: let length = backend.export_seat(&query, &mut [])?; backend.import_seat(&window, bytes)?;
// =============================================================================

//! **Nothing is staged.** An export query answers the image's length from the header, the range
//! and the state page, reading no byte; a read copies its window straight from the seat's blocks
//! and state buffers, so a seat image costs the host one window. On unified memory a whole image
//! held in host memory would double what the seat holds, so an import does not gather one either:
//! once its header has come (the first window, or the first few when they are short) it checks the
//! header and the seat and maps the range's fresh blocks (or learns the pool cannot give them), and
//! every window is written into the seat as it lands, after checking that the blocks are still the
//! seat's (a seat released or cut between windows refuses the import and nothing is written into
//! blocks that are no longer its own). The seat stands at `start + len` only on the window that
//! completes the image. Each seat has its own import in flight.
//!
//! **Order.** Every word runs under the backend's lock, and a pass holds it until its command
//! buffer completes, so a window is always read behind the seat's last writer and no device-wide
//! wait is needed (`seat_reads_unfenced`); a seat an enqueued step (group 35) names is `BUSY` until
//! that step has run. On unified memory a park to host memory frees nothing
//! (`host_tier_reachable` 0).
//!
//! **A miss is an answer**: a range the seat cannot give (named `seat-image-range`), a header that
//! is not this model's for the range, an engine with no image. A refusal is for a host that broke
//! the contract: a seat nobody acquired, a seat not standing at `start`, a window out of order.

use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult};
use crate::executor::seat_words::slot;
use tenta_pool_runtime::transfer::{
    SEAT_IMAGE_HEADER_BYTES as SEAT_HEADER_BYTES, seat_image_end, seat_image_header,
    superseded_header,
};

use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    PREFIX_TRANSFER_WINDOW_BYTES, SeatContextRepr, SeatImageAnswerRepr, SeatImageLimitsRepr,
    SeatImageRepr,
};

/// **Where an import's bytes land**, decided once its header has come.
#[derive(Debug)]
enum Landing {
    /// The range's fresh blocks, mapped into the seat; every window's body bytes (the first `body`
    /// bytes after the header; a drafter section after them is skipped) are written there.
    Writing { blocks: Vec<u32>, body: usize },
    /// A header that is not this model's image of the range, or an engine with no image: the
    /// windows are taken and dropped.
    Miss,
    /// A range this model's seats cannot take (named when the image completes).
    Range,
    /// The pool could not give the blocks or the state: its `SeatAcquireRepr` code.
    Dry(u32),
    /// A seat that was not acquired or does not stand at the range's start.
    Refused,
}

/// **The seat image a seat is receiving**: what it claims to be, how much has come, its header
/// until the whole header has come, and where it lands once it has.
#[derive(Debug)]
pub(super) struct SeatImport {
    start: u64,
    len: u64,
    image_bytes: u64,
    received: u64,
    header: Vec<u8>,
    landing: Option<Landing>,
}

impl SeatImport {
    /// **Renames the blocks the import mapped** where a cut moved them below it (`trim_released`): the windows still to
    /// come land where the seat's row now names them.
    pub(super) fn rename_blocks(&mut self, rename: impl Fn(&mut [u32])) {
        if let Some(Landing::Writing { blocks, .. }) = &mut self.landing {
            rename(blocks);
        }
    }

    /// The blocks the import mapped, while it is writing.
    fn blocks(&self) -> Option<&[u32]> {
        match &self.landing {
            Some(Landing::Writing { blocks, .. }) => Some(blocks),
            _ => None,
        }
    }
}

/// **What a seat image of one range is** under the shared codec's one form (`TFSIAM01`, 192 bytes): the header names
/// the range's end and the one card's key/value bytes and state bytes, the state part the snapshot page of a seat
/// that folds a recurrence and then, where another writer carried one, a drafter section this backend skips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SeatImageLayout {
    pub(super) end: u64,
    pub(super) kv_bytes: u64,
    pub(super) state_bytes: u64,
    /// A drafter section's bytes, the tail of the card's state part (zero in every image this backend writes).
    pub(super) drafter_bytes: u64,
}

impl SeatImageLayout {
    /// The card's part as the header names it: `(key/value bytes, state bytes)`, a drafter section inside the state.
    fn card(&self) -> (u64, u64) {
        (
            self.kv_bytes,
            self.state_bytes.saturating_add(self.drafter_bytes),
        )
    }

    /// The whole image's bytes, or `None` past what a `u64` holds.
    fn image_bytes(&self) -> Option<u64> {
        (SEAT_HEADER_BYTES as u64)
            .checked_add(self.kv_bytes)?
            .checked_add(self.state_bytes)?
            .checked_add(self.drafter_bytes)
    }

    /// The header the image starts with (the codec's).
    fn header(&self) -> [u8; SEAT_HEADER_BYTES] {
        seat_image_header(self.end, &[self.card()])
    }

    /// The bytes of the body this backend writes and reads: the keys and values, then the state.
    fn body_bytes(&self) -> Option<u64> {
        self.kv_bytes.checked_add(self.state_bytes)
    }
}

/// **The image this model writes of `[start, end)`**, or `None` where it writes none: an engine
/// with no paged blocks, or a range the image cannot name.
pub(super) fn seat_layout(
    engine: &crate::platform::PlatformEngine,
    start: u64,
    end: u64,
) -> Option<SeatImageLayout> {
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    if !engine.shares_prefixes() || end <= start {
        return None;
    }
    let shape = engine.transfer_shape().ok()?;
    let state_bytes = if engine.folds_recurrence() {
        engine.snapshot_page_bytes() as u64
    } else {
        0
    };
    let blocks = end.div_ceil(block) - start / block;
    let layout = SeatImageLayout {
        end,
        kv_bytes: shape.block_pair_bytes()?.checked_mul(blocks)?,
        state_bytes,
        drafter_bytes: 0,
    };
    layout.image_bytes()?;
    Some(layout)
}

/// **The body bytes of an import whose header is `header`**, when it is this model's image of the
/// range and the image is exactly as long as the header says (a drafter section of any length after the
/// body included, the tail of the card's state part); `None` for a miss.
pub(super) fn admitted_body(
    engine: &crate::platform::PlatformEngine,
    image: &SeatImageRepr,
    end: usize,
    header: &[u8],
) -> Option<usize> {
    let bare = seat_layout(engine, image.start, end as u64)?;
    let layout = SeatImageLayout {
        drafter_bytes: image.image_bytes.checked_sub(bare.image_bytes()?)?,
        ..bare
    };
    (seat_image_end(header) == Some(bare.end)
        && header == &layout.header()[..]
        && layout.image_bytes() == Some(image.image_bytes))
    .then(|| usize::try_from(bare.body_bytes()?).ok())
    .flatten()
}

/// Whether this model's seats take an import starting at `start`: a seat that rewinds at any block
/// boundary, one that cannot only at zero.
fn takes_start(engine: &crate::platform::PlatformEngine, start: u64) -> bool {
    if engine.folds_recurrence() {
        start == 0
    } else {
        start.is_multiple_of(crate::placement::METAL_BLOCK_POSITIONS)
    }
}

/// Names the miss of a range the seat cannot move, as `get_refusal_reason` answers it.
fn name_range_miss(detail: &str) {
    crate::reason::note(
        tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
        &format!("seat-image-range: {detail}"),
    );
}

/// The part of the window `[offset, offset + len)` of an image that is its body: the body offset
/// and the window's bytes from there, or `None` for a window inside the header.
fn body_of(offset: u64, len: usize) -> Option<(usize, usize)> {
    let offset = usize::try_from(offset).ok()?;
    let from = offset.max(SEAT_HEADER_BYTES);
    (from < offset.checked_add(len)?).then(|| (from - SEAT_HEADER_BYTES, from - offset))
}

/// Gives back what an import that will not complete mapped into `seat`, where it is still the
/// seat's.
fn abandon(
    device: &crate::platform::PlatformDevice,
    engine: &mut crate::platform::PlatformEngine,
    seat: usize,
    import: &SeatImport,
) -> AppleResult<()> {
    if let Some(blocks) = import.blocks() {
        engine.abandon_seat_import(device, seat, range_of(import.start, import.len)?, blocks)?;
    }
    Ok(())
}

/// The range `[start, start + len)` in positions.
fn range_of(start: u64, len: u64) -> AppleResult<(usize, usize)> {
    let end = start.checked_add(len).ok_or(AppleRefusal::OutOfRange)?;
    Ok((
        usize::try_from(start).map_err(|_| AppleRefusal::OutOfRange)?,
        usize::try_from(end).map_err(|_| AppleRefusal::OutOfRange)?,
    ))
}

/// **Where an import whose header is `header` lands**, decided once the header has come: the
/// seat must be acquired and stand at the range's start, the engine must hold images, the range
/// must be one its seats take and the header this model's; then the range's blocks are mapped, or
/// the pool's code is kept with nothing taken.
fn land(
    engine: &mut crate::platform::PlatformEngine,
    device: &crate::platform::PlatformDevice,
    image: &SeatImageRepr,
    seat: usize,
    range: (usize, usize),
    header: &[u8],
) -> AppleResult<Landing> {
    Ok(if !engine.seat_acquired(seat) {
        Landing::Refused
    } else if !engine.shares_prefixes() {
        Landing::Miss
    } else if !takes_start(engine, image.start) {
        Landing::Range
    } else if !engine.seat_stands_at(seat, range.0) {
        Landing::Refused
    } else if let Some(body) = admitted_body(engine, image, range.1, header) {
        match engine.begin_seat_import(device, seat, range)? {
            Ok(blocks) => Landing::Writing { blocks, body },
            Err(pool) => Landing::Dry(pool),
        }
    } else {
        Landing::Miss
    })
}

impl AppleBackend {
    /// The same preamble for a group 43 transfer word: the phase, the word's admission with its
    /// window, and the seat it names. Answers the model's raw handle.
    fn admit_seat_image(
        &mut self,
        image: &SeatImageRepr,
        window: usize,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        image
            .admit_window(function, window)
            .map_err(|_| AppleRefusal::MalformedStruct("SeatImageRepr"))?;
        self.admit_seat(&image.seat, function)
    }

    /// **`export_seat`**: a query (`image_bytes == 0`, an empty destination) answers the length of
    /// the image of the seat's `[start, start + len)`, 0 for a range the seat cannot give, reading
    /// nothing; a read copies its window straight from the seat and answers `image_bytes`, or 0
    /// when the seat no longer holds that range at that length. The seat is never changed. A seat
    /// nobody acquired is refused, a seat with a verify to commit is `BUSY`.
    pub fn export_seat(
        &mut self,
        image: &SeatImageRepr,
        destination: &mut [u8],
    ) -> AppleResult<u64> {
        let model = self.admit_seat_image(image, destination.len(), GroupFunction::ExportSeat)?;
        let seat = slot(image.seat.slot)?;
        // a seat a group 44 move holds is `BUSY` until the move is collected
        self.admit_unmoved(model, seat)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let engine = &mut record.engine;
        if !engine.seat_acquired(seat) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a seat image of a seat nobody acquired",
            ));
        }
        if engine.verify_pending(seat)
            || super::async_words::seat_in_flight(model, seat)
            || record
                .transfer
                .seat_imports
                .get(&image.seat.slot)
                .is_some_and(|pending| pending.blocks().is_some())
        {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let end = image.end().ok_or(AppleRefusal::OutOfRange)?;
        let (start, end_at) = range_of(image.start, image.len)?;
        let Some(layout) = seat_layout(engine, image.start, end) else {
            return Ok(0);
        };
        // **a seat with a block on the key/value disk tier moves as no image** (the coordinator's ruling of ADR-0069
        // B3): its size query answers 0 (`sized-no-image`, which waiting never cures), a read asked anyway is refused
        // `INVALID` by name, never `BUSY`
        if let Some(on_disk) = engine.seat_on_disk(seat) {
            if image.image_bytes == 0 {
                name_range_miss(&on_disk.to_string());
                return Ok(0);
            }
            return Err(on_disk);
        }
        let Some(blocks) = engine.seat_range_blocks(seat, start, end_at)? else {
            if image.image_bytes == 0 {
                name_range_miss(&format!(
                    "the seat cannot give [{}, {end}){}",
                    image.start,
                    if engine.folds_recurrence() {
                        ": a seat that cannot rewind moves only whole, from 0 to where it stands"
                    } else {
                        ": a block-aligned start and an end on a block or the seat's own end"
                    }
                ));
            }
            return Ok(0);
        };
        let length = layout.image_bytes().ok_or(AppleRefusal::OutOfRange)?;
        if image.image_bytes == 0 {
            return Ok(length);
        }
        if image.image_bytes != length {
            return Ok(0);
        }
        let offset = usize::try_from(image.offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let header = layout.header();
        let in_header = header
            .get(offset.min(SEAT_HEADER_BYTES)..)
            .ok_or(AppleRefusal::OutOfRange)?;
        let head = in_header.len().min(destination.len());
        destination[..head].copy_from_slice(&in_header[..head]);
        if let Some((body, at)) = body_of(image.offset, destination.len()) {
            engine.read_seat_body(seat, &blocks, body, &mut destination[at..])?;
        }
        Ok(length)
    }

    /// **`import_seat`**: one window, in order, of an image for a seat. Every window but the one
    /// completing the image answers nothing; that one answers `start + len` (the seat stands there
    /// as before its export, its blocks its own), nothing for a miss, or the pool's code when the
    /// blocks or the state could not be given (nothing taken). A window out of order, a seat nobody
    /// acquired, one not standing at `start` and one released or cut while its image was received
    /// are refused; a seat with a verify to commit or an enqueued step is `BUSY`.
    pub fn import_seat(
        &mut self,
        image: &SeatImageRepr,
        source: &[u8],
    ) -> AppleResult<SeatImageAnswerRepr> {
        let model = self.admit_seat_image(image, source.len(), GroupFunction::ImportSeat)?;
        let seat = slot(image.seat.slot)?;
        // a seat a group 44 move holds is `BUSY` until the move is collected
        self.admit_unmoved(model, seat)?;
        let device = self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .device;
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let engine = &mut record.engine;
        if engine.verify_pending(seat) || super::async_words::seat_in_flight(model, seat) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let imports = &mut record.transfer.seat_imports;
        let range = range_of(image.start, image.len)?;
        if image.offset == 0 {
            // A new image for this seat replaces one half received.
            if let Some(old) = imports.remove(&image.seat.slot) {
                abandon(&device_record.device, engine, seat, &old)?;
            }
            imports.insert(
                image.seat.slot,
                SeatImport {
                    start: image.start,
                    len: image.len,
                    image_bytes: image.image_bytes,
                    received: 0,
                    header: Vec::with_capacity(SEAT_HEADER_BYTES),
                    landing: None,
                },
            );
        }
        let in_order = imports.get(&image.seat.slot).is_some_and(|pending| {
            pending.start == image.start
                && pending.len == image.len
                && pending.image_bytes == image.image_bytes
                && pending.received == image.offset
        });
        let Some(pending) = imports.get_mut(&image.seat.slot).filter(|_| in_order) else {
            // Nothing half-received is kept past a refusal.
            if let Some(old) = imports.remove(&image.seat.slot) {
                let _given_back = abandon(&device_record.device, engine, seat, &old);
            }
            return Err(AppleRefusal::MalformedStepPayload(
                "a seat image window out of order or past its image",
            ));
        };
        if pending.landing.is_none() {
            let wanted = SEAT_HEADER_BYTES - pending.header.len();
            pending
                .header
                .extend_from_slice(&source[..wanted.min(source.len())]);
            if pending.header.len() == SEAT_HEADER_BYTES {
                pending.landing = Some(land(
                    engine,
                    &device_record.device,
                    image,
                    seat,
                    range,
                    &pending.header,
                )?);
            }
        }
        if let Some(Landing::Writing { blocks, body }) = &pending.landing {
            // The blocks must still be the seat's: a seat released or cut between windows gave
            // them back, and another seat may hold them now.
            if !engine.seat_import_holds(seat, range, blocks)? {
                imports.remove(&image.seat.slot);
                return Err(AppleRefusal::MalformedStepPayload(
                    "a seat image's seat was released or moved while the image was received",
                ));
            }
            if let Some((offset, at)) = body_of(image.offset, source.len())
                && offset < *body
            {
                let bytes = (source.len() - at).min(body - offset);
                if let Err(error) =
                    engine.write_seat_body(seat, blocks, offset, &source[at..at + bytes])
                {
                    if let Some(old) = imports.remove(&image.seat.slot) {
                        let _given_back = abandon(&device_record.device, engine, seat, &old);
                    }
                    return Err(error);
                }
            }
        }
        pending.received += source.len() as u64;
        if pending.received != pending.image_bytes {
            return Ok(SeatImageAnswerRepr::nothing());
        }
        let Some(pending) = imports.remove(&image.seat.slot) else {
            return Ok(SeatImageAnswerRepr::nothing());
        };
        if !engine.seat_acquired(seat) {
            abandon(&device_record.device, engine, seat, &pending)?;
            return Err(AppleRefusal::MalformedStepPayload(
                "a seat image imported into a seat nobody acquired",
            ));
        }
        // An image shorter than its header is no image of this model's.
        match pending.landing.as_ref().unwrap_or(&Landing::Miss) {
            Landing::Writing { blocks, .. } => {
                if engine.finish_seat_import(&device_record.device, seat, range, blocks)? {
                    Ok(SeatImageAnswerRepr {
                        positions: image.end().ok_or(AppleRefusal::OutOfRange)?,
                        ..SeatImageAnswerRepr::nothing()
                    })
                } else {
                    Err(AppleRefusal::MalformedStepPayload(
                        "a seat image's seat moved while the image was received",
                    ))
                }
            }
            // every miss says why in the device's record (group 39), as a prefix import's does
            Landing::Miss => {
                super::transfer_words::note_missed(
                    &superseded_header(&pending.header).map_or_else(
                        || "the seat image is not this model's layout for its range".to_owned(),
                        |form| format!("a seat image under the superseded header {form}"),
                    ),
                );
                Ok(SeatImageAnswerRepr::nothing())
            }
            Landing::Range => {
                name_range_miss(&format!(
                    "a seat that cannot rewind is imported only whole, not from {}",
                    image.start
                ));
                Ok(SeatImageAnswerRepr::nothing())
            }
            Landing::Dry(pool) => {
                let end = image.end().ok_or(AppleRefusal::OutOfRange)?;
                let reach = usize::try_from(end).map_err(|_| AppleRefusal::OutOfRange)?;
                let body = image.image_bytes.saturating_sub(SEAT_HEADER_BYTES as u64);
                let blocks = image
                    .len
                    .div_ceil(crate::placement::METAL_BLOCK_POSITIONS)
                    .max(1);
                // the answer is the pool's code as before (group 43's contract); the record says whether a freed
                // block would land it: a range past the seat's window is no wait
                if super::transfer_words::note_never_fits(&engine.import_fit(blocks)) {
                    // recorded: the model could never hold the image
                } else if engine.batch_room(&[(seat, reach)]) == crate::placement::BatchRoom::Never
                {
                    super::transfer_words::note_missed(
                        "the seat image does not fit the seat's window at any room",
                    );
                } else if *pool
                    == tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_STATE_PAGES
                {
                    crate::reason::note(
                        tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
                        &format!(
                            "{}no recurrent state page is free for the seat image now bytes_short={body}",
                            super::transfer_words::IMPORT_WAITS
                        ),
                    );
                } else {
                    let free = engine
                        .seat_figures(seat)
                        .map_or(0, |figures| figures.free_blocks);
                    super::transfer_words::note_waits("the seat image", blocks, free, body);
                }
                Ok(SeatImageAnswerRepr {
                    exhausted: *pool,
                    ..SeatImageAnswerRepr::nothing()
                })
            }
            Landing::Refused => Err(AppleRefusal::MalformedStepPayload(
                "a seat image imported into a seat that does not stand at its start",
            )),
        }
    }

    /// **`get_seat_image_limits`**: group 30's window; the image of the model's whole window as the
    /// largest; ranged where the seats rewind; no drafter section; reads ordered behind the seat's
    /// last writer; and no host tier, since a park to host memory frees nothing on unified memory.
    pub fn get_seat_image_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> AppleResult<SeatImageLimitsRepr> {
        let model = self.admit_seat(workspace, GroupFunction::GetSeatImageLimits)?;
        if workspace.slot != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "this word names the workspace, slot zero",
            ));
        }
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let engine = &record.engine;
        let largest = seat_layout(engine, 0, record.window)
            .and_then(|layout| layout.image_bytes())
            .map_or(0, |bytes| bytes.min(SeatImageRepr::MAX_IMAGE_BYTES));
        Ok(SeatImageLimitsRepr {
            struct_size: std::mem::size_of::<SeatImageLimitsRepr>(),
            window_bytes: PREFIX_TRANSFER_WINDOW_BYTES as u64,
            max_image_bytes: largest,
            ranged: u32::from(engine.shares_prefixes() && !engine.folds_recurrence()),
            carries_drafter: 0,
            seat_reads_unfenced: 1,
            host_tier_reachable: 0,
            reserved: 0,
        })
    }
}
