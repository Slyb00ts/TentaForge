// =============================================================================
// File: seat_images.rs
// Description: ABI 49 group 43 on AMD (ADR-0013 amendment of 2026-11-14 on seat images): a hybrid seat's whole context (its key/value blocks and its state record on every card) read out in windows straight from the cards and written back window by window into an acquired, empty seat, with everything taken from the pools before the first byte is written.
// Example: let length = model.export_seat(&query, &mut [])?; let answer = model.import_seat(&window, bytes)?;
// =============================================================================

//! **Scope.** The mixed engine on one card, on the cards of an in-process tensor group and on the
//! stages of a span; a seat that cannot rewind (every hybrid seat) moves only whole: `start` 0 and
//! the end where it stands. Every other engine, a member across processes and a seat with image
//! rows answer a miss.
//!
//! **An image** is a 192-byte header (magic, `start`, `end`, the cards, each card's key/value and
//! state bytes) and then each card's part in rank order ([`crate::kernels::schedule::seat_image`]).
//! **Export stages nothing**: a query answers the length; a read fills its window from the cards.
//! **Import streams**: the first window carries the header; on it every card takes the seat's blocks
//! and record (a pool that cannot give is the code answered on the completing window, with nothing
//! taken), and each window is written into the cards as it arrives. A window out of order, or a
//! failure after the take, gives the seat back empty.

use super::error::{AmdPluginRefusal, AmdPluginResult};
use super::resident::{LoadedModel, ResidentEngine};
use crate::kernels::schedule::ScheduleEngine;
use crate::kernels::schedule::seat_image::SeatPart;
use tenta_device::plugin::repr::{
    PREFIX_TRANSFER_WINDOW_BYTES, SeatImageAnswerRepr, SeatImageLimitsRepr, SeatImageRepr,
};

/// **The seat image's header is `tenta-pool-runtime`'s codec** (`TFSIAM01`, ADR-0069 step 3, slice
/// 3a-1): its names keep their paths here.
pub(crate) use tenta_pool_runtime::transfer::{SEAT_IMAGE_HEADER_BYTES, SEAT_IMAGE_MOST_CARDS};

/// The last export query: what it named and the parts it answered for.
struct Queried {
    slot: u32,
    len: u64,
    image_bytes: u64,
    parts: Vec<SeatPart>,
}

/// An image being received for one seat.
struct Receiving {
    /// **The import's windows in order** (the shared cursor, `tenta_pool_runtime::transfer`): its key
    /// the seat's slot and the range's positions, the image's bytes and those received so far.
    windows: tenta_pool_runtime::transfer::ImportWindows<(u32, u64)>,
    /// The parts taken on every card; `None` once the image is a miss or a pool could not give.
    parts: Option<Vec<SeatPart>>,
    /// Why a take took nothing (the pool code and the group 39 record), answered on the completing
    /// window.
    short: Option<ImageShort>,
}

/// **Why an image's take took nothing** (groups 43 and 44): the `SeatAcquireRepr` exhausted code the
/// import answers (zero for a miss: an image that is not this model's for the range) and the group
/// 39 record it leaves on the model's device ([`super::import_miss`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImageShort {
    pub(crate) exhausted: u32,
    pub(crate) record: AmdPluginRefusal,
}

impl ImageShort {
    /// A miss: no pool was short, the image is not this model's.
    pub(crate) const fn miss(record: AmdPluginRefusal) -> Self {
        Self {
            exhausted: 0,
            record,
        }
    }

    /// **What a card's pool answered as the import's short**: blocks the card's account cannot
    /// back (`bytes_short` named, a room miss), a state record the one byte budget could not back
    /// (`records-short bytes=<N> need=state`), or a state pool with no free slot (no room).
    pub(crate) fn of(short: crate::kernels::schedule::seat_image::SeatImageShort) -> Self {
        use crate::kernels::schedule::seat_image::SeatImageShort;
        let record = match short {
            SeatImageShort::Blocks { bytes_short } => {
                super::import_miss::pools_short(short.exhausted(), bytes_short)
            }
            SeatImageShort::StatePages(take) => super::import_miss::state_short(take),
        };
        Self {
            exhausted: short.exhausted(),
            record,
        }
    }

    /// **Group 44's refusal of a take a pool could not give** (`BUSY`, nothing taken): the room or
    /// the records it waits for where the record names them, else a state pool with no free slot as
    /// before (`TransferPending`, code `OTHER`).
    pub(crate) fn enqueue_refusal(self) -> AmdPluginRefusal {
        if super::import_miss::is_room(&self.record) {
            self.record
        } else {
            AmdPluginRefusal::TransferPending(format!(
                "the seat's pools cannot give its image now (seat-lifecycle pool code {})",
                self.exhausted
            ))
        }
    }
}

/// **The seat image a model has in flight**: the last export query and one import being received.
#[derive(Default)]
pub(crate) struct SeatImageState {
    queried: Option<Queried>,
    receiving: Option<Receiving>,
}

/// Every card's `(key/value bytes, state bytes)`, as the header names them.
fn card_bytes(parts: &[SeatPart]) -> Vec<(u64, u64)> {
    parts
        .iter()
        .map(|part| (part.kv_bytes, part.state_bytes))
        .collect()
}

/// The header of an image of `parts` for `[0, end)` (the codec's).
fn header(end: u64, parts: &[SeatPart]) -> [u8; SEAT_IMAGE_HEADER_BYTES] {
    tenta_pool_runtime::transfer::seat_image_header(end, &card_bytes(parts))
}

/// The image's length: the header and every card's part (the codec's).
fn image_bytes(parts: &[SeatPart]) -> u64 {
    tenta_pool_runtime::transfer::seat_image_bytes(&card_bytes(parts))
}

/// **A seat that moves as an image never rewinds here** (the mixed engine of a recurrent model, the
/// only engine [`LoadedModel::image_cards`] answers): its image is the whole seat from zero.
pub(super) const SEATS_REWIND: bool = false;

/// Records the named miss of a range a hybrid seat cannot move.
fn name_range_miss(detail: &str) {
    eprintln!("tenta-backend-amd seat-image-range: {detail}");
}

impl LoadedModel {
    /// Every card's mixed engine of this model, in rank order; `None` when a card is not one.
    pub(super) fn image_cards(&mut self) -> Option<Vec<&mut ScheduleEngine>> {
        if self.member.is_some() {
            return None;
        }
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|card| match card {
                ResidentEngine::Mixed(engine) => Some(engine.as_mut()),
                _ => None,
            })
            .collect()
    }

    /// The acquired, idle seat a group 43 word names.
    fn image_seat(&self, slot: u32) -> AmdPluginResult<usize> {
        let index = slot as usize;
        if !self.seat_ids.get(index).copied().unwrap_or(false) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a seat image names a seat nobody acquired",
            ));
        }
        self.admit_not_pending(slot)?;
        Ok(index)
    }

    /// Every card's part of `seat`, or `None` for a seat that moves as no image now.
    fn image_parts(
        &mut self,
        seat: usize,
        with_drafter: bool,
    ) -> AmdPluginResult<Option<Vec<SeatPart>>> {
        Ok(self.image_parts_or_why(seat, with_drafter)?.ok())
    }

    /// **Every card's part of `seat`, or why it moves as no image now**: a card's own reason
    /// ([`ScheduleEngine::seat_image_part`]), `member` for a member across processes,
    /// `no-state-page` for a card whose engine is not the mixed one, `cards-differ` for cards that
    /// stand at different positions and `cards-past-limit` past the cards a header names.
    fn image_parts_or_why(
        &mut self,
        seat: usize,
        with_drafter: bool,
    ) -> AmdPluginResult<Result<Vec<SeatPart>, &'static str>> {
        if self.member.is_some() {
            return Ok(Err("member"));
        }
        let Some(cards) = self.image_cards() else {
            return Ok(Err("no-state-page"));
        };
        let mut parts = Vec::with_capacity(cards.len());
        for card in cards {
            match card
                .seat_image_part(seat, with_drafter)
                .map_err(|error| super::error::device_refusal(&error))?
            {
                Ok(part) => parts.push(part),
                Err(why) => return Ok(Err(why)),
            }
        }
        if parts.is_empty() || parts.len() > SEAT_IMAGE_MOST_CARDS {
            return Ok(Err("cards-past-limit"));
        }
        if !parts
            .windows(2)
            .all(|pair| pair[0].positions == pair[1].positions)
        {
            return Ok(Err("cards-differ"));
        }
        Ok(Ok(parts))
    }

    /// Every card's part of `seat` (a move of group 44 reads them), `None` for a seat that moves
    /// as no image now.
    pub(super) fn seat_image_parts(
        &mut self,
        seat: usize,
        with_drafter: bool,
    ) -> AmdPluginResult<Option<Vec<SeatPart>>> {
        self.image_parts(seat, with_drafter)
    }

    /// The take of an import of group 44, as the first window's of group 43: `Err(short)` a miss or
    /// a pool that could not give, with nothing taken.
    pub(super) fn take_seat_image_parts(
        &mut self,
        seat: usize,
        image: &SeatImageRepr,
        first: &[u8],
    ) -> AmdPluginResult<Result<Vec<SeatPart>, ImageShort>> {
        self.take_for_image(seat, image, first)
    }

    /// **`export_seat`**: a query answers the image's length for the acquired seat's whole context
    /// (0 a miss: another range, a seat that cannot move now, beside the group 39 record
    /// `seat-image-none: <reason>` it leaves on the device, [`AmdPluginRefusal::SeatImageNone`]),
    /// reading nothing; a read fills its window straight from the cards and answers `image_bytes`,
    /// or 0 when no such query was made or the seat changed since. The seat is never changed.
    pub fn export_seat(
        &mut self,
        image: &SeatImageRepr,
        destination: &mut [u8],
    ) -> AmdPluginResult<(u64, Option<AmdPluginRefusal>)> {
        let seat = self.image_seat(image.seat.slot)?;
        let with_drafter = image.flags & SeatImageRepr::FLAG_WITH_DRAFTER != 0;
        let none = |why: &'static str| Ok((0, Some(AmdPluginRefusal::SeatImageNone(why))));
        if image.image_bytes == 0 {
            self.seat_image.queried = None;
            let parts = match self.image_parts_or_why(seat, with_drafter)? {
                Ok(parts) => parts,
                Err(why) => return none(why),
            };
            let end = parts[0].positions as u64;
            if image.start != 0 || image.start.checked_add(image.len) != Some(end) {
                name_range_miss(&format!(
                    "a hybrid seat stands at {end} and moves only whole, not [{}, {})",
                    image.start,
                    image.start.saturating_add(image.len)
                ));
                return none("range");
            }
            let length = image_bytes(&parts);
            if length > SeatImageRepr::MAX_IMAGE_BYTES {
                return none("past-max-image-bytes");
            }
            self.seat_image.queried = Some(Queried {
                slot: image.seat.slot,
                len: image.len,
                image_bytes: length,
                parts,
            });
            return Ok((length, None));
        }
        let asked = self.seat_image.queried.as_ref().is_some_and(|queried| {
            queried.slot == image.seat.slot
                && queried.len == image.len
                && queried.image_bytes == image.image_bytes
                && image.start == 0
        });
        if !asked {
            return Ok((0, None));
        }
        let Some(parts) = self.image_parts(seat, with_drafter)? else {
            return Ok((0, None));
        };
        let unchanged = self
            .seat_image
            .queried
            .as_ref()
            .is_some_and(|queried| queried.parts == parts);
        if !unchanged {
            return Ok((0, None));
        }
        let header = header(image.len, &parts);
        let mut sizes = vec![SEAT_IMAGE_HEADER_BYTES];
        sizes.extend(parts.iter().map(|part| part.bytes() as usize));
        // **a window that lies in a registered region is copied by each card straight into it**
        // (the host's sink lent the image's own span in the move pool's chunks,
        // `Book::span_of`): no bank and no copy by the host, a card's stretch of it found by where
        // its bytes lie in the window
        let window = destination.as_ptr() as usize;
        let landing = self.transfers.span_of(window as u64, destination.len());
        let mut cards = self
            .image_cards()
            .ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a seat image over a model of no mixed engine",
            ))?;
        let read = super::transfer_image::copy_window(
            &sizes,
            image.offset,
            destination,
            |part, at, into| match part {
                0 => {
                    into.copy_from_slice(header.get(at..at + into.len()).ok_or_else(|| {
                        std::io::Error::other("a window past the seat image's header")
                    })?);
                    Ok(())
                }
                card => {
                    let landing = landing.map(|span| crate::kernels::transfer::HostSpan {
                        offset: span.offset + (into.as_ptr() as usize - window) as u64,
                        bytes: into.len(),
                        ..span
                    });
                    cards
                        .get_mut(card - 1)
                        .ok_or_else(|| std::io::Error::other("a window past the image's cards"))?
                        .read_seat_window(&parts[card - 1], at as u64, into, landing)
                }
            },
        );
        drop(cards);
        // a card whose queue went without a certain retirement under a landing may still write the
        // region: it is held for good, as a region a lost move named (a miss enqueued nothing)
        if let (Err(error), Some(span)) = (&read, landing)
            && !crate::kernels::schedule::seat_image::SeatExportMiss::is(error)
            && tenta_pool_runtime::transfer::uncertain(self)
        {
            self.transfers.hold_region(span.region.0);
        }
        match read {
            Ok(()) => Ok((image.image_bytes, None)),
            // **an export whose stream could not begin is a miss, never a refusal** (as a prefix
            // export's): it read a seat and moved nothing, and the host keeps the seat as it would
            // with no image
            Err(error) if crate::kernels::schedule::seat_image::SeatExportMiss::is(&error) => {
                eprintln!(
                    "tenta-backend-amd seat-export miss slot={}: {error}",
                    image.seat.slot
                );
                Ok((0, None))
            }
            Err(error) => {
                // (the status alone names no cause: a window the card could not read, on either road)
                eprintln!(
                    "tenta-backend-amd seat-export refused slot={} offset={} landing={}: {error}",
                    image.seat.slot,
                    image.offset,
                    landing.is_some()
                );
                Err(super::error::device_refusal(&error))
            }
        }
    }

    /// **`import_seat`**: one window, in order, of an image for an acquired seat. The first window
    /// names the image: every card takes the seat's blocks and record then (or none does, and the
    /// completing window answers that pool's code); each window is written into the cards as it
    /// arrives; the completing window answers the seat standing at `start + len`. **Beside the
    /// answer the group 39 record the import leaves on the model's device**: a miss's or a pool's
    /// short on the completing window ([`ImageShort`]), nothing on a window that lands or does not
    /// complete the image.
    pub fn import_seat(
        &mut self,
        image: &SeatImageRepr,
        source: &[u8],
    ) -> AmdPluginResult<(SeatImageAnswerRepr, Option<AmdPluginRefusal>)> {
        let seat = self.image_seat(image.seat.slot)?;
        if image.offset == 0 {
            // (an image written over the seat gives up the prompt pass a cut left on it, ABI 80)
            self.drop_prompt_cut(image.seat.slot);
            self.give_back_receiving();
            let taken = self.take_for_image(seat, image, source)?;
            let (parts, short) = match taken {
                Ok(parts) => (Some(parts), None),
                Err(short) => (None, Some(short)),
            };
            self.seat_image.receiving = Some(Receiving {
                windows: tenta_pool_runtime::transfer::ImportWindows::open(
                    (image.seat.slot, image.len),
                    image.image_bytes,
                ),
                parts,
                short,
            });
        }
        let in_order = self.seat_image.receiving.as_ref().is_some_and(|pending| {
            pending.windows.follows(
                &(image.seat.slot, image.len),
                image.image_bytes,
                image.offset,
                source.len() as u64,
            )
        });
        if !in_order {
            self.give_back_receiving();
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a seat image window out of order or past its image",
            ));
        }
        let Some(pending) = self.seat_image.receiving.take() else {
            return Ok((SeatImageAnswerRepr::nothing(), None));
        };
        let written = match pending.parts.as_ref() {
            Some(parts) => self.write_image_window(parts, image.offset, source),
            None => Ok(()),
        };
        let received = pending.windows.received + source.len() as u64;
        if let Err(refusal) = written {
            self.seat_image.receiving = Some(pending);
            self.give_back_receiving();
            return Err(refusal);
        }
        if received != pending.windows.image_bytes {
            self.seat_image.receiving = Some(Receiving {
                windows: tenta_pool_runtime::transfer::ImportWindows {
                    received,
                    ..pending.windows
                },
                ..pending
            });
            return Ok((SeatImageAnswerRepr::nothing(), None));
        }
        let Some(parts) = pending.parts else {
            let short = pending.short.unwrap_or_else(|| {
                ImageShort::miss(super::import_miss::seat_header(pending.windows.key.1))
            });
            return Ok((
                SeatImageAnswerRepr {
                    exhausted: short.exhausted,
                    ..SeatImageAnswerRepr::nothing()
                },
                Some(short.record),
            ));
        };
        let positions = parts[0].positions;
        // every card's last drains land before the seat stands
        let finished = self
            .image_cards()
            .into_iter()
            .flatten()
            .zip(&parts)
            .try_for_each(|(card, part)| card.finish_seat_import(part));
        if let Err(error) = finished {
            self.end_seat_imports(&parts);
            self.give_back_seat(seat);
            return Err(super::error::device_refusal(&error));
        }
        let stands = self
            .image_cards()
            .into_iter()
            .flatten()
            .try_for_each(|card| card.seat_image_written(seat, positions));
        if let Err(error) = stands {
            self.give_back_seat(seat);
            return Err(super::error::device_refusal(&error));
        }
        self.note_imported(seat, positions as u64);
        Ok((
            SeatImageAnswerRepr {
                positions: positions as u64,
                ..SeatImageAnswerRepr::nothing()
            },
            None,
        ))
    }

    /// **The first window's take**: the header admitted against this model's layout for the range,
    /// then every card's blocks and record taken. `Ok(Err(short))` is a miss or a pool that could
    /// not give ([`ImageShort`]), with every card given back. **A card that refuses its take** (a
    /// room it cannot make, a seat that is not empty) refuses the word with every card given back,
    /// but a first card that finds the seat not empty, which took nothing of a seat holding the
    /// caller's positions.
    fn take_for_image(
        &mut self,
        seat: usize,
        image: &SeatImageRepr,
        first: &[u8],
    ) -> AmdPluginResult<Result<Vec<SeatPart>, ImageShort>> {
        use super::import_miss;
        let header_miss = || Ok(Err(ImageShort::miss(import_miss::seat_header(image.len))));
        let Some(end) = tenta_pool_runtime::transfer::seat_image_end(first) else {
            return header_miss();
        };
        // the shared rule of a seat image's range (group 44's word asked it before this take; group
        // 43's first window asks it here)
        let range = tenta_pool_runtime::transfer::admit_seat_image_range(
            end,
            (image.start, image.len),
            SEATS_REWIND,
        );
        if let Err(range) = range {
            eprintln!("tenta-backend-amd {range}");
            return Ok(Err(ImageShort::miss(import_miss::seat_range(range))));
        }
        let Ok(positions) = usize::try_from(end) else {
            return header_miss();
        };
        if positions == 0 {
            return header_miss();
        }
        // each card's state part the header names (its page, then a drafter's part where it carries one)
        let Some(named) = tenta_pool_runtime::transfer::seat_image_parts(first) else {
            return header_miss();
        };
        // **an image a card can never hold is a miss before any card takes anything** (no promise,
        // no record, no spill on any card): every card's figures asked first, the whole image on the
        // card (this road places no lead in a host store)
        let blocks = positions.div_ceil(crate::kernels::chunk::KV_BLOCK_POSITIONS);
        let never = self.image_cards().and_then(|cards| {
            import_miss::never_fits_on(
                "seat-image",
                cards.iter().map(|card| card.import_fit(blocks, false)),
            )
        });
        if let Some(never) = never {
            return Ok(Err(ImageShort::miss(never)));
        }
        let seat_of = crate::kernels::chunk::Seat::admitted(seat);
        let mut parts = Vec::new();
        let mut short = None;
        let mut refused = None;
        // (a tensor group's ranks back one map, all or none: ADR-0069 slice 2b-6; settled after a
        // refused take has given the seat back on every card, so its extents can go)
        let mut held = None;
        if let Some(mut cards) = self.image_cards() {
            held = crate::kernels::schedule::hold_group_map(&mut cards);
            for (index, card) in cards.iter_mut().enumerate() {
                let state_bytes = named.get(index).map_or(0, |(_, state)| *state);
                match card.take_seat_image(seat_of, positions, state_bytes) {
                    Ok(Ok(part)) => parts.push(part),
                    Ok(Err(pool)) => {
                        short = Some(ImageShort::of(pool));
                        break;
                    }
                    Err(error) => {
                        refused = Some((index, super::error::device_refusal(&error)));
                        break;
                    }
                }
            }
        }
        // **a card that refused its take gives the seat back on every card** (its promise, its
        // blocks, its record's room), but a first card that refused the image before taking
        // anything (a seat that is not empty, a model that takes no seat image): the positions it
        // holds are the caller's
        if let Some((index, refusal)) = refused {
            let took_nothing = index == 0
                && matches!(
                    refusal,
                    AmdPluginRefusal::ImportIntoHeldSeat(_) | AmdPluginRefusal::ImportMissed(_)
                );
            if !took_nothing {
                self.give_back_seat(seat);
            }
            self.settle_image_map(held)?;
            return Err(refusal);
        }
        // the header must name exactly what this model takes for the range
        let admitted = short.is_none()
            && !parts.is_empty()
            && parts.len() <= SEAT_IMAGE_MOST_CARDS
            && first.get(..SEAT_IMAGE_HEADER_BYTES) == Some(&self::header(image.len, &parts)[..])
            && image_bytes(&parts) == image.image_bytes;
        if !admitted {
            self.give_back_seat(seat);
            self.settle_image_map(held)?;
            let miss = if parts.is_empty() {
                import_miss::no_sharing()
            } else {
                import_miss::seat_header(image.len)
            };
            return Ok(Err(short.unwrap_or(ImageShort::miss(miss))));
        }
        self.settle_image_map(held)?;
        Ok(Ok(parts))
    }

    /// **The group's map after a seat image's take** (`settle_group_map`): the caps lifted and,
    /// where the take left the ranks' extents apart, every rank given back to where it stood.
    fn settle_image_map(&mut self, held: Option<Vec<usize>>) -> AmdPluginResult<()> {
        let Some(mut cards) = self.image_cards() else {
            return Ok(());
        };
        crate::kernels::schedule::settle_group_map(&mut cards, held)
            .map_err(|error| super::error::device_refusal(&error))
    }

    /// Writes one window of an image into every card it touches.
    fn write_image_window(
        &mut self,
        parts: &[SeatPart],
        offset: u64,
        source: &[u8],
    ) -> AmdPluginResult<()> {
        let mut sizes = vec![SEAT_IMAGE_HEADER_BYTES];
        sizes.extend(parts.iter().map(|part| part.bytes() as usize));
        let mut cards = self
            .image_cards()
            .ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a seat image over a model of no mixed engine",
            ))?;
        let mut window = source.to_vec();
        super::transfer_image::copy_window(
            &sizes,
            offset,
            &mut window,
            |part, at, bytes| match part {
                0 => Ok(()),
                card => cards
                    .get_mut(card - 1)
                    .ok_or_else(|| std::io::Error::other("a window past the image's cards"))?
                    .write_seat_window(&parts[card - 1], at as u64, bytes),
            },
        )
        .map_err(|error| super::error::device_refusal(&error))
    }

    /// Gives back an import half received: its drains in flight land (no copy writes a block
    /// after it went back), then the seat it took is cut to nothing.
    fn give_back_receiving(&mut self) {
        if let Some(pending) = self.seat_image.receiving.take()
            && let Some(parts) = pending.parts
        {
            self.end_seat_imports(&parts);
            self.give_back_seat(pending.windows.key.0 as usize);
        }
    }

    /// Ends every card's import of its part of an image ([`ScheduleEngine::end_seat_import`]).
    fn end_seat_imports(&mut self, parts: &[SeatPart]) {
        for (card, part) in self.image_cards().into_iter().flatten().zip(parts) {
            card.end_seat_import(part);
        }
    }

    /// The seat cut to nothing and its promise given back on every card.
    fn give_back_seat(&mut self, seat: usize) {
        let _ = self.release_seat(seat as u32);
    }

    /// **`get_seat_image_limits`**: group 30's window, the largest image a seat gives (every block of
    /// the window, the state page and the shared drafter's part on every card), no range (a hybrid
    /// seat moves whole), a drafter section where a card's shared DFlash 2 drafter is attached (its
    /// context past the page, adopted by the seat that takes the image), reads that wait for the
    /// card's queue, and a host tier that frees card memory.
    pub fn seat_image_limits(&mut self) -> AmdPluginResult<SeatImageLimitsRepr> {
        let window = self.window;
        let widest = self.image_cards().map_or(0, |cards| {
            cards
                .iter()
                .map(|card| card.seat_image_bytes_most(window))
                .sum::<u64>()
        });
        let max_image_bytes = if widest == 0 {
            0
        } else {
            (SEAT_IMAGE_HEADER_BYTES as u64 + widest).min(SeatImageRepr::MAX_IMAGE_BYTES)
        };
        Ok(SeatImageLimitsRepr {
            struct_size: std::mem::size_of::<SeatImageLimitsRepr>(),
            window_bytes: PREFIX_TRANSFER_WINDOW_BYTES as u64,
            max_image_bytes,
            ranged: 0,
            carries_drafter: u32::from(
                self.image_cards()
                    .is_some_and(|cards| cards.iter().any(|card| card.shared_drafter_attached())),
            ),
            seat_reads_unfenced: 0,
            host_tier_reachable: 1,
            reserved: 0,
        })
    }
}
