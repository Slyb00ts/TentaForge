// =============================================================================
// File: seat_image.rs
// Description: One card's part of a seat image (ABI 49 group 43, ADR-0013 amendment of 2026-11-14) on the hybrid engine: the seat's key/value blocks and its state record laid out as segments of the image, read out and written back one window at a time straight between the card and a window-sized host buffer, never the whole image.
// Example: let part = engine.seat_image_part(seat)?; engine.read_seat_window(&part, 0, &mut window, None)?;
// =============================================================================

//! **A card's part** is, in order: every attention layer's key bytes of the seat's blocks then that
//! layer's value bytes (the blocks in the seat's own order, runs of physical blocks copied whole),
//! then the seat's state page (its record's states, then its windows, as a recurrent snapshot page
//! lays them out). A part is a list of segments, each an offset in the part, a place on the card (a
//! block of a key or value arena, or the seat's state record: never an address, which the engine's
//! resolve answers when a copy is submitted) and a length. It moves through the card's two staging
//! banks as the shared stream moves any part (`tenta_pool_runtime::transfer::BankStream`, ADR-0069
//! item A5): each bank's copy is a job of the card's job table on its copy engine, an export's next
//! bank fills while the host reads this one and an import's drains while the host writes the other,
//! so an export or an import holds two banks of host memory however long the seat is, reserved at
//! the card's first transfer and never allocated for a window.
//!
//! **Order.** A part's stream begins only after every plan this engine left on the card has
//! finished, and no step of the seat runs between an image's windows (the host's one loop), so an
//! export is the seat's bytes as its last step left them; the limits word says so
//! (`seat_reads_unfenced` is 0). An import's last drains are waited before the seat stands
//! ([`ScheduleEngine::finish_seat_import`]), and an import given back half written ends its stream
//! first ([`ScheduleEngine::end_seat_import`]).

use super::ScheduleEngine;
use crate::kernels::transfer::{CopyDirection, ImagePiece, StreamOf};
use std::io;
use tenta_pool_runtime::{ArenaId, Loc};

/// Bytes every window and every segment of a seat image is a whole number of: what the card's copy
/// program moves (sixteen-byte quads).
pub(crate) const SEAT_IMAGE_QUANTUM: u64 = 16;

/// **A seat image the seat cannot take, as its error's payload** (it crosses as the caller's
/// `INVALID`, never as a lost device): `held` a seat that is not empty (blocks held, a verify
/// waiting, a position map that is not plain), else an image of no positions or a model with no
/// recurrence, which takes no seat image.
#[derive(Debug)]
pub(crate) struct SeatImageRefusal {
    pub(crate) held: bool,
    pub(crate) detail: String,
}

impl std::fmt::Display for SeatImageRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for SeatImageRefusal {}

impl SeatImageRefusal {
    /// The refusal as the `io::Error` the engine's words answer.
    pub(crate) fn error(held: bool, detail: String) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, Self { held, detail })
    }
}

/// **A seat export whose stream could not begin, as its error's payload**: the queue or the banks
/// the system refused, or a card whose queue was lost. The export reads a seat and moves nothing,
/// so the word answers a miss (no image) and the seat stays as it was, as a prefix export that
/// could not begin does.
#[derive(Debug)]
pub(crate) struct SeatExportMiss(String);

impl std::fmt::Display for SeatExportMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for SeatExportMiss {}

impl SeatExportMiss {
    /// `error` as the miss the engine's word answers.
    fn error(error: io::Error) -> io::Error {
        io::Error::new(error.kind(), Self(error.to_string()))
    }

    /// Whether `error` is a seat export's miss.
    pub(crate) fn is(error: &io::Error) -> bool {
        error.get_ref().is_some_and(|inner| inner.is::<Self>())
    }
}

/// **Why [`ScheduleEngine::take_seat_image`] took nothing**: the blocks the pool could not promise,
/// with the bytes the card's account lacks for them, or the state slot ([`super::StatePageTake`]: no
/// free slot, or a record the one byte budget could not back). An image a card can never hold is
/// asked of every card before any takes (`seat_images::take_for_image`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SeatImageShort {
    Blocks { bytes_short: u64 },
    StatePages(super::StatePageTake),
}

impl SeatImageShort {
    /// The `SeatAcquireRepr` exhausted code it answers.
    #[must_use]
    pub(crate) const fn exhausted(self) -> u32 {
        use tenta_device::plugin::repr::SeatAcquireRepr;
        match self {
            Self::Blocks { .. } => SeatAcquireRepr::EXHAUSTED_BLOCKS,
            Self::StatePages(_) => SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
        }
    }
}

/// One stretch of a part: `(offset in the part, place on the card of its first byte, bytes)`, the
/// bytes lying together from the place on.
pub(crate) type ImageSegment = (u64, Loc, u64);

/// **One card's part of a seat's image**: the positions it stands at, its blocks, and its segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SeatPart {
    pub(crate) positions: usize,
    pub(crate) blocks: Vec<u32>,
    pub(crate) kv_bytes: u64,
    pub(crate) state_bytes: u64,
    pub(crate) segments: Vec<ImageSegment>,
}

impl SeatPart {
    /// The part's whole length.
    #[must_use]
    pub(crate) const fn bytes(&self) -> u64 {
        self.kv_bytes + self.state_bytes
    }

    /// **The part as the pieces a bank stream moves** (its segments of at least a byte, in image
    /// order, covering it whole): what the stream cuts in slots of one bank and the copy engine resolves when a
    /// slot's copies are submitted.
    ///
    /// # Errors
    /// A segment past this host's addresses.
    pub(crate) fn pieces(&self) -> io::Result<Vec<ImagePiece>> {
        self.segments
            .iter()
            // (a run of no byte, a state window a model does not carry, is no piece)
            .filter(|(_, _, bytes)| *bytes != 0)
            .map(|(image, place, bytes)| {
                Ok(ImagePiece {
                    image: in_part(*image)?,
                    place: *place,
                    bytes: in_part(*bytes)?,
                })
            })
            .collect()
    }
}

/// An offset or a length of a part as this host counts bytes.
fn in_part(bytes: u64) -> io::Result<usize> {
    usize::try_from(bytes)
        .map_err(|_| io::Error::other("a seat image part past this host's addresses"))
}

/// **The segments a seat's blocks and state page make**, as places: every one of `layers` layers'
/// keys then values (layer `l`'s keys arena `l`, its values arena `layers + l`, the order of
/// `kernels::transfer::image_resolve`; `(key, value)` bytes a block), each run of blocks from its
/// first block, then the page runs `(place, bytes)`.
pub(crate) fn part_segments(
    layers: usize,
    (key, value): (u64, u64),
    blocks: &[u32],
    page: &[(Loc, u64)],
) -> io::Result<(Vec<ImageSegment>, u64, u64)> {
    let runs = crate::kernels::transfer::block_runs(blocks);
    let arena = |index: usize| {
        u32::try_from(index)
            .map(ArenaId)
            .map_err(|_| io::Error::other("a seat image of more layers than an arena id holds"))
    };
    let mut segments = Vec::new();
    let mut at = 0_u64;
    for layer in 0..layers {
        for (arena, bytes) in [(arena(layer)?, key), (arena(layers + layer)?, value)] {
            for (first, length) in &runs {
                let length = *length as u64 * bytes;
                segments.push((
                    at,
                    Loc::Block {
                        arena,
                        block: *first,
                        offset: 0,
                    },
                    length,
                ));
                at += length;
            }
        }
    }
    let kv = at;
    for (place, bytes) in page {
        segments.push((at, *place, *bytes));
        at += bytes;
    }
    Ok((segments, kv, at - kv))
}

/// **The most bytes a seat image's page takes** ([`ScheduleEngine::part_of`]'s page): every layer's state and the
/// windows' copy run, rounded up to whole granules as a snapshot's is (`snapshot::page_layout`). Qwen4-35B-A3B's rings
/// end half a granule short, so a figure of the windows alone priced its page 4,096 bytes short, and a seat reaching its
/// window's last block exported past `max_image_bytes` and could never be swapped or parked (the review of 8ec23adf1).
fn image_page_bytes_most(layout: &super::RecordLayout) -> usize {
    layout.states_bytes() + layout.windows_run_bytes()
}

impl ScheduleEngine {
    /// **This card's part of `seat`'s image** for every position it stands at, or why the seat
    /// cannot move as an image now (the reason a group 43 query's zero names,
    /// `seat-image-none: <reason>`): it holds no position (`no-positions`), its model folds no
    /// recurrence or it holds no state page (`no-state-page`), a verify waits for its commit
    /// (`verify-pending`), it holds image rows (`rows-not-plain`), its blocks do not cover its
    /// positions (`blocks-short`), or it holds a streamed block (`holds-store-blocks`). **A block
    /// past its positions is no miss** (the ordinary `BUSY` contract, `plugin::error`): a batched
    /// step refused for room after this seat's row was mapped leaves the seat holding the block its
    /// next position writes in, unwritten; the image is the blocks of its positions, as a park's is.
    ///
    /// **`with_drafter`** (group 43's `FLAG_WITH_DRAFTER`) appends the shared DFlash 2 drafter's
    /// context of the seat past its page where it holds one whole from zero at the seat's positions
    /// (ADR-0054 amendment of 2026-12-11, as a prefix image carries it): the seat that takes the
    /// image adopts it and drafts at once. A seat whose drafter holds no such context moves without.
    pub(crate) fn seat_image_part(
        &mut self,
        seat: usize,
        with_drafter: bool,
    ) -> io::Result<Result<SeatPart, &'static str>> {
        let positions = self.state_positions.get(seat).copied().unwrap_or(0);
        let block = self.geometry.block_positions().max(1);
        let blocks = positions.div_ceil(block);
        let why = if positions == 0 {
            Some("no-positions")
        } else if self.recurrent_layers == 0 || self.state_pages.own(seat).is_none() {
            Some("no-state-page")
        } else if self.pending.get(seat).is_some_and(Option::is_some) {
            Some("verify-pending")
        } else if !self.rope_is_plain(seat) {
            Some("rows-not-plain")
        } else if self.pool.table.held(seat).unwrap_or(0) < blocks {
            Some("blocks-short")
        } else if self.pool.table.holds_store_blocks(seat).unwrap_or(true) {
            // a streamed block (in the pool's host store) does not move as an image (the streaming
            // contract of 2026-11-15)
            Some("holds-store-blocks")
        } else {
            None
        };
        if let Some(why) = why {
            return Ok(Err(why));
        }
        let physical = self
            .pool
            .table
            .region_blocks(seat, blocks)
            .map_err(io::Error::other)?;
        let mut part = self.part_of(positions, physical, seat)?;
        if with_drafter && let Some(image) = self.shared_drafter_seat_image(seat, positions) {
            self.append_drafter_part(&mut part, &image)?;
        }
        Ok(Ok(part))
    }

    /// **Appends the shared drafter's part of `image` past `part`'s page**: its pieces as the
    /// part's last segments, its bytes counted in the part's state bytes (the header's card state,
    /// which an import reads as the page and the part past it).
    fn append_drafter_part(
        &self,
        part: &mut SeatPart,
        image: &tenta_pool_runtime::draft_contexts::DraftContextImage,
    ) -> io::Result<()> {
        let at = in_part(part.bytes())?;
        let (pieces, bytes) = self.shared_drafter_pieces(image, at)?;
        part.segments.extend(
            pieces
                .into_iter()
                .map(|piece| (piece.image as u64, piece.place, piece.bytes as u64)),
        );
        part.state_bytes += bytes as u64;
        Ok(())
    }

    /// The part of a seat standing at `positions` over `blocks`, its state at its own record (each
    /// run the place it lies at in the state records, [`super::STATE_RECORDS`]).
    fn part_of(&self, positions: usize, blocks: Vec<u32>, seat: usize) -> io::Result<SeatPart> {
        let (key, value, layers, _) = self.transfer_shape()?;
        let layout = self.snapshot_layout(seat)?;
        let records = self.working.state_records.va();
        let resolve = self.transfer_resolve();
        let page = layout
            .states
            .iter()
            .chain(std::iter::once(&layout.window))
            .map(|run| {
                let place = resolve
                    .record_place_of(records + run.offset as u64)
                    .ok_or_else(|| io::Error::other("a seat's state run outside its records"))?;
                Ok((place, run.bytes as u64))
            })
            .collect::<io::Result<Vec<(Loc, u64)>>>()?;
        let (segments, kv_bytes, state_bytes) =
            part_segments(layers, (key as u64, value as u64), &blocks, &page)?;
        Ok(SeatPart {
            positions,
            blocks,
            kv_bytes,
            state_bytes,
            segments,
        })
    }

    /// **The largest part of a seat image this card gives**: every block of a `window`-position
    /// seat in every attention layer and its state page; zero for an engine with no recurrence.
    pub(crate) fn seat_image_bytes_most(&self, window: u64) -> u64 {
        if self.recurrent_layers == 0 {
            return 0;
        }
        let Ok((key, value, layers, _)) = self.transfer_shape() else {
            return 0;
        };
        let block = self.geometry.block_positions().max(1) as u64;
        let blocks = window.div_ceil(block);
        let page = image_page_bytes_most(&self.record_layout);
        let drafter =
            usize::try_from(window).map_or(0, |window| self.shared_drafter_image_bytes(window));
        blocks
            .saturating_mul((key + value) as u64)
            .saturating_mul(layers as u64)
            .saturating_add(page as u64)
            .saturating_add(drafter as u64)
    }

    /// **Reads `into.len()` bytes of `part` from `from`** through this card's banks (the shared
    /// stream, [`tenta_pool_runtime::transfer::BankStream`]): the part's first window begins the
    /// stream, after every plan left on the card has finished, and the copy engine fills the next
    /// bank while the host reads this one. A window past the first goes on with the stream of this
    /// part, or begins it again where another word took the banks between two windows (an export
    /// reads any range). A window that is not whole copy quads is refused.
    ///
    /// **A window whose buffer is `landing`, a stretch of a region this card maps, crosses no
    /// bank** (`CardTransfer::land`): the card copies it straight into the region, after every plan
    /// left on the card has finished, and waits it; no stream begins. An export stream of this
    /// seat's pieces left on the banks is forgotten first: its banks were filled before whatever
    /// the seat stepped since, and a later window read through them must begin the stream again.
    pub(crate) fn read_seat_window(
        &mut self,
        part: &SeatPart,
        from: u64,
        into: &mut [u8],
        landing: Option<crate::kernels::transfer::HostSpan>,
    ) -> io::Result<()> {
        quantum(from, into.len() as u64)?;
        let pieces = part.pieces()?;
        if let Some(span) = landing.filter(|span| span.bytes == into.len()) {
            let bytes = usize::try_from(part.bytes())
                .map_err(|_| io::Error::other("a seat image part past this host's addresses"))?;
            // an export that cannot begin moved nothing: the caller's miss, never a lost device
            self.runner
                .finish_pending()
                .and_then(|()| self.runner.wait_behind())
                .and_then(|()| self.transfer.prepare_queue(self.runner.context()))
                .map_err(SeatExportMiss::error)?;
            if self.carries_seat(CopyDirection::Out, &pieces) {
                self.transfer.forget_export();
            }
            let resolve = self.transfer_resolve();
            return self.transfer.land(
                self.runner.context(),
                &pieces,
                bytes,
                in_part(from)?,
                span,
                &resolve,
            );
        }
        if from == 0 || !self.carries_seat(CopyDirection::Out, &pieces) {
            // an export that cannot begin moved nothing: the caller's miss, never a lost device
            self.begin_seat_stream(CopyDirection::Out, part, &pieces)
                .map_err(SeatExportMiss::error)?;
        }
        self.transfer
            .read(in_part(from)?, into, &self.transfer_resolve())
    }

    /// **Writes `bytes` at `from` of `part`** into the card through this card's banks, in order:
    /// the part's first window begins the stream (after the take's plans have finished), a bank
    /// written to its end is drained into the card while the host writes the other, and
    /// [`Self::finish_seat_import`] waits the last drains. A window past the first with no import
    /// of this part in progress is refused (another word took the banks: the bytes written so far
    /// are not all on the card).
    pub(crate) fn write_seat_window(
        &mut self,
        part: &SeatPart,
        from: u64,
        bytes: &[u8],
    ) -> io::Result<()> {
        quantum(from, bytes.len() as u64)?;
        let pieces = part.pieces()?;
        if from == 0 {
            self.begin_seat_stream(CopyDirection::In, part, &pieces)?;
        } else if !self.carries_seat(CopyDirection::In, &pieces) {
            return Err(io::Error::other(
                "a seat image window with no import of its part in progress on this card",
            ));
        }
        self.transfer
            .write(in_part(from)?, bytes, &self.transfer_resolve())
    }

    /// **Completes the import of `part`**: every byte was written and its last drains are waited,
    /// so the next plan reads the seat's blocks and record whole. The stream ends either way.
    ///
    /// # Errors
    /// No import of this part in progress, a part not wholly written, or a drain that failed.
    pub(crate) fn finish_seat_import(&mut self, part: &SeatPart) -> io::Result<()> {
        if part.bytes() == 0 {
            return Ok(());
        }
        if !self.carries_seat(CopyDirection::In, &part.pieces()?) {
            return Err(io::Error::other(
                "a seat image completes with no import of its part in progress on this card",
            ));
        }
        self.transfer.finish(&self.transfer_resolve())
    }

    /// **Ends an import of `part` half written**: its drains in flight are waited, so none writes
    /// the seat's blocks after they are given back. Nothing where the banks carry another stream.
    pub(crate) fn end_seat_import(&mut self, part: &SeatPart) {
        if part
            .pieces()
            .is_ok_and(|pieces| self.carries_seat(CopyDirection::In, &pieces))
        {
            self.transfer.end(&self.transfer_resolve());
        }
    }

    /// Whether the banks carry a seat image's stream of exactly `pieces` in `direction` (a prefix
    /// image's stream through the same banks is another word's).
    fn carries_seat(&self, direction: CopyDirection, pieces: &[ImagePiece]) -> bool {
        self.transfer.stream_of() == Some(StreamOf::Seat)
            && self.transfer.carries(direction, pieces)
    }

    /// Begins the stream of `part` through the banks, every plan this engine left on the card
    /// finished first (an export reads what the last step wrote; an import's drains write after
    /// the take's own plans).
    fn begin_seat_stream(
        &mut self,
        direction: CopyDirection,
        part: &SeatPart,
        pieces: &[ImagePiece],
    ) -> io::Result<()> {
        let bytes = usize::try_from(part.bytes())
            .map_err(|_| io::Error::other("a seat image part past this host's addresses"))?;
        self.runner.finish_pending()?;
        self.runner.wait_behind()?;
        let resolve = self.transfer_resolve();
        self.transfer.begin(
            self.runner.context(),
            (direction, StreamOf::Seat),
            pieces,
            bytes,
            &resolve,
        )
    }

    /// **Takes what `seat` needs to stand at `positions` from an image, before a byte is written**:
    /// the seat must hold nothing and wait for no commit; the blocks are promised and mapped and the
    /// seat's record taken. `Ok(Err(short))` is the pool that could not give ([`SeatImageShort`]),
    /// with nothing taken; a seat that is not empty is refused by a [`SeatImageRefusal`]. Answers
    /// this card's part to write into.
    ///
    /// **`state_bytes`** is the card's state part the image's header names: past this card's page,
    /// the shared drafter's part of the positions, adopted by the seat so it drafts at once and
    /// written by the image. A part of this drafter's size it cannot adopt now (a ring pool dry, a
    /// verdict closed) is passed over, its bytes landing nowhere; a part of another size leaves the
    /// part without it, and the header then names what this card does not take: a miss.
    pub(crate) fn take_seat_image(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        state_bytes: u64,
    ) -> io::Result<Result<SeatPart, SeatImageShort>> {
        let index = seat.index();
        // (a seat whose blocks or record move gives up the prompt pass a cut left on it, ABI 80)
        self.drop_cut_of(index);
        if positions == 0 || self.recurrent_layers == 0 {
            return Err(SeatImageRefusal::error(
                false,
                format!("seat {index} takes no image of {positions} positions on this model"),
            ));
        }
        if self.pool.table.held(index).unwrap_or(0) != 0
            || self.pending.get(index).is_some_and(Option::is_some)
            || !self.rope_is_plain(index)
        {
            return Err(SeatImageRefusal::error(
                true,
                format!("seat {index} takes an image only empty, with no verify waiting"),
            ));
        }
        if let Some((wanted, room)) = self.reserve_sequence(seat, positions)? {
            let short = wanted.saturating_sub(room);
            let pool = self.kv_pool();
            let bytes_short = self.one_budget_bytes_for_blocks(short).unwrap_or_else(|| {
                (pool.bytes() / pool.blocks().max(1) as u64).saturating_mul(short as u64)
            });
            return Ok(Err(SeatImageShort::Blocks { bytes_short }));
        }
        let take = self.take_state_page(seat)?;
        if !take.taken() {
            self.reserve_sequence(seat, 0)?;
            return Ok(Err(SeatImageShort::StatePages(take)));
        }
        // a pool with a host tier makes the card's room first (the memory plan's section 3.6b)
        self.card_room_for(index, 0, positions, &[])?;
        let mapped = self
            .pool
            .table
            .map_and_row(index, positions)
            .map_err(io::Error::other)?;
        if let Some(row) = mapped.to_send() {
            self.block_table.write(mapped.at(), row)?;
        }
        self.send_append_row()?;
        let block = self.geometry.block_positions().max(1);
        let blocks = self
            .pool
            .table
            .region_blocks(index, positions.div_ceil(block))
            .map_err(io::Error::other)?;
        // a card that holds every head's state but walks its own clears the rest, as a restore does
        if self.snapshot_layout(index)?.states.len() > 1 {
            self.clear_carried_state_of(index)?;
        }
        let mut part = self.part_of(positions, blocks, index)?;
        let carried = usize::try_from(state_bytes.saturating_sub(part.state_bytes)).unwrap_or(0);
        if carried > 0 {
            let adopted = match self.shared_drafter_adopt(index, positions, carried) {
                Some(image) => match self.append_drafter_part(&mut part, &image) {
                    Ok(()) => true,
                    Err(error) => {
                        self.shared_drafter_release(index);
                        eprintln!("tenta-backend-amd shared_drafter_image_refused {error}");
                        false
                    }
                },
                None => false,
            };
            // **a drafter part this card cannot adopt is passed over** (the review of `cf7e23048`, its M1: a ring pool dry,
            // a lone request's verdict closed): where the header names exactly this drafter's part of the positions, its
            // bytes are counted in the card's state and land nowhere (no segment names them, as group 30's import and an
            // unpark pass them over), so the image is taken and the seat drafts once it has written a window
            if !adopted && carried == self.shared_drafter_image_bytes(positions) {
                part.state_bytes += carried as u64;
            }
        }
        Ok(Ok(part))
    }

    /// **The seat stands at `positions` once its image is written**: its folded positions, and a
    /// drafter, a prefetch and a pick that start again from there.
    pub(crate) fn seat_image_written(&mut self, seat: usize, positions: usize) -> io::Result<()> {
        self.runner.wait_behind()?;
        if let Some(held) = self.state_positions.get_mut(seat) {
            *held = positions;
        }
        if let Some(drafter) = self.drafter.as_deref_mut() {
            drafter.forget_seat(seat);
        }
        if let Some(slot) = self.prefetched.get_mut(seat) {
            *slot = None;
        }
        if let Some(asked) = self.asked.get_mut(seat) {
            *asked = (false, false, 0);
        }
        if let Some(once) = self.asked_once.get_mut(seat) {
            *once = false;
        }
        if let Some(selected) = self.selected.get_mut(seat) {
            selected.clear();
        }
        Ok(())
    }
}

/// A window that is not whole copy quads is refused.
fn quantum(from: u64, length: u64) -> io::Result<()> {
    if from.is_multiple_of(SEAT_IMAGE_QUANTUM) && length.is_multiple_of(SEAT_IMAGE_QUANTUM) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a seat image window that is not whole sixteen-byte quads",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A part is every layer's keys then values of the seat's block runs, then its page, and the
    /// stream's slots move exactly their overlap with each segment**: every byte of the part is
    /// reached once by the slots that tile it (the part's pieces cut as the bank stream cuts them),
    /// at the card address its segment's place resolves to (the key and value arenas numbered as
    /// `image_resolve` numbers them, the page runs records of the state records).
    ///
    /// **Mutation caught:** pieces that drop a segment or its place, one offset from the part
    /// instead of the slot, segments that skip a run, or values numbered as keys.
    #[test]
    fn windows_tile_a_part_once_at_its_own_addresses() {
        use crate::kernels::schedule::{RecordArena, STATE_RECORDS};
        let layers = [(0x1000_0000, 0x2000_0000), (0x3000_0000, 0x4000_0000)];
        let (resolve, _) = crate::kernels::transfer::image_resolve(&layers, (64, 32));
        let resolve = resolve.with_records(
            STATE_RECORDS,
            RecordArena::Strided {
                base: 0x9000_0000,
                stride: 0x10_0000,
                slots: 32,
            },
        );
        let blocks = [7_u32, 8, 3, 4, 5];
        let page = [(0x9000_0000, 4_096_u64), (0x9100_0000, 1_024)]
            .map(|(at, bytes)| (resolve.record_place_of(at).unwrap(), bytes));
        assert_eq!(
            page[1].0,
            Loc::Record {
                arena: STATE_RECORDS,
                slot: 16,
                offset: 0
            }
        );
        let (segments, kv, state) = part_segments(layers.len(), (64, 32), &blocks, &page).unwrap();
        assert_eq!(kv, 2 * 5 * (64 + 32));
        assert_eq!(state, 5_120);
        let address = |place| {
            tenta_pool_runtime::Resolve::resolve(&resolve, place)
                .expect("a place")
                .0
        };
        let at = |segment: ImageSegment| (segment.0, address(segment.1), segment.2);
        assert_eq!(at(segments[0]), (0, 0x1000_0000 + 7 * 64, 2 * 64));
        assert_eq!(at(segments[1]), (128, 0x1000_0000 + 3 * 64, 3 * 64));
        assert_eq!(at(segments[2]), (320, 0x2000_0000 + 7 * 32, 2 * 32));
        assert_eq!(at(segments[4]), (480, 0x3000_0000 + 7 * 64, 2 * 64));
        assert_eq!(at(segments[8]), (960, 0x9000_0000, 4_096));
        let total = kv + state;
        let part = SeatPart {
            positions: 1,
            blocks: blocks.to_vec(),
            kv_bytes: kv,
            state_bytes: state,
            segments: segments.clone(),
        };
        let pieces = part.pieces().unwrap();
        assert_eq!(pieces.len(), segments.len());
        // a run of no byte (a state window a model does not carry) is no piece of the stream
        let mut with_empty = part.clone();
        with_empty.segments.push((total, segments[8].1, 0));
        assert_eq!(with_empty.pieces().unwrap(), pieces);
        let mut seen = vec![0_u8; total as usize];
        let slot = 96;
        let mut from = 0;
        while from < total {
            let length = slot.min(total - from);
            let range = (from as usize, (from + length) as usize);
            for piece in crate::kernels::transfer::clip_pieces(&pieces, range).unwrap() {
                let (at, bytes) = (piece.image as u64, piece.bytes as u64);
                assert!(at + bytes <= length);
                // the card address is the segment's own, moved by the slot's place in it
                let (offset, base, _) = segments
                    .iter()
                    .copied()
                    .find(|(offset, _, bytes_of)| {
                        from + at >= *offset && from + at < offset + bytes_of
                    })
                    .expect("a segment");
                assert_eq!(address(piece.place), address(base) + (from + at - offset));
                for byte in &mut seen[(from + at) as usize..(from + at + bytes) as usize] {
                    *byte += 1;
                }
            }
            from += length;
        }
        assert!(seen.iter().all(|count| *count == 1));
        assert!(quantum(16, 32).is_ok() && quantum(8, 32).is_err() && quantum(0, 20).is_err());
    }

    /// **An export whose stream could not begin is told from every other failure**: the miss keeps
    /// the cause's kind and text and is known by its payload; a failure of a window's read is not
    /// one (it stays the device's refusal).
    ///
    /// **Mutation caught:** every error read as a miss (a failed read would answer no image and
    /// leave a lost card serving), or none (a card whose banks the system refused would fence).
    #[test]
    fn a_seat_export_that_could_not_begin_is_a_miss() {
        let cause = io::Error::new(io::ErrorKind::OutOfMemory, "the banks' pages were refused");
        let miss = SeatExportMiss::error(cause);
        assert!(SeatExportMiss::is(&miss));
        assert_eq!(miss.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(miss.to_string(), "the banks' pages were refused");
        assert!(!SeatExportMiss::is(&io::Error::other("a copy that failed")));
        assert!(!SeatExportMiss::is(&SeatImageRefusal::error(
            true,
            "held".to_owned()
        )));
    }

    /// **A seat image's page is priced as its export copies it**: every state and the windows' run, rounded up to whole
    /// granules, the page a snapshot of the same record lays out (Qwen4-35B-A3B's rings, its n-gram history past them).
    ///
    /// **Mutation caught:** the page priced as the windows alone, 4,096 bytes short of the run its export copies.
    #[test]
    fn an_image_page_is_priced_as_its_export_copies_it() {
        use super::super::snapshot::{PageShape, page_layout};
        let shape = PageShape {
            slot: 2,
            recurrent_layers: 30,
            state_span: 32 * 128 * 128,
            head_elements: 128 * 128,
            window_span: 3 * 8_192,
            history: 9 * 8_192 + 10 * 4 * 128,
            owned: None,
            ring: 0,
            record_align: 0,
        };
        let layout = page_layout(shape).unwrap();
        let records = super::super::RecordLayout::new(3, 30, 32 * 128 * 128, 3 * 8_192, 0)
            .with_history(9 * 8_192 + 10 * 4 * 128);
        let exported =
            layout.states.iter().map(|run| run.bytes).sum::<usize>() + layout.window.bytes;
        assert_eq!(image_page_bytes_most(&records), exported);
        assert!(exported > records.states_bytes() + records.windows_bytes());
    }
}
