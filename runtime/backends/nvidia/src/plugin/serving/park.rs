// =============================================================================
// File: park.rs
// Description: ABI group 16's parked-seat store on NVIDIA (ADR-0055): a request swapped out for want of pool blocks
//              has its seat copied to host memory (its key/value blocks into the store reserved at the start, and its
//              snapshot page, recurrent state and drafter context included) and brought back, bit for bit, into an
//              empty seat.
// Example: let landed = served.park_prefix(slot, positions, handle)?; let back = served.unpark_prefix(slot, handle)?;
// =============================================================================

//! **A swap is a copy, not a re-computation.** `park_prefix` reads the blocks the seat holds through the positions
//! it stands at and its whole snapshot page into host memory under the host's handle; the host then releases the
//! seat. `unpark_prefix` maps fresh blocks inside the promise the host made first, writes the same bytes back and
//! sets the seat to stand where it stood, so its next step continues as an uninterrupted one would: every format is
//! copied verbatim (recurrent state as stored, `f32`, `f16` or `bf16`; keys and values as `f16`), nothing is rounded
//! or recomputed. A parked copy stays until `drop_parked_prefix` (the host gives it back once the seat is restored).
//!
//! **The store is reserved once** (`set_prefix_store_budget`, which the host calls at the start): host memory of the
//! budget's bytes allocated, touched and page-locked for the card then (the card's region
//! [`crate::engine::copy_queue::PARK_REGION`]), never while serving. A park takes a free range of it first fit
//! (`tenta_pool_runtime::ParkRanges`) and the card copies the seat's key/value blocks straight into that range behind
//! the work it has queued, an unpark copies them straight back, both at the link's rate with no bank between
//! (`tenta_pool_runtime::transfer::land_export`, `land_import`); the range is given back when the host drops the copy.
//! The budget is set again only while nothing is parked.
//!
//! **Where the copy does not land it is a miss, never a truncation**: no budget (`set_prefix_store_budget`), a store
//! without the room (its bytes, or no free range long enough), a seat that is not where the host says it is, a handle
//! held already, a card whose copy queue was given up. A restore into a seat that holds anything is a refusal. A seat
//! that cannot rewind (the recurrence folded every position) is parked only while it stands exactly where asked; a seat
//! that rewinds (the dense engine) is parked through the block grid the host rounds to and comes back standing where it
//! stood.
//!
//! **Who owns a range behind a copy that did not land.** A copy has the range by value and answers it back only where nothing
//! writes or reads it any more ([`StoreCopy`]): a refusal before the first copy, a missing queue, a failure that the queue
//! retired. A copy that may still run ([`CopyRefused::Begun`], or a queue that went without a certain retirement) answers none,
//! so nobody can give the range back. On the way in the seat's blocks are the copy's target, and they get a holder that never
//! lets go ([`ServedModel::hold_lost_target`]). The store then takes no new budget, and the loss crosses as the device's,
//! whatever its words are.

use std::collections::BTreeMap;

use crate::engine::EngineError;
use crate::engine::copy_queue::{CopyRefused, PARK_REGION};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::image_runs::SeatImages;
use crate::plugin::serving::transfer::{IMAGE_ROWS, import_missed, missed};
use crate::plugin::serving::{ServedModel, StepEngine};
use tenta_cache::kv_table::KvTable;
use tenta_pool_runtime::transfer::StreamOf;
use tenta_pool_runtime::transfer::{CopyDirection, HostSpan};
use tenta_pool_runtime::{ParkRange, ParkRanges};

/// **The smallest parked-seat store a refused reservation is cut to** ([`ServedModel::hold_park_store`]): below it the store
/// is left out, since it would hold almost no seat (one Gemma 4 E2B seat of 8,256 positions is 57,016,320 bytes).
const PARK_STORE_LEAST_BYTES: usize = 64 << 20;

/// **The copies of an engine that moves its seats by itself** ([`StepEngine::seat_copies`]): a seat whole, its state and
/// its blocks, between the cards and one range of a store that the engine has page-locked.
pub(crate) trait SeatCopies {
    /// The bytes of a seat that stands in so many blocks.
    fn seat_bytes(&self, blocks: usize) -> u64;

    /// Page-lock a store of `bytes` in the place of the one before, which goes. None is held for zero, or behind a refusal.
    ///
    /// # Errors
    /// The driver's refusal of the pages.
    fn hold_store(&mut self, bytes: usize) -> Result<(), EngineError>;

    /// Copy the seat's state and `blocks` out of the cards or into them, the store's bytes from `at` on, and wait for it. A
    /// seat that comes in stands where [`StepEngine::stands_on_page`] put it.
    ///
    /// # Errors
    /// [`CopyRefused::Before`] for a seat without a state or a place past the store, [`CopyRefused::Begun`] once a card may have
    /// a copy.
    fn copy_seat(
        &mut self,
        seat: usize,
        blocks: &[u32],
        at: u64,
        way: CopyDirection,
    ) -> Result<(), CopyRefused>;
}

/// One parked seat.
struct ParkedSeat {
    /// The positions the seat stood at.
    positions: usize,
    /// The store's range holding the key/value image of the blocks holding them, and the state too where the engine copies
    /// its seats by itself ([`SeatCopies`]). `None` once a copy out of it was lost: it may still be read, so it is nobody's.
    kv: Option<ParkRange>,
    /// The bytes of the range and of the page.
    bytes: u64,
    /// The seat's whole snapshot page, empty where the range holds the state.
    page: Vec<u8>,
    /// Whether its state is the one that a longer prompt has there ([`StepEngine::stands_in_a_prompt`]).
    in_a_prompt: bool,
    /// What the seat has read of its pictures.
    images: SeatImages,
}

/// **The parked seats of a model**, by the host's handle, and the ranges of the store reserved for them.
#[derive(Default)]
pub(crate) struct NvidiaParkedStore {
    seats: BTreeMap<u64, ParkedSeat>,
    bytes: u64,
    ranges: ParkRanges,
    /// The log has the last seat that found no room, and none was parked since.
    full: bool,
    /// A copy was lost that may still touch the store.
    lost: bool,
    /// The blocks that lost copies may still write.
    lost_targets: Vec<u32>,
    /// The table refuses the holder of a lost copy's blocks.
    #[cfg(test)]
    pub(super) refuses_holder: bool,
}

/// **How a copy between the seat's blocks and the store went** ([`ServedModel::store_copy`]), and the range
/// wherever nothing of the copy can touch it any more.
enum StoreCopy {
    Landed(ParkRange),
    /// The card's copy queue cannot be had now (given up): nothing was copied.
    NoQueue(ParkRange),
    /// The copy was refused before it began, or failed and was retired.
    Refused {
        error: EngineError,
        range: ParkRange,
    },
    /// The copy may still run, so there is no range to give back.
    Lost(EngineError),
}

/// **A lost copy as it crosses**: the device's loss, which fences the adapter. It is not read out of the error's words, as
/// [`super::engine_failed`] reads them: a copy that may still run is neither a miss nor a seat that is refused alone.
fn copy_lost(call: &'static str, error: &EngineError) -> NvidiaRefusal {
    eprintln!("tenta-backend-nvidia {call} lost a copy that may still run: {error}");
    NvidiaRefusal::Driver { call, code: -1 }
}

impl NvidiaParkedStore {
    /// Host bytes the parked copies hold.
    pub(crate) const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The blocks that a lost copy may still write: they stay where they stand.
    pub(super) fn lost_targets(&self) -> &[u32] {
        &self.lost_targets
    }

    /// Name the store that has no room for a seat, once for every time it runs full.
    fn tell_full(&mut self, wanted: u64, budget: u64) {
        if !std::mem::replace(&mut self.full, true) {
            eprintln!(
                "tenta-backend-nvidia park_store_full: a seat of {wanted} bytes stays on the cards: the {} seats that wait in \
                 host memory hold {} of the {budget} bytes of the swap store (--swap-ram)",
                self.seats.len(),
                self.bytes
            );
        }
    }

    /// Copies held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.seats.len()
    }

    /// Whether the log has the store as full.
    #[cfg(test)]
    pub(crate) fn is_full(&self) -> bool {
        self.full
    }

    /// The store's bytes no parked copy holds.
    #[cfg(test)]
    pub(crate) fn free_store_bytes(&self) -> u64 {
        self.ranges.free_bytes()
    }
}

/// Pin a store of `size` bytes, or of the largest half, quarter and so on that the system pins
/// ([`ServedModel::hold_park_store`]). Answers what is held.
fn pin_store<R: std::fmt::Display>(
    size: usize,
    mut pin: impl FnMut(usize) -> Result<(), R>,
) -> usize {
    let least = PARK_STORE_LEAST_BYTES.min(size);
    let (mut asked, mut refused) = (size, None);
    let held = loop {
        match pin(asked) {
            Ok(()) => break asked,
            Err(error) => refused = Some(error),
        }
        asked /= 2;
        if asked == 0 || asked < least {
            break 0;
        }
    };
    if let Some(error) = refused {
        eprintln!(
            "tenta-backend-nvidia park_store_cut asked={size} held={held} refused=\"{error}\""
        );
    }
    held
}

impl<E: StepEngine> ServedModel<E> {
    /// **Whether the model takes another word**: none behind a parked copy that may still run, whatever its way. The blocks it reads
    /// or writes, the seat's state and its range of the store all stay with whom they are then, also where the blocks got no
    /// holder ([`Self::hold_lost_target`]). A copy that was refused before it began, or failed and was retired, ends nothing.
    ///
    /// # Errors
    /// The device's loss, as the word that lost the copy answered it.
    pub(crate) const fn stands_behind_its_parked_copies(&self) -> NvidiaResult<()> {
        if self.parked.lost {
            return Err(NvidiaRefusal::Driver {
                call: "engine-parked-copy-lost",
                code: -1,
            });
        }
        Ok(())
    }

    /// Whether a seat of this engine can be rewound: it folds no recurrence (the dense engine).
    pub(super) fn seats_rewind(&self) -> bool {
        self.engine.snapshot_page_bytes() == 0
    }

    /// The most bytes one parked seat takes: every block an image of a whole window holds (a ring's from its head) and a
    /// snapshot page.
    pub(crate) fn widest_parked_bytes(&self) -> u64 {
        self.engine
            .kv_image_bytes(self.seats.widest_image_blocks())
            .saturating_add(super::page_bytes(&self.engine))
    }

    /// **Reserves the store for a budget of `bytes`** (`set_prefix_store_budget`): the store before it given back and
    /// `bytes` of host memory page-locked for the card now, its ranges all free; zero holds none, and an engine whose card
    /// moves no image (a tensor group, an encoder) reserves none, so every park there is a miss. **Pages the system
    /// refuses never fail the start**: the store is halved until its pages pin, and left out once half of it would be
    /// under [`PARK_STORE_LEAST_BYTES`] (or under the budget asked, where that is smaller), said once on stderr as
    /// `park_store_cut asked=<bytes> held=<bytes>` with the last refusal; a park past what it holds is then the same miss
    /// as a short budget. Refused while a seat is parked (its copy lies in the store; nothing changes), behind a
    /// copy of a seat that was lost (nothing changes: the store would be freed under it), and where the card's copy queue
    /// went without a certain retirement (a lost copy may still write the store), each by name.
    pub(super) fn hold_park_store(&mut self, bytes: u64) -> NvidiaResult<()> {
        if !self.parked.seats.is_empty() {
            return Err(NvidiaRefusal::pool_short(format!(
                "the parked-seat store holds {} bytes of parked seats: its budget is set again once they are dropped",
                self.parked.bytes
            )));
        }
        if self.parked.lost {
            return Err(NvidiaRefusal::pool_short(
                "a copy of a parked seat was lost and may still touch the parked-seat store, which stays as it is"
                    .to_owned(),
            ));
        }
        let size = usize::try_from(bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
        self.prefix_budget = 0;
        self.parked.ranges = ParkRanges::new(0);
        if let Some(copies) = self.engine.seat_copies() {
            let held = pin_store(size, |bytes| copies.hold_store(bytes));
            self.parked.ranges = ParkRanges::new(held as u64);
            return Ok(());
        }
        let Some(mut lender) = self.engine.image_stream() else {
            return Ok(());
        };
        if lender.uncertain() {
            return Err(NvidiaRefusal::pool_short(
                "the card's transfer queue went without a certain retirement: its copies may still write the parked-seat \
                 store"
                    .to_owned(),
            ));
        }
        let held = pin_store(size, |bytes| lender.hold_park_store(bytes));
        self.parked.ranges = ParkRanges::new(held as u64);
        Ok(())
    }

    /// **Copies the key/value part of `blocks` between the card and `range` of the store**, `direction`
    /// [`CopyDirection::Out`] a park's, [`CopyDirection::In`] an unpark's: the card's copy straight between the blocks
    /// and the store's page-locked range, behind the work queued on the card, waited before this answers. An engine that
    /// copies its seats by itself copies the state of `seat` with them. The range comes back where no copy can touch it any
    /// more, and a lost copy marks the store.
    fn store_copy(
        &mut self,
        seat: usize,
        blocks: &[u32],
        range: ParkRange,
        direction: CopyDirection,
    ) -> StoreCopy {
        let words = |error: std::io::Error| EngineError(error.to_string());
        if let Some(copies) = self.engine.seat_copies() {
            return match copies.copy_seat(seat, blocks, range.offset(), direction) {
                Ok(()) => StoreCopy::Landed(range),
                Err(CopyRefused::Before(error)) => StoreCopy::Refused { error, range },
                Err(CopyRefused::Begun(error)) => {
                    self.parked.lost = true;
                    StoreCopy::Lost(error)
                }
            };
        }
        let pieces = match self.engine.kv_pieces(blocks) {
            Ok(pieces) => pieces,
            Err(error) => {
                let error = words(error);
                return StoreCopy::Refused { error, range };
            }
        };
        let Ok(bytes) = usize::try_from(range.bytes()) else {
            let error = "a parked range past this host's sizes".into();
            return StoreCopy::Refused { error, range };
        };
        let Some(mut lender) = self.engine.image_stream() else {
            return StoreCopy::NoQueue(range);
        };
        if !lender.lands() {
            return StoreCopy::NoQueue(range);
        }
        let span = HostSpan {
            region: PARK_REGION,
            offset: range.offset(),
            bytes,
        };
        match lender.land((StreamOf::Seat, direction), &pieces, (bytes, 0), span) {
            Ok(()) => StoreCopy::Landed(range),
            Err(error) if lender.uncertain() => {
                drop(lender);
                self.parked.lost = true;
                StoreCopy::Lost(words(error))
            }
            Err(error) => StoreCopy::Refused {
                error: words(error),
                range,
            },
        }
    }

    /// **Keeps the blocks that a lost copy may still write from everybody**: a holder is added to each of them that nobody ever
    /// gives back, so the seat can be released without one of them going to another seat or back to the card, and no
    /// compaction moves them ([`NvidiaParkedStore::lost_targets`]). `positions` is where the seat was claimed to, and the table names
    /// the holder's blocks in the order of that claim. `false` where it refuses the holder: the seat has to keep the blocks itself
    /// then, and no word takes them from it ([`Self::stands_behind_its_parked_copies`]).
    fn hold_lost_target(&mut self, seat: usize, positions: usize, blocks: &[u32]) -> bool {
        self.parked.lost_targets.extend_from_slice(blocks);
        #[cfg(test)]
        if self.parked.refuses_holder {
            return false;
        }
        let pool = self.seats.shared_mut();
        let KvTable::Whole(table) = &mut pool.table else {
            return false;
        };
        // a store slot too, which a prefix handle may not name on every pool
        let held = if pool.lanes.lanes() > 1 {
            pool.lanes.share_lanes(table, seat, positions)
        } else {
            table.share(seat, blocks.len())
        };
        held.is_ok_and(|held| held == blocks)
    }

    /// **`park_prefix`**: copies seat `slot`, standing at `positions` (a rewinding seat: at most `positions`, on
    /// the block grid; a seat of ring lanes: exactly at `positions`, anywhere, its rings from the heads that end begins
    /// them at) to host memory under `handle`. `true` when the copy landed, `false` for a miss with nothing moved.
    pub(crate) fn park_prefix(
        &mut self,
        slot: u32,
        positions: u64,
        handle: u64,
    ) -> NvidiaResult<bool> {
        self.drop_prompt_cut(slot);
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        if self.engine.region_pooled() {
            return Ok(false);
        }
        let Some(images) = self.images_that_leave(seat) else {
            return Ok(false);
        };
        let Ok(positions) = usize::try_from(positions) else {
            return Ok(false);
        };
        let held = self.seats.held(seat);
        let blocks_held = self.seats.held_blocks(seat);
        let block = self.seats.block();
        let standing = if self.seats.lanes() > 1 {
            // a ring holds only the window its own end reads (ADR-0069 amendment of 2026-12-05, decision 9)
            held == positions
        } else if self.seats_rewind() {
            // parked through the grid, standing where it stood
            positions.is_multiple_of(block)
                && held <= positions
                && held.div_ceil(block) * block == positions
        } else {
            held == positions
        };
        if positions == 0 || held == 0 || !standing || blocks_held < held.div_ceil(block) {
            return Ok(false);
        }
        if self.parked.seats.contains_key(&handle) {
            return Ok(false);
        }
        // a seat of one lane is copied through the block it stands in, its first blocks; a seat of ring lanes every lane
        // from the head its end begins it at
        let blocks = if self.seats.lanes() > 1 {
            let Some(blocks) = self.seats.image_block_count(held) else {
                return Ok(false);
            };
            blocks
        } else {
            held.div_ceil(block)
        };
        let whole = self.engine.seat_copies().map(|c| c.seat_bytes(blocks));
        let (kv_bytes, page_bytes) = match whole {
            Some(bytes) => (bytes, 0),
            None => (
                self.engine.kv_image_bytes(blocks),
                super::page_bytes(&self.engine),
            ),
        };
        let wanted = kv_bytes.saturating_add(page_bytes);
        if self.parked.bytes.saturating_add(wanted) > self.prefix_budget {
            // only requests under way are parked there, so each such miss may end an answer early
            if whole.is_some() && self.prefix_budget > 0 {
                self.parked.tell_full(wanted, self.prefix_budget);
            }
            return Ok(false);
        }
        let ids = self.seats.image_blocks(seat, held)?;
        // a block of the host key/value store is no block of the card's pool: a seat that streams is not parked (the 3090's
        // two-model cell without the page fix: a streamed seat's park read a store id out of the pool, and the driver's
        // refusal poisoned the backend)
        if let Some(base) = self.seats.store_base()
            && ids.iter().any(|block| *block >= base)
        {
            return Ok(false);
        }
        // free bytes that lie in no range long enough are the same miss as bytes the budget does not have
        let Some(kv) = self.parked.ranges.take(kv_bytes) else {
            if whole.is_some() {
                self.parked.tell_full(wanted, self.prefix_budget);
            }
            return Ok(false);
        };
        let kv = match self.store_copy(seat, &ids, kv, CopyDirection::Out) {
            StoreCopy::Landed(kv) => kv,
            StoreCopy::NoQueue(kv) => {
                self.parked.ranges.give(kv);
                return Ok(false);
            }
            StoreCopy::Refused { error, range } => {
                self.parked.ranges.give(range);
                return Err(super::engine_failed("engine-park-blocks")(error));
            }
            // the range is held for the store's life
            StoreCopy::Lost(error) => return Err(copy_lost("engine-park-blocks", &error)),
        };
        let page = if whole.is_some() {
            Ok(Vec::new())
        } else {
            super::take_page(&self.engine, seat)
        };
        let page = match page {
            Ok(page) => page,
            Err(error) => {
                self.parked.ranges.give(kv);
                return Err(super::engine_failed("engine-park-page")(error));
            }
        };
        let parked = ParkedSeat {
            positions: held,
            bytes: kv.bytes().saturating_add(page.len() as u64),
            kv: Some(kv),
            page,
            in_a_prompt: self.engine.stands_in_a_prompt(seat),
            images,
        };
        self.parked.full = false;
        self.parked.bytes += parked.bytes;
        self.parked.seats.insert(handle, parked);
        Ok(true)
    }

    /// **`unpark_prefix`**: writes the copy under `handle` into the empty seat `slot`, which then stands where it
    /// stood. Answers those positions, or 0 for a handle this model does not hold or a pool without the blocks
    /// (nothing moved, the copy kept). A seat that holds positions is refused, and so is a copy that a lost copy may still
    /// read, as the device's loss.
    pub(crate) fn unpark_prefix(&mut self, slot: u32, handle: u64) -> NvidiaResult<u64> {
        self.drop_prompt_cut(slot);
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            missed(IMAGE_ROWS);
            return Ok(0);
        }
        let parked = self.parked.seats.get(&handle);
        let Some((positions, whole)) = parked.map(|one| (one.positions, one.kv.is_some())) else {
            missed("the handle is no parked copy of this model's");
            return Ok(0);
        };
        if !whole {
            let error = "the parked copy was lost on its way back before".into();
            return Err(copy_lost("engine-unpark", &error));
        }
        if self.seats.held(seat) != 0 || self.seats.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::InvalidCall(
                "a parked seat is restored into a seat that holds positions",
            ));
        }
        // no room is a miss, with nothing mapped; a compaction the room asked for that the card or its row table refused
        // is the device's, never a miss
        match self.image_room(seat, positions, true) {
            Ok(()) => {}
            Err(
                refusal @ (NvidiaRefusal::Driver { .. }
                | NvidiaRefusal::NotComputed(_)
                | NvidiaRefusal::SeatPoisoned),
            ) => return Err(refusal),
            Err(refusal) => {
                import_missed(&refusal);
                return Ok(0);
            }
        }
        let parked = self.parked.seats.remove(&handle);
        let Some((mut parked, kv)) = parked.and_then(|mut one| one.kv.take().map(|kv| (one, kv)))
        else {
            missed("the handle is no parked copy of this model's");
            // what the room mapped (an image's lead placed in store slots) is given back with the miss
            let _ = self.seats.truncate(seat, 0);
            return Ok(0);
        };
        let (restored, kv) = self.restore_parked(seat, positions, &parked, kv);
        // the copy stays parked until the host drops it, without its range where a lost copy may still read that
        parked.kv = kv;
        self.parked.seats.insert(handle, parked);
        restored
    }

    /// **Writes `parked` into the empty `seat`, its room made** ([`Self::unpark_prefix`]): the seat claimed for the image
    /// of `[0, positions)` (`NvidiaSeatPool::claim_image`: a ring's lanes from the heads that end begins them at) and every
    /// lane's row written, its key/value part copied by the card from the store straight into the blocks where they lie
    /// (store slots included, the image's lead on a card that spills), then its page; the seat stands at `positions`. A
    /// mapping the pool refuses is a miss, what the room mapped given back; a write that fails gives the seat back, a miss
    /// too where the card only lacked room for it. `kv` comes back with every answer but one: a copy that was lost may still
    /// read it and write the blocks, so neither goes back ([`Self::hold_lost_target`]), and that answer is the device's loss.
    fn restore_parked(
        &mut self,
        seat: usize,
        positions: usize,
        parked: &ParkedSeat,
        kv: ParkRange,
    ) -> (NvidiaResult<u64>, Option<ParkRange>) {
        let (rows, blocks) = match self.seats.claim_image(seat, positions) {
            Ok(claimed) => claimed,
            Err(NvidiaRefusal::OutOfDeviceMemory) => {
                import_missed(&self.blocks_short(seat, positions));
                let _ = self.seats.truncate(seat, 0);
                return (Ok(0), Some(kv));
            }
            Err(refusal) => {
                import_missed(&refusal);
                let _ = self.seats.truncate(seat, 0);
                return (Ok(0), Some(kv));
            }
        };
        let ringed = self.seats.lanes() > 1;
        let whole = self.engine.seat_copies().is_some();
        let failed = super::engine_failed("engine-unpark");
        let stands = super::write_lane_rows(&mut self.engine, &rows, ringed)
            .map_err(|(_, error)| error)
            .and_then(|()| {
                // the copy brings the seat's state too, so it stands there first
                if whole {
                    self.engine.stands_on_page(seat, positions)
                } else {
                    Ok(())
                }
            });
        let (written, kv) = match stands {
            Err(error) => (Err(error), kv),
            Ok(()) => match self.store_copy(seat, &blocks, kv, CopyDirection::In) {
                StoreCopy::Landed(kv) => (Ok(()), kv),
                StoreCopy::NoQueue(kv) => {
                    let error = "this card's transfer queue was given up".into();
                    (Err(error), kv)
                }
                StoreCopy::Refused { error, range } => (Err(error), range),
                StoreCopy::Lost(error) => {
                    if self.hold_lost_target(seat, positions, &blocks) {
                        self.leave_restored(seat);
                    }
                    return (Err(copy_lost("engine-unpark", &error)), None);
                }
            },
        };
        let written = written.map_err(&failed);
        let in_flight = self.pool_in_flight();
        let written = written.and_then(|()| {
            // the page starts the seat's drafter context, which takes a ring: its room first, the row's blocks written
            // (over the model's fields, the parked copy borrowed)
            super::make_ring_room_in(&mut self.engine, &mut self.seats, in_flight, [seat])?;
            if whole {
                self.engine.dflash_start_at(seat, positions);
                return Ok(());
            }
            super::put_page(&mut self.engine, seat, &parked.page, positions).map_err(&failed)
        });
        // a state that nobody could publish before is not published after its return either
        let written = written.and_then(|()| match parked.in_a_prompt {
            true => Ok(()),
            false => self.engine.ends_decoded(seat).map_err(&failed),
        });
        if let Err(refusal) = written {
            // the store's copy landed, was retired or never began: nothing writes the blocks given back
            self.leave_restored(seat);
            if refusal.is_shortage() {
                import_missed(&refusal);
                return (Ok(0), Some(kv));
            }
            return (Err(refusal), Some(kv));
        }
        self.seats.set_held(seat, positions);
        if parked.images != SeatImages::default() {
            self.commit_images(vec![(seat, parked.images.clone())]);
        }
        (Ok(positions as u64), Some(kv))
    }

    /// The seat of a restore that failed, released.
    fn leave_restored(&mut self, seat: usize) {
        let _ = self.seats.release(seat);
        self.engine.dflash_admitted(self.seats.admitted());
        self.engine.dflash_release(seat);
    }

    /// **`drop_parked_prefix`**: forgets the copy under `handle`; `true` when this model held it. Its range is free again,
    /// unless a lost copy may still read it.
    pub(crate) fn drop_parked_prefix(&mut self, slot: u32, handle: u64) -> NvidiaResult<bool> {
        self.seat_admitted(slot)?;
        Ok(self.parked.seats.remove(&handle).is_some_and(|parked| {
            self.parked.bytes = self.parked.bytes.saturating_sub(parked.bytes);
            if let Some(kv) = parked.kv {
                self.parked.ranges.give(kv);
            }
            true
        }))
    }
}
