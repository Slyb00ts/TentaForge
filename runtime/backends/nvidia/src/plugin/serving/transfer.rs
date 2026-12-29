// =============================================================================
// File: transfer.rs
// Description: ABI 28 group 30 on NVIDIA (ADR-0054): a published prefix handle's transfer image (its key/value
//              blocks and its recurrent snapshot page) read out in windows for the host's memory and disk tiers,
//              and written back in windows into an empty seat, under the shared codec's one form (TFPXFER1).
// Example: let length = served.export_prefix(&query, &mut [])?; served.import_prefix(&window, bytes)?;
// =============================================================================

//! **The host keeps the bytes, this layer makes and reads them.** An export is a query that answers the handle's
//! image length, then windows whose key/value bytes come through the card's two staging banks (the shared
//! `BankStream`, [`tenta_pool_runtime::transfer::StreamOf::Prefix`]: the next bank fills while the host reads this one) and
//! whose page bytes come from the handle's held page. An import's first window's header is admitted against the layout
//! this model would write for those positions, and the seat's fresh blocks are mapped inside its promise there; each
//! window's key/value bytes are written bank by bank as they arrive (a full bank drains while the host writes the
//! other), and only the page is kept on the host until the window that completes the image.
//!
//! **One form** (`tenta_pool_runtime::transfer::ImageLayout`, `TFPXFER1` version 2, ADR-0069 step 3): the dense engine's
//! image is engine 1, the hybrid engine's engine 2, one card a part: its key/value bytes (every cached layer's keys of
//! the blocks, then its values, the order NVIDIA has always written), its state bytes (the recurrent state and window,
//! then the drafter's context section where the engine has one), one block's key and value bytes of the cache's
//! encoding, the cached layers, and the drafter positions the section carries. The header is 64 bytes, as NVIDIA's
//! own `TFPXNV01` was, so every body byte keeps its offset; a block is 16 positions on every backend, so no header
//! names it. An image under a superseded header is a clean miss, named and counted.
//!
//! **A miss is an answer, never wrong bytes and never a fence**: a handle this model does not hold, a scope that
//! does not admit the asker, a header that is not this model's layout, a pool without the room. A refusal is for a
//! host that broke the contract (a window out of order, an import into a seat that holds blocks).

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::seats::NvidiaSeatPool;
use crate::plugin::serving::{ServedModel, StepEngine};
use std::io;
use tenta_device::plugin::refusal::{BackendRefusal, ReasonRule};
use tenta_device::plugin::repr::PrefixTransferRepr;
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::transfer::HostSpan;
use tenta_pool_runtime::transfer::StreamOf;
use tenta_pool_runtime::transfer::{CardLayout, ImageLayout, ImportWindows, superseded_header};

/// The miss of an image whose header is not this model's layout for its positions.
const NOT_THIS_LAYOUT: &str = "the image is not this model's layout for its positions";

/// **The miss of an image of one lane offered to a pool of ring lanes**: its blocks are a seat's first, not each lane's
/// from the head the image's end begins it at.
const ONE_LANE_IMAGE: &str = "an image of one lane is no image of this pool's ring lanes";

/// **The miss of an image of ring lanes offered to a pool of one lane**: its lanes begin at their heads, not at zero.
const RING_IMAGE: &str = "an image of ring lanes is no image of this pool of one lane";

/// **The layout this engine writes for a prefix of `positions` positions** whose state part carries `ring` drafter
/// positions, or `None` for no positions, for a count off the block grid on a pool of one lane, or figures past a
/// header's words. **On a pool of ring lanes** (ADR-0013 amendment of 2026-12-05, ring images) the header names every
/// lane with the block its part begins at (`NvidiaSeatPool::image_lanes`) and the key/value part holds every lane's
/// blocks from there, at any position; on a pool of one lane it names no lane and the part is the seat's first blocks,
/// as it was.
pub(super) fn image_layout<E: StepEngine>(
    engine: &E,
    seats: &NvidiaSeatPool,
    positions: u64,
    ring: u32,
) -> Option<ImageLayout> {
    let end = usize::try_from(positions).ok()?;
    let blocks = seats.image_block_count(end)?;
    let lanes = seats.image_lanes(engine.kv_lanes(), end)?;
    let (key, value) = engine.kv_block_bytes();
    // The header describes one complete table block. The copy planner still
    // uses the piece on each card. Two and four ranks have different block
    // orders even when the total image length and page size coincide.
    let pieces = u64::try_from(engine.host_blocks()).ok()?;
    let word = |figure: u64| u32::try_from(figure).ok();
    Some(ImageLayout {
        engine: engine.image_engine(),
        positions,
        lanes,
        cards: vec![CardLayout {
            kv_bytes: engine.kv_image_bytes(blocks),
            state_bytes: super::page_bytes(engine),
            key_block: word(key.checked_mul(pieces)?)?,
            value_block: word(value.checked_mul(pieces)?)?,
            layers: u32::try_from(engine.cached_layers()).ok()?,
            ring,
        }],
    })
}

/// **The miss sentence of an image under the superseded header `name`** ([`superseded_header`]'s names).
fn superseded_miss(name: &str) -> &'static str {
    match name {
        "TFPXNV01" => "an image under the superseded header TFPXNV01",
        "TFSINV01" => "an image under the superseded header TFSINV01",
        "TFPXFER1-v1" => "an image under the superseded header TFPXFER1-v1",
        _ => "an image under a superseded header",
    }
}

/// An image being received for one seat.
struct PendingImport {
    /// The windows taken in order, under the seat and the positions every window names.
    windows: ImportWindows<(u32, u64)>,
    /// The seat mapped for the image at its first window and the stream begun into its blocks; else the miss the
    /// completing window records, the image's later windows taken in order and dropped.
    landing: Result<Landing, Miss>,
}

/// **The seat an import writes into**: mapped at the header's window, its key/value part streamed into its blocks
/// through the banks, its page kept here until the image is whole.
struct Landing {
    layout: ImageLayout,
    positions: usize,
    /// The seat's blocks the stream's pieces were planned on: a word between two windows that moved them ends it.
    blocks: Vec<u32>,
    page: Vec<u8>,
}

/// **Why an import is a miss**, recorded by the window that completes the image (every miss writes its own record at
/// the word that answers it).
pub(super) enum Miss {
    /// A miss no room cures ([`missed`]).
    Named(&'static str),
    /// The room's refusal ([`import_missed`]).
    Room(NvidiaRefusal),
    /// A refusal recorded as it is.
    Noted(NvidiaRefusal),
}

impl Miss {
    /// Records the miss as its own group 39 record.
    pub(super) fn note(&self) {
        match self {
            Self::Named(why) => missed(why),
            Self::Room(refusal) => import_missed(refusal),
            Self::Noted(refusal) => crate::plugin::reason::note(refusal),
        }
    }
}

/// **Why a key/value read through the banks did not answer**: a stream that could not begin (or a model whose card
/// moves no image) is a miss with nothing moved; a read of a stream begun that failed is the device's.
pub(super) enum KvRead {
    Miss(io::Error),
    Failed(io::Error),
}

/// The error of a model whose card moves no image.
fn no_stream() -> io::Error {
    io::Error::other("this model's card moves no image")
}

/// **The transfer a model has in flight**: one staged export and one import being received, and the images under a
/// superseded header this model dropped as misses.
#[derive(Default)]
pub(crate) struct NvidiaTransferState {
    /// The handle and the image's whole length of the last export query: nothing of the image is staged, a window is read
    /// from the card's pool blocks and the handle's held page when it is asked for.
    queried: Option<(u64, u64)>,
    receiving: Option<PendingImport>,
    /// Images (group 30's and group 43's) under a header the one form replaced, each dropped as a miss.
    pub(super) superseded: u64,
}

impl NvidiaTransferState {
    /// **The seat a synchronous prefix import is being received into and the blocks its stream writes**: held against
    /// every room, spill and relocation road until the import completes or is dropped.
    pub(crate) fn receiving_into(&self) -> Option<(usize, &[u32])> {
        let pending = self.receiving.as_ref()?;
        let landing = pending.landing.as_ref().ok()?;
        Some((pending.windows.key.0 as usize, &landing.blocks))
    }

    /// Forgets the export query of a handle that is dropped.
    pub(crate) fn forget(&mut self, handle: u64) {
        if self.queried.is_some_and(|(held, _)| held == handle) {
            self.queried = None;
        }
    }

    /// Forgets the standing export query (group 44's export replaces it).
    pub(super) fn forget_query(&mut self) {
        self.queried = None;
    }

    /// The seat a windowed group 30 import is being received for, if any.
    pub(super) fn receiving_slot(&self) -> Option<u32> {
        self.receiving.as_ref().map(|pending| pending.windows.key.0)
    }

    /// **Counts an image under the superseded header `name`** and says so on stderr, answering its miss sentence.
    pub(super) fn superseded(&mut self, name: &'static str) -> &'static str {
        self.superseded = self.superseded.saturating_add(1);
        eprintln!(
            "tenta-backend-nvidia image_missed=superseded header={name} count={}",
            self.superseded
        );
        superseded_miss(name)
    }
}

/// **Records an image's miss as the miss's own group 39 record and answers the miss** (an import's, an unpark's, a seat
/// image's: every miss writes one, so the host reads this miss's record at the word's answer and never an earlier word's): a
/// refusal this backend records keeps its own sentence (the room, `PoolBlocksShort` or `RecordsShort` need `state`,
/// MEMORY; every state page held, `StatePagesDry`, the wait on a slot, OTHER); one it records nothing for is the pool's
/// refusal of the blocks (OTHER).
pub(super) fn import_missed(refusal: &NvidiaRefusal) {
    if refusal.reason_rule() == ReasonRule::NoRecord {
        missed("the pool refuses the image's blocks");
    } else {
        crate::plugin::reason::note(refusal);
    }
}

/// **Records a miss no room cures**, `why` its sentence (OTHER).
pub(super) fn missed(why: &'static str) {
    crate::plugin::reason::note(&NvidiaRefusal::ImportMissed(why));
}

/// The miss of an image the seat holds image rows for, or whose pool is a vision tower's region (no prefix lands there).
pub(super) const IMAGE_ROWS: &str = "the seat holds image rows or its pool is a tower's region";

/// The drafter positions a context section states it carries: its first word (`Engine::dflash_context_export`).
fn section_rows(section: &[u8]) -> Option<u64> {
    Some(u64::from_le_bytes(section.get(..8)?.try_into().ok()?))
}

impl<E: StepEngine> ServedModel<E> {
    /// **Reads `into.len()` bytes of the key/value part of `blocks` from `from`** through the card's banks: the part's
    /// first window, or one past it the banks do not carry for `of` (another word took them between two windows, or the
    /// blocks moved), begins the stream; a stream that cannot begin is a miss, never a lost device. **A window whose
    /// buffer is `landing`, a stretch of a region this card maps, crosses no bank**: the card copies it straight into the
    /// region behind the work queued on the card ([`crate::engine::transfer::LentBankStream::land`]); a queue the card
    /// cannot have is the miss there too.
    pub(super) fn read_kv(
        &mut self,
        of: StreamOf,
        (blocks, kv_bytes): (&[u32], usize),
        (from, landing): (usize, Option<HostSpan>),
        into: &mut [u8],
    ) -> Result<(), KvRead> {
        let pieces = self.engine.kv_pieces(blocks).map_err(KvRead::Miss)?;
        let mut lender = self
            .engine
            .image_stream()
            .ok_or_else(|| KvRead::Miss(no_stream()))?;
        if let Some(span) = landing.filter(|span| span.bytes == into.len()) {
            if !lender.lands() {
                return Err(KvRead::Miss(io::Error::other(
                    "this card's transfer queue was given up",
                )));
            }
            return lender
                .land((of, CopyDirection::Out), &pieces, (kv_bytes, from), span)
                .map_err(KvRead::Failed);
        }
        if from == 0 || !lender.carries(of, CopyDirection::Out, &pieces) {
            lender
                .begin((of, CopyDirection::Out), pieces, kv_bytes)
                .map_err(KvRead::Miss)?;
        }
        lender.read(from, into).map_err(KvRead::Failed)
    }

    /// **Begins `of`'s import of the key/value part of `blocks`** (`kv_bytes` long) through the card's banks.
    ///
    /// # Errors
    /// A card that moves no image, pieces that do not lie in the part, or a settle the queue failed.
    pub(super) fn begin_kv_import(
        &mut self,
        of: StreamOf,
        (blocks, kv_bytes): (&[u32], usize),
    ) -> io::Result<()> {
        let pieces = self.engine.kv_pieces(blocks)?;
        self.engine.image_stream().ok_or_else(no_stream)?.begin(
            (of, CopyDirection::In),
            pieces,
            kv_bytes,
        )
    }

    /// **Writes `from` at `at` of `of`'s import into `blocks`**, in order: refused where the banks carry no import of
    /// exactly those blocks' pieces for `of` (the bytes written so far are not all on the card).
    ///
    /// # Errors
    /// No such import, a write out of order, or a drain that failed.
    pub(super) fn write_kv(
        &mut self,
        of: StreamOf,
        blocks: &[u32],
        at: usize,
        from: &[u8],
    ) -> io::Result<()> {
        let pieces = self.engine.kv_pieces(blocks)?;
        let mut lender = self.engine.image_stream().ok_or_else(no_stream)?;
        if !lender.carries(of, CopyDirection::In, &pieces) {
            return Err(io::Error::other(
                "a window with no import of its blocks in progress on this card",
            ));
        }
        lender.write(at, from)
    }

    /// **Completes `of`'s import into `blocks`**: every byte written and its last drains waited, so the next step reads
    /// the blocks whole. The stream ends either way.
    ///
    /// # Errors
    /// No such import, a part not wholly written, or a drain that failed.
    pub(super) fn finish_kv_import(&mut self, of: StreamOf, blocks: &[u32]) -> io::Result<()> {
        let pieces = self.engine.kv_pieces(blocks)?;
        let mut lender = self.engine.image_stream().ok_or_else(no_stream)?;
        if !lender.carries(of, CopyDirection::In, &pieces) {
            lender.end(of);
            return Err(io::Error::other(
                "an import completes with no import of its blocks in progress on this card",
            ));
        }
        lender.finish()
    }

    /// **Ends `of`'s stream**, its drains in flight waited, so none writes a seat's blocks after they are given back.
    pub(super) fn end_kv(&mut self, of: StreamOf) {
        if let Some(mut lender) = self.engine.image_stream() {
            lender.end(of);
        }
    }

    /// **Gives back seat `seat` an import mapped and could not land**, its stream ended first.
    fn give_prefix_seat_back(&mut self, seat: usize) {
        self.end_kv(StreamOf::Prefix);
        let _ = self.seats.release(seat);
        self.engine.dflash_admitted(self.seats.admitted());
        self.engine.dflash_release(seat);
    }

    /// **Drops the group 30 import being received into `seat`**, its stream ended and its seat given back where it
    /// mapped one: what a release of the seat does first.
    pub(super) fn drop_prefix_import(&mut self, seat: usize) {
        let receiving = self
            .transfer
            .receiving
            .as_ref()
            .is_some_and(|pending| pending.windows.key.0 as usize == seat);
        if receiving
            && self
                .transfer
                .receiving
                .take()
                .is_some_and(|pending| pending.landing.is_ok())
        {
            self.end_kv(StreamOf::Prefix);
        }
    }

    /// **The blocks a prefix image of `positions` holds** (`NvidiaSeatPool::image_block_count`), `None` past a word.
    fn image_block_count(&self, positions: u64) -> Option<usize> {
        self.seats
            .image_block_count(usize::try_from(positions).ok()?)
    }

    /// **The room an image reaching `positions` needs in `seat`** (an import's, an unpark's, a seat image's): its blocks,
    /// then its state page, nothing mapped; **into an empty seat of a card that spills, the image's blocks past the card's
    /// share are placed in store slots and the seat mapped through `positions`** ([`Self::image_room_over_store`]), so the
    /// caller's mapping maps nothing more. A refusal names what is short as the miss's record: the bytes the pool lacks
    /// ([`NvidiaRefusal::PoolBlocksShort`], also where the shared room road answered a shortage, its typed bytes and at
    /// least a block), a state page's bytes ([`NvidiaRefusal::RecordsShort`], need `state`), every page
    /// held by a seat ([`NvidiaRefusal::StatePagesDry`], the wait on a slot), positions the pool cannot map
    /// ([`NvidiaRefusal::ImportMissed`]), or the pool's own refusal; nothing is mapped then. `wait` lands the spills the
    /// card's share waits for in the word (a synchronous word's); without it spills still landing are the room short.
    pub(super) fn image_room(
        &mut self,
        seat: usize,
        positions: usize,
        wait: bool,
    ) -> NvidiaResult<()> {
        if self.seats.lanes() > 1 {
            return self.ring_image_room(seat, positions);
        }
        if self.seats.card_spills() && self.seats.held_blocks(seat) == 0 && positions > 0 {
            return self.image_room_over_store(seat, positions, wait);
        }
        match self.admit_blocks(&[(seat, positions)]) {
            Ok(()) => {}
            Err(NvidiaRefusal::TooLarge) => {
                return Err(NvidiaRefusal::ImportMissed(
                    "the pool cannot map the image's positions",
                ));
            }
            Err(NvidiaRefusal::OutOfDeviceMemory) => return Err(self.blocks_short(seat, positions)),
            // a card that spills makes the room on the shared room road, whose shortage carries its bytes typed
            Err(NvidiaRefusal::PoolShort {
                bytes_short: Some(bytes_short),
                ..
            }) => {
                return Err(NvidiaRefusal::PoolBlocksShort {
                    bytes_short: bytes_short.max(self.seats.block_bytes().max(1)),
                });
            }
            Err(refusal) => return Err(refusal),
        }
        self.admit_state_pages(&[(seat, positions)])?;
        Ok(())
    }

    /// **[`Self::image_room`] on a pool of ring lanes** (no store below it): the blocks a claim of the image into the empty
    /// `seat` maps, each lane from the head the image's end begins it at (`NvidiaSeatPool::image_blocks_short`, never a
    /// ring's reach from zero), a pool backed in extents backing what they lack first, then its state page.
    fn ring_image_room(&mut self, seat: usize, positions: usize) -> NvidiaResult<()> {
        let short = match self.seats.image_blocks_short(seat, positions) {
            Err(NvidiaRefusal::TooLarge) => {
                return Err(NvidiaRefusal::ImportMissed(
                    "the pool cannot map the image's positions",
                ));
            }
            short => short?,
        };
        if short > 0 {
            self.back_for_step(short)?;
            if self.seats.image_blocks_short(seat, positions)? > 0 {
                return Err(self.blocks_short(seat, positions));
            }
        }
        self.admit_state_pages(&[(seat, positions)])?;
        Ok(())
    }

    /// **[`Self::image_room`] into the empty `seat` of a card that spills** (AMD's `map_import_pieces`, over the shared
    /// `SeatPool::prepare_import_room` and `SeatPool::place_import_lead`): the card's share of the image's blocks made (the
    /// room backed, the other seats spilled below their keep tails in the one order, at least the image's own keep tail),
    /// its state page admitted, then its leading blocks past the share placed straight in store slots (no copy: the image's
    /// copies write them where they lie) and the tail mapped on the card, so the seat stands as one that prefilled the
    /// prompt would, nothing of another seat mapped twice; its state page is admitted last, as AMD plans the state after
    /// the rows (a page's record admitted first can take the budget's blocks the lead is placed through). A share the card
    /// cannot make, spills still landing without `wait`, a store that cannot take the lead, or a page that cannot be had
    /// is the room short, with nothing mapped.
    fn image_room_over_store(
        &mut self,
        seat: usize,
        positions: usize,
        wait: bool,
    ) -> NvidiaResult<()> {
        if positions > self.seats.window() {
            return Err(NvidiaRefusal::ImportMissed(
                "the pool cannot map the image's positions",
            ));
        }
        let blocks = positions.div_ceil(self.seats.block());
        let block_bytes = self.seats.block_bytes().max(1);
        let card =
            match tenta_pool_runtime::SeatPool::prepare_import_room(self, seat, blocks, wait)? {
                tenta_pool_runtime::import_room::ImportRoom::Card(card) => card,
                short => {
                    return Err(NvidiaRefusal::PoolBlocksShort {
                        bytes_short: short.bytes_short().max(block_bytes),
                    });
                }
            };
        let lead = blocks - card;
        let store_room = self.seats.shared_mut().import_store_room();
        if lead > store_room {
            return Err(NvidiaRefusal::PoolBlocksShort {
                bytes_short: ((lead - store_room) as u64).saturating_mul(block_bytes),
            });
        }
        let mapped = tenta_pool_runtime::SeatPool::place_import_lead(self, seat, lead)
            .and_then(|()| self.seats.map_and_row(seat, positions).map(drop))
            .and_then(|()| self.admit_state_pages(&[(seat, positions)]));
        if let Err(refusal) = mapped {
            let _ = self.seats.truncate(seat, 0);
            return Err(match refusal {
                NvidiaRefusal::OutOfDeviceMemory => self.blocks_short(seat, positions),
                refusal => refusal,
            });
        }
        Ok(())
    }

    /// **The room sentence of `seat`'s mapping through `positions` refused after its admission passed**: the blocks it
    /// wants past what it holds less those it can map now, as bytes, at least one block's.
    pub(super) fn blocks_short(&self, seat: usize, positions: usize) -> NvidiaRefusal {
        if self.seats.lanes() > 1 {
            // an image's claim on ring lanes, each lane from its head
            let short = self.seats.image_blocks_short(seat, positions).unwrap_or(0);
            return NvidiaRefusal::PoolBlocksShort {
                bytes_short: (short.max(1) as u64).saturating_mul(self.seats.block_bytes().max(1)),
            };
        }
        let wanted = positions
            .div_ceil(self.seats.block())
            .saturating_sub(self.seats.held_blocks(seat));
        let room = self.seats.room_for(seat).unwrap_or(0);
        NvidiaRefusal::PoolBlocksShort {
            bytes_short: (wanted.saturating_sub(room).max(1) as u64)
                .saturating_mul(self.seats.block_bytes().max(1)),
        }
    }

    /// **The drafter positions the handle's held page carries**: its context section's own count, zero for an engine
    /// with no section; `None` for a page that cannot be read or a count past a header's word.
    fn page_ring(&self, share: &tenta_device::plugin::repr::PrefixShareRepr) -> Option<u32> {
        if self.engine.context_bytes() == 0 {
            return Some(0);
        }
        let at = usize::try_from(self.engine.snapshot_page_bytes()).ok()?;
        let mut rows = [0_u8; 8];
        if !self.shares.copy_image_page(share, at, &mut rows) {
            return None;
        }
        u32::try_from(section_rows(&rows)?).ok()
    }

    /// **The drafter positions handle `handle`'s held page carries** ([`Self::page_ring`] by handle, group 44's export).
    pub(super) fn handle_ring(&self, handle: u64) -> Option<u32> {
        if self.engine.context_bytes() == 0 {
            return Some(0);
        }
        let at = usize::try_from(self.engine.snapshot_page_bytes()).ok()?;
        let mut rows = [0_u8; 8];
        if !self.shares.read_page(handle, at, &mut rows) {
            return None;
        }
        u32::try_from(section_rows(&rows)?).ok()
    }

    /// **`export_prefix`**: a query (`image_bytes == 0`, an empty destination) checks that the handle's image can be read and
    /// answers its length, 0 for a miss; a read fills one window, its key/value bytes through the card's banks and its
    /// page bytes from the handle's held page, and answers the image's length, or 0 when no such query was made, the
    /// handle changed since or the banks' stream could not begin. The query is forgotten after the window that reaches
    /// the image's end or on the next query.
    pub(crate) fn export_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        destination: &mut [u8],
    ) -> NvidiaResult<u64> {
        let share = &transfer.share;
        self.seat_admitted(share.slot)?;
        if transfer.image_bytes == 0 {
            self.transfer.queried = None;
            let Some(length) = self.query_export(share) else {
                return Ok(0);
            };
            self.transfer.queried = Some((share.handle, length));
            return Ok(length);
        }
        if self.transfer.queried != Some((share.handle, transfer.image_bytes)) {
            return Ok(0);
        }
        let length = usize::try_from(transfer.image_bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
        let start = usize::try_from(transfer.offset).map_err(|_| NvidiaRefusal::TooLarge)?;
        let end = start
            .checked_add(destination.len())
            .filter(|end| *end <= length)
            .ok_or(NvidiaRefusal::InvalidCall(
                "an export window past its image",
            ))?;
        // the handle's page or blocks gone or changed since the query: a miss
        let served = self.read_export_window(share, length, start, destination);
        if !served || end == length {
            self.transfer.queried = None;
        }
        Ok(if served { transfer.image_bytes } else { 0 })
    }

    /// The image's whole length for a handle whose blocks and page this model can read out, or `None` for a miss.
    fn query_export(&mut self, share: &tenta_device::plugin::repr::PrefixShareRepr) -> Option<u64> {
        let (blocks, page_len) = self.shares.image_parts(share)?;
        let layout = image_layout(
            &self.engine,
            &self.seats,
            share.positions,
            self.page_ring(share)?,
        )?;
        let card = layout.cards.first()?;
        if Some(blocks.len()) != self.image_block_count(share.positions)
            || page_len != card.state_bytes
        {
            return None;
        }
        // an engine whose card moves no image (a tensor group) misses at no cost; one that moves its prefixes by group 44
        // alone answers the length, and a window that is asked for here is a miss
        if !self.engine.moves_prefixes_alone() {
            self.engine.image_stream()?;
        }
        layout.image_bytes()
    }

    /// Fills `destination` with the image's bytes `start..`: the header, the key/value bytes through the card's banks
    /// and the page (the image's tail) from the handle's held page. `false` when the handle is not what the query saw or
    /// the banks did not answer.
    fn read_export_window(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
        length: usize,
        start: usize,
        destination: &mut [u8],
    ) -> bool {
        // the drafter positions are the header's alone, read only where the window reaches the header
        let ring = if start
            < image_layout(&self.engine, &self.seats, share.positions, 0)
                .map_or(0, |layout| layout.header_bytes())
        {
            self.page_ring(share)
        } else {
            Some(0)
        };
        let (Some((blocks, page_len)), Some(layout)) = (
            self.shares
                .image_parts(share)
                .map(|(blocks, page_len)| (blocks.to_vec(), page_len)),
            ring.and_then(|ring| image_layout(&self.engine, &self.seats, share.positions, ring)),
        ) else {
            return false;
        };
        let header_bytes = layout.header_bytes();
        let Some(card) = layout.cards.first() else {
            return false;
        };
        let Some(kv_end) = usize::try_from(card.kv_bytes)
            .ok()
            .and_then(|kv| kv.checked_add(header_bytes))
        else {
            return false;
        };
        if Some(blocks.len()) != self.image_block_count(share.positions)
            || layout.image_bytes() != Some(length as u64)
            || page_len != card.state_bytes
        {
            return false;
        }
        let end = start + destination.len();
        if start < header_bytes {
            let upto = end.min(header_bytes);
            destination[..upto - start].copy_from_slice(&layout.header()[start..upto]);
        }
        let (from, upto) = (start.max(header_bytes), end.min(kv_end));
        if from < upto
            && self
                .read_kv(
                    StreamOf::Prefix,
                    (&blocks, kv_end - header_bytes),
                    (from - header_bytes, None),
                    &mut destination[from - start..upto - start],
                )
                .is_err()
        {
            return false;
        }
        if end > kv_end {
            let from = start.max(kv_end);
            return self.shares.copy_image_page(
                share,
                from - kv_end,
                &mut destination[from - start..],
            );
        }
        true
    }

    /// **The layout an image's first window states, admitted for `positions` positions and `image_bytes` bytes**: the
    /// shared form's header in the same shape as this model's (its engine, positions, every figure but the drafter
    /// positions), the length it states, and drafter positions the card's section holds; else the miss's sentence, an
    /// image under a superseded header named and counted.
    fn admit_image(
        &mut self,
        positions: u64,
        image_bytes: u64,
        first: &[u8],
    ) -> Result<ImageLayout, &'static str> {
        let Some(parsed) = ImageLayout::parse_header(first) else {
            return Err(superseded_header(first)
                .map_or(NOT_THIS_LAYOUT, |name| self.transfer.superseded(name)));
        };
        let ring_bound = self.engine.context_positions();
        let expected = image_layout(&self.engine, &self.seats, positions, 0);
        // an image of one lane and one of ring lanes lay their blocks out differently: each is refused by name by the other
        if let Some(expected) = &expected
            && parsed.lanes.is_empty() != expected.lanes.is_empty()
        {
            return Err(if parsed.lanes.is_empty() {
                ONE_LANE_IMAGE
            } else {
                RING_IMAGE
            });
        }
        let admitted = expected.is_some_and(|expected| parsed.same_shape(&expected))
            && parsed.image_bytes() == Some(image_bytes)
            && parsed
                .cards
                .iter()
                .all(|card| u64::from(card.ring) <= ring_bound);
        if admitted {
            Ok(parsed)
        } else {
            Err(NOT_THIS_LAYOUT)
        }
    }

    /// **`import_prefix`**: one window, in order, of an image for an empty seat. The first window's header is admitted
    /// and the seat's blocks mapped there, its key/value bytes streamed into them bank by bank as the windows arrive.
    /// Every window but the one reaching the image's end answers 0; that one answers `positions` (the seat stands there
    /// as after an attach, its blocks its own) or 0, an image that is not this model's for those positions or no room, a
    /// miss with nothing left mapped. A seat holding positions, or a window out of order, is refused, and the seat an
    /// import mapped is given back.
    pub(crate) fn import_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        source: &[u8],
    ) -> NvidiaResult<u64> {
        self.drop_prompt_cut(transfer.share.slot);
        let share = &transfer.share;
        let seat = self.seat_admitted(share.slot)?;
        self.not_pending(seat)?;
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            missed(IMAGE_ROWS);
            return Ok(0);
        }
        let key = (share.slot, share.positions);
        if transfer.offset == 0 {
            self.transfer.queried = None;
            // an import the host left half written gives its seat back before another begins
            if let Some(pending) = self.transfer.receiving.take()
                && pending.landing.is_ok()
            {
                self.give_prefix_seat_back(pending.windows.key.0 as usize);
            }
            let landing = self.land_header(seat, share.positions, transfer.image_bytes, source)?;
            self.transfer.receiving = Some(PendingImport {
                windows: ImportWindows::open(key, transfer.image_bytes),
                landing,
            });
        }
        let taken = self.transfer.receiving.as_mut().and_then(|pending| {
            pending.windows.take(
                &key,
                transfer.image_bytes,
                transfer.offset,
                source.len() as u64,
            )
        });
        let Some(at) = taken else {
            // nothing half-received is kept past a refusal, and no seat stays mapped for it
            self.drop_receiving();
            return Err(NvidiaRefusal::InvalidCall(
                "an import window out of order or past its image",
            ));
        };
        let at = usize::try_from(at).map_err(|_| NvidiaRefusal::TooLarge)?;
        if let Err(refusal) = self.receive_window(seat, at, source) {
            self.drop_receiving();
            return Err(refusal);
        }
        if !self
            .transfer
            .receiving
            .as_ref()
            .is_some_and(|pending| pending.windows.complete())
        {
            return Ok(0);
        }
        let Some(pending) = self.transfer.receiving.take() else {
            missed("no import is being received");
            return Ok(0);
        };
        self.finish_import(seat, pending)
    }

    /// Drops the import being received, its seat given back where it mapped one.
    fn drop_receiving(&mut self) {
        if let Some(pending) = self.transfer.receiving.take()
            && pending.landing.is_ok()
        {
            self.give_prefix_seat_back(pending.windows.key.0 as usize);
        }
    }

    /// **The first window's landing**: the header admitted, the seat (which must hold nothing: a refusal) given its
    /// room, its blocks mapped and its row written, and the stream begun into its blocks; an image that will not land is
    /// the miss the completing window records, with nothing mapped. A compaction the room asked for that the card or its
    /// row table refused is the device's, never a miss.
    fn land_header(
        &mut self,
        seat: usize,
        image_positions: u64,
        image_bytes: u64,
        first: &[u8],
    ) -> NvidiaResult<Result<Landing, Miss>> {
        let layout = match self.admit_image(image_positions, image_bytes, first) {
            Ok(layout) => layout,
            Err(why) => return Ok(Err(Miss::Named(why))),
        };
        if self.seats.held(seat) != 0 || self.seats.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::InvalidCall(
                "an image is imported into a seat that holds positions",
            ));
        }
        let header_bytes = layout.header_bytes();
        let (Ok(positions), Some(card)) = (
            usize::try_from(image_positions),
            layout.cards.first().copied(),
        ) else {
            return Ok(Err(Miss::Named(
                "the pool cannot map the image's positions",
            )));
        };
        let (Ok(kv_bytes), Ok(page_bytes)) = (
            usize::try_from(card.kv_bytes),
            usize::try_from(card.state_bytes),
        ) else {
            return Ok(Err(Miss::Named(
                "the image's parts do not match its layout",
            )));
        };
        if header_bytes
            .checked_add(kv_bytes)
            .and_then(|at| at.checked_add(page_bytes))
            != usize::try_from(image_bytes).ok()
        {
            return Ok(Err(Miss::Named(
                "the image's parts do not match its layout",
            )));
        }
        match self.image_room(seat, positions, true) {
            Ok(()) => {}
            Err(
                refusal @ (NvidiaRefusal::Driver { .. }
                | NvidiaRefusal::NotComputed(_)
                | NvidiaRefusal::SeatPoisoned),
            ) => return Err(refusal),
            Err(refusal) => return Ok(Err(Miss::Room(refusal))),
        }
        // a ring's lanes are claimed from the heads the image's end begins them at, and stand only there
        let (rows, blocks) = match self.seats.claim_image(seat, positions) {
            Ok(claimed) => claimed,
            // what the room mapped (an image's lead placed in store slots) is given back with the miss
            Err(NvidiaRefusal::OutOfDeviceMemory) => {
                let short = self.blocks_short(seat, positions);
                let _ = self.seats.truncate(seat, 0);
                return Ok(Err(Miss::Room(short)));
            }
            Err(refusal) => {
                let _ = self.seats.truncate(seat, 0);
                return Ok(Err(Miss::Room(refusal)));
            }
        };
        let begun = super::write_lane_rows(&mut self.engine, &rows, self.seats.lanes() > 1)
            .map_err(|(_, error)| io::Error::other(error.to_string()))
            .and_then(|()| self.begin_kv_import(StreamOf::Prefix, (&blocks, kv_bytes)));
        if begun.is_err() {
            self.give_prefix_seat_back(seat);
            return Err(NvidiaRefusal::Driver {
                call: "engine-import-prefix",
                code: -1,
            });
        }
        Ok(Ok(Landing {
            layout,
            positions,
            blocks,
            page: vec![0; page_bytes],
        }))
    }

    /// **One window's bytes at `at` of the image being received into `seat`**: the header's skipped (its first window
    /// admitted it), the key/value bytes written through the banks into the seat's blocks (which must be the blocks the
    /// stream was planned on), the page's kept. Nothing for an image that is a miss.
    fn receive_window(&mut self, seat: usize, at: usize, source: &[u8]) -> NvidiaResult<()> {
        let Some(Ok(landing)) = self
            .transfer
            .receiving
            .as_ref()
            .map(|pending| &pending.landing)
        else {
            return Ok(());
        };
        let header = landing.layout.header_bytes();
        let kv_end = header
            + landing
                .layout
                .cards
                .first()
                .map_or(0, |card| card.kv_bytes as usize);
        let blocks = landing.blocks.clone();
        let positions = landing.positions;
        let end = at + source.len();
        let (from, upto) = (at.max(header), end.min(kv_end));
        if from < upto {
            let now = self.seats.image_blocks(seat, positions)?;
            let written = if now == blocks {
                self.write_kv(
                    StreamOf::Prefix,
                    &blocks,
                    from - header,
                    &source[from - at..upto - at],
                )
            } else {
                Err(io::Error::other(
                    "the importing seat's blocks moved between two windows",
                ))
            };
            if written.is_err() {
                return Err(NvidiaRefusal::Driver {
                    call: "engine-import-prefix",
                    code: -1,
                });
            }
        }
        if end > kv_end
            && let Some(Ok(landing)) = self
                .transfer
                .receiving
                .as_mut()
                .map(|pending| &mut pending.landing)
        {
            let from = at.max(kv_end);
            landing.page[from - kv_end..end - kv_end].copy_from_slice(&source[from - at..]);
        }
        Ok(())
    }

    /// The completing window: a miss is recorded; otherwise the last drains are waited, the page checked and put, and
    /// the seat stands at the image's positions. A seat that cannot stand is given back.
    fn finish_import(&mut self, seat: usize, pending: PendingImport) -> NvidiaResult<u64> {
        let landing = match pending.landing {
            Ok(landing) => landing,
            Err(miss) => {
                miss.note();
                return Ok(0);
            }
        };
        let (_, image_positions) = pending.windows.key;
        let positions = landing.positions;
        if self
            .finish_kv_import(StreamOf::Prefix, &landing.blocks)
            .is_err()
        {
            self.give_prefix_seat_back(seat);
            return Err(NvidiaRefusal::Driver {
                call: "engine-import-prefix",
                code: -1,
            });
        }
        // the drafter positions the header states are the section's own
        if let Some(card) = landing.layout.cards.first()
            && self.engine.context_bytes() > 0
            && usize::try_from(self.engine.snapshot_page_bytes())
                .ok()
                .and_then(|at| landing.page.get(at..))
                .and_then(section_rows)
                != Some(u64::from(card.ring))
        {
            self.give_prefix_seat_back(seat);
            missed("the image's drafter positions are not its section's");
            return Ok(0);
        }
        // the page starts the seat's drafter context, which takes a ring: its room first, the row's blocks written
        let written = self.make_ring_room([seat]).and_then(|()| {
            super::put_page(&mut self.engine, seat, &landing.page, positions)
                .map_err(super::engine_failed("engine-import-prefix"))
        });
        if let Err(refusal) = written {
            self.give_prefix_seat_back(seat);
            if refusal.is_shortage() {
                import_missed(&refusal);
                return Ok(0);
            }
            return Err(refusal);
        }
        self.seats.set_held(seat, positions);
        Ok(image_positions)
    }
}
