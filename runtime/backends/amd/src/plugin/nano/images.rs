// =============================================================================
// File: nano/images.rs
// Description: The prefixes of a resident NemoChonk engine that go to host memory and come back: each card's copy engine moves its own part between the cache and the host's regions (ABI 54 group 44).
// Example: let (begun, refusal) = pair.export_image(ticket, (&held.blocks, handle), &parts);
// =============================================================================

//! The engine is one over its cards, however many, so each of them is a rank of one image here
//! ([`tenta_pool_runtime::transfer::ranks`]): its blocks, the prediction head's part of them on the card that keeps it, and
//! its record. The book of moves, the windows and the order of the words are the shared crate's. A handle's blocks are full
//! and its page is written once, so nothing is waited for when a prefix leaves but a page that is still on its way. A prefix
//! comes back to an empty seat, in blocks and a record of its own, beside the steps of the others.

use super::NanoResidentPair;
use crate::kernels::nemochonk::{BLOCK_POSITIONS, BlockHomes, Shortage};
use crate::kernels::schedule::{AmdResolve, RecordArena, SNAPSHOT_PAGES, STATE_RECORDS};
use crate::kernels::transfer::{
    CardTransfer, CopyDirection, HostSpan, JobProgress, block_runs, clip_pieces, piece_ranges,
    span_copies,
};
use crate::plugin::error::AmdPluginResult;
use crate::submit::NativeContext;
use std::io;
use tenta_pool_runtime::transfer::{
    CardPart, ENGINE_GDP, ImageLayout, RankPlaces, RankShape, TransferCards, begin_on_ranks,
    rank_pieces, ranks_layout,
};
use tenta_pool_runtime::{ArenaId, CopyOp, DeviceAddr, Loc};

/// The cache's blocks of a card, and the prediction head's part of them.
const BLOCKS: ArenaId = ArenaId(0);
const HEADS: ArenaId = ArenaId(1);

/// A card's copies of a window, and the ranges of its memory they touch.
type Copies = (Vec<CopyOp>, Vec<(DeviceAddr, DeviceAddr)>);

/// A card's copy engine, and where the places its jobs name lie.
#[derive(Debug)]
pub(crate) struct ImageRank {
    context: NativeContext,
    transfer: CardTransfer,
    /// As the last job found it. Blocks and records never move, and a page stays while a job reads it.
    resolve: AmdResolve,
}

impl ImageRank {
    fn on(context: &NativeContext) -> Self {
        Self {
            context: context.clone(),
            transfer: CardTransfer::default(),
            resolve: AmdResolve::default(),
        }
    }

    /// The copies of the range `within` of this card's part between its places and `spans`, and the queue that runs them. No
    /// copy begins.
    fn prepare(
        &mut self,
        way: CopyDirection,
        (shape, page): (&RankShape, Loc),
        runs: &[(u32, usize)],
        (spans, within): (&[HostSpan], (usize, usize)),
    ) -> io::Result<Copies> {
        let places = RankPlaces {
            blocks: BLOCKS,
            heads: HEADS,
            page,
        };
        let (whole, _) = rank_pieces(&self.resolve, shape, &places, runs)?;
        let pieces = clip_pieces(&whole, within)?;
        let copies = span_copies(&pieces, spans, way, &self.resolve, self.transfer.regions())?;
        let touches = piece_ranges(&self.resolve, &pieces)?;
        self.transfer.prepare_queue(&self.context)?;
        Ok((copies, touches))
    }

    /// Begins what [`Self::prepare`] answered.
    fn submit(
        &mut self,
        (ticket, way): (u64, CopyDirection),
        (copies, touches): Copies,
    ) -> io::Result<()> {
        self.transfer
            .enqueue_job(&self.context, ticket, way, copies, touches, &self.resolve)
    }
}

impl TransferCards for ImageRank {
    fn advance(&mut self) {
        self.transfer.advance(&self.resolve);
    }

    fn progress(&mut self, ticket: u64) -> Option<JobProgress> {
        self.transfer.job(ticket)
    }

    fn cancel(&mut self, ticket: u64) {
        self.transfer.cancel_job(ticket);
    }

    fn retire(&mut self, ticket: u64) -> Option<JobProgress> {
        self.transfer.retire_job(ticket, &self.resolve)
    }

    fn abandon(&mut self, ticket: u64) {
        self.transfer.abandon_job(ticket, &self.resolve);
    }

    fn uncertain(&mut self) -> bool {
        self.transfer.uncertain()
    }
}

/// The copy engines of an engine's cards, in the order of their ranks.
#[derive(Debug)]
pub(super) struct ImageRanks(Vec<ImageRank>);

impl ImageRanks {
    pub(super) fn on(cards: &[NativeContext]) -> Self {
        Self(cards.iter().map(ImageRank::on).collect())
    }
}

/// What a card keeps of a prefix.
fn shape_of(home: &BlockHomes) -> Option<RankShape> {
    Some(RankShape {
        block: u32::try_from(home.blocks.1).ok()?,
        head: u32::try_from(home.head.map_or(0, |(_, bytes)| bytes)).ok()?,
        page: home.record as u64,
    })
}

fn shapes_of(homes: &[BlockHomes]) -> io::Result<Vec<RankShape>> {
    let shapes = homes.iter().map(shape_of).collect::<Option<_>>();
    shapes.ok_or_else(|| io::Error::other("a block of the cache that no image names"))
}

/// Where a card's blocks and records lie now, and `pages` of the handles.
fn resolve_of(home: &BlockHomes, pages: std::collections::BTreeMap<u32, (u64, u64)>) -> AmdResolve {
    let (heads, head_bytes) = home.head.unwrap_or_default();
    let resolve = AmdResolve::new(
        &[home.blocks.0, heads],
        &[home.blocks.1 as u64, head_bytes as u64],
    )
    .with_records(SNAPSHOT_PAGES, RecordArena::Pages(pages));
    match home.records {
        Some((base, second)) => resolve.with_records(
            STATE_RECORDS,
            RecordArena::Strided {
                base,
                stride: second - base,
                slots: u64::from(u32::MAX),
            },
        ),
        None => resolve,
    }
}

impl NanoResidentPair {
    /// The layout of the image of a prefix of `positions` positions, none where no handle ends there.
    pub(crate) fn image_layout(&self, positions: usize) -> Option<ImageLayout> {
        let shapes = shapes_of(&self.target.block_homes()).ok()?;
        ranks_layout(ENGINE_GDP, positions, BLOCK_POSITIONS, &shapes)
    }

    /// Each card's copy engine, in the order of the ranks.
    pub(crate) fn image_ranks(&mut self) -> impl Iterator<Item = &mut ImageRank> {
        self.images.0.iter_mut()
    }

    /// The transfers of the same cards, for the regions they map.
    pub(crate) fn image_transfers(&mut self) -> impl Iterator<Item = &mut CardTransfer> {
        self.images.0.iter_mut().map(|rank| &mut rank.transfer)
    }

    /// The cards, in the order of the ranks.
    pub(crate) fn image_contexts(&self) -> impl Iterator<Item = NativeContext> + '_ {
        self.held.cards.iter().cloned()
    }

    /// Reads anew where everything lies. The answer is what each card keeps of a prefix.
    fn image_places(&mut self) -> io::Result<Vec<RankShape>> {
        let homes = self.target.block_homes();
        let cards = self.images.0.iter_mut().zip(&homes).zip(&self.pages.0);
        for ((rank, home), pages) in cards {
            rank.resolve = resolve_of(home, pages.pages());
        }
        shapes_of(&homes)
    }

    /// Begins to copy a handle's blocks and page to the host, `parts` a card. The answer is how many cards are settled and the
    /// refusal of the one behind them.
    pub(crate) fn export_image(
        &mut self,
        ticket: u64,
        (blocks, handle): (&[u32], u64),
        parts: &[CardPart],
    ) -> (usize, Option<io::Error>) {
        // The page may be on its way from the card that kept it.
        let ready = self.target.land().and_then(|()| self.image_places());
        let shapes = match ready {
            Ok(shapes) => shapes,
            Err(refusal) => return (0, Some(refusal)),
        };
        let runs = block_runs(blocks);
        let slots = self.pages.0.iter().map(|pages| pages.slot_of(handle));
        let cards = self.images.0.iter_mut().zip(&shapes).zip(slots);
        begin_on_ranks(
            cards,
            parts,
            |_, ((rank, shape), slot), spans, within| {
                let slot = slot.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, "a snapshot nobody holds")
                })?;
                let page = Loc::Record {
                    arena: SNAPSHOT_PAGES,
                    slot,
                    offset: 0,
                };
                rank.prepare(CopyDirection::Out, (shape, page), &runs, (spans, within))
            },
            |_, ((rank, _), _), copies| rank.submit((ticket, CopyDirection::Out), copies),
        )
    }

    /// Has an empty seat hold the room of `positions` positions for an image, or answers the bytes of the cache that are
    /// missing, with nothing taken.
    ///
    /// # Errors
    ///
    /// A seat that holds positions, or a card's refusal.
    pub(crate) fn await_image(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> AmdPluginResult<Option<u64>> {
        let short = self.target.awaits_image(seat, positions);
        let short = short.map_err(|error| self.refusal(&error))?;
        let homes = self.target.block_homes();
        let block = homes
            .iter()
            .map(|home| (home.blocks.1 + home.head.map_or(0, |(_, bytes)| bytes)) as u64);
        let block = block.sum::<u64>();
        Ok(short.map(|Shortage { wanted, free }| (wanted.saturating_sub(free)) as u64 * block))
    }

    /// Begins to copy a window of an image to the blocks and the record of a seat, as [`Self::export_image`] does from them.
    pub(crate) fn import_image(
        &mut self,
        ticket: u64,
        seat: usize,
        parts: &[CardPart],
    ) -> (usize, Option<io::Error>) {
        let shapes = match self.image_places() {
            Ok(shapes) => shapes,
            Err(refusal) => return (0, Some(refusal)),
        };
        let (runs, slot) = match self.target.seat_places(seat) {
            Ok((blocks, slot)) => (block_runs(blocks), slot),
            Err(refusal) => return (0, Some(refusal)),
        };
        let page = Loc::Record {
            arena: STATE_RECORDS,
            slot,
            offset: 0,
        };
        let cards = self.images.0.iter_mut().zip(&shapes);
        begin_on_ranks(
            cards,
            parts,
            |_, (rank, shape), spans, within| {
                rank.prepare(CopyDirection::In, (shape, page), &runs, (spans, within))
            },
            |_, (rank, _), copies| rank.submit((ticket, CopyDirection::In), copies),
        )
    }

    /// Every window of an image has landed: the seat stands at `positions`, as one that a handle began. The prediction head
    /// has its rows of them, and stores the next one beside zeros.
    pub(crate) fn image_landed(&mut self, seat: usize, positions: usize) -> bool {
        let stands = self.target.image_landed(seat, positions).is_ok();
        if stands {
            self.drafting.begin(seat);
        }
        stands
    }
}
