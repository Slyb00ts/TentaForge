// =============================================================================
// File: transfer_ranks.rs
// Description: The cards that one move of an image goes over: one card, or every rank of a tensor group whose cards share the
//              cache's positions. A move is one job a card under one ticket, and answers as one.
// Example: let mut cards = CardLenders::of(vec![lender])?; cards.enqueue(ticket, toward, jobs)?; cards.advance();
// =============================================================================

//! **Every rank of a NemoChonk Nano group has a piece of each block of the cache**, and its own heads' part of a seat's record. An
//! image is the pieces of all ranks: the cache's, [`BLOCKS_TOGETHER`] blocks of one rank behind those of another, then the page
//! that the ranks' records make together. A window crosses all of them, so each rank moves its own pieces both ways and all links
//! work at once.
//!
//! **A region is registered once.** The registration is every context's (`CU_MEMHOSTREGISTER_PORTABLE`), at one address, so the first
//! card holds it and the others learn where it lies. No header is written and no registration given back under a copy of any card.

use super::copy_queue::NvidiaRegions;
use super::pool_device::{NvidiaResolve, SNAPSHOT_PAGES};
use super::transfer::{CardLender, kv_pieces};
use crate::driver::HostRange;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use std::ops::Range;
use tenta_pool_runtime::transfer::{
    CopyDirection, HostSpan, ImagePiece, TransferCards, clip_pieces, part_spans, span_copies,
};
use tenta_pool_runtime::{
    CopyOp, DeviceAddr, DeviceErrors, HostRegionId, HostRegions, JobProgress, JobState, Loc,
    PoolRefusal, Resolve,
};

fn codec_refusal(_: tenta_pool_runtime::transfer::CodecError) -> NvidiaRefusal {
    NvidiaRefusal::InvalidCall("an image's pieces that do not match its spans")
}

/// **The pieces of a card part**: the key/value bytes of `blocks` over the engine's resolve
/// ([`crate::engine::transfer::kv_pieces`]), then each state range `(slot, bytes)` named in `SNAPSHOT_PAGES`.
fn part_pieces(
    resolve: &NvidiaResolve,
    layers: usize,
    kv: (u64, u64),
    blocks: &[u32],
    state: &[(u32, u64)],
) -> NvidiaResult<Vec<ImagePiece>> {
    let mut pieces = kv_pieces(resolve, layers, kv, blocks)
        .map_err(|_| NvidiaRefusal::InvalidCall("an image's pieces that do not match its spans"))?;
    let mut at = pieces.last().map_or(0, |piece| piece.image + piece.bytes);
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

/// The blocks of a tensor group whose pieces of one rank lie behind each other in an image. A window of a few MiB holds pieces of
/// every rank, and a run of blocks is still one copy of 655,360 bytes a rank.
const BLOCKS_TOGETHER: usize = 8;

/// **The pieces that rank `rank` of `ranks` has of a card part** ([`part_pieces`]), in the order of the image: its share of every
/// [`BLOCKS_TOGETHER`] blocks, and the one range of `state` that is its. One card has the whole part.
fn rank_pieces(
    resolve: &NvidiaResolve,
    (layers, kv): (usize, (u64, u64)),
    (blocks, state): (&[u32], &[(u32, u64)]),
    (rank, ranks): (usize, usize),
) -> NvidiaResult<Vec<ImagePiece>> {
    if ranks < 2 {
        return part_pieces(resolve, layers, kv, blocks, state);
    }
    let behind = |mut pieces: Vec<ImagePiece>, start: usize| {
        pieces.iter_mut().for_each(|piece| piece.image += start);
        pieces
    };
    let (mut all, mut at) = (Vec::new(), 0);
    for together in blocks.chunks(BLOCKS_TOGETHER) {
        let own = part_pieces(resolve, layers, kv, together, &[])?;
        let bytes = own.last().map_or(0, |piece| piece.image + piece.bytes);
        all.extend(behind(own, at + rank * bytes));
        at += ranks * bytes;
    }
    let (before, own) = state.split_at(rank.min(state.len()));
    let before: u64 = before.iter().map(|(_, bytes)| *bytes).sum();
    let before = usize::try_from(before).map_err(|_| NvidiaRefusal::TooLarge)?;
    let own = part_pieces(resolve, layers, kv, &[], &own[..own.len().min(1)])?;
    all.extend(behind(own, at + before));
    Ok(all)
}

/// The copies that a card makes of a window, and the ranges of its memory that they touch.
type RankJob = (Vec<CopyOp>, Vec<(DeviceAddr, DeviceAddr)>);

/// What the cards' jobs of one ticket are together: on their way while one is, else what the worst of them came to.
fn together(jobs: impl IntoIterator<Item = JobProgress>) -> Option<JobProgress> {
    let worse = |state: JobState| match state {
        JobState::Done => 0,
        JobState::Cancelled => 1,
        JobState::Failed => 2,
        JobState::Pending => 3,
    };
    jobs.into_iter().reduce(|one, other| JobProgress {
        state: if worse(other.state) > worse(one.state) {
            other.state
        } else {
            one.state
        },
        bytes_moved: one.bytes_moved.saturating_add(other.bytes_moved),
    })
}

/// The cards of an engine that move an image, in the order of its ranks, lent for one word.
pub(crate) struct CardLenders<'a>(Vec<CardLender<'a>>);

impl<'a> CardLenders<'a> {
    /// None for an engine that lends no card.
    pub(crate) fn of(cards: Vec<CardLender<'a>>) -> Option<Self> {
        (!cards.is_empty()).then_some(Self(cards))
    }

    /// Give every card its job of `ticket`. Where one refuses, the answer says beside the refusal whether cards before it have
    /// theirs, which the caller gives up.
    fn enqueue(
        &mut self,
        (ticket, toward): (u64, CopyDirection),
        jobs: Vec<RankJob>,
    ) -> Result<(), (bool, NvidiaRefusal)> {
        for (rank, (copies, touches)) in jobs.into_iter().enumerate() {
            let Some(card) = self.0.get_mut(rank) else {
                break;
            };
            if let Err(refusal) = card.enqueue(ticket, toward, copies, touches) {
                for card in &mut self.0[rank..] {
                    card.forget_pages(ticket);
                }
                return Err((rank > 0, refusal));
            }
        }
        Ok(())
    }

    /// Queue `ticket`'s job of an image's part going `toward` the cards or the host, on every card that has a share of it: the
    /// part's pieces (the blocks' key/value bytes, then the state ranges `state`) cut to the window `[from, to)` of the part, and
    /// laid into `spans`. `layers` and `kv` are the engine's cached layers and a block's bytes. Bytes of the part past its pieces
    /// (a drafter section) are no copy's. A refusal says beside it whether cards before the one that refused have their jobs,
    /// which the caller gives up.
    ///
    /// Several cards move their own pieces each ([`rank_pieces`]).
    pub(crate) fn enqueue_part(
        &mut self,
        (ticket, toward): (u64, CopyDirection),
        (layers, kv): (usize, (u64, u64)),
        (blocks, state): (&[u32], &[(u64, u64)]),
        (spans, (from, to)): (&[HostSpan], (usize, usize)),
    ) -> Result<(), (bool, NvidiaRefusal)> {
        let ranks = self.0.len();
        let build = |(rank, card): (usize, &mut CardLender<'_>)| {
            let slots = card.name_pages(ticket, state);
            let sizes = state.iter().map(|(_, bytes)| *bytes);
            let named: Vec<(u32, u64)> = slots.into_iter().zip(sizes).collect();
            let own = (rank, ranks);
            let pieces = rank_pieces(&card.resolve, (layers, kv), (blocks, &named), own)?;
            let clipped = clip_pieces(&pieces, (from, to)).map_err(codec_refusal)?;
            let (mut copies, mut touches) = (Vec::new(), Vec::new());
            for piece in &clipped {
                if let Loc::Block { .. } = piece.place
                    && let Some(first) = card.resolve.resolve(piece.place)
                {
                    touches.push((first, DeviceAddr(first.0 + piece.bytes as u64)));
                }
            }
            // what lies between the pieces is another card's
            let cut = card.copy_cut();
            for stretch in clipped.chunk_by(|one, next| one.image + one.bytes == next.image) {
                let start = stretch[0].image;
                let end = stretch
                    .last()
                    .map_or(start, |piece| piece.image + piece.bytes);
                let moved = |piece: &ImagePiece| ImagePiece {
                    image: piece.image - start,
                    ..*piece
                };
                let own: Vec<_> = stretch.iter().map(moved).collect();
                let spans = part_spans(spans, start, end);
                copies.extend(span_copies(&own, &spans, toward, cut).map_err(codec_refusal)?);
            }
            Ok::<_, NvidiaRefusal>((copies, touches))
        };
        match self.0.iter_mut().enumerate().map(build).collect() {
            Ok(jobs) => self.enqueue((ticket, toward), jobs),
            Err(refusal) => {
                self.forget_pages(ticket);
                Err((false, refusal))
            }
        }
    }

    /// Forget the pages that a ticket's jobs named, none of which was enqueued.
    fn forget_pages(&mut self, ticket: u64) {
        self.0.iter_mut().for_each(|card| card.forget_pages(ticket));
    }

    /// The registered regions, over every card.
    pub(crate) fn regions(&mut self) -> Option<RankRegions<'_>> {
        let mut cards = self.0.iter_mut().map(CardLender::regions);
        let first = cards.next()?;
        Some(RankRegions {
            first,
            others: cards.collect(),
        })
    }
}

impl TransferCards for CardLenders<'_> {
    fn advance(&mut self) {
        self.0.iter_mut().for_each(CardLender::advance);
    }

    /// A card whose job ended early stops the others, so that nothing more of the move is fed.
    fn progress(&mut self, ticket: u64) -> Option<JobProgress> {
        let jobs = || self.0.iter().filter_map(|card| card.transfer.job(ticket));
        let stopped = jobs().any(|job| matches!(job.state, JobState::Failed | JobState::Cancelled));
        let answer = together(jobs())?;
        if stopped && answer.state == JobState::Pending {
            self.cancel(ticket);
        }
        Some(answer)
    }

    fn cancel(&mut self, ticket: u64) {
        for card in &mut self.0 {
            card.transfer.cancel(ticket);
        }
    }

    /// No card forgets its job before every card's has ended, or what an earlier one came to would be lost.
    fn retire(&mut self, ticket: u64) -> Option<JobProgress> {
        self.advance();
        let answer = self.progress(ticket)?;
        if answer.state == JobState::Pending {
            return Some(answer);
        }
        together(self.0.iter_mut().filter_map(|card| card.retire(ticket)))
    }

    fn abandon(&mut self, ticket: u64) {
        self.0.iter_mut().for_each(|card| card.abandon(ticket));
    }

    fn uncertain(&mut self) -> bool {
        self.0.iter().any(|card| card.transfer.uncertain())
    }
}

/// **The regions of a model over its cards**: held by the first, known to the others.
pub(crate) struct RankRegions<'a> {
    first: &'a mut NvidiaRegions,
    others: Vec<&'a mut NvidiaRegions>,
}

impl RankRegions<'_> {
    /// An ordinary `BUSY` while a copy of a card behind the first names `range` of the region, or any of it.
    fn admit(
        &mut self,
        region: HostRegionId,
        range: Option<&Range<u64>>,
    ) -> Result<(), NvidiaRefusal> {
        let named = |card: &mut &mut NvidiaRegions| card.named_in_flight(region, range);
        if self.others.iter_mut().any(named) {
            return Err(NvidiaRefusal::pool_short(
                "a copy in flight on another card names the region".to_owned(),
            ));
        }
        Ok(())
    }
}

impl DeviceErrors for RankRegions<'_> {
    type Error = NvidiaRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        NvidiaRegions::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        NvidiaRegions::is_ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        NvidiaRegions::torn(error)
    }
}

impl HostRegions for RankRegions<'_> {
    type Grant = HostRange;

    fn registrable(&self) -> Option<u64> {
        self.first.registrable()
    }

    fn register(&mut self, grant: HostRange) -> Result<HostRegionId, NvidiaRefusal> {
        let region = self.first.register(grant)?;
        for card in &mut self.others {
            card.learn(region, self.first.extent(region));
        }
        Ok(region)
    }

    fn device_addr(&self, card: usize, region: HostRegionId, offset: u64) -> Option<DeviceAddr> {
        match card.checked_sub(1) {
            None => self.first.device_addr(0, region, offset),
            Some(other) => self.others.get(other)?.device_addr(0, region, offset),
        }
    }

    fn host_slice(
        &mut self,
        region: HostRegionId,
        range: Range<u64>,
    ) -> Result<&mut [u8], NvidiaRefusal> {
        self.admit(region, Some(&range))?;
        self.first.host_slice(region, range)
    }

    fn unregister(&mut self, region: HostRegionId) -> Result<(), NvidiaRefusal> {
        self.admit(region, None)?;
        self.first.unregister(region)?;
        for card in &mut self.others {
            card.learn(region, None);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ranks' pieces cover an image once, whatever the blocks, and two ranks never the same byte.
    #[test]
    fn the_ranks_pieces_are_the_image_once() {
        const PIECE: u64 = 4096;
        let resolve = NvidiaResolve {
            pools: vec![1 << 20],
            block_bytes: PIECE,
            arena_block_bytes: Vec::new(),
            resident: 1024,
            store: None,
            pages: Vec::new(),
            mapped: 1024,
            disk: None,
        };
        for (blocks, ranks) in [(0, 2), (1, 2), (8, 4), (13, 4), (40, 2), (33, 1)] {
            // runs of three blocks, and a gap behind each
            let blocks: Vec<u32> = (0..blocks).map(|index| index / 3 * 5 + index % 3).collect();
            let state: Vec<_> = (0..ranks as u32).map(|slot| (slot, 1000)).collect();
            let mut covered: Vec<(usize, usize)> = Vec::new();
            for rank in 0..ranks {
                let parts = (&blocks[..], &state[..]);
                let own = rank_pieces(&resolve, (0, (PIECE, 0)), parts, (rank, ranks)).unwrap();
                assert!(own.is_sorted_by_key(|piece| piece.image));
                let bytes: usize = own.iter().map(|piece| piece.bytes).sum();
                let records = if ranks == 1 { state.len() } else { 1 };
                assert_eq!(bytes, blocks.len() * PIECE as usize + records * 1000);
                covered.extend(
                    own.iter()
                        .map(|piece| (piece.image, piece.image + piece.bytes)),
                );
            }
            covered.sort_unstable();
            assert_eq!(covered[0].0, 0);
            assert!(covered.windows(2).all(|pair| pair[0].1 == pair[1].0));
        }
    }

    #[test]
    fn the_jobs_of_a_ticket_are_as_the_worst_of_them() {
        use JobState::{Cancelled, Done, Failed, Pending};
        let of = |states: &[JobState]| {
            together(states.iter().map(|&state| JobProgress {
                state,
                bytes_moved: 3,
            }))
        };
        assert_eq!(of(&[]), None);
        for (states, state) in [
            (vec![Done, Done], Done),
            (vec![Done, Pending, Failed], Pending),
            (vec![Cancelled, Done], Cancelled),
            (vec![Cancelled, Failed, Done], Failed),
        ] {
            let bytes_moved = 3 * states.len() as u64;
            assert_eq!(of(&states), Some(JobProgress { state, bytes_moved }));
        }
    }
}
