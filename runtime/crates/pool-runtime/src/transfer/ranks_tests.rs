// =============================================================================
// File: ranks_tests.rs
// Description: Host tests of the image of a prefix one engine keeps over N cards: one layout for one, two and four ranks, every byte of every rank moved once out and back through windows, another model's image refused, and a window's jobs begun on every rank or given up.
// Example: cargo test -p tenta-pool-runtime transfer::ranks_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::codec::{
    CodecError, CopyDirection, HostSpan, card_ranges, clip_pieces, device_window_part, span_copies,
};
use super::image::{ENGINE_GDP, ENGINE_MIXED, ImageLayout};
use super::ranks::*;
use crate::device::Resolve;
use crate::place::{ArenaId, DeviceAddr, HostRegionId, Loc};

const BLOCKS: ArenaId = ArenaId(0);
const HEADS: ArenaId = ArenaId(1);
const PAGES: ArenaId = ArenaId(7);
const BLOCK_POSITIONS: usize = 32;
/// The blocks of the prefix, two of them behind each other.
const HELD: [u32; 5] = [6, 2, 3, 9, 0];

/// A rank's memory: its blocks from byte zero, the head's part of them, then its pages.
struct Rank {
    shape: RankShape,
    memory: Vec<u8>,
}

/// The blocks a rank's pool has, and its pages.
const POOL: u32 = 12;
const SLOTS: u32 = 3;

impl Rank {
    fn new(shape: RankShape, seed: u8) -> Self {
        let bytes = u64::from(POOL) * u64::from(shape.block + shape.head) + 3 * shape.page;
        let memory = (0..bytes).map(|at| (at % 251) as u8 ^ seed).collect();
        Self { shape, memory }
    }

    fn empty(shape: RankShape) -> Self {
        let mut rank = Self::new(shape, 0);
        rank.memory.fill(0);
        rank
    }

    /// The first byte of an arena, and what one block or slot of it holds.
    fn arena(&self, arena: ArenaId) -> Option<(u64, u64, u32)> {
        let (block, head) = (u64::from(self.shape.block), u64::from(self.shape.head));
        match arena {
            BLOCKS => Some((0, block, POOL)),
            HEADS => Some((u64::from(POOL) * block, head, POOL)),
            PAGES => Some((u64::from(POOL) * (block + head), self.shape.page, SLOTS)),
            _ => None,
        }
    }

    fn places(slot: u32) -> RankPlaces {
        RankPlaces {
            blocks: BLOCKS,
            heads: HEADS,
            page: Loc::Record {
                arena: PAGES,
                slot,
                offset: 0,
            },
        }
    }

    /// What the prefix is on this rank, block by block and then its page.
    fn prefix(&self, blocks: &[u32], slot: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for arena in [BLOCKS, HEADS] {
            let (base, bytes, _) = self.arena(arena).unwrap();
            for block in blocks {
                let at = (base + u64::from(*block) * bytes) as usize;
                out.extend_from_slice(&self.memory[at..at + bytes as usize]);
            }
        }
        let (base, bytes, _) = self.arena(PAGES).unwrap();
        let at = (base + u64::from(slot) * bytes) as usize;
        out.extend_from_slice(&self.memory[at..at + bytes as usize]);
        out
    }
}

impl Resolve for Rank {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        match self.arena(arena) {
            Some((base, bytes, most)) if bytes > 0 && first + count <= most => vec![(
                DeviceAddr(base + u64::from(first) * bytes),
                u64::from(count) * bytes,
            )],
            _ => Vec::new(),
        }
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        let (arena, index, offset) = match place {
            Loc::Block {
                arena,
                block,
                offset,
            } => (arena, block, offset),
            Loc::Record {
                arena,
                slot,
                offset,
            } => (arena, slot, offset),
            Loc::Region { .. } => return None,
        };
        let (base, bytes, _) = self.arena(arena)?;
        Some(DeviceAddr(base + u64::from(index) * bytes + offset))
    }
}

/// The ranks of a model over `count` cards: every rank other bytes a block, the last one the head's part too.
fn shapes(count: usize) -> Vec<RankShape> {
    let rank = |rank: usize| RankShape {
        block: 64 + 16 * rank as u32,
        head: if rank + 1 == count { 24 } else { 0 },
        page: 40 + 8 * rank as u64,
    };
    (0..count).map(rank).collect()
}

fn layout(shapes: &[RankShape]) -> ImageLayout {
    ranks_layout(
        ENGINE_GDP,
        HELD.len() * BLOCK_POSITIONS,
        BLOCK_POSITIONS,
        shapes,
    )
    .unwrap()
}

/// Moves the window `[offset, offset + bytes)` of the image between `ranks` and `host`.
fn move_window(
    ranks: &mut [Rank],
    (blocks, slot): (&[u32], u32),
    host: &mut [u8],
    (offset, bytes): (usize, usize),
    direction: CopyDirection,
) {
    let shapes: Vec<RankShape> = ranks.iter().map(|rank| rank.shape).collect();
    let layout = layout(&shapes);
    let sizes: Vec<usize> = { layout.cards.iter() }
        .map(|card| card.bytes() as usize)
        .collect();
    // the window's host memory is two stretches of the region, cut at an odd byte
    let cut = bytes / 3 + 1;
    let span = |from: usize, bytes: usize| HostSpan {
        region: HostRegionId(1),
        offset: (offset + from) as u64,
        bytes,
    };
    let spans = [span(0, cut), span(cut, bytes - cut)];
    let parts: Vec<_> = card_ranges(layout.header_bytes(), &sizes)
        .into_iter()
        .map(|range| device_window_part(&spans, (offset, bytes), range))
        .collect();
    let runs = super::codec::block_runs(blocks);
    let prepare = |_, rank: &mut &mut Rank, spans: &[HostSpan], within: (usize, usize)| {
        let (pieces, part) = rank_pieces(&**rank, &rank.shape, &Rank::places(slot), &runs)?;
        assert!(within.1 <= part);
        let pieces = clip_pieces(&pieces, within)?;
        span_copies(&pieces, spans, direction, 1 << 20)
    };
    let (begun, refused) = begin_on_ranks(ranks.iter_mut(), &parts, prepare, |_, rank, copies| {
        for copy in copies {
            let (Loc::Region { offset, .. }, place) = (match direction {
                CopyDirection::Out => (copy.dst, copy.src),
                CopyDirection::In => (copy.src, copy.dst),
            }) else {
                panic!("a copy between two places of the card");
            };
            let own = rank.resolve(place).unwrap().0 as usize;
            let (own, far) = (own..own + copy.bytes as usize, offset as usize);
            let far = far..far + copy.bytes as usize;
            match direction {
                CopyDirection::Out => host[far].copy_from_slice(&rank.memory[own]),
                CopyDirection::In => rank.memory[own].copy_from_slice(&host[far]),
            }
        }
        Ok::<_, CodecError>(())
    });
    assert_eq!((begun, refused), (ranks.len(), None));
}

/// **A prefix goes out and comes back on one, two and four ranks alike**: the header names each rank's part, the image holds
/// every rank's blocks in the prefix's order, the head's part behind them and then the page, and whatever windows it goes
/// in, other blocks and another slot of the same model hold the same bytes afterwards.
///
/// **Mutations (run).** Lay the head's part in front of the cache's, or leave it out: the image's bytes differ.
#[test]
fn a_prefix_goes_out_and_comes_back_over_any_ranks() {
    for count in [1, 2, 4] {
        let shapes = shapes(count);
        let layout = layout(&shapes);
        assert_eq!(layout.cards.len(), count);
        let total = layout.image_bytes().unwrap() as usize;
        let mut from: Vec<Rank> = { shapes.iter().enumerate() }
            .map(|(rank, shape)| Rank::new(*shape, 17 * rank as u8))
            .collect();
        let mut expected = layout.header();
        for rank in &from {
            expected.extend(rank.prefix(&HELD, 1));
        }
        assert_eq!(expected.len(), total);
        for window in [total, 97, 256] {
            let windows = || {
                (0..total)
                    .step_by(window)
                    .map(|at| (at, window.min(total - at)))
            };
            let mut host = vec![0; total];
            host[..layout.header_bytes()].copy_from_slice(&layout.header());
            for part in windows() {
                move_window(&mut from, (&HELD, 1), &mut host, part, CopyDirection::Out);
            }
            assert!(host == expected, "{count} ranks, windows of {window}");
            assert_eq!(ImageLayout::parse(&host), Some(layout.clone()));
            let mut to: Vec<Rank> = shapes.iter().map(|shape| Rank::empty(*shape)).collect();
            let blocks = [1, 4, 5, 6, 11];
            for part in windows() {
                move_window(&mut to, (&blocks, 2), &mut host, part, CopyDirection::In);
            }
            for (from, to) in from.iter().zip(&to) {
                assert!(from.prefix(&HELD, 1) == to.prefix(&blocks, 2));
                let moved = to.memory.iter().filter(|byte| **byte != 0).count();
                assert!(
                    moved <= from.prefix(&HELD, 1).len(),
                    "a byte outside the seat"
                );
            }
        }
    }
}

/// **Another placement's image is refused by its header**: another rank count, another split of the blocks, another page,
/// other positions, or another engine's image.
#[test]
fn another_placements_image_is_no_image_of_this_one() {
    let own = layout(&shapes(2));
    let mut wider = shapes(2);
    wider[0].block += 16;
    let mut paged = shapes(2);
    paged[1].page += 8;
    for shapes in [shapes(1), shapes(4), wider, paged] {
        assert!(!layout(&shapes).admits(&own));
    }
    let of = |engine, positions| ranks_layout(engine, positions, BLOCK_POSITIONS, &shapes(2));
    assert!(!of(ENGINE_GDP, 128).unwrap().admits(&own));
    assert!(!of(ENGINE_MIXED, 160).unwrap().admits(&own));
    assert!(of(ENGINE_GDP, 160).unwrap().admits(&own));
    // positions no handle ends at, and a model of no rank
    assert_eq!(of(ENGINE_GDP, 0), None);
    assert_eq!(of(ENGINE_GDP, 100), None);
    assert_eq!(ranks_layout(ENGINE_GDP, 160, BLOCK_POSITIONS, &[]), None);
}

/// **Every rank prepares its job before the first one begins**: a rank that cannot leaves no rank with one, so nothing of the
/// window was written. One that refuses at its submit after all is behind the ranks the answer counts, those the window does
/// not reach among them, so that the caller gives up just theirs.
///
/// **Mutation (run).** Submit each rank's job behind its own prepare: rank 0 wrote before rank 2 refused.
#[test]
fn no_rank_begins_before_every_rank_is_ready() {
    let reached = |bytes| Some((Vec::<HostSpan>::new(), (0, bytes)));
    let parts = [reached(8), None, reached(9), reached(10)];
    for (unready, refuses, answer, begun) in [
        (Some(2), None, (0, Some("unready")), vec![]),
        (None, Some(2), (2, Some("full")), vec![(0, 8)]),
        (None, None, (4, None), vec![(0, 8), (2, 9), (3, 10)]),
    ] {
        let mut wrote = Vec::new();
        let said = begin_on_ranks(
            0..4,
            &parts,
            |index, rank: &mut usize, _, within| {
                assert_eq!(index, *rank);
                (unready != Some(index))
                    .then_some(within.1)
                    .ok_or("unready")
            },
            |index, rank, job| {
                assert_eq!(index, rank);
                if refuses == Some(index) {
                    return Err("full");
                }
                wrote.push((rank, job));
                Ok(())
            },
        );
        assert_eq!((said, wrote), (answer, begun));
    }
}

/// **A rank whose parts together pass what a number holds has no layout**, stated by a model or read from a header: each part
/// fits, their sum does not.
///
/// **Mutation (run).** Add a card's two parts unchecked in `image_bytes`: the sum overflows.
#[test]
fn a_rank_past_a_u64_has_no_layout() {
    let of = |page| {
        let rank = RankShape {
            block: 1,
            head: 0,
            page,
        };
        ranks_layout(ENGINE_GDP, 160, BLOCK_POSITIONS, &[rank])
    };
    assert_eq!(of(u64::MAX), None);
    let mut header = of(8).unwrap();
    header.cards[0].state_bytes = u64::MAX;
    assert_eq!(header.image_bytes(), None);
    assert_eq!(ImageLayout::parse_header(&header.header()), None);
}

/// A run past the pool, and a prefix of no blocks, are refused before anything moves.
#[test]
fn a_run_no_rank_holds_is_refused() {
    let rank = Rank::empty(shapes(1)[0]);
    let pieces = |runs: &[(u32, usize)]| rank_pieces(&rank, &rank.shape, &Rank::places(0), runs);
    assert_eq!(pieces(&[(POOL - 1, 2)]), Err(CodecError::Unresolved));
    assert_eq!(pieces(&[]), Err(CodecError::Empty));
    assert!(pieces(&[(POOL - 2, 2)]).is_ok());
}
