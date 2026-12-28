// =============================================================================
// File: ranks.rs
// Description: The transfer image of a prefix that one engine keeps over N cards: a rank's part is its bytes of the blocks every rank numbers alike, then its page of the recurrent state (ADR-0069 amendment of 2026-12-28).
// Example: let layout = ranks_layout(ENGINE_GDP, positions, 32, &shapes)?; let (pieces, bytes) = rank_pieces(&resolve, &shapes[rank], &places, &runs)?;
// =============================================================================

//! **An engine over N cards that is no tensor group and no span** (NemoChonk Nano: its cards keep other layers' keys and
//! values, other key heads and other index rows) holds a prefix as one list of blocks, numbered alike on every rank, and a
//! page of the recurrent state a rank. This module says how those parts are named as one image and laid out, once, for one
//! card, two and four; a backend states each rank's bytes and where they lie, and copies.
//!
//! **The image** is an [`ImageLayout`] of one card a rank, in rank order: the cache's bytes of the blocks in the prefix's
//! order, the prediction head's bytes of the same blocks where the rank keeps the head's part (the last rank, or none), then
//! the rank's state page. A header of another rank count, other block bytes or another page is another model's image or
//! another placement's, and [`ImageLayout::admits`] refuses it with nothing moved.
//!
//! **A job begins on every rank the window reaches, or stays on none**: [`begin_on_ranks`] has every rank prepare its own
//! before the first is submitted and answers how many began, and the engine's words give those up ([`super::abandon_and_hold`]). The ranks' progress is one move's ([`super::fold_state`]): each
//! rank is a [`super::TransferCards`] of the model.

use crate::device::Resolve;
use crate::place::{ArenaId, Loc};
use crate::transfer::codec::{CodecError, HostSpan, ImagePiece, arena_pieces, kv_image_bytes};
use crate::transfer::image::{CardLayout, ImageLayout};
use crate::transfer::words::CardPart;

/// **What a rank keeps of a prefix**, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankShape {
    /// One block of the cache.
    pub block: u32,
    /// The prediction head's part of a block, zero on a rank that keeps none.
    pub head: u32,
    /// The page of the recurrent state.
    pub page: u64,
}

/// **Where a rank keeps it**: the arenas of the cache's blocks and of the head's part of them, and the page's first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankPlaces {
    pub blocks: ArenaId,
    pub heads: ArenaId,
    pub page: Loc,
}

/// **The layout of the image of `positions` positions over `ranks`**, in their order, or `None` for positions that are not
/// whole blocks of `block_positions`, no ranks, or an image past what a header states.
#[must_use]
pub fn ranks_layout(
    engine: u32,
    positions: usize,
    block_positions: usize,
    ranks: &[RankShape],
) -> Option<ImageLayout> {
    if positions == 0 || block_positions == 0 || !positions.is_multiple_of(block_positions) {
        return None;
    }
    let blocks = positions / block_positions;
    let cards = ranks.iter().map(|rank| {
        let kv = kv_image_bytes(1, blocks, (rank.block as usize, rank.head as usize)).ok()?;
        Some(CardLayout {
            kv_bytes: kv as u64,
            state_bytes: rank.page,
            key_block: rank.block,
            value_block: rank.head,
            layers: 1,
            ring: 0,
        })
    });
    let layout = ImageLayout {
        engine,
        positions: positions as u64,
        cards: cards.collect::<Option<Vec<_>>>()?,
        lanes: Vec::new(),
    };
    // (a header of more ranks than one names, or of none, is one nobody could read back)
    ImageLayout::parse_header(&layout.header()).filter(|read| *read == layout)
}

/// **The pieces of a rank's part of an image** of the blocks `runs` name, in the image's order, and the part's bytes.
///
/// # Errors
///
/// A prefix of no blocks, a run the rank does not hold, or a part past a `usize`.
pub fn rank_pieces<R: Resolve + ?Sized>(
    resolve: &R,
    shape: &RankShape,
    places: &RankPlaces,
    runs: &[(u32, usize)],
) -> Result<(Vec<ImagePiece>, usize), CodecError> {
    if runs.is_empty() || shape.block == 0 {
        return Err(CodecError::Empty);
    }
    let mut pieces = Vec::with_capacity(2 * runs.len() + 1);
    let mut at = 0;
    for (arena, bytes) in [(places.blocks, shape.block), (places.heads, shape.head)] {
        if bytes > 0 {
            at = arena_pieces(resolve, arena, runs, bytes as usize, at, &mut pieces)?;
        }
    }
    let page = usize::try_from(shape.page).map_err(|_| CodecError::ImageTooLarge)?;
    if page > 0 {
        pieces.push(ImagePiece {
            image: at,
            place: places.page,
            bytes: page,
        });
        at = at.checked_add(page).ok_or(CodecError::ImageTooLarge)?;
    }
    Ok((pieces, at))
}

/// **Begins a window's job on every rank it reaches, or on none**: `prepare` is handed a rank, its host spans and the range
/// of its own part they cover, and answers the job with everything checked that can refuse it; only once every rank has one
/// does `submit` begin them, so no byte of a refused window is written. The answer is how many ranks are settled, one the
/// window does not reach among them, and the refusal of the rank behind those. A rank that refuses at its submit after all
/// has jobs before it, which the caller gives up.
pub fn begin_on_ranks<R, J, E>(
    ranks: impl IntoIterator<Item = R>,
    parts: &[CardPart],
    mut prepare: impl FnMut(usize, &mut R, &[HostSpan], (usize, usize)) -> Result<J, E>,
    mut submit: impl FnMut(usize, R, J) -> Result<(), E>,
) -> (usize, Option<E>) {
    let mut ready = Vec::with_capacity(parts.len());
    for (index, (mut rank, part)) in ranks.into_iter().zip(parts).enumerate() {
        let job = part.as_ref();
        let job = job.map(|(spans, within)| prepare(index, &mut rank, spans, *within));
        match job.transpose() {
            Ok(job) => ready.push((rank, job)),
            Err(refusal) => return (0, Some(refusal)),
        }
    }
    let ranks = ready.len();
    for (index, (rank, job)) in ready.into_iter().enumerate() {
        if let Some(job) = job
            && let Err(refusal) = submit(index, rank, job)
        {
            return (index, Some(refusal));
        }
    }
    (ranks, None)
}
