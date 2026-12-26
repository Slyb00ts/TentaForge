// =============================================================================
// File: codec.rs
// Description: A transfer image's key/value layout over a device's Resolve (every attention layer's keys of a list of blocks, then their values), its clip to a window, the span cut of its pieces into copies with the host's spans, and a card's part of those spans (ADR-0069 step 3, slice 3a-1, moved from AMD's kernels/transfer.rs and plugin/transfer_async.rs).
// Example: let copies = span_copies(&clip_pieces(&pieces, within), &spans, CopyDirection::Out, copy_cut(1 << 30, None))?;
// =============================================================================

//! **One layout, both engines, both directions.** A transfer image's key/value part is, for each
//! attention layer in order, the key bytes of the prefix's blocks in block order and then their value
//! bytes. The block a byte comes from is the handle's (an export) or the seat's freshly mapped one (an
//! import); the image offset depends only on the block's place in the list, so an image exported from
//! one list of physical blocks imports into any other list of the same length. [`image_pieces`]
//! answers that layout as pieces: a range of the image and the place on the card it is the bytes of
//! (a block of an arena, or a record), in image order, covering the part without a gap. Where a run
//! of blocks lies is the device's ([`Resolve::pieces`]): AMD answers one piece a run, card or store
//! alike; a device that cuts a run (NVIDIA's store at a chunk edge) answers several, and the image is
//! the same. **A piece names a place, never an address**: the device resolves it when its copies
//! are submitted ([`Resolve::resolve`]), and where a job's copies touch the card is read through the
//! same resolve ([`piece_ranges`]).

use crate::device::Resolve;
use crate::place::{ArenaId, CopyOp, DeviceAddr, HostRegionId, Loc};
use std::fmt;
use std::io;

/// Which way a transfer moves bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyDirection {
    /// Cache to host: an export.
    Out,
    /// Host to cache: an import.
    In,
}

/// **Why the codec refused**, each text the one AMD's codec answered when it was AMD's own (its
/// [`io::Error`] keeps the kind too, [`From`] below).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// An image of no blocks, no layers or empty blocks.
    Empty,
    /// An image larger than a `usize` holds.
    ImageTooLarge,
    /// Host spans longer than a `usize` holds.
    SpansTooLong,
    /// Pieces out of order, past the spans, or (an export) leaving a gap.
    PiecesOutOfPlace,
    /// A piece past the spans.
    PiecePastSpans,
    /// A run of blocks the device does not resolve to its bytes (an arena it does not hold, a run
    /// past it, or pieces that are not the run's bytes).
    Unresolved,
    /// A span cut of no byte: no copy could be made.
    NoCut,
}

impl CodecError {
    /// Whether the refusal is the caller's input (AMD's `InvalidInput`), else a limit (`Other`).
    #[must_use]
    pub const fn is_invalid_input(self) -> bool {
        matches!(
            self,
            Self::Empty | Self::PiecesOutOfPlace | Self::Unresolved | Self::NoCut
        )
    }
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "a transfer of no blocks, no layers or empty blocks",
            Self::ImageTooLarge => "a transfer image larger than a size holds",
            Self::SpansTooLong => "host spans longer than a size holds",
            Self::PiecesOutOfPlace => {
                "a transfer's pieces are out of order, past its host spans, or (an export) leave a gap"
            }
            Self::PiecePastSpans => "a piece past its host spans",
            Self::Unresolved => "a run of blocks the device does not resolve to its bytes",
            Self::NoCut => "a span cut of no byte",
        })
    }
}

impl std::error::Error for CodecError {}

/// **AMD's error for a codec refusal**: the text and kind its codec answered.
impl From<CodecError> for io::Error {
    fn from(error: CodecError) -> Self {
        let kind = if error.is_invalid_input() {
            io::ErrorKind::InvalidInput
        } else {
            io::ErrorKind::Other
        };
        Self::new(kind, error.to_string())
    }
}

/// **Consecutive physical blocks, coalesced into runs** `(first, count)`, in the list's order.
#[must_use]
pub fn block_runs(blocks: &[u32]) -> Vec<(u32, usize)> {
    let mut runs: Vec<(u32, usize)> = Vec::new();
    for block in blocks {
        match runs.last_mut() {
            Some((first, count)) if u64::from(*first) + *count as u64 == u64::from(*block) => {
                *count += 1;
            }
            _ => runs.push((*block, 1)),
        }
    }
    runs
}

/// **The bytes the key/value part of an image of `blocks` blocks holds**: every layer's key and
/// value bytes of that many blocks.
///
/// # Errors
/// [`CodecError::ImageTooLarge`] past a `usize`.
pub fn kv_image_bytes(
    layers: usize,
    blocks: usize,
    (key_block, value_block): (usize, usize),
) -> Result<usize, CodecError> {
    key_block
        .checked_add(value_block)
        .and_then(|per_block| per_block.checked_mul(blocks))
        .and_then(|per_layer| per_layer.checked_mul(layers))
        .ok_or(CodecError::ImageTooLarge)
}

/// **A range of a card's image part and the card bytes it is**: `bytes` bytes at `image` in the
/// part are the bytes from `place` on (a [`Loc::Block`] of a key or value arena, or a
/// [`Loc::Record`]), which lie together on the device; the device resolves `place` when a copy of
/// the piece is submitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePiece {
    pub image: usize,
    pub place: Loc,
    pub bytes: usize,
}

/// **The pieces of the key/value part of an image of a list of blocks**, in image order, and the
/// bytes they cover: for each layer's `(key arena, value arena)` of `layers`, every run's key
/// bytes, then every run's value bytes, layer `l`'s keys of the list's block `i` at
/// `l * (key + value) * blocks + i * key`, its values past the layer's every key. Each run is
/// where `resolve` says its blocks lie ([`Resolve::pieces`], one piece or several in block order),
/// so the pieces cover `[0, bytes)` without a gap or an overlap; a piece names the block it starts
/// in and the offset in it ([`Loc::Block`]).
///
/// # Errors
/// [`CodecError::Empty`] for no blocks, no layers or empty blocks; [`CodecError::ImageTooLarge`];
/// [`CodecError::Unresolved`] for a run whose pieces are not its bytes.
pub fn image_pieces<R: Resolve + ?Sized>(
    resolve: &R,
    layers: &[(ArenaId, ArenaId)],
    runs: &[(u32, usize)],
    (key_block, value_block): (usize, usize),
) -> Result<(Vec<ImagePiece>, usize), CodecError> {
    let blocks: usize = runs.iter().map(|(_, count)| *count).sum();
    if layers.is_empty() || blocks == 0 || key_block == 0 || value_block == 0 {
        return Err(CodecError::Empty);
    }
    let bytes = kv_image_bytes(layers.len(), blocks, (key_block, value_block))?;
    let layer_bytes = (key_block + value_block) * blocks;
    let mut pieces = Vec::with_capacity(layers.len() * 2 * runs.len());
    for (layer, (keys, values)) in layers.iter().enumerate() {
        let streams = [
            (*keys, key_block, 0),
            (*values, value_block, key_block * blocks),
        ];
        for (arena, block_bytes, stream) in streams {
            let at = layer * layer_bytes + stream;
            arena_pieces(resolve, arena, runs, block_bytes, at, &mut pieces)?;
        }
    }
    Ok((pieces, bytes))
}

/// **The pieces of one arena's blocks of `runs`**, `block_bytes` each, laid from `at` on in image order behind `pieces`;
/// answers the byte behind the last.
///
/// # Errors
/// [`CodecError::Unresolved`] for a run whose pieces are not its bytes, [`CodecError::ImageTooLarge`].
pub fn arena_pieces<R: Resolve + ?Sized>(
    resolve: &R,
    arena: ArenaId,
    runs: &[(u32, usize)],
    block_bytes: usize,
    at: usize,
    pieces: &mut Vec<ImagePiece>,
) -> Result<usize, CodecError> {
    let mut image = at;
    for (first, count) in runs {
        let run_bytes = count
            .checked_mul(block_bytes)
            .ok_or(CodecError::ImageTooLarge)?;
        let run = u32::try_from(*count).map_err(|_| CodecError::Unresolved)?;
        let mut resolved = 0_usize;
        for (_, length) in resolve.pieces(arena, *first, run) {
            let length = usize::try_from(length).map_err(|_| CodecError::Unresolved)?;
            if length == 0 {
                return Err(CodecError::Unresolved);
            }
            // the block this piece starts in, and its offset there
            let block = u32::try_from(resolved / block_bytes)
                .ok()
                .and_then(|past| first.checked_add(past))
                .ok_or(CodecError::Unresolved)?;
            pieces.push(ImagePiece {
                image,
                place: Loc::Block {
                    arena,
                    block,
                    offset: (resolved % block_bytes) as u64,
                },
                bytes: length,
            });
            image += length;
            resolved += length;
        }
        if resolved != run_bytes {
            return Err(CodecError::Unresolved);
        }
    }
    Ok(image)
}

/// **Whether `pieces` lie in `[0, bytes)` in image order without an overlap**, each holding a byte.
/// A gap is a byte of the part no piece moves (a state page's padding past its window).
#[must_use]
pub fn pieces_ordered(pieces: &[ImagePiece], bytes: usize) -> bool {
    let mut at = 0;
    for piece in pieces {
        if piece.image < at || piece.bytes == 0 {
            return false;
        }
        at = match piece.image.checked_add(piece.bytes) {
            Some(end) => end,
            None => return false,
        };
    }
    at <= bytes
}

/// **Whether `pieces` cover `[0, bytes)` in order, without a gap or an overlap**: what an export's
/// pieces must do, so every byte of the host's segments is the image's (none is left holding the
/// region's old bytes).
#[must_use]
pub fn pieces_cover(pieces: &[ImagePiece], bytes: usize) -> bool {
    let mut at = 0;
    for piece in pieces {
        if piece.image != at || piece.bytes == 0 {
            return false;
        }
        at += piece.bytes;
    }
    at == bytes
}

/// **The device ranges `pieces` read or write**, `(start, end)`, each piece's place resolved where
/// the device holds it now, adjacent ones merged: what a job's copies touch, against which a move of
/// blocks is ordered ([`crate::Jobs::order_before`]).
///
/// # Errors
/// [`CodecError::Unresolved`] for a piece whose place the device does not resolve.
pub fn piece_ranges<R: Resolve + ?Sized>(
    resolve: &R,
    pieces: &[ImagePiece],
) -> Result<Vec<(DeviceAddr, DeviceAddr)>, CodecError> {
    let mut ranges: Vec<(DeviceAddr, DeviceAddr)> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let start = resolve.resolve(piece.place).ok_or(CodecError::Unresolved)?;
        let end = DeviceAddr(start.0 + piece.bytes as u64);
        match ranges.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => ranges.push((start, end)),
        }
    }
    Ok(ranges)
}

/// **`pieces` cut to the part's range `[from, to)` and laid from its first byte** (an export window
/// of a card's part, ABI 55): every byte of the range a piece covers, at the place of its byte in
/// its piece ([`Loc::past`]), its image offset counted from `from`.
///
/// # Errors
/// [`CodecError::Unresolved`] for a piece whose place names no place to count from.
pub fn clip_pieces(
    pieces: &[ImagePiece],
    (from, to): (usize, usize),
) -> Result<Vec<ImagePiece>, CodecError> {
    let mut clipped = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let start = piece.image.max(from);
        let end = (piece.image + piece.bytes).min(to);
        if start < end {
            clipped.push(ImagePiece {
                image: start - from,
                place: piece
                    .place
                    .past((start - piece.image) as u64)
                    .ok_or(CodecError::Unresolved)?,
                bytes: end - start,
            });
        }
    }
    Ok(clipped)
}

/// **A stretch of a registered region** (ABI 54 group 44): `bytes` of `region` from `offset`, by
/// the book's region id, never an address (each card maps a region at an address of its own, which
/// the device resolves, [`crate::HostRegions::device_addr`]; the header is written and read through
/// the region's host slice, [`crate::HostRegions::host_slice`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSpan {
    pub region: HostRegionId,
    pub offset: u64,
    pub bytes: usize,
}

/// **The most bytes one copy of the span cut carries**: the queue's
/// [`crate::CopyQueue::copy_bytes_most`], and its [`crate::CopyQueue::max_batch_bytes`] where it
/// states one, so no copy passes a batch's cap. AMD states no cap: its copies are cut at 1 GiB, as
/// before.
#[must_use]
pub fn copy_cut(copy_bytes_most: u64, max_batch_bytes: Option<u64>) -> u64 {
    max_batch_bytes.map_or(copy_bytes_most, |cap| copy_bytes_most.min(cap))
}

/// **The copies that move a part's pieces straight between the card and host spans**: the spans
/// laid end to end are the part's bytes `[0, total)`, in order; a piece is cut where a span ends and
/// at `cut` bytes ([`copy_cut`]), so every byte a piece covers is moved by exactly one copy at the
/// place in its span. Bytes no piece covers are not moved. A copy's host side is the span's place
/// ([`Loc::Region`], which the device resolves for its card); its card side is the piece's place at
/// the copy's byte ([`Loc::past`]: a block or a record, which the device resolves at submit).
///
/// # Errors
///
/// Pieces out of order or past the spans' bytes; an export whose pieces leave a gap; a cut of no
/// byte; a piece whose place names no place to count from.
pub fn span_copies(
    pieces: &[ImagePiece],
    spans: &[HostSpan],
    direction: CopyDirection,
    cut: u64,
) -> Result<Vec<CopyOp>, CodecError> {
    let total = spans
        .iter()
        .try_fold(0_usize, |total, span| total.checked_add(span.bytes))
        .ok_or(CodecError::SpansTooLong)?;
    // an export writes every byte of the host's spans (no gap left holding a region's old bytes)
    let covered = match direction {
        CopyDirection::Out => pieces_cover(pieces, total),
        CopyDirection::In => pieces_ordered(pieces, total),
    };
    if !covered {
        return Err(CodecError::PiecesOutOfPlace);
    }
    let cut = usize::try_from(cut).unwrap_or(usize::MAX);
    if cut == 0 {
        return Err(CodecError::NoCut);
    }
    let mut copies = Vec::with_capacity(pieces.len() + spans.len());
    let (mut index, mut span_start) = (0_usize, 0_usize);
    for piece in pieces {
        let end = piece.image + piece.bytes;
        let mut at = piece.image;
        while at < end {
            // the span `at` lies in (empty spans are passed over)
            while let Some(span) = spans.get(index)
                && span_start + span.bytes <= at
            {
                span_start += span.bytes;
                index += 1;
            }
            let span = spans.get(index).ok_or(CodecError::PiecePastSpans)?;
            let length = (end.min(span_start + span.bytes) - at).min(cut);
            let device = piece
                .place
                .past((at - piece.image) as u64)
                .ok_or(CodecError::Unresolved)?;
            let host = Loc::Region {
                region: span.region,
                offset: span.offset + (at - span_start) as u64,
            };
            let (dst, src) = match direction {
                CopyDirection::Out => (host, device),
                CopyDirection::In => (device, host),
            };
            copies.push(CopyOp {
                dst,
                src,
                bytes: length as u64,
            });
            at += length;
        }
    }
    Ok(copies)
}

/// **The spans of the image range `[start, end)`**, cut out of the whole image's `spans`: a card's
/// part, its offsets from the range's first byte.
#[must_use]
pub fn part_spans(spans: &[HostSpan], start: usize, end: usize) -> Vec<HostSpan> {
    let mut out = Vec::new();
    let mut at = 0_usize;
    for span in spans {
        let (from, to) = (at.max(start), (at + span.bytes).min(end));
        if from < to {
            out.push(HostSpan {
                region: span.region,
                offset: span.offset + (from - at) as u64,
                bytes: to - from,
            });
        }
        at += span.bytes;
        if at >= end {
            break;
        }
    }
    out
}

/// **The part of the image range `[start, end)` a window `[offset, offset + window)` covers**, or
/// `None` when it covers none of it.
#[must_use]
pub fn window_cut(
    (start, end): (usize, usize),
    (offset, window): (usize, usize),
) -> Option<(usize, usize)> {
    let from = start.max(offset);
    let to = end.min(offset + window);
    (from < to).then_some((from, to))
}

/// What a card's part is: its first byte in the image and its bytes, the cards' parts laid end to
/// end past a header of `header` bytes.
#[must_use]
pub fn card_ranges(header: usize, parts: &[usize]) -> Vec<(usize, usize)> {
    let mut at = header;
    parts
        .iter()
        .map(|bytes| {
            let range = (at, at + bytes);
            at += bytes;
            range
        })
        .collect()
}

/// **A card's share `[start, end)` of the image a window of it covers** (ABI 55): the window's
/// spans `spans` (which begin at the image's `offset`) cut to the part's intersection with the window, and that intersection in the card's own part
/// (`from`, `to` past the part's first byte); `None` for a card the window does not reach.
#[must_use]
pub fn device_window_part(
    spans: &[HostSpan],
    (offset, window): (usize, usize),
    (start, end): (usize, usize),
) -> Option<(Vec<HostSpan>, (usize, usize))> {
    let (from, to) = window_cut((start, end), (offset, window))?;
    Some((
        part_spans(spans, from - offset, to - offset),
        (from - start, to - start),
    ))
}
