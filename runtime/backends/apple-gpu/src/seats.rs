// =============================================================================
// File: seats.rs
// Description: The seats of one Metal workspace over one shared paged key-value pool (TF-P02-077,
//              slice S2): the neutral block table that maps each seat's blocks, the device copy of
//              its rows the paged kernels read, and what each seat holds.
// Example: let mut pool = SeatPool::new(&device, kv_elements, plan)?;
//          pool.map_through(seat, first + count)?; let row = pool.row(seat)?;
// =============================================================================

//! **The map is `tenta_cache::BlockTable`'s, the buffer is this backend's** — the rule the AMD
//! engines follow (`tenta_schedule::seat`). The table maps a seat's Nth block to a physical block of
//! the pool, hands blocks out on demand, keeps every seat's promise, and answers the row bytes to
//! send when a mapping moved; this module keeps those rows in one shared-storage buffer and lends
//! the paged append and attention kernels a view of one seat's row. Nothing here dispatches.
//!
//! **A row is sent before the pass that reads it**, and only between command buffers: the buffer is
//! shared storage, so the copy is a host write the next command buffer sees. A pass maps its seat
//! through every position it will write before it is encoded.

use crate::device::{MetalBuffer, MetalDevice, MetalView};
use crate::engine::{CACHE_BLOCK_POSITIONS, narrow};
use crate::placement::SeatPlan;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::KvPaging;
use tenta_cache::capacity::{BlockTable, CacheGeometry};
use tenta_pool_runtime::RunKind;

/// **A pool's cache buffers `old`, each cut for the `bytes` beside it in blocks of its last figure, with the blocks of
/// `moves` in their new places.** Done between command buffers, so nothing reads either set; the caller puts the new ones in
/// the old ones' places ([`MetalDevice::replace`]).
///
/// **A growth copies nothing** where the buffers grow in place ([`MetalDevice::lengthened`]): the pages stay, and the
/// larger pool is resident before the next pass asks. A cut gives memory back, so its buffers are smaller ones of their own
/// and what lives is copied.
pub(crate) fn recut_set(
    device: &MetalDevice,
    holding: crate::device::HeldAs,
    old: &[(&MetalBuffer, usize, usize)],
    moves: &[(u32, u32)],
) -> AppleResult<Vec<MetalBuffer>> {
    if moves.is_empty() && grow_in_place(old.iter().map(|&(buffer, bytes, _)| (buffer, bytes))) {
        let longer = old
            .iter()
            .filter_map(|&(buffer, bytes, _)| device.lengthened(buffer, bytes))
            .collect::<Result<Vec<_>, _>>()?;
        device.resident_at_once(&longer.iter().collect::<Vec<_>>());
        return Ok(longer);
    }
    old.iter()
        .map(|&(buffer, bytes, block)| {
            let mut new = regrown(device, holding, buffer, bytes)?;
            copy_moved_blocks(buffer, &mut new, moves, block)?;
            Ok(new)
        })
        .collect()
}

/// **The blocks a pool of `asked` is cut over at the most**: those of one cache buffer, a layer's keys or values of
/// `widest` bytes a block, within the longest buffer the device makes. So a pool reaches its end at the start, where the
/// host reads its blocks, and no growth asks for a buffer the device refuses.
fn blocks_of_a_buffer(asked: usize, widest: usize, longest: usize) -> usize {
    asked.min(longest / widest.max(1))
}

/// Whether each of `buffers` reaches the bytes beside it over the pages it has.
pub(crate) fn grow_in_place<'a>(
    buffers: impl IntoIterator<Item = (&'a MetalBuffer, usize)>,
) -> bool {
    buffers.into_iter().all(|(buffer, bytes)| {
        bytes >= buffer.byte_len() && buffer.reach().is_some_and(|reach| bytes <= reach)
    })
}

/// **A buffer re-cut to `bytes`, holding what the old one held**, in pages of its own. Done between command
/// buffers, so nothing is reading either; the old buffer is released when the caller drops it.
pub(crate) fn regrown(
    device: &MetalDevice,
    holding: crate::device::HeldAs,
    old: &MetalBuffer,
    bytes: usize,
) -> AppleResult<MetalBuffer> {
    let mut new = match old.reach() {
        Some(reach) => device.allocate_growing(holding, bytes, reach)?,
        None => device.allocate_as(holding, bytes)?,
    };
    let kept = old.byte_len().min(bytes);
    new.as_bytes_mut()[..kept].copy_from_slice(&old.as_bytes()[..kept]);
    Ok(new)
}

/// **Copies every moved block's bytes from the `old` cache buffer into its new block in `new`** (blocks `block_bytes`
/// long): a block moved below a cut keeps every byte, so every holder reads what it read before.
pub(crate) fn copy_moved_blocks(
    old: &MetalBuffer,
    new: &mut MetalBuffer,
    moves: &[(u32, u32)],
    block_bytes: usize,
) -> AppleResult<()> {
    for &(from, to) in moves {
        let source = old
            .as_bytes()
            .get(block_range(from, block_bytes)?)
            .ok_or(AppleRefusal::OutOfRange)?;
        new.as_bytes_mut()
            .get_mut(block_range(to, block_bytes)?)
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(source);
    }
    Ok(())
}

/// The byte range of `block` in a cache buffer of blocks `block_bytes` long.
fn block_range(block: u32, block_bytes: usize) -> AppleResult<std::ops::Range<usize>> {
    let start = (block as usize)
        .checked_mul(block_bytes)
        .ok_or(AppleRefusal::OutOfRange)?;
    let end = start
        .checked_add(block_bytes)
        .ok_or(AppleRefusal::OutOfRange)?;
    Ok(start..end)
}

/// **Reads `blocks` out of the cache `buffers`** (keys of layer 0, values of layer 0, keys of layer
/// 1, ...) **into `image`**: each buffer's blocks in the handle's order, one buffer after another.
/// A key buffer's blocks are `planes.0` bytes and a value buffer's `planes.1`. The caller made
/// `image` room for them; a block outside a buffer is refused with `image` as it was.
pub(crate) fn read_blocks(
    buffers: &[&MetalBuffer],
    blocks: &[u32],
    planes: (usize, usize),
    image: &mut crate::transfer_image::ImageBytes,
) -> AppleResult<()> {
    let block_bytes = |index: usize| {
        if index.is_multiple_of(2) {
            planes.0
        } else {
            planes.1
        }
    };
    for (index, buffer) in buffers.iter().enumerate() {
        for &block in blocks {
            buffer
                .as_bytes()
                .get(block_range(block, block_bytes(index))?)
                .ok_or(AppleRefusal::OutOfRange)?;
        }
    }
    for (index, buffer) in buffers.iter().enumerate() {
        for &block in blocks {
            image.extend(&buffer.as_bytes()[block_range(block, block_bytes(index))?]);
        }
    }
    Ok(())
}

/// **Writes `image`** (laid out as [`read_blocks`] reads it) **into `blocks` of the cache
/// `buffers`**. The image is the whole of the buffers' blocks or the call is refused with nothing
/// written.
pub(crate) fn write_blocks(
    buffers: &mut [&mut MetalBuffer],
    blocks: &[u32],
    planes: (usize, usize),
    image: &[u8],
) -> AppleResult<()> {
    let block_bytes = |index: usize| {
        if index.is_multiple_of(2) {
            planes.0
        } else {
            planes.1
        }
    };
    let total = (0..buffers.len())
        .try_fold(0_usize, |sum, index| {
            blocks
                .len()
                .checked_mul(block_bytes(index))
                .and_then(|bytes| sum.checked_add(bytes))
        })
        .ok_or(AppleRefusal::OutOfRange)?;
    if image.len() != total {
        return Err(AppleRefusal::OutOfRange);
    }
    // Every destination is checked before the first byte moves.
    for (index, buffer) in buffers.iter().enumerate() {
        for &block in blocks {
            if buffer
                .as_bytes()
                .get(block_range(block, block_bytes(index))?)
                .is_none()
            {
                return Err(AppleRefusal::OutOfRange);
            }
        }
    }
    let mut at = 0;
    for (index, buffer) in buffers.iter_mut().enumerate() {
        let bytes = block_bytes(index);
        for &block in blocks {
            let range = block_range(block, bytes)?;
            buffer.as_bytes_mut()[range].copy_from_slice(&image[at..at + bytes]);
            at += bytes;
        }
    }
    Ok(())
}

/// **The pieces of the window `[offset, offset + len)` of a run of parts laid end to end**, the
/// parts `lens` long in order: each piece's part and the byte range inside it, in window order.
/// `None` when the window runs past the run's end.
pub(crate) fn window_pieces(
    lens: impl IntoIterator<Item = usize>,
    offset: usize,
    len: usize,
) -> Option<Vec<(usize, std::ops::Range<usize>)>> {
    let end = offset.checked_add(len)?;
    let mut pieces = Vec::new();
    let mut at = 0_usize;
    for (part, bytes) in lens.into_iter().enumerate() {
        if at >= end {
            break;
        }
        let next = at.checked_add(bytes)?;
        let (from, to) = (offset.max(at), end.min(next));
        if from < to {
            pieces.push((part, from - at..to - at));
        }
        at = next;
    }
    (at >= end).then_some(pieces)
}

/// **A seat image's body as parts** (ABI 49 group 43): every cache buffer's `blocks` in order
/// (keys of layer 0, values of layer 0, keys of layer 1, ...), as [`read_blocks`] lays them, then
/// every state buffer whole. Answers each piece of the window `[offset, offset + len)` as (the
/// buffer, cache or state, and the byte range inside it), every range checked inside its buffer.
fn body_pieces(
    caches: &[usize],
    blocks: &[u32],
    planes: (usize, usize),
    states: &[usize],
    offset: usize,
    len: usize,
) -> AppleResult<Vec<(BodyPart, std::ops::Range<usize>)>> {
    let plane = |cache: usize| {
        if cache.is_multiple_of(2) {
            planes.0
        } else {
            planes.1
        }
    };
    let kv_parts = caches.len() * blocks.len();
    let lens = (0..kv_parts)
        .map(|part| plane(part / blocks.len().max(1)))
        .chain(states.iter().copied());
    let pieces = window_pieces(lens, offset, len).ok_or(AppleRefusal::OutOfRange)?;
    pieces
        .into_iter()
        .map(|(part, range)| {
            let (which, base, buffer_len) = if part < kv_parts {
                let cache = part / blocks.len();
                let block = block_range(blocks[part % blocks.len()], plane(cache))?;
                (BodyPart::Cache(cache), block.start, caches[cache])
            } else {
                let state = part - kv_parts;
                (BodyPart::State(state), 0, states[state])
            };
            let start = base
                .checked_add(range.start)
                .ok_or(AppleRefusal::OutOfRange)?;
            let end = base
                .checked_add(range.end)
                .ok_or(AppleRefusal::OutOfRange)?;
            if end > buffer_len {
                return Err(AppleRefusal::OutOfRange);
            }
            Ok((which, start..end))
        })
        .collect()
}

/// Which buffer a piece of a seat image's body is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyPart {
    Cache(usize),
    State(usize),
}

/// **Reads the window at `offset` of a seat image's body** (laid out as [`body_pieces`] says)
/// straight out of the cache and state buffers into `destination`: nothing is staged. A window
/// past the body or a block outside a buffer is refused with `destination` as it was.
pub(crate) fn read_body(
    caches: &[&MetalBuffer],
    blocks: &[u32],
    planes: (usize, usize),
    states: &[&MetalBuffer],
    offset: usize,
    destination: &mut [u8],
) -> AppleResult<()> {
    let lens = |buffers: &[&MetalBuffer]| buffers.iter().map(|b| b.byte_len()).collect::<Vec<_>>();
    let pieces = body_pieces(
        &lens(caches),
        blocks,
        planes,
        &lens(states),
        offset,
        destination.len(),
    )?;
    let sources: Vec<&[u8]> = caches
        .iter()
        .chain(states)
        .map(|buffer| buffer.as_bytes())
        .collect();
    let pieces = numbered(pieces, caches.len());
    copy_out(&sources, &pieces, destination);
    Ok(())
}

/// **Writes `source` at `offset` of a seat image's body** (laid out as [`body_pieces`] says)
/// straight into the cache and state buffers. A window past the body or a block outside a buffer
/// is refused with nothing written.
pub(crate) fn write_body(
    caches: &mut [&mut MetalBuffer],
    blocks: &[u32],
    planes: (usize, usize),
    states: &mut [&mut MetalBuffer],
    offset: usize,
    source: &[u8],
) -> AppleResult<()> {
    let cache_lens: Vec<usize> = caches.iter().map(|b| b.byte_len()).collect();
    let state_lens: Vec<usize> = states.iter().map(|b| b.byte_len()).collect();
    let pieces = body_pieces(
        &cache_lens,
        blocks,
        planes,
        &state_lens,
        offset,
        source.len(),
    )?;
    let count = caches.len();
    let mut targets: Vec<&mut [u8]> = Vec::with_capacity(count + states.len());
    for buffer in caches.iter_mut() {
        targets.push(buffer.as_bytes_mut());
    }
    for buffer in states.iter_mut() {
        targets.push(buffer.as_bytes_mut());
    }
    let pieces = numbered(pieces, count);
    copy_in(&mut targets, &pieces, source);
    Ok(())
}

/// **The bytes below which a body copy runs on the caller's thread alone**: a lease's wake and the
/// tasks' hand-off cost more than a shorter copy gains.
const PARALLEL_COPY_BYTES_LEAST: usize = 8 << 20;

/// **The bytes a task of a parallel body copy carries**: a piece past it is cut, consecutive pieces
/// short of it are carried together, so a body of small pieces (a block of a layer is tens of KiB)
/// costs a task a few MiB, not a task a piece.
const COPY_TASK_BYTES: usize = 4 << 20;

/// The pieces with each one's buffer as one index over the caches then the states.
fn numbered(
    pieces: Vec<(BodyPart, std::ops::Range<usize>)>,
    caches: usize,
) -> Vec<(usize, std::ops::Range<usize>)> {
    pieces
        .into_iter()
        .map(|(part, range)| {
            let buffer = match part {
                BodyPart::Cache(cache) => cache,
                BodyPart::State(state) => caches + state,
            };
            (buffer, range)
        })
        .collect()
}

/// **Copies each piece's bytes of `sources` into `destination`, one after another** (the window of a body
/// [`body_pieces`] laid out): on the host's shared workers where the window is long
/// ([`copy_pairs`]), on the caller alone where it is short. Every piece lands where the sequential
/// loop would put it, so the bytes are the same whatever the order the tasks run in.
fn copy_out(sources: &[&[u8]], pieces: &[(usize, std::ops::Range<usize>)], destination: &mut [u8]) {
    let mut rest = destination;
    let mut pairs = Vec::with_capacity(pieces.len());
    for (buffer, range) in pieces {
        let (into, after) = std::mem::take(&mut rest).split_at_mut(range.len());
        rest = after;
        pairs.push((&sources[*buffer][range.clone()], into));
    }
    copy_pairs(pairs);
}

/// **Copies `source`, one piece after another, into each piece's range of `targets`** (the write of a
/// window [`body_pieces`] laid out). The ranges are taken out of their buffers as disjoint spans, so
/// the tasks may run in any order. A body whose ranges overlap (a block named twice) is written by
/// the sequential loop, where the last piece wins, as it always did.
fn copy_in(targets: &mut [&mut [u8]], pieces: &[(usize, std::ops::Range<usize>)], source: &[u8]) {
    let mut at = 0;
    let starts: Vec<usize> = pieces
        .iter()
        .map(|(_, range)| {
            let start = at;
            at += range.len();
            start
        })
        .collect();
    // each buffer's pieces in address order, and whether any two of them share a byte
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&piece| (pieces[piece].0, pieces[piece].1.start));
    let overlaps = order.windows(2).any(|pair| {
        let (first, second) = (&pieces[pair[0]], &pieces[pair[1]]);
        first.0 == second.0 && second.1.start < first.1.end
    });
    if overlaps {
        for ((buffer, range), start) in pieces.iter().zip(&starts) {
            targets[*buffer][range.clone()].copy_from_slice(&source[*start..*start + range.len()]);
        }
        return;
    }
    let mut spans: Vec<Option<&mut [u8]>> = (0..pieces.len()).map(|_| None).collect();
    let mut buffers: Vec<Option<&mut [u8]>> = targets
        .iter_mut()
        .map(|target| Some(&mut **target))
        .collect();
    let mut piece_at = 0;
    while piece_at < order.len() {
        let buffer = pieces[order[piece_at]].0;
        let Some(mut rest) = buffers[buffer].take() else {
            return;
        };
        let mut consumed = 0;
        while piece_at < order.len() && pieces[order[piece_at]].0 == buffer {
            let piece = order[piece_at];
            let range = &pieces[piece].1;
            let (_, from) = std::mem::take(&mut rest).split_at_mut(range.start - consumed);
            let (span, after) = from.split_at_mut(range.len());
            spans[piece] = Some(span);
            rest = after;
            consumed = range.end;
            piece_at += 1;
        }
    }
    let pairs = spans
        .into_iter()
        .zip(pieces.iter().zip(&starts))
        .filter_map(|(span, ((_, range), start))| {
            span.map(|span| (&source[*start..*start + range.len()], span))
        })
        .collect();
    copy_pairs(pairs);
}

/// One task of a parallel body copy: its copies, each a source and the destination it fills.
type CopyTask<'a> = Vec<(&'a [u8], &'a mut [u8])>;

/// **Runs `pairs`' copies** (each `source` into its own `destination`, no two destinations sharing a
/// byte): over the shared CPU workers (`tenta_cpu_simd`'s pool, started once and sized to the host's
/// cores, a spanning lease the host's load narrows) in tasks of about [`COPY_TASK_BYTES`], or on the
/// caller alone where the copy is shorter than [`PARALLEL_COPY_BYTES_LEAST`]. A memory copy is
/// exact, so the bytes do not depend on which thread wrote them.
fn copy_pairs(pairs: CopyTask<'_>) {
    let total: usize = pairs.iter().map(|(source, _)| source.len()).sum();
    if total < PARALLEL_COPY_BYTES_LEAST {
        for (source, destination) in pairs {
            destination.copy_from_slice(source);
        }
        return;
    }
    let mut tasks: Vec<std::sync::Mutex<CopyTask<'_>>> = Vec::new();
    let mut task: Vec<(&[u8], &mut [u8])> = Vec::new();
    let mut held = 0;
    for (mut source, mut destination) in pairs {
        while !source.is_empty() {
            let take = source.len().min(COPY_TASK_BYTES - held);
            let (head, tail) = source.split_at(take);
            let (into, after) = std::mem::take(&mut destination).split_at_mut(take);
            task.push((head, into));
            source = tail;
            destination = after;
            held += take;
            if held == COPY_TASK_BYTES {
                tasks.push(std::sync::Mutex::new(std::mem::take(&mut task)));
                held = 0;
            }
        }
    }
    if !task.is_empty() {
        tasks.push(std::sync::Mutex::new(task));
    }
    let mut lease = tenta_cpu_simd::pool::WorkerPool::global()
        .lease_spanning(tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS);
    lease.run(tasks.len(), &|index| {
        let mut copies = tasks[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (source, destination) in copies.iter_mut() {
            destination.copy_from_slice(source);
        }
    });
}

fn refused(error: impl std::fmt::Display) -> AppleRefusal {
    AppleRefusal::NotComputed(format!("the seat pool refused: {error}"))
}

/// **The refusal of a read or write of a seat's body while a block of it lies on the key/value disk tier** (`INVALID`,
/// by name; the coordinator's ruling of ADR-0069 B3): `BUSY` says "nothing changed, ask again and it may pass", and a
/// seat on disk never passes by waiting (only a step's fill brings its blocks back), so the host's ladder would hold a
/// waiter forever. A size query of such a seat answers 0 instead (the host's `sized-no-image`, a reason that will not
/// pass: a want for a record takes the seat, and its retire frees the disk slots too); a group 16, 30, 43 or 44 word
/// asked anyway is refused with this. `BUSY` stays for a move of the seat in flight
/// ([`AppleRefusal::TransferPending`]).
pub(crate) fn on_disk(seat: usize) -> AppleRefusal {
    AppleRefusal::InputRefused(format!(
        "seat {seat} holds blocks on the key/value disk tier: its body is read or written only once a step fills \
         them back onto the device, and it moves as no image until then"
    ))
}

/// **The refusal of a step whose seat holds a block on the key/value disk tier** (`INVALID`, by name, before any
/// dispatch; the coordinator's rule of ADR-0069 B3): the kernels read a seat's row only where every entry is a block of
/// the device's buffers. Role 21 is listed only once every step family of the model reads such a seat through the
/// stream window's parts, so no served step reaches this.
pub(crate) fn step_on_disk(seat: usize) -> AppleRefusal {
    AppleRefusal::InputRefused(format!(
        "a step of seat {seat} would bind a row naming blocks on the key/value disk tier: no kernel reads a block \
         past the device's buffers, refused before any dispatch"
    ))
}

/// **The refusal of a read of the block table while a backing or a cut has it lent** (`INVALID`, by name): the shared
/// manager holds the table for the call, so a device call that would read it here is refused, never a panic.
pub(crate) fn lent_to_a_backing() -> AppleRefusal {
    AppleRefusal::NotComputed(
        "the shared pool is lent to a backing: the block table is the shared manager's for this call".to_owned(),
    )
}

/// Blocks the cache buffers start with: a pass that maps past them grows them.
pub(crate) const INITIAL_COMMIT_BLOCKS: usize = 1024;

/// **A road that reads a seat of ring lanes as one row** (a block list, a stream plan, a seat image, ADR-0069 amendment of
/// 2026-12-05): refused by name; a ring seat is read lane by lane.
pub(crate) const RING_SEAT_ONE_ROW: &str = "a Gemma 4 seat laid out by ring lanes is read lane by lane: this road reads \
     a seat as one row of blocks and is refused for it";

/// **The refusal of every step after a ring's head failed to drop** (decision 3): the device's rows may no longer be
/// the table's.
pub(crate) const RING_FAULT: &str =
    "a ring's head failed to drop after a pass that ran; the model's steps are refused";

/// **A step of a ring seat at a position whose window its rings dropped** (decision 6): refused by name, never a read of a
/// block the ring gave back.
pub(crate) const RING_DROPPED: &str =
    "a step of a seat at a position whose window its rings dropped";

/// **A run of one seat wider than the word its rings are bound for** (decision 4): refused by name.
pub(crate) const RING_RUN_PAST_WORD: &str =
    "a run of one seat wider than the prompt word its rings are bound for";

/// The blocks of `(first, count)` runs, in order.
fn expand_runs(runs: &[(u32, usize)]) -> Vec<u32> {
    runs.iter()
        .flat_map(|&(first, count)| (0..count).map(move |at| first + at as u32))
        .collect()
}

/// **The blocks of one extent of the pool** (ADR-0069 A2-3): the unit the shared backing maps in. This device has no
/// physical extent (a growth re-cuts every buffer whole, [`crate::pool_view`]), and a growth goes past the extents
/// asked ([`SeatPool::growth_margin`]), so an extent is one block: a budget backs every block it can pay for, as the
/// pool before the shared backing did, where larger extents would lose the part of one at its reach.
pub(crate) const EXTENT_BLOCKS: usize = 1;

/// **Every seat of one workspace and the pool they share.**
pub(crate) struct SeatPool {
    /// **The shared pool manager's state** (ADR-0069 A2-2, A2-3): the block table, as one whole pool's
    /// (`KvTable::Whole`; this device has no grid), and on a pool whose caches grow ([`Self::start_lazy`]) its
    /// extents, which the shared backing maps: the table hands out only blocks the
    /// cache buffers already hold. `None` only while a backing has it lent ([`Self::lend_shared`]): the re-cut it
    /// runs reads nothing of the table, what it needs having been read before the map.
    shared: Option<tenta_pool_runtime::SeatPool>,
    /// **The lanes of the shared pool while it is lent, and its row's entries** ([`Self::lend_shared`]), `None`
    /// otherwise and on a pool of one lane: a road that runs on the lent pool (a spill job, a fill, a backing) still sends rows here, and a ring's row
    /// is written by absolute position from its origin ([`Self::send`]). Read as one lane while lent, an idle seat's
    /// ring spilled whole had its store ids written below its origin and its reach left unmapped (E2B, 2026-12-09:
    /// "table entry 75 names block 4294967295"). No lent road moves an origin.
    lent_lanes: Option<(tenta_pool_runtime::SeatLanes, usize)>,
    /// **The marks of the ring passes on the device and the ring fault** (ADR-0069 amendment of 2026-12-05, decision 3;
    /// the shared `RingMarks`): every call is empty on a pool of one lane.
    rings: tenta_pool_runtime::RingMarks,
    /// **The marks of a pipelined prompt's passes on the device, oldest first** (one entry a pass, empty where it marked
    /// no ring): each committed once its pass completed and before the next pass maps ([`Self::prompt_completed`]).
    prompt_marks: std::collections::VecDeque<Vec<tenta_pool_runtime::LaneMark>>,
    /// **A pipelined prompt's deciding pass is running behind passes still on the device**: its marks wait in
    /// `prompt_marks` too, committed only once every pass before it completed ([`Self::defer_marks`]).
    deferring: bool,
    /// **The seat whose pipelined prompt holds its rings at the wide word** ([`Self::ring_pipeline`]), `None` otherwise:
    /// its passes' words are the pipeline's own, never asked by [`Self::ring_runs`].
    pipelined: Option<usize>,
    /// Tests: the seats whose rings never drop their heads (the reference a ring seat's bits are held against).
    #[cfg(test)]
    kept_heads: Vec<bool>,
    /// The blocks the pool's range holds (the table's, kept here so a re-cut reads it while the table is lent).
    pool_blocks: usize,
    /// Every seat's row, as the paged kernels read it: `seats × row_entries` little-endian `u32`s (on a pool of lanes,
    /// a row a lane of a seat, `regions × row_entries`, each **by absolute position**: entry `p / 16` names position `p`'s
    /// block, the shared row's entry `i` written at `origin + i` and the entries a walk reads below the origin naming
    /// the ring's head, [`device_row_writes`]).
    table: MetalBuffer,
    paging: KvPaging,
    /// Positions each seat holds.
    held: Vec<usize>,
    /// Positions one seat may reach: the window, a whole number of blocks.
    window: usize,
    /// The device time each seat's last step took, in nanoseconds; `u64::MAX` before its first
    /// (group 16's `last_step_occupancy`).
    occupancy: Vec<u64>,
    /// Which seat ids are taken: by `acquire_seat`, or implicitly by a word that used one (a host
    /// that does not call the group serves as before). The ids are the bound of the range, no
    /// reservation: nothing but the block-table row exists for an id nobody took.
    live: Vec<bool>,
    /// The blocks each seat was promised ([`Self::reserve`]), zero for none: what the device's ledger holds ahead for the
    /// pool under one budget ([`Self::hold_promises`]).
    promised: Vec<usize>,
    /// **The pool's one byte budget**, under `OneBudget(P)` only ([`SeatPlan::budget`]); `None` is
    /// today's pool, cut in blocks.
    budget: Option<PoolBudget>,
    /// **The cap on the pool's account of the device's budget** (ABI 52, the model's `@budget`; zero for none), applied to
    /// every account the pool takes ([`Self::hold_under`], [`Self::hold_records_under`]) before its first grant.
    account_cap: u64,
    /// Who the pool's account of the device's ledger is ([`SeatPlan::owner`]).
    owner: u64,
    /// **The block table the kernels read no longer matches the map** ([`Self::commit_compacted`]: a refused cut whose
    /// put-back of the previous rows was itself refused). Every word on a seat is then refused [`AppleRefusal::PoolTorn`]
    /// (`DEVICE_LOST`), so the host fences the device (or the adapter) rather than a pass reading a row that names a
    /// block another seat holds.
    torn: bool,
    /// **The card's one job table and, on a pool with a disk store, its copy queue** (`crate::pool_copies`): group
    /// 44's moves and the pool's spills and fills are jobs of it.
    jobs: crate::pool_copies::PoolJobs,
    /// Tests: the table writes [`Self::send`] has made, and which of them (by that count) it refuses.
    #[cfg(test)]
    sends: (usize, Vec<usize>),
}

/// **One budget `P` over everything a request holds on the device** (the memory plan's
/// `OneBudget(P)`, `evidence/TF-P02-104/memory-plan-no-seat-counts-20261114.md` sections 3.1-3.4):
/// the cache buffers as they are cut (every cache layer's key and value buffer, a block's bytes times
/// the blocks they are cut for) and every record an engine takes beside them (a seat's recurrent
/// state, a verify checkpoint, a drafter's rings), in whole pages of the one unified memory. The
/// blocks the pool may hand out are limited to what the bytes the records leave can back
/// (`BlockTable::limit_blocks`), so no map ever passes `P`.
///
/// **`P` is the device's** (the memory plan's A12): the budget is an account of the opened device's ledger
/// ([`MetalDevice::budget_ledger`]), so every workspace on the device draws from one `P`, and the bytes the pool may reach are
/// its own mapped bytes plus what the device's budget leaves free ([`tenta_cache::device_ledger::Account::reach`]).
pub(crate) struct PoolBudget {
    /// Shared with the spill roads' arena view, which answers it by reference (`crate::pool_copies`).
    ledger: std::sync::Arc<tenta_cache::device_ledger::Account>,
    /// The device's ledger the account is of: what the device can still give is read through it.
    device: tenta_cache::device_ledger::DeviceLedger,
    /// Bytes one pool block takes over every cache buffer.
    block_bytes: u64,
    /// The cache buffers: half key buffers, half value buffers.
    cache_buffers: u64,
    /// Bytes the cache buffers are charged, as cut.
    caches: u64,
    /// Bytes the records are charged.
    records: u64,
}

impl PoolBudget {
    /// The page every charge is a whole number of.
    pub(crate) fn granule(&self) -> u64 {
        self.ledger.granule()
    }

    /// `P` of the device the account is of (the cap aside: [`SeatPool::first_cut_bytes`]).
    pub(crate) fn p(&self) -> u64 {
        self.ledger.p()
    }

    /// The bytes the budget has free now.
    pub(crate) fn free(&self) -> u64 {
        self.ledger.free()
    }

    /// Bytes one pool block takes over every cache buffer.
    pub(crate) const fn block_bytes(&self) -> u64 {
        self.block_bytes
    }

    /// **The bytes the cache buffers may reach now**: what they hold plus what the device's budget leaves free (an idle
    /// workspace's unmapped room among it); the records' bytes are the pool's but not the caches'.
    fn cache_reach(&self) -> u64 {
        self.ledger.reach().saturating_sub(self.records)
    }
}

/// Tests: **one key buffer's bytes once a pool cut for `committed` blocks grows** (`growth_target`:
/// a quarter past, a whole number of 256 blocks), its `cache_buffers` buffers sharing `block_bytes`
/// a block.
#[cfg(test)]
pub(crate) fn growth_buffer_bytes(committed: usize, block_bytes: u64, cache_buffers: u64) -> usize {
    let target = (committed + 1)
        .max(committed + committed / 4)
        .next_multiple_of(256);
    target * (block_bytes / cache_buffers) as usize
}

/// **What the device can still give** (the memory plan's 3.5): the device's own figure (its
/// recommended working set less what is allocated through it, [`MetalDevice::free_bytes`]) and, on
/// the one unified memory, never more than the operating system's room for a new allocation
/// ([`crate::placement::reclaimable_room`]), which is where another process's memory shows.
pub(crate) fn device_can_give(device: &MetalDevice) -> u64 {
    device.can_give()
}

/// **`bytes` in whole `page`s**: what the device allocates for a buffer of them.
pub(crate) fn paged(bytes: usize, page: u64) -> u64 {
    (bytes as u64).next_multiple_of(page.max(1))
}

/// Tests: a budget's figures at one instant.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BudgetFigures {
    pub(crate) p: u64,
    pub(crate) mapped: u64,
    pub(crate) caches: u64,
    pub(crate) records: u64,
    pub(crate) block_bytes: u64,
    pub(crate) committed: usize,
    pub(crate) limit: usize,
    pub(crate) spares: usize,
    pub(crate) p_effective: u64,
    pub(crate) shrunk: u64,
}

/// **Where a record of some bytes fits under the budget** ([`SeatPool::record_room`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RecordRoom {
    /// It fits beside the cache buffers as they are cut.
    Now,
    /// It fits once the cache buffers are cut down to this many blocks (the live blocks all below it).
    AfterRecut(usize),
    /// It does not fit: the bytes over the budget.
    None(u64),
}

impl SeatPool {
    /// **The shared pool manager's state.** Never read while a backing has it lent: the backing's re-cut reads
    /// only what was read before the map ([`Self::lend_shared`]).
    pub(crate) fn shared(&self) -> &tenta_pool_runtime::SeatPool {
        self.shared
            .as_ref()
            .unwrap_or_else(|| unreachable!("the shared pool is lent to a backing"))
    }

    /// The shared pool manager's state, to change.
    pub(crate) fn shared_mut(&mut self) -> &mut tenta_pool_runtime::SeatPool {
        self.shared
            .as_mut()
            .unwrap_or_else(|| unreachable!("the shared pool is lent to a backing"))
    }

    /// **Lends the shared pool to a backing** (`tenta_pool_runtime::back_kv` borrows it beside the device's arenas,
    /// whose re-cut needs the rest of this pool): until [`Self::return_shared`] nothing here reads the table; the
    /// promises' hold is stated again at the return.
    ///
    /// # Errors
    /// A pool lent already, by name ([`lent_to_a_backing`]): one backing at a time.
    pub(crate) fn lend_shared(&mut self) -> AppleResult<tenta_pool_runtime::SeatPool> {
        let shared = self.shared.take().ok_or_else(lent_to_a_backing)?;
        self.lent_lanes = match &shared.table {
            tenta_cache::kv_table::KvTable::Whole(table) if shared.lanes.lanes() > 1 => {
                Some((shared.lanes.clone(), table.row_entries()))
            }
            _ => None,
        };
        Ok(shared)
    }

    /// **Takes the shared pool back from a backing**, and states the promises' hold for what the backing left.
    pub(crate) fn return_shared(&mut self, shared: tenta_pool_runtime::SeatPool) {
        self.shared = Some(shared);
        self.lent_lanes = None;
        let _ = self.hold_promises();
    }

    /// **The pool's extents**, `None` for a pool whose caches are cut at its size (no growth).
    pub(crate) fn extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        self.shared().extents
    }

    /// **The extents the cache buffers hold, written into the shared pool**, and the table's limit over them (a
    /// re-cut this pool made itself: a give-back, a test's budget). Whole extents, the pool's last one partial; a cut
    /// that is not whole extents counts only the whole ones, and the table hands out no block past what the buffers
    /// hold. Nothing while the shared pool is lent: the backing writes its own.
    fn sync_extents(&mut self) {
        let committed = self.committed_blocks();
        let Some(shared) = self.shared.as_mut() else {
            return;
        };
        let Some(extents) = shared.extents.as_mut() else {
            return;
        };
        extents.backed = if committed >= extents.pool_blocks {
            extents.extents
        } else {
            committed / extents.extent_blocks
        };
        let limit = extents.limit(extents.backed);
        let held = shared.table.held_extent();
        // a cut that is not whole extents keeps its live blocks addressable (they lie in the buffers); a cut below the
        // promises is refused before it is made ([`Self::commit`]), so the table always takes the limit
        let limited = shared.table.limit_blocks(limit.max(held.min(committed)));
        debug_assert!(
            limited.is_ok(),
            "the table refused the cut's limit: {limited:?}"
        );
    }

    /// **The block table** (the shared state's whole pool).
    fn map(&self) -> &BlockTable {
        match &self.shared().table {
            tenta_cache::kv_table::KvTable::Whole(table) => table,
            tenta_cache::kv_table::KvTable::Sliced { .. } => {
                unreachable!("this device cuts only whole pools")
            }
        }
    }

    /// The block table, to change.
    fn map_mut(&mut self) -> &mut BlockTable {
        match &mut self.shared_mut().table {
            tenta_cache::kv_table::KvTable::Whole(table) => table,
            tenta_cache::kv_table::KvTable::Sliced { .. } => {
                unreachable!("this device cuts only whole pools")
            }
        }
    }

    /// `plan.seats` seats of `plan.window` positions each over a pool of `plan.pool_blocks` blocks
    /// of [`CACHE_BLOCK_POSITIONS`] positions of `row_elements` cache elements. Refused for a pool
    /// larger than every seat's whole window together, which no seat could ever address.
    ///
    /// The caches are cut in the plan's [`crate::placement::CacheKind`]: for FP8, `head_width` is
    /// the elements of one key head, which one scale covers.
    pub(crate) fn new(
        device: &MetalDevice,
        row_elements: u32,
        head_width: u32,
        plan: SeatPlan,
    ) -> AppleResult<Self> {
        Self::new_in_lanes(device, row_elements, head_width, plan, None)
    }

    /// **[`Self::new`] laid out by a model's lanes** (Gemma 4's ring lanes, ADR-0069 amendment of 2026-12-05, decisions
    /// 2 to 6): `lanes` and the prompt word `W` its rings are cut for, the rows of one seat's prompt word (the policy's
    /// prefill chunk, decision 5). A seat is `L` regions of the one table, lane `l` of seat `s` region `s · L + l`, and a
    /// block is one lane's rows (`plan.pool_blocks` counts lane blocks); each windowed lane is a ring
    /// (`SeatLanes::hold_rings`). `None`, or lanes of one lane, is [`Self::new`]'s pool byte for byte.
    ///
    /// # Errors
    /// A word a ring cannot be cut for ([`tenta_pool_runtime::RING_WORD_REFUSED`], by name), and what [`Self::new`]
    /// refuses.
    pub(crate) fn new_in_lanes(
        device: &MetalDevice,
        row_elements: u32,
        head_width: u32,
        plan: SeatPlan,
        lanes: Option<(&tenta_pool_runtime::KvLanes, usize)>,
    ) -> AppleResult<Self> {
        let SeatPlan {
            seats,
            window,
            pool_blocks,
            cache,
            budget: _,
            account_cap,
            owner,
            recurrent_state_f32: _,
        } = plan;
        let block = CACHE_BLOCK_POSITIONS as usize;
        let window = window.div_ceil(block).max(1) * block;
        let seat_lanes = match lanes.filter(|(lanes, _)| lanes.lanes().len() > 1) {
            Some((lanes, word)) => {
                let word = tenta_pool_runtime::ring_word_rows(
                    lanes.lanes().len(),
                    word,
                    crate::placement::METAL_PROMPT_PASS as usize,
                )
                .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
                Some(
                    tenta_pool_runtime::SeatLanes::of(lanes, block, seats, word)
                        .ok_or(AppleRefusal::OutOfRange)?,
                )
            }
            None => None,
        };
        let regions = seat_lanes
            .as_ref()
            .map_or(seats, tenta_pool_runtime::SeatLanes::regions);
        let geometry =
            CacheGeometry::new(window, regions, row_elements as usize, block).map_err(refused)?;
        let cut = |blocks: usize| -> AppleResult<KvPaging> {
            Ok(KvPaging::with_format(
                row_elements,
                CACHE_BLOCK_POSITIONS,
                narrow(blocks.max(1), "pool blocks")?,
                cache.format(head_width),
            )?)
        };
        let one = cut(1)?;
        let pool_blocks = blocks_of_a_buffer(
            pool_blocks,
            one.key_block_bytes().max(one.value_block_bytes()),
            device.identity().max_buffer_bytes,
        );
        let mut map = BlockTable::pooled(geometry, pool_blocks).map_err(refused)?;
        if let Some(lanes) = &seat_lanes {
            lanes.hold_rings(&mut map).map_err(refused)?;
        }
        let paging = cut(pool_blocks)?;
        let mut table = device.allocate(map.to_le_bytes().len().max(4))?;
        table.write(&map.to_le_bytes())?;
        let range = map.pool_blocks();
        let mut shared = tenta_pool_runtime::SeatPool::cut(
            tenta_cache::kv_table::KvTable::Whole(map),
            None,
            regions,
            None,
            &[],
        );
        if let Some(lanes) = seat_lanes {
            shared.lay_lanes(lanes).map_err(refused)?;
        }
        Ok(Self {
            shared: Some(shared),
            lent_lanes: None,
            rings: tenta_pool_runtime::RingMarks::new(seats),
            prompt_marks: std::collections::VecDeque::new(),
            deferring: false,
            pipelined: None,
            #[cfg(test)]
            kept_heads: vec![false; seats],
            pool_blocks: range,
            table,
            paging,
            held: vec![0; seats],
            window,
            occupancy: vec![u64::MAX; seats],
            live: vec![false; seats],
            promised: vec![0; seats],
            budget: None,
            account_cap,
            owner,
            torn: false,
            jobs: crate::pool_copies::PoolJobs::default(),
            #[cfg(test)]
            sends: (0, Vec::new()),
        })
    }

    /// **The pool's account of the device's one budget `bytes`**, the workspace's own by its owner key (an account
    /// nobody names where the plan names no owner).
    fn account_of(
        &self,
        device: &tenta_cache::device_ledger::DeviceLedger,
        bytes: u64,
        page: u64,
    ) -> AppleResult<tenta_cache::device_ledger::Account> {
        use tenta_cache::device_ledger::{AccountClass, OwnerKey};
        let owner = if self.owner == 0 {
            OwnerKey::UNNAMED
        } else {
            OwnerKey(self.owner)
        };
        device
            .open(owner, AccountClass::Pool { p: bytes }, page.max(1))
            .map_err(refused)
    }

    /// **Puts the pool under one budget of `bytes`** (`OneBudget(P)`), its cache buffers being
    /// `cache_buffers` buffers of keys and values cut for [`Self::committed_blocks`] blocks (half key
    /// buffers, half value buffers), charged in `page`s. Before any seat holds anything; refused when
    /// the buffers as cut do not fit.
    pub(crate) fn hold_under(
        &mut self,
        device: &tenta_cache::device_ledger::DeviceLedger,
        bytes: u64,
        cache_buffers: u64,
        page: u64,
    ) -> AppleResult<()> {
        let per_layer = (self.paging.key_block_bytes() + self.paging.value_block_bytes()) as u64;
        let block_bytes = per_layer
            .checked_mul(cache_buffers / 2)
            .filter(|bytes| *bytes > 0)
            .ok_or(AppleRefusal::OutOfRange)?;
        // a budget the pool held already gives its bytes back first: the device's account is taken anew
        self.budget = None;
        let ledger = self.account_of(device, bytes, page)?;
        // the model's cap before the first grant (ABI 52)
        ledger.cap(self.account_cap);
        let caches = self.cache_bytes_at(self.committed_blocks(), cache_buffers, page)?;
        let grant = ledger
            .request(caches)
            .map_err(|_| refused("the pool's budget does not hold its cache buffers as cut"))?;
        let caches = grant.bytes();
        ledger.mapped(grant);
        let budget = PoolBudget {
            ledger: std::sync::Arc::new(ledger),
            device: device.clone(),
            block_bytes,
            cache_buffers,
            caches,
            records: 0,
        };
        // the limit first: a pool whose held blocks the budget cannot back is refused unchanged (the account dropped with
        // it); a pool whose caches grow hands out only what they hold (its extents), the budget asked at every growth
        if self.shared().extents.is_none() {
            let room = budget.cache_reach();
            let limit = self
                .budget_blocks_in(&budget, room)
                .min(self.map().pool_blocks());
            self.map_mut().limit_blocks(limit).map_err(refused)?;
        }
        self.budget = Some(budget);
        self.sync_extents();
        // promises made before the budget are held from its first moment
        let _ = self.hold_promises();
        Ok(())
    }

    /// Tests: **caps the pool's account of the device's budget at `cap`** (ABI 52, the model's `@budget`; zero for none) as
    /// the plan does at the cut, and refits the blocks the pool may hand out to it now.
    #[cfg(test)]
    pub(crate) fn cap_account(&mut self, cap: u64) {
        self.account_cap = cap;
        if let Some(budget) = &self.budget {
            budget.ledger.cap(cap);
        }
        let _ = self.limit_to_budget();
    }

    /// **The bytes `P` a pool's first cut of its caches may take** (`OneBudget(P)`): `P`, or the account's cap where that
    /// is lower, so a capped model never starts past its own `@budget` (a cap takes nothing back).
    pub(crate) fn first_cut_bytes(&self, p: u64) -> u64 {
        if self.account_cap == 0 {
            p
        } else {
            p.min(self.account_cap)
        }
    }

    /// **Puts a pool whose blocks hold no bytes under one budget of `bytes`** (`OneBudget(P)`): the
    /// speech and vision engines, whose pool is their seats' bookkeeping and whose every byte a seat
    /// holds is a record ([`Self::hold_record`]) charged at `acquire_seat` and given back at
    /// `retire_seat`. Before any seat holds anything.
    pub(crate) fn hold_records_under(
        &mut self,
        device: &tenta_cache::device_ledger::DeviceLedger,
        bytes: u64,
        page: u64,
    ) -> AppleResult<()> {
        let ledger = self.account_of(device, bytes, page)?;
        // the model's cap before the first record (ABI 52)
        ledger.cap(self.account_cap);
        self.budget = Some(PoolBudget {
            ledger: std::sync::Arc::new(ledger),
            device: device.clone(),
            block_bytes: 0,
            cache_buffers: 0,
            caches: 0,
            records: 0,
        });
        Ok(())
    }

    /// **The most blocks `cache_buffers` cache buffers can be cut for in `bytes`**: the exact inverse of what the
    /// buffers are charged ([`Self::cache_bytes_at`]: every layer's key and value buffer in whole `page`s), so a room
    /// of exactly a count's charge holds that count and a byte less holds one fewer. It is the rule the host's pool
    /// fit follows (`blocks_a_layer_holds`), so a budget the host cut for a count of blocks seats that count. Never
    /// past the pool's own range.
    pub(crate) fn cache_blocks_within(&self, bytes: u64, cache_buffers: u64, page: u64) -> usize {
        let page = page.max(1);
        let per_layer = (self.paging.key_block_bytes() + self.paging.value_block_bytes()) as u64;
        let block_bytes = (per_layer * (cache_buffers / 2)).max(1);
        // from the unrounded bound downwards: the rounding to pages takes at most a few blocks
        let mut blocks = usize::try_from(bytes / block_bytes)
            .unwrap_or(usize::MAX)
            .min(self.pool_blocks);
        while blocks > 0
            && self
                .cache_bytes_at(blocks, cache_buffers, page)
                .map_or(true, |charged| charged > bytes)
        {
            blocks -= 1;
        }
        blocks
    }

    /// [`Self::cache_blocks_within`] for the cache buffers of `budget` at its granule; no bound for a pool of
    /// records alone ([`Self::hold_records_under`]), which has no cache bytes.
    fn budget_blocks_in(&self, budget: &PoolBudget, room: u64) -> usize {
        if budget.block_bytes == 0 {
            return usize::MAX;
        }
        self.cache_blocks_within(room, budget.cache_buffers, budget.ledger.granule())
    }

    /// **What `cache_buffers` cache buffers cut for `blocks` blocks take**, each in whole `page`s, as
    /// the device allocates them.
    fn cache_bytes_at(&self, blocks: usize, cache_buffers: u64, page: u64) -> AppleResult<u64> {
        let paging = self
            .paging
            .with_blocks(narrow(blocks.max(1), "committed pool blocks")?)?;
        let pair = paged(paging.key_cache_bytes(), page) + paged(paging.value_cache_bytes(), page);
        pair.checked_mul(cache_buffers / 2)
            .ok_or(AppleRefusal::OutOfRange)
    }

    /// **A device map the budget had room for, refused** (`OneBudget(P)`, the memory plan's 3.5):
    /// `made` is the allocation of `bytes` the budget allowed. A refusal by the device
    /// (`AllocationFailed`) is told to the budget ([`Self::refuse_map`], with what the device can still
    /// give it, [`Self::gives_the_budget`]); the answer is [`AppleRefusal::PoolShrunk`] (`BUSY`), a shortfall the host resolves,
    /// never a lost device. Anything else, and every answer without a budget, passes unchanged. The
    /// caller has given back any charge it made for the map before this is asked.
    pub(crate) fn backed<T>(
        &mut self,
        bytes: u64,
        device_free: impl FnOnce() -> u64,
        made: AppleResult<T>,
    ) -> AppleResult<T> {
        let refused = matches!(
            made,
            Err(AppleRefusal::Device(
                crate::error::MetalError::AllocationFailed { .. }
            ))
        );
        if !refused || self.budget.is_none() {
            return made;
        }
        let gives = self.gives_the_budget(0, device_free);
        Err(self.refuse_map(bytes, gives))
    }

    /// **A map past what the device can give, before it is made** (`OneBudget(P)`, the memory plan's
    /// 3.5 on unified memory): macOS does not refuse a shared buffer past the working set, it
    /// compresses or swaps, so "the device refused" is this backend's to define. `Some` of what the
    /// device can still give the budget ([`Self::gives_the_budget`]; `None` without a budget) when a map
    /// whose device peak is `peak` bytes does not fit the device's room; the caller then gives back any
    /// charge it made and asks [`Self::refuse_map`].
    ///
    /// **Asked of the device's ledger** (`Account::request_transient`): a request that charges nothing and holds the
    /// peak to the room under the ledger's lock, the room being the device's free bytes less every unbacked promise
    /// but this account's own hold ahead, since a re-cut's transient is over before the pool's own promised blocks
    /// are mapped. The ledger's condition for that leave (no other map of the account while the transient lives)
    /// holds because an engine re-cuts one buffer set at a time, under its own `&mut`. **Asked before the map is
    /// charged** ([`Self::plan_up`]): the device's room counts what the ledger backs, so a charge already made for
    /// the map is counted twice, in the room and in the peak.
    pub(crate) fn past_device(&self, peak: u64, device_free: impl FnOnce() -> u64) -> Option<u64> {
        let budget = self.budget.as_ref()?;
        match budget.ledger.request_transient(0, 0, peak) {
            Ok((nothing, _)) => {
                // nothing was asked to be mapped
                budget.ledger.cancelled(nothing);
                None
            }
            // the room, or a peak the ledger cannot count: not a map this pool makes
            Err(_) => Some(self.gives_the_budget(0, device_free)),
        }
    }

    /// **What the device can still give its one budget** (`DeviceLedger::room_for_the_budget`): its room less every
    /// unbacked promise but the pool accounts' own holds ahead, and but `refused` bytes of a grant being told
    /// refused. The figure a refused map and a recovery are told. A ledger with no room source (a pool whose
    /// ledger is not a device's: the model-free tests) reads `device_free`, the caller's figure.
    fn gives_the_budget(&self, refused: u64, device_free: impl FnOnce() -> u64) -> u64 {
        self.budget
            .as_ref()
            .and_then(|budget| budget.device.room_for_the_budget(refused))
            .unwrap_or_else(device_free)
    }

    /// [`Self::past_device`] for a map nothing has been charged for yet: refused with the budget
    /// shrunk ([`AppleRefusal::PoolShrunk`]) when it does not fit.
    pub(crate) fn guard(
        &mut self,
        bytes: u64,
        device_free: impl FnOnce() -> u64,
    ) -> AppleResult<()> {
        match self.past_device(bytes, device_free) {
            Some(free) => Err(self.refuse_map(bytes, free)),
            None => Ok(()),
        }
    }

    /// **The budget told a map of `bytes` was refused** with `device_free` still to give (after any
    /// charge for the map was given back): `P_effective` falls to what is mapped and pending plus
    /// `device_free`, the loss is counted and reported, and the blocks are limited to what is left.
    pub(crate) fn refuse_map(&mut self, bytes: u64, device_free: u64) -> AppleRefusal {
        let Some(budget) = &mut self.budget else {
            return AppleRefusal::OutOfRange;
        };
        let shrunk = budget.ledger.pool_shrunk();
        // the budget is told through the map's own grant where the ledger gives one, else that the device's room
        // refused it (`Account::refused_for_room`; the ledger itself holds a request to the device's room, so a
        // map past it is granted nothing), and `P_effective` falls to what the device can give either way
        let asked = match budget.ledger.request(bytes) {
            Ok(grant) => budget.ledger.refused(grant, device_free).asked,
            Err(shortfall) => {
                // only where the device's room refused it: a map past the budget or the cap leaves `P_effective`
                if shortfall.why == tenta_cache::one_budget::ShortOf::Room {
                    budget.ledger.refused_for_room(device_free);
                }
                shortfall.asked
            }
        };
        let report = budget.ledger.report();
        if budget.ledger.pool_shrunk() != shrunk {
            eprintln!("tenta-backend-apple-gpu one_budget {report}");
        }
        // named in group 39 even where the word answers a pool code, not a refusal (`acquire_seat`)
        crate::reason::note(
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            &format!("the device refused a map the pool's budget had given: {report}"),
        );
        // a limit below a live block is refused and the blocks stay; the budget grants no more
        let _ = self.limit_to_budget();
        AppleRefusal::PoolShrunk { asked, report }
    }

    /// **The device reports `device_free` bytes free** (`OneBudget(P)`): what refused maps took from
    /// `P_effective` comes back, up to what the device can give, and the blocks may reach it again.
    /// The device is read only while the budget is shrunk. Called before a pass maps its blocks and
    /// before a record or a growth is charged; the block limit is refit every call, since another workspace of the device
    /// may have mapped or given back bytes of its one budget since (A12).
    pub(crate) fn recover(&mut self, device_free: impl FnOnce() -> u64) {
        let gives = match &self.budget {
            Some(budget) if budget.ledger.pool_shrunk() > 0 => {
                self.gives_the_budget(0, device_free)
            }
            _ => 0,
        };
        let Some(budget) = &mut self.budget else {
            return;
        };
        if budget.ledger.pool_shrunk() > 0 {
            budget.ledger.recovered(gives);
            if budget.ledger.pool_shrunk() == 0 {
                eprintln!(
                    "tenta-backend-apple-gpu one_budget {}",
                    budget.ledger.report()
                );
            }
        }
        // refit every time: another workspace of the device may have mapped or given back bytes since (A12)
        let _ = self.limit_to_budget();
    }

    /// **Gives back the blocks a refused pass mapped past what its seats hold** (a growth of the
    /// caches the device or the budget refused): each seat keeps the blocks of its held positions,
    /// so no block stands mapped past the caches as cut.
    pub(crate) fn unmap_past_held(&mut self, seats: impl IntoIterator<Item = usize>) {
        for seat in seats {
            let held = self.held(seat);
            let _ = self.truncate(seat, held);
        }
    }

    /// **The bytes the pool has mapped now** under `OneBudget(P)` (the cache buffers as cut and every
    /// record, spares included): the placement report's `cache_bytes` under `POOL_ONE_BUDGET`, which
    /// the host's warm-up reads before and after its widest passes (S3).
    pub(crate) fn budget_mapped(&self) -> Option<u64> {
        self.budget
            .as_ref()
            .map(|budget| budget.ledger.own_mapped())
    }

    /// The bytes the pool's cache buffers are charged, under `OneBudget(P)`.
    pub(crate) fn budget_caches(&self) -> Option<u64> {
        self.budget.as_ref().map(|budget| budget.caches)
    }

    /// The bytes the pool's records are charged, under `OneBudget(P)`.
    pub(crate) fn budget_records(&self) -> Option<u64> {
        self.budget.as_ref().map(|budget| budget.records)
    }

    /// **What a cache or a record of this pool is held as** in the device's ledger: under one byte budget the pool's
    /// own `Pool` account holds its bytes ([`crate::device::HeldAs::Pooled`]); a pool of seats is cut at the seal as
    /// part of the model's fixed holding.
    pub(crate) const fn holding(&self) -> crate::device::HeldAs {
        if self.budget.is_some() {
            crate::device::HeldAs::Pooled
        } else {
            crate::device::HeldAs::Fixed
        }
    }

    /// Tests: the owner key of the pool's account under one budget.
    #[cfg(test)]
    pub(crate) fn account_owner(&self) -> Option<tenta_cache::device_ledger::OwnerKey> {
        self.budget.as_ref().map(|budget| budget.ledger.owner())
    }

    /// The pool's budget, under `OneBudget(P)`.
    pub(crate) const fn budget(&self) -> Option<&PoolBudget> {
        self.budget.as_ref()
    }

    /// Tests: the pool leaves its budget, its account given back to the device.
    #[cfg(test)]
    pub(crate) fn leave_budget(&mut self) {
        self.budget = None;
    }

    /// Tests: the budget's figures beside the pool's.
    #[cfg(test)]
    pub(crate) fn budget_figures(&self) -> Option<BudgetFigures> {
        self.budget.as_ref().map(|budget| BudgetFigures {
            p: budget.ledger.p(),
            mapped: budget.ledger.own_mapped(),
            caches: budget.caches,
            records: budget.records,
            block_bytes: budget.block_bytes,
            committed: self.committed_blocks(),
            limit: self.reach_blocks(),
            spares: 0,
            p_effective: budget.ledger.p_effective(),
            shrunk: budget.ledger.pool_shrunk(),
        })
    }

    /// **The blocks the pool may reach**: those whose bytes the budget can back beside the records (never below a live
    /// block, never past the pool); a pool whose caches grow hands out only what they hold, and grows to at most this.
    pub(crate) fn reach_blocks(&self) -> usize {
        let Some(budget) = &self.budget else {
            return self.map().block_limit();
        };
        self.budget_blocks_in(budget, budget.cache_reach())
            .max(self.map().held_extent())
            .min(self.pool_blocks)
    }

    /// Tests: **[`Self::reserve`] with the caches grown for what the promise lacks first**, as the engines do through the
    /// device view (`crate::pool_view::reserve_backed`), with no buffers behind the pool: the growth is the commit the
    /// view's re-cut makes, to the view's margin.
    #[cfg(test)]
    pub(crate) fn reserve_grown(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        let Some((wanted, room)) = self.reserve(seat, positions)? else {
            return Ok(None);
        };
        let target = self.block_limit() + wanted.saturating_sub(room);
        let _ = self.grow_for_test(target);
        Ok(self
            .reserve(seat, positions)?
            .map(|(wanted, room)| (wanted, room.min(wanted.saturating_sub(1)))))
    }

    /// Tests: the view's growth to `target` blocks (whole extents, its margin), as a commit with no buffers.
    #[cfg(test)]
    fn grow_for_test(&mut self, target: usize) -> AppleResult<()> {
        let target = target.next_multiple_of(EXTENT_BLOCKS).min(self.pool_blocks);
        if target <= self.committed_blocks() {
            return Ok(());
        }
        let cut = self.growth_margin(target, 0);
        self.commit(cut)
    }

    /// **The blocks the pool may hand out**: those whose bytes the budget can back beside the records,
    /// never past the pool.
    fn limit_to_budget(&mut self) -> AppleResult<()> {
        // a record's grant draws on the promises' hold: it is stated again before the limit is fit
        let _ = self.hold_promises();
        // a pool whose caches grow hands out only what they hold: the budget is asked at every growth, never here
        if self
            .shared
            .as_ref()
            .is_none_or(|shared| shared.extents.is_some())
        {
            return Ok(());
        }
        if self.budget.is_none() {
            return Ok(());
        }
        // never below a live block: after a refused map shrank the budget the live blocks stay
        // addressable, and the budget grants no growth past what it holds
        let blocks = self.reach_blocks();
        self.map_mut().limit_blocks(blocks).map_err(refused)
    }

    /// **Where a record of `bytes` fits** under the budget: now, once the cache buffers are cut down
    /// past the live blocks, or not at all. `Now` without a budget.
    pub(crate) fn record_room(&self, bytes: u64) -> RecordRoom {
        let Some(budget) = &self.budget else {
            return RecordRoom::Now;
        };
        let asked = bytes.next_multiple_of(budget.ledger.granule());
        // the device's free room, and no more than the account's cap leaves it (ABI 52)
        let free = budget.ledger.free().min(
            budget
                .ledger
                .reach()
                .saturating_sub(budget.ledger.own_mapped()),
        );
        // the blocks the records leave room for, beside this one
        let room = budget.cache_reach().saturating_sub(asked);
        let limit = self.budget_blocks_in(budget, room);
        let live = self.map().held_extent();
        if limit < live || self.limit_breaks_promises(limit) {
            return RecordRoom::None(asked.saturating_sub(free));
        }
        if asked <= free {
            return RecordRoom::Now;
        }
        // the cut keeps every promised block too: a table that hands out only what the buffers hold is never cut below
        // its promises
        let promised = self
            .map()
            .blocks_in_use()
            .saturating_add(self.unheld_promises());
        let target = live
            .max(promised)
            .next_multiple_of(256)
            .min(limit)
            .max(live)
            .max(1);
        RecordRoom::AfterRecut(target)
    }

    /// The promised blocks no seat holds yet.
    fn unheld_promises(&self) -> usize {
        self.promised
            .iter()
            .enumerate()
            .map(|(seat, promise)| promise.saturating_sub(self.held_blocks(seat)))
            .sum()
    }

    /// Whether limiting the pool to `limit` blocks would break a seat's promise.
    fn limit_breaks_promises(&self, limit: usize) -> bool {
        let mut trial = self.map().trial_copy([]);
        trial.limit_blocks(limit.min(trial.pool_blocks())).is_err()
    }

    /// **Charges a record of `bytes`** beside the cache buffers ([`Self::record_room`] answered
    /// `Now`, after any recut), and limits the blocks to what is left. Refused, with nothing taken,
    /// when it does not fit. Without a budget nothing is charged.
    pub(crate) fn hold_record(&mut self, bytes: u64) -> AppleResult<()> {
        if self.record_room(bytes) != RecordRoom::Now {
            return Err(refused("a record past the pool's budget"));
        }
        let Some(budget) = &mut self.budget else {
            return Ok(());
        };
        let grant = match budget.ledger.request(bytes) {
            Ok(grant) => grant,
            Err(shortfall) => return Err(self.short(bytes, &shortfall)),
        };
        budget.records += grant.bytes();
        budget.ledger.mapped(grant);
        self.limit_to_budget()
    }

    /// **What a charge the pool's account refused crosses as.** The device's ledger holds every request to the
    /// device's room (`RoomRule::BeforeMap`): a charge the room cannot hold is a map the device cannot give, told to
    /// the budget as a refused map is ([`Self::refuse_map`], `P_effective` falling to what the device can give;
    /// [`AppleRefusal::PoolShrunk`]). A charge past the budget or the account's cap is the budget's shortfall
    /// ([`AppleRefusal::BudgetShort`]). Both are `BUSY`, the host's to resolve.
    fn short(
        &mut self,
        bytes: u64,
        shortfall: &tenta_cache::one_budget::Shortfall,
    ) -> AppleRefusal {
        if shortfall.why == tenta_cache::one_budget::ShortOf::Room {
            // told what the device can still give the budget (the shortfall's own figure has the pool accounts'
            // holds taken off, which lie inside `P`)
            let gives = self.gives_the_budget(0, || shortfall.free);
            return self.refuse_map(bytes, gives);
        }
        AppleRefusal::BudgetShort {
            asked: shortfall.asked,
            free: shortfall.free,
        }
    }

    /// **Gives a record of `bytes` back** to the budget; the blocks may reach its bytes again.
    pub(crate) fn release_record(&mut self, bytes: u64) -> AppleResult<()> {
        let Some(budget) = &mut self.budget else {
            return Ok(());
        };
        let rounded = bytes
            .next_multiple_of(budget.ledger.granule())
            .min(budget.records);
        budget.records -= rounded;
        budget.ledger.unmapped(rounded);
        self.limit_to_budget()
    }

    /// The paging every cache buffer of this pool is cut for.
    pub(crate) const fn paging(&self) -> KvPaging {
        self.paging
    }

    /// **Starts the cache buffers small and lets them grow with use.** Metal commits the whole of a
    /// shared buffer the first time a command buffer touches it, so a pool cut at its ceiling takes
    /// all its memory on the first request whatever that request holds. The table still addresses
    /// the whole pool; only the buffers behind it are cut to `initial_blocks` (whole extents of
    /// [`EXTENT_BLOCKS`], or the pool), and they grow through the shared backing
    /// (`tenta_pool_runtime::back_kv` over the device view, ADR-0069 A2-3) before the table hands out a block past
    /// them: the pool's extents are `cache_buffers` arenas, keys then values a cached layer. Call before the buffers
    /// exist.
    pub(crate) fn start_lazy(
        &mut self,
        initial_blocks: usize,
        cache_buffers: usize,
    ) -> AppleResult<()> {
        let pool_blocks = self.pool_blocks.max(1);
        let blocks = if initial_blocks >= pool_blocks {
            pool_blocks
        } else {
            // whole extents, at least one block (a budget that holds less than an extent backs none)
            (initial_blocks / EXTENT_BLOCKS * EXTENT_BLOCKS).max(1)
        };
        self.paging = self
            .paging
            .with_blocks(narrow(blocks, "committed pool blocks")?)?;
        let extents = tenta_cache::kv_extents::KvExtents {
            extent_blocks: EXTENT_BLOCKS,
            slack_blocks: 0,
            extents: pool_blocks.div_ceil(EXTENT_BLOCKS),
            pool_blocks,
            backed: 0,
            host_extents: 0,
        };
        let geometry = self.arena_geometry(cache_buffers, extents.extents);
        let lent = self.lend_shared()?;
        let lanes = lent.lanes.clone();
        // the pool is cut for the table's regions (a seat's lanes each), and its lanes laid out again as they stood
        let mut shared = tenta_pool_runtime::SeatPool::cut(
            lent.table,
            Some(extents),
            lanes.regions(),
            None,
            &geometry,
        );
        shared.lay_lanes(lanes).map_err(refused)?;
        self.shared = Some(shared);
        self.lent_lanes = None;
        // the promises this pool holds are the new shared pool's grants too ([`Self::set_promise`])
        for seat in 0..self.promised.len() {
            self.sync_grants(seat);
        }
        self.sync_extents();
        Ok(())
    }

    /// **The device's arenas as the shared pool reads them** (`cache_buffers` buffers, keys then values a cached
    /// layer, `extents` extents each): what one extent of each takes, for the backing's charge of an extent.
    fn arena_geometry(
        &self,
        cache_buffers: usize,
        extents: usize,
    ) -> Vec<tenta_pool_runtime::ArenaGeometry> {
        use tenta_pool_runtime::{ArenaGeometry, ArenaKind, DeviceAddr};
        let extents = u32::try_from(extents).unwrap_or(u32::MAX);
        (0..cache_buffers)
            .map(|place| {
                let layer = u32::try_from(place / 2).unwrap_or(u32::MAX);
                let (kind, block_bytes) = if place % 2 == 0 {
                    (
                        ArenaKind::Key { layer },
                        self.paging.key_block_bytes() as u64,
                    )
                } else {
                    (
                        ArenaKind::Value { layer },
                        self.paging.value_block_bytes() as u64,
                    )
                };
                ArenaGeometry {
                    kind,
                    base: DeviceAddr(crate::pool_copies::arena_base(place)),
                    block_bytes,
                    extent_bytes: block_bytes * EXTENT_BLOCKS as u64,
                    extents,
                    host_extents: 0,
                    scratch_block: None,
                }
            })
            .collect()
    }

    /// The paging of the cache buffers cut for `blocks` blocks.
    pub(crate) fn paging_at(&self, blocks: usize) -> AppleResult<KvPaging> {
        Ok(self
            .paging
            .with_blocks(narrow(blocks.max(1), "committed pool blocks")?)?)
    }

    /// Blocks the cache buffers are cut for now.
    pub(crate) const fn committed_blocks(&self) -> usize {
        self.paging.blocks() as usize
    }

    /// **The blocks a growth asked for `target` blocks cuts the caches for** (ADR-0069 A2-3: the device view's
    /// `mapped_to`, past the range asked): a quarter past what is cut, and at least `target`, a whole number of 256
    /// blocks, never past what the budget's bytes back beside the records and the `records` bytes the promised seats
    /// still want (A2-5: the margin goes ahead of the ask, never of a record), nor past the pool. A growth makes
    /// the whole of every buffer resident anew (4 ms a GB on an M5 Max), so it goes ahead of the ask.
    pub(crate) fn growth_margin(&self, target: usize, records: u64) -> usize {
        let committed = self.committed_blocks();
        let margin = target.max(committed + committed / 4).next_multiple_of(256);
        let reach = self.budget.as_ref().map_or(usize::MAX, |budget| {
            self.budget_blocks_in(budget, budget.cache_reach().saturating_sub(records))
        });
        margin.min(reach).min(self.pool_blocks).max(target)
    }

    /// **The blocks the table must be able to hand out for a pass that maps `reaches`** (`(seat, positions)`), where
    /// the blocks backed now do not hold it: `None` where it maps now, where the pool's caches are cut at its size, or
    /// where no backing would let it map (positions past a window: the map refuses it by name). Whole extents, and
    /// never short of the blocks the promises keep beside the pass.
    pub(crate) fn backing_for(&self, reaches: &[(usize, usize)]) -> Option<usize> {
        self.shared().extents?;
        let reaches = &self.region_reaches(reaches);
        if crate::placement::admit_batch_capacity(self.map(), reaches).is_ok() {
            return None;
        }
        let mut trial = self
            .map()
            .trial_copy(reaches.iter().map(|&(_, reach)| reach));
        let range = trial.pool_blocks();
        trial.limit_blocks(range).ok()?;
        for &(seat, positions) in reaches {
            trial.map_through(seat, positions).ok()?;
        }
        let mut needed = trial
            .held_extent()
            .next_multiple_of(EXTENT_BLOCKS)
            .min(range);
        // the promises the pass leaves unheld stay below the limit too
        while needed < range && trial.limit_blocks(needed).is_err() {
            needed = (needed + EXTENT_BLOCKS).min(range);
        }
        Some(needed)
    }

    /// **The free blocks the host is told** ([`crate::placement::SeatFigures::free_blocks`]): those the cache buffers
    /// hold that no seat holds or is promised, and under one budget the blocks its free bytes can still back
    /// (the shared pool's `card_free_blocks_past`, with no record wanted yet).
    pub(crate) fn room_blocks(&self) -> usize {
        let shared = self.shared();
        let free = shared.table.free_blocks();
        let Some(extents) = shared.extents else {
            return free;
        };
        let backed = extents.limit(extents.backed);
        // the blocks the caches can be cut for in their own bytes and what the budget leaves free (each buffer in whole
        // pages, as a growth is charged); a pool with no budget grows to its range
        let reach = self.budget.as_ref().map_or(extents.pool_blocks, |budget| {
            self.budget_blocks_in(budget, budget.cache_reach())
                .min(extents.pool_blocks)
        });
        free + reach.saturating_sub(backed)
    }

    /// **What a backing that ended short crosses as** (`tenta_pool_runtime::Backing::Short`): the budget's or the
    /// cap's shortfall `BudgetShort`, the device's room `PoolShrunk` (the budget was told at the refused map, its
    /// report the ledger's now), each `BUSY`, the host's to resolve.
    pub(crate) fn refusal_of_short(&self, short: &tenta_pool_runtime::Short) -> AppleRefusal {
        match short {
            tenta_pool_runtime::Short::Ledger(shortfall)
                if shortfall.why == tenta_cache::one_budget::ShortOf::Room =>
            {
                AppleRefusal::PoolShrunk {
                    asked: shortfall.asked,
                    report: self
                        .budget
                        .as_ref()
                        .map(|budget| budget.ledger.report())
                        .unwrap_or_default(),
                }
            }
            tenta_pool_runtime::Short::Ledger(shortfall) => AppleRefusal::BudgetShort {
                asked: shortfall.asked,
                free: shortfall.free,
            },
            tenta_pool_runtime::Short::Device => AppleRefusal::BudgetShort { asked: 0, free: 0 },
        }
    }

    /// **The size the cache buffers may be cut down to, when what they hold past the live blocks has someone to go to**
    /// (`OneBudget(P)` on a device another workspace shares, the memory plan's A12): the room broker gives a model's cached
    /// prefixes and idle seats back for another's shortfall, and a block given back returns bytes to the device's ledger only
    /// once the caches are cut below it. The target is the blocks in use plus the promises, a whole number of 256 blocks
    /// (the blocks held past it move below it before the cut, [`Self::compaction`], so it need not reach the held extent); the caches are cut only when they stand at twice it and at least 512
    /// blocks past it, well past the growth's quarter, so a cut is not undone by the next request's growth.
    pub(crate) fn trim_target(&self) -> Option<usize> {
        let budget = self
            .budget
            .as_ref()
            .filter(|budget| budget.block_bytes > 0)?;
        if !budget.ledger.shared() {
            return None;
        }
        let unheld: usize = self
            .promised
            .iter()
            .enumerate()
            .map(|(seat, promise)| promise.saturating_sub(self.held_blocks(seat)))
            .sum();
        // the blocks in use and the promises, not the held extent: the blocks past the target move below it first
        // ([`Self::compaction`]), so a cached prefix above freed blocks does not keep them
        let reach = self.map().blocks_in_use().saturating_add(unheld);
        let target = reach.max(1).next_multiple_of(256);
        let committed = self.committed_blocks();
        // twice the target and 512 blocks past it: a growth goes a quarter past, so a cut is never the next growth undone
        (committed >= 2 * target && committed >= target + 512).then_some(target)
    }

    /// **Refits the block limit to the account's reach now** (`OneBudget(P)`): what another workspace of the device mapped
    /// or gave back since shows in the free blocks the host reads at the next `get_seat_capacity`. The pool's blocks stay
    /// the address range: the host bounds a request by them (`KvPoolNeverFits`), and a reach another model holds for the
    /// moment is room the broker can give back, never a bound.
    pub(crate) fn refit_budget(&mut self) {
        let _ = self.limit_to_budget();
    }

    /// **The paging of a cut of the cache buffers down to `blocks` and the device bytes the new buffers take**
    /// (`OneBudget(P)`; [`Self::trim_target`]): the new buffers are made beside the old ones before the pool's commit moves.
    pub(crate) fn cut_paging(&self, blocks: usize) -> AppleResult<(KvPaging, u64)> {
        let budget = self.budget.as_ref().ok_or(AppleRefusal::OutOfRange)?;
        let paging = self
            .paging
            .with_blocks(narrow(blocks.max(1), "committed pool blocks")?)?;
        let bytes = self.cache_bytes_at(blocks, budget.cache_buffers, budget.ledger.granule())?;
        Ok((paging, bytes))
    }

    /// **Whether every block held at or past `target` can be renumbered below it** (`BlockTable::renumber_below` on a
    /// copy of the map): the shared manager's relocation under this device's rule
    /// (`tenta_pool_runtime::RelocationRule::RenumberBelow`) moves them all or none, so a trim that could not bring the
    /// held blocks below its target is not asked.
    pub(crate) fn renumbers_below(&self, target: usize) -> bool {
        self.map()
            .clone()
            .renumber_below(target)
            .is_ok_and(|renumbered| renumbered.is_some())
    }

    /// **Marks the pool torn** (a cut that failed after the shared manager moved its table: the table names blocks the
    /// buffers do not hold): every later word on a seat is refused [`AppleRefusal::PoolTorn`].
    pub(crate) fn tear(&mut self) {
        self.torn = true;
    }

    /// Tests: **every table write from the `first`-th on is refused** (counting from now).
    #[cfg(test)]
    pub(crate) fn refuse_sends_from(&mut self, first: usize) {
        self.sends = (0, (first..first + 1024).collect());
    }

    /// Tests: **the shared manager's relocation for a cut to `target`, made in the table alone** (no row sent, no byte
    /// copied, nothing committed), its moves answered.
    #[cfg(test)]
    pub(crate) fn renumber_for_test(
        &mut self,
        target: usize,
    ) -> Vec<tenta_pool_runtime::BlockMove> {
        self.shared_mut()
            .renumber_from(target, &std::collections::BTreeSet::new())
            .expect("a renumbering")
            .moves
    }

    /// **Records that the cache buffers were re-cut for `blocks`**, charging the budget the change.
    /// Refused, with nothing recorded, when a growth does not fit it (the buffers the caller cut are
    /// then dropped) or a cut would drop a live block.
    pub(crate) fn commit(&mut self, blocks: usize) -> AppleResult<()> {
        let paging = self
            .paging
            .with_blocks(narrow(blocks, "committed pool blocks")?)?;
        if let Some((buffers, page)) = self
            .budget
            .as_ref()
            .map(|budget| (budget.cache_buffers, budget.ledger.granule()))
        {
            // a growth never drops a block (and runs while a backing has the table lent); a cut the shared manager makes
            // has the table lent too, and holds the cut to the held blocks and the promises itself (its
            // `plan_give_back` limits the table to the cut before it asks)
            let cut_here = blocks < self.committed_blocks() && self.shared.is_some();
            if cut_here && blocks < self.map().held_extent() {
                return Err(refused("a cut of the cache buffers below a live block"));
            }
            // **a pool whose table hands out only what the buffers hold is never cut below its promises**: the table
            // could not be limited to the cut, and would hand out blocks past the buffers
            if cut_here
                && self
                    .shared
                    .as_ref()
                    .is_some_and(|shared| shared.extents.is_some())
                && self.limit_breaks_promises(blocks)
            {
                return Err(refused(
                    "a cut of the cache buffers below the blocks the seats are promised",
                ));
            }
            let caches = self.cache_bytes_at(blocks, buffers, page)?;
            let budget = self.budget.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            if caches > budget.caches {
                // a shortfall the host resolves (`BUSY`), as every record the budget cannot hold
                let grown = caches - budget.caches;
                let grant = match budget.ledger.request(grown) {
                    Ok(grant) => grant,
                    Err(shortfall) => return Err(self.short(grown, &shortfall)),
                };
                budget.ledger.mapped(grant);
            } else {
                budget.ledger.unmapped(budget.caches - caches);
            }
            budget.caches = caches;
        }
        self.paging = paging;
        self.sync_extents();
        // the promises' hold follows the cut: a growth drew it down, a cut gives it back
        let _ = self.hold_promises();
        Ok(())
    }

    /// **A growth to `blocks` held to the device's room before anything is charged** (the engines' upward re-cut, plan
    /// 3.5): what it adds where the buffers grow `in_place`, and else their whole new bytes, which then live beside the old
    /// ones; asked of the room as the device stands, the old buffers backed and the growth not yet. Refused [`AppleRefusal::PoolShrunk`] with the budget
    /// told the growth was refused ([`Self::refuse_map`]). Nothing is charged here: the caller then commits
    /// ([`Self::commit`], which asks the budget).
    ///
    /// **Asked before the charge, never after it** (the Mac's Gemma 4 12B at 122K, 2026-12-06): the device's room
    /// counts what the ledger has backed (`MetalRoom::reported`), so a growth already committed was counted twice, in
    /// the room and in the peak. A 40.9 GB growth was refused with 26.1 GB said free where the room read 66.0 GB,
    /// `P_effective` fell to 38.8 GB, the next recovery read the room as it was and gave the 32.4 GB back, and the
    /// request was refused 400 never fits after 143 s.
    pub(crate) fn plan_up(
        &mut self,
        blocks: usize,
        in_place: bool,
        device_free: impl Fn() -> u64,
    ) -> AppleResult<()> {
        let Some((buffers, page, caches)) = self
            .budget
            .as_ref()
            .map(|budget| (budget.cache_buffers, budget.ledger.granule(), budget.caches))
        else {
            return Ok(());
        };
        let bytes = self.cache_bytes_at(blocks, buffers, page)?;
        let grown = bytes.saturating_sub(caches);
        let peak = if in_place { grown } else { bytes };
        if let Some(can_give) = self.past_device(peak, &device_free) {
            return Err(self.refuse_map(grown, can_give));
        }
        Ok(())
    }

    /// **The paging of a cut down to `blocks`, once the device can hold the smaller buffers beside the old ones**
    /// (the engines' downward re-cut): nothing is committed or credited here, so a refusal changes nothing, and the
    /// caller builds the new buffers first and only then commits ([`Self::commit`], which credits what they drop).
    /// Refused `OutOfDeviceMemory` (the new buffers' bytes against what the device can give now: an ordinary `BUSY`
    /// of room, `P_effective` untouched, since a cut down never asked to map).
    pub(crate) fn plan_down(
        &self,
        blocks: usize,
        device_free: impl FnOnce() -> u64,
    ) -> AppleResult<KvPaging> {
        let paging = self
            .paging
            .with_blocks(narrow(blocks, "committed pool blocks")?)?;
        if let Some((buffers, page)) = self
            .budget
            .as_ref()
            .map(|budget| (budget.cache_buffers, budget.ledger.granule()))
        {
            let bytes = self.cache_bytes_at(blocks, buffers, page)?;
            if let Some(can_give) = self.past_device(bytes, device_free) {
                return Err(AppleRefusal::OutOfDeviceMemory {
                    charged: bytes,
                    free: can_give,
                });
            }
        }
        Ok(paging)
    }

    /// **Puts the commit back to `blocks` after a re-cut the device refused** (the buffers are still
    /// cut for them): the paging and the budget's charge for the caches return to what they were.
    /// No live-block check: the block that asked for the growth may already be mapped past them, and
    /// the pass that would read it is refused.
    pub(crate) fn rewind_commit(&mut self, blocks: usize) -> AppleResult<()> {
        let paging = self
            .paging
            .with_blocks(narrow(blocks, "committed pool blocks")?)?;
        if let Some((buffers, page)) = self
            .budget
            .as_ref()
            .map(|budget| (budget.cache_buffers, budget.ledger.granule()))
        {
            let caches = self.cache_bytes_at(blocks, buffers, page)?;
            let budget = self.budget.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            budget.ledger.unmapped(budget.caches.saturating_sub(caches));
            budget.caches = caches.min(budget.caches);
        }
        self.paging = paging;
        self.sync_extents();
        // the promises' hold follows the cut: a growth drew it down, a cut gives it back
        let _ = self.hold_promises();
        Ok(())
    }

    /// Tests: whether the block table no longer matches the map ([`Self::commit_compacted`]).
    #[cfg(test)]
    pub(crate) const fn torn(&self) -> bool {
        self.torn
    }

    pub(crate) fn seats(&self) -> usize {
        self.held.len()
    }

    /// Positions one seat may reach.
    pub(crate) const fn window(&self) -> usize {
        self.window
    }

    /// Refuses a seat this workspace does not have.
    pub(crate) fn admit(&self, seat: usize) -> AppleResult<()> {
        if self.torn {
            return Err(AppleRefusal::PoolTorn);
        }
        if seat >= self.seats() {
            return Err(AppleRefusal::MalformedStepPayload(
                "a slot outside this workspace's seats",
            ));
        }
        Ok(())
    }

    /// Positions `seat` holds.
    pub(crate) fn held(&self, seat: usize) -> usize {
        self.held.get(seat).copied().unwrap_or(0)
    }

    /// Records the positions `seat` holds after a pass, or after a refused one rewound it.
    pub(crate) fn set_held(&mut self, seat: usize, positions: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = positions;
        }
        if positions != 0 {
            self.mark_live(seat);
        }
    }

    /// The lowest seat id nobody has taken.
    pub(crate) fn first_free(&self) -> Option<usize> {
        self.live.iter().position(|live| !*live)
    }

    /// Seat ids nobody has taken.
    pub(crate) fn free_ids(&self) -> usize {
        self.live.iter().filter(|live| !**live).count()
    }

    /// Whether `seat` is taken.
    pub(crate) fn is_live(&self, seat: usize) -> bool {
        self.live.get(seat).copied().unwrap_or(false)
    }

    /// Takes `seat` (an acquire, or the first word that used it).
    pub(crate) fn mark_live(&mut self, seat: usize) {
        if let Some(live) = self.live.get_mut(seat) {
            *live = true;
        }
    }

    /// **Gives a taken seat id back**: refused (`INVALID`) for one nobody took, and (`BUSY`, with no
    /// effect) while it holds blocks or positions. Its promise and its step time go with it.
    pub(crate) fn retire(&mut self, seat: usize) -> AppleResult<()> {
        self.admit(seat)?;
        if !self.is_live(seat) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a seat nobody acquired, or already retired",
            ));
        }
        if self.held(seat) != 0 || self.held_blocks(seat) != 0 {
            return Err(AppleRefusal::StillHeld(
                crate::refusal::AppleHandleKind::Model,
            ));
        }
        self.reserve(seat, 0)?;
        if let Some(slot) = self.occupancy.get_mut(seat) {
            *slot = u64::MAX;
        }
        self.live[seat] = false;
        Ok(())
    }

    /// **Maps `seat`'s blocks through `positions` and sends its row if it moved**, before the
    /// command buffer that writes those positions is encoded. Refused, with nothing mapped, when
    /// the pool cannot hold them.
    pub(crate) fn map_through(&mut self, seat: usize, positions: usize) -> AppleResult<()> {
        self.admit(seat)?;
        if self.laned() {
            // every lane at once, a refusal mapping nothing (`SeatLanes::map_and_rows`)
            let mapped = {
                let (table, lanes) = self.table_and_lanes();
                lanes.map_and_rows(table, seat, positions)
            };
            let rows = match mapped {
                Ok(rows) => rows,
                Err(refusal) => {
                    let region = self.shared().lanes.region(seat, 0);
                    return Err(self.claim_refusal(region, positions, refusal));
                }
            };
            self.mark_live(seat);
            for row in rows {
                if let Some(bytes) = row.to_send() {
                    self.send(row.at(), bytes)?;
                }
            }
            return Ok(());
        }
        let row = match self.map_mut().map_and_row(seat, positions) {
            Ok(row) => row,
            Err(refusal) => return Err(self.claim_refusal(seat, positions, refusal)),
        };
        self.mark_live(seat);
        if row.region() != seat {
            return Err(refused("a mapping answered for another seat"));
        }
        if let Some(bytes) = row.to_send() {
            self.send(row.at(), bytes)?;
        }
        Ok(())
    }

    /// **What a step's claim the block table refused crosses as** (the shared `SeatPool::mapping_refusal`, AMD's and
    /// NVIDIA's ordinary `BUSY` contract): a pool with too few free blocks for the claim now is
    /// [`AppleRefusal::RoomShort`] (`BUSY`, `MEMORY`, `pool_room_short: ... bytes_short=<N>`, nothing mapped), one the pool
    /// can never hold is the request's ([`AppleRefusal::InputRefused`]), every other refusal the table's own, by name.
    fn claim_refusal(
        &self,
        seat: usize,
        positions: usize,
        refusal: tenta_cache::CapacityRefusal,
    ) -> AppleRefusal {
        let shared = self.shared();
        match shared.mapping_refusal(
            seat,
            positions,
            refusal,
            shared.landing_blocks(),
            self.account(),
            None,
        ) {
            Ok(tenta_pool_runtime::PoolRefusal::RoomShort { detail, .. }) => {
                AppleRefusal::RoomShort(detail)
            }
            Ok(tenta_pool_runtime::PoolRefusal::NeverHolds { detail }) => {
                AppleRefusal::InputRefused(detail)
            }
            Ok(other) => crate::pool_view::pool_refusal_of(other),
            Err(refusal) => refused(refusal),
        }
    }

    /// **Whether every reach of `reaches` maps once the seats `given` hold nothing** (a recurrent start again at 0 over
    /// blocks on the disk tier, `crate::kv_stream::restart_lets_the_tier_go`): a trial on a copy of the table, so the
    /// refusal is the one the real map would answer and nothing of any seat moves. Asked after the step's backing, before
    /// the give-back: a step refused here leaves its seats where they stood.
    ///
    /// # Errors
    /// The table's refusal of the give-back or of a reach, by name.
    pub(crate) fn maps_once_given_back(
        &self,
        given: &[usize],
        reaches: &[(usize, usize)],
    ) -> AppleResult<()> {
        let reaches = self.region_reaches(reaches);
        let mut trial = self
            .map()
            .trial_copy(reaches.iter().map(|&(_, reach)| reach));
        let given = self.given_regions(given)?;
        for &region in &given {
            trial.truncate_and_row(region, 0).map_err(refused)?;
        }
        for (region, positions) in reaches {
            trial.map_and_row(region, positions).map_err(refused)?;
        }
        Ok(())
    }

    /// **The blocks the reaches still lack once the seats `given` hold nothing** (the same trial as
    /// [`Self::maps_once_given_back`], counted): on a copy of the table the seats are given back (a block another
    /// holder shares stays held), then every reach's blocks past what its seat still holds are summed against the copy's
    /// free blocks. What the room road must make before the give-back; 0 where it fits now.
    ///
    /// # Errors
    /// The table's refusal of the give-back, by name.
    pub(crate) fn shortfall_once_given_back(
        &self,
        given: &[usize],
        reaches: &[(usize, usize)],
    ) -> AppleResult<usize> {
        let reaches = self.region_reaches(reaches);
        let mut trial = self
            .map()
            .trial_copy(reaches.iter().map(|&(_, reach)| reach));
        let given = self.given_regions(given)?;
        for &region in &given {
            trial.truncate_and_row(region, 0).map_err(refused)?;
        }
        let block = self.paging().block_positions() as usize;
        let wanted: usize = reaches
            .into_iter()
            .map(|(region, reach)| {
                reach
                    .div_ceil(block)
                    .saturating_sub(trial.held(region).unwrap_or(0))
            })
            .sum();
        Ok(wanted.saturating_sub(trial.free_blocks()))
    }

    /// **Admits every seat's block demand without changing the map or its device rows** (the trial of
    /// `crate::placement::admit_batch_capacity`): a claim the table could not give answers as the step's own map would
    /// ([`Self::claim_refusal`]: an ordinary `BUSY` for room, nothing moved).
    pub(crate) fn admit_batch(&self, reaches: &[(usize, usize)]) -> AppleResult<()> {
        let reaches = &self.region_reaches(reaches);
        let map = self.map();
        let block = map.geometry().block_positions();
        let mut grows = false;
        for &(seat, positions) in reaches {
            grows |= positions.div_ceil(block) > map.held(seat).map_err(refused)?;
        }
        if grows {
            let mut trial = map.trial_copy(reaches.iter().map(|&(_, reach)| reach));
            for &(seat, positions) in reaches {
                if let Err(refusal) = trial.map_through(seat, positions) {
                    return Err(self.claim_refusal(seat, positions, refusal));
                }
            }
        }
        Ok(())
    }

    /// **This pool's figures of the rule an import that can never land is judged by**
    /// ([`tenta_pool_runtime::ImportFit`], every backend's rule of 2026-11-20), for an image of `image_blocks`
    /// blocks: under one byte budget the most the pool's account may ever hold (`P` of the device, or the model's
    /// `@budget` below it), `fixed` the bytes of it the engine cannot give for the image (what it draws from `P`
    /// that no seat's release returns, and the importing seat's own state record), and the blocks the cache
    /// buffers can be cut for in the rest, each buffer in whole pages, never past the pool's range. A pool cut at
    /// its size answers its blocks and no budget. This backend places no part of an image in a host store.
    pub(crate) fn import_fit(
        &self,
        image_blocks: usize,
        fixed: u64,
    ) -> tenta_pool_runtime::ImportFit {
        let pool_blocks = self.map().pool_blocks();
        let Some(budget) = &self.budget else {
            let per_layer = self.paging.key_block_bytes() + self.paging.value_block_bytes();
            return tenta_pool_runtime::ImportFit {
                image_blocks,
                card_blocks: pool_blocks,
                store_blocks: 0,
                keep_blocks: 0,
                budget: None,
                fixed: 0,
                block_bytes: (per_layer as u64).max(1),
            };
        };
        let p = budget.ledger.p();
        // the cap as the ledger holds it: whole granules
        let granule = budget.ledger.granule().max(1);
        let most = if self.account_cap == 0 {
            p
        } else {
            p.min(self.account_cap / granule * granule)
        };
        tenta_pool_runtime::ImportFit {
            image_blocks,
            card_blocks: self
                .budget_blocks_in(budget, most.saturating_sub(fixed))
                .min(pool_blocks),
            store_blocks: 0,
            keep_blocks: 0,
            budget: Some(most),
            fixed,
            block_bytes: budget.block_bytes.max(1),
        }
    }

    /// Whether `reaches` fit now, wait for room, or can never fit ([`crate::placement::batch_room`]).
    pub(crate) fn batch_room(&self, reaches: &[(usize, usize)]) -> crate::placement::BatchRoom {
        crate::placement::batch_room(self.map(), &self.region_reaches(reaches))
    }

    /// The bytes of `seat`'s row the kernels read, as a view of the shared table.
    ///
    /// **Never a row naming a block on the disk tier** (the coordinator's rule of ADR-0069 B3): a kernel bound to a
    /// store id reads past the cache buffers, so a seat with any block on disk is refused by name before any dispatch
    /// ([`step_on_disk`]); a step reads such a seat only through the stream window's parts.
    pub(crate) fn row(&self, seat: usize) -> AppleResult<MetalView<'_>> {
        self.admit(seat)?;
        self.refuse_lanes()?;
        self.refuse_a_row_on_disk(seat)?;
        let at = self.map().row_offset_bytes(seat).map_err(refused)?;
        Ok(MetalView::new(
            &self.table,
            at,
            self.map().row_entries() * 4,
        )?)
    }

    /// **The whole shared table as one view, and `seat`'s row's first word in it** (the seats forms of a decode step:
    /// every run's row read from one binding by its table word), with [`Self::row`]'s refusals.
    pub(crate) fn row_word(&self, seat: usize) -> AppleResult<(MetalView<'_>, u32)> {
        self.row(seat)?;
        let at = self.map().row_offset_bytes(seat).map_err(refused)?;
        let word = u32::try_from(at / 4).map_err(|_| AppleRefusal::OutOfRange)?;
        Ok((MetalView::new(&self.table, 0, self.table.byte_len())?, word))
    }

    /// The bytes of `seat`'s row from its `first_block`-th block on: a kernel bound to this sees
    /// position zero at that block, so an input whose keys start there is addressed as if alone.
    pub(crate) fn row_from(&self, seat: usize, first_block: usize) -> AppleResult<MetalView<'_>> {
        self.admit(seat)?;
        self.refuse_lanes()?;
        self.refuse_a_row_on_disk(seat)?;
        let at = self.map().row_offset_bytes(seat).map_err(refused)?;
        let skipped = first_block
            .checked_mul(4)
            .ok_or_else(|| refused("row offset"))?;
        let length = (self.map().row_entries() * 4)
            .checked_sub(skipped)
            .ok_or_else(|| refused("a block past the row"))?;
        Ok(MetalView::new(&self.table, at + skipped, length)?)
    }

    /// **`seat`'s promise is `blocks`, here and in the shared pool's `granted`** (in positions, as AMD's promise writes
    /// it): every shared road reads a seat's promise there (`fill_ahead`'s promised seats, `spill_ahead`'s idle ones,
    /// the spill order's live class), so a promise this pool alone knows reads as an idle seat on all of them.
    fn set_promise(&mut self, seat: usize, blocks: usize) {
        if self.laned() {
            self.sync_grants(seat);
            return;
        }
        if let Some(promise) = self.promised.get_mut(seat) {
            *promise = blocks;
        }
        if let Some(granted) = self
            .shared
            .as_mut()
            .and_then(|shared| shared.granted.get_mut(seat))
        {
            *granted = blocks * CACHE_BLOCK_POSITIONS as usize;
        }
    }

    /// **`seat`'s promise as the table holds it, every lane's** (a pool of lanes): the seat's blocks the sum of its lanes'
    /// promises, each region's grant its own lane's positions, so every shared road reads a lane's promise as a seat's.
    /// A pool of one lane: the promise this pool holds, written into the grants again ([`Self::set_promise`]).
    fn sync_grants(&mut self, seat: usize) {
        if !self.laned() {
            let blocks = self.promised.get(seat).copied().unwrap_or(0);
            self.set_promise(seat, blocks);
            return;
        }
        let Some(shared) = self.shared.as_mut() else {
            return;
        };
        let tenta_pool_runtime::SeatPool {
            table,
            lanes,
            granted,
            ..
        } = shared;
        let tenta_cache::kv_table::KvTable::Whole(table) = table else {
            return;
        };
        let mut total = 0;
        for (region, _) in lanes.lane_regions(seat) {
            let promised = table.promised(region).unwrap_or(0);
            total += promised;
            if let Some(grant) = granted.get_mut(region) {
                *grant = promised * CACHE_BLOCK_POSITIONS as usize;
            }
        }
        if let Some(promise) = self.promised.get_mut(seat) {
            *promise = total;
        }
    }

    /// **Promises `seat` room for `positions`, or answers the shortfall** (`Some((wanted, room))`);
    /// zero drops the promise.
    pub(crate) fn reserve(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        self.admit(seat)?;
        if positions != 0 {
            self.mark_live(seat);
        }
        if self.laned() {
            return self.reserve_lanes(seat, positions);
        }
        let before = self.promised.get(seat).copied().unwrap_or(0);
        let shortfall = tenta_schedule::seat::shortfall(self.map_mut().reserve(seat, positions))
            .map_err(refused)?;
        if let Some((wanted, room)) = shortfall {
            self.note_room_short(wanted, room);
            return Ok(shortfall);
        }
        let block = CACHE_BLOCK_POSITIONS as usize;
        let needed = positions.div_ceil(block).min(self.window / block);
        self.set_promise(seat, needed);
        // a promise kept or made smaller is never refused: the hold is stated again for what it now is
        if needed <= before {
            let _ = self.hold_promises();
            return Ok(None);
        }
        // **The promise is held in the device's ledger** (the memory plan's A12): the bytes the promises may still map are
        // no other workspace's to take, so a promised growth never comes back short because another model mapped first; a
        // hold the ledger refuses takes the promise back and answers the shortfall in blocks
        if let Err(short) = self.hold_promises() {
            self.map_mut()
                .reserve(seat, before * block)
                .map_err(refused)?;
            self.set_promise(seat, before);
            let _ = self.hold_promises();
            // a promise the device's room does not hold is a map the device cannot give: the budget is told, as for
            // a refused map, so the pool's limit shows what the device has
            if short.why == tenta_cache::one_budget::ShortOf::Room {
                self.refuse_promise_for_room(&short);
            }
            let block_bytes = self
                .budget
                .as_ref()
                .map_or(1, |budget| budget.block_bytes.max(1));
            return Ok(Some((
                usize::try_from(short.asked.div_ceil(block_bytes)).unwrap_or(usize::MAX),
                usize::try_from(short.free / block_bytes).unwrap_or(usize::MAX),
            )));
        }
        Ok(None)
    }

    // ---- a seat of several lanes (Gemma 4's ring lanes, ADR-0069 amendment of 2026-12-05) ------------------------

    /// **Whether the pool is laid out by several lanes** (a seat `L` regions of the table): Gemma 4's ring lanes. Every
    /// other pool is one lane, a seat its region, and every road below is what it was.
    pub(crate) fn laned(&self) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|shared| shared.lanes.lanes() > 1)
    }

    /// **Cuts the rings again for the prompt word `word`** (decision 4: `W`, the policy's prefill chunk, named at the
    /// seal after the pool was cut for the widest pass): refused by name for a word a ring cannot be cut for, and while
    /// any seat holds or is promised a block; nothing on a pool of one lane.
    ///
    /// # Errors
    /// [`tenta_pool_runtime::RING_WORD_REFUSED`], or a seat that holds blocks.
    pub(crate) fn set_ring_word(
        &mut self,
        lanes: &tenta_pool_runtime::KvLanes,
        word: usize,
    ) -> AppleResult<()> {
        if !self.laned() {
            return Ok(());
        }
        let word = tenta_pool_runtime::ring_word_rows(
            lanes.lanes().len(),
            word,
            crate::placement::METAL_PROMPT_PASS as usize,
        )
        .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
        if (0..self.seats()).any(|seat| self.held_blocks(seat) != 0)
            || self.promised.iter().any(|promise| *promise != 0)
        {
            return Err(AppleRefusal::NotComputed(
                "a ring pool's prompt word is cut before any seat holds a block".to_owned(),
            ));
        }
        let mut laid = tenta_pool_runtime::SeatLanes::of(
            lanes,
            CACHE_BLOCK_POSITIONS as usize,
            self.seats(),
            word,
        )
        .ok_or(AppleRefusal::OutOfRange)?;
        // **a lone prompt's pipelined passes are one wide run** (the wide word, 2026-12-08): the passes on the device and
        // the one being mapped read at once, so its rings are promised for all of them ([`Self::ring_pipeline`])
        laid.widen(crate::engine::PIPELINED_PROMPT_PASSES * word);
        self.shared_mut().lay_lanes(laid).map_err(refused)
    }

    /// **`W`, the rows of one seat's prompt word the rings are cut for** (decision 4); zero on a pool of one lane.
    pub(crate) fn ring_word(&self) -> usize {
        self.shared().lanes.word_rows()
    }

    /// The table and the seats' lanes over it, to borrow together.
    fn table_and_lanes(&mut self) -> (&mut BlockTable, &mut tenta_pool_runtime::SeatLanes) {
        let tenta_pool_runtime::SeatPool { table, lanes, .. } = self.shared_mut();
        match table {
            tenta_cache::kv_table::KvTable::Whole(table) => (table, lanes),
            tenta_cache::kv_table::KvTable::Sliced { .. } => {
                unreachable!("this device cuts only whole pools")
            }
        }
    }

    /// **[`Self::reserve`] over a seat's lanes** (ADR-0055 by lane, decision 5): a full lane promised its whole reach, a
    /// ring its bound (`SeatLanes::reserve`, every lane at once, a refusal changing nothing); the seat's blocks and each
    /// region's grant read back from the table ([`Self::sync_grants`]), and the promise held in the device's ledger as a
    /// seat of one lane's is.
    fn reserve_lanes(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        let before = self.promised.get(seat).copied().unwrap_or(0);
        let before_reach = {
            let (table, lanes) = self.table_and_lanes();
            lanes.promised_reach(table, seat).map_err(refused)?
        };
        let shortfall = {
            let (table, lanes) = self.table_and_lanes();
            tenta_schedule::seat::shortfall(lanes.reserve(table, seat, positions))
                .map_err(refused)?
        };
        if let Some((wanted, room)) = shortfall {
            self.note_room_short(wanted, room);
            return Ok(shortfall);
        }
        self.sync_grants(seat);
        let needed = self.promised.get(seat).copied().unwrap_or(0);
        if needed <= before {
            let _ = self.hold_promises();
            return Ok(None);
        }
        if let Err(short) = self.hold_promises() {
            {
                let (table, lanes) = self.table_and_lanes();
                lanes.reserve(table, seat, before_reach).map_err(refused)?;
            }
            self.sync_grants(seat);
            let _ = self.hold_promises();
            if short.why == tenta_cache::one_budget::ShortOf::Room {
                self.refuse_promise_for_room(&short);
            }
            let block_bytes = self
                .budget
                .as_ref()
                .map_or(1, |budget| budget.block_bytes.max(1));
            return Ok(Some((
                usize::try_from(short.asked.div_ceil(block_bytes)).unwrap_or(usize::MAX),
                usize::try_from(short.free / block_bytes).unwrap_or(usize::MAX),
            )));
        }
        Ok(None)
    }

    /// **The regions of the seats `given`** (every lane of each), each seat admitted.
    fn given_regions(&self, given: &[usize]) -> AppleResult<Vec<usize>> {
        let mut regions = Vec::new();
        for &seat in given {
            self.admit(seat)?;
            regions.extend(
                self.shared()
                    .lanes
                    .lane_regions(seat)
                    .into_iter()
                    .map(|(region, _)| region),
            );
        }
        Ok(regions)
    }

    /// **Each seat's reach as its lanes' regions reach it** (`(region, positions from the lane's first position)`), the
    /// one form the table's trials take: a seat of one lane is its own region at its own reach. A lane's first position
    /// is its origin's; a seat of ring lanes that holds nothing is read from the heads an image of its reach claims
    /// (`SeatLanes::image_heads`: zero for a pass from zero inside the window, a ring's window for an import).
    fn region_reaches(&self, reaches: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let lanes = &self.shared().lanes;
        let block = CACHE_BLOCK_POSITIONS as usize;
        reaches
            .iter()
            .flat_map(|&(seat, positions)| {
                let heads = (lanes.lanes() > 1 && self.held_blocks(seat) == 0)
                    .then(|| lanes.image_heads(positions));
                lanes.lane_regions(seat).into_iter().enumerate().map(
                    move |(lane, (region, first))| {
                        let first = heads
                            .as_ref()
                            .and_then(|heads| heads.get(lane))
                            .map_or(first, |head| head * block);
                        (region, positions.saturating_sub(first))
                    },
                )
            })
            .collect()
    }

    /// **`seat` stands at `first` for a step** (a step at or below what it holds; a step past it is refused before): a
    /// pool of one lane records it ([`Self::set_held`]). Over ring lanes (decision 6) a step at zero starts the seat
    /// again (every lane cut to zero, or released whole with its promise kept, its chain count forgotten), and a step
    /// inside what the seat holds is refused by name where a ring dropped the window it reads.
    ///
    /// # Errors
    /// A ring seat at a position whose window its rings dropped; the table's refusal of the restart.
    pub(crate) fn step_at(&mut self, seat: usize, first: usize) -> AppleResult<()> {
        if !self.laned() {
            self.set_held(seat, first);
            return Ok(());
        }
        if first == 0 {
            if self.held_blocks(seat) != 0 {
                self.rewind_lanes(seat, 0)?;
            }
            self.rings.forget(seat);
            self.set_held(seat, 0);
            return Ok(());
        }
        if !self.stands_at(seat, first) {
            return Err(AppleRefusal::NotComputed(format!(
                "{RING_DROPPED}: position {first}"
            )));
        }
        self.set_held(seat, first);
        Ok(())
    }

    /// **What a pass of `runs` `(seat, first, rows)` over ring lanes must satisfy before anything moves** (decisions 3, 4
    /// and 6): no ring fault, every run standing where its rings hold its window, and no run wider than the word the rings
    /// are bound for. Nothing on a pool of one lane.
    ///
    /// # Errors
    /// [`RING_FAULT`], [`RING_DROPPED`], or [`RING_RUN_PAST_WORD`], by name.
    pub(crate) fn admit_ring_runs(
        &self,
        runs: impl Iterator<Item = (usize, usize, usize)>,
    ) -> AppleResult<()> {
        if !self.laned() {
            return Ok(());
        }
        self.ring_fault()?;
        let word = self.ring_word();
        for (seat, first, rows) in runs {
            if first != 0 && !self.stands_at(seat, first) {
                return Err(AppleRefusal::NotComputed(format!(
                    "{RING_DROPPED}: position {first}"
                )));
            }
            if rows > word {
                return Err(AppleRefusal::NotComputed(format!(
                    "{RING_RUN_PAST_WORD}: {rows} rows past {word}"
                )));
            }
        }
        Ok(())
    }

    /// **Whether `seat` can stand at `position`** (decision 6: every ring holds the tile a step there reads from);
    /// always on a pool of one lane.
    pub(crate) fn stands_at(&self, seat: usize, position: usize) -> bool {
        self.shared().lanes.stands_at(seat, position)
    }

    /// **The bytes of lane `lane`'s row of `seat` the kernels read**, by absolute position (entry `p / 16` names position
    /// `p`'s block). Lane 0 of a pool of one lane is [`Self::row`].
    pub(crate) fn lane_row(&self, seat: usize, lane: usize) -> AppleResult<MetalView<'_>> {
        if !self.laned() {
            return self.row(seat);
        }
        self.admit(seat)?;
        let region = self.shared().lanes.region(seat, lane);
        // a full lane past the device is read through the stream window's tables (`crate::kv_stream`), never its row
        if self.region_blocks_on_disk(region) > 0 {
            return Err(step_on_disk(seat));
        }
        let at = self.map().row_offset_bytes(region).map_err(refused)?;
        Ok(MetalView::new(
            &self.table,
            at,
            self.map().row_entries() * 4,
        )?)
    }

    /// **The refusal of a road that reads a seat of ring lanes as one row** (a block list, a stream plan, a seat image):
    /// the seat is read lane by lane, its images by [`Self::image_blocks`] and [`Self::claim_image`].
    fn refuse_lanes(&self) -> AppleResult<()> {
        if self.laned() {
            return Err(AppleRefusal::NotComputed(RING_SEAT_ONE_ROW.to_owned()));
        }
        Ok(())
    }

    /// **The refusal of every step after a ring's head failed to drop after a pass that ran** (decision 3): the device's
    /// table rows may no longer be the host's; `None` while none failed.
    pub(crate) fn ring_fault(&self) -> AppleResult<()> {
        match self.rings.fault() {
            Some(fault) => Err(AppleRefusal::NotComputed(format!("{RING_FAULT}: {fault}"))),
            None => Ok(()),
        }
    }

    /// **The marks of a pass's runs `(seat, next)`** (`next` the first row of the pass after it,
    /// `tenta_pool_runtime::next_pass_first`), taken as the pass is put to the device; none on a pool of one lane. A
    /// test's kept seat takes none.
    pub(crate) fn take_marks(
        &mut self,
        runs: impl Iterator<Item = (usize, usize)>,
    ) -> Vec<tenta_pool_runtime::LaneMark> {
        #[cfg(test)]
        let kept = self.kept_heads.clone();
        #[cfg(test)]
        let runs = runs.filter(move |(seat, _)| !kept.get(*seat).copied().unwrap_or(false));
        let lanes = &mut self.shared_mut().lanes;
        tenta_pool_runtime::RingMarks::take(lanes, runs)
    }

    /// **Drops the rings of passes that ran to their `marks`** (`RingMarks::commit`) and writes every row the drops moved
    /// into the kernels' table, before any pass reads the lanes at their new origins; called only where no pass in flight
    /// reads a row a drop moves. A failure is kept as the ring fault ([`Self::ring_fault`]), never the passes' answer: the
    /// passes ran.
    pub(crate) fn commit_marks(&mut self, marks: Vec<tenta_pool_runtime::LaneMark>) {
        if marks.is_empty() {
            return;
        }
        let committed = {
            let Some(shared) = self.shared.as_mut() else {
                return;
            };
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = shared;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return;
            };
            self.rings.commit(lanes, table, marks)
        };
        let sent = committed.and_then(|rows| {
            for row in rows {
                if let Some(bytes) = row.to_send() {
                    self.send(row.at(), bytes)
                        .map_err(|error| std::io::Error::other(error.to_string()))?;
                }
            }
            Ok(())
        });
        match sent {
            Ok(()) => {
                // blocks the drops gave back lower what the promises may still map
                let _ = self.hold_promises();
            }
            Err(error) => self.rings.fault_with(&error),
        }
    }

    /// **Whether a chained round over `seats` waits for its chain to drain** (decision 4: a ring breaks its chain every
    /// `RING_CHAIN` chained steps); never on a pool of one lane.
    pub(crate) fn chain_refused(&self, seats: impl Iterator<Item = usize>) -> bool {
        self.rings.chain_refused(&self.shared().lanes, seats)
    }

    /// **A chained round over `seats` is on the device with its `marks`**, kept with it until the chain drains.
    pub(crate) fn chain_submitted(
        &mut self,
        marks: Vec<tenta_pool_runtime::LaneMark>,
        seats: impl Iterator<Item = usize>,
    ) {
        self.rings.submitted(marks, seats);
    }

    /// **The oldest chained round completed** (`completed`) or did not; nothing is committed before the chain drains.
    pub(crate) fn chain_completed(&mut self, completed: bool) {
        let _none = self.rings.completed(completed, false);
    }

    /// **Each run `(seat, rows, kind)` of a pass has its seat's rings promised for the run's word** (the shared
    /// `SeatLanes::words_of_runs`, AMD's mechanism of 3c2d4c1a5, NVIDIA's `word_runs`): a decode run (a decode row, a verify
    /// run, a chained round's row) lowers a seat's ring promise to the decode bound once its rings' heads dropped there, a
    /// prompt run wider than the decode word asks the prompt word's promise back. Asked for every run
    /// of a pass before any block is written, backed or mapped (`DenseEngine::admit_pass`, which every pass and chained
    /// round goes through), so a decoding seat leaves its dead ring room to the other seats. A raise the table refuses
    /// is the pass's ordinary `BUSY` ([`AppleRefusal::RoomShort`]) with every seat's words and promise as they were; a
    /// lowering is never refused. Nothing on a pool of one lane.
    ///
    /// **A pipelined prompt's seat is left out** ([`Self::ring_pipeline`]): its rings were promised for the wide word
    /// before its first pass, and each of its passes is one chunk of the prompt word, whose own word would lower the
    /// promise once the rings held no more than that word's bound (`word_of_run` lowers toward a prompt word as it does
    /// toward the decode word) while the passes still on the device have not dropped their heads, so the next pass
    /// would map past its promise. Its word is the pipeline's alone, lowered once it ended
    /// ([`Self::ring_pipeline_ended`]).
    ///
    /// # Errors
    /// A raised promise the pool cannot give now (`BUSY`), or the table's refusal of a seat, by name.
    pub(crate) fn ring_runs(&mut self, runs: &[(usize, usize, RunKind)]) -> AppleResult<()> {
        if self.pipelined.is_none() {
            return self.lane_words(runs);
        }
        let runs: Vec<(usize, usize, RunKind)> = runs
            .iter()
            .copied()
            .filter(|&(seat, ..)| Some(seat) != self.pipelined)
            .collect();
        self.lane_words(&runs)
    }

    /// **[`Self::ring_runs`], the blocks a refused raise lacks answered** (`(wanted, room)`, as [`Self::reserve`] answers a
    /// promise's) instead of its `BUSY`: what the engine grows the caches by before it asks again.
    ///
    /// # Errors
    /// The table's refusal of a seat, by name.
    pub(crate) fn ring_shortfall(
        &mut self,
        runs: &[(usize, usize, RunKind)],
    ) -> AppleResult<Option<(usize, usize)>> {
        let runs: Vec<(usize, usize, RunKind)> = runs
            .iter()
            .copied()
            .filter(|&(seat, ..)| Some(seat) != self.pipelined)
            .collect();
        match self.word_lanes(&runs) {
            Ok(()) => Ok(None),
            Err(tenta_cache::CapacityRefusal::PoolExhausted { wanted, free }) => {
                Ok(Some((wanted, free)))
            }
            Err(refusal) => Err(refused(refusal)),
        }
    }

    /// `SeatLanes::words_of_runs` over `runs`, the table's own refusal; nothing on a pool of one lane or for no run.
    fn word_lanes(&mut self, runs: &[(usize, usize, RunKind)]) -> tenta_cache::CapacityResult<()> {
        if !self.laned() || runs.is_empty() {
            return Ok(());
        }
        let (table, lanes) = self.table_and_lanes();
        lanes.words_of_runs(table, runs)
    }

    /// **A pipelined prompt's seat has its rings promised for the wide word `rows`** before its first pass is on the
    /// device (the passes on the device and the one being mapped read at once), and is left out of [`Self::ring_runs`]
    /// until [`Self::ring_pipeline_ended`]. A raise the pool cannot promise is refused (`BUSY`) with the seat's promise as
    /// it was and the seat not marked: the prompt then runs its passes one at a time. Nothing on a pool of one lane.
    ///
    /// # Errors
    /// The pool short of the raised promise, by name.
    pub(crate) fn ring_pipeline(&mut self, seat: usize, rows: usize) -> AppleResult<()> {
        self.lane_words(&[(seat, rows, RunKind::Prompt)])?;
        if self.laned() {
            self.pipelined = Some(seat);
        }
        Ok(())
    }

    /// **A pipelined prompt ended, whatever its answer: its seat's rings promised for its own word `rows` again** (a
    /// lowering, never refused; left as it was where a ring still holds past that word's bound, which the seat's next run
    /// lowers), and the seat asked by [`Self::ring_runs`] again.
    pub(crate) fn ring_pipeline_ended(&mut self, seat: usize, rows: usize) {
        self.pipelined = None;
        let _ = self.lane_words(&[(seat, rows, RunKind::Prompt)]);
    }

    /// **`SeatLanes::words_of_runs` over `runs`**, every run's seat's grants written again: a refused raise is the
    /// table's `PoolExhausted` answered as the pool's ordinary `BUSY` ([`Self::claim_refusal`]), every other refusal by
    /// name. Nothing on a pool of one lane or for no run.
    fn lane_words(&mut self, runs: &[(usize, usize, RunKind)]) -> AppleResult<()> {
        if !self.laned() || runs.is_empty() {
            return Ok(());
        }
        match self.word_lanes(runs) {
            Ok(()) => {}
            Err(refusal @ tenta_cache::CapacityRefusal::PoolExhausted { .. }) => {
                let (seat, rows, _) = runs[0];
                let region = self.shared().lanes.region(seat, 0);
                return Err(self.claim_refusal(region, rows, refusal));
            }
            Err(refusal) => return Err(refused(refusal)),
        }
        for &(seat, ..) in runs {
            self.sync_grants(seat);
        }
        Ok(())
    }

    /// **The passes that follow keep their marks in the pipelined prompt's queue** (`defer`) or commit them as they run:
    /// a pipelined prompt's deciding pass runs while a pass before it may still fail, and a ring cannot rise again once
    /// dropped, so its marks commit only after every pass before it completed ([`Self::prompt_completed`]).
    pub(crate) fn defer_marks(&mut self, defer: bool) {
        self.deferring = defer;
    }

    /// The passes whose marks wait in the pipelined prompt's queue.
    pub(crate) fn prompt_marks_queued(&self) -> usize {
        self.prompt_marks.len()
    }

    /// Whether a pass's marks wait in the pipelined prompt's queue ([`Self::defer_marks`]).
    pub(crate) fn defers_marks(&self) -> bool {
        self.deferring
    }

    /// **A pipelined prompt's pass is on the device with its `marks`** ([`Self::prompt_completed`] commits them).
    pub(crate) fn prompt_submitted(&mut self, marks: Vec<tenta_pool_runtime::LaneMark>) {
        self.prompt_marks.push_back(marks);
    }

    /// **The oldest pipelined prompt pass completed** (`completed`) or did not. A pass that completed drops its seat's
    /// rings to where the pass after it reads (decision 3), before any later pass maps: the passes run in the queue's
    /// order, so a block it frees is written only by a pass enqueued after this commit, which runs after every pass still
    /// on the device read it; the kernel rows stand by absolute position, so the one change a pass in flight can read is
    /// the fill below the new origin, which names live blocks (masked positions, exact zeros). A pass that did not
    /// complete commits nothing.
    pub(crate) fn prompt_completed(&mut self, completed: bool) {
        if let Some(marks) = self.prompt_marks.pop_front()
            && completed
        {
            self.commit_marks(marks);
        }
    }

    /// **Every chained round has completed**: the marks of the rounds that completed are committed
    /// ([`Self::commit_marks`]).
    pub(crate) fn chains_drained(&mut self) {
        if self.rings.chained() == 0 {
            return;
        }
        let marks = self.rings.completed(true, true);
        self.commit_marks(marks);
    }

    /// Tests: **`seat`'s rings never drop their heads** (every lane keeps every block from its origin, zero): the
    /// reference a ring seat's bits are held against.
    #[cfg(test)]
    pub(crate) fn keep_heads(&mut self, seat: usize) {
        if let Some(kept) = self.kept_heads.get_mut(seat) {
            *kept = true;
        }
    }

    /// Tests: **the entries of lane `lane`'s row of `seat` as the kernels read them** (by absolute position).
    #[cfg(test)]
    pub(crate) fn device_row(&self, seat: usize, lane: usize) -> Vec<u32> {
        let region = self.shared().lanes.region(seat, lane);
        let at = self.map().row_offset_bytes(region).expect("a region");
        let bytes = &self.table.as_bytes()[at..at + self.map().row_entries() * 4];
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// Tests: the block lane `lane` of `seat` holds at its `index`-th entry from its origin.
    #[cfg(test)]
    pub(crate) fn lane_block(&self, seat: usize, lane: usize, index: usize) -> Option<u32> {
        let region = self.shared().lanes.region(seat, lane);
        self.map().mapped(region, index).ok().flatten()
    }

    /// Tests: the blocks lane `lane` of `seat` dropped (its origin).
    #[cfg(test)]
    pub(crate) fn lane_origin(&self, seat: usize, lane: usize) -> usize {
        self.shared().lanes.origin(seat, lane)
    }

    /// **The blocks an image of `seat`'s `[0, end)` holds over its lanes** (ADR-0013 amendment of 2026-12-05, ring
    /// images): lane by lane, each lane's blocks from the head a step at `end` reads it from through the block `end` ends
    /// in (`SeatLanes::image_heads`, the order `SeatLanes::image_runs` reads them in; a read, nothing mapped); a lane that
    /// dropped past its head, or holds short of `end`, is refused. A pool of one lane: the seat's first `end / 16` blocks
    /// ([`Self::mapped_blocks`]), as before.
    pub(crate) fn image_blocks(&self, seat: usize, end: usize) -> AppleResult<Vec<u32>> {
        self.admit(seat)?;
        if !self.laned() {
            return self.mapped_blocks(seat, end / CACHE_BLOCK_POSITIONS as usize);
        }
        let lanes = &self.shared().lanes;
        let map = self.map();
        let blocks = end.div_ceil(CACHE_BLOCK_POSITIONS as usize);
        let mut image = Vec::with_capacity(lanes.image_blocks(end));
        for (lane, head) in lanes.image_heads(end).into_iter().enumerate() {
            let (region, origin) = (lanes.region(seat, lane), lanes.origin(seat, lane));
            if head < origin {
                return Err(AppleRefusal::NotComputed(format!(
                    "{RING_DROPPED}: an image to position {end}"
                )));
            }
            for block in head..blocks {
                image.push(
                    map.mapped(region, block - origin)
                        .map_err(refused)?
                        .ok_or_else(|| refused("a block of this seat's image is not mapped"))?,
                );
            }
        }
        // never a block on the key/value disk tier (a full lane past the device): such a seat moves as no image
        self.refuse_on_disk(seat, &image)?;
        Ok(image)
    }

    /// **Maps the empty `seat` for an image of `[0, end)` over its lanes and answers the blocks the image's bytes land in**,
    /// in the order [`Self::image_blocks`] reads them (`SeatLanes::image_runs`, a claim: every lane's head becomes its
    /// origin and every lane is mapped through `end` at once, a refusal mapping nothing); the rows are written into the
    /// kernels' table. A pool of one lane: the seat mapped through `end` and its blocks, as an import did.
    pub(crate) fn claim_image(&mut self, seat: usize, end: usize) -> AppleResult<Vec<u32>> {
        self.admit(seat)?;
        if !self.laned() {
            self.map_through(seat, end)?;
            return self.mapped_blocks(seat, end / CACHE_BLOCK_POSITIONS as usize);
        }
        let (rows, runs) = {
            let (table, lanes) = self.table_and_lanes();
            lanes.image_runs(table, seat, end, true).map_err(refused)?
        };
        self.mark_live(seat);
        for row in rows {
            if let Some(bytes) = row.to_send() {
                self.send(row.at(), bytes)?;
            }
        }
        let _ = self.hold_promises();
        Ok(expand_runs(&runs))
    }

    /// **The blocks an image of a seat standing at `end` holds**: over ring lanes every lane's blocks from its head
    /// (`SeatLanes::image_blocks`); over one lane `end`'s whole blocks.
    pub(crate) fn image_block_count(&self, end: usize) -> usize {
        if self.laned() {
            self.shared().lanes.image_blocks(end)
        } else {
            end / CACHE_BLOCK_POSITIONS as usize
        }
    }

    /// **A promise whose hold the device's room refused** (the ledger's [`tenta_cache::one_budget::ShortOf::Room`]
    /// shortfall of [`Self::hold_promises`]): the budget is told, as for a refused map, so the pool's limit shows what the
    /// device has, and group 39 says the reservation is short of the device's live room (`records-short bytes=<N>
    /// need=room`, ADR-0013 amendment of 2026-12-05), written after the refused map's own.
    ///
    /// **Told what the device can still give the budget** ([`Self::gives_the_budget`], as [`Self::short`] tells it):
    /// the shortfall's own `free` has every pool account's hold ahead taken off, and those holds lie inside `P`, so
    /// passing it would cut `P_effective` by them and refuse their accounts what was promised to them, and the next
    /// recovery would give it back.
    fn refuse_promise_for_room(&mut self, short: &tenta_cache::one_budget::Shortfall) {
        let gives = self.gives_the_budget(0, || short.free);
        let _ = self.refuse_map(short.asked, gives);
        crate::reason::note(
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            &format!(
                "records-short bytes={} need=room",
                short.asked.saturating_sub(short.free).max(1)
            ),
        );
    }

    /// **A reservation short of what the pool's limit gives, where the device's live room cut that limit**: the blocks
    /// `P_effective` lost to refused maps (`pool_shrunk`) would have held the `wanted - room` blocks short, so the
    /// reservation is short of the device's room (memory held outside this process), not of the budget's arithmetic;
    /// group 39 says so, `records-short bytes=<N> need=room` (ADR-0013 amendment of 2026-12-05), and the host waits for
    /// that room instead of answering never fits. A short the budget itself makes writes nothing here.
    fn note_room_short(&self, wanted: usize, room: usize) {
        let Some(budget) = &self.budget else {
            return;
        };
        let block_bytes = budget.block_bytes.max(1);
        let short_bytes = (wanted.saturating_sub(room) as u64).saturating_mul(block_bytes);
        let shrunk = budget.ledger.pool_shrunk();
        if short_bytes > 0 && short_bytes <= shrunk {
            crate::reason::note(
                tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
                &format!("records-short bytes={short_bytes} need=room"),
            );
        }
    }

    /// **Holds ahead in the device's ledger the bytes the promises may still map** (`OneBudget(P)` over a pool of cache
    /// blocks; nothing elsewhere): blocks are handed out lowest first, so the promises reach at most the blocks in use and
    /// every promised block not yet held; what of that lies past the blocks the cache buffers are cut for is what the pool
    /// may still grow into ([`tenta_cache::device_ledger::Account::hold_ahead`], a set, not an add).
    ///
    /// # Errors
    /// The ledger's shortfall when a larger hold does not fit; the hold is unchanged.
    pub(crate) fn hold_promises(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        let Some(budget) = self.budget.as_ref().filter(|budget| budget.block_bytes > 0) else {
            return Ok(());
        };
        // stated again when a backing gives the table back ([`Self::return_shared`])
        if self.shared.is_none() {
            return Ok(());
        }
        // distinct blocks: a prefix several seats map is one block of the pool
        let used = self.map().blocks_in_use();
        let unheld: usize = self
            .promised
            .iter()
            .enumerate()
            .map(|(seat, promise)| promise.saturating_sub(self.held_blocks(seat)))
            .sum();
        // **the store's part of a promise is not the card's** (ADR-0069 B3): the table promises the one tiered region
        // over the card's free blocks and the key/value disk store's free slots together (decision 9: every other region
        // from the card alone), and what the store makes good is spilled there by the room road, so only the rest of
        // that region's promise is held on the card. **The table's own figures** (`BlockTable::tier_gives`, never this
        // pool's arithmetic): of the tiered region's unmapped promise the store takes `store`, the rest (what its floor
        // lacks on the card, and what the store's free slots cannot take) is the card's; `gives` its sole-held card
        // blocks above the floor, which spill for another region as an idle row's do
        let (_, tiered, giving) = self.map().tier_gives();
        let store_free = self.map().store_free();
        let unheld = unheld.saturating_sub(tiered);
        // **and an idle row's blocks spill to the store for a promise** (decision 9: the table counts the blocks an
        // unpromised row alone holds on the card as far as the store has free slots for them), so they leave the
        // blocks in use before the promise maps (the tiered seat's own excluded: its promise is not 0)
        // (the table's regions: a seat of lanes spills by its lanes' rows)
        let idle: Vec<(usize, usize)> = (0..self.held.len())
            .filter(|&seat| self.promised.get(seat).is_some_and(|promise| *promise == 0))
            .flat_map(|seat| self.seat_regions(seat))
            .map(|region| (region, tenta_schedule::seat::held_by(self.map(), region)))
            .filter(|&(_, held)| held > 0)
            .collect();
        let spills = if unheld == 0 || (idle.is_empty() && giving == 0) {
            0
        } else {
            self.map()
                .spillable(&idle)
                .unwrap_or(0)
                .saturating_add(giving)
                .min(store_free.saturating_sub(tiered))
                .min(unheld)
        };
        let unmapped = used
            .saturating_sub(spills)
            .saturating_add(unheld)
            .saturating_sub(self.committed_blocks());
        // what cutting the caches for those blocks will be charged: each buffer in whole pages, as the growth's own
        // request is (the blocks' bytes alone fall short of it where a block is not whole pages, and a second pool
        // could then take the difference)
        let grown = match unmapped {
            0 => 0,
            blocks => self
                .cache_bytes_at(
                    self.committed_blocks().saturating_add(blocks),
                    budget.cache_buffers,
                    budget.ledger.granule(),
                )
                .map_or_else(
                    |_| (blocks as u64).saturating_mul(budget.block_bytes),
                    |charged| charged.saturating_sub(budget.caches),
                ),
        };
        budget.ledger.hold_ahead(grown)
    }

    /// Tests: the bytes the device's ledger holds ahead for this pool's promises, under `OneBudget(P)`.
    #[cfg(test)]
    pub(crate) fn held_ahead(&self) -> Option<u64> {
        self.budget
            .as_ref()
            .map(|budget| budget.ledger.held_ahead())
    }

    /// **Gives back what `seat` holds above `positions`**, answering the blocks returned.
    pub(crate) fn truncate(&mut self, seat: usize, positions: usize) -> AppleResult<usize> {
        self.admit(seat)?;
        if self.laned() {
            return self.rewind_lanes(seat, positions);
        }
        let (row, returned) = self
            .map_mut()
            .truncate_and_row(seat, positions)
            .map_err(refused)?;
        if let Some(bytes) = row.to_send() {
            self.send(row.at(), bytes)?;
        }
        let kept = self.held(seat).min(positions);
        self.set_held(seat, kept);
        // blocks given back lower what the promises may still map
        let _ = self.hold_promises();
        Ok(returned)
    }

    /// **[`Self::truncate`] over a seat's lanes** (`SeatLanes::rewind`): every lane cut to `positions` where the seat can
    /// stand there, otherwise the seat released whole, its promise kept, so it holds nothing and its next step begins at
    /// position zero (decision 6). The rows the cut moved are sent; a cut to zero forgets the seat's chain count.
    fn rewind_lanes(&mut self, seat: usize, positions: usize) -> AppleResult<usize> {
        let (rewound, rows, returned) = {
            let (table, lanes) = self.table_and_lanes();
            lanes.rewind(table, seat, positions).map_err(refused)?
        };
        for row in rows {
            if let Some(bytes) = row.to_send() {
                self.send(row.at(), bytes)?;
            }
        }
        let kept = match rewound {
            tenta_pool_runtime::Rewound::Kept => self.held(seat).min(positions),
            tenta_pool_runtime::Rewound::Released => 0,
        };
        if kept == 0 {
            self.rings.forget(seat);
        }
        self.set_held(seat, kept);
        self.sync_grants(seat);
        let _ = self.hold_promises();
        Ok(returned)
    }

    /// **Gives `seat` back whole**: every block it holds and every block it was promised.
    pub(crate) fn release(&mut self, seat: usize) -> AppleResult<()> {
        if self.laned() {
            self.admit(seat)?;
            let (rows, _) = {
                let (table, lanes) = self.table_and_lanes();
                lanes.release(table, seat).map_err(refused)?
            };
            let mut sent = Ok(());
            for row in rows {
                if let Some(bytes) = row.to_send() {
                    sent = sent.and(self.send(row.at(), bytes));
                }
            }
            self.rings.forget(seat);
            self.set_held(seat, 0);
            self.sync_grants(seat);
            let _ = self.hold_promises();
            if let Some(slot) = self.occupancy.get_mut(seat) {
                *slot = u64::MAX;
            }
            return sent;
        }
        let gave_back = self.truncate(seat, 0).map(|_| ());
        let released = self.reserve(seat, 0).map(|_| ());
        // A released seat has run no step for whoever takes it next.
        if let Some(slot) = self.occupancy.get_mut(seat) {
            *slot = u64::MAX;
        }
        gave_back.and(released)
    }

    /// The device time `seat`'s last step took, in nanoseconds, or `u64::MAX` before its first.
    pub(crate) fn occupancy(&self, seat: usize) -> u64 {
        self.occupancy.get(seat).copied().unwrap_or(u64::MAX)
    }

    /// Records the device time of `seat`'s last step, summed over its command buffers.
    pub(crate) fn set_occupancy(&mut self, seat: usize, gpu_seconds: f64) {
        if let Some(slot) = self.occupancy.get_mut(seat) {
            let nanos = (gpu_seconds * 1e9).round();
            *slot = if nanos.is_finite() && nanos >= 0.0 && nanos < (u64::MAX - 1) as f64 {
                nanos as u64
            } else {
                u64::MAX - 1
            };
        }
    }

    // ---- prefix blocks shared between seats (ABI 26 group 28, ADR-0052) --------------------------

    /// **Takes a prefix handle's reference on `seat`'s first `positions` positions**, a positive
    /// whole number of blocks the seat holds, and answers the physical blocks in order. They are
    /// frozen in the seat from here on: no pass of this pool's seats writes below them again.
    pub(crate) fn share(&mut self, seat: usize, positions: usize) -> AppleResult<Vec<u32>> {
        self.admit(seat)?;
        let block = CACHE_BLOCK_POSITIONS as usize;
        if positions == 0 || !positions.is_multiple_of(block) {
            return Err(refused(
                "a published prefix is a positive whole number of cache blocks",
            ));
        }
        if self.laned() {
            // a handle at its own end (ABI 73) holds every block of the seat, so a seat whose full lane lies partly on
            // the disk tier publishes nothing, as a seat of one lane: the handle would name store ids, and it would keep
            // the seat's rings and card tail out of the next tiered request's room when the seat is released
            if self.body_on_disk(seat) {
                return Err(on_disk(seat));
            }
            // every lane's blocks from the head a step at `positions` reads
            let (table, lanes) = self.table_and_lanes();
            return lanes.share_lanes(table, seat, positions).map_err(refused);
        }
        // a prefix is never published over a block on the disk tier: its handle's reads would name a store id
        if self.map().store_slots() > 0 && positions / block <= self.held_blocks(seat) {
            self.mapped_blocks(seat, positions / block)?;
        }
        self.map_mut()
            .share(seat, positions / block)
            .map_err(refused)
    }

    /// **Maps a prefix handle's `blocks` as the beginning of the empty `seat`**, and sends its row.
    /// The seat stands at `blocks.len()` blocks, every one frozen; nothing is copied.
    pub(crate) fn adopt(&mut self, seat: usize, blocks: &[u32]) -> AppleResult<()> {
        let adopted = self.adopt_blocks(seat, blocks);
        // the blocks in use moved: the promises' hold is stated again
        let _ = self.hold_promises();
        adopted
    }

    /// **[`Self::adopt`] of a handle over `[0, end)`**: over ring lanes each lane's head becomes its origin and the lane
    /// adopts its part of `blocks` (`SeatLanes::adopt_lanes`, the handle `SeatLanes::share_lanes` took), so the seat
    /// stands at `end`; a pool of one lane adopts `blocks` as [`Self::adopt`] does.
    pub(crate) fn adopt_at(&mut self, seat: usize, end: usize, blocks: &[u32]) -> AppleResult<()> {
        if !self.laned() {
            return self.adopt(seat, blocks);
        }
        self.admit(seat)?;
        let rows = {
            let (table, lanes) = self.table_and_lanes();
            lanes
                .adopt_lanes(table, seat, end, blocks)
                .map_err(refused)?
        };
        self.mark_live(seat);
        let mut sent = Ok(());
        for row in rows {
            if let Some(bytes) = row.to_send() {
                sent = sent.and(self.send(row.at(), bytes));
            }
        }
        self.set_held(seat, end);
        let _ = self.hold_promises();
        sent
    }

    fn adopt_blocks(&mut self, seat: usize, blocks: &[u32]) -> AppleResult<()> {
        self.admit(seat)?;
        self.refuse_lanes()?;
        let row = self.map_mut().adopt(seat, blocks).map_err(refused)?;
        if let Some(bytes) = row.to_send() {
            self.send(row.at(), bytes)?;
        }
        self.set_held(seat, blocks.len() * CACHE_BLOCK_POSITIONS as usize);
        Ok(())
    }

    /// **Gives a prefix handle's references back**, answering how many blocks reached the free list
    /// (a block a seat still maps stays where it is).
    pub(crate) fn unshare(&mut self, blocks: &[u32]) -> AppleResult<usize> {
        let freed = self.unshare_blocks(blocks);
        let _ = self.hold_promises();
        freed
    }

    fn unshare_blocks(&mut self, blocks: &[u32]) -> AppleResult<usize> {
        self.map_mut().unshare(blocks).map_err(refused)
    }

    /// **The positions of `seat` no pass may write**: the frozen blocks a published or attached
    /// prefix holds.
    pub(crate) fn frozen_positions(&self, seat: usize) -> usize {
        if self.laned() {
            return self
                .shared()
                .lanes
                .frozen_end(self.map(), seat)
                .unwrap_or(0);
        }
        self.map().frozen_positions(seat).unwrap_or(0)
    }

    /// **How many of `blocks` a handle is the last holder of**, and how many of `seat`'s blocks the
    /// seat is: what a drop and a cut to nothing would free (`get_prefix_holding`).
    pub(crate) fn prefix_holding(&self, blocks: &[u32], seat: usize) -> (usize, usize) {
        let seat_holds = if self.laned() {
            self.shared().lanes.last_held(self.map(), seat).unwrap_or(0)
        } else {
            self.map().region_last_held(seat).unwrap_or(0)
        };
        (self.map().last_held_of(blocks), seat_holds)
    }

    /// **The physical blocks behind `seat`'s first `count` blocks**, in order: where an import
    /// writes the bytes it maps and where nothing is mapped is refused.
    ///
    /// **Never a block on the key/value disk tier** (the coordinator's rule of ADR-0069 B3): every reader and writer of
    /// a seat's body (groups 16, 30, 43 and 44: `seat_range_blocks`, `park_kv`, an import's check) reads the blocks
    /// here, so a seat with any entry at or past the store's base is refused by name ([`on_disk`]) and no store id
    /// reaches the cache buffers.
    pub(crate) fn mapped_blocks(&self, seat: usize, count: usize) -> AppleResult<Vec<u32>> {
        self.admit(seat)?;
        self.refuse_lanes()?;
        let blocks = (0..count)
            .map(|block| {
                self.map()
                    .mapped(seat, block)
                    .map_err(refused)?
                    .ok_or_else(|| refused("a block of this seat is not mapped"))
            })
            .collect::<AppleResult<Vec<u32>>>()?;
        self.refuse_on_disk(seat, &blocks)?;
        Ok(blocks)
    }

    /// Tests: the entries of `seat`'s row as the table holds them, store ids included (no reader's check).
    #[cfg(test)]
    pub(crate) fn row_entries(&self, seat: usize, count: usize) -> Vec<Option<u32>> {
        (0..count)
            .map(|block| self.map().mapped(seat, block).ok().flatten())
            .collect()
    }

    /// Tests: how many of the key/value disk store's slots hold no block (0 with no store).
    #[cfg(test)]
    pub(crate) fn store_free(&self) -> usize {
        self.map().store_free()
    }

    /// Tests: **how many blocks `seat` holds on the key/value disk tier** (entries at or past the store's base), every
    /// lane's on a pool of lanes; 0 on a pool without a store.
    #[cfg(test)]
    pub(crate) fn blocks_on_disk(&self, seat: usize) -> usize {
        self.seat_regions(seat)
            .into_iter()
            .map(|region| self.region_blocks_on_disk(region))
            .sum()
    }

    /// Tests: **each lane of `seat`, whether it is a ring and how many of its blocks lie on the key/value disk tier**
    /// (one lane, no ring, on a pool of one lane).
    #[cfg(test)]
    pub(crate) fn lanes_on_disk(&self, seat: usize) -> Vec<(bool, usize)> {
        let ring = |lane: usize| self.laned() && self.shared().lanes.window(lane).is_some();
        self.seat_regions(seat)
            .into_iter()
            .enumerate()
            .map(|(lane, region)| (ring(lane), self.region_blocks_on_disk(region)))
            .collect()
    }

    /// **The table's regions of `seat`**: its lanes' on a pool of lanes (in lane order), the seat itself otherwise.
    fn seat_regions(&self, seat: usize) -> Vec<usize> {
        if self.laned() {
            return self
                .shared()
                .lanes
                .lane_regions(seat)
                .into_iter()
                .map(|(region, _)| region)
                .collect();
        }
        vec![seat]
    }

    /// **How many blocks region `region` holds on the key/value disk tier** (entries at or past the store's base); 0 on a
    /// pool without a store.
    fn region_blocks_on_disk(&self, region: usize) -> usize {
        let map = self.map();
        if map.store_slots() == 0 {
            return 0;
        }
        (0..tenta_schedule::seat::held_by(map, region))
            .filter(|&block| {
                map.mapped(region, block)
                    .ok()
                    .flatten()
                    .is_some_and(|id| id >= map.store_base())
            })
            .count()
    }

    /// **Whether any block `seat` holds lies on the key/value disk tier** (an entry at or past the store's base; any
    /// lane's on a pool of lanes): such a seat moves as no image ([`on_disk`]); `false` on a pool without a store.
    pub(crate) fn body_on_disk(&self, seat: usize) -> bool {
        self.map().store_slots() > 0
            && self
                .seat_regions(seat)
                .into_iter()
                .any(|region| self.region_blocks_on_disk(region) > 0)
    }

    /// **Whether any block of `seat`'s lane `lane` lies on the key/value disk tier** (lane 0 of a pool of one lane is the
    /// seat): the lanes a pass streams (`crate::kv_stream::StreamedPass::of`). `false` on a pool without a store.
    pub(crate) fn lane_on_disk(&self, seat: usize, lane: usize) -> bool {
        self.lane_region(seat, lane)
            .is_some_and(|region| self.region_blocks_on_disk(region) > 0)
    }

    /// The table's region of `seat`'s lane `lane` (the seat itself for lane 0 of a pool of one lane); `None` past the
    /// lanes.
    fn lane_region(&self, seat: usize, lane: usize) -> Option<usize> {
        if self.laned() {
            let lanes = &self.shared().lanes;
            return (lane < lanes.lanes()).then(|| lanes.region(seat, lane));
        }
        (lane == 0).then_some(seat)
    }

    /// **Whether any block of the pool lies on the key/value disk tier now** (a store slot in use): one figure, so a
    /// pass with nothing on disk scans no seat's row. `false` on a pool without a store.
    pub(crate) fn any_on_disk(&self) -> bool {
        let map = self.map();
        map.store_slots() > 0 && map.store_free() < map.store_slots()
    }

    /// **The block ids of the first `count` blocks of `seat`'s lane `lane` by absolute position, store ids included**
    /// (ADR-0069 B3, commit 3; lane 0 of a pool of one lane is the seat's row): read only by a pass's stream plan
    /// (`crate::kv_stream`, dense, hybrid and Gemma 4's lanes), which binds no store id to a kernel; every other reader
    /// takes [`Self::row`], [`Self::lane_row`] or [`Self::mapped_blocks`], which refuse a row on disk. Entry `i` names
    /// position `16 i`'s block: a lane whose head dropped (a ring) names its head block at every entry below its origin,
    /// as its device row does (`crate::placement::ring_row_writes`); no kernel reads them but the fill under the window's
    /// first chunk, which a sliding row masks. A ring holds its window on the device while its request lives, so only an
    /// idle seat's ring spilled whole and stepped again at its end is streamed.
    pub(crate) fn stream_blocks(
        &self,
        seat: usize,
        lane: usize,
        count: usize,
    ) -> AppleResult<Vec<u32>> {
        self.admit(seat)?;
        let region = self
            .lane_region(seat, lane)
            .ok_or_else(|| refused("a lane past the pool's lanes"))?;
        let origin = if self.laned() {
            self.shared().lanes.origin(seat, lane)
        } else {
            0
        };
        let entry = |block: usize| -> AppleResult<u32> {
            self.map()
                .mapped(region, block)
                .map_err(refused)?
                .ok_or_else(|| refused("a block of this seat is not mapped"))
        };
        let head = if origin > 0 && count > origin {
            Some(entry(0)?)
        } else {
            None
        };
        (0..count)
            .map(|block| match (block.checked_sub(origin), head) {
                (Some(index), _) => entry(index),
                (None, Some(head)) => Ok(head),
                (None, None) => Err(AppleRefusal::NotComputed(format!(
                    "{RING_DROPPED}: lane {lane} of seat {seat} holds nothing from its origin"
                ))),
            })
            .collect()
    }

    /// **The first store id** (the pool's block count), `None` on a pool without a store.
    pub(crate) fn store_base(&self) -> Option<u32> {
        let map = self.map();
        (map.store_slots() > 0).then(|| map.store_base())
    }

    /// The entries of one seat's row of the block table.
    pub(crate) fn table_row_entries(&self) -> usize {
        self.map().row_entries()
    }

    /// **Refuses a kernel's row of `seat` while a block of it is on the disk tier** ([`step_on_disk`]).
    fn refuse_a_row_on_disk(&self, seat: usize) -> AppleResult<()> {
        if self.body_on_disk(seat) {
            return Err(step_on_disk(seat));
        }
        Ok(())
    }

    /// **Refuses `blocks` of `seat` where any is a slot of the disk store** ([`on_disk`]).
    fn refuse_on_disk(&self, seat: usize, blocks: &[u32]) -> AppleResult<()> {
        let map = self.map();
        if map.store_slots() > 0 && blocks.iter().any(|&block| block >= map.store_base()) {
            return Err(on_disk(seat));
        }
        Ok(())
    }

    /// Blocks `seat` holds now.
    pub(crate) fn held_blocks(&self, seat: usize) -> usize {
        if self.laned() {
            // every lane's blocks: a seat of ring lanes holds a region a lane
            return self
                .shared()
                .lanes
                .lane_regions(seat)
                .into_iter()
                .map(|(region, _)| tenta_schedule::seat::held_by(self.map(), region))
                .sum();
        }
        tenta_schedule::seat::held_by(self.map(), seat)
    }

    /// **The seats promised blocks now** (ADR-0069 A2-5: the records they still want are left room beside a growth).
    pub(crate) fn promised_seats(&self) -> impl Iterator<Item = usize> + '_ {
        self.promised
            .iter()
            .enumerate()
            .filter(|(_, promise)| **promise > 0)
            .map(|(seat, _)| seat)
    }

    /// The blocks the table may hand out now.
    pub(crate) fn block_limit(&self) -> usize {
        self.map().block_limit()
    }

    /// Blocks the pool holds in all.
    pub(crate) fn pool_blocks(&self) -> usize {
        self.pool_blocks
    }

    /// **One past the highest block a seat or a prefix handle holds now.**
    ///
    /// # Errors
    /// The table lent to a backing or a cut, by name ([`lent_to_a_backing`]): the shared manager then holds a cut to
    /// the held blocks itself (`SeatPool::plan_give_back`), and a provided trait road that reaches the device view's
    /// unmap with the table lent (`Paired`'s in-place cut) is refused, never a panic.
    pub(crate) fn held_extent(&self) -> AppleResult<usize> {
        self.shared
            .as_ref()
            .map(|shared| shared.table.held_extent())
            .ok_or_else(lent_to_a_backing)
    }

    /// Blocks no seat holds now.
    pub(crate) fn free_blocks(&self) -> usize {
        self.map().free_blocks()
    }

    /// **The pool's account of its device's ledger**, `None` for a pool cut at its size.
    pub(crate) fn account(&self) -> Option<&tenta_cache::device_ledger::Account> {
        self.budget.as_ref().map(|budget| &*budget.ledger)
    }

    /// The pool's account, shared (the spill roads' arena view answers it by reference).
    pub(crate) fn account_shared(
        &self,
    ) -> Option<std::sync::Arc<tenta_cache::device_ledger::Account>> {
        self.budget
            .as_ref()
            .map(|budget| std::sync::Arc::clone(&budget.ledger))
    }

    /// The card's one job table and its copy queue.
    pub(crate) const fn jobs(&self) -> &crate::pool_copies::PoolJobs {
        &self.jobs
    }

    /// The card's one job table and its copy queue, to lend.
    pub(crate) const fn jobs_mut(&mut self) -> &mut crate::pool_copies::PoolJobs {
        &mut self.jobs
    }

    /// **Gives the block table a store of `slots` slots** (the key/value disk tier, `crate::pool_copies`), answering
    /// its first block id: the pool's block count, fixed at set-up (the table addresses every seat's whole window).
    /// **The store is the device's lowest tier, promised to one region at a time** (decision 9 of ADR-0069's amendment
    /// of 2026-11-23, `BlockTable::hold_the_store_for_one_region`): live requests that together pass the card wait in
    /// their queue, and the one request whose own need passes [`Self::tier_card_blocks`] steps streamed from the tier.
    /// `floor` is the least card blocks the tiered seat steps with: the spill rule's keep tail (`PoolSpillRule::keep`, the
    /// blocks the widest step writes and one more), which every spill road leaves a seat on the card, one block at a
    /// time for another seat's room. Answers the first id and that card. Refused by name for a store of no slot, a card that
    /// cannot hold the floor (the whole sentence of [`floor_refusal`], checked before the store is added), a second store,
    /// or ids past `u32`.
    pub(crate) fn add_store(&mut self, slots: usize, floor: usize) -> AppleResult<(u32, usize)> {
        if slots == 0 {
            return Err(AppleRefusal::PrecisionRefused(
                "a key/value disk store of no slot".to_owned(),
            ));
        }
        // (a pool of ring lanes takes the tier too, ADR-0069 amendment of 2026-12-08 on the one-depth tier: its rings are
        // held on the device while their request lives, `BlockTable::hold_ring_on_card`, and a seat whose whole need
        // passes the card has its largest full lane promised the tier, `BlockTable::reserve_together`)
        let card = self.tier_card_blocks();
        if floor == 0 || floor > card {
            return Err(AppleRefusal::PrecisionRefused(floor_refusal(floor, card)));
        }
        let table = self.map_mut();
        table.add_store(slots).map_err(refused)?;
        table
            .hold_the_store_for_one_region(card, floor)
            .map_err(refused)?;
        Ok((table.store_base(), card))
    }

    /// **The most blocks the pool's budget can ever back on the card beside one live seat's smallest records**: the
    /// card of the tier's rule (`BlockTable::hold_the_store_for_one_region`). `P`, or the account's cap where lower
    /// ([`Self::first_cut_bytes`]), less the records the pool holds at set-up (a hybrid's resident set of recurrent
    /// buffers: one seat's state record), in the blocks the cache buffers can be cut for, then the limit of the extents
    /// that many blocks back, rounded down as [`Self::sync_extents`] backs them, so a lone request never waits on the
    /// card's branch for its own record. A verify's checkpoint and a drafter's rings are not counted: a seat that cannot
    /// back them drafts nothing. Without a budget, the table's whole range; never less than one block.
    pub(crate) fn tier_card_blocks(&self) -> usize {
        let range = self.map().pool_blocks();
        let blocks = self.budget.as_ref().map_or(range, |budget| {
            let most = self.first_cut_bytes(budget.ledger.p());
            self.budget_blocks_in(budget, most.saturating_sub(budget.records))
        });
        let blocks = self.extents().map_or(blocks, |extents| {
            let backed = if blocks >= extents.pool_blocks {
                extents.extents
            } else {
                blocks / extents.extent_blocks
            };
            extents.limit(backed)
        });
        blocks.min(range).max(1)
    }

    /// Tests: the seat promised the tier now (`BlockTable::tiered_region`), the one whose need passes the card.
    #[cfg(test)]
    pub(crate) fn tiered_seat(&self) -> Option<usize> {
        self.map().tiered_region()
    }

    /// Tests: the table's `tier_gives` figures `(card, store, gives)`.
    #[cfg(test)]
    pub(crate) fn tier_gives(&self) -> (usize, usize, usize) {
        self.map().tier_gives()
    }

    /// **The store's figures for the placement report** (`store_blocks`, `store_free`, `leaving`): zeros without a
    /// store.
    pub(crate) fn store_figures(&self) -> (u64, u64, u64) {
        let Some(shared) = self.shared.as_ref() else {
            return (0, 0, 0);
        };
        let map = self.map();
        if map.store_slots() == 0 {
            return (0, 0, 0);
        }
        (
            map.store_slots() as u64,
            map.store_free() as u64,
            shared.leaving_blocks() as u64,
        )
    }

    /// **Writes `bytes` into the block table the kernels read**, `at` bytes in (the shared manager's `send_row`).
    #[allow(dead_code)] // read by the device view's copies, which the tests alone reach until ADR-0069 A2-4
    pub(crate) fn send_row(&mut self, at: usize, bytes: &[u8]) -> AppleResult<()> {
        self.send(at, bytes)
    }

    fn send(&mut self, at: usize, bytes: &[u8]) -> AppleResult<()> {
        #[cfg(test)]
        {
            let (made, refused) = &mut self.sends;
            *made += 1;
            if refused.contains(&(*made - 1)) {
                return Err(AppleRefusal::OutOfRange);
            }
        }
        // (the shared pool's lanes, or theirs while a road runs on the lent pool)
        let lanes = match &self.shared {
            Some(shared) => Some((&shared.lanes, self.map().row_entries())),
            None => self
                .lent_lanes
                .as_ref()
                .map(|(lanes, entries)| (lanes, *entries)),
        }
        .filter(|(lanes, _)| lanes.lanes() > 1);
        if let Some((lanes, entries)) = lanes {
            // a lane's row by absolute position (decision 2): the shared row shifted by the lane's origin, the head
            // under it (`placement::ring_row_writes`)
            let row_bytes = entries * 4;
            let region = at / row_bytes.max(1);
            let offset = at % row_bytes.max(1);
            let origin = lanes.origin(lanes.seat_of(region), region % lanes.lanes());
            let base = at - offset;
            for (place, data) in crate::placement::ring_row_writes(offset, bytes, row_bytes, origin)
            {
                self.write_table(base + place, &data)?;
            }
            return Ok(());
        }
        self.write_table(at, bytes)
    }

    /// Writes `bytes` into the kernels' table at `at`.
    fn write_table(&mut self, at: usize, bytes: &[u8]) -> AppleResult<()> {
        let end = at
            .checked_add(bytes.len())
            .ok_or(AppleRefusal::OutOfRange)?;
        let destination = self
            .table
            .as_bytes_mut()
            .get_mut(at..end)
            .ok_or(AppleRefusal::OutOfRange)?;
        // only the entries that change: a chained round on the device may be reading this row, and an entry rewritten
        // with its own value is still a write under its read (the detached batch's contract)
        for (entry, written) in destination.chunks_mut(4).zip(bytes.chunks(4)) {
            if entry != written {
                entry.copy_from_slice(written);
            }
        }
        Ok(())
    }
}

/// **The start refused where the pool's card cannot hold the tiered request's floor** (a written `--nvme`, NVIDIA's rule
/// on the GB10): the floor in blocks and positions, the card blocks the budget backs, and the two ways out. Never the
/// table's refusal in debug print, never dropped quietly.
pub(crate) fn floor_refusal(floor: usize, card: usize) -> String {
    let block = crate::engine::CACHE_BLOCK_POSITIONS as usize;
    format!(
        "--nvme: the key/value disk tier needs the tiered request's floor of {floor} card blocks ({} positions) and the \
         pool's budget backs {card} card blocks ({} positions): serve a smaller window (--positions) or give the device \
         more memory (--vram)",
        floor * block,
        card * block
    )
}

#[cfg(test)]
mod tests {
    //! The pool on the M4's own shared buffer: what each seat holds, the rows the kernels read,
    //! promises and shortfalls, and blocks given back.

    use super::SeatPool;
    use crate::device::MetalDevice;
    use crate::placement::SeatPlan;
    use crate::refusal::AppleRefusal;

    /// **The device's turn**: the tests of this binary that read the device's allocated counter before and after
    /// their work hold it, so a test that allocates on the device holds it too.
    fn device_turn() -> std::sync::MutexGuard<'static, ()> {
        crate::device_tests::DEVICE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// **A window of parts laid end to end is cut where the parts meet**: a window inside one
    /// part, across several, at the run's end and empty; one past the end is `None`.
    #[test]
    fn a_window_is_cut_into_the_parts_it_spans() {
        let lens = [4, 0, 6, 3];
        assert_eq!(super::window_pieces(lens, 1, 2), Some(vec![(0, 1..3)]));
        assert_eq!(
            super::window_pieces(lens, 2, 10),
            Some(vec![(0, 2..4), (2, 0..6), (3, 0..2)])
        );
        assert_eq!(super::window_pieces(lens, 10, 3), Some(vec![(3, 0..3)]));
        assert_eq!(super::window_pieces(lens, 13, 0), Some(vec![]));
        assert_eq!(super::window_pieces(lens, 12, 2), None);
        assert_eq!(super::window_pieces(lens, usize::MAX, 2), None);
    }

    /// **A seat image's body read in windows of any width is the body read whole**
    /// ([`super::read_blocks`]'s bytes, then the state buffers), and writing those windows into
    /// other buffers puts back every block and state byte while leaving every other block as it
    /// was.
    ///
    /// **Mutation.** Swap two parts of the body, or skip a window's first piece: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_body_read_and_written_in_windows_is_the_whole_body() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let planes = (8, 12);
        let filled = |bytes: usize, seed: u8| {
            let mut buffer = device.allocate(bytes).expect("a buffer");
            for (index, byte) in buffer.as_bytes_mut().iter_mut().enumerate() {
                *byte = seed.wrapping_add((index % 251) as u8);
            }
            buffer
        };
        let caches = [
            filled(8 * 5, 1),
            filled(12 * 5, 50),
            filled(8 * 5, 100),
            filled(12 * 5, 150),
        ];
        let states = [filled(7, 200), filled(5, 220)];
        let blocks = [3_u32, 0, 4];
        let cache_refs: Vec<_> = caches.iter().collect();
        let state_refs: Vec<_> = states.iter().collect();
        let kv_bytes = 2 * (8 + 12) * blocks.len();
        let mut whole = crate::transfer_image::ImageBytes::with_capacity(kv_bytes).expect("room");
        super::read_blocks(&cache_refs, &blocks, planes, &mut whole).expect("the blocks");
        let mut expected = whole.bytes().to_vec();
        for state in &states {
            expected.extend_from_slice(state.as_bytes());
        }
        for width in [1, 5, 8, 13, expected.len()] {
            let mut read = Vec::new();
            for offset in (0..expected.len()).step_by(width) {
                let mut window = vec![0; width.min(expected.len() - offset)];
                super::read_body(
                    &cache_refs,
                    &blocks,
                    planes,
                    &state_refs,
                    offset,
                    &mut window,
                )
                .expect("a window");
                read.extend_from_slice(&window);
            }
            assert_eq!(read, expected, "windows of {width}");
            let mut into_caches = [filled(40, 9), filled(60, 9), filled(40, 9), filled(60, 9)];
            let mut into_states = [filled(7, 9), filled(5, 9)];
            let untouched = into_caches[0].as_bytes()[8..16].to_vec();
            {
                let mut cache_muts: Vec<_> = into_caches.iter_mut().collect();
                let mut state_muts: Vec<_> = into_states.iter_mut().collect();
                for offset in (0..expected.len()).step_by(width) {
                    let end = (offset + width).min(expected.len());
                    super::write_body(
                        &mut cache_muts,
                        &blocks,
                        planes,
                        &mut state_muts,
                        offset,
                        &expected[offset..end],
                    )
                    .expect("a window written");
                }
            }
            for (cache, (into, from)) in into_caches.iter().zip(&caches).enumerate() {
                let plane = if cache % 2 == 0 { 8 } else { 12 };
                for &block in &blocks {
                    let range = block as usize * plane..(block as usize + 1) * plane;
                    assert_eq!(into.as_bytes()[range.clone()], from.as_bytes()[range]);
                }
            }
            assert_eq!(
                into_caches[0].as_bytes()[8..16],
                untouched[..],
                "block 1 is no part"
            );
            for (into, from) in into_states.iter().zip(&states) {
                assert_eq!(into.as_bytes(), from.as_bytes());
            }
        }
        let mut past = [0_u8; 2];
        assert!(
            super::read_body(
                &cache_refs,
                &blocks,
                planes,
                &state_refs,
                expected.len() - 1,
                &mut past
            )
            .is_err()
        );
        assert_eq!(past, [0, 0], "a refused window writes nothing");
    }

    /// **A budget cut for a count of blocks seats that count** (the host's fitted pool is the exact inverse of the
    /// cache's charge, `0b75f12fa`; this is the backend's half): the blocks a room holds are the most whose buffers,
    /// each with its slack in whole pages, are charged no more than the room. The smallest cache a server answers in
    /// is 64 blocks: a room of exactly their charge holds 64 and a byte less 63, on a block whose halves are whole
    /// pages (where a page a buffer taken off for rounding counted 63) and on one whose halves are not.
    ///
    /// **Mutation.** Take a page a buffer off the room before dividing: the whole-page geometry answers 63 at its
    /// own charge.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_room_of_exactly_a_counts_charge_holds_that_count() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let page = crate::platform::page_bytes().expect("a page");
        // 1,024 half elements a row: 32 KiB a block a buffer, whole pages; 640: 20,480 B, not
        for row_elements in [1024_u32, 640] {
            let pool = SeatPool::new(
                &device,
                row_elements,
                128,
                SeatPlan {
                    seats: 2,
                    window: 16_384,
                    pool_blocks: 2048,
                    cache: crate::placement::CacheKind::Half,
                    budget: None,
                    account_cap: 0,
                    owner: 0,
                    recurrent_state_f32: false,
                },
            )
            .expect("a pool");
            for layers in [1_u64, 12] {
                let buffers = 2 * layers;
                for blocks in [1_usize, 63, 64, 65, 300] {
                    let charge = pool
                        .cache_bytes_at(blocks, buffers, page)
                        .expect("a charge");
                    assert_eq!(
                        pool.cache_blocks_within(charge, buffers, page),
                        blocks,
                        "{row_elements} elements, {layers} layers: exactly the charge of {blocks}"
                    );
                    assert_eq!(
                        pool.cache_blocks_within(charge - 1, buffers, page),
                        blocks - 1,
                        "{row_elements} elements, {layers} layers: a byte under the charge of {blocks}"
                    );
                }
                assert_eq!(pool.cache_blocks_within(0, buffers, page), 0);
                assert_eq!(
                    pool.cache_blocks_within(u64::MAX, buffers, page),
                    2048,
                    "never past the pool's range"
                );
            }
        }
    }

    /// **A re-cut's peak stands beside the other holders, not beside the pool's own promise, and inside what the
    /// device can give** (the ledger's `request_transient`, ADR-0069 ask 6): on a device whose room is read before a
    /// map, a pool that holds 24 MiB ahead for a promised seat re-cuts with a peak of 40 MiB in 48 MiB of room, which
    /// the plain peaked request refuses on the same account in the same state; a peak past the room is refused; and
    /// once the device can give only 20 MiB a peak of 24 MiB is refused though it is no larger than the pool's own
    /// hold.
    ///
    /// **Mutation.** Ask the peak less the account's own promises (the subtraction this replaced): the last case
    /// asks a peak of nothing and passes.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_recuts_peak_stands_beside_the_others_not_its_own_promise() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tenta_cache::device_ledger::{DeviceLedger, RoomRule};
        const MIB: u64 = 1 << 20;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let page = crate::platform::page_bytes().expect("a page");
        // a device that can still give 48 MiB, read before every map
        let gives = std::sync::Arc::new(AtomicU64::new(48 * MIB));
        let read = std::sync::Arc::clone(&gives);
        let ledger = DeviceLedger::with_room(
            RoomRule::BeforeMap,
            std::sync::Arc::new(move || read.load(Ordering::Relaxed)),
        );
        let p = 64 * MIB;
        let mut pool = SeatPool::new(
            &device,
            1024,
            128,
            SeatPlan {
                seats: 2,
                window: 16_384,
                pool_blocks: 2048,
                cache: crate::placement::CacheKind::Half,
                budget: Some(p),
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        pool.start_lazy(256, 2).expect("256 blocks cut");
        pool.hold_under(&ledger, p, 2, page)
            .expect("16 MiB of caches under 64");
        // 24 MiB held ahead by the pool's own account (a promise the caches are not cut for yet)
        let account = pool.account().expect("an account");
        account.hold_ahead(24 * MIB).expect("held ahead");
        assert_eq!(pool.held_ahead(), Some(24 * MIB));
        assert!(
            account.request_with_peak(0, 40 * MIB).is_err(),
            "the peaked request is refused beside the pool's own hold"
        );
        assert_eq!(
            pool.past_device(40 * MIB, || 0),
            None,
            "the transient fits the device's 48 MiB"
        );
        assert_eq!(pool.held_ahead(), Some(24 * MIB), "the hold is untouched");
        assert!(
            pool.past_device(56 * MIB, || 0).is_some(),
            "a peak past the room is past the device"
        );
        // the device can give less than the pool holds ahead: the transient must still fit what it can give
        gives.store(20 * MIB, Ordering::Relaxed);
        assert!(
            pool.past_device(24 * MIB, || 0).is_some(),
            "a peak the device cannot hold is refused whatever the pool holds ahead"
        );
        assert_eq!(pool.past_device(20 * MIB, || 0), None);
    }

    /// **A ring pool's kernel rows stand by absolute position** (ADR-0069 amendment of 2026-12-05, decisions 2 and 3):
    /// E2B's lanes, a seat written in passes of the prompt word through four windows with each pass's marks committed.
    /// Every lane's device entry `origin + i` is the table's entry `i`, the three entries below a ring's origin name its
    /// head, no entry a walk of the next step reads (from the 64-position chunk of its window's first position) is an
    /// unmapped mark or a block the ring gave back, the rings dropped their heads while the full lane kept every block,
    /// a store below the device is refused by name, and a release leaves no block named.
    ///
    /// **Mutation.** Write a lane's row where the table names it (no shift by the origin), drop the fill below the
    /// origin, or commit no mark: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_ring_pools_kernel_rows_stand_by_absolute_position() {
        use tenta_cache::capacity::UNMAPPED;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(0);
        let rows = tenta_pool_runtime::KvRows::of(&shape).expect("E2B's rows");
        let lanes = rows.lanes();
        let window = lanes
            .lanes()
            .iter()
            .find_map(|lane| lane.window)
            .expect("a sliding lane");
        let word = 256;
        let mut pool = SeatPool::new_in_lanes(
            &device,
            u32::try_from(rows.row_elements()).expect("elements"),
            256,
            SeatPlan {
                seats: 2,
                window: 4096,
                pool_blocks: 2 * 256 * lanes.lanes().len(),
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
            Some((&lanes, word)),
        )
        .expect("a ring pool");
        assert!(pool.laned());
        assert_eq!(pool.ring_word(), word);
        let end = 4 * window;
        assert_eq!(pool.reserve(0, end).expect("a promise"), None);
        for first in (0..end).step_by(word) {
            pool.admit_ring_runs([(0, first, word)].into_iter())
                .expect("the seat stands at its end");
            pool.map_through(0, first + word).expect("mapped");
            pool.set_held(0, first + word);
            let marks = pool.take_marks(
                [(0, tenta_pool_runtime::next_pass_first(first, word, false))].into_iter(),
            );
            pool.commit_marks(marks);
            pool.ring_fault().expect("no ring fault");
        }
        let block = super::CACHE_BLOCK_POSITIONS as usize;
        let next_low = (end + 1).saturating_sub(window);
        for (lane, laid) in lanes.lanes().iter().enumerate() {
            let origin = pool.lane_origin(0, lane);
            let row = pool.device_row(0, lane);
            let held = end / block - origin;
            for index in 0..held {
                assert_eq!(
                    Some(row[origin + index]),
                    pool.lane_block(0, lane, index),
                    "lane {lane}: entry {} is the table's {index}",
                    origin + index
                );
            }
            if laid.window.is_none() {
                assert_eq!(origin, 0, "a full lane keeps every block");
                continue;
            }
            assert!(origin > 0, "lane {lane}'s ring dropped its head");
            let head = row[origin];
            let fill = origin.saturating_sub(crate::placement::RING_FILL_ENTRIES);
            assert!(
                row[fill..origin].iter().all(|entry| *entry == head),
                "lane {lane}: the entries below the origin name the head"
            );
            let walk_from = next_low / 64 * 64 / block;
            assert!(
                row[walk_from..end / block]
                    .iter()
                    .all(|entry| *entry != UNMAPPED),
                "lane {lane}: the next step's walk reads only live blocks"
            );
        }
        pool.release(0).expect("released");
        assert_eq!(pool.held_blocks(0), 0);
        for (lane, laid) in lanes.lanes().iter().enumerate() {
            assert_eq!(
                pool.lane_origin(0, lane),
                0,
                "lane {lane} starts again at zero"
            );
            if laid.window.is_none() {
                assert!(
                    pool.device_row(0, lane)[..end / block]
                        .iter()
                        .all(|entry| *entry == UNMAPPED),
                    "a released full lane names no block"
                );
            }
        }
    }

    /// **A model's `@budget` caps its own account of the device's budget** (ABI 52): the plan's cap is on a pool's account
    /// from its first grant, so a pool under a `P` of 64 MiB capped at 32 MiB starts within the cap, never hands out blocks
    /// past what 32 MiB backs (512 blocks of 64 KiB) though the device's budget would leave it more than 1,000, finds a
    /// growth past the cap short and a record past what the cap leaves beside its caches not held now (the caches are cut
    /// first, or the record is refused), and reaches the device's budget again once the cap is lifted.
    ///
    /// **Mutation.** Leave the cap off the account, size the first cut within `P`, or read the device's free room alone for
    /// a record: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_capped_account_hands_out_no_block_past_its_cap() {
        const MIB: u64 = 1 << 20;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 32 * MIB,
            owner: 0,
            recurrent_state_f32: false,
        };
        let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
        // the first cut is sized within the cap, not within `P`
        assert_eq!(pool.first_cut_bytes(p), 32 * MIB);
        pool.start_lazy(256, 2).expect("256 blocks cut");
        // the plan's cap is on the account from its first grant
        pool.hold_under(&ledger, p, 2, page)
            .expect("16 MiB of caches under the cap");
        let figures = |pool: &SeatPool| pool.budget_figures().expect("a budget");
        let limit = figures(&pool).limit;
        assert!((500..=512).contains(&limit), "the cap's blocks: {limit}");
        assert!(
            pool.commit(limit + 64).is_err(),
            "a growth past the cap is short"
        );
        // a record past what the cap leaves beside the caches is not held now, though the device's budget has the room
        assert_ne!(
            pool.record_room(20 * MIB),
            super::RecordRoom::Now,
            "a record past the cap: {:?}",
            figures(&pool)
        );
        assert_eq!(
            pool.record_room(8 * MIB),
            super::RecordRoom::Now,
            "a record within the cap"
        );
        pool.cap_account(0);
        let uncapped = figures(&pool).limit;
        assert!(
            uncapped >= 2 * limit,
            "uncapped {uncapped} against the cap's {limit}"
        );
        assert_eq!(
            pool.record_room(20 * MIB),
            super::RecordRoom::Now,
            "uncapped, the device's room"
        );
    }

    /// **Two workspaces of one device draw from its one budget** (the memory plan's A12): each pool under `OneBudget(P)` is
    /// an account of the device's ledger, so the room the idle pool has not mapped is the busy one's to grow into, the idle
    /// one cannot grow past what the busy one took (`BudgetShort`, the host's shortfall) and grows once it is given back; a
    /// refused map shrinks `P_effective` for both, and another `P` on the device is refused by name.
    ///
    /// **Mutation.** Give each pool its own `OneBudget`, leave the block limit unrefit at `recover`, or accept another `P`:
    /// this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn two_pools_of_one_device_share_its_one_budget() {
        const MIB: u64 = 1 << 20;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        // a ledger of the test's own, so no other test's pools on the device move its figures
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        // what the device reports it can still give: far past the budget
        const FREE: u64 = 1 << 40;
        // one layer's key and value buffers of 1,024 half elements a row: 64 KiB a block over both
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        };
        let pool = || {
            let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
            pool.start_lazy(256, 2).expect("256 blocks cut");
            pool.hold_under(&ledger, p, 2, page)
                .expect("16 MiB of caches under 64");
            pool
        };
        let mut idle = pool();
        let mut busy = pool();
        let figures = |pool: &SeatPool| pool.budget_figures().expect("a budget");
        assert_eq!(figures(&idle).mapped, 16 * MIB);
        assert_eq!(ledger.accounts(), 2);
        // the busy pool grows into the idle one's unmapped room: 16 + 32 MiB, all the device's budget leaves: 768 blocks
        // of 64 KiB, whose buffers are whole pages (a budget of its own would let it reach 1,024)
        busy.recover(|| FREE);
        let reach = figures(&busy).limit;
        assert_eq!(reach, 768, "{:?}", figures(&busy));
        busy.commit(reach)
            .expect("the busy pool takes the idle one's room");
        assert_eq!(figures(&busy).mapped, 48 * MIB);
        // the idle pool cannot grow past it: its limit is refit to what it holds, and a growth is short
        idle.recover(|| FREE);
        assert_eq!(figures(&idle).limit, 256, "{:?}", figures(&idle));
        assert!(matches!(
            idle.commit(512),
            Err(AppleRefusal::BudgetShort { .. })
        ));
        // the busy pool gives its growth back: the idle one may reach it
        busy.commit(256).expect("a cut with no live block");
        idle.recover(|| FREE);
        assert!(figures(&idle).limit >= 512, "{:?}", figures(&idle));
        idle.commit(512)
            .expect("the idle pool grows into what came back");
        assert_eq!(figures(&idle).mapped + figures(&busy).mapped, 48 * MIB);
        // one P a device: a pool cut under another is refused by name, and nothing of the device's budget moves
        let mut other = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
        other.start_lazy(256, 2).expect("256 blocks cut");
        let refused = other
            .hold_under(&ledger, p / 2, 2, page)
            .expect_err("another P");
        assert!(refused.to_string().contains("one P a device"), "{refused}");
        assert_eq!(ledger.accounts(), 2);
        // a map the device refuses with nothing more to give shrinks P_effective for both pools
        let _ = busy.refuse_map(4 * MIB, 0);
        let shrunk = figures(&busy).p_effective;
        assert!(shrunk < p);
        assert_eq!(figures(&idle).p_effective, shrunk);
        // dropping a pool gives its bytes back to the other
        drop(busy);
        assert_eq!(ledger.accounts(), 1);
        idle.recover(|| FREE);
        assert_eq!(figures(&idle).p_effective, p);
        // the whole of P is the idle pool's again: 1,024 blocks of 64 KiB, exactly what its two buffers are charged
        let whole = usize::try_from(p / (64 << 10)).expect("blocks");
        assert_eq!(figures(&idle).limit, whole, "{:?}", figures(&idle));
    }

    /// **A promise backs its blocks before another pool can take them** (A12, by the shared backing of ADR-0069 A2-3):
    /// a promise past the caches as cut grows them at once, to the view's margin, so the other pool of the device is
    /// short; a promise past what the device's budget leaves is a shortfall with the earlier promise kept; a dropped
    /// promise and a cut give the room back, and a promise the budget cannot back is taken back whole.
    ///
    /// **A reservation short of the device's live room says so in group 39; one short of the budget's arithmetic does not**
    /// (ADR-0013 amendment of 2026-12-05, the Mac's 12B at 120K answered never fits for room another process held): under
    /// a 64 MiB budget on a device whose room is the test's, a promise past the caches as cut writes no `need=room`; with
    /// seat 0 promised 640 blocks (768 mapped, 48 MiB) and the device's room gone, seat 1's 200 blocks find 128, the
    /// growth's map is refused and `P_effective` loses the 16 MiB it could not map, and the reservation asked again is
    /// short 72 blocks of that lost room: `records-short bytes=4718592 need=room`, and the same sentence at the next ask.
    ///
    /// **Mutation.** Write the sentence for every short, or for none: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_reservation_short_of_the_devices_room_names_it() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        const MIB: u64 = 1 << 20;
        const WORD_DEVICE: u64 = 0x5EA7_0001;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the device");
        let room = std::sync::Arc::new(AtomicU64::new(1 << 40));
        let ledger = tenta_cache::device_ledger::DeviceLedger::with_room(
            tenta_cache::device_ledger::RoomRule::BeforeMap,
            std::sync::Arc::new({
                let room = std::sync::Arc::clone(&room);
                move || room.load(Relaxed)
            }),
        );
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        };
        let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
        pool.start_lazy(256, 2).expect("256 blocks cut");
        pool.hold_under(&ledger, p, 2, page)
            .expect("16 MiB of caches under 64");
        crate::reason::word_device(WORD_DEVICE);
        let record = || {
            let reason = crate::reason::last(WORD_DEVICE);
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned()
        };
        assert_eq!(
            pool.reserve(0, 640 * 16).expect("an answer"),
            Some((640, 256))
        );
        assert!(!record().contains("need=room"), "{}", record());
        assert_eq!(pool.reserve_grown(0, 640 * 16).expect("a promise"), None);
        room.store(0, Relaxed);
        assert!(
            pool.reserve_grown(1, 200 * 16)
                .expect("an answer")
                .is_some()
        );
        assert!(pool.budget_figures().expect("a budget").shrunk > 0);
        let short = pool.reserve(1, 200 * 16).expect("an answer");
        assert_eq!(short, Some((200, 128)));
        assert_eq!(record(), "records-short bytes=4718592 need=room");
        assert_eq!(pool.reserve(1, 200 * 16).expect("an answer"), short);
        assert_eq!(record(), "records-short bytes=4718592 need=room");
        crate::reason::carry_word(None);
    }

    /// **A growth is held to the device's room before it is charged, and a refused one leaves `P_effective` where a
    /// recovery reads it** ([`SeatPool::plan_up`]; the Mac's Gemma 4 12B at 122K, 2026-12-06: the growth was charged
    /// first, the room, which counts what the ledger backs as `MetalRoom::reported` does, read it twice, and
    /// `P_effective` flipped between 71.2 and 38.8 GB). Under a 64 MiB budget with 16 MiB of caches cut (256 blocks) and
    /// a room of 56 MiB less what the ledger backs: a growth to 512 blocks (32 MiB of caches, the peak) fits the 40 MiB
    /// left and is committed with nothing shrunk; a growth to 1,024 blocks (64 MiB) does not, `P_effective` falls to the
    /// 32 MiB mapped and the 24 MiB the device can give, and a recovery under the same room leaves it there.
    ///
    /// **Mutation.** Commit before `plan_up` (the engines' order before): the first growth is refused.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_growth_is_held_to_the_devices_room_before_it_is_charged() {
        const MIB: u64 = 1 << 20;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the device");
        let backed_by = std::sync::Arc::new(std::sync::OnceLock::<
            tenta_cache::device_ledger::DeviceLedger,
        >::new());
        let ledger = tenta_cache::device_ledger::DeviceLedger::with_room(
            tenta_cache::device_ledger::RoomRule::BeforeMap,
            std::sync::Arc::new({
                let backed_by = std::sync::Arc::clone(&backed_by);
                // the report's room: a baseline less what the ledger backs (`MetalRoom::reported`)
                move || {
                    (56 * MIB).saturating_sub(backed_by.get().map_or(0, |ledger| ledger.backed()))
                }
            }),
        );
        backed_by.set(ledger.clone()).expect("set once");
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        };
        let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
        pool.start_lazy(256, 2).expect("256 blocks cut");
        pool.hold_under(&ledger, p, 2, page)
            .expect("16 MiB of caches under 64");
        let figures = |pool: &SeatPool| pool.budget_figures().expect("a budget");
        assert_eq!(figures(&pool).mapped, 16 * MIB);
        pool.plan_up(512, false, || 0)
            .expect("32 MiB of caches fit 40 MiB of room");
        pool.commit(512).expect("the growth charged");
        assert_eq!(
            (figures(&pool).mapped, figures(&pool).shrunk),
            (32 * MIB, 0)
        );
        assert!(matches!(
            pool.plan_up(1024, false, || 0),
            Err(AppleRefusal::PoolShrunk { .. })
        ));
        let refused = figures(&pool);
        assert_eq!(
            (refused.mapped, refused.p_effective),
            (32 * MIB, 56 * MIB),
            "P_effective is what is mapped and what the device can give: {refused:?}"
        );
        pool.recover(|| 0);
        assert_eq!(
            figures(&pool).p_effective,
            refused.p_effective,
            "a recovery under the same room moved P_effective"
        );
    }

    /// **A promise the device's room refuses leaves the holds ahead inside the budget** (`refuse_promise_for_room`, the
    /// reservation's road when [`SeatPool::hold_promises`] is short of the room): under a 64 MiB budget with 16 MiB of
    /// caches cut, another pool account of the device holding 4 MiB ahead and 6 MiB of device room, a hold of 4.5 MiB
    /// more is refused with the 2 MiB the room leaves beside that hold. `P_effective` falls to the 16 MiB mapped, the
    /// 4 MiB held ahead and the 2 MiB, 22 MiB, where the shortfall's own figure cut it to 18 MiB; the other account's
    /// hold stays inside it; a recovery under the same room leaves `P_effective` there; group 39 names the room.
    ///
    /// **Mutation.** Tell the budget the shortfall's own `free`: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_promise_refused_for_room_keeps_the_holds_ahead_inside_the_budget() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        const MIB: u64 = 1 << 20;
        const WORD_DEVICE: u64 = 0x5EA7_0002;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the device");
        let room = std::sync::Arc::new(AtomicU64::new(1 << 40));
        let ledger = tenta_cache::device_ledger::DeviceLedger::with_room(
            tenta_cache::device_ledger::RoomRule::BeforeMap,
            std::sync::Arc::new({
                let room = std::sync::Arc::clone(&room);
                move || room.load(Relaxed)
            }),
        );
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        };
        let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
        pool.start_lazy(256, 2).expect("256 blocks cut");
        pool.hold_under(&ledger, p, 2, page)
            .expect("16 MiB of caches under 64");
        let figures = |pool: &SeatPool| pool.budget_figures().expect("a budget");
        assert_eq!(figures(&pool).mapped, 16 * MIB);
        let other = ledger.account(p, page).expect("another pool account");
        other.hold_ahead(4 * MIB).expect("4 MiB held ahead");
        room.store(6 * MIB, Relaxed);
        let short = pool
            .account()
            .expect("the pool's account")
            .hold_ahead(4 * MIB + MIB / 2)
            .expect_err("4.5 MiB more past the 2 MiB the room leaves");
        assert_eq!(
            (short.why, short.free),
            (tenta_cache::one_budget::ShortOf::Room, 2 * MIB)
        );
        crate::reason::word_device(WORD_DEVICE);
        pool.refuse_promise_for_room(&short);
        let refused = figures(&pool);
        assert_eq!(
            refused.p_effective,
            22 * MIB,
            "P_effective is what is mapped, what is held ahead and what the room leaves beside it: {refused:?}"
        );
        assert_eq!(other.held_ahead(), 4 * MIB);
        assert!(
            refused.p_effective - refused.mapped >= other.held_ahead(),
            "the other account's hold stays inside P_effective: {refused:?}"
        );
        pool.recover(|| 0);
        assert_eq!(
            figures(&pool).p_effective,
            refused.p_effective,
            "a recovery under the same room moved P_effective"
        );
        let reason = crate::reason::last(WORD_DEVICE);
        let record =
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned();
        assert!(record.ends_with("need=room"), "{record}");
        crate::reason::carry_word(None);
        drop(other);
    }

    /// **Mutation.** Promise past the caches as cut, keep a refused promise, or grow to exactly the ask: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_promise_backs_its_blocks_before_another_pool_takes_them() {
        const MIB: u64 = 1 << 20;
        const FREE: u64 = 1 << 40;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        };
        let pool = || {
            let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
            pool.start_lazy(256, 2).expect("256 blocks cut");
            pool.hold_under(&ledger, p, 2, page)
                .expect("16 MiB of caches under 64");
            pool
        };
        let mut promised = pool();
        let mut other = pool();
        let figures = |pool: &SeatPool| pool.budget_figures().expect("a budget");
        // the table promises nothing past the caches as cut
        assert_eq!(
            promised.reserve(0, 640 * 16).expect("an answer"),
            Some((640, 256))
        );
        // 640 blocks promised: the caches grow to a quarter past 256, a whole 256, and at least 640: 768 blocks, 48 MiB
        assert_eq!(
            promised.reserve_grown(0, 640 * 16).expect("a promise"),
            None
        );
        assert_eq!(figures(&promised).committed, 768);
        assert_eq!(figures(&promised).mapped, 48 * MIB);
        assert_eq!(
            promised.held_ahead(),
            Some(0),
            "nothing promised past the caches"
        );
        other.recover(|| FREE);
        assert_eq!(figures(&other).limit, 256, "{:?}", figures(&other));
        assert!(matches!(
            other.commit(512),
            Err(AppleRefusal::BudgetShort { .. })
        ));
        // a second promise past what the budget leaves is a shortfall, and the first is kept
        assert!(
            promised
                .reserve_grown(1, 1024 * 16)
                .expect("an answer")
                .is_some()
        );
        assert_eq!(promised.promised[0], 640);
        assert_eq!(figures(&promised).committed, 768);
        // the promise dropped and the caches cut back: the other pool may grow again
        promised.reserve(0, 0).expect("the promise dropped");
        promised.commit(256).expect("a cut with no live block");
        other.recover(|| FREE);
        other.commit(512).expect("the room came back");
        // the other pool maps every free byte: the promise cannot be backed, is a shortfall and is taken back
        other.recover(|| FREE);
        let rest = figures(&other).limit;
        other.commit(rest).expect("the other pool takes the rest");
        assert_eq!(
            promised
                .reserve_grown(0, 640 * 16)
                .expect("an answer")
                .map(|(wanted, _)| wanted),
            Some(640)
        );
        assert_eq!(promised.promised[0], 0);
        assert_eq!(
            promised.map().room_for(1).expect("room"),
            promised.map().room_for(0).expect("room"),
            "the table keeps no promise for seat 0"
        );
        // once the other pool gives its room back, the same promise is backed and held
        other.commit(256).expect("a cut with no live block");
        assert_eq!(
            promised.reserve_grown(0, 640 * 16).expect("a promise"),
            None
        );
        assert!(figures(&promised).committed >= 640);
    }

    /// **What a pool gives back reaches the other pools of the device** (A12, for the room broker): a refit reads the
    /// account's reach now, so another pool's map or give-back shows in the free blocks the host reads, while the pool's
    /// blocks stay the address range; a pool whose caches stand past its live blocks is cut down only where another
    /// account of the device can use the bytes, at twice its target and 512 blocks past it.
    ///
    /// **Mutation.** Read a stale limit, or cut a pool alone on its device: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_pool_reads_its_reach_and_cuts_down_only_for_another() {
        const MIB: u64 = 1 << 20;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let page = crate::platform::page_bytes().expect("a page");
        let p = 64 * MIB;
        let plan = SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        };
        let pool = |blocks: usize| {
            let mut pool = SeatPool::new(&device, 1024, 128, plan).expect("a pool");
            pool.start_lazy(blocks, 2).expect("blocks cut");
            pool.hold_under(&ledger, p, 2, page)
                .expect("caches under 64 MiB");
            pool
        };
        // alone on the device: its caches past the live blocks stay, and it reads every byte of P
        let mut grown = pool(768);
        assert_eq!(grown.trim_target(), None, "nobody to give the bytes to");
        let whole = usize::try_from(p / (64 << 10)).expect("blocks");
        grown.refit_budget();
        assert_eq!(grown.room_blocks(), whole);
        assert_eq!(
            grown.pool_blocks(),
            2048,
            "the pool's blocks stay the address range"
        );
        // another pool on the device: the grown pool's 768 cut blocks, none live, are cut down to 256
        let mut other = pool(256);
        assert_eq!(grown.trim_target(), Some(256));
        // the other pool reads at once what the grown one leaves: its own 16 MiB, nothing free beside the grown pool's 48
        let reach = usize::try_from(16 * MIB / (64 << 10)).expect("blocks");
        other.refit_budget();
        assert_eq!(other.room_blocks(), reach);
        grown.commit(256).expect("the cut");
        assert_eq!(grown.trim_target(), None);
        let after = usize::try_from((64 * MIB - 16 * MIB) / (64 << 10)).expect("blocks");
        other.refit_budget();
        assert_eq!(other.room_blocks(), after);
    }

    /// **Every opening of the device holds one budget** (A12): the host opens the device once a model it loads, so two
    /// openings' pools must draw from one `P`, and the device's budget refuses another `P` beside them.
    ///
    /// **Independent of the order tests run in**: the plugin's state an earlier test left (an engine under a 24 GiB
    /// budget holds the device's `P`) is cleared first.
    ///
    /// **Mutation.** Give each opening a ledger of its own: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn every_opening_of_the_device_holds_one_budget() {
        // the device's ledger is the process's: whatever an earlier test's plugin state still holds on it goes first
        // (an engine under a budget holds a pool account of its own `P`, and this test names another)
        let _plugin = crate::executor::plugin_lock();
        let _turn = device_turn();
        crate::executor::reset();
        let first = MetalDevice::open_default().expect("the M4");
        let second = MetalDevice::open_default().expect("the M4 again");
        // an odd P no other test names
        let p = 3 * (1 << 20) * 7 + 3 * 16_384;
        let granule = 16_384;
        let held = first
            .budget_ledger()
            .account(p, granule)
            .expect("the first opening's account");
        let beside = second
            .budget_ledger()
            .account(p, granule)
            .expect("the second opening's account, the same P");
        let grant = held.request(p).expect("all of P");
        held.mapped(grant);
        assert_eq!(beside.free(), 0, "the second opening sees the first's map");
        assert!(second.budget_ledger().account(p / 2, granule).is_err());
        drop(held);
        assert_eq!(beside.free(), p / granule * granule);
    }

    /// **A pool's account of the device's ledger is its workspace's** (ADR-0069 step 2a): opened with the owner key its
    /// plan names, a pool of records alike; a plan that names no owner opens an account nobody names.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_pools_account_is_its_workspaces() {
        use tenta_cache::device_ledger::{DeviceLedger, OwnerKey};
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let page = 16_384;
        let plan = |owner, window, pool_blocks| SeatPlan {
            seats: 2,
            window,
            pool_blocks,
            cache: crate::placement::CacheKind::Half,
            budget: Some(64 << 20),
            account_cap: 0,
            owner,
            recurrent_state_f32: false,
        };
        let ledger = DeviceLedger::new();
        let mut owned = SeatPool::new(&device, 1024, 128, plan(41, 16_384, 2048)).expect("a pool");
        owned.start_lazy(16, 2).expect("a first cut");
        owned
            .hold_under(&ledger, 64 << 20, 2, page)
            .expect("under the budget");
        assert_eq!(owned.account_owner(), Some(OwnerKey(41)));
        let mut records = SeatPool::new(&device, 1, 1, plan(42, 1, 2)).expect("a pool of records");
        records
            .hold_records_under(&ledger, 64 << 20, page)
            .expect("under the budget");
        assert_eq!(records.account_owner(), Some(OwnerKey(42)));
        let mut unnamed = SeatPool::new(&device, 1, 1, plan(0, 1, 2)).expect("a pool");
        unnamed
            .hold_records_under(&ledger, 64 << 20, page)
            .expect("under the budget");
        assert_eq!(unnamed.account_owner(), Some(OwnerKey::UNNAMED));
        assert_eq!(
            SeatPool::new(&device, 1, 1, plan(7, 1, 2))
                .expect("a pool")
                .account_owner(),
            None
        );
    }

    /// Seat `seat`'s row as the kernels read it.
    fn entries(pool: &SeatPool, seat: usize) -> Vec<u32> {
        pool.row(seat)
            .expect("a row")
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// **Seat ids are taken and given back**: the lowest free id is the next one taken, a seat a
    /// word used without taking is taken (a host that does not know the group is served as before),
    /// a seat nobody took is `INVALID` to retire and one that holds blocks or positions is `BUSY`
    /// with no effect, and a retire frees the id and the promise.
    ///
    /// **Mutation.** Hand out the highest free id, let a retire pass while blocks are held, or keep
    /// the promise of a retired seat: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn seat_ids_are_taken_lowest_first_and_given_back() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let mut pool = SeatPool::new(
            &device,
            1024,
            128,
            SeatPlan {
                seats: 3,
                window: 64,
                pool_blocks: 6,
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        assert_eq!((pool.first_free(), pool.free_ids()), (Some(0), 3));
        pool.mark_live(0);
        assert_eq!(pool.first_free(), Some(1));
        // Seat 1 is used without being taken: it is taken.
        pool.map_through(1, 20).expect("two blocks");
        assert!(pool.is_live(1));
        assert_eq!((pool.first_free(), pool.free_ids()), (Some(2), 1));
        // A stranger is INVALID; a seat holding blocks is BUSY and nothing moves.
        assert!(matches!(
            pool.retire(2),
            Err(AppleRefusal::MalformedStepPayload(_))
        ));
        assert!(matches!(pool.retire(1), Err(AppleRefusal::StillHeld(_))));
        assert_eq!((pool.held_blocks(1), pool.is_live(1)), (2, true));
        // After the blocks go back the retire is served, the promise goes with it, the id is free.
        assert_eq!(pool.reserve(1, 64).expect("promised"), None);
        pool.truncate(1, 0).expect("given back");
        pool.retire(1).expect("retired");
        assert_eq!((pool.first_free(), pool.free_ids()), (Some(1), 2));
        assert_eq!(pool.free_blocks(), 6, "a retired seat keeps no promise");
        assert!(matches!(
            pool.retire(1),
            Err(AppleRefusal::MalformedStepPayload(_))
        ));
        assert!(matches!(
            pool.retire(3),
            Err(AppleRefusal::MalformedStepPayload(_))
        ));
    }

    /// **Two seats over a pool of five blocks**: each maps only what it reaches, its row on the
    /// device says which physical blocks those are (one slack entry repeating the last, no block past it), the two
    /// rows never share a block, a promise is kept from the other seat, a shortfall is an answer
    /// naming both numbers, a step past the pool maps nothing, and truncation and release give
    /// every block back.
    ///
    /// **Mutation.** Send no row after a mapping, map a seat's blocks for the other, let a seat
    /// take what another was promised, or keep a released seat's blocks: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn two_seats_share_one_pool_and_give_it_back() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let mut pool = SeatPool::new(
            &device,
            1024,
            128,
            SeatPlan {
                seats: 2,
                window: 60,
                pool_blocks: 5,
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        // 60 positions are rounded to four blocks of 16.
        assert_eq!(
            (pool.seats(), pool.window(), pool.pool_blocks()),
            (2, 64, 5)
        );
        assert_eq!(pool.free_blocks(), 5);
        assert!(matches!(
            pool.admit(2),
            Err(AppleRefusal::MalformedStepPayload(_))
        ));

        pool.map_through(0, 20).expect("two blocks");
        assert_eq!((pool.held_blocks(0), pool.free_blocks()), (2, 3));
        let first = entries(&pool, 0);
        assert_eq!(first.len(), 5, "four blocks and the slack entry");
        assert_ne!(first[0], first[1]);
        // one slack entry repeats the last block, and every entry past it names no block (`BlockTable::SLACK_ENTRIES`,
        // the tail rule of 2026-12-05)
        assert_eq!(first[2], first[1], "{first:?}");
        assert!(
            first[3..]
                .iter()
                .all(|entry| *entry == tenta_cache::capacity::UNMAPPED),
            "{first:?}"
        );

        // Seat 0 is promised its whole window: two more blocks are kept from seat 1.
        assert_eq!(pool.reserve(0, 64).expect("promised"), None);
        assert_eq!(pool.reserve(1, 64).expect("a shortfall"), Some((4, 1)));
        assert_eq!(pool.reserve(1, 16).expect("one block"), None);
        pool.map_through(1, 16).expect("seat 1's block");
        let second = entries(&pool, 1);
        assert!(!first[..2].contains(&second[0]), "{first:?} {second:?}");
        // The pool is spent but for seat 0's promise: seat 1 cannot map a second block, and the
        // refusal maps nothing.
        assert!(pool.map_through(1, 32).is_err());
        assert_eq!((pool.held_blocks(1), pool.free_blocks()), (1, 2));
        pool.map_through(0, 64).expect("seat 0's promise");
        assert_eq!(pool.free_blocks(), 0);

        // Truncation gives back what is above the cut, and the held positions follow.
        pool.set_held(0, 64);
        assert_eq!(pool.truncate(0, 16).expect("cut"), 3);
        assert_eq!(
            (pool.held(0), pool.held_blocks(0), pool.free_blocks()),
            (16, 1, 3)
        );
        pool.set_occupancy(1, 0.0015);
        assert_eq!(pool.occupancy(1), 1_500_000);
        pool.release(1).expect("released");
        assert_eq!((pool.held_blocks(1), pool.free_blocks()), (0, 4));
        assert_eq!(pool.occupancy(1), u64::MAX);
        pool.release(0).expect("released");
        assert_eq!(pool.free_blocks(), 5);
        // A whole window fits again once both are back.
        assert_eq!(pool.reserve(1, 64).expect("promised"), None);
    }

    /// **A published prefix is held once however many rows map it.** Seat 0 maps three blocks and
    /// publishes two; seat 1 adopts them and maps one of its own; the pool counts five distinct
    /// blocks, not six; both rows name the same two physical blocks first; a pass below the frozen
    /// positions is the engine's to refuse (`frozen_positions`), a cut inside a frozen block is
    /// refused here, and giving the seats and then the handle back returns every block.
    ///
    /// **Mutation.** Count a shared block per row, map the adopter's tail over the shared blocks,
    /// free a block while a handle holds it, or let a cut keep part of a frozen block: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_shared_prefix_is_held_once_and_freed_by_its_last_holder() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let mut pool = SeatPool::new(
            &device,
            1024,
            128,
            SeatPlan {
                seats: 2,
                window: 64,
                pool_blocks: 8,
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        pool.map_through(0, 48).expect("three blocks");
        pool.set_held(0, 48);
        assert!(pool.share(0, 0).is_err(), "no blocks");
        assert!(pool.share(0, 20).is_err(), "not whole blocks");
        assert!(pool.share(0, 64).is_err(), "more than the seat holds");
        let handle = pool.share(0, 32).expect("two blocks");
        assert_eq!(handle.len(), 2);
        assert_eq!(pool.frozen_positions(0), 32);
        assert_eq!(pool.free_blocks(), 5, "publishing spends no block");

        pool.adopt(1, &handle).expect("adopted");
        assert_eq!(
            (pool.held(1), pool.held_blocks(1), pool.frozen_positions(1)),
            (32, 2, 32)
        );
        assert_eq!(pool.free_blocks(), 5, "attaching spends no block");
        assert!(pool.adopt(1, &handle).is_err(), "a seat that holds blocks");
        pool.map_through(1, 48).expect("the adopter's own block");
        assert_eq!(pool.free_blocks(), 4);
        let (first, second) = (entries(&pool, 0), entries(&pool, 1));
        assert_eq!(first[..2], second[..2], "the same two physical blocks");
        assert_ne!(first[2], second[2], "the tails are each seat's own");

        // Nobody frees what a handle holds: seat 0 cut to nothing returns only its own block.
        assert_eq!(pool.prefix_holding(&handle, 0), (0, 1));
        assert!(pool.truncate(1, 20).is_err(), "a cut inside a frozen block");
        assert_eq!(pool.truncate(0, 0).expect("cut"), 1);
        assert_eq!(pool.free_blocks(), 5);
        pool.release(1).expect("released");
        assert_eq!(
            pool.prefix_holding(&handle, 1),
            (2, 0),
            "only the handle holds them"
        );
        assert_eq!(pool.unshare(&handle).expect("given back"), 2);
        assert_eq!(pool.free_blocks(), 8);
        assert!(pool.unshare(&handle).is_err(), "a reference never taken");
    }

    /// **The table hands out only the blocks the buffers hold, and a growth goes ahead of the ask** (ADR-0069 A2-3):
    /// a pool cut for 32 blocks of a 100-block range maps 32 and refuses a 33rd; the backing a pass past them needs is
    /// the 33rd block, and the growth it asks cuts a quarter past what is cut, a whole 256 blocks, at most
    /// the pool (100); once cut, every extent is backed and the 33rd maps. The host is told the free blocks the pool
    /// can still grow into.
    ///
    /// **Mutation.** Hand out a block past the buffers, back no whole extent for the pass, grow to exactly the ask, or
    /// leave the extents behind a commit: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn the_table_hands_out_only_what_the_buffers_hold_and_a_growth_goes_ahead() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let mut pool = SeatPool::new(
            &device,
            1024,
            128,
            SeatPlan {
                seats: 2,
                window: 64 * 16,
                pool_blocks: 100,
                cache: crate::placement::CacheKind::Half,
                budget: None,
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        pool.start_lazy(32, 2).expect("lazy");
        assert_eq!((pool.committed_blocks(), pool.pool_blocks()), (32, 100));
        assert_eq!(pool.block_limit(), 32, "two whole extents backed");
        assert_eq!(
            pool.room_blocks(),
            100,
            "the host is told what the pool grows into"
        );
        assert_eq!(pool.backing_for(&[(0, 32 * 16)]), None);
        pool.map_through(0, 32 * 16).expect("the blocks cut");
        assert!(
            pool.map_through(0, 33 * 16).is_err(),
            "a block past the buffers"
        );
        assert_eq!(pool.backing_for(&[(0, 33 * 16)]), Some(33));
        // a quarter past 32 is 40; a whole 256 is more than the pool
        assert_eq!(pool.growth_margin(48, 0), 100);
        pool.commit(100).expect("committed");
        assert_eq!(
            pool.extents().map(|extents| extents.backed),
            Some(100_usize.div_ceil(super::EXTENT_BLOCKS))
        );
        assert_eq!(pool.block_limit(), 100);
        assert_eq!(pool.backing_for(&[(0, 33 * 16)]), None);
        pool.map_through(0, 33 * 16).expect("a 33rd once cut");
    }

    /// **A pool whose table hands out only what the buffers hold is never cut below its promises** (the fresh-context
    /// review's High of A2-3): a seat holding 100 blocks and promised 640, the caches grown for the promise, refuses a cut
    /// to 256 blocks (the table could not be limited to it, and would hand out blocks past the buffers), changing nothing;
    /// a record's cut keeps every promised block; a cut above the promises is made and the table follows it.
    ///
    /// **Mutation.** Let the cut through below the promises, or leave the table's limit behind a cut: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_pool_is_never_cut_below_its_promises() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let page = crate::platform::page_bytes().expect("a page");
        let mut pool = SeatPool::new(
            &device,
            1024,
            128,
            SeatPlan {
                seats: 2,
                window: 16_384,
                pool_blocks: 2048,
                cache: crate::placement::CacheKind::Half,
                budget: Some(256 << 20),
                account_cap: 0,
                owner: 0,
                recurrent_state_f32: false,
            },
        )
        .expect("a pool");
        pool.start_lazy(256, 2).expect("256 blocks cut");
        pool.hold_under(&ledger, 256 << 20, 2, page)
            .expect("16 MiB of caches under 256");
        assert_eq!(pool.reserve_grown(0, 640 * 16).expect("a promise"), None);
        pool.map_through(0, 100 * 16).expect("100 blocks");
        let committed = pool.committed_blocks();
        assert!(committed >= 640);
        assert!(pool.commit(256).is_err(), "a cut below the promise");
        assert_eq!(pool.committed_blocks(), committed, "nothing cut");
        assert_eq!(pool.block_limit(), committed, "the table as it was");
        // a record's cut keeps the promised blocks: its target is at least the 640 of them, in whole 256s
        if let super::RecordRoom::AfterRecut(target) = pool.record_room(1 << 30) {
            assert!(target >= 640, "a record's cut below the promise: {target}");
        }
        // above the promise the cut is made, and the table hands out no block past it
        pool.commit(768).expect("a cut above the promise");
        assert_eq!((pool.committed_blocks(), pool.block_limit()), (768, 768));
    }

    /// **A re-cut cache buffer holds what the old one held**, and the rest of it is zero.
    ///
    /// **Mutation.** Copy fewer bytes, copy into the wrong offset, or leave the new buffer
    /// uninitialised: this fails.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_regrown_buffer_keeps_its_bytes() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("the M4");
        let mut old = device.allocate(4096).expect("a buffer");
        for (index, byte) in old.as_bytes_mut().iter_mut().enumerate() {
            *byte = (index % 251) as u8 + 1;
        }
        let grown =
            super::regrown(&device, crate::device::HeldAs::Fixed, &old, 16384).expect("regrown");
        assert_eq!(grown.as_bytes().len(), 16384);
        assert_eq!(&grown.as_bytes()[..4096], old.as_bytes());
        assert!(grown.as_bytes()[4096..].iter().all(|byte| *byte == 0));
    }

    /// **A pool ends at the device's longest buffer**: 32 KiB a block within 4 GiB are 131,072 blocks, a block that does not
    /// divide it is left out, and a pool that asked for less keeps what it asked.
    ///
    /// **Mutation.** The cap left out, or rounded up, asks for a buffer past the longest.
    #[test]
    fn a_pool_ends_at_the_devices_longest_buffer() {
        let blocks = |asked| super::blocks_of_a_buffer(asked, 32 << 10, (4 << 30) + 1);
        assert_eq!((blocks(200_000), blocks(2_048)), (131_072, 2_048));
        assert_eq!(super::blocks_of_a_buffer(9, 3 << 10, 10 << 10), 3);
    }

    /// **A pool grown in place keeps its pages, its bytes and one charge**: the longer buffers begin at the old ones'
    /// addresses, hold what those held and zero past it, and the ledger counts each page once, before and after the old
    /// ones go. A cut takes pages of its own and gives the rest back.
    ///
    /// **Mutation.** Copying the caches on a growth moves them, charging the longer buffer whole counts the kept part twice,
    /// dropping the old charge in [`MetalDevice::replace`] counts it never, and leaving `TWICE_COUNTED_BYTES` out counts
    /// it twice while both buffers stand: each fails here.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_pool_grown_in_place_keeps_its_pages_and_one_charge() {
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("a device").alone();
        assert!(
            device.grows_in_place(),
            "this device grows a buffer in place"
        );
        let page = crate::platform::page_bytes().expect("a page") as usize;
        let held = crate::device::HeldAs::Fixed;
        let empty = device.ledger();
        let mut caches: Vec<_> = (0..9)
            .map(|_| {
                device
                    .allocate_growing(held, 2 * page, 64 * page)
                    .expect("a cache")
            })
            .collect();
        for (at, cache) in caches.iter_mut().enumerate() {
            cache.write(&filled(at, 2 * page)).expect("written");
        }
        let addresses = |caches: &[super::MetalBuffer]| -> Vec<_> {
            caches
                .iter()
                .map(|cache| cache.as_bytes().as_ptr())
                .collect()
        };
        let recut = |caches: &[super::MetalBuffer], bytes: usize, moves: &[(u32, u32)]| {
            let cuts: Vec<_> = caches.iter().map(|cache| (cache, bytes, page)).collect();
            super::recut_set(&device, held, &cuts, moves)
                .expect("re-cut")
                .into_iter()
                .enumerate()
        };
        let before = addresses(&caches);
        let counted = device.device_allocated_bytes();
        for pages in [5, 5, 64] {
            let once = counted + 9 * (pages - 2) * page;
            let longer = recut(&caches, pages * page, &[]);
            assert_eq!(device.device_allocated_bytes(), once, "while both stand");
            device.replace(&mut caches, longer);
            assert_eq!(addresses(&caches), before, "{pages} pages");
            let totals = device.ledger();
            assert_eq!(totals.buffers, empty.buffers + 9);
            assert_eq!(device.device_allocated_bytes(), once, "the old ones gone");
            assert_eq!(
                totals.requested_bytes,
                empty.requested_bytes + 9 * pages * page
            );
            assert_eq!(
                totals.allocated_bytes,
                empty.allocated_bytes + 9 * pages * page
            );
        }
        for (at, cache) in caches.iter_mut().enumerate() {
            let (kept, fresh) = cache.as_bytes_mut().split_at_mut(2 * page);
            assert_eq!(kept, filled(at, 2 * page));
            assert!(fresh.iter().all(|byte| *byte == 0));
            fresh[61 * page..].copy_from_slice(&filled(at + 9, page));
        }
        // block 63 moves to block 2 as the pool is cut to three
        let cut = recut(&caches, 3 * page, &[(63, 2)]);
        device.replace(&mut caches, cut);
        assert_eq!(
            device.ledger().allocated_bytes,
            empty.allocated_bytes + 9 * 3 * page
        );
        for (at, cache) in caches.iter().enumerate() {
            assert_eq!(cache.as_bytes()[..2 * page], filled(at, 2 * page));
            assert_eq!(cache.as_bytes()[2 * page..], filled(at + 9, page));
            assert_eq!(cache.reach(), Some(64 * page), "a cut pool grows again");
        }
        drop(caches);
        assert_eq!(device.ledger(), empty);
    }

    /// **A pass behind a growth reads what the pass before it wrote.** Metal orders two passes by the buffers they name, and
    /// the longer buffer is another one to it, so the last pass over the old one ends before the longer one takes its place:
    /// a batch keeps its buffers borrowed until it was waited for, and a chained round, which does not, is refused where it
    /// would grow the pool and completed before any other word. Each of 300 passes writes one buffer from every word of the
    /// other, while the longer buffers of the next one lie over the same pages.
    ///
    /// **Mutation.** Longer buffers in pages of their own that copy the old ones as they are made: the pass is lost.
    #[test]
    #[ignore = "opens the Metal device"]
    fn a_pass_behind_a_growth_reads_what_the_pass_before_it_wrote() {
        const GROWTHS: usize = 300;
        const FIRST: usize = 64;
        let _turn = device_turn();
        let device = MetalDevice::open_default().expect("a device").alone();
        let page = crate::platform::page_bytes().expect("a page") as usize;
        let held = crate::device::HeldAs::Fixed;
        let library = device
            .compile(
                r"
#include <metal_stdlib>
using namespace metal;
kernel void next_words(device const uint *from [[buffer(0)]], constant uint &words [[buffer(1)]],
                       device uint *to [[buffer(2)]], uint at [[thread_position_in_grid]]) {
    to[at] = from[(at * 7 + 1) % words] * 5 + at;
}
",
            )
            .expect("the source compiles");
        let next = device.pipeline(&library, "next_words").expect("its kernel");
        let mut caches: Vec<_> = (0..2)
            .map(|_| {
                device
                    .allocate_growing(held, FIRST * page, (FIRST + GROWTHS) * page)
                    .expect("a cache")
            })
            .collect();
        let mut expected = [vec![0_u32; FIRST * page / 4], vec![0; FIRST * page / 4]];
        for round in 0..GROWTHS {
            let (from, to) = (round % 2, 1 - round % 2);
            let bytes = caches[0].byte_len();
            let words = bytes / 4;
            let cuts: Vec<_> = caches.iter().map(|old| (old, bytes + page, page)).collect();
            let longer = super::recut_set(&device, held, &cuts, &[]).expect("longer");
            let mut batch = device.batch(&mut caches).expect("a batch");
            batch
                .encode(|set| {
                    let ([from], [to]) = set.slots([from], [to])?;
                    Ok(crate::device::MetalDispatch::checked(
                        &next,
                        vec![
                            crate::device::MetalBinding::Read(from),
                            crate::device::MetalBinding::Inline(
                                (words as u32).to_le_bytes().to_vec(),
                            ),
                            crate::device::MetalBinding::Write(to),
                        ],
                        [words / 256, 1, 1],
                        [256, 1, 1],
                    ))
                })
                .expect("encoded");
            batch.finish().expect("the pass");
            device.replace(&mut caches, longer.into_iter().enumerate());
            expected[to] = (0..words)
                .map(|at| {
                    expected[from][(at * 7 + 1) % words]
                        .wrapping_mul(5)
                        .wrapping_add(at as u32)
                })
                .collect();
            for one in &mut expected {
                one.resize(words + page / 4, 0);
            }
        }
        for (cache, expected) in caches.iter().zip(&expected) {
            let words = cache.as_bytes().as_chunks::<4>().0;
            let wrong = words
                .iter()
                .zip(expected)
                .filter(|(word, expected)| u32::from_le_bytes(**word) != **expected)
                .count();
            assert_eq!((words.len(), wrong), (expected.len(), 0));
        }
    }

    /// A buffer of `len` bytes whose every byte names its buffer and place.
    fn filled(buffer: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|at| (at.wrapping_mul(31) ^ buffer.wrapping_mul(97)) as u8)
            .collect()
    }

    /// **A body's pieces**, scrambled over `buffers` buffers of `len` bytes: lengths from a few
    /// hundred bytes to past a task, disjoint inside each buffer, in no address order.
    fn scrambled(
        buffers: usize,
        len: usize,
        count: usize,
        long: usize,
    ) -> Vec<(usize, std::ops::Range<usize>)> {
        let mut pieces = Vec::new();
        let mut next = vec![0_usize; buffers];
        for piece in 0..count {
            let buffer = (piece * 7 + 3) % buffers;
            let size = if piece == count / 2 {
                long
            } else {
                300 + (piece * 7919) % 40_000
            };
            let start = next[buffer];
            if start + size > len {
                continue;
            }
            next[buffer] = start + size + (piece % 3) * 64;
            pieces.push((buffer, start..start + size));
        }
        // no address order: every third piece moves to the front
        let (mut front, back): (Vec<_>, Vec<_>) = pieces
            .into_iter()
            .enumerate()
            .partition(|(index, _)| index % 3 == 0);
        front.reverse();
        front.extend(back);
        front.into_iter().map(|(_, piece)| piece).collect()
    }

    /// **A long body window read on the shared workers is the sequential loop's, byte for byte**
    /// (groups 30, 43 and 44's reads): pieces over four buffers in no address order, one past a task,
    /// the window past [`super::PARALLEL_COPY_BYTES_LEAST`].
    ///
    /// **Mutation.** Drop the last short task, cut a task past [`super::COPY_TASK_BYTES`] wrongly, or
    /// lay a piece where the next one starts: this fails.
    #[test]
    fn a_long_body_read_on_the_workers_is_the_sequential_reads_bytes() {
        let buffers: Vec<Vec<u8>> = (0..4).map(|buffer| filled(buffer, 24 << 20)).collect();
        let sources: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
        let pieces = scrambled(4, 24 << 20, 3000, 9 << 20);
        let total: usize = pieces.iter().map(|(_, range)| range.len()).sum();
        assert!(
            total > super::PARALLEL_COPY_BYTES_LEAST * 4,
            "a window long enough for the workers"
        );
        let mut expected = Vec::with_capacity(total);
        for (buffer, range) in &pieces {
            expected.extend_from_slice(&sources[*buffer][range.clone()]);
        }
        let mut got = vec![0_u8; total];
        super::copy_out(&sources, &pieces, &mut got);
        assert!(got == expected, "the parallel read's bytes");
    }

    /// **A long body window written on the shared workers is the sequential loop's, byte for byte**
    /// (groups 43 and 44's imports): every piece's range written with its part of the source, every
    /// byte outside the pieces left as it was.
    ///
    /// **Mutation.** Carve a span from the buffer's start instead of past the bytes consumed, or skip
    /// a buffer's last piece: this fails.
    #[test]
    fn a_long_body_write_on_the_workers_is_the_sequential_writes_bytes() {
        let len = 24 << 20;
        let pieces = scrambled(4, len, 3000, 9 << 20);
        let total: usize = pieces.iter().map(|(_, range)| range.len()).sum();
        let source = filled(9, total);
        let mut expected: Vec<Vec<u8>> = (0..4).map(|buffer| filled(buffer, len)).collect();
        let mut at = 0;
        for (buffer, range) in &pieces {
            expected[*buffer][range.clone()].copy_from_slice(&source[at..at + range.len()]);
            at += range.len();
        }
        let mut got: Vec<Vec<u8>> = (0..4).map(|buffer| filled(buffer, len)).collect();
        let mut targets: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
        super::copy_in(&mut targets, &pieces, &source);
        assert!(
            got == expected,
            "the parallel write's bytes, and every byte outside the pieces"
        );
    }

    /// **A body whose pieces share bytes (a block named twice) is written in order, the last piece
    /// winning**, as the sequential loop wrote it; and a short window is the caller's own copy.
    ///
    /// **Mutation.** Run an overlapping body over the workers, or drop the overlap check: this fails
    /// (or the carve panics).
    #[test]
    fn an_overlapping_or_short_body_is_written_as_the_sequential_loop_wrote_it() {
        let len = 16 << 20;
        let pieces = vec![(0, 0..(10 << 20)), (1, 0..4096), (0, (4 << 20)..(12 << 20))];
        let total: usize = pieces.iter().map(|(_, range)| range.len()).sum();
        let source = filled(5, total);
        let mut expected: Vec<Vec<u8>> = (0..2).map(|buffer| filled(buffer, len)).collect();
        let mut at = 0;
        for (buffer, range) in &pieces {
            expected[*buffer][range.clone()].copy_from_slice(&source[at..at + range.len()]);
            at += range.len();
        }
        let mut got: Vec<Vec<u8>> = (0..2).map(|buffer| filled(buffer, len)).collect();
        let mut targets: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
        super::copy_in(&mut targets, &pieces, &source);
        assert!(got == expected, "the last piece wins where two share bytes");
        // a short window: the caller's loop
        let short = vec![(1, 100..612), (0, 0..256)];
        let sources: Vec<&[u8]> = expected.iter().map(Vec::as_slice).collect();
        let mut out = vec![0_u8; 768];
        super::copy_out(&sources, &short, &mut out);
        assert!(out[..512] == expected[1][100..612] && out[512..] == expected[0][..256]);
    }
}
