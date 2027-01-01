// =============================================================================
// File: draft_contexts.rs
// Description: The host half of the causal DFlash drafters (Gemma 4 31B's, ADR-0016 amendment of 2026-12-07; Qwen4
//              35B-A3B's DFlash 2, ADR-0016 amendment of 2026-12-09) that every backend shares:
//              the context pool's block table over every seat and its bookkeeping (each seat's context end, the drafts a
//              verify named ahead and kept for their asks, the published prefixes' blocks), the chain rule of a seat that
//              drafts, the tap plan, the table of the bytes the drafter's buffers take, and the drafter's part of a prefix
//              image (ADR-0054 amendment of 2026-12-11: what a handle carries out, what an import adopts). A backend supplies the device
//              side: its buffers, the captures inside its pass, the append and draft dispatches and their kernels.
// Example: let mut contexts = DraftContexts::new(seats, window, shape.kv_width())?; let runs = contexts.plan_append(&runs, &mut write)?;
// =============================================================================

//! **One pool of positions over every seat.** The drafter's context keys and values are half precision, a block of
//! [`DRAFT_BLOCK`] positions at a time from one pool shared by every seat (every seat's served window where it is backed as
//! records of `P`, [`DraftContexts::size_by_need`]; [`GEMMA4_DRAFT_POSITIONS`] where it is backed whole), a block of
//! every drafter layer under one entry of the seat's row of the [`BlockTable`]. The device reads a position `p` of a seat at
//! block `row[p / 16]`, offset `p % 16`, in each layer's arena. A seat's context covers its positions `base .. held`: the
//! rows the target folded there were appended. A seat whose context the pool cannot hold (once the published prefixes'
//! blocks were given back, oldest first), or whose target started past what it holds, drafts nothing until it starts again:
//! its proposals are the empty answer, and the target's text is the target's.
//!
//! **The sliding layers keep only their window** where a backend asks for rings ([`DraftContexts::ring_windows`], 2026-12-09,
//! as vLLM's sliding cache groups): the table then addresses the full layers alone, and each seat that holds a context holds
//! one of [`RINGS`] rings of at most [`RING_BLOCKS`] blocks for the sliding layers, read through the ring's own row of the
//! table (`ring[b mod RING_BLOCKS]` at block `b`). **A ring holds only the blocks its context reaches** (2026-12-10): its
//! blocks come one at a time, lowest first, from the rings' one pool as its context's reach grows, so a short context
//! costs what its blocks cost and a long one the window's [`RING_BLOCKS`]. The rings' pool is backed in extents of its
//! own, records of `P` like the table's.
//!
//! **A drafter whose every layer slides keeps every layer in the rings** (RadixArk's Qwen4 35B-A3B DFlash 2 drafter,
//! 2026-12-09): it has no full layer, so the table's blocks back nothing on the device (they are the seats' bookkeeping),
//! and its rings are as many as its seats ([`DraftContexts::ring_windows`]'s count), every seat that drafts holding one.
//!
//! **The draft block, the heads and the taps are the shape's** ([`DFlashShape::block_size`], `heads`, `kv_heads`,
//! `target_layers`): the pool's block stays [`DRAFT_BLOCK`], and a draft block of at most one pool block is mapped as a
//! block of sixteen is. A DFlash 2 drafter's convolutions and selector have their buffers in [`DrafterBuffers`].
//!
//! **What moved here** (from AMD's `kernels::gemma4::dflash`, so AMD, NVIDIA and later backends run one definition): the
//! block table and every seat's figures, the published prefixes' references, the plan of an append and of a draft call (the
//! asks answered from a draft kept for them, the others drafted with every seat whose last verify named its next anchor), the
//! greedy acceptance a verify's picks say a seat drafts at next, the chain rule and the buffers' bytes.

use std::collections::HashMap;
use std::io;

use tenta_cache::capacity::{BlockTable, CacheGeometry, MappedRow};
use tenta_execution_artifact::DFlashShape;

/// Positions of a block of the context pool, of a draft block and of a tile of the attention.
pub const DRAFT_BLOCK: usize = 16;
/// **Positions the drafter's context pool holds over every seat where it is backed whole** (beside a target with no one
/// byte budget): 65,536 positions of the keys and values (the host plans the drafter's bytes from it). A pool sized by
/// need ([`DraftContexts::size_by_need`]) addresses every seat's served window instead, as records of `P`.
pub const GEMMA4_DRAFT_POSITIONS: usize = 65_536;
/// **The most blocks a pool sized by need addresses** (the target's own table's reach, ABI 74's `most_pool_bytes`):
/// 2,097,152 positions, so a pool's address range stays bounded whatever seats and window are served.
pub const DRAFT_POOL_MOST_BLOCKS: usize = 1 << 17;
/// Requests one draft pass carries at most.
pub const DRAFT_REQUESTS: usize = 8;
/// **The blocks one extent of the context pool holds where it is backed as records of `P`** (the coordinator's design of
/// 2026-12-08, [`DraftContexts::back_in_extents`]): one 2 MiB allocation granule of a layer's keys, 64 blocks of 16 rows
/// of 1,024 halves, so an extent over Gemma 4 31B's five layers' keys and values is 20 MiB, 1,024 positions.
pub const CONTEXT_EXTENT_BLOCKS: usize = 64;

/// **The blocks one extent of a pool holds at a key row of `kv_width` halves where a device maps `granule` bytes at a
/// time** (2026-12-11): as many as fill one granule of a layer's keys, so an extent is charged what it holds. Gemma 4's
/// key row of 1,024 fills a 2 MiB granule with [`CONTEXT_EXTENT_BLOCKS`] blocks; Qwen4-35B-A3B's DFlash 2 drafter's row
/// of 256 fills it with 256, where 64 blocks left three quarters of every granule unused (a drafting seat's ring charged
/// 62,914,560 bytes of `P` against 11,141,120 it holds; its rings' pool is laid out a ring's piece an extent since,
/// [`shared_drafter_ring_extent_blocks`]). At least one block.
#[must_use]
pub const fn extent_blocks_of(kv_width: usize, granule: usize) -> usize {
    let block = DRAFT_BLOCK * kv_width * 2;
    if block == 0 || granule <= block {
        1
    } else {
        granule / block
    }
}

/// **The blocks of the rings' pool one ring is charged where an extent holds `extent_blocks` blocks**: the extent itself
/// where it holds a whole ring (the ring's own piece, [`DraftContexts::ring_extent_blocks`]), else the ring's
/// [`RING_BLOCKS`], the rings packing the pool's extents.
#[must_use]
pub const fn ring_record_blocks(extent_blocks: usize) -> usize {
    if extent_blocks >= RING_BLOCKS {
        extent_blocks
    } else {
        RING_BLOCKS
    }
}

/// **The bytes of `P` one drafting seat's ring takes beside a drafter whose every layer slides** (the shared DFlash 2
/// drafter, Qwen4-35B-A3B's, which keeps a ring a seat, [`ring_count`]), on a device that maps `granule` bytes at a time:
/// **one ring of every layer's keys and values, in one piece of its own** rounded up to whole granules. Each ring is backed
/// in its own extent of the rings' pool ([`shared_drafter_ring_extent_blocks`]; 2026-12-11, the review of a34e1a87c: rings
/// packed lowest first into shared extents backed more than their records, two Qwen4 seats about 41.9 MB against 22.3 MB
/// priced, and a ring freed out of order pinned every extent below the highest held), and that extent spans every layer's
/// slice of the ring (a ring a granule a layer's keys left nearly half of each granule unused: 20,971,520 bytes a seat),
/// so a seat's record is what its ring holds backed: Qwen4's ten slices of 1,114,112 bytes, 11,141,120, in six 2 MiB
/// granules, 12,582,912 bytes. `None` for a drafter with a full layer (its contexts are promised with their seat's
/// blocks).
#[must_use]
pub fn shared_drafter_seat_record_bytes(shape: &DFlashShape, granule: usize) -> Option<u64> {
    if !shape.every_layer_slides() {
        return None;
    }
    let granule = granule.max(1);
    Some(((shape.layers * 2 * ring_bytes(shape.kv_width())).div_ceil(granule) * granule) as u64)
}

/// **The blocks one extent of the rings' pool spans beside a drafter whose every layer slides**, a ring's piece
/// ([`shared_drafter_seat_record_bytes`]) over a block of one layer's keys: the device lays ring `k`'s piece at `k` times
/// the piece's bytes and each layer's keys and values one ring's slice after another inside it, so a layer's block `b`
/// lies at its slice's address plus `b` blocks whatever the ring (Qwen4: 1,536 blocks of 8,192 bytes, a 12 MiB piece).
/// Stated to [`DraftContexts::ring_extent_blocks`]; at least a whole ring, so each ring has an extent of its own. `None`
/// for a drafter with a full layer.
#[must_use]
pub fn shared_drafter_ring_extent_blocks(shape: &DFlashShape, granule: usize) -> Option<usize> {
    let piece = shared_drafter_seat_record_bytes(shape, granule)? as usize;
    let row = DRAFT_BLOCK * shape.kv_width() * 2;
    (row > 0).then(|| (piece / row).max(RING_BLOCKS))
}

/// **The shape a layered drafter is cut by, and whether its windowed layers are non-causal**: a drafter that names no
/// windows of its own but one radius every layer attends under, non-causal (a DFlash 2 drafter's `radius`, Meta's for Muse
/// Glimmer: 2,047, ADR-0016 amendment of 2026-12-19), keeps each layer's window in a ring as a sliding layer does, its
/// rows seeing the block's later rows too; any other shape is its own. The one normalisation the devices that lay such a
/// drafter (NVIDIA's dense engine, AMD's Gemma drafter) and the host that prices its rings
/// ([`packed_ring_seat_record_bytes`]) read (the review of 4c2748e3a, its H4: the host priced the shape before it, 80 MiB
/// a Muse seat where the card lays 60).
#[must_use]
pub fn layered_shape(shape: &DFlashShape) -> (DFlashShape, bool) {
    if shape.has_layer_windows() || shape.radius == 0 {
        return (shape.clone(), false);
    }
    let mut layered = shape.clone();
    layered.windows = vec![Some(shape.radius); shape.layers];
    (layered, true)
}

/// **The bytes of one extent of one arena of a drafter's contexts**: `extent_blocks` blocks of a key row of `kv_width`
/// halves.
#[must_use]
pub const fn extent_bytes(kv_width: usize, extent_blocks: usize) -> usize {
    extent_blocks * DRAFT_BLOCK * kv_width * 2
}

/// **The bytes of `P` one drafting seat's ring takes where the rings pack the pool's extents** (a drafter whose every
/// layer slides on a device that backs its rings' pool in extents of `extent_blocks` blocks a ringed arena and states no
/// piece a ring, [`DraftContexts::ring_promised_extents`]'s packed road): a whole ring's [`RING_BLOCKS`] blocks span at
/// most `RING_BLOCKS.div_ceil(extent_blocks)` extents not yet backed, each one extent of every layer's keys and values
/// ([`extent_bytes`]). Muse Glimmer's layered drafter on NVIDIA's dense engine: three extents of ten 2 MiB arenas,
/// 62,914,560 bytes. `None` for a drafter with a full layer (its contexts are promised with their seat's blocks).
#[must_use]
pub fn packed_ring_seat_record_bytes(shape: &DFlashShape, extent_blocks: usize) -> Option<u64> {
    if !shape.every_layer_slides() {
        return None;
    }
    let extent_blocks = extent_blocks.max(1);
    Some(
        (shape.layers
            * 2
            * RING_BLOCKS.div_ceil(extent_blocks)
            * extent_bytes(shape.kv_width(), extent_blocks)) as u64,
    )
}

/// **The radius of the drafter's sliding layers** ([`gemma4_drafter_shape`] admits this one): a query at `q` attends the
/// positions from `q - 2047` on.
pub const DRAFT_RADIUS: usize = 2047;
/// **The most blocks one ring of the sliding layers holds** (2026-12-09, as vLLM's sliding cache groups keep only the
/// window): the window's 128 blocks and eight past them, for the draft's two blocks, the block a window starts inside and a
/// verify's rewind. A seat's row of the ring table names the ring's block of slot `b mod RING_BLOCKS` at its block `b`, so a
/// position written overwrites the one [`RING_BLOCKS`] blocks behind it, which no query of the window reads again (the
/// sliding program walks from the block of `q - 2047`). A ring takes a slot's block only once its context reaches it.
pub const RING_BLOCKS: usize = (DRAFT_RADIUS + 1).div_ceil(DRAFT_BLOCK) + 8;
/// **The rows of an append run a ring takes**: its last ones, so one dispatch never writes a ring block twice; the rows
/// before them lie behind the window of any draft that follows the run.
pub const RING_APPEND_ROWS: usize = (RING_BLOCKS - 4) * DRAFT_BLOCK;
/// **The rings of the pool**: as many as the full pool's positions hold, so the sliding layers never reserve more than
/// they did when every layer kept every position.
pub const RINGS: usize = GEMMA4_DRAFT_POSITIONS / DRAFT_BLOCK / RING_BLOCKS;

/// **The bytes of one sliding layer's keys (or values) over the rings' pool**, half precision at a key row of `kv_width`.
#[must_use]
pub const fn ring_arena_bytes(kv_width: usize) -> usize {
    RINGS * ring_bytes(kv_width)
}

/// A causal draft's contiguous KV suffix. A device may write the target's
/// verification rows before the sampler knows how many it will accept.
/// Only a committed end can authorize a read. The ring must have room for
/// the visible past and a whole verification pass at once.
#[derive(Clone, Copy, Default)]
pub struct DraftWindow {
    first: usize,
    end: usize,
    written: usize,
}

impl DraftWindow {
    /// Whether all positions the next proposal reads are committed, with
    /// no pending verification. Empty seats have no anchor to follow.
    #[must_use]
    pub fn ready(self, position: usize, past: usize) -> bool {
        position != 0
            && position == self.end
            && self.written == self.end
            && self.first <= position.saturating_sub(past)
    }

    /// The device wrote these rows. A skip, rewind or restored target
    /// prefix starts a new suffix. Adjacent runs need no extra commit.
    pub fn extend(&mut self, positions: std::ops::Range<usize>, capacity: usize) {
        if positions.is_empty() || positions.len() > capacity {
            *self = Self::default();
            return;
        }
        if self.written != positions.start {
            self.first = positions.start;
            self.end = positions.start;
        }
        self.written = positions.end;
        self.first = self.first.max(self.written.saturating_sub(capacity));
    }

    /// Publish only the accepted prefix of the written runs. If the
    /// target resumes somewhere else, it carries no proof of draft rows.
    pub fn commit(&mut self, position: usize) {
        if position < self.end || position > self.written || position < self.first {
            *self = Self::default();
            return;
        }
        self.end = position;
        self.written = position;
    }
}

#[cfg(test)]
mod draft_window_tests {
    use super::DraftWindow;

    #[test]
    fn only_a_committed_contiguous_suffix_can_start_a_proposal() {
        let mut own = DraftWindow::default();
        for bad in [2..2, 1..13] {
            own.extend(0..5, 8);
            own.commit(5);
            assert!(own.ready(5, 5));
            own.extend(bad, 8);
            assert!(!own.ready(5, 5));
        }
        own.extend(5..10, 8);
        assert!(!own.ready(10, 5));
        own.commit(10);
        assert!(own.ready(10, 5));
        own.extend(10..11, 8);
        own.extend(11..13, 8);
        assert!(!own.ready(10, 5));
        own.commit(10);
        assert!(own.ready(10, 5));
        own.extend(10..14, 8);
        own.commit(10);
        assert!(!own.ready(10, 5));
        own.extend(4..5, 8);
        own.commit(5);
        assert!(!own.ready(5, 5));
        own.extend(5..9, 8);
        own.commit(9);
        assert!(own.ready(9, 5));
    }
}

/// **The bytes of one whole ring of one sliding layer's keys (or values)**, half precision at a key row of `kv_width`.
#[must_use]
pub const fn ring_bytes(kv_width: usize) -> usize {
    RING_BLOCKS * DRAFT_BLOCK * kv_width * 2
}

/// **The blocks behind a position a draft there reads in a sliding layer** (a whole block's position: the block of
/// `q - DRAFT_RADIUS` on): what a ring must still hold at a published prefix's end for the prefix to keep its window.
pub const WINDOW_BLOCKS: usize = DRAFT_RADIUS.div_ceil(DRAFT_BLOCK);

/// **A ring the device copies, block for block** (2026-12-09, the prefix window): every sliding layer's keys and values of
/// each of one ring's blocks into the other ring's block of the same slot, `(from, to)` blocks of the rings' pool (a block
/// `k` at `k * DRAFT_BLOCK` key rows past the layer's arena). A ring's block `b` lies in its slot `b mod RING_BLOCKS` in any
/// ring, so the copy holds the same positions where the same rows read them. [`DraftContexts::publish`] answers one from
/// the publishing seat's ring into the handle's, [`DraftContexts::attach`] one from the handle's into the attaching
/// seat's; a device that cannot run it calls [`DraftContexts::forget_window`] (a publication) or [`DraftContexts::forget`]
/// (an attach).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingCopy {
    pub blocks: Vec<(usize, usize)>,
}

/// **The drafter's part of a prefix or seat image** (ADR-0054 amendment of 2026-12-11, as ADR-0053's amendment of
/// 2026-10-25 carried it in a recurrent snapshot): a context from zero of `positions` positions, whose full layers' keys and
/// values lie in the table's `blocks` (every block the positions reach, in order) and whose sliding layers' window lies in
/// the rings' pool `window` (the rings' blocks of the table's blocks [`image_window_head`]` .. positions.div_ceil(DRAFT_BLOCK)`,
/// in order; empty without rings). A prefix's positions are whole blocks; a seat's stand anywhere, its last block copied
/// whole ([`DraftContexts::seat_image`]). A device's image of it is every full layer's keys of `blocks` then their values, layer by layer, then
/// every sliding layer's keys of `window` then their values ([`drafter_image_bytes`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftContextImage {
    pub positions: usize,
    pub blocks: Vec<u32>,
    pub window: Vec<u32>,
}

/// **The first table block a prefix image's window carries**: the block a draft at the image's end reads its sliding
/// layers from ([`WINDOW_BLOCKS`] behind the end), every later draft reading no earlier block.
#[must_use]
pub const fn image_window_head(positions: usize) -> usize {
    (positions / DRAFT_BLOCK).saturating_sub(WINDOW_BLOCKS)
}

/// **The bytes of the drafter's part of an image of `positions` positions** ([`DraftContextImage`]): `full` layers' keys and
/// values of every block the positions reach, and `sliding` layers' keys and values of the window's blocks (`sliding` zero
/// without rings), half precision at a key row of `kv_width`.
#[must_use]
pub const fn drafter_image_bytes(
    positions: usize,
    (full, sliding): (usize, usize),
    kv_width: usize,
) -> usize {
    let block = DRAFT_BLOCK * kv_width * 2;
    let blocks = positions.div_ceil(DRAFT_BLOCK);
    let window = blocks - image_window_head(positions);
    2 * block * (blocks * full + window * sliding)
}

/// **The steps since a seat's last draft ask, for a seat that never asked one** (a new seat, or one let go): a block, so it
/// chains from its first step. It stood at zero, which read every new seat as one that had just drafted: on the 31B's pair
/// at 32 clients a seat seated with nearly every prompt refused the whole round's chain for its first block of steps, every
/// round then ran unchained beside the prompts, and the gap between tokens reached 1.2 s at p99 (the drafter's cell 137 to
/// 181 tok/s against about 198 with no drafter,
/// `evidence/TF-P02-104/gemma4-31b-amd-group-drafter-under-load-20261208.md`).
pub const NEVER_ASKED: usize = DRAFT_BLOCK;

/// **The blocks of the slots both rings hold**, `(from's, to's)` in slot order: a [`RingCopy`]'s pairs.
fn ring_pairs(from: &[Option<u32>], to: &[Option<u32>]) -> Vec<(usize, usize)> {
    from.iter()
        .zip(to)
        .filter_map(|(from, to)| Some(((*from)? as usize, (*to)? as usize)))
        .collect()
}

/// **Writes a row of the table to the device**: the byte offset of the row in the table, and its bytes.
pub type RowWrite<'a> = dyn FnMut(usize, &[u8]) -> io::Result<()> + 'a;

/// **Counted passes a seat may go without asking for a draft before it stops feeding its drafter** (TF-P02-021; shared by
/// every drafter since 2026-12-09): a seat the host's gate holds plain asks nothing, and past this many counted passes
/// its context is let go, so a pass carrying it appends nothing of it and a pass of such seats alone feeds the drafter
/// nothing (the host lets a seat go after its own rounds, `tenta_serving`'s `SEAT_LET_GO_ROUNDS`, and asks it no more).
///
/// **What counts** ([`after_pass`]): +1 only for a pass that is not one seat's sequence and carries the seat as a one-row
/// run, a decode step; prompt passes, single or packed, add nothing, nor does a pass the seat is not in.
pub const DRAFTER_IDLE_PASSES: u32 = 32;

/// **The shortest length a lone request's verdict is kept for** ([`LongVerdict`]): below it a verify's cost hardly grows
/// with the length, so a request that stopped drafting there stopped for its content, which the host's gate judges
/// again for every request at no price to its prompt.
pub const LONG_VERDICT_LEAST: usize = 32_768;

/// **A lone seat's verdict holds from its length less this fraction of it** ([`LongVerdict::lost_at`]): the seat is let go
/// [`DRAFTER_IDLE_PASSES`] steps and more past its prompt, and a verify's cost a token moves little within an eighth of
/// a length, so the same prompt asked again (a few dozen positions shorter than where its first answer was let go) meets
/// the verdict.
pub const LONG_VERDICT_MARGIN: usize = 8;

/// **One long prompt in this many builds its context though the verdict says drafting lost there** ([`LongVerdict`]):
/// the probe by which long content that drafts well wins the verdict back.
pub const LONG_PROBE_REQUESTS: u32 = 16;

/// **Where a lone request last stopped drafting, kept across requests** (2026-12-09, the coordinator's option A): the
/// host's time gate (`tenta_serving`'s `lone_gate`) holds a lone request plain once a committed token of its verify rounds
/// costs more than a plain step, so it asks no draft, and its context is let go after [`DRAFTER_IDLE_PASSES`]; a seat let
/// go so alone at a length of [`LONG_VERDICT_LEAST`] or more keeps that length here (the least of them). A prompt ending
/// there or past it builds no context: its rows are the drafter's 0.3 to 0.8 % of a 112K prompt's time (R9700, Gemma 4
/// 31B) that a request held plain never reads. One such prompt in [`LONG_PROBE_REQUESTS`] builds its context anyway and
/// is judged afresh, and a seat that still asked drafts when it was released past the length lifts it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LongVerdict {
    /// The least length a lone request stopped drafting at, `None` where none did.
    pub lost_from: Option<usize>,
    /// Long prompts that met the verdict since the start: every [`LONG_PROBE_REQUESTS`]-th builds its context.
    pub met: u32,
}

impl LongVerdict {
    /// **Whether a prompt ending at `end` builds its context**: below the verdict always; at or past it one in
    /// [`LONG_PROBE_REQUESTS`].
    pub fn opens(&mut self, end: usize) -> bool {
        match self.lost_from {
            Some(from) if end >= from => {
                self.met = self.met.wrapping_add(1);
                self.met.is_multiple_of(LONG_PROBE_REQUESTS)
            }
            _ => true,
        }
    }

    /// **A lone seat let go after it asked nothing at `held` positions**: the verdict at the least such length less an
    /// eighth ([`LONG_VERDICT_MARGIN`]), from [`LONG_VERDICT_LEAST`] on.
    pub fn lost_at(&mut self, held: usize) {
        if held >= LONG_VERDICT_LEAST {
            let from = held - held / LONG_VERDICT_MARGIN;
            self.lost_from = Some(self.lost_from.map_or(from, |old| old.min(from)));
        }
    }

    /// **A seat released while it still asked drafts at `held` positions**: drafting paid there, so the verdict starts past
    /// it.
    pub fn paid_at(&mut self, held: usize) {
        if let Some(from) = self.lost_from
            && held >= from
        {
            self.lost_from = Some(held + 1);
        }
    }
}

/// **The leading rows of a prompt run no drafter reads** (ABI 48, the ring's window at the prompt's end): of a run of
/// `length` positions from `first` in a prompt ending at `prompt_end`, those below `prompt_end - ring`. A drafter whose
/// context window holds the `ring` positions before the end of its last write holds, once the prompt's last write ends
/// at `prompt_end`, nothing below that bound, whatever the chunks were; a drafted round reads that window only after the
/// prompt ends. So such a row's projection and append may be skipped, its bookkeeping (where its seat's context stands,
/// its window's base and slides) moved as an append moves it, and the window at the prompt's end and every proposal
/// after it are the bits of a follow that wrote every row. A prompt cut short of `prompt_end` (a cancelled request, a
/// seat set back) costs only acceptance: the target's verify decides every token. The one rule every backend's capture
/// skips by; a backend decides only how it skips (a whole pass, [`ring_passes_over`], or the leading rows of a follow).
#[must_use]
pub const fn unread_rows(first: usize, length: usize, prompt_end: usize, ring: usize) -> usize {
    let Some(bound) = prompt_end.checked_sub(ring) else {
        return 0;
    };
    let unread = bound.saturating_sub(first);
    if unread < length { unread } else { length }
}

/// **Whether a prompt run may be passed over whole**: it ends at least `ring` positions before `prompt_end`, so every
/// row of a run of any rows is one no drafter reads ([`unread_rows`] answers its length), and a run of none stands
/// below the window too.
#[must_use]
pub const fn ring_passes_over(first: usize, length: usize, prompt_end: usize, ring: usize) -> bool {
    match first.checked_add(length) {
        Some(end) => match end.checked_add(ring) {
            Some(reach) => reach <= prompt_end,
            None => false,
        },
        None => false,
    }
}

/// **A seat's feed note**: whether it asked a draft since its last pass, whether it was drafting (it asked before the last
/// pass), and the counted passes in a row it has not asked ([`after_pass`]).
pub type FeedNote = (bool, bool, u32);

/// **A seat's feed note after a pass carried `length` of its rows** (`sequence`: the pass is one seat's sequence): the ask
/// cleared, drafting where it asked, and its idle passes counted again from zero where it asked, one more for a decode
/// step, unchanged otherwise.
#[must_use]
pub const fn after_pass((asked, _, idle): FeedNote, length: usize, sequence: bool) -> FeedNote {
    let idle = if asked {
        0
    } else if sequence || length != 1 {
        idle
    } else {
        idle.saturating_add(1)
    };
    (false, asked, idle)
}

/// **Whether `seat` keeps feeding its drafter**: its context is known (`held`) and it has not gone
/// [`DRAFTER_IDLE_PASSES`] counted passes without asking (`notes`); notes that name no seat yet count none idle.
#[must_use]
pub fn feeds_drafter(notes: &[FeedNote], seat: usize, held: Option<usize>) -> bool {
    notes
        .get(seat)
        .is_none_or(|&(_, _, idle)| idle < DRAFTER_IDLE_PASSES)
        && held.is_some()
}

/// **Notes in `notes` that `seat` asked a draft**, the notes cut for `seats` seats on the first.
pub fn note_asked(notes: &mut Vec<FeedNote>, seats: usize, seat: usize) {
    if notes.len() != seats {
        *notes = vec![(false, false, 0); seats];
    }
    if let Some((noted, _, _)) = notes.get_mut(seat) {
        *noted = true;
    }
}

/// **Notes in `notes` that the host's gate let `seat`'s request go** (ABI 86's `let_go_drafting`, 2026-12-17): its idle
/// passes stand at [`DRAFTER_IDLE_PASSES`] and its ask and drafting flag are cleared (no other seat's draft takes it in),
/// so no pass feeds it from this call on and the next pass
/// that carries it lets its context go, as the idle rule did only after its count; a run from position zero (the seat's
/// next request) starts it again. The notes are cut for `seats` seats first, as [`note_asked`] cuts them.
pub fn note_let_go(notes: &mut Vec<FeedNote>, seats: usize, seat: usize) {
    if notes.len() != seats {
        *notes = vec![(false, false, 0); seats];
    }
    if let Some(note) = notes.get_mut(seat) {
        *note = (false, false, note.2.max(DRAFTER_IDLE_PASSES));
    }
}

/// **Whether a chained greedy step lets a seat's context go at once** (2026-12-11), not after [`DRAFTER_IDLE_PASSES`]:
/// on a model whose seats cannot rewind (`rewinds` false) the host chains a seat's steps only while it drafts nothing
/// (`tenta_serving`'s plain seats: held past the drafter's break-even, let go by the gate, or a request that may not
/// draft). Two such holds end with the seat drafting again from the context it kept: a prompt cut at a layer
/// (`beside_cut`, ABI 80) and a lone request's time gate, which chains its plain steps between probes and is a step
/// of one seat. So the context goes at once on a chained step beside no cut prompt where the step carries several
/// seats (`seats` > 1), or the seat has asked no draft since its context began (`asked_once` false); anywhere else the
/// idle rule stands. Feeding the seats of a burst held past the break-even until their idle passes cost eight
/// Qwen4-35B-A3B clients on one R9700 3.6 % of their first 32 rounds.
#[must_use]
pub const fn chained_step_lets_go(
    asked_once: bool,
    seats: usize,
    rewinds: bool,
    beside_cut: bool,
) -> bool {
    !rewinds && !beside_cut && (!asked_once || seats > 1)
}

/// **The rows a drafter's parked lane holds** ([`ParkedLane`], 2026-12-15): a held seat past its idle passes keeps its
/// context and its taps for this many positions, so a late probe (`tenta_serving`'s lone gate, at 64 and 128 positions
/// after its last draft, the idle passes inside them) finds its context caught up. Past them the context is let go, as
/// before.
pub const PARKED_ROWS: usize = 128;

/// **The rows a pass-fed drafter's capture holds** for passes of `rows` rows: a pass's capture, a cut pass's (ABI 80),
/// and the parked lane's [`PARKED_ROWS`] ([`ParkedLane`]).
#[must_use]
pub const fn pass_capture_rows(rows: usize) -> usize {
    2 * rows + PARKED_ROWS
}

/// **A drafter's parked lane** (2026-12-15, the lone gate's late probe): one seat past [`DRAFTER_IDLE_PASSES`] that a
/// lone one-row pass carries keeps its drafter context where it stood and its taps in the lane, appended nothing, for at
/// most [`PARKED_ROWS`] positions; a draft asked of it first appends the parked rows in one append ([`Self::catch_up`]),
/// so its context is a seat's fed throughout, bit for bit, and drafts as that seat would. Its cost a parked step is the
/// tap copies alone (the R9700 pair's Qwen4-35B-A3B held step 7.93 against 7.90 ms at 32K, a catch-up of 1,024 rows
/// within its noise), where keeping the context fed costs the append every step and letting it go loses it for the rest
/// of the request. One seat parks at a time; any other seat past its idle passes, a pass of several seats or past the
/// lane's rows lets its context go as before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParkedLane {
    /// The parked seat and the position its context stands at (the lane's first row), `None` where no seat parks.
    parked: Option<(usize, usize)>,
}

impl ParkedLane {
    /// **The lane row a pass of `seat`'s row at `position` writes**, its context standing at `held`, asking nothing
    /// (`lone`: the pass carries this one row alone): a seat starts parking where its context stands at the row's
    /// position, a parked seat continues at its next row, and `None` where it does not park (the lane another seat's, a
    /// pass of several rows, a gap, or past [`PARKED_ROWS`]: its context goes). Asks nothing of the lane: a plan built
    /// ahead and dropped moves nothing, and the row is a function of the position ([`Self::park`] records it).
    #[must_use]
    pub fn row_of(
        &self,
        seat: usize,
        position: usize,
        held: Option<usize>,
        lone: bool,
    ) -> Option<usize> {
        if !lone {
            return None;
        }
        match self.parked {
            None => (held == Some(position)).then_some(0),
            Some((parked, first)) if parked == seat => {
                position.checked_sub(first).filter(|row| *row < PARKED_ROWS)
            }
            Some(_) => None,
        }
    }

    /// **`seat` parks its row at `position`** ([`Self::row_of`] answered a row): the lane is its, from the position its
    /// context stands at.
    pub fn park(&mut self, seat: usize, position: usize) {
        if self.parked.is_none_or(|(parked, _)| parked != seat) {
            self.parked = Some((seat, position));
        }
    }

    /// **Whether `seat` parks**.
    #[must_use]
    pub fn holds(&self, seat: usize) -> bool {
        self.parked.is_some_and(|(parked, _)| parked == seat)
    }

    /// **A draft of `seat` at `position`**: the run to append before it, `(first, rows)` with the parked rows in the
    /// lane's first `rows` rows, where `seat` parks and its rows reach `position`; the lane is free after it. `None`
    /// where `seat` does not park, or its rows do not reach `position` (the lane let go, and the draft finds its context
    /// where it stood).
    pub fn catch_up(&mut self, seat: usize, position: usize) -> Option<(usize, usize)> {
        let (parked, first) = self.parked?;
        if parked != seat {
            return None;
        }
        self.parked = None;
        let rows = position.checked_sub(first)?;
        (rows <= PARKED_ROWS).then_some((first, rows))
    }

    /// **`seat` lets its context go** (a release, a new context from position zero, a fed run that the lane would leave
    /// behind): the lane is free where it was `seat`'s.
    pub fn release(&mut self, seat: usize) {
        if self.holds(seat) {
            self.parked = None;
        }
    }
}

/// **Whether a drafter shape is one the shared plan is cut for**: every layer a sliding layer of radius
/// [`DRAFT_RADIUS`] or a full layer with no mask, grouped heads of 128, a draft block of two to [`DRAFT_BLOCK`] rows and a
/// width of whole 256-column steps. Its heads, block and taps are read from it.
#[must_use]
pub fn shared_drafter_shape(shape: &DFlashShape) -> bool {
    shape.has_layer_windows()
        && shape.kv_heads > 0
        && shape.heads.is_multiple_of(shape.kv_heads)
        && shape.head_dim == 128
        && (2..=DRAFT_BLOCK).contains(&shape.block_size)
        && shape.model_dim.is_multiple_of(256)
        && shape.windows.len() == shape.layers
        && shape
            .windows
            .iter()
            .all(|window| matches!(window, None | Some(DRAFT_RADIUS)))
}

/// **Whether a drafter shape is z-lab's Gemma 4 31B geometry**: the shared plan's ([`shared_drafter_shape`]) at
/// sixty-four heads over eight, a block of sixteen, no convolution and no selector.
#[must_use]
pub fn gemma4_drafter_shape(shape: &DFlashShape) -> bool {
    shared_drafter_shape(shape)
        && shape.heads == 64
        && shape.kv_heads == 8
        && shape.block_size == DRAFT_BLOCK
        && shape.conv_group == 0
        && shape.selector.is_none()
}

/// **The tap plan**: where target layer `ordinal`'s output stands among the drafter's captured layers, `None` a layer it does
/// not read.
#[must_use]
pub fn tap_index(shape: &DFlashShape, ordinal: usize) -> Option<usize> {
    shape
        .target_layers
        .iter()
        .position(|layer| *layer as usize == ordinal)
}

/// **[`DraftContexts::chain_refusal`] over one seat's figures**: its context's end (`held`), the steps since its last draft
/// ask (`since_ask`) and its chained steps since its last ordinary one (`chained`), at `position` with `in_flight` chained
/// passes on the card that have not appended their rows yet.
#[must_use]
pub const fn chain_refusal_of(
    held: Option<usize>,
    since_ask: usize,
    chained: usize,
    (position, in_flight): (usize, usize),
) -> Option<&'static str> {
    match held {
        Some(held) if held <= position && held + in_flight >= position => {}
        _ => return None,
    }
    if since_ask < DRAFT_BLOCK {
        return Some("a seat that drafts takes no chained step");
    }
    if chained >= DRAFT_BLOCK {
        return Some("a seat that can draft breaks its chain once a block");
    }
    None
}

/// **Where a verify run's seat drafts next under greedy acceptance**: the run `[anchor, proposals…]` written at `first`,
/// `picks` its rows' greedy picks; the proposals its picks name are kept, and the next draft is at the position past them
/// after the pick that ends them (the host's own acceptance at T=0, and at T>0 where the device draws or judges every row:
/// a proposal kept is that row's pick, a refused one never is). `None` for picks that are not one a row, and where
/// the pick that ends them is no token (`GreedyPickRepr::NONE_TOKEN`, what a caller writes for a record
/// `GreedyPickRepr::chosen` reads as none): the walk stops at the first such pick, as the host's acceptance does, and
/// a row with no candidate anchors no draft.
#[must_use]
pub fn next_draft(first: usize, tokens: &[u32], picks: &[u32]) -> Option<(usize, u32)> {
    if tokens.is_empty() || picks.len() != tokens.len() {
        return None;
    }
    let accepted = tokens
        .iter()
        .skip(1)
        .zip(picks)
        .take_while(|(proposal, pick)| {
            **pick != tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN && proposal == pick
        })
        .count();
    let anchor = *picks.get(accepted)?;
    (anchor != tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN)
        .then_some((first + accepted + 1, anchor))
}

/// The blocks a pool over `seats` whole windows of `window` positions could address: the pool is never cut past it.
#[must_use]
pub fn geometry_blocks(window: usize, seats: usize) -> usize {
    let blocks_a_seat = row_positions(window).div_ceil(DRAFT_BLOCK);
    seats.saturating_mul(blocks_a_seat)
}

/// A seat's row reaches its whole window, rounded up to whole blocks, and two blocks past it (the draft block, and a
/// tile past its rows). **A window that is not a whole number of blocks is rounded, never refused**: `tenta run` serves a
/// request's own window (its prompt and its `--predict`, 101 positions for a short ask), and a table refuses a geometry
/// whose positions end inside a block, so such a run left its drafter out (`EmptyGeometry { field: BlockPositions }`).
const fn row_positions(window: usize) -> usize {
    let window = if window > DRAFT_BLOCK {
        window.next_multiple_of(DRAFT_BLOCK)
    } else {
        DRAFT_BLOCK
    };
    window + 2 * DRAFT_BLOCK
}

/// **The bytes of one drafter layer's keys (or values) over the whole pool** and the block past it, half precision at a
/// key row of `kv_width`.
#[must_use]
pub const fn context_arena_bytes(kv_width: usize) -> usize {
    (GEMMA4_DRAFT_POSITIONS / DRAFT_BLOCK + 1) * DRAFT_BLOCK * kv_width * 2
}

/// **The bytes of every buffer a shared drafter cuts on its card**, one field a buffer: what a backend allocates and
/// prices, from one table. `append_rows` are the rows one append carries (a target pass), `capture_rows` the rows every
/// capture of the shape's taps holds together (a backend with several chained lanes holds one capture a lane). A draft
/// pass carries [`DRAFT_REQUESTS`] requests of the shape's block; a DFlash 2 drafter's convolutions and selector take their
/// own buffers, zero for a drafter without them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterBuffers {
    /// One layer's keys (or values) over every block of the pool and the block past them ([`context_arena_bytes`]).
    pub arena: usize,
    pub capture: usize,
    pub accumulated: usize,
    pub part: usize,
    /// The half-precision staging of a product's activations (a backend whose products read `f32` takes none).
    pub tile: usize,
    pub key: usize,
    pub value: usize,
    pub hidden: usize,
    pub normed: usize,
    pub query: usize,
    pub attended: usize,
    pub projected: usize,
    pub gate: usize,
    pub up: usize,
    pub logits: usize,
    /// **A convolution's dynamic kernels**: each draft row's coefficient rows (`conv_rows` of them), and the row it
    /// convolves into (the mixer's or the MLP's input, two taps over the block's rows).
    pub conv_kernels: usize,
    pub convolved: usize,
    /// **The selector's projected rows** (`rank` a proposal row) and **its candidates** (`top_k` ids and scores a proposal
    /// row).
    pub selector_hidden: usize,
    pub candidates: usize,
}

impl DrafterBuffers {
    /// The table for `shape`.
    #[must_use]
    pub fn of(shape: &DFlashShape, append_rows: usize, capture_rows: usize) -> Self {
        let d = shape.model_dim;
        let block = shape.block_size;
        let rows = DRAFT_REQUESTS * block;
        let proposals = DRAFT_REQUESTS * block.saturating_sub(1);
        let widest = d.max(shape.hidden_dim).max(shape.query_width());
        let kv = shape.kv_width();
        let convolved = if shape.has_convolutions() {
            rows * d * 4
        } else {
            0
        };
        let (rank, top_k) = shape
            .selector
            .map_or((0, 0), |selector| (selector.rank, selector.top_k));
        Self {
            arena: context_arena_bytes(kv),
            capture: shape.target_layers.len() * capture_rows * d * 4,
            accumulated: append_rows * d * 4,
            part: append_rows * d * 4,
            tile: append_rows.max(rows) * widest * 2,
            key: append_rows.max(rows) * kv * 4,
            value: append_rows.max(rows) * kv * 4,
            hidden: rows * d * 4,
            normed: rows * d * 4,
            query: rows * shape.query_width() * 4,
            attended: rows * shape.query_width() * 4,
            projected: rows * d * 4,
            gate: rows * shape.hidden_dim * 4,
            up: rows * shape.hidden_dim * 4,
            logits: proposals * shape.vocabulary as usize * 4,
            conv_kernels: rows * shape.conv_rows() * 4,
            convolved,
            selector_hidden: proposals * rank * 4,
            candidates: proposals * top_k * 8,
        }
    }
}

impl DrafterBuffers {
    /// **The bytes of every pass buffer** (all but the context arena, whose extents are records of `P` or backed apart),
    /// each allocation as the device takes it (`allocated`: its granules); a buffer of no bytes is no allocation.
    #[must_use]
    pub fn pass_bytes(&self, allocated: impl Fn(usize) -> u64) -> u64 {
        [
            self.capture,
            self.accumulated,
            self.part,
            self.tile,
            self.key,
            self.value,
            self.hidden,
            self.normed,
            self.query,
            self.attended,
            self.projected,
            self.gate,
            self.up,
            self.logits,
            self.conv_kernels,
            self.convolved,
            self.selector_hidden,
            self.candidates,
        ]
        .into_iter()
        .filter(|bytes| *bytes > 0)
        .map(allocated)
        .sum()
    }
}

/// **The device bytes a shared drafter's plan holds besides its image and its contexts** (one definition every backend
/// prices from, a backend adding only its own rows: its attention's scratch, its queue): the pass buffers of
/// [`DrafterBuffers::of`] for `append_rows` rows appended at once and `capture_rows` captured, and the block table of
/// `seats` seats over a served window of `window` positions with the rings [`ring_count`] keeps, each allocation as
/// `allocated` takes it. The contexts' extents are records of the target's `P`, priced there.
///
/// # Errors
/// A geometry the block table refuses.
pub fn shared_drafter_bytes(
    shape: &DFlashShape,
    (seats, window): (usize, usize),
    (append_rows, capture_rows): (usize, usize),
    allocated: impl Fn(usize) -> u64,
) -> io::Result<u64> {
    shared_drafter_bytes_with_rings(
        shape,
        (seats, window, ring_count(shape, seats)),
        (append_rows, capture_rows),
        allocated,
    )
}

/// Price the same buffers with the ring rows the backend actually allocates. The seat rows
/// of the block table still cover every seat, even when fewer rings are backed at once.
///
/// # Errors
/// A geometry the block table refuses.
pub fn shared_drafter_bytes_with_rings(
    shape: &DFlashShape,
    (seats, window, rings): (usize, usize, usize),
    (append_rows, capture_rows): (usize, usize),
    allocated: impl Fn(usize) -> u64,
) -> io::Result<u64> {
    let mut contexts = DraftContexts::new(seats, window, shape.kv_width())?;
    contexts.ring_windows(rings);
    let table = allocated(contexts.table_bytes().len());
    Ok(DrafterBuffers::of(shape, append_rows, capture_rows).pass_bytes(allocated) + table)
}

/// **The rings a drafter's sliding layers keep** ([`DraftContexts::ring_windows`]): [`RINGS`] beside a full layer (the
/// sliding layers never reserve more than they did when every layer kept every position, Gemma 4's), one a seat where every
/// layer slides (Qwen4's: the table then backs nothing on the device, so every seat that drafts holds a ring).
#[must_use]
pub fn ring_count(shape: &DFlashShape, seats: usize) -> usize {
    if shape.every_layer_slides() {
        seats.max(1)
    } else {
        RINGS
    }
}

/// **A seat's row of the ring table** ([`DraftContexts::window_row`]): where it begins in the table's bytes. Built only
/// here, from a ring a seat holds, so a device cannot point a sliding layer at a row no ring stands behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowRow {
    at: usize,
}

impl WindowRow {
    /// The row's byte offset in [`DraftContexts::table_bytes`].
    #[must_use]
    pub const fn at(self) -> usize {
        self.at
    }
}

/// **Who holds a ring**: a seat that holds a context, or a published prefix that keeps the window at its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RingHolder {
    Seat(usize),
    Prefix(u64),
}

/// **The rings of the sliding layers** ([`DraftContexts::ring_windows`]): ring `k`'s row of the table names, at a block
/// `b`, the block its slot `b mod RING_BLOCKS` holds in the rings' one pool (every ring whole, the most the rings hold
/// together, [`ring_count`] rings); a seat holds a ring while it holds a context, and a published prefix one while it
/// keeps its window ([`DraftContexts::publish`]). **A ring takes a slot's block when its context first reaches the slot**
/// (2026-12-10), the lowest free block of the backed pool, writes the row's entries its reach adds, and gives every block
/// back with the ring: so a context costs the blocks it reaches, never past [`RING_BLOCKS`], and a block a ring holds never
/// moves while it holds it (its entries stay valid). The pool is backed an extent of [`DraftContexts::ring_extent_blocks`] blocks at a
/// time from its first, as records of the device's `P`. **Where an extent holds a whole ring, each ring has its own**
/// (2026-12-11): ring `k`'s slot `s` is the pool's block `k * extent + s`, a ring is taken only where its extent is
/// backed, and an extent no seat's ring holds goes back whatever its place, so the backed extents are the rings held.
struct Rings {
    /// Where ring zero's row begins in the table's bytes, and the bytes of a row.
    at: usize,
    row_bytes: usize,
    /// The seat or prefix each ring is held by.
    holder: Vec<Option<RingHolder>>,
    /// **Each ring's block of each slot** (`None` a slot its context has not reached), and **the blocks of the table its row
    /// names**: entries `written.0 .. written.1` were written over its slots' blocks.
    slots: Vec<Vec<Option<u32>>>,
    written: Vec<(usize, usize)>,
    /// The pool's blocks a ring holds, and how many: every one lies inside the backed extents (a shrink forgets the
    /// windows past them), so the backed blocks no ring holds are their count less this one.
    used: Vec<bool>,
    in_use: usize,
    /// **One past the highest block each ring holds** (zero for none): the seats' top is the highest of the seats' rings',
    /// read without a walk of every slot.
    ring_top: Vec<usize>,
    /// The ring each seat holds, and the first position its ring was written from (zero for a context from zero).
    of_seat: Vec<Option<usize>>,
    from: Vec<usize>,
    /// **The furthest context end each seat's ring was written to** since it was written from `from`: a rewind behind it
    /// by more than the ring's spare blocks finds the window's oldest blocks written over ([`DraftContexts::plan_append`]).
    high: Vec<usize>,
    /// **Each extent of the pool backed** (where the rings pack, the backed ones are always the first).
    mapped: Vec<bool>,
    /// **The whole rings a promise backs at least** once any seat is promised ([`DraftContexts::ring_promise_floor`]).
    floor: usize,
    /// **The rings** ([`ring_count`]).
    count: usize,
    /// **The blocks one extent of the rings' pool holds** ([`DraftContexts::ring_extent_blocks`]).
    extent_blocks: usize,
}

impl Rings {
    /// **Whether each ring has an extent of its own** (an extent holds a whole ring, [`Rings`]).
    const fn pieces(&self) -> bool {
        self.extent_blocks >= RING_BLOCKS
    }

    /// The pool's blocks: a whole ring's for each ring ([`ring_count`]), an extent's where each has its own.
    const fn pool_blocks(&self) -> usize {
        self.count * ring_record_blocks(self.extent_blocks)
    }

    /// The extents every ring spans.
    const fn pool_extents(&self) -> usize {
        self.pool_blocks().div_ceil(self.extent_blocks)
    }

    /// The extents backed.
    fn backed(&self) -> usize {
        self.mapped.iter().filter(|mapped| **mapped).count()
    }

    /// The first extents backed one after another (all the backed ones where the rings pack).
    fn backed_run(&self) -> usize {
        self.mapped.iter().take_while(|mapped| **mapped).count()
    }

    /// Whether extent `extent` is backed.
    fn is_mapped(&self, extent: usize) -> bool {
        self.mapped.get(extent).copied().unwrap_or(false)
    }

    /// The pool's blocks the backed extents hold (where the rings pack).
    fn backed_blocks(&self) -> usize {
        (self.backed_run() * self.extent_blocks).min(self.pool_blocks())
    }

    /// **The backed blocks a ring may take**: where the rings pack, the backed blocks no ring holds; where each has its
    /// own extent, a whole ring's for each backed extent no ring holds.
    fn free_blocks(&self) -> usize {
        if self.pieces() {
            return (0..self.count)
                .filter(|ring| {
                    self.holder.get(*ring).copied().flatten().is_none() && self.is_mapped(*ring)
                })
                .count()
                * RING_BLOCKS;
        }
        self.backed_blocks().saturating_sub(self.in_use)
    }

    /// **The ring a new holder takes**: the lowest no one holds, where each ring has its own extent the lowest backed
    /// first.
    fn free_ring(&self) -> Option<usize> {
        let free = |ring: &usize| self.holder.get(*ring).copied().flatten().is_none();
        if self.pieces()
            && let Some(ring) = (0..self.count)
                .filter(free)
                .find(|ring| self.is_mapped(*ring))
        {
            return Some(ring);
        }
        (0..self.count).find(free)
    }

    /// **Whether ring `ring` can take `need` blocks**: where each ring has its own extent, that extent backed; where the
    /// rings pack, the free blocks and the ring's own come to that many.
    fn room_for(&self, ring: usize, need: usize) -> bool {
        if self.pieces() {
            return self.is_mapped(ring);
        }
        self.free_blocks() + self.slots_of(ring).iter().flatten().count() >= need
    }

    /// Whether a seat's ring holds a block in extent `extent`.
    fn seat_holds_in(&self, extent: usize) -> bool {
        if self.pieces() {
            return matches!(self.holder.get(extent), Some(Some(RingHolder::Seat(_))));
        }
        let blocks = extent * self.extent_blocks..(extent + 1) * self.extent_blocks;
        self.holder
            .iter()
            .zip(&self.slots)
            .filter(|(holder, _)| matches!(holder, Some(RingHolder::Seat(_))))
            .flat_map(|(_, slots)| slots.iter().flatten())
            .any(|block| blocks.contains(&(*block as usize)))
    }

    /// **One past the highest block a seat's ring holds**: a prefix's ring is a cached record, given back with the extents
    /// past it ([`DraftContexts::ring_given_back`]).
    fn top(&self) -> usize {
        self.holder
            .iter()
            .zip(&self.ring_top)
            .filter(|(holder, _)| matches!(holder, Some(RingHolder::Seat(_))))
            .map(|(_, top)| *top)
            .max()
            .unwrap_or(0)
    }

    /// **The slots of the blocks `first .. end` of the table that ring `ring` holds no block for** (all of them past a
    /// whole ring).
    fn slots_wanted(&self, ring: usize, first: usize, end: usize) -> usize {
        let Some(slots) = self.slots.get(ring) else {
            return 0;
        };
        if end.saturating_sub(first) >= RING_BLOCKS {
            return slots.iter().filter(|slot| slot.is_none()).count();
        }
        let mut wanted: Vec<usize> = (first..end)
            .map(|block| block % RING_BLOCKS)
            .filter(|slot| slots.get(*slot).is_some_and(Option::is_none))
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        wanted.len()
    }

    /// Ring `ring`'s block of each slot (none past the rings).
    fn slots_of(&self, ring: usize) -> &[Option<u32>] {
        self.slots.get(ring).map_or(&[], Vec::as_slice)
    }

    /// The blocks of the table ring `ring`'s row was written over.
    fn written_of(&self, ring: usize) -> (usize, usize) {
        self.written.get(ring).copied().unwrap_or((0, 0))
    }

    /// **Ring `ring` takes a free backed block for each slot of `wanted` it holds none for**, the lowest for a seat's ring
    /// and the highest for a published prefix's window (`high`): `false`, taking nothing, where the backed pool has too
    /// few free. A seat's blocks pack from the pool's first and a window's from the top of what is backed, so a cached
    /// window never lies below a seat's growth: the extents past the seats' blocks give back whole, the windows in them
    /// forgotten with them ([`DraftContexts::ring_given_back`]). Taken lowest, a window pinned every extent below the
    /// seat blocks that grew past it (one R9700 serving Gemma 4 31B, 2026-12-10).
    fn take_slots(
        &mut self,
        ring: usize,
        wanted: impl IntoIterator<Item = usize>,
        high: bool,
    ) -> bool {
        let mut fresh: Vec<usize> = wanted
            .into_iter()
            .filter(|slot| self.slots_of(ring).get(*slot).is_some_and(Option::is_none))
            .collect();
        fresh.sort_unstable();
        fresh.dedup();
        if self.pieces() {
            // (a ring's slot `s` is its own extent's block `s`)
            if !self.is_mapped(ring) {
                return false;
            }
            for slot in fresh {
                let block = ring * self.extent_blocks + slot;
                put(&mut self.used, block, true);
                self.in_use += 1;
                if let Some(top) = self.ring_top.get_mut(ring) {
                    *top = (*top).max(block + 1);
                }
                if let Some(slots) = self.slots.get_mut(ring) {
                    put(slots, slot, Some(block as u32));
                }
            }
            return true;
        }
        if fresh.len() > self.free_blocks() {
            return false;
        }
        let backed = self.backed_blocks();
        let open = self
            .used
            .iter()
            .enumerate()
            .take(backed)
            .filter(|(_, used)| !**used)
            .map(|(block, _)| block);
        let mut free = if high {
            let mut top: Vec<usize> = open.rev().take(fresh.len()).collect();
            top.reverse();
            top
        } else {
            open.take(fresh.len()).collect()
        }
        .into_iter();
        for slot in fresh {
            let Some(block) = free.next() else {
                return false;
            };
            put(&mut self.used, block, true);
            self.in_use += 1;
            if let Some(top) = self.ring_top.get_mut(ring) {
                *top = (*top).max(block + 1);
            }
            if let Some(slots) = self.slots.get_mut(ring) {
                put(slots, slot, Some(block as u32));
            }
        }
        true
    }

    /// Ring `ring`'s blocks back to the pool, its slots and written entries cleared.
    fn give_blocks(&mut self, ring: usize) {
        if let Some(slots) = self.slots.get_mut(ring) {
            for block in slots.iter_mut().filter_map(Option::take) {
                put(&mut self.used, block as usize, false);
                self.in_use = self.in_use.saturating_sub(1);
            }
        }
        put(&mut self.ring_top, ring, 0);
        put(&mut self.written, ring, (0, 0));
    }

    /// The extents `blocks` blocks take from the pool's first, at least those the seats' rings reach, never past the pool
    /// (where the rings pack).
    fn extents_of(&self, blocks: usize) -> usize {
        blocks
            .max(self.top())
            .min(self.pool_blocks())
            .div_ceil(self.extent_blocks)
    }
}

/// **A draft kept for a seat's ask**: drafted at `position` after `anchor`.
#[derive(Clone, Debug)]
struct Kept {
    position: usize,
    anchor: u32,
    proposals: Vec<u32>,
}

/// **A published prefix's drafter blocks**: the blocks of its first `positions`, one holder's reference on each, and the
/// order it was published in (the oldest is given back first); and **the ring that keeps its sliding layers' window**
/// behind its end, with the first position that ring was written from, where it keeps one.
struct HeldPrefix {
    blocks: Vec<u32>,
    positions: usize,
    order: u64,
    window: Option<(usize, usize)>,
}

/// **An append's run that continues its seat's context**: `rows` rows of the pass from row `row` at the seat's `first`
/// position, its table row mapped through their end.
#[derive(Debug)]
pub struct ContextAppend {
    pub seat: usize,
    pub first: usize,
    pub rows: usize,
    pub row: usize,
    pub mapped: MappedRow,
    /// **The seat's ring row** ([`DraftContexts::ring_windows`]; `None` without rings), and **the rows its sliding layers
    /// skip**: a run longer than [`RING_APPEND_ROWS`] writes only its last ones to the ring.
    pub window: Option<WindowRow>,
    pub window_skip: usize,
}

/// **A draft call's plan** ([`DraftContexts::plan_draft`]): the answers already known (a kept draft, or the empty answer of
/// a seat that cannot draft) and the seats to draft, `(seat, position, anchor)`, the asks first.
#[derive(Debug)]
pub struct DraftPlan {
    pub answers: Vec<Vec<u32>>,
    pub drafting: Vec<(usize, usize, u32)>,
}

/// **The drafter's context bookkeeping on one card**: the pool's table and every seat's figures.
pub struct DraftContexts {
    table: BlockTable,
    /// The table's geometry, and **the blocks every seat's whole served window takes** (at most
    /// [`DRAFT_POOL_MOST_BLOCKS`]): the pool [`Self::size_by_need`] cuts.
    geometry: CacheGeometry,
    need_blocks: usize,
    /// **The positions each seat's context holds**: `None` a seat that drafts nothing until it starts again.
    held: Vec<Option<usize>>,
    /// **The first position each seat's context holds** (a seat started past zero, [`Self::start_at`]); zero otherwise.
    base: Vec<usize>,
    /// **Each seat's next draft as its last verify named it** (the position and the anchor its greedy picks keep), for the
    /// draft pass the first ask of a round runs over every such seat.
    expected: Vec<Option<(usize, u32)>>,
    /// **Each seat's draft run before it asked**, answered to its ask at that position after that anchor.
    kept: Vec<Option<Kept>>,
    /// **Whether each seat asked a draft since its last step**, and **the steps it took since it last asked**: a seat that
    /// drafted within a block of steps takes no chained step.
    asking: Vec<bool>,
    since_ask: Vec<usize>,
    /// **Each seat's feed note** ([`FeedNote`], [`Self::note_pass`]): a seat [`DRAFTER_IDLE_PASSES`] decode steps without
    /// an ask is let go.
    feed: Vec<FeedNote>,
    /// **Where a lone request last stopped drafting** ([`LongVerdict`]), and each seat's prompt end in the call under way
    /// (ABI 48, [`Self::set_prompt_ends`]).
    verdict: LongVerdict,
    prompt_ends: Vec<(usize, usize)>,
    /// **The chained steps each seat took since its last ordinary step**: a seat whose context could draft breaks its chain
    /// once a block of them, so the host's gate may try its drafts again.
    chained: Vec<usize>,
    /// **The published prefixes whose drafter blocks are held**, by handle.
    prefixes: HashMap<u64, HeldPrefix>,
    published: u64,
    /// **The blocks one extent of the pool holds** where the pool is backed an extent at a time as records of `P`
    /// ([`Self::back_in_extents`]); `None` for a pool backed whole.
    extent_blocks: Option<usize>,
    /// **The sliding layers' rings** ([`Self::ring_windows`]); `None` where every layer keeps every position in the table.
    rings: Option<Rings>,
    /// **What a copy in flight reads or writes** ([`Self::pin_seat`], [`Self::pin_prefix`]): each seat's and each
    /// prefix's count of pins (a seat is pinned or not), and what was asked of a pinned prefix meanwhile (`true` its drop, `false` its window's
    /// forgetting), done once its last pin goes.
    pinned_seats: std::collections::HashSet<usize>,
    pinned_prefixes: HashMap<u64, u32>,
    deferred: HashMap<u64, bool>,
    /// **The seats whose request drafts nothing** ([`Self::leave_out`]): their promise asks the pool nothing and their
    /// passes open no context, until [`Self::take_in`].
    left_out: std::collections::HashSet<usize>,
    /// **The seats whose drafts gave way to a waiting request** ([`Self::keep_fed`]): fed however long nobody asks them.
    kept_fed: std::collections::HashSet<usize>,
    /// **The step the device's draft pass rounds a context's first position up to** ([`Self::reads_from_base`]); zero for a
    /// pass that knows no first position.
    base_step: usize,
}

/// One more pin of `key`, or one fewer (none left: the key goes).
fn pin<K: std::hash::Hash + Eq>(pins: &mut HashMap<K, u32>, key: K, pinned: bool) {
    if pinned {
        *pins.entry(key).or_insert(0) += 1;
    } else if let Some(count) = pins.get_mut(&key) {
        *count -= 1;
        if *count == 0 {
            pins.remove(&key);
        }
    }
}

fn other(error: impl std::fmt::Debug) -> io::Error {
    io::Error::other(format!("{error:?}"))
}

impl DraftContexts {
    /// **The bookkeeping of `seats` seats of a served window of `window` positions**, a key row of `kv_width`, its table cut
    /// for the pool (never past what the seats' whole windows could address).
    ///
    /// # Errors
    /// A geometry the table refuses.
    pub fn new(seats: usize, window: usize, kv_width: usize) -> io::Result<Self> {
        let seats = seats.max(1);
        let geometry = CacheGeometry::new(row_positions(window), seats, kv_width, DRAFT_BLOCK)
            .map_err(other)?;
        let table = BlockTable::pooled(
            geometry,
            (GEMMA4_DRAFT_POSITIONS / DRAFT_BLOCK).min(geometry_blocks(window, seats)),
        )
        .map_err(other)?;
        Ok(Self {
            table,
            geometry,
            need_blocks: geometry_blocks(window, seats).min(DRAFT_POOL_MOST_BLOCKS),
            held: vec![None; seats],
            base: vec![0; seats],
            expected: vec![None; seats],
            kept: vec![None; seats],
            asking: vec![false; seats],
            since_ask: vec![NEVER_ASKED; seats],
            feed: vec![(false, false, 0); seats],
            verdict: LongVerdict::default(),
            prompt_ends: Vec::new(),
            chained: vec![0; seats],
            prefixes: HashMap::new(),
            published: 0,
            extent_blocks: None,
            rings: None,
            pinned_seats: std::collections::HashSet::new(),
            pinned_prefixes: HashMap::new(),
            deferred: HashMap::new(),
            left_out: std::collections::HashSet::new(),
            kept_fed: std::collections::HashSet::new(),
            base_step: 0,
        })
    }

    /// **The sliding layers keep only their window, in rings** (2026-12-09, as vLLM's sliding cache groups): the table keeps
    /// the full layers' positions, and `rings` rings ([`ring_count`]: [`RINGS`] beside a full layer, a seat's each where
    /// every layer slides) of at most [`RING_BLOCKS`] blocks each hold the sliding layers' last window, a ring to a seat
    /// that holds a context. The rings' rows follow the table's in [`Self::table_bytes`], their entries written as a
    /// ring's reach grows; their pool's extents are backed apart from the table's ([`Self::ring_extents_for`],
    /// [`Self::ring_backed`]). A seat's ring holds what its context wrote since it took the ring: a seat that took it past
    /// position zero (an attached prefix, a start past zero) drafts over that short window at once where the device's pass
    /// reads from its first row ([`Self::reads_from_base`]), elsewhere only once it has written a window
    /// ([`Self::window_ready`]).
    pub fn ring_windows(&mut self, rings: usize) {
        let seats = self.held.len();
        self.rings = Some(Rings {
            at: self.table.to_le_bytes().len(),
            row_bytes: self.table.row_entries() * 4,
            holder: vec![None; rings],
            slots: vec![vec![None; RING_BLOCKS]; rings],
            written: vec![(0, 0); rings],
            used: vec![false; rings * RING_BLOCKS],
            in_use: 0,
            ring_top: vec![0; rings],
            count: rings,
            of_seat: vec![None; seats],
            from: vec![0; seats],
            high: vec![0; seats],
            mapped: vec![false; (rings * RING_BLOCKS).div_ceil(CONTEXT_EXTENT_BLOCKS)],
            floor: 0,
            extent_blocks: CONTEXT_EXTENT_BLOCKS,
        });
    }

    /// **One extent of the rings' pool holds `blocks` blocks** (a device's granule at its key row, [`extent_blocks_of`];
    /// [`CONTEXT_EXTENT_BLOCKS`] until it says), stated before any extent is backed. Nothing without rings, or once one is.
    /// An extent that holds a whole ring is that ring's own ([`Rings`], [`ring_record_blocks`]).
    pub fn ring_extent_blocks(&mut self, blocks: usize) {
        if let Some(rings) = self.rings.as_mut()
            && rings.backed() == 0
        {
            rings.extent_blocks = blocks.max(1);
            rings.used = vec![false; rings.pool_blocks()];
            rings.in_use = 0;
            rings.mapped = vec![false; rings.pool_extents()];
        }
    }

    /// **A promise backs at least `rings` whole rings once any seat is promised** (a backend's measured row; zero, the
    /// default, backs the promised seats' reach alone). A backend whose key/value pool takes the card's room behind the
    /// warm-up, and gives a drafter extent back only from its top, backs a burst's rings at the first promise: one R9700
    /// serving Gemma 4 31B lost 24 % of its 8-client decode at 2K and refused its 64K and 120K turns after the 2K cells,
    /// its promises short of the rings a burst took past the warm-up (2026-12-10,
    /// `evidence/TF-P02-104/gemma4-31b-amd-drafter-ring-growth-20261210.md`). Never past the rings.
    pub fn ring_promise_floor(&mut self, rings: usize) {
        if let Some(held) = self.rings.as_mut() {
            held.floor = rings.min(held.count);
        }
    }

    /// Whether the sliding layers keep their windows in rings.
    #[must_use]
    pub const fn rings(&self) -> bool {
        self.rings.is_some()
    }

    /// **`seat`'s ring row**, `None` for a seat that holds no ring (or no rings).
    #[must_use]
    pub fn window_row(&self, seat: usize) -> Option<WindowRow> {
        let rings = self.rings.as_ref()?;
        let ring = rings.of_seat.get(seat).copied().flatten()?;
        Some(WindowRow {
            at: rings.at + ring * rings.row_bytes,
        })
    }

    /// **Whether `seat`'s ring holds the window a draft at `position` reads**: written from zero, or from a position a
    /// radius or more behind it. True without rings.
    #[must_use]
    pub fn window_ready(&self, seat: usize, position: usize) -> bool {
        let Some(rings) = self.rings.as_ref() else {
            return true;
        };
        match rings.of_seat.get(seat).copied().flatten() {
            Some(_) => {
                let from = rings.from.get(seat).copied().unwrap_or(0);
                from == 0 || position >= from + DRAFT_RADIUS
            }
            None => false,
        }
    }

    /// **The device's draft pass is told where each seat's context and window begin** ([`Self::table_base`],
    /// [`Self::window_base`]), rounded up to a multiple of `step` positions (one, or the block a program walks by), and
    /// reads nothing before them: a seat then drafts as soon as its ring holds a row past that. A context started behind a
    /// cached prefix ([`Self::start_at`]) begins with an empty ring, and until 2026-12-25 it was silent for the next
    /// [`DRAFT_RADIUS`] rows, more than the next turns of a chat write: Gemma 4 and Muse Glimmer drafted nothing after a
    /// chat's first turn (`evidence/TF-P02-104/a-request-starts-its-drafter-20261225.md`). **It starts nothing by itself**: a
    /// warm seat that goes on without an attach, cut below its context's base or let go in its last request, has no context
    /// to go on from and drafts nothing in that request.
    pub fn reads_from_base(&mut self, step: usize) {
        self.base_step = step;
    }

    /// **The first position `seat`'s full layers may read**: its context's own, rounded up as the pass takes it.
    #[must_use]
    pub fn table_base(&self, seat: usize) -> usize {
        self.base(seat).next_multiple_of(self.base_step.max(1))
    }

    /// **The first position `seat`'s sliding layers may read**: its context's, or the later one its ring was written from.
    #[must_use]
    pub fn window_base(&self, seat: usize) -> usize {
        let ring = self.rings.as_ref().map_or(0, |rings| {
            match rings.of_seat.get(seat).copied().flatten() {
                Some(_) => rings.from.get(seat).copied().unwrap_or(0),
                None => 0,
            }
        });
        ring.max(self.base(seat))
            .next_multiple_of(self.base_step.max(1))
    }

    /// **Whether `seat` has a window to draft over at `position`**: a ring with a row past [`Self::window_base`], or, on a
    /// device whose pass knows no first position, the whole window ([`Self::window_ready`]).
    #[must_use]
    pub fn window_opens(&self, seat: usize, position: usize) -> bool {
        if self.base_step == 0 {
            return self.window_ready(seat, position);
        }
        let from = self.window_base(seat);
        (self.rings.is_none() || self.window_row(seat).is_some()) && (from == 0 || position > from)
    }

    /// **Takes the lowest free ring for `seat`, written from `from`**, holding no block yet ([`Self::reach_ring`] takes
    /// them); `false` where none is (a seat keeps the ring it holds). With none free, the oldest published prefix's window
    /// ring goes first (a cached record), never the one of `keep`.
    fn take_ring(&mut self, seat: usize, from: usize, keep: Option<u64>) -> bool {
        let Some(rings) = self.rings.as_ref() else {
            return true;
        };
        if rings.of_seat.get(seat).copied().flatten().is_some() {
            return true;
        }
        // (where each ring has its own extent, a seat takes a window's backed ring before an unbacked one)
        let pieces = rings.pieces();
        let short = if pieces {
            rings.free_blocks() == 0
        } else {
            !rings.holder.iter().any(Option::is_none)
        };
        if short {
            match self.oldest_window(keep) {
                Some((handle, _)) => self.forget_window(handle),
                None if pieces => {}
                None => return false,
            }
        }
        let Some(rings) = self.rings.as_mut() else {
            return true;
        };
        let Some(ring) = rings.free_ring() else {
            return false;
        };
        rings.give_blocks(ring);
        put(&mut rings.holder, ring, Some(RingHolder::Seat(seat)));
        put(
            &mut rings.written,
            ring,
            (from / DRAFT_BLOCK, from / DRAFT_BLOCK),
        );
        put(&mut rings.of_seat, seat, Some(ring));
        put(&mut rings.from, seat, from);
        put(&mut rings.high, seat, from);
        true
    }

    /// **`seat`'s ring reaches the table's blocks of positions `first .. end`** (2026-12-10): a block for each slot of
    /// them it holds none for, lowest first from the backed pool, and its row's entries over them written (one write past
    /// what it named, one before where a write lands below it). Short of free blocks, the oldest published prefixes'
    /// windows go first (cached records), never the one of `keep`. `false` where the backed pool still has too few blocks
    /// free or a write fails; true for a seat that holds no ring, or without rings.
    fn reach_ring(
        &mut self,
        seat: usize,
        (first, end): (usize, usize),
        keep: Option<u64>,
        write: &mut RowWrite<'_>,
    ) -> bool {
        let Some(rings) = self.rings.as_ref() else {
            return true;
        };
        let Some(ring) = rings.of_seat.get(seat).copied().flatten() else {
            return true;
        };
        let entries = rings.row_bytes / 4;
        let (low, end) = (first / DRAFT_BLOCK, end.div_ceil(DRAFT_BLOCK).min(entries));
        let (written_from, written_to) = rings.written_of(ring);
        let (low, high) = (low.min(written_from), end.max(written_to));
        if low >= written_from && high <= written_to {
            return true;
        }
        // (a ring with an extent of its own takes its blocks there or nowhere: no window given back makes it room)
        if rings.pieces() && !rings.is_mapped(ring) {
            return false;
        }
        let need = if rings.pieces() {
            0
        } else {
            rings.slots_wanted(ring, low, high)
        };
        while self
            .rings
            .as_ref()
            .is_some_and(|rings| rings.free_blocks() < need)
        {
            match self.oldest_window(keep) {
                Some((handle, _)) => self.forget_window(handle),
                None => return false,
            }
        }
        let Some(rings) = self.rings.as_mut() else {
            return true;
        };
        let wanted: Vec<usize> = if high - low >= RING_BLOCKS {
            (0..RING_BLOCKS).collect()
        } else {
            (low..high).map(|block| block % RING_BLOCKS).collect()
        };
        if !rings.take_slots(ring, wanted, false) {
            return false;
        }
        let row = rings.at + ring * rings.row_bytes;
        let entry = |block: usize| {
            rings
                .slots_of(ring)
                .get(block % RING_BLOCKS)
                .copied()
                .flatten()
                .unwrap_or(0)
        };
        for (from, to) in [(low, written_from), (written_to.max(low), high)] {
            if from >= to {
                continue;
            }
            let bytes: Vec<u8> = (from..to)
                .flat_map(|block| entry(block).to_le_bytes())
                .collect();
            if write(row + from * 4, &bytes).is_err() {
                return false;
            }
        }
        put(&mut rings.written, ring, (low, high));
        true
    }

    /// **A run of `seat` from `first` behind its ring's furthest write** (a verify's rejected rows, a turn cut back): where
    /// the rewind passes the ring's spare blocks (the furthest end and a draft's two blocks past it reach round to the
    /// window behind `first`), the ring's window holds keys of the positions written after `first`, so the ring is read as
    /// written from `first`: the seat drafts over what it writes from there ([`Self::window_opens`]).
    fn rewind_ring(&mut self, seat: usize, first: usize) {
        let Some(rings) = self.rings.as_mut() else {
            return;
        };
        if rings.of_seat.get(seat).copied().flatten().is_none() {
            return;
        }
        let high = rings.high.get(seat).copied().unwrap_or(0);
        if first < high
            && high + 2 * DRAFT_BLOCK > first + (RING_BLOCKS - WINDOW_BLOCKS) * DRAFT_BLOCK
        {
            put(&mut rings.from, seat, first);
            put(&mut rings.high, seat, first);
        }
    }

    /// **The oldest published prefix keeping its window in a ring**, never `keep`: its handle and ring.
    fn oldest_window(&self, keep: Option<u64>) -> Option<(u64, usize)> {
        self.prefixes
            .iter()
            .filter(|(handle, _)| {
                Some(**handle) != keep && !self.pinned_prefixes.contains_key(*handle)
            })
            .filter_map(|(handle, held)| held.window.map(|(ring, _)| (held.order, *handle, ring)))
            .min()
            .map(|(_, handle, ring)| (handle, ring))
    }

    /// `seat`'s ring given back, and its blocks.
    fn give_ring(&mut self, seat: usize) {
        if let Some(rings) = self.rings.as_mut()
            && let Some(ring) = rings.of_seat.get(seat).copied().flatten()
        {
            rings.give_blocks(ring);
            put(&mut rings.holder, ring, None);
            put(&mut rings.of_seat, seat, None);
            put(&mut rings.from, seat, 0);
            put(&mut rings.high, seat, 0);
        }
    }

    /// **A published prefix keeps its window no more** (its ring given back): a copy the device could not run, a ring a
    /// seat needed, or extents given back under pressure. The prefix's full layers stay, and a seat that attaches it
    /// drafts once it has written a radius, as before the window was kept.
    pub fn forget_window(&mut self, handle: u64) {
        // (a copy in flight reads the window: forgotten once it lands, [`Self::pin_prefix`])
        if self.pinned_prefixes.contains_key(&handle) {
            self.deferred.entry(handle).or_insert(false);
            return;
        }
        let Some((ring, _)) = self
            .prefixes
            .get_mut(&handle)
            .and_then(|held| held.window.take())
        else {
            return;
        };
        if let Some(rings) = self.rings.as_mut()
            && rings.holder.get(ring).copied().flatten() == Some(RingHolder::Prefix(handle))
        {
            rings.give_blocks(ring);
            put(&mut rings.holder, ring, None);
        }
    }

    /// Whether the published prefix `handle` keeps its sliding layers' window.
    #[must_use]
    pub fn keeps_window(&self, handle: u64) -> bool {
        self.prefixes
            .get(&handle)
            .is_some_and(|held| held.window.is_some())
    }

    /// **The ring blocks the runs `(seat, first position, end)` would take** (a seat's ring reaching the table's blocks of
    /// `first .. end`, [`Self::reach_ring`]; a run from position zero, or a seat that holds no ring, from a ring of its
    /// own): what a pass may take of the rings' pool, for the device to back first ([`Self::ring_extents_for`]).
    #[must_use]
    pub fn ring_blocks_for(&self, runs: impl IntoIterator<Item = (usize, usize, usize)>) -> usize {
        let Some(rings) = self.rings.as_ref() else {
            return 0;
        };
        let mut counted: Vec<usize> = Vec::new();
        let pieces = rings.pieces();
        runs.into_iter()
            .map(|(seat, first, end)| {
                let (low, high) = (first / DRAFT_BLOCK, end.div_ceil(DRAFT_BLOCK));
                match rings.of_seat.get(seat).copied().flatten() {
                    // (a ring with an extent of its own holds it whole: a seat that holds one takes nothing more, and a
                    // seat that takes one takes a whole ring's extent)
                    Some(_) if pieces => 0,
                    _ if pieces && counted.contains(&seat) => 0,
                    _ if pieces => {
                        counted.push(seat);
                        RING_BLOCKS
                    }
                    Some(ring) if first > 0 => {
                        let (from, to) = rings.written_of(ring);
                        rings.slots_wanted(ring, low.min(from), high.max(to))
                    }
                    _ if counted.contains(&seat) => 0,
                    _ => {
                        counted.push(seat);
                        (high - low.min(high)).min(RING_BLOCKS)
                    }
                }
            })
            .sum()
    }

    /// **The ring blocks a draft call may take**: every seat whose context stands somewhere, through its draft's block and
    /// the one past it ([`Self::can_draft`]'s reach).
    #[must_use]
    pub fn ring_blocks_for_drafts(&self) -> usize {
        self.ring_blocks_for(self.held.iter().enumerate().filter_map(|(seat, held)| {
            held.map(|held| (seat, held.max(1), held + 2 * DRAFT_BLOCK))
        }))
    }

    /// **The ring extents to back for `blocks` more ring blocks to be taken** (in the order to back them): none where the
    /// free backed blocks cover them, none without rings, never past the rings' pool. Where the rings pack, the extents
    /// past those backed; where each ring has its own extent, the lowest no one backed, an extent a ring.
    #[must_use]
    pub fn ring_extents_for(&self, blocks: usize) -> Vec<usize> {
        let Some(rings) = self.rings.as_ref() else {
            return Vec::new();
        };
        let free = rings.free_blocks();
        if blocks <= free {
            return Vec::new();
        }
        let each = if rings.pieces() {
            RING_BLOCKS
        } else {
            rings.extent_blocks
        };
        self.ring_extents_to(rings.backed() + (blocks - free).div_ceil(each))
    }

    /// **The ring extents to back for `extents` to be backed** (in the order to back them): the extents past the backed
    /// run where the rings pack, the lowest no one backed where each ring has its own; never past the rings' pool.
    #[must_use]
    pub fn ring_extents_to(&self, extents: usize) -> Vec<usize> {
        let Some(rings) = self.rings.as_ref() else {
            return Vec::new();
        };
        let extents = extents.min(rings.pool_extents());
        if !rings.pieces() {
            return (rings.backed_run()..extents.max(rings.backed_run())).collect();
        }
        (0..rings.pool_extents())
            .filter(|extent| !rings.is_mapped(*extent))
            .take(extents.saturating_sub(rings.backed()))
            .collect()
    }

    /// **The ring blocks the window `handle` keeps** (a seat attaching it at its end takes as many): zero where it keeps
    /// none.
    #[must_use]
    pub fn window_blocks(&self, handle: u64) -> usize {
        let (Some(rings), Some(held)) = (self.rings.as_ref(), self.prefixes.get(&handle)) else {
            return 0;
        };
        held.window
            .map_or(0, |(ring, _)| rings.slots_of(ring).iter().flatten().count())
    }

    /// The ring extents backed now.
    #[must_use]
    pub fn ring_backed_extents(&self) -> usize {
        self.rings.as_ref().map_or(0, Rings::backed)
    }

    /// The extents every ring spans (zero without rings): a ring's own each where an extent holds a whole ring.
    #[must_use]
    pub fn ring_pool_extents(&self) -> usize {
        self.rings.as_ref().map_or(0, Rings::pool_extents)
    }

    /// **The device backed the ring extents `extents`**: the rings they hold may be taken.
    pub fn ring_backed(&mut self, extents: &[usize]) {
        if let Some(rings) = self.rings.as_mut() {
            for &extent in extents {
                if let Some(mapped) = rings.mapped.get_mut(extent) {
                    *mapped = true;
                }
            }
        }
    }

    /// **The backed ring extents past `keep` spare ones that no seat's ring holds**, in the order to give them back (a
    /// published prefix's window ring is a cached record, given back with its extent). Where the rings pack, the extents
    /// past the highest a seat's ring reaches, from the top; where each ring has its own extent, every backed one no seat's
    /// ring holds, wherever it lies (a ring freed out of order pins nothing), the ones no window holds first.
    #[must_use]
    pub fn ring_spare_extents(&self, keep: usize) -> Vec<usize> {
        let Some(rings) = self.rings.as_ref() else {
            return Vec::new();
        };
        if !rings.pieces() {
            // (past the seats' rings and every pinned window, [`Self::pin_prefix`])
            let pinned_top = rings
                .holder
                .iter()
                .zip(&rings.slots)
                .filter(|(holder, _)| {
                    matches!(holder, Some(RingHolder::Prefix(handle)) if self.pinned_prefixes.contains_key(handle))
                })
                .flat_map(|(_, slots)| slots.iter().flatten())
                .map(|block| *block as usize + 1)
                .max()
                .unwrap_or(0);
            let run = rings.backed_run();
            let spare = run.saturating_sub(rings.extents_of(pinned_top) + keep);
            return (run - spare..run).rev().collect();
        }
        let holder = |ring: usize| rings.holder.get(ring).copied().flatten();
        let backed = (0..rings.count).filter(|ring| rings.is_mapped(*ring));
        let mut spare: Vec<usize> = backed
            .clone()
            .filter(|ring| holder(*ring).is_none())
            .collect();
        spare.extend(backed.filter(|ring| {
            matches!(holder(*ring), Some(RingHolder::Prefix(handle))
                if !self.pinned_prefixes.contains_key(&handle))
        }));
        spare.truncate(spare.len().saturating_sub(keep));
        spare
    }

    /// **The device gives the ring extents `extents` back**: the windows in them are forgotten (cached records) and
    /// their rings are taken no more before the device unmaps them. Nothing changes where a seat's ring holds a block
    /// in one.
    ///
    /// # Errors
    /// A seat's ring holding a block in one of the extents.
    pub fn ring_given_back(&mut self, extents: &[usize]) -> io::Result<()> {
        let mut gone = Vec::new();
        if let Some(rings) = self.rings.as_mut() {
            if extents.iter().any(|extent| rings.seat_holds_in(*extent)) {
                return Err(io::Error::other(
                    "a drafter ring held in an extent given back",
                ));
            }
            let blocks = rings.extent_blocks;
            let pinned_in = rings.holder.iter().zip(&rings.slots).any(|(holder, slots)| {
                matches!(holder, Some(RingHolder::Prefix(handle)) if self.pinned_prefixes.contains_key(handle))
                    && slots
                        .iter()
                        .flatten()
                        .any(|block| extents.contains(&(*block as usize / blocks)))
            });
            if pinned_in {
                return Err(io::Error::other(
                    "a pinned prefix's window held in an extent given back",
                ));
            }
            for &extent in extents {
                if let Some(mapped) = rings.mapped.get_mut(extent) {
                    *mapped = false;
                }
            }
            // a prefix's ring holding a block an extent given back held is a cached record given back with it
            let blocks = rings.extent_blocks;
            for (holder, slots) in rings.holder.iter().zip(&rings.slots) {
                if let Some(RingHolder::Prefix(handle)) = holder
                    && slots
                        .iter()
                        .flatten()
                        .any(|block| extents.contains(&(*block as usize / blocks)))
                {
                    gone.push(*handle);
                }
            }
        }
        for handle in gone {
            self.forget_window(handle);
        }
        Ok(())
    }

    /// **What the rings hold of `P`, in extents**: the extents seats' rings hold and those published prefixes' windows
    /// hold (`(seats, windows)`; a window in an extent a seat's ring holds counted with the seat's). Where each ring has
    /// its own extent, the backed extents past these are spare ones ([`Self::ring_spare_extents`]), so once a room road has
    /// given them back the backed extents are exactly these: a drafting seat's record and a window's are one extent each,
    /// the figure [`shared_drafter_seat_record_bytes`] prices.
    #[must_use]
    pub fn ring_held_extents(&self) -> (usize, usize) {
        let Some(rings) = self.rings.as_ref() else {
            return (0, 0);
        };
        if rings.pieces() {
            let held = |seat: bool| {
                (0..rings.count)
                    .filter(|ring| rings.is_mapped(*ring))
                    .filter(|ring| match rings.holder.get(*ring).copied().flatten() {
                        Some(RingHolder::Seat(_)) => seat,
                        Some(RingHolder::Prefix(_)) => !seat,
                        None => false,
                    })
                    .count()
            };
            return (held(true), held(false));
        }
        let blocks = rings.extent_blocks;
        let held = |seats: bool| -> Vec<usize> {
            let mut extents: Vec<usize> = rings
                .holder
                .iter()
                .zip(&rings.slots)
                .filter(|(holder, _)| {
                    matches!(holder, Some(RingHolder::Seat(_))) == seats && holder.is_some()
                })
                .flat_map(|(_, slots)| slots.iter().flatten().map(|block| *block as usize / blocks))
                .collect();
            extents.sort_unstable();
            extents.dedup();
            extents
        };
        let seats = held(true);
        let windows = held(false)
            .into_iter()
            .filter(|extent| !seats.contains(extent))
            .count();
        (seats.len(), windows)
    }

    /// **The ring extents the promised seats take** (`promised`, each seat's promised positions): each promised seat's
    /// ring through its promise and the draft's two blocks past it, at most [`RING_BLOCKS`] (2026-12-10: a ring grows with
    /// its context's reach, so a short promise backs its blocks and a long one a whole window), never fewer blocks than
    /// its ring holds, and the blocks every other seat's ring holds; at most the pool, never fewer than the seats' rings
    /// reach, and never fewer than the backend's floor of whole rings once any seat is promised ([`Self::ring_promise_floor`]).
    /// Zero without rings. Every promised seat is counted at once, so a burst's rings are backed at its promises,
    /// not one seat at a time in its passes (on one R9700 the first 32-client cell ran 1.2 % slower backed so, 2026-12-09).
    ///
    /// Where each ring has its own extent, an extent a seat whose ring is held or promised, at least the floor's.
    #[must_use]
    pub fn ring_promised_extents(&self, promised: impl IntoIterator<Item = usize>) -> usize {
        let promised: Vec<usize> = self.promised_drafting(promised).collect();
        self.rings.as_ref().map_or(0, |rings| {
            if rings.pieces() {
                let mut seats: Vec<bool> = rings.of_seat.iter().map(Option::is_some).collect();
                let mut any = false;
                for (seat, positions) in promised.into_iter().enumerate() {
                    if positions > 0 {
                        put(&mut seats, seat, true);
                        any = true;
                    }
                }
                let held = seats.iter().filter(|seat| **seat).count();
                let floor = if any { rings.floor } else { 0 };
                return held.max(floor).min(rings.pool_extents());
            }
            let holds = |seat: usize| {
                rings
                    .of_seat
                    .get(seat)
                    .copied()
                    .flatten()
                    .map_or(0, |ring| rings.slots_of(ring).iter().flatten().count())
            };
            let mut counted = vec![false; rings.of_seat.len()];
            let mut blocks: usize = promised
                .into_iter()
                .enumerate()
                .filter(|&(_, positions)| positions > 0)
                .map(|(seat, positions)| {
                    put(&mut counted, seat, true);
                    (positions.div_ceil(DRAFT_BLOCK) + 2)
                        .min(RING_BLOCKS)
                        .max(holds(seat))
                })
                .sum();
            blocks += (0..rings.of_seat.len())
                .filter(|seat| !counted.get(*seat).copied().unwrap_or(false))
                .map(holds)
                .sum::<usize>();
            if counted.contains(&true) {
                blocks = blocks.max(rings.floor * RING_BLOCKS);
            }
            rings.extents_of(blocks)
        })
    }

    /// **The pool addresses every seat's served window**, up to [`DRAFT_POOL_MOST_BLOCKS`].
    /// If any layer uses table blocks for keys and values, call this only before
    /// [`Self::back_in_extents`] under the target's budget. A physically backed
    /// pool without a budget keeps the [`GEMMA4_DRAFT_POSITIONS`] limit.
    ///
    /// When every layer keeps both keys and values in [`Self::ring_windows`],
    /// the ordinary blocks are logical indices for append and verify. With no
    /// physical table arena the backend may size these indices without an
    /// extent budget. The row stride and ring offsets already follow the served
    /// geometry. Neither the device table nor the rings grow.
    ///
    /// # Errors
    /// A table that holds a block already, or refuses the pool.
    pub fn size_by_need(&mut self) -> io::Result<()> {
        if self.table.blocks_in_use() > 0 {
            return Err(io::Error::other(
                "a drafter pool resized while a block is held",
            ));
        }
        self.table = BlockTable::pooled(self.geometry, self.need_blocks).map_err(other)?;
        Ok(())
    }

    /// **The bytes one layer's keys (or values) take over every block of the pool and the block past it**, half precision
    /// at a key row of `kv_width`: what a device reserves (and backs only as extents are taken).
    #[must_use]
    pub fn arena_bytes(&self, kv_width: usize) -> usize {
        (self.table.pool_blocks() + 1) * DRAFT_BLOCK * kv_width * 2
    }

    /// The blocks the pool addresses.
    #[must_use]
    pub fn pool_blocks(&self) -> usize {
        self.table.pool_blocks()
    }

    /// **The pool backed an extent of `extent_blocks` blocks at a time, as records of the device's `P`** (the coordinator's
    /// design of 2026-12-08, as vLLM's drafter layers are cache groups of the target's one pool): no block is handed out
    /// until the device backs its extent ([`Self::grow_to`]), and whole extents no block holds go back
    /// ([`Self::spare_extents`], [`Self::shrink_to`]). Blocks are handed lowest first, so the held blocks stay low.
    ///
    /// # Errors
    /// An extent of no block, or a table that holds a block already.
    pub fn back_in_extents(&mut self, extent_blocks: usize) -> io::Result<()> {
        if extent_blocks == 0 {
            return Err(io::Error::other("a drafter pool extent of no block"));
        }
        self.table.limit_blocks(0).map_err(other)?;
        self.extent_blocks = Some(extent_blocks);
        Ok(())
    }

    /// The blocks one extent holds, `None` for a pool backed whole.
    #[must_use]
    pub const fn extent_blocks(&self) -> Option<usize> {
        self.extent_blocks
    }

    /// **The extents backed now**: the table's limit over an extent's blocks (zero for a pool backed whole).
    #[must_use]
    pub fn backed_extents(&self) -> usize {
        self.extent_blocks
            .map_or(0, |blocks| self.table.block_limit().div_ceil(blocks))
    }

    /// **The extents the whole pool spans** (zero for a pool backed whole).
    #[must_use]
    pub fn pool_extents(&self) -> usize {
        self.extent_blocks
            .map_or(0, |blocks| self.table.pool_blocks().div_ceil(blocks))
    }

    /// **The extents of `extent_blocks` blocks the pool and the block past it span** (a tile past a row's last block reads
    /// the block physically after it): a pool backed whole maps these and no more; past [`Self::pool_extents`] the last of
    /// them holds only the block past the pool and is mapped with the pool's last extent.
    #[must_use]
    pub fn arena_extents(&self, extent_blocks: usize) -> usize {
        (self.table.pool_blocks() + 1).div_ceil(extent_blocks.max(1))
    }

    /// **The extents to back past those backed for `wanted` more blocks to be handed out**: none where the free blocks
    /// cover them, none for a pool backed whole, and never past the pool.
    #[must_use]
    pub fn extents_for(&self, wanted: usize) -> usize {
        let Some(blocks) = self.extent_blocks else {
            return 0;
        };
        let free = self.table.free_blocks();
        if wanted <= free {
            return 0;
        }
        (wanted - free)
            .div_ceil(blocks)
            .min(self.pool_extents().saturating_sub(self.backed_extents()))
    }

    /// **The device backed the first `extents` extents**: their blocks may be handed out.
    ///
    /// # Errors
    /// A table that refuses the limit.
    pub fn grow_to(&mut self, extents: usize) -> io::Result<()> {
        let Some(blocks) = self.extent_blocks else {
            return Ok(());
        };
        let limit = (extents * blocks).min(self.table.pool_blocks());
        if limit > self.table.block_limit() {
            self.table.limit_blocks(limit).map_err(other)?;
        }
        Ok(())
    }

    /// **The backed extents past `keep` spare ones that no block holds**, from the top: what the device may give back.
    #[must_use]
    pub fn spare_extents(&self, keep: usize) -> usize {
        let Some(blocks) = self.extent_blocks else {
            return 0;
        };
        let held = self.table.held_extent().div_ceil(blocks);
        self.backed_extents().saturating_sub(held + keep)
    }

    /// **The pool keeps its first `extents` extents** (at least those a block is held in): the blocks past them go out of
    /// every row's reach before the device unmaps them.
    ///
    /// # Errors
    /// A table that refuses the limit (a block held past it).
    pub fn shrink_to(&mut self, extents: usize) -> io::Result<()> {
        let Some(blocks) = self.extent_blocks else {
            return Ok(());
        };
        let limit = (extents * blocks).min(self.table.pool_blocks());
        if limit < self.table.block_limit() {
            self.table.limit_blocks(limit).map_err(other)?;
        }
        Ok(())
    }

    /// **The blocks the reaches `(seat, positions, restart)` map past what their seats hold** (a restart maps from
    /// nothing): what a pass or a draft call may take of the pool, for the device to back first.
    #[must_use]
    pub fn blocks_for(&self, reaches: impl IntoIterator<Item = (usize, usize, bool)>) -> usize {
        reaches
            .into_iter()
            .map(|(seat, positions, restart)| {
                let held = if restart {
                    0
                } else {
                    self.table.held(seat).unwrap_or(0)
                };
                positions.div_ceil(DRAFT_BLOCK).saturating_sub(held)
            })
            .sum()
    }

    /// **The extents the pool must hold for the promised seats** (the one-pool rule of 2026-12-08: a drafter's contexts
    /// are promised as the target's blocks are): each promised seat's context through its promise (`promised`, positions)
    /// and the draft's two blocks past it, and the blocks the published prefixes hold, at most the pool, in whole extents;
    /// never fewer than the extents a held block already reaches. Zero for a pool backed whole.
    #[must_use]
    pub fn promised_extents(&self, promised: impl IntoIterator<Item = usize>) -> usize {
        let Some(extent) = self.extent_blocks else {
            return 0;
        };
        let seats: usize = self
            .promised_drafting(promised)
            .filter(|&positions| positions > 0)
            .map(|positions| positions.div_ceil(DRAFT_BLOCK) + 2)
            .sum();
        let prefixes: usize = self.prefixes.values().map(|held| held.blocks.len()).sum();
        let blocks = (seats + prefixes).min(self.table.pool_blocks());
        blocks
            .div_ceil(extent)
            .max(self.table.held_extent().div_ceil(extent))
            .min(self.pool_extents())
    }

    /// **The blocks a draft call may map**: every seat whose context stands somewhere, through its draft's block and the
    /// one past it ([`Self::can_draft`]'s reach).
    #[must_use]
    pub fn blocks_for_drafts(&self) -> usize {
        self.blocks_for(
            self.held
                .iter()
                .enumerate()
                .filter_map(|(seat, held)| held.map(|held| (seat, held + 2 * DRAFT_BLOCK, false))),
        )
    }

    /// **`seats` let their contexts go** (the coordinator's lever of 2026-12-08, as vLLM's cache groups hold nothing for a
    /// request that does not draft): a seat the drafter proposes nothing for holds no block of its pool, and drafts nothing
    /// more until its seat starts again from position zero (a context is never rebuilt past the target's captures, which
    /// are not kept). Answers how many seats held one.
    pub fn let_go(&mut self, seats: &[usize]) -> usize {
        let mut gone = 0;
        for &seat in seats {
            // (a copy in flight reads or writes its context: let go at a later pass, [`Self::pin_seat`])
            if self.held(seat).is_some() && !self.pinned_seats.contains(&seat) {
                self.release(seat);
                gone += 1;
            }
        }
        gone
    }

    /// **The host's gate let `seat`'s request go** (ABI 86's `let_go_drafting`, 2026-12-17): it asks no draft for the seat
    /// again in its request, so its feed note stands idle ([`note_let_go`]) and its context goes now ([`Self::let_go`]),
    /// where it waited out [`DRAFTER_IDLE_PASSES`] fed passes and held every chained step back while its last ask was
    /// within a block. A seat a copy in flight pins is let go by the next pass that carries it ([`Self::note_pass`]).
    /// Answers whether it held a context it let go now.
    pub fn let_go_for_good(&mut self, seat: usize) -> bool {
        let seats = self.seats();
        self.kept_fed.remove(&seat);
        note_let_go(&mut self.feed, seats, seat);
        self.let_go(&[seat]) > 0
    }

    /// **`seat`'s drafts give way to a waiting request for a while** (ABI 92's `hold_drafting`): until `on` is false, its
    /// release or its let-go no idle count and no chained step lets its context go, and it may chain at every step, so it
    /// drafts from a context without a gap once the hold ends.
    pub fn keep_fed(&mut self, seat: usize, on: bool) {
        if on {
            self.kept_fed.insert(seat);
        } else {
            self.kept_fed.remove(&seat);
        }
    }

    /// Whether `seat`'s context is kept fed ([`Self::keep_fed`]).
    #[must_use]
    pub fn is_kept_fed(&self, seat: usize) -> bool {
        self.kept_fed.contains(&seat)
    }

    /// **`seat`'s request drafts nothing** (the 3090's 32K prompt of 2026-12-11, refused 400 for the eight blocks its
    /// drafter's context lacked on an idle card where its key/value blocks went to the host store): a drafter's context
    /// never costs a request its promise, as its ring never does. The seat's context goes ([`Self::let_go`]'s rule: it
    /// drafts nothing more), its promise asks the pool nothing ([`Self::promised_extents`],
    /// [`Self::ring_promised_extents`]) and no pass opens it again, until [`Self::take_in`] at its next request's promise.
    /// A seat a copy in flight pins keeps its context until a later release; it is left out all the same. Answers whether
    /// it was drafting.
    pub fn leave_out(&mut self, seat: usize) -> bool {
        if !self.pinned_seats.contains(&seat) {
            self.release(seat);
        }
        self.left_out.insert(seat)
    }

    /// **`seat`'s next request may draft again** (its first promise): undoes [`Self::leave_out`]. Answers whether it was
    /// left out.
    pub fn take_in(&mut self, seat: usize) -> bool {
        self.left_out.remove(&seat)
    }

    /// Whether `seat`'s request was left out of drafting ([`Self::leave_out`]).
    #[must_use]
    pub fn left_out(&self, seat: usize) -> bool {
        self.left_out.contains(&seat)
    }

    /// `promised` (each seat's promised positions, in seat order) with the seats left out of drafting at zero.
    fn promised_drafting(
        &self,
        promised: impl IntoIterator<Item = usize>,
    ) -> impl Iterator<Item = usize> {
        promised.into_iter().enumerate().map(|(seat, positions)| {
            if self.left_out.contains(&seat) {
                0
            } else {
                positions
            }
        })
    }

    /// **A pass carried `runs`** (`(seat, rows)`, `sequence` one seat's sequence): each seat's feed note moves
    /// ([`after_pass`]), and a seat that went [`DRAFTER_IDLE_PASSES`] decode steps without asking a draft is let go
    /// ([`Self::let_go`]): the host's gate held it plain, so it appends nothing more and its blocks go back. Answers the
    /// seats let go (a device drops what of theirs waits to be appended).
    pub fn note_pass(&mut self, runs: &[(usize, usize)], sequence: bool) -> Vec<usize> {
        let mut idle = Vec::new();
        for &(seat, rows) in runs {
            if let Some(note) = self.feed.get_mut(seat) {
                *note = after_pass(*note, rows, sequence);
                if self.kept_fed.contains(&seat) {
                    note.2 = 0;
                }
            }
            if !feeds_drafter(&self.feed, seat, Some(0)) && !idle.contains(&seat) {
                idle.push(seat);
            }
        }
        // a seat let go alone: the host's gate held it plain at its length ([`LongVerdict`])
        if let [(seat, _)] = runs
            && idle.contains(seat)
            && let Some(held) = self.held(*seat)
        {
            self.verdict.lost_at(held);
        }
        idle.retain(|seat| self.held(*seat).is_some() && !self.pinned_seats.contains(seat));
        self.let_go(&idle);
        idle
    }

    /// **Each seat's prompt end in the call under way** (ABI 48: `(seat, end)`, none outside a prompt call): what a run
    /// from position zero is judged by ([`LongVerdict`]).
    pub fn set_prompt_ends(&mut self, ends: &[(usize, usize)]) {
        self.prompt_ends.clear();
        self.prompt_ends.extend_from_slice(ends);
    }

    /// Where a lone request last stopped drafting ([`LongVerdict`]).
    #[must_use]
    pub const fn verdict(&self) -> LongVerdict {
        self.verdict
    }

    /// **The table's bytes, for the device's first copy**: the full layers' rows, then each ring's row where the sliding
    /// layers keep rings (entry `b` of ring `k` names the pool's block ring `k` holds for slot `b mod RING_BLOCKS` where its
    /// row was written over `b`, zero elsewhere: no row reads an entry its ring has not reached).
    #[must_use]
    pub fn table_bytes(&self) -> Vec<u8> {
        let mut bytes = self.table.to_le_bytes();
        if let Some(rings) = self.rings.as_ref() {
            let entries = rings.row_bytes / 4;
            bytes.reserve(rings.count * rings.row_bytes);
            for ring in 0..rings.count {
                let (from, to) = rings.written_of(ring);
                for block in 0..entries {
                    let entry = if (from..to).contains(&block) {
                        rings
                            .slots_of(ring)
                            .get(block % RING_BLOCKS)
                            .copied()
                            .flatten()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    bytes.extend_from_slice(&entry.to_le_bytes());
                }
            }
        }
        bytes
    }

    /// **Whether `seat` still feeds its drafter** ([`feeds_drafter`] over its own note and context): a pass none of whose
    /// seats feeds it, and that starts no context, captures nothing for the drafter.
    #[must_use]
    pub fn feeds(&self, seat: usize) -> bool {
        feeds_drafter(&self.feed, seat, self.held(seat))
    }

    /// The seats.
    #[must_use]
    pub fn seats(&self) -> usize {
        self.held.len()
    }

    /// The positions `seat`'s context holds, `None` where it drafts nothing.
    #[must_use]
    pub fn held(&self, seat: usize) -> Option<usize> {
        self.held.get(seat).copied().flatten()
    }

    /// The first position `seat`'s context holds.
    #[must_use]
    pub fn base(&self, seat: usize) -> usize {
        self.base.get(seat).copied().unwrap_or(0)
    }

    /// **A verify's commit**: `seat` keeps `positions` of its context; what a verify appended past them is written over by
    /// the rows that come next.
    pub fn keep(&mut self, seat: usize, positions: usize) {
        if let Some(held) = self.held.get_mut(seat)
            && let Some(at) = *held
        {
            *held = Some(at.min(positions));
        }
    }

    /// **A seat let go** (its release, or an image imported into it): its blocks back to the pool, its context, its expected
    /// and kept drafts gone.
    pub fn release(&mut self, seat: usize) {
        if seat < self.held.len() {
            // a seat that still asked drafts paid at its length ([`LongVerdict`])
            if let Some(held) = self.held(seat)
                && self
                    .since_ask
                    .get(seat)
                    .is_some_and(|since| *since < DRAFT_BLOCK)
            {
                self.verdict.paid_at(held);
            }
            put(&mut self.held, seat, None);
            put(&mut self.base, seat, 0);
            put(&mut self.expected, seat, None);
            put(&mut self.kept, seat, None);
            put(&mut self.asking, seat, false);
            put(&mut self.since_ask, seat, NEVER_ASKED);
            put(&mut self.feed, seat, (false, false, 0));
            put(&mut self.chained, seat, 0);
            self.kept_fed.remove(&seat);
            let _ = self.table.release(seat);
            self.give_ring(seat);
        }
    }

    /// **A seat whose target stands at `position` with nothing of the drafter's behind it** (a prefix attached from a
    /// cache that kept no drafter blocks): its context starts there, empty, and its draft attends only from it. A seat
    /// left out of drafting ([`Self::leave_out`]) starts none.
    pub fn start_at(&mut self, seat: usize, position: usize) {
        self.release(seat);
        if self.left_out.contains(&seat) {
            return;
        }
        put(&mut self.held, seat, Some(position));
        put(&mut self.base, seat, position);
    }

    /// **Why a chained step of `seat` at `position` is refused** (an ordinary `BUSY`, the host runs the round unchained):
    /// its context could draft there and it asked a draft within the last block of steps (a chained step would hold its next
    /// step prepared, and the host's gate drafts nothing over a prepared step), or it took a block of chained steps since its
    /// last ordinary one (so the gate may try its drafts again). `None` where it may chain: its context could not draft
    /// there (none, or a gap), or the host's gate has held it plain for a block of steps. `in_flight` chained passes on the
    /// card have not appended their rows yet, so a seat chaining stands that many behind its position.
    #[must_use]
    pub fn chain_refusal(
        &self,
        seat: usize,
        position: usize,
        in_flight: usize,
    ) -> Option<&'static str> {
        if self.kept_fed.contains(&seat) {
            return None;
        }
        chain_refusal_of(
            self.held(seat),
            self.since_ask.get(seat).copied().unwrap_or(NEVER_ASKED),
            self.chained.get(seat).copied().unwrap_or(0),
            (position, in_flight),
        )
    }

    /// **Whether `seat` asked a draft since its last step** ([`Self::plan_draft`]; [`Self::note_steps`] reads it away): a
    /// pass none of whose seats asked one feeds no draft before its next step, so a device may let its append wait.
    #[must_use]
    pub fn asked(&self, seat: usize) -> bool {
        self.asking.get(seat).copied().unwrap_or(false)
    }

    /// **`seats` took a step**, chained or not: whether each asked a draft before it is kept, and its chained steps counted
    /// (a chained step) or started again (an ordinary one).
    pub fn note_steps(&mut self, seats: &[usize], chained: bool) {
        for &seat in seats {
            let asked = self.asking.get_mut(seat).is_some_and(std::mem::take);
            if let Some(since) = self.since_ask.get_mut(seat) {
                *since = if asked { 0 } else { since.saturating_add(1) };
            }
            if let Some(steps) = self.chained.get_mut(seat) {
                *steps = if chained { *steps + 1 } else { 0 };
            }
        }
    }

    /// **A prefix published from `seat`'s first `positions`**: the drafter keeps its blocks of them under `handle`, where its
    /// context holds them all from zero. A seat whose context does not reach them publishes nothing of the drafter's, and the
    /// seats that attach the handle draft nothing until they start from zero.
    ///
    /// **Where the sliding layers keep rings, the prefix keeps the window behind its end** (2026-12-09, as vLLM's DFlash
    /// sliding manager caches a hit's last window of blocks and SGLang's window component keeps a node's window live): a
    /// ring of its own, a cached record taken only where one is backed and free (else the oldest prefix's), which the answer
    /// asks the device to copy the seat's ring into ([`RingCopy`]) before the seat writes on. Only where the seat's ring
    /// still holds that window: written from zero or a radius behind the end, and the seat not past the end by more than
    /// the ring's spare blocks. A seat that attaches the handle at its end then drafts from its first row.
    pub fn publish(&mut self, seat: usize, handle: u64, positions: usize) -> Option<RingCopy> {
        if positions == 0
            || !positions.is_multiple_of(DRAFT_BLOCK)
            || self.prefixes.contains_key(&handle)
            || self.base(seat) != 0
            || self.held(seat).is_none_or(|held| held < positions)
        {
            return None;
        }
        let blocks = self.table.share(seat, positions / DRAFT_BLOCK).ok()?;
        self.published += 1;
        self.prefixes.insert(
            handle,
            HeldPrefix {
                blocks,
                positions,
                order: self.published,
                window: None,
            },
        );
        self.keep_window(seat, handle, positions)
    }

    /// [`Self::publish`]'s window: the ring the prefix `handle` keeps, and the copy into it.
    fn keep_window(&mut self, seat: usize, handle: u64, positions: usize) -> Option<RingCopy> {
        let held = self.held(seat)?;
        // the ring still holds the window's blocks: the last write (a draft's two blocks past the context at most) has
        // not come round to the window's first block
        let reach = held + 2 * DRAFT_BLOCK;
        if !self.window_ready(seat, positions)
            || reach > positions + (RING_BLOCKS - WINDOW_BLOCKS) * DRAFT_BLOCK
        {
            return None;
        }
        let rings = self.rings.as_ref()?;
        let from_ring = rings.of_seat.get(seat).copied().flatten()?;
        let from = rings.from.get(seat).copied().unwrap_or(0);
        // the window takes a block for each slot the seat's ring holds: a ring is taken, and an older window forgotten for
        // it, only where it has room for that many
        let need = rings.slots_of(from_ring).iter().flatten().count();
        let ring = match rings.free_ring() {
            Some(ring) if rings.room_for(ring, need) => ring,
            Some(_) => return None,
            None => {
                let (owner, ring) = self.oldest_window(Some(handle))?;
                if !self.rings.as_ref()?.room_for(ring, need) {
                    return None;
                }
                self.forget_window(owner);
                ring
            }
        };
        let rings = self.rings.as_mut()?;
        rings.give_blocks(ring);
        // the prefix's ring takes a block for each slot the seat's ring holds, or keeps no window
        let held: Vec<usize> = (0..RING_BLOCKS)
            .filter(|slot| {
                rings
                    .slots_of(from_ring)
                    .get(*slot)
                    .copied()
                    .flatten()
                    .is_some()
            })
            .collect();
        if !rings.take_slots(ring, held.iter().copied(), true) {
            rings.give_blocks(ring);
            return None;
        }
        put(&mut rings.holder, ring, Some(RingHolder::Prefix(handle)));
        let blocks = ring_pairs(rings.slots_of(from_ring), rings.slots_of(ring));
        if let Some(prefix) = self.prefixes.get_mut(&handle) {
            prefix.window = Some((ring, from));
        }
        Some(RingCopy { blocks })
    }

    /// **A prefix attached to the empty `seat`**: the handle's first `positions` of the drafter's context adopted where the
    /// drafter holds them, the seat drafting nothing otherwise. **Attached at the handle's end where it keeps its window**
    /// ([`Self::publish`]), the seat takes a ring at once and the answer asks the device to copy the handle's ring into it
    /// ([`RingCopy`]), so the seat drafts from its first row; elsewhere (no window kept, no ring free, an attach short of
    /// the end) it drafts over the rows it writes itself ([`Self::window_opens`]).
    pub fn attach(
        &mut self,
        seat: usize,
        handle: u64,
        positions: usize,
        write: &mut RowWrite<'_>,
    ) -> Option<RingCopy> {
        self.release(seat);
        let held = self.prefixes.get(&handle)?;
        if positions == 0 || !positions.is_multiple_of(DRAFT_BLOCK) || positions > held.positions {
            return None;
        }
        // an attach past where a lone request last stopped drafting holds no context, as a prompt there builds none
        // ([`LongVerdict`]; one in `LONG_PROBE_REQUESTS` does)
        if !self.verdict.opens(positions) {
            return None;
        }
        let window = held.window.filter(|_| positions == held.positions);
        let blocks = held.blocks.get(..positions / DRAFT_BLOCK)?;
        let mapped = self.table.adopt(seat, blocks).ok()?;
        if let Some(row) = mapped.to_send()
            && write(mapped.at(), row).is_err()
        {
            let _ = self.table.release(seat);
            return None;
        }
        if let Some(entry) = self.held.get_mut(seat) {
            *entry = Some(positions);
        }
        let (from_ring, from) = window?;
        if !self.take_ring(seat, from, Some(handle)) {
            return None;
        }
        // the seat's ring reaches what the handle's window was written over, or the seat takes a ring of its own later
        if !self.reach_ring(seat, (from, positions), Some(handle), write) {
            self.give_ring(seat);
            return None;
        }
        let rings = self.rings.as_mut()?;
        put(&mut rings.high, seat, positions);
        let to = rings.of_seat.get(seat).copied().flatten()?;
        Some(RingCopy {
            blocks: ring_pairs(rings.slots_of(from_ring), rings.slots_of(to)),
        })
    }

    /// **The drafter's part of the prefix image of `handle`** ([`DraftContextImage`], ADR-0054 amendment of 2026-12-11): the
    /// blocks it holds of its context from zero and, where the sliding layers keep rings, the window its ring keeps behind
    /// its end. `None` for a handle that holds no context of the drafter's, or one whose ring was given back: its image
    /// carries the target's part alone.
    #[must_use]
    pub fn image_of(&self, handle: u64) -> Option<DraftContextImage> {
        let held = self.prefixes.get(&handle)?;
        let positions = held.positions;
        if held.blocks.len() != positions.div_ceil(DRAFT_BLOCK) {
            return None;
        }
        let window = match self.rings.as_ref() {
            None => Vec::new(),
            Some(rings) => {
                let (ring, _) = held.window?;
                let slots = rings.slots_of(ring);
                (image_window_head(positions)..positions.div_ceil(DRAFT_BLOCK))
                    .map(|block| slots.get(block % RING_BLOCKS).copied().flatten())
                    .collect::<Option<Vec<u32>>>()?
            }
        };
        Some(DraftContextImage {
            positions,
            blocks: held.blocks.clone(),
            window,
        })
    }

    /// **The drafter's part of `seat`'s own image** (a seat image or a parked seat, the ADR-0054 amendment of 2026-12-11 as
    /// a seat carries it): its context from zero through where it stands, at any position (its last block, partly written,
    /// named whole), named as a prefix's is ([`Self::image_of`]), so the empty seat that takes the image adopts it
    /// ([`Self::adopt_image`]) and drafts what this seat would have. `None` for a seat that holds no context, one started
    /// past zero, one whose table does not map every block it reaches, or one whose ring does not hold the window behind
    /// its end: it drafts nothing there, and its image carries the target's part alone.
    #[must_use]
    pub fn seat_image(&self, seat: usize) -> Option<DraftContextImage> {
        let positions = self.held(seat).filter(|positions| *positions > 0)?;
        if self.base(seat) != 0 || !self.window_ready(seat, positions) {
            return None;
        }
        let end = positions.div_ceil(DRAFT_BLOCK);
        let blocks = (0..end)
            .map(|block| self.table.mapped(seat, block).ok().flatten())
            .collect::<Option<Vec<u32>>>()?;
        let window = match self.rings.as_ref() {
            None => Vec::new(),
            Some(rings) => {
                let ring = rings.of_seat.get(seat).copied().flatten()?;
                let slots = rings.slots_of(ring);
                (image_window_head(positions)..end)
                    .map(|block| slots.get(block % RING_BLOCKS).copied().flatten())
                    .collect::<Option<Vec<u32>>>()?
            }
        };
        Some(DraftContextImage {
            positions,
            blocks,
            window,
        })
    }

    /// **An image's drafter part adopted by the empty `seat`** (ADR-0054 amendment of 2026-12-11; the import of a prefix the
    /// tier below kept, or of a seat's own image at any position): its context from zero through `positions`, the table's
    /// blocks mapped and, where the sliding layers keep rings, a ring taken from zero that reaches the window, as a seat
    /// that wrote its prompt holds them. The answer
    /// names the blocks the device copies the image's part into, so the seat drafts from its first row as after an attach
    /// on the card. `None`, the seat drafting nothing until it starts again, where the pool cannot hold the context (the
    /// published prefixes' blocks given back first, oldest first, as for a seat's own rows), a write fails, or a lone request
    /// stopped drafting at a shorter length ([`LongVerdict`]). The device backs the blocks' extents first
    /// ([`Self::blocks_for`], [`RING_BLOCKS`] ring blocks).
    pub fn adopt_image(
        &mut self,
        seat: usize,
        positions: usize,
        write: &mut RowWrite<'_>,
    ) -> Option<DraftContextImage> {
        self.release(seat);
        if seat >= self.held.len() || positions == 0 || !self.verdict.opens(positions) {
            return None;
        }
        let adopted = self.adopt_blocks(seat, positions, write);
        if adopted.is_none() {
            self.release(seat);
        }
        adopted
    }

    /// [`Self::adopt_image`]'s mapping, the seat released by the caller where it answers `None`.
    fn adopt_blocks(
        &mut self,
        seat: usize,
        positions: usize,
        write: &mut RowWrite<'_>,
    ) -> Option<DraftContextImage> {
        self.row(seat, positions, write).ok()?;
        let end = positions.div_ceil(DRAFT_BLOCK);
        let blocks = (0..end)
            .map(|block| self.table.mapped(seat, block).ok().flatten())
            .collect::<Option<Vec<u32>>>()?;
        let window = if self.rings.is_some() {
            if !self.take_ring(seat, 0, None)
                || !self.reach_ring(
                    seat,
                    (image_window_head(positions) * DRAFT_BLOCK, positions),
                    None,
                    write,
                )
            {
                return None;
            }
            let rings = self.rings.as_mut()?;
            let ring = rings.of_seat.get(seat).copied().flatten()?;
            put(&mut rings.high, seat, positions);
            let slots = rings.slots_of(ring);
            (image_window_head(positions)..end)
                .map(|block| slots.get(block % RING_BLOCKS).copied().flatten())
                .collect::<Option<Vec<u32>>>()?
        } else {
            Vec::new()
        };
        put(&mut self.held, seat, Some(positions));
        Some(DraftContextImage {
            positions,
            blocks,
            window,
        })
    }

    /// **`seat`'s context pinned, or a pin taken off** (a seat image's or a park's copy in flight reads it, an import's
    /// writes it, ADR-0054 amendment of 2026-12-11): an idle seat pinned is not let go ([`Self::let_go`]); its owner's
    /// own release still gives it back, the copies ended first. A seat is pinned or not (its owner's transfer words pin
    /// and unpin it as they pin a hybrid drafter's ring), never counted.
    pub fn pin_seat(&mut self, seat: usize, pinned: bool) {
        if pinned {
            self.pinned_seats.insert(seat);
        } else {
            self.pinned_seats.remove(&seat);
        }
    }

    /// **A published prefix pinned, or a pin taken off** (its image's export in flight reads its blocks and window): no
    /// pressure takes it while pinned (a seat's mapping gives back older prefixes, a ring older windows, a room road
    /// spare extents), and a drop or a window's forgetting asked meanwhile is done once its last pin goes.
    pub fn pin_prefix(&mut self, handle: u64, pinned: bool) {
        pin(&mut self.pinned_prefixes, handle, pinned);
        if !pinned
            && !self.pinned_prefixes.contains_key(&handle)
            && let Some(drop) = self.deferred.remove(&handle)
        {
            if drop {
                self.drop_prefix(handle);
            } else {
                self.forget_window(handle);
            }
        }
    }

    /// **A prefix handle dropped**: the drafter's references on its blocks given back, and its window's ring.
    pub fn drop_prefix(&mut self, handle: u64) {
        // (a copy in flight reads its blocks: dropped once it lands, [`Self::pin_prefix`])
        if self.pinned_prefixes.contains_key(&handle) {
            self.deferred.insert(handle, true);
            return;
        }
        self.forget_window(handle);
        if let Some(held) = self.prefixes.remove(&handle) {
            let _ = self.table.unshare(&held.blocks);
        }
    }

    /// **Gives the oldest published prefix's blocks back**, for a seat the pool could not map; `false` with none held.
    fn give_back_oldest(&mut self) -> bool {
        let Some(handle) = self
            .prefixes
            .iter()
            .filter(|(handle, _)| !self.pinned_prefixes.contains_key(*handle))
            .min_by_key(|(_, held)| held.order)
            .map(|(handle, _)| *handle)
        else {
            return false;
        };
        self.drop_prefix(handle);
        true
    }

    /// **The row of `seat`'s table mapped through `positions`**, sent to the device where it moved. A pool too dry to map it
    /// gives the published prefixes' blocks back, oldest first, before it refuses.
    ///
    /// # Errors
    /// A pool dry with no prefix left to give back, or a write that fails.
    pub fn row(
        &mut self,
        seat: usize,
        positions: usize,
        write: &mut RowWrite<'_>,
    ) -> io::Result<MappedRow> {
        let mapped = loop {
            match self.table.map_and_row(seat, positions) {
                Ok(mapped) => break mapped,
                Err(error) => {
                    if !self.give_back_oldest() {
                        return Err(other(error));
                    }
                }
            }
        };
        if let Some(row) = mapped.to_send() {
            write(mapped.at(), row)?;
        }
        Ok(mapped)
    }

    /// **A seat that drafts nothing until it starts again**: the pool could not map it, or its rows left a gap.
    pub fn forget(&mut self, seat: usize) {
        self.release(seat);
    }

    /// **Whether `seat` can draft its block at `position`**: its context stands there and the pool maps the block (a seat
    /// the pool cannot map drafts nothing until it starts again, and no other seat loses its draft).
    pub fn can_draft(&mut self, seat: usize, position: usize, write: &mut RowWrite<'_>) -> bool {
        if self.held(seat) != Some(position) || !self.window_opens(seat, position) {
            return false;
        }
        if self.row(seat, position + 2 * DRAFT_BLOCK, write).is_err()
            || !self.reach_ring(seat, (position, position + 2 * DRAFT_BLOCK), None, write)
        {
            self.forget(seat);
            return false;
        }
        true
    }

    /// **Whether a seat that did not ask can draft ahead of its ask**: as [`Self::can_draft`], but its block only where the
    /// pool has it without giving a published prefix back, and a seat it cannot map is left as it stands (its own ask
    /// decides).
    pub fn can_draft_ahead(
        &mut self,
        seat: usize,
        position: usize,
        write: &mut RowWrite<'_>,
    ) -> bool {
        if self.held(seat) != Some(position) || !self.window_opens(seat, position) {
            return false;
        }
        let mapped = match self.table.map_and_row(seat, position + 2 * DRAFT_BLOCK) {
            Ok(mapped) => match mapped.to_send() {
                Some(row) => write(mapped.at(), row).is_ok(),
                None => true,
            },
            Err(_) => false,
        };
        mapped && self.reach_ring(seat, (position, position + 2 * DRAFT_BLOCK), None, write)
    }

    /// **The runs of a pass whose rows continue their seats' contexts**, each mapped through its end and a block past it:
    /// `runs` are `(seat, first position, rows, row of the pass)`. A run that does not continue its seat's context (a gap past
    /// what it holds, a write below a published prefix or below its base) leaves that seat drafting nothing; a run from
    /// position zero starts it. Whatever was drafted for a seat named is behind its rows now. [`Self::appended`] states the
    /// runs the device appended.
    pub fn plan_append(
        &mut self,
        runs: &[(usize, usize, usize, usize)],
        write: &mut RowWrite<'_>,
    ) -> Vec<ContextAppend> {
        let mut kept = Vec::with_capacity(runs.len());
        for &(seat, first, rows, row) in runs {
            if seat >= self.held.len() {
                continue;
            }
            put(&mut self.kept, seat, None);
            if first == 0 {
                self.release(seat);
                if self.left_out.contains(&seat) {
                    continue;
                }
                // a prompt past where a lone request last stopped drafting builds no context, but one in
                // `LONG_PROBE_REQUESTS` ([`LongVerdict`])
                let end = self
                    .prompt_ends
                    .iter()
                    .find(|(at, _)| *at == seat)
                    .map(|(_, end)| *end);
                if end.is_some_and(|end| !self.verdict.opens(end)) {
                    continue;
                }
                put(&mut self.held, seat, Some(0));
            }
            let frozen = self.table.frozen_positions(seat).unwrap_or(usize::MAX);
            let base = self.base.get(seat).copied().unwrap_or(0);
            match self.held.get(seat).copied().flatten() {
                Some(held) if first <= held && first >= frozen && first >= base => {}
                _ => {
                    self.forget(seat);
                    continue;
                }
            }
            self.rewind_ring(seat, first);
            match self.row(seat, first + rows + DRAFT_BLOCK, write) {
                // a seat holding a context holds a ring where the sliding layers keep rings, written from its first row,
                // and the ring reaches the run's rows
                Ok(mapped)
                    if self.take_ring(seat, first, None)
                        && self.reach_ring(seat, (first, first + rows), None, write) =>
                {
                    kept.push(ContextAppend {
                        seat,
                        first,
                        rows,
                        row,
                        mapped,
                        window: self.window_row(seat),
                        window_skip: rows.saturating_sub(RING_APPEND_ROWS),
                    });
                }
                // the pool or the rings are dry: this seat drafts nothing until it starts again
                _ => self.forget(seat),
            }
        }
        kept
    }

    /// **The device appended `runs`**: each seat's context ends past its rows.
    pub fn appended(&mut self, runs: &[ContextAppend]) {
        for run in runs {
            if let Some(held) = self.held.get_mut(run.seat) {
                *held = Some(run.first + run.rows);
            }
            if let Some(rings) = self.rings.as_mut()
                && let Some(high) = rings.high.get_mut(run.seat)
            {
                *high = (*high).max(run.first + run.rows);
            }
        }
    }

    /// **What a step's picks say `seat` drafts next**: `Some((position, anchor))` from a verify run all of whose rows were
    /// picked on the device ([`next_draft`]), `None` for any other run (its next ask drafts on its own).
    pub fn expect(&mut self, seat: usize, next: Option<(usize, u32)>) {
        if let Some(expected) = self.expected.get_mut(seat) {
            *expected = next;
        }
    }

    /// **A decode row of `seat` at `position` picked greedily as `pick`**: the seat's next draft is past it, after its pick (a
    /// round that drafts after a plain one then drafts every such seat in its first ask's one pass).
    pub fn expect_after_row(&mut self, seat: usize, position: usize, pick: u32) {
        self.expect(seat, Some((position + 1, pick)));
    }

    /// **A step's run of `seat` read back**: `tokens` written at `first`, `greedy` the greedy picks of its rows where every
    /// row was picked on the device (greedily, or drawn or judged there where the backend passes those), `None` otherwise (a
    /// run with a row nobody picked there). The seat expects the draft its picks name ([`next_draft`]), or none; every backend's step answers it so.
    pub fn expect_run(
        &mut self,
        seat: usize,
        first: usize,
        tokens: &[u32],
        greedy: Option<&[u32]>,
    ) {
        self.expect(
            seat,
            greedy.and_then(|picks| next_draft(first, tokens, picks)),
        );
    }

    /// **One draft call's plan** over `requests` (`(seat, position, anchor)`): every ask notes that its seat asked; a request
    /// a draft run before it asked already answers is answered from it; the others are drafted where their context stands
    /// at their position, then every other seat whose next draft its last verify named and whose block the pool maps.
    pub fn plan_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        write: &mut RowWrite<'_>,
    ) -> DraftPlan {
        let mut answers = vec![Vec::new(); requests.len()];
        let mut asked: Vec<(usize, usize, u32)> = Vec::new();
        for (answer, &(seat, position, anchor)) in answers.iter_mut().zip(requests) {
            if let Some(asking) = self.asking.get_mut(seat) {
                *asking = true;
            }
            let seats = self.held.len();
            note_asked(&mut self.feed, seats, seat);
            match self.kept.get_mut(seat).and_then(Option::take) {
                Some(kept)
                    if kept.position == position
                        && kept.anchor == anchor
                        && kept.proposals.len() >= want =>
                {
                    *answer = kept.proposals.into_iter().take(want).collect();
                }
                _ => asked.push((seat, position, anchor)),
            }
        }
        let mut drafting: Vec<(usize, usize, u32)> = Vec::new();
        for (seat, position, anchor) in asked {
            if !drafting.iter().any(|(held, ..)| *held == seat)
                && self.can_draft(seat, position, write)
            {
                drafting.push((seat, position, anchor));
            }
        }
        if !drafting.is_empty() {
            for seat in 0..self.expected.len() {
                if let Some(Some((position, anchor))) = self.expected.get(seat).copied()
                    && self.kept.get(seat).is_some_and(Option::is_none)
                    && !drafting.iter().any(|(held, ..)| *held == seat)
                    && self.can_draft_ahead(seat, position, write)
                {
                    drafting.push((seat, position, anchor));
                }
            }
        }
        DraftPlan { answers, drafting }
    }

    /// **The draft kept for `seat`'s ask is dropped** (one drawn under another request's draw,
    /// [`crate::selector::DrawnDrafts::stands`]).
    pub fn drop_kept(&mut self, seat: usize) {
        put(&mut self.kept, seat, None);
    }

    /// **A draft pass's proposals placed**: each drafted seat's answers its ask in `requests` where it asked, and is kept for
    /// its own ask otherwise.
    pub fn drafted(
        &mut self,
        requests: &[(usize, usize, u32)],
        pass: &[(usize, usize, u32)],
        picked: Vec<Vec<u32>>,
        answers: &mut [Vec<u32>],
    ) {
        for (&(seat, position, anchor), proposals) in pass.iter().zip(picked) {
            match requests
                .iter()
                .position(|(asking, at, _)| *asking == seat && *at == position)
            {
                Some(index) => {
                    if let Some(answer) = answers.get_mut(index) {
                        *answer = proposals;
                    }
                }
                None => {
                    if let Some(kept) = self.kept.get_mut(seat) {
                        *kept = Some(Kept {
                            position,
                            anchor,
                            proposals,
                        });
                    }
                }
            }
        }
    }
}

/// `value` into `slots[seat]` where the seat is one of them; a seat past them is not a seat of the pool.
fn put<T>(slots: &mut [T], seat: usize, value: T) {
    if let Some(slot) = slots.get_mut(seat) {
        *slot = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A seat chains unless it asked a draft within the last block or has chained a block**, and a seat that never asked
    /// chains from its first step.
    ///
    /// **Mutation caught:** a new seat started as one that had just asked (every round's chain refused while seats arrive),
    /// the ask's block or the chain's block not read, or a seat whose context does not stand at the step refused.
    #[test]
    fn a_seat_that_never_asked_a_draft_chains() {
        assert_eq!(chain_refusal_of(Some(100), NEVER_ASKED, 0, (100, 0)), None);
        assert!(chain_refusal_of(Some(100), 0, 0, (100, 0)).is_some());
        assert!(chain_refusal_of(Some(100), DRAFT_BLOCK - 1, 0, (100, 0)).is_some());
        assert_eq!(chain_refusal_of(Some(100), DRAFT_BLOCK, 0, (100, 0)), None);
        assert!(chain_refusal_of(Some(100), NEVER_ASKED, DRAFT_BLOCK, (100, 0)).is_some());
        assert_eq!(chain_refusal_of(None, 0, DRAFT_BLOCK, (100, 0)), None);
        assert_eq!(chain_refusal_of(Some(97), 0, DRAFT_BLOCK, (100, 2)), None);
        assert!(chain_refusal_of(Some(98), 0, 0, (100, 2)).is_some());
        assert_eq!(chain_refusal_of(Some(101), 0, DRAFT_BLOCK, (100, 0)), None);
    }

    /// **A verify run's next draft is where the host's greedy acceptance leaves the seat**: every proposal kept, none, and a
    /// run of the anchor alone.
    ///
    /// **Mutation caught:** the position not past the kept proposals, the anchor read from the proposals instead of the
    /// picks, or acceptance that goes on past the first rejected proposal.
    #[test]
    fn a_verify_runs_next_draft_follows_greedy_acceptance() {
        assert_eq!(
            next_draft(100, &[7, 1, 2, 3], &[1, 2, 9, 4]),
            Some((103, 9))
        );
        assert_eq!(next_draft(100, &[7, 1, 2], &[1, 2, 5]), Some((103, 5)));
        assert_eq!(next_draft(10, &[7, 1, 2], &[8, 2, 5]), Some((11, 8)));
        assert_eq!(next_draft(0, &[7], &[4]), Some((1, 4)));
        assert_eq!(next_draft(0, &[7, 1], &[4]), None);
        // a pick that is no token ends the walk and anchors nothing, even where a proposal reads as it
        let none = tenta_device::plugin::repr::GreedyPickRepr::NONE_TOKEN;
        assert_eq!(next_draft(100, &[7, 1, 2], &[1, none, 5]), None);
        assert_eq!(next_draft(100, &[7, none, 2], &[none, 2, 5]), None);
        assert_eq!(next_draft(100, &[7, 1, 2], &[none, 2, 5]), None);
    }

    /// **A served window that ends inside a block takes its drafter's contexts**: the seat's row is rounded up to whole
    /// blocks, so a `tenta run` of 101 positions keeps the drafter, and a window of whole blocks keeps its row.
    ///
    /// **Mutation caught:** the row left at the window's own positions (the table refuses the geometry).
    #[test]
    fn a_window_inside_a_block_is_rounded_to_whole_blocks() {
        let contexts = DraftContexts::new(1, 101, 1024).expect("a window of 101 positions");
        assert_eq!(geometry_blocks(101, 1), 9);
        assert_eq!(geometry_blocks(4096, 1), 258);
        drop(contexts);
    }

    /// **A run read back names the seat's next draft only with its greedy picks**: a verify run picked greedily is drafted
    /// ahead by another seat's ask, at the position and anchor its picks leave; a run with no greedy picks (a decode row, a
    /// run read or drawn) takes back what an earlier verify named.
    ///
    /// **Mutation caught:** a run without picks that names a draft or leaves the earlier one standing, or picks not read.
    #[test]
    fn a_run_read_back_names_its_seats_next_draft_only_with_greedy_picks() {
        let mut contexts = DraftContexts::new(2, 4096, 1024).unwrap();
        let mut write = no_write();
        for seat in 0..2 {
            let runs = contexts.plan_append(&[(seat, 0, 23, 0)], &mut write);
            contexts.appended(&runs);
        }
        // seat 1 verified [7, 1, 2, 3] at 20, its picks keeping two proposals: it stands at 23 after the pick 9
        contexts.expect_run(1, 20, &[7, 1, 2, 3], Some(&[1, 2, 9, 4]));
        let plan = contexts.plan_draft(&[(0, 23, 5)], 3, &mut write);
        assert_eq!(plan.drafting, vec![(0, 23, 5), (1, 23, 9)]);
        contexts.expect_run(1, 20, &[7, 1, 2, 3], Some(&[1, 2, 9, 4]));
        contexts.expect_run(1, 23, &[9], None);
        let plan = contexts.plan_draft(&[(0, 23, 5)], 3, &mut write);
        assert_eq!(plan.drafting, vec![(0, 23, 5)]);
    }

    /// **A seat that goes [`DRAFTER_IDLE_PASSES`] decode steps without asking a draft is let go, and only it**: its prompt's
    /// passes and multi-row runs count nothing, an ask starts its count again, and a seat that asks keeps its context.
    ///
    /// **Mutation caught:** prompt rows counted (a long prompt lets its seat go before its first draft), an ask that does
    /// not reset the count, a let-go one pass early, or a seat that asked let go beside the idle one.
    #[test]
    fn a_seat_held_plain_past_the_idle_passes_is_let_go() {
        let mut contexts = DraftContexts::new(2, 4096, 1024).unwrap();
        let mut write = no_write();
        for seat in 0..2 {
            let runs = contexts.plan_append(&[(seat, 0, 23, 0)], &mut write);
            contexts.appended(&runs);
        }
        for _ in 0..2 * DRAFTER_IDLE_PASSES {
            assert!(contexts.note_pass(&[(0, 64)], true).is_empty());
            assert!(contexts.note_pass(&[(0, 4), (1, 4)], false).is_empty());
        }
        for pass in 1..DRAFTER_IDLE_PASSES {
            // seat 1 asks every other step
            if pass % 2 == 0 {
                let _ = contexts.plan_draft(&[(1, 23, 5)], 3, &mut write);
            }
            assert!(
                contexts.note_pass(&[(0, 1), (1, 1)], false).is_empty(),
                "{pass}"
            );
        }
        assert_eq!(contexts.note_pass(&[(0, 1), (1, 1)], false).len(), 1);
        assert_eq!(contexts.held(0), None, "the idle seat kept its context");
        assert_eq!(contexts.held(1), Some(23), "the asking seat was let go");
    }

    /// **A seat whose drafts gave way keeps its context** (ABI 92, [`DraftContexts::keep_fed`]) past the idle passes, chains
    /// though it has just asked, and goes by the idle rule again once the hold ends; its let-go and its release end the hold.
    /// **Mutations caught:** the idle count kept while it is held; the hold outliving the seat; a chain refused.
    #[test]
    fn a_seat_whose_drafts_gave_way_keeps_its_context() {
        let mut contexts = DraftContexts::new(2, 1024, 64).expect("contexts");
        contexts.start_at(0, 0);
        contexts.start_at(1, 0);
        contexts.keep_fed(1, true);
        for _ in 0..2 * DRAFTER_IDLE_PASSES {
            contexts.note_pass(&[(0, 1), (1, 1)], false);
        }
        assert_eq!((contexts.held(0), contexts.held(1)), (None, Some(0)));
        contexts.note_steps(&[1], false);
        assert_eq!(contexts.chain_refusal(1, 0, 0), None);
        contexts.keep_fed(1, false);
        for _ in 0..DRAFTER_IDLE_PASSES {
            assert!(contexts.held(1).is_some());
            contexts.note_pass(&[(1, 1)], false);
        }
        assert_eq!(contexts.held(1), None);
        for lets_go in [false, true] {
            contexts.start_at(1, 0);
            contexts.keep_fed(1, true);
            if lets_go {
                contexts.let_go_for_good(1);
            } else {
                contexts.release(1);
            }
            assert!(!contexts.is_kept_fed(1), "{lets_go}");
        }
    }

    /// **A seat the host's gate let go goes at once** (ABI 86, [`DraftContexts::let_go_for_good`]): its context goes, it
    /// feeds nothing and holds no chained step back though it asked a draft a step ago, the other seat keeps its context,
    /// a seat a copy in flight pins feeds nothing at once and goes at the next pass that carries it once unpinned, and a
    /// run from position zero (its next request) starts a context again.
    ///
    /// **Mutation caught:** a let-go that only marks the note (the context kept, the chain still held back), one that lets
    /// a pinned seat's context go under its copy, or a note left feeding.
    #[test]
    fn a_seat_the_host_let_go_goes_at_once() {
        let mut contexts = DraftContexts::new(3, 4096, 1024).unwrap();
        let mut write = no_write();
        for seat in 0..3 {
            let runs = contexts.plan_append(&[(seat, 0, 23, 0)], &mut write);
            contexts.appended(&runs);
        }
        let _ = contexts.plan_draft(&[(1, 23, 5)], 3, &mut write);
        contexts.note_pass(&[(0, 1), (1, 1), (2, 1)], false);
        assert!(contexts.feeds(1));
        assert!(contexts.let_go_for_good(1));
        assert_eq!(contexts.held(1), None, "the seat let go kept its context");
        assert!(!contexts.feeds(1));
        assert_eq!(contexts.chain_refusal(1, 24, 0), None);
        assert_eq!(contexts.held(0), Some(23), "another seat was let go");
        assert!(contexts.feeds(0));
        // a pinned seat keeps its context under its copy, feeds nothing, and goes at the next pass once unpinned
        contexts.pin_seat(2, true);
        assert!(!contexts.let_go_for_good(2));
        assert_eq!(contexts.held(2), Some(23));
        assert!(!contexts.feeds(2));
        contexts.pin_seat(2, false);
        assert_eq!(contexts.note_pass(&[(0, 1), (2, 1)], false), vec![2]);
        assert_eq!(contexts.held(2), None);
        assert_eq!(contexts.held(0), Some(23));
        // its next request starts a context from position zero
        let runs = contexts.plan_append(&[(1, 0, 17, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(1), Some(17));
        assert!(contexts.feeds(1));
    }

    /// **A lone seat let go after asking nothing at a long length keeps that length: a prompt past it builds no context
    /// but one in [`LONG_PROBE_REQUESTS`], and a seat that still asked drafts when released past it lifts it.**
    ///
    /// **Mutation caught:** a verdict set by a seat let go beside others, or below [`LONG_VERDICT_LEAST`]; a prompt past
    /// the verdict that builds its context anyway, or never as a probe; a paying seat that does not lift it.
    #[test]
    fn a_lone_request_held_plain_at_a_long_length_keeps_its_verdict() {
        let mut write = no_write();
        let mut contexts = DraftContexts::new(2, 126_976, 1024).unwrap();
        contexts.size_by_need().unwrap();
        contexts.back_in_extents(CONTEXT_EXTENT_BLOCKS).unwrap();
        contexts.grow_to(contexts.pool_extents()).unwrap();
        let mut open = |contexts: &mut DraftContexts, seat: usize, rows: usize| {
            contexts.set_prompt_ends(&[(seat, rows)]);
            let runs = contexts.plan_append(&[(seat, 0, rows, 0)], &mut write);
            contexts.appended(&runs);
            contexts.set_prompt_ends(&[]);
            !runs.is_empty()
        };
        // a seat held plain beside another sets nothing; alone at 40,000 positions it sets the verdict there
        assert!(open(&mut contexts, 0, 40_000));
        assert!(open(&mut contexts, 1, 40_000));
        for _ in 0..DRAFTER_IDLE_PASSES {
            contexts.note_pass(&[(0, 1), (1, 1)], false);
        }
        assert_eq!(contexts.verdict().lost_from, None);
        assert!(open(&mut contexts, 0, 40_000));
        for _ in 0..DRAFTER_IDLE_PASSES {
            contexts.note_pass(&[(0, 1)], false);
        }
        assert_eq!(contexts.held(0), None);
        assert_eq!(contexts.verdict().lost_from, Some(35_000));
        // a shorter prompt builds its context; one past the verdict only once in `LONG_PROBE_REQUESTS`
        assert!(open(&mut contexts, 0, 34_992));
        let opened: Vec<bool> = (0..LONG_PROBE_REQUESTS)
            .map(|_| open(&mut contexts, 1, 50_000))
            .collect();
        assert_eq!(opened.iter().filter(|opened| **opened).count(), 1);
        assert!(opened[LONG_PROBE_REQUESTS as usize - 1]);
        // the probe's seat asks drafts and is released past the verdict: drafting paid there
        contexts.plan_draft(&[(1, 50_000, 7)], 15, &mut no_write());
        contexts.note_steps(&[1], false);
        contexts.release(1);
        assert_eq!(contexts.verdict().lost_from, Some(50_001));
        assert!(open(&mut contexts, 1, 50_000));
        // a lone seat let go below `LONG_VERDICT_LEAST` sets nothing
        let mut short = LongVerdict::default();
        short.lost_at(LONG_VERDICT_LEAST - 1);
        assert_eq!(short.lost_from, None);
    }

    /// **A pool sized by need addresses every seat's whole served window, at most [`DRAFT_POOL_MOST_BLOCKS`]**, so a seat
    /// maps past [`GEMMA4_DRAFT_POSITIONS`]; the fixed pool refuses it.
    ///
    /// **Mutation caught:** the fixed pool kept, the reach not capped, or a resize that leaves a held block behind.
    #[test]
    fn a_pool_sized_by_need_reaches_every_seats_window() {
        let mut write = no_write();
        let mut fixed = DraftContexts::new(2, 126_976, 1024).unwrap();
        assert_eq!(fixed.pool_blocks(), GEMMA4_DRAFT_POSITIONS / DRAFT_BLOCK);
        assert!(fixed.row(0, 100_000, &mut write).is_err());
        let mut contexts = DraftContexts::new(2, 126_976, 1024).unwrap();
        contexts.size_by_need().unwrap();
        assert_eq!(contexts.pool_blocks(), 2 * (126_976 + 32) / DRAFT_BLOCK);
        assert_eq!(
            contexts.arena_bytes(1024),
            (contexts.pool_blocks() + 1) * 16 * 1024 * 2
        );
        contexts.back_in_extents(CONTEXT_EXTENT_BLOCKS).unwrap();
        let wanted = contexts.blocks_for([(0, 100_016, true)]);
        contexts.grow_to(contexts.extents_for(wanted)).unwrap();
        let runs = contexts.plan_append(&[(0, 0, 100_000, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(0), Some(100_000));
        assert!(
            contexts.size_by_need().is_err(),
            "resized under a held block"
        );
        let wide = DraftContexts::new(128, 126_976, 1024).map(|mut contexts| {
            contexts.size_by_need().unwrap();
            contexts.pool_blocks()
        });
        assert_eq!(wide.unwrap(), DRAFT_POOL_MOST_BLOCKS);
    }

    /// **The sliding layers' rings**: each ring's row names its own blocks modulo [`RING_BLOCKS`] after the table's rows; a
    /// seat takes the lowest backed free ring with its context and gives it back with it; no ring is taken past the backed
    /// extents; a run longer than [`RING_APPEND_ROWS`] writes only its last rows to the ring; a seat whose ring was taken past
    /// zero drafts only once it has written a radius; the promised and spare ring extents count rings, not positions.
    ///
    /// **Mutation caught:** a ring row that does not wrap, a ring taken unbacked or not given back, a skip that keeps a run
    /// longer than a ring, a seat drafting from a partial window, or ring extents counted from positions.
    #[test]
    fn the_sliding_layers_keep_their_windows_in_rings() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        let table = contexts.table.to_le_bytes().len();
        let entries = contexts.table.row_entries();
        assert_eq!(contexts.table_bytes().len(), table + RINGS * entries * 4);
        let entry = |contexts: &DraftContexts, ring: usize, block: usize| {
            let bytes = contexts.table_bytes();
            let at = table + (ring * entries + block) * 4;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
        };
        // no ring has reached a block: every entry names none
        assert_eq!(entry(&contexts, 0, 0), 0);
        assert_eq!(entry(&contexts, 2, RING_BLOCKS + 5), 0);
        // no ring backed: the context is forgotten
        assert!(
            contexts
                .plan_append(&[(0, 0, 40, 0)], &mut write)
                .is_empty()
        );
        assert_eq!(contexts.held(0), None);
        // 40 positions reach three blocks, 3000 a whole ring (once a seat): three extents of 64 blocks
        assert_eq!(
            contexts.ring_blocks_for([(0, 0, 40), (1, 0, 3000), (1, 0, 3000)]),
            3 + RING_BLOCKS
        );
        assert_eq!(contexts.ring_extents_for(3 + RING_BLOCKS), [0, 1, 2]);
        back_rings(&mut contexts, 3);
        let runs = contexts.plan_append(&[(0, 0, 40, 0), (1, 0, 3000, 40)], &mut write);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].window.map(WindowRow::at), Some(table));
        assert_eq!(runs[0].window_skip, 0);
        assert_eq!(runs[1].window.map(WindowRow::at), Some(table + entries * 4));
        assert_eq!(runs[1].window_skip, 3000 - RING_APPEND_ROWS);
        contexts.appended(&runs);
        // ring 0 holds the pool's blocks 0 to 2, ring 1 the next 136, block `b` in its slot `b mod RING_BLOCKS`
        assert_eq!(entry(&contexts, 0, 2), 2);
        assert_eq!(entry(&contexts, 0, 3), 0);
        assert_eq!(entry(&contexts, 1, 0), 3);
        assert_eq!(entry(&contexts, 1, RING_BLOCKS), 3);
        assert_eq!(entry(&contexts, 1, 187), 3 + 187 % RING_BLOCKS);
        // the 53 blocks left free hold no third whole ring
        assert!(
            contexts
                .plan_append(&[(2, 0, 3000, 0)], &mut write)
                .is_empty()
        );
        assert_eq!(contexts.held(2), None);
        // a draft reaches two blocks past the context: the lowest free blocks
        assert!(contexts.can_draft(0, 40, &mut write));
        assert_eq!(entry(&contexts, 0, 3), 3 + RING_BLOCKS);
        assert_eq!(entry(&contexts, 0, 4), 4 + RING_BLOCKS);
        // a seat started past zero drafts only a radius on
        contexts.release(0);
        assert_eq!(contexts.window_row(0), None);
        contexts.start_at(3, 5000);
        let runs = contexts.plan_append(&[(3, 5000, 100, 0)], &mut write);
        assert_eq!(runs[0].window.map(WindowRow::at), Some(table));
        contexts.appended(&runs);
        assert!(!contexts.window_ready(3, 5100));
        assert!(!contexts.can_draft(3, 5100, &mut write));
        assert!(contexts.window_ready(3, 5000 + DRAFT_RADIUS));
        // the ring extents: each promised seat's reach and the draft's two blocks, at most a ring, beside what the other
        // seats' rings hold (ring 1's 136 blocks, seat 3's seven); never below where the seats' rings reach
        assert_eq!(contexts.ring_promised_extents([10, 0, 7]), 3);
        assert_eq!(contexts.ring_promised_extents([100_000; 4]), 9);
        assert_eq!(contexts.ring_promised_extents([0, 0]), 3);
        back_rings(&mut contexts, 5);
        assert_eq!(contexts.ring_spare_extents(0), [4, 3]);
        contexts.release(1);
        assert_eq!(contexts.ring_spare_extents(0), [4, 3]);
        // seat 3's ring holds the pool's block 142: three extents
        assert!(contexts.ring_given_back(&[4, 3, 2]).is_err());
        assert!(contexts.ring_given_back(&[4, 3]).is_ok());
        assert_eq!(contexts.ring_backed_extents(), 3);
    }

    /// **A short context's ring costs only the blocks it reaches** (2026-12-10): a promise backs a seat's ring through its
    /// positions and the draft's two blocks, a whole ring only past the window, so a warm-up's one short request backs one
    /// extent where every promise backed a draft pass's eight whole rings (17 extents, 289 MB a rank at the 31B's widths).
    #[test]
    fn a_short_contexts_ring_costs_only_the_blocks_it_reaches() {
        let mut contexts = DraftContexts::new(32, 1 << 20, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        assert_eq!(contexts.ring_promised_extents([40]), 1);
        assert_eq!(contexts.ring_promised_extents([1000]), 2);
        assert_eq!(contexts.ring_promised_extents([123_904]), 3);
        // 32 short requests: 32 times nine blocks
        assert_eq!(contexts.ring_promised_extents([100; 32]), 5);
        back_rings(&mut contexts, 1);
        let runs = contexts.plan_append(&[(0, 0, 40, 0)], &mut write);
        contexts.appended(&runs);
        assert!(contexts.can_draft(0, 40, &mut write));
        assert!(contexts.window_row(0).is_some());
        assert_eq!(contexts.ring_blocks_for([(1, 0, 40)]), 3);
        assert_eq!(contexts.ring_blocks_for_drafts(), 0);
        assert!(contexts.ring_extents_for(3).is_empty());
        assert!(contexts.ring_spare_extents(0).is_empty());
        // a backend's floor: a first promise backs a burst's whole rings; without one, what the rings hold
        contexts.ring_promise_floor(DRAFT_REQUESTS);
        assert_eq!(
            contexts.ring_promised_extents([40]),
            (DRAFT_REQUESTS * RING_BLOCKS).div_ceil(CONTEXT_EXTENT_BLOCKS)
        );
        assert_eq!(contexts.ring_promised_extents([0, 0]), 1);
        assert_eq!(contexts.ring_promised_extents([100; 32]), 17);
    }

    /// Meta's Muse Glimmer 30B DFlash 2 drafter as its file names it: five layers of one radius and no windows, 32 heads
    /// over eight, a block of sixteen, the convolutions and a selector.
    fn muse_glimmer_shape() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 6656,
            hidden_dim: 19_968,
            block_size: 16,
            mask_token: 201_818,
            target_layers: vec![1, 13, 25, 37, 49],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 5.0e5,
            epsilon: 1e-5,
            conv_group: 16,
            radius: 2047,
            vocabulary: 202_048,
            selector: Some(tenta_execution_artifact::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: Vec::new(),
        }
    }

    /// **A seat's ring is priced as the packed rings' pool charges it** (the review of 4c2748e3a, its H4): Muse Glimmer's
    /// drafter, cut as five non-causal sliding layers ([`layered_shape`]), asks 62,914,560 bytes a drafting seat (three
    /// 2 MiB extents of its ten arenas), where the shape before the cut was priced as a hybrid ring (83,886,080); the
    /// contexts' own count agrees: one seat's whole ring spans three extents, and each further seat at most three more,
    /// so no promise of up to eight seats charges more than its seats' asks. A drafter with a full layer (Gemma 4's) and
    /// a shape before the cut answer none; Gemma 4's own windows and a shape of no radius are their own.
    ///
    /// **Mutation caught:** the shape priced before its cut, a ring's extents rounded down, the keys or the values left
    /// out, a seat whose ring spans more extents than its ask.
    #[test]
    fn a_layered_seats_ring_is_priced_as_the_packed_pool_charges_it() {
        let muse = muse_glimmer_shape();
        let (layered, non_causal) = layered_shape(&muse);
        assert!(non_causal && layered.every_layer_slides() && shared_drafter_shape(&layered));
        assert_eq!(layered.windows, vec![Some(DRAFT_RADIUS); 5]);
        assert_eq!(
            DFlashShape {
                windows: Vec::new(),
                ..layered.clone()
            },
            muse
        );
        let gemma = gemma4_shape();
        assert_eq!(layered_shape(&gemma), (gemma.clone(), false));
        let unbounded = DFlashShape {
            radius: 0,
            ..muse.clone()
        };
        assert_eq!(layered_shape(&unbounded), (unbounded.clone(), false));
        let asked = packed_ring_seat_record_bytes(&layered, CONTEXT_EXTENT_BLOCKS);
        assert_eq!(asked, Some(62_914_560));
        assert_eq!(
            packed_ring_seat_record_bytes(&muse, CONTEXT_EXTENT_BLOCKS),
            None
        );
        assert_eq!(
            packed_ring_seat_record_bytes(&gemma, CONTEXT_EXTENT_BLOCKS),
            None
        );
        let kv = layered.kv_width();
        let charge = (layered.layers * 2 * extent_bytes(kv, CONTEXT_EXTENT_BLOCKS)) as u64;
        let mut contexts = DraftContexts::new(8, 131_072, kv).unwrap();
        contexts.ring_windows(ring_count(&layered, 8));
        let mut before = 0;
        for seats in 1..=8 {
            let extents = contexts.ring_promised_extents(vec![4096; seats]);
            if seats == 1 {
                assert_eq!(Some(extents as u64 * charge), asked);
            }
            assert!(
                Some((extents - before) as u64 * charge) <= asked,
                "{seats} seats"
            );
            before = extents;
        }
    }

    /// **A growing ring keeps its entries** (2026-12-10): a ring that takes blocks as its context's reach grows, beside
    /// another ring taking blocks between its growths, never names another block for an entry it wrote, and the entries
    /// it sends the device are the ones the table's bytes hold.
    #[test]
    fn a_growing_ring_keeps_its_entries() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        contexts.ring_windows(RINGS);
        let mut device = contexts.table_bytes();
        let mut written: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut write = |at: usize, bytes: &[u8]| -> io::Result<()> {
            written.push((at, bytes.to_vec()));
            Ok(())
        };
        let pool = contexts.ring_pool_extents();
        back_rings(&mut contexts, pool);
        let table = contexts.table.to_le_bytes().len();
        let entries = contexts.table.row_entries();
        let ring_row = |bytes: &[u8], ring: usize| -> Vec<u32> {
            bytes[table + ring * entries * 4..table + (ring + 1) * entries * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|entry| u32::from_le_bytes(*entry))
                .collect()
        };
        let mut seen: Vec<u32> = Vec::new();
        for (step, (first, rows)) in [(0, 40), (40, 200), (240, 1), (241, 1800), (2041, 600)]
            .into_iter()
            .enumerate()
        {
            let runs = contexts.plan_append(&[(0, first, rows, 0)], &mut write);
            assert_eq!(runs.len(), 1);
            contexts.appended(&runs);
            // another seat's ring takes blocks between the first ring's growths
            let runs = contexts.plan_append(&[(1, step * 16, 16, 0)], &mut write);
            contexts.appended(&runs);
            let now = ring_row(&contexts.table_bytes(), 0);
            for (block, entry) in seen.iter().enumerate() {
                assert_eq!(now[block], *entry, "entry {block} moved at step {step}");
            }
            let reach = (first + rows).div_ceil(DRAFT_BLOCK);
            for block in 0..reach {
                assert_eq!(now[block], now[block % RING_BLOCKS]);
            }
            seen = now[..reach].to_vec();
        }
        for (at, bytes) in &written {
            device[*at..*at + bytes.len()].copy_from_slice(bytes);
        }
        let table_bytes = contexts.table_bytes();
        assert_eq!(ring_row(&device, 0), ring_row(&table_bytes, 0));
        assert_eq!(ring_row(&device, 1), ring_row(&table_bytes, 1));
    }

    /// **A rewind deeper than the ring's spare blocks drops the ring's window** (the review of d578e0aa9, its Medium 4): a
    /// seat written from zero to 4,096 drafts there; a verify's rewind of one block stays within the ring's eight spare
    /// blocks and drafts at once, but a rewind of 512 positions finds the window behind it written over, so the seat
    /// drafts only once it has written a radius from the rewind again.
    ///
    /// **Mutation caught:** readiness read from the ring's first write alone (the seat drafts over stale keys after the
    /// deep rewind), or every rewind dropping the window (the one-block rewind cannot draft).
    #[test]
    fn a_rewind_past_the_rings_spare_blocks_drops_its_window() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        back_rings(&mut contexts, 5);
        let runs = contexts.plan_append(&[(0, 0, 4096, 0)], &mut write);
        contexts.appended(&runs);
        assert!(contexts.can_draft(0, 4096, &mut write));
        let runs = contexts.plan_append(&[(0, 4096 - DRAFT_BLOCK, 1, 0)], &mut write);
        contexts.appended(&runs);
        assert!(contexts.window_ready(0, 4096 - DRAFT_BLOCK + 1));
        let runs = contexts.plan_append(&[(0, 3584, 1, 0)], &mut write);
        assert_eq!(runs.len(), 1);
        contexts.appended(&runs);
        assert!(!contexts.window_ready(0, 3585));
        assert!(!contexts.can_draft(0, 3585, &mut write));
        let runs = contexts.plan_append(&[(0, 3585, DRAFT_RADIUS, 0)], &mut write);
        contexts.appended(&runs);
        assert!(contexts.window_ready(0, 3585 + DRAFT_RADIUS));
    }

    /// **A published prefix keeps the window behind its end in a ring of its own, and a seat that attaches it there drafts
    /// from its first row** (2026-12-09): the publication asks a copy of the seat's ring into a free ring, two seats attach
    /// one handle each into a ring of its own, a seat that attaches short of the end or a prefix the seat had written far
    /// past keeps no window, a seat that finds no ring free takes the oldest prefix's, and extents given back take the
    /// prefix rings past them.
    ///
    /// **Mutation caught:** a window kept where the ring wrote over it, an attach short of the end answered a copy, a
    /// seat's ring taken for a prefix, a window taken from the lowest free blocks (it stays below the seats' growth and
    /// survives the shrink), a prefix's ring counted as a seat's for the spare extents, a dropped handle that
    /// keeps its ring, or an attach past the kept verdict that holds a context.
    #[test]
    fn a_published_prefix_keeps_its_window_for_the_seats_that_attach_it() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        let whole = |from: usize, to: usize| -> RingCopy {
            RingCopy {
                blocks: (0..RING_BLOCKS)
                    .map(|slot| (from + slot, to + slot))
                    .collect(),
            }
        };
        // three whole rings' blocks, and 40 past them
        let extents = contexts.ring_extents_for(3 * RING_BLOCKS).len();
        assert_eq!(extents, 7);
        back_rings(&mut contexts, extents);
        let runs = contexts.plan_append(&[(0, 0, 4096, 0)], &mut write);
        contexts.appended(&runs);
        // the seat's ring (blocks 0 to 135) into the prefix's, the top 136 of the 448 backed
        let top = 7 * CONTEXT_EXTENT_BLOCKS - RING_BLOCKS;
        assert_eq!(contexts.publish(0, 7, 4096), Some(whole(0, top)));
        assert!(contexts.keeps_window(7));
        assert_eq!(contexts.window_blocks(7), RING_BLOCKS);
        // a prefix the seat wrote far past: its full layers, no window
        assert_eq!(contexts.publish(0, 8, 2048), None);
        assert!(!contexts.keeps_window(8));
        contexts.release(0);
        // two seats attach the handle at its end, each into a ring of its own, and draft at once
        assert_eq!(contexts.attach(2, 7, 4096, &mut write), Some(whole(top, 0)));
        assert_eq!(
            contexts.attach(3, 7, 4096, &mut write),
            Some(whole(top, RING_BLOCKS))
        );
        assert!(contexts.window_ready(2, 4096) && contexts.can_draft(3, 4096, &mut write));
        // short of the end: no copy, a radius to write
        assert_eq!(contexts.attach(1, 7, 2048, &mut write), None);
        assert!(!contexts.window_ready(1, 2048));
        // a seat whose ring finds too few blocks free takes the prefix's window's
        let runs = contexts.plan_append(&[(1, 2048, 1024, 0)], &mut write);
        assert_eq!(runs.len(), 1);
        assert!(!contexts.keeps_window(7));
        // a publication short of free blocks keeps no window
        assert_eq!(contexts.publish(2, 9, 4096), None);
        contexts.release(3);
        // seat 1's ring took the blocks 272 to 335, the lowest free once the window went; the new window takes the
        // highest free, past the seats' blocks
        assert!(contexts.publish(2, 10, 4096).is_some());
        assert!(contexts.keeps_window(10));
        // the seats' rings reach 336 blocks (six extents), the prefix's window past them goes with the rest
        assert_eq!(contexts.ring_spare_extents(0), [6]);
        contexts.ring_given_back(&[6]).unwrap();
        assert!(!contexts.keeps_window(10));
        // a dropped handle gives its ring back
        back_rings(&mut contexts, extents);
        contexts.release(1);
        assert_eq!(contexts.publish(2, 11, 4096), Some(whole(0, top)));
        contexts.drop_prefix(11);
        assert_eq!(contexts.ring_blocks_for([(1, 0, 16)]), 1);
        let runs = contexts.plan_append(&[(1, 0, 16, 0)], &mut write);
        assert_eq!(
            runs[0].window.map(WindowRow::at),
            contexts.window_row(1).map(WindowRow::at)
        );
        assert!(!contexts.keeps_window(11));
        // an attach past where a lone request stopped drafting holds no context, but one in `LONG_PROBE_REQUESTS`
        contexts.verdict.lost_from = Some(4096);
        assert_eq!(contexts.attach(3, 10, 4096, &mut write), None);
        assert_eq!(contexts.held(3), None);
        for _ in 1..LONG_PROBE_REQUESTS - 1 {
            contexts.attach(3, 10, 4096, &mut write);
        }
        contexts.attach(3, 10, 4096, &mut write);
        assert_eq!(contexts.held(3), Some(4096));
    }

    /// **What a copy in flight reads is pinned** (the review of `cf7e23048`, its M3): a prefix pinned keeps its window and
    /// blocks against every pressure (its extent is no spare one, a forgetting or a drop asked meanwhile waits for the last
    /// pin), and a seat pinned is not let go idle.
    ///
    /// **Mutation caught:** a pinned prefix's ring counted spare, a window forgotten or a handle dropped under its pin, a
    /// deferred drop never done once the pin goes, or a pinned seat let go.
    #[test]
    fn a_copy_in_flight_pins_what_it_reads() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        let extents = contexts.ring_extents_for(3 * RING_BLOCKS).len();
        back_rings(&mut contexts, extents);
        let runs = contexts.plan_append(&[(0, 0, 4096, 0)], &mut write);
        contexts.appended(&runs);
        assert!(contexts.publish(0, 7, 4096).is_some());
        contexts.release(0);
        let spare = contexts.ring_spare_extents(0);
        assert!(!spare.is_empty());
        // pinned twice (two exports in flight): no spare extent holds its window, nothing takes it
        contexts.pin_prefix(7, true);
        contexts.pin_prefix(7, true);
        assert!(contexts.ring_spare_extents(0).len() < spare.len());
        assert!(contexts.ring_given_back(&spare).is_err());
        contexts.forget_window(7);
        contexts.drop_prefix(7);
        assert!(contexts.keeps_window(7) && contexts.image_of(7).is_some());
        contexts.pin_prefix(7, false);
        assert!(contexts.keeps_window(7));
        // the last pin off: the drop asked meanwhile is done
        contexts.pin_prefix(7, false);
        assert!(!contexts.keeps_window(7) && contexts.image_of(7).is_none());
        // a seat pinned past the idle passes is not let go; unpinned, it is at the next pass
        let runs = contexts.plan_append(&[(1, 0, 23, 0)], &mut write);
        contexts.appended(&runs);
        contexts.pin_seat(1, true);
        for _ in 0..2 * DRAFTER_IDLE_PASSES {
            assert!(contexts.note_pass(&[(1, 1)], false).is_empty());
        }
        assert_eq!(contexts.held(1), Some(23));
        contexts.pin_seat(1, false);
        assert_eq!(contexts.note_pass(&[(1, 1)], false), [1]);
        assert_eq!(contexts.held(1), None);
    }

    /// **A handle's image names its blocks and window, and an import adopts them so its seat drafts at once** (ADR-0054
    /// amendment of 2026-12-11): a 4,096-position prefix published with its window answers its 256 table blocks and the
    /// 128 ring blocks of the window behind its end; one that keeps no window answers nothing. Once the handle is dropped (a
    /// reclaim), an empty seat adopts an image of the same positions: its context stands at the end and drafts there at
    /// once, and a publication of it names the same blocks the adoption answered. An adoption past where a lone request
    /// stopped drafting holds no context.
    ///
    /// **Mutation caught:** a window from the table's blocks rather than the ring's, a window head that is not the draft's
    /// reach (a window of 136 or 256 blocks), an adoption that leaves the context unheld or its ring written from past zero
    /// (no draft at the end), or an adoption that answers blocks other than the seat's.
    #[test]
    fn an_images_drafter_part_is_named_and_adopted_whole() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        back_rings_for(&mut contexts, 3 * RING_BLOCKS);
        let runs = contexts.plan_append(&[(0, 0, 4096, 0)], &mut write);
        contexts.appended(&runs);
        let top = 7 * CONTEXT_EXTENT_BLOCKS - RING_BLOCKS;
        assert!(contexts.publish(0, 7, 4096).is_some());
        let image = contexts.image_of(7).expect("a handle with its window");
        assert_eq!(image.positions, 4096);
        assert_eq!(image.blocks.len(), 256);
        assert_eq!(image_window_head(4096), 128);
        let window: Vec<u32> = (128..256)
            .map(|block| (top + block % RING_BLOCKS) as u32)
            .collect();
        assert_eq!(image.window, window);
        assert_eq!(
            drafter_image_bytes(4096, (1, 4), 1024),
            2 * 16 * 1024 * 2 * (256 + 128 * 4)
        );
        // a prefix the seat wrote far past keeps no window: its image carries the target alone
        assert_eq!(contexts.publish(0, 8, 2048), None);
        assert_eq!(contexts.image_of(8), None);
        contexts.drop_prefix(7);
        contexts.drop_prefix(8);
        contexts.release(0);
        let adopted = contexts
            .adopt_image(1, 4096, &mut write)
            .expect("an empty pool holds the image");
        assert_eq!((adopted.blocks.len(), adopted.window.len()), (256, 128));
        assert_eq!(contexts.held(1), Some(4096));
        assert!(contexts.window_ready(1, 4096));
        assert!(contexts.can_draft(1, 4096, &mut write));
        assert!(contexts.publish(1, 12, 4096).is_some());
        assert_eq!(
            contexts.image_of(12).map(|image| image.blocks),
            Some(adopted.blocks)
        );
        // past the kept verdict: nothing held
        contexts.verdict.lost_from = Some(4096);
        assert_eq!(contexts.adopt_image(2, 4096, &mut write), None);
        assert_eq!(contexts.held(2), None);
    }

    /// **A context started empty behind other text drafts from its first rows on, where the pass reads from its base**
    /// (2026-12-25): the whole window is still not there (nothing publishes it), the pass is told where the ring begins, and
    /// a device whose pass knows no first position keeps waiting for a radius. A seat that begins at position zero, and one
    /// a radius past its ring's first row, are read as they always were.
    ///
    /// **Mutation caught:** the radius asked of a device that reads from the base (the silence), a draft over no row at all,
    /// the ring's own first row not told (a ring taken behind a context from zero), a base inside a block told to a program
    /// that walks whole blocks (it reads the rows before it, another seat's), or a started context published.
    #[test]
    fn a_context_started_behind_other_text_drafts_over_its_own_rows() {
        let world = |step: usize| {
            let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
            contexts.ring_windows(RINGS);
            if step > 0 {
                contexts.reads_from_base(step);
            }
            back_rings_for(&mut contexts, 3 * RING_BLOCKS);
            contexts
        };
        let mut write = no_write();
        for step in [0, 1, DRAFT_BLOCK] {
            let from_base = step > 0;
            let mut contexts = world(step);
            contexts.start_at(1, 3248);
            assert!(!contexts.can_draft(1, 3248, &mut write), "it holds no row");
            assert_eq!(contexts.held(1), Some(3248));
            let runs = contexts.plan_append(&[(1, 3248, 19, 0)], &mut write);
            contexts.appended(&runs);
            assert_eq!(
                (contexts.table_base(1), contexts.window_base(1)),
                (3248, 3248)
            );
            assert!(!contexts.window_ready(1, 3267));
            assert_eq!(contexts.window_opens(1, 3267), from_base);
            assert_eq!(contexts.can_draft_ahead(1, 3267, &mut write), from_base);
            assert_eq!(contexts.can_draft(1, 3267, &mut write), from_base);
            assert_eq!(
                contexts
                    .plan_draft(&[(1, 3267, 7)], 15, &mut write)
                    .drafting,
                if from_base {
                    vec![(1, 3267, 7)]
                } else {
                    vec![]
                }
            );
            assert!(contexts.publish(1, 9, 3264).is_none() && contexts.seat_image(1).is_none());
            // a radius on, every device drafts
            let runs = contexts.plan_append(&[(1, 3267, DRAFT_RADIUS, 0)], &mut write);
            contexts.appended(&runs);
            assert!(contexts.can_draft(1, 3267 + DRAFT_RADIUS, &mut write));
            // a context from zero reads from zero, and no position holds a window without a ring
            let runs = contexts.plan_append(&[(0, 0, 40, 0)], &mut write);
            contexts.appended(&runs);
            assert_eq!(contexts.window_base(0), 0);
            assert!(contexts.can_draft(0, 40, &mut write));
            assert!(!contexts.window_opens(2, 40));
            // a ring written again from a later row of a context from zero: only the sliding layers begin there
            if let Some(rings) = contexts.rings.as_mut() {
                put(&mut rings.from, 0, 32);
            }
            assert_eq!((contexts.table_base(0), contexts.window_base(0)), (0, 32));
            assert_eq!(contexts.can_draft(0, 40, &mut write), from_base);
            // a start inside a block: a pass that walks whole blocks leaves the rows before the next one out, and drafts
            // once a row lies past it
            contexts.release(1);
            contexts.start_at(1, 3207);
            let base = if step == DRAFT_BLOCK { 3216 } else { 3207 };
            for (first, rows) in [(3207, 3), (3210, 6), (3216, 1)] {
                let runs = contexts.plan_append(&[(1, first, rows, 0)], &mut write);
                contexts.appended(&runs);
                let end = first + rows;
                assert_eq!(
                    (contexts.table_base(1), contexts.window_base(1)),
                    (base, base)
                );
                assert_eq!(
                    contexts.can_draft(1, end, &mut write),
                    from_base && end > base
                );
            }
        }
    }

    /// **A seat's own image names its context at any position, and the seat that takes it drafts at once** (a seat image or
    /// a park carrying the drafter's part): a seat standing at 4,101 positions, past a block's start, names the 257 table
    /// blocks its positions reach and the 129 ring blocks from the draft's reach behind its end to its last block, and its
    /// bytes count the last block whole. Let go, its image is adopted by another empty seat, which holds the context at
    /// 4,101, drafts there at once and names the blocks it was given. A seat holding nothing, one started past zero and one
    /// whose ring holds less than the window name no part.
    ///
    /// **Mutation caught:** the last block of an unaligned seat left out (a window short of the rows a draft reads), the
    /// window counted from the end rounded up (a block too few), an adoption refused off a block's start, or a seat started
    /// past zero named (an image of rows it never wrote).
    #[test]
    fn a_seats_own_image_is_named_at_any_position_and_adopted_whole() {
        let mut contexts = DraftContexts::new(4, 40_960, 1024).unwrap();
        let mut write = no_write();
        contexts.ring_windows(RINGS);
        back_rings_for(&mut contexts, 3 * RING_BLOCKS);
        assert_eq!(contexts.seat_image(0), None);
        let runs = contexts.plan_append(&[(0, 0, 4101, 0)], &mut write);
        contexts.appended(&runs);
        let image = contexts.seat_image(0).expect("a seat holding its window");
        assert_eq!(image.positions, 4101);
        assert_eq!((image.blocks.len(), image.window.len()), (257, 129));
        assert_eq!(image_window_head(4101), 128);
        assert_eq!(
            drafter_image_bytes(4101, (1, 4), 1024),
            2 * 16 * 1024 * 2 * (257 + 129 * 4)
        );
        // a seat started past zero holds no context from zero
        contexts.start_at(2, 300);
        let runs = contexts.plan_append(&[(2, 300, 40, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.seat_image(2), None);
        // a seat whose ring was taken past zero holds less than a window until it has written a radius
        contexts.release(2);
        let runs = contexts.plan_append(&[(2, 0, 64, 0)], &mut write);
        contexts.appended(&runs);
        if let Some(rings) = contexts.rings.as_mut() {
            put(&mut rings.from, 2, 32);
        }
        assert_eq!(contexts.seat_image(2), None);
        contexts.release(2);
        contexts.release(0);
        let adopted = contexts
            .adopt_image(1, 4101, &mut write)
            .expect("an empty pool holds the image");
        assert_eq!((adopted.blocks.len(), adopted.window.len()), (257, 129));
        assert_eq!(contexts.held(1), Some(4101));
        assert!(contexts.window_ready(1, 4101));
        assert!(contexts.can_draft(1, 4101, &mut write));
        assert_eq!(contexts.seat_image(1), Some(adopted));
    }

    /// **A pool's arena spans its blocks and the block past them, never the reach of the largest pool**: 64 blocks (one
    /// seat of 992 positions) take a second extent for the block past them, 1,032 blocks (four seats of 4,096) hold it in
    /// their last extent, and the largest pool's 4,096 blocks take 65 extents.
    ///
    /// **Mutation caught:** the block past the pool left out, or the arena's reservation (4,097 blocks) counted.
    #[test]
    fn a_pools_arena_spans_its_blocks_and_the_block_past_them() {
        let extents = |seats, window| {
            let mut contexts = DraftContexts::new(seats, window, 1024).unwrap();
            contexts.back_in_extents(64).unwrap();
            (contexts.pool_extents(), contexts.arena_extents(64))
        };
        assert_eq!(extents(1, 992), (1, 2));
        assert_eq!(extents(4, 4096), (17, 17));
        assert_eq!(extents(8, 65_536), (64, 65));
    }

    /// **A seat left out of drafting asks its promise nothing, opens no context from position zero or a prefix, and its
    /// next request's promise takes it in again** (a drafter's context never costs a request its promise, 2026-12-11).
    ///
    /// **Mutation caught:** a left-out seat's promise still counted (in the table's extents or the rings'), a pass from zero
    /// or an attached prefix that opens its context anyway, a context it held kept, or a flag that `take_in` leaves set.
    #[test]
    fn a_seat_left_out_of_drafting_asks_nothing_and_opens_no_context() {
        let mut contexts = DraftContexts::new(4, 4096, 1024).unwrap();
        let mut write = no_write();
        contexts.back_in_extents(4).unwrap();
        contexts.grow_to(4).unwrap();
        let runs = contexts.plan_append(&[(1, 0, 40, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(1), Some(40));
        let both = contexts.promised_extents([100, 0, 40]);
        contexts.leave_out(0);
        contexts.leave_out(1);
        assert!(contexts.left_out(1));
        assert_eq!(contexts.held(1), None, "the left-out seat kept its context");
        assert!(contexts.promised_extents([100, 40, 40]) < both);
        assert_eq!(
            contexts.promised_extents([100, 40, 40]),
            contexts.promised_extents([0, 0, 40])
        );
        assert!(
            contexts
                .plan_append(&[(0, 0, 40, 0)], &mut write)
                .is_empty()
        );
        assert_eq!(contexts.held(0), None, "a pass from zero opened it");
        contexts.start_at(0, 32);
        assert_eq!(contexts.held(0), None, "an attached prefix opened it");
        contexts.take_in(0);
        assert!(!contexts.left_out(0));
        let runs = contexts.plan_append(&[(0, 0, 40, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(0), Some(40));
        let mut rings = DraftContexts::new(4, 126_976, 1024).unwrap();
        rings.ring_windows(1);
        let all = rings.ring_promised_extents([1000, 1000]);
        rings.leave_out(1);
        assert_eq!(
            rings.ring_promised_extents([1000, 1000]),
            rings.ring_promised_extents([1000, 0])
        );
        assert!(rings.ring_promised_extents([1000, 1000]) <= all);
    }

    /// **A pool backed in extents hands out no block past its backed extents, grows by whole extents and gives back only
    /// the extents no block holds**; a seat let go holds nothing.
    ///
    /// **Mutation caught:** a limit not set at the start (every block handed out unbacked), an extent count that ignores the
    /// free blocks, a spare count that gives back a held extent, or a let-go that counts a seat holding nothing.
    #[test]
    fn a_pool_backed_in_extents_grows_and_gives_back_whole_extents() {
        let mut contexts = DraftContexts::new(4, 4096, 1024).unwrap();
        let mut write = no_write();
        contexts.back_in_extents(4).unwrap();
        assert_eq!(contexts.backed_extents(), 0);
        // nothing backed: an append maps nothing and the seat drafts nothing
        assert!(
            contexts
                .plan_append(&[(0, 0, 40, 0)], &mut write)
                .is_empty()
        );
        // 40 rows and a block past them: four blocks, one extent
        let wanted = contexts.blocks_for([(0, 56, true)]);
        assert_eq!(wanted, 4);
        assert_eq!(contexts.extents_for(wanted), 1);
        contexts.grow_to(1).unwrap();
        assert_eq!(contexts.extents_for(wanted), 0);
        let runs = contexts.plan_append(&[(0, 0, 40, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(0), Some(40));
        // a second seat's 70 rows: five blocks, two more extents than the one free block... none free, two extents
        let wanted = contexts.blocks_for([(1, 86, true)]);
        assert_eq!((wanted, contexts.extents_for(wanted)), (6, 2));
        contexts.grow_to(3).unwrap();
        let runs = contexts.plan_append(&[(1, 0, 70, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.spare_extents(0), 0);
        // the first seat goes: its extent is the lowest, so no extent at the top is spare yet
        contexts.release(0);
        assert_eq!(contexts.spare_extents(0), 0);
        contexts.release(1);
        assert_eq!(
            (contexts.spare_extents(0), contexts.spare_extents(1)),
            (3, 2)
        );
        contexts.shrink_to(1).unwrap();
        assert_eq!(contexts.backed_extents(), 1);
        // the promised seats' extents: 100 positions and two blocks (9 blocks) beside 40 (5 blocks), three extents of 4
        assert_eq!(contexts.promised_extents([100, 0, 40]), 4);
        assert_eq!(contexts.promised_extents([]), 0);
        // a seat let go holds nothing, and a seat holding nothing is not counted
        let runs = contexts.plan_append(&[(2, 0, 8, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(2), Some(8));
        assert_eq!(contexts.let_go(&[2, 3]), 1);
        assert_eq!(contexts.held(2), None);
    }

    /// RadixArk's Qwen4 35B-A3B drafter: five sliding layers of radius 2,047, sixteen heads over two, a block of eight,
    /// the convolutions and a selector.
    fn qwen4_shape() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 2048,
            hidden_dim: 6144,
            block_size: 8,
            mask_token: 248_077,
            target_layers: vec![19, 23, 27, 31, 35],
            layers: 5,
            heads: 16,
            kv_heads: 2,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: Some(tenta_execution_artifact::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: vec![Some(DRAFT_RADIUS); 5],
        }
    }

    /// z-lab's Gemma 4 31B drafter: four sliding layers and a full one, sixty-four heads over eight, a block of sixteen.
    fn gemma4_shape() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5376,
            hidden_dim: 21_504,
            block_size: 16,
            mask_token: 4,
            target_layers: vec![1, 12, 23, 35, 46, 57],
            layers: 5,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e6,
            epsilon: 1e-6,
            conv_group: 0,
            radius: 2047,
            vocabulary: 262_144,
            selector: None,
            windows: vec![Some(2047), Some(2047), Some(2047), Some(2047), None],
        }
    }

    /// **The shared plan reads the heads, the block and the taps from the shape**: Gemma 4's table is what it was (a block
    /// of sixteen, its six taps, no convolution or selector buffer), the Qwen4 drafter's draft pass is eight requests of its
    /// block of eight with its five taps, its convolutions' and selector's buffers priced; each is the shape its predicate
    /// names, and only the Qwen4 drafter, whose every layer slides, keeps a ring a seat.
    ///
    /// **Mutation caught:** a draft pass cut at sixteen rows for a block of eight, a convolution or selector buffer not
    /// priced (or priced for Gemma), a predicate that takes one drafter for the other, or Gemma 4's rings counted by seat.
    #[test]
    fn the_shared_plan_reads_its_block_heads_and_taps_from_the_shape() {
        let gemma = gemma4_shape();
        let b = DrafterBuffers::of(&gemma, 512, 512);
        assert_eq!(b.hidden, 8 * 16 * 5376 * 4);
        assert_eq!(b.logits, 8 * 15 * 262_144 * 4);
        assert_eq!(b.capture, 6 * 512 * 5376 * 4);
        assert_eq!(b.query, 8 * 16 * 64 * 128 * 4);
        assert_eq!(
            (b.conv_kernels, b.convolved, b.selector_hidden, b.candidates),
            (0, 0, 0, 0)
        );
        assert!(gemma4_drafter_shape(&gemma) && shared_drafter_shape(&gemma));
        assert_eq!(ring_count(&gemma, 32), RINGS);
        let qwen4 = qwen4_shape();
        let b = DrafterBuffers::of(&qwen4, 2048, 2048);
        assert_eq!(b.hidden, 8 * 8 * 2048 * 4);
        assert_eq!(b.logits, 8 * 7 * 248_320 * 4);
        assert_eq!(b.capture, 5 * 2048 * 2048 * 4);
        assert_eq!(b.query, 8 * 8 * 16 * 128 * 4);
        assert_eq!(b.key, 2048 * 256 * 4);
        assert_eq!(b.conv_kernels, 8 * 8 * 512 * 4);
        assert_eq!(b.convolved, 8 * 8 * 2048 * 4);
        assert_eq!(b.selector_hidden, 8 * 7 * 256 * 4);
        assert_eq!(b.candidates, 8 * 7 * 16 * 8);
        assert!(shared_drafter_shape(&qwen4));
        assert_eq!(ring_count(&qwen4, 32), 32);
        assert!(!gemma4_drafter_shape(&qwen4));
        assert!(!shared_drafter_shape(&DFlashShape {
            windows: vec![Some(1023); 5],
            ..qwen4.clone()
        }));
        // the sliding drafter's table: the seats' rows, then a ring's row a seat
        let mut contexts = DraftContexts::new(32, 262_144, 256).unwrap();
        contexts.ring_windows(ring_count(&qwen4, 32));
        let mut gemma_contexts = DraftContexts::new(32, 262_144, 256).unwrap();
        gemma_contexts.ring_windows(RINGS);
        assert_eq!(
            contexts.table_bytes().len() - gemma_contexts.table_bytes().len(),
            (32 - RINGS) * (contexts.table_bytes().len() / (32 + 32))
        );
    }

    /// **A drafter whose every layer slides keeps a ring a seat**: 32 seats of long prompts each take a ring and draft at
    /// once (Gemma 4's [`RINGS`] would leave two of them without), every append past the ring writing only its last rows.
    ///
    /// **Mutation caught:** the ring count fixed at [`RINGS`] (two seats forgotten), or a long run written whole into a
    /// ring.
    #[test]
    fn a_drafter_whose_every_layer_slides_keeps_a_ring_a_seat() {
        let seats = 32;
        let mut contexts = DraftContexts::new(seats, 262_144, 256).unwrap();
        contexts.ring_windows(ring_count(&qwen4_shape(), seats));
        contexts.size_by_need().unwrap();
        let pool = contexts.ring_pool_extents();
        back_rings(&mut contexts, pool);
        let mut write = no_write();
        for seat in 0..seats {
            let runs = contexts.plan_append(&[(seat, 0, 8000, 0)], &mut write);
            assert_eq!(runs.len(), 1, "{seat}");
            assert_eq!(runs[0].window_skip, 8000 - RING_APPEND_ROWS);
            assert!(runs[0].window.is_some());
            contexts.appended(&runs);
        }
        for seat in 0..seats {
            assert!(contexts.can_draft(seat, 8000, &mut write), "{seat}");
        }
    }

    /// **A ring is charged what it holds backed** (2026-12-11): an extent of the context pool fills one 2 MiB granule of a
    /// layer's keys at the drafter's own key row (64 blocks at Gemma 4's 1,024, 256 at Qwen4's 256). A drafter whose every
    /// layer slides keeps each ring in a piece of its own over every layer's slice, rounded up to whole granules: Qwen4's
    /// 11,141,120 bytes take 12,582,912, an extent of the rings' pool of 1,536 blocks, so the pool spans an extent a ring
    /// and the floor's eight rings back eight. Where rings pack (Gemma 4's extent of 64) nothing changes.
    ///
    /// **Mutation caught:** an extent fixed at [`CONTEXT_EXTENT_BLOCKS`] whatever the row, a seat's record a granule a
    /// layer or unrounded, a ring's extent not its piece, or a ring pool's extents counted as packed rings.
    #[test]
    fn a_rings_extent_fills_one_granule_at_its_key_row() {
        let granule = 2 << 20;
        assert_eq!(extent_blocks_of(1024, granule), CONTEXT_EXTENT_BLOCKS);
        assert_eq!(extent_blocks_of(256, granule), 256);
        assert_eq!(extent_blocks_of(1 << 20, granule), 1);
        // five layers' keys and values of one ring, 11,141,120 bytes, in six granules
        assert_eq!(
            shared_drafter_seat_record_bytes(&qwen4_shape(), granule),
            Some(12_582_912)
        );
        assert_eq!(
            shared_drafter_seat_record_bytes(&qwen4_shape(), 1),
            Some(5 * 2 * RING_BLOCKS as u64 * 16 * 256 * 2)
        );
        assert_eq!(
            shared_drafter_seat_record_bytes(&gemma4_shape(), granule),
            None
        );
        assert_eq!(
            shared_drafter_ring_extent_blocks(&qwen4_shape(), granule),
            Some(12_582_912 / (16 * 256 * 2))
        );
        assert_eq!(
            shared_drafter_ring_extent_blocks(&gemma4_shape(), granule),
            None
        );
        let seats = 32;
        let mut contexts = DraftContexts::new(seats, 262_144, 256).unwrap();
        contexts.ring_windows(ring_count(&qwen4_shape(), seats));
        contexts.ring_extent_blocks(
            shared_drafter_ring_extent_blocks(&qwen4_shape(), granule).unwrap(),
        );
        contexts.ring_promise_floor(DRAFT_REQUESTS);
        assert_eq!(contexts.ring_pool_extents(), seats);
        assert_eq!(contexts.ring_promised_extents([16]), DRAFT_REQUESTS);
        assert_eq!(contexts.ring_promised_extents([0, 0]), 0);
        back_rings(&mut contexts, DRAFT_REQUESTS);
        // the floor's eight rings take eight extents, and a ninth ring asks one more
        assert!(contexts.ring_extents_for(8 * RING_BLOCKS).is_empty());
        assert_eq!(contexts.ring_extents_for(9 * RING_BLOCKS), [8]);
        // stated once a ring extent is backed, it is kept
        contexts.ring_extent_blocks(CONTEXT_EXTENT_BLOCKS);
        assert_eq!(contexts.ring_pool_extents(), seats);
    }

    /// **What the rings' pool holds backed is what its records price** (2026-12-11, the review of a34e1a87c): where each
    /// ring has its own extent, one to three drafting seats and a published prefix's window back an extent each, and once
    /// the spare extents are given back the backed extents are the seats' and the window's records, whatever order the
    /// seats let their rings go in (the lowest freed first leaves a hole that goes back, where packed rings kept every
    /// extent below the highest held). A seat's record and a window's are [`shared_drafter_seat_record_bytes`]'s figure,
    /// one extent: a ring's piece over every layer's keys and values.
    ///
    /// **Mutation caught:** rings packed into shared extents, a spare extent below a held one kept, a window's extent not
    /// counted, a seat's ring taken where its extent is not backed, or a record not the bytes one extent backs.
    #[test]
    fn the_rings_backed_extents_are_what_their_records_price() {
        let granule = 2 << 20;
        let (seats, kv) = (4, 256);
        let shape = qwen4_shape();
        let mut contexts = DraftContexts::new(seats, 40_960, kv).unwrap();
        let mut write = no_write();
        contexts.ring_windows(ring_count(&shape, seats));
        let extent = shared_drafter_ring_extent_blocks(&shape, granule).unwrap();
        contexts.ring_extent_blocks(extent);
        // a record is one extent of the pool, a piece over every layer's slice of a ring: the bytes the device backs a
        // ring with, 12,582,912 at Qwen4's widths
        let record = shared_drafter_seat_record_bytes(&shape, granule).unwrap();
        assert_eq!(record, (extent * DRAFT_BLOCK * kv * 2) as u64);
        assert_eq!(record, 12_582_912);
        // backed bytes against priced bytes, once the spare extents no window holds went back (a room road's give)
        let settle = |contexts: &mut DraftContexts| {
            let (_, windows) = contexts.ring_held_extents();
            let spare = contexts.ring_spare_extents(windows);
            contexts.ring_given_back(&spare).unwrap();
            let (held, windows) = contexts.ring_held_extents();
            (
                contexts.ring_backed_extents() as u64 * record,
                (held + windows) as u64 * record,
            )
        };
        let start = |contexts: &mut DraftContexts, runs: &[(usize, usize, usize, usize)]| {
            let blocks = contexts.ring_blocks_for(
                runs.iter()
                    .map(|&(seat, first, rows, _)| (seat, first, first + rows)),
            );
            back_rings_for(contexts, blocks);
            let planned = contexts.plan_append(runs, &mut no_write());
            assert_eq!(planned.len(), runs.len());
            contexts.appended(&planned);
        };
        // one seat
        start(&mut contexts, &[(0, 0, 40, 0)]);
        assert_eq!(settle(&mut contexts), (record, record));
        // three seats: an extent each, a short context's as a long one's
        start(&mut contexts, &[(1, 0, 3000, 0), (2, 0, 40, 3000)]);
        assert_eq!(contexts.ring_backed_extents(), 3);
        assert_eq!(settle(&mut contexts), (3 * record, 3 * record));
        // a prefix published from seat 1 keeps its window in an extent of its own, backed first as the device does
        let blocks = (2992 / DRAFT_BLOCK + 2).min(RING_BLOCKS);
        back_rings_for(&mut contexts, blocks);
        assert!(contexts.publish(1, 7, 2992).is_some());
        assert!(contexts.keeps_window(7));
        assert_eq!(contexts.ring_held_extents(), (3, 1));
        assert_eq!(settle(&mut contexts), (4 * record, 4 * record));
        // the lowest seat lets its ring go first: its extent goes back, below the others
        contexts.release(0);
        assert_eq!(contexts.ring_spare_extents(0), [0, 3]);
        assert_eq!(settle(&mut contexts), (3 * record, 3 * record));
        assert!(contexts.keeps_window(7));
        // a seat that starts backs the lowest extent no one backs, and takes its ring
        assert_eq!(contexts.ring_extents_for(RING_BLOCKS), [0]);
        start(&mut contexts, &[(3, 0, 40, 0)]);
        assert!(contexts.window_row(3).is_some());
        assert_eq!(settle(&mut contexts), (4 * record, 4 * record));
        // the other two let theirs go out of order, then the handle is dropped
        contexts.release(2);
        assert_eq!(settle(&mut contexts), (3 * record, 3 * record));
        contexts.release(1);
        assert_eq!(settle(&mut contexts), (2 * record, 2 * record));
        contexts.drop_prefix(7);
        assert_eq!(settle(&mut contexts), (record, record));
        // no ring is taken where its extent is not backed, and a seat's ring's extent is never given back
        assert!(
            contexts
                .plan_append(&[(0, 0, 40, 0)], &mut write)
                .is_empty()
        );
        assert!(contexts.ring_given_back(&[0]).is_err());
        assert_eq!(contexts.ring_held_extents(), (1, 0));
    }

    fn no_write() -> impl FnMut(usize, &[u8]) -> io::Result<()> {
        |_, _| Ok(())
    }

    /// The device backs the ring extents for `extents` to be backed, as a device does.
    fn back_rings(contexts: &mut DraftContexts, extents: usize) {
        let backed = contexts.ring_extents_to(extents);
        contexts.ring_backed(&backed);
    }

    /// The device backs the ring extents `blocks` more ring blocks take.
    fn back_rings_for(contexts: &mut DraftContexts, blocks: usize) {
        let backed = contexts.ring_extents_for(blocks);
        contexts.ring_backed(&backed);
    }

    /// **A seat's context follows its appends, a verify's commit and its release**: a run from zero starts it, a run that
    /// continues it moves its end, a gap forgets it, a commit keeps only what it kept, and a seat started past zero drafts
    /// from its own base.
    ///
    /// **Mutation caught:** a gap appended, a commit that moves the end forward, a release that leaves the context, or a seat
    /// started past zero that cannot draft there.
    #[test]
    fn a_seats_context_follows_its_appends_commits_and_release() {
        let mut contexts = DraftContexts::new(4, 4096, 1024).unwrap();
        let mut write = no_write();
        let runs = contexts.plan_append(&[(1, 0, 40, 0)], &mut write);
        assert_eq!(runs.len(), 1);
        contexts.appended(&runs);
        assert_eq!(contexts.held(1), Some(40));
        // a verify of sixteen rows, then a commit of three
        let runs = contexts.plan_append(&[(1, 40, 16, 0)], &mut write);
        contexts.appended(&runs);
        assert_eq!(contexts.held(1), Some(56));
        contexts.keep(1, 43);
        assert_eq!(contexts.held(1), Some(43));
        assert!(contexts.can_draft(1, 43, &mut write));
        assert!(!contexts.can_draft(1, 44, &mut write));
        // a gap past what it holds
        let runs = contexts.plan_append(&[(1, 50, 1, 0)], &mut write);
        assert!(runs.is_empty());
        assert_eq!(contexts.held(1), None);
        // a seat whose target starts past zero
        contexts.start_at(2, 300);
        assert_eq!((contexts.held(2), contexts.base(2)), (Some(300), 300));
        let runs = contexts.plan_append(&[(2, 300, 5, 0)], &mut write);
        contexts.appended(&runs);
        assert!(contexts.can_draft(2, 305, &mut write));
        contexts.release(2);
        assert_eq!((contexts.held(2), contexts.base(2)), (None, 0));
    }

    /// **A draft call answers an ask from a draft kept for it, drafts the others with every seat a verify named, and keeps
    /// what nobody asked**.
    ///
    /// **Mutation caught:** a kept draft answered at another position or anchor, a named seat left out of the pass, or a
    /// seat's proposals answered to another seat's ask.
    #[test]
    fn a_draft_call_answers_kept_drafts_and_drafts_named_seats_ahead() {
        let mut contexts = DraftContexts::new(3, 4096, 1024).unwrap();
        let mut write = no_write();
        for seat in 0..3 {
            let runs = contexts.plan_append(&[(seat, 0, 20, 0)], &mut write);
            contexts.appended(&runs);
        }
        contexts.expect(2, Some((20, 9)));
        let requests = [(0, 20, 5)];
        let mut plan = contexts.plan_draft(&requests, 4, &mut write);
        assert_eq!(plan.drafting, vec![(0, 20, 5), (2, 20, 9)]);
        let pass = plan.drafting.clone();
        contexts.drafted(
            &requests,
            &pass,
            vec![vec![1, 2, 3, 4], vec![6, 7, 8, 9]],
            &mut plan.answers,
        );
        assert_eq!(plan.answers, vec![vec![1, 2, 3, 4]]);
        // seat 2 asks at the named position and anchor: answered from what was kept, nothing drafted
        let plan = contexts.plan_draft(&[(2, 20, 9)], 3, &mut write);
        assert_eq!(plan.answers, vec![vec![6, 7, 8]]);
        assert!(plan.drafting.is_empty());
    }

    /// **One seat parks, from where its context stands, for at most [`PARKED_ROWS`] rows, and a draft takes its rows
    /// once** (2026-12-15): a lone pass of a seat whose context stands at the row's position starts the lane, its later
    /// rows continue it at their positions, and a draft answers the run to append and frees the lane. Another seat, a
    /// pass of several rows, a gap or a row past the lane parks nothing; a release frees it.
    ///
    /// **Mutation caught:** a lane started behind its context (a gap appended as rows), a second seat parked over the
    /// first, a row past [`PARKED_ROWS`] kept, or a catch-up answered twice.
    #[test]
    fn one_seat_parks_its_rows_and_a_draft_takes_them_once() {
        let mut lane = ParkedLane::default();
        // a context standing behind the row's position never starts the lane, nor a pass of several rows
        assert_eq!(lane.row_of(3, 40_000, Some(39_999), true), None);
        assert_eq!(lane.row_of(3, 40_000, Some(40_000), false), None);
        assert_eq!(lane.row_of(3, 40_000, Some(40_000), true), Some(0));
        lane.park(3, 40_000);
        // its later rows at their positions, the context standing where it parked
        for row in 1..PARKED_ROWS {
            let position = 40_000 + row;
            assert_eq!(lane.row_of(3, position, Some(40_000), true), Some(row));
            lane.park(3, position);
        }
        assert_eq!(
            lane.row_of(3, 40_000 + PARKED_ROWS, Some(40_000), true),
            None
        );
        // another seat parks nothing while the lane is held
        assert_eq!(lane.row_of(5, 1_000, Some(1_000), true), None);
        // a draft takes the run once
        assert_eq!(lane.catch_up(5, 1_000), None);
        assert_eq!(lane.catch_up(3, 40_064), Some((40_000, 64)));
        assert_eq!(lane.catch_up(3, 40_064), None);
        assert!(!lane.holds(3));
        // past the lane's rows a draft finds no run
        lane.park(3, 50_000);
        assert_eq!(lane.catch_up(3, 50_000 + PARKED_ROWS + 1), None);
        // a release frees the lane for another seat
        lane.park(3, 60_000);
        lane.release(5);
        assert!(lane.holds(3));
        lane.release(3);
        assert_eq!(lane.row_of(5, 1_000, Some(1_000), true), Some(0));
        assert_eq!(pass_capture_rows(1_024), 2 * 1_024 + PARKED_ROWS);
    }

    /// **The rows no drafter reads are those below the ring's window at the prompt's end**, and a run is passed over
    /// whole exactly where it ends a ring before that end (the rule AMD's, NVIDIA's and the Apple GPU's captures held
    /// before it was shared).
    #[test]
    fn a_prompts_unread_rows_lie_below_its_rings_window() {
        // a prompt of 10,165 positions under a ring of 4,096: the window starts at 6,069
        assert_eq!(unread_rows(0, 256, 10_165, 4_096), 256);
        assert_eq!(unread_rows(5_888, 256, 10_165, 4_096), 181);
        assert_eq!(unread_rows(6_069, 256, 10_165, 4_096), 0);
        assert_eq!(unread_rows(9_984, 181, 10_165, 4_096), 0);
        // a prompt shorter than the ring reads every row
        assert_eq!(unread_rows(0, 256, 1_214, 4_096), 0);
        assert_eq!(unread_rows(0, 0, 4_096, 4_096), 0);
        for (first, length, end, ring) in [
            (0, 256, 10_165, 4_096),
            (5_813, 256, 10_165, 4_096),
            (5_812, 256, 10_165, 4_096),
            (0, 0, 4_095, 4_096),
            (0, 0, 4_096, 4_096),
            (1, 0, 4_096, 4_096),
            (4_000, 0, 4_096, 4_096),
            (1, 3, 4_100, 4_096),
            (usize::MAX, 1, usize::MAX, 0),
            (usize::MAX - 4, 4, usize::MAX, 4),
        ] {
            let before = first
                .checked_add(length)
                .and_then(|reach| reach.checked_add(ring))
                .is_some_and(|reach| reach <= end);
            assert_eq!(
                ring_passes_over(first, length, end, ring),
                before,
                "{first} {length} {end} {ring}"
            );
            // a run of rows is passed over exactly where every row is unread
            if length > 0 {
                assert_eq!(
                    before,
                    unread_rows(first, length, end, ring) == length,
                    "{first} {length} {end} {ring}"
                );
            }
        }
    }
}
