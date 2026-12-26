// Description: Asynchronous tier moves (ABI 54 group 44, H1 of AMD's tier-move design note of 2026-11-17): the chunks of host
// memory a model's demotions land in, reserved and registered with its backend once at start, and the moves in flight.
// Example: let segments = moves.take(600 << 20, limits.max_segments);

//! **A demotion that never stalls the serve loop.** An export of a cached prefix is enqueued at a round boundary over
//! chunks of registered host memory ([`MOVE_CHUNK_BYTES`] each, the AMD agent's shape), polled at every boundary while the
//! loop keeps stepping, and collected when done: the chunks, shared with the memory tier, become the tier's image
//! ([`crate::prefix_cache::TierBytes`]) without a copy, and only then is the handle given back to the card.
//!
//! **The pool is reserved at start, never made on the fly** (owner decision of 2026-11-18): once a model's prefix tiers are
//! open, the tier's whole share ([`crate::prefix_cache::PrefixBlockTier::move_room`]) is allocated, every page touched on
//! a few worker threads, each registered as soon as it is touched, once ([`TierMoves::reserve`]); from then on a lend, a restage,
//! an export or an import only takes free chunks, and a move that finds too few is no move now (the request waits, the
//! memory tier makes room). Nothing is registered or given back while serving: the chunks go with the executor.
//!
//! **Images share a chunk** (ADR-0052 amendment of 2026-12-26): an export takes the grains ([`MOVE_GRAIN_BYTES`]) its image
//! needs and no more, the gaps between other images first; a chunk lent to a writer (a disk read-back, a restage) is taken
//! whole. A grain is free when no move writes it and no reader (the memory tier, the disk worker) holds it: the executor
//! keeps only a weak reference to what it handed out, so an image's grains come back the moment the tier drops the image,
//! whatever its neighbours in the chunk do.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tenta_device::plugin::ffi::{RegionPart, TransferRegion};
use tenta_device::plugin::repr::TransferSegmentRepr;

/// **The size of one chunk of a model's move pool** (the AMD agent's shape of 2026-11-17): 256 MiB, registered once; a
/// 7.7 GB image is 31 of them, and 64 segments a move cover images to 16 GiB.
pub const MOVE_CHUNK_BYTES: u64 = 256 << 20;

/// **The least piece of a chunk an image takes** (2026-12-26): 1 MiB, a multiple of every page a backend aligns its segments
/// to. Images held whole chunks before it: the tier of Qwen4-35B-A3B on one RTX 3090 had places for 120 chats whatever
/// their length, 256 MiB for a chat of 80.
pub const MOVE_GRAIN_BYTES: u64 = 1 << 20;

/// The grains of a chunk, one bit each in a [`Grains`].
const CHUNK_GRAINS: u32 = (MOVE_CHUNK_BYTES / MOVE_GRAIN_BYTES) as u32;

/// **The host memory an exported image of `bytes` holds in the pool**: whole grains.
#[must_use]
pub(crate) const fn held_in_grains(bytes: u64) -> u64 {
    bytes
        .div_ceil(MOVE_GRAIN_BYTES)
        .saturating_mul(MOVE_GRAIN_BYTES)
}

/// **Why a reservation holds less than the tier's share.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovePoolCut {
    /// The backend registers no more than `max_registered_bytes` (`get_transfer_async_limits`).
    RegisteredBound,
    /// The allocator gave fewer chunks, or the backend refused a registration.
    Refused,
    /// The load's plan told the backend fewer bytes (the plan role `move-pool`, ADR-0050 amendment of 2026-11-18), and a
    /// reservation never passes what the backend was told.
    Plan,
}

impl MovePoolCut {
    /// The cut's name on the `move_pool` line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::RegisteredBound => "registered-bound",
            Self::Refused => "refused",
            Self::Plan => "plan",
        }
    }
}

/// **The pauses before each further try of a registration the backend refused** (AMD's coordinator, 2026-11-18: a start cut
/// its pool to 20 of 30 GiB on what was most likely a transient userptr refusal, `EAGAIN` or `EBUSY` under memory
/// pressure): four more tries, 10, 20, 40 and 80 ms apart, each over a chunk made afresh (the refused one went with the
/// word), and only then is the reservation cut at that chunk.
pub(crate) const REGISTER_RETRY_PAUSES: [Duration; 4] = [
    Duration::from_millis(10),
    Duration::from_millis(20),
    Duration::from_millis(40),
    Duration::from_millis(80),
];

/// **What a model's move pool reserved at start** ([`TierMoves::reserve`]), for the `move_pool` start line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MovePool {
    /// The share the tier asked for: its `move_room`.
    pub share: u64,
    /// The bytes registered, whole chunks.
    pub reserved: u64,
    pub chunks: usize,
    /// **Whether the chunks are the backend's memory** (ABI 76, `lend_region`), else the host's pages registered with it.
    pub lent: bool,
    /// The wall time the chunks took to be made and touched, and to be registered (lent chunks: no touch, the lends).
    pub touched: Duration,
    pub registered: Duration,
    /// Why less than the share was reserved; `None` where the share was.
    pub cut_by: Option<MovePoolCut>,
    /// **Why the reservation stopped where it was cut by [`MovePoolCut::Refused`]**: the backend's last refusal of the
    /// chunk's registration (its group 39 reason beside it where it wrote one), or the allocator's shortfall; `None` for
    /// any other cut.
    pub refused: Option<String>,
    /// The memory tier's budget after the reservation: cut to what was reserved (less a disk stream's two chunks) where
    /// the pool was cut, else as it was.
    pub memory_budget: u64,
}

/// **The memory tier's budget beside a pool that reserved `reserved` of a share of `share`**, the tier's own budget
/// `memory` (the share past it a disk stream's chunks): as it was where the whole share was reserved, else what was reserved
/// less the stream's chunks.
#[must_use]
pub(crate) const fn memory_budget_beside(reserved: u64, share: u64, memory: u64) -> u64 {
    if reserved >= share {
        return memory;
    }
    let stream = share.saturating_sub(memory);
    let kept = reserved.saturating_sub(stream);
    if kept < memory { kept } else { memory }
}

/// **The share a model's prefix tiers ask of their move pool** ([`crate::prefix_cache::PrefixBlockTier::move_room`]): the
/// memory tier's budget, and beside a disk [`DISK_STAGING_CHUNKS`] past it (the disk's staging: windows being sealed and
/// exported, and a disk read's windows, which the images the memory tier keeps in chunks cannot take; AMD's pressure cell
/// of 2026-11-18).
#[must_use]
pub const fn move_share(memory_budget: u64, disk: bool) -> u64 {
    let stream = if disk {
        DISK_STAGING_CHUNKS * MOVE_CHUNK_BYTES
    } else {
        0
    };
    memory_budget.saturating_add(stream)
}

/// **The chunks a disk tier adds to the move pool past the memory tier's budget**, its staging (AMD's 226K restore of
/// 2026-11-19: with two, the memory tier's images left a disk read two chunks and a chunk came back only at the next turn's
/// collect, about 140 ms idle a pair): eight, 2 GiB, a turn of reads at the disk's 4.5 GB/s twice over, reserved at start
/// under `--ram` with the rest of the pool.
pub const DISK_STAGING_CHUNKS: u64 = 8;

/// **The bytes of a disk tier's staging**: [`DISK_STAGING_CHUNKS`] chunks of [`MOVE_CHUNK_BYTES`], 2 GiB.
pub const DISK_STAGING_BYTES: u64 = DISK_STAGING_CHUNKS * MOVE_CHUNK_BYTES;

/// `bytes` rounded down to whole [`MOVE_CHUNK_BYTES`]: the bytes a share reserves under no registered bound (rounded down as
/// [`chunks_for`] rounds it), which the host computes before the load for the plan role `move-pool` (ADR-0050 amendment of
/// 2026-11-18, [`crate::prefix_tiers::TierBudgets::move_pool_bytes`]), so the plan and the reservation are one figure.
pub(crate) const fn whole_chunks(bytes: u64) -> u64 {
    bytes / MOVE_CHUNK_BYTES * MOVE_CHUNK_BYTES
}

/// **The chunks a share of `share` bytes asks for under a backend that registers at most `bound` bytes**: the whole chunks
/// the share holds (rounded down, AMD's decision of 2026-11-18, so the pool never passes the `--ram` share it was cut from),
/// or the whole chunks the bound holds with the cut said.
#[must_use]
pub(crate) fn chunks_for(share: u64, bound: u64) -> (usize, Option<MovePoolCut>) {
    let wanted = whole_chunks(share) / MOVE_CHUNK_BYTES;
    let most = bound / MOVE_CHUNK_BYTES;
    let (chunks, cut) = if wanted > most {
        (most, Some(MovePoolCut::RegisteredBound))
    } else {
        (wanted, None)
    };
    (usize::try_from(chunks).unwrap_or(usize::MAX), cut)
}

/// **How many threads touch the chunks of a reservation ahead of its registrations** (AMD's 30 GiB pool of 2026-11-18:
/// touched on every core at once before any was registered, 14 to 20 of its 256 MiB registrations were refused `EAGAIN`
/// under the memory pressure of the faulting, and the start took 24.4 s): a few, each chunk registered as soon as it is
/// touched, so at most this many chunks' pages are faulted ahead of the registration.
const TOUCH_AHEAD: usize = 4;

/// **Registers one chunk, trying a refused one again** ([`REGISTER_RETRY_PAUSES`]): `register` takes the region with it, so
/// each further try is over a chunk made and touched afresh. The id, or the last refusal's text (or the allocator's, where
/// no chunk could be made to try again with).
fn register_retrying(
    region: TransferRegion,
    register: &mut impl FnMut(TransferRegion) -> Result<u64, String>,
) -> Result<u64, String> {
    let mut last = match register(region) {
        Ok(id) => return Ok(id),
        Err(text) => text,
    };
    for pause in REGISTER_RETRY_PAUSES {
        std::thread::sleep(pause);
        let Some(region) = TransferRegion::touched(MOVE_CHUNK_BYTES) else {
            return Err(format!(
                "{last}; the allocator gave no chunk to try again with"
            ));
        };
        match register(region) {
            Ok(id) => return Ok(id),
            Err(text) => last = text,
        }
    }
    Err(last)
}

/// **Why a move is made, highest first** (AMD's order of 2026-11-17, item 5): a waiting request's import and the
/// exports that make its room come first, a window of an import chain next, a queued request's prefetch next, the
/// watermark's demotions last; a chain's window and a background move never take the last move a model may have in
/// flight, and a background move yields to the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MoveClass {
    /// A request waits for it: its import, or the room it lacks.
    Request,
    /// **A window of an import chain** (ABI 60, AMD's review of 2026-11-18): a request waits for it, but a chain would
    /// otherwise take every move the backend admits (it refuses any past `max_in_flight`) and starve the exports, the
    /// demotions and another seat's first window, so a window leaves the last move free for a request's move that is
    /// none.
    Window,
    /// A request still queued will want it.
    Prefetch,
    /// Room kept ahead of need.
    Background,
    /// **A prefix spilled into the host store for an import's card room leaving the store for the tier below**: a
    /// background move as the watermark's is, named apart so a log tells the two roads (AMD's rerun of 2026-11-19: the
    /// slow window was this road's, printed `reason=watermark`).
    StoreDemotion,
    /// A session no request used for its timer (the owner's idle demotion of 2026-11-17), the lowest of all.
    Idle,
}

impl MoveClass {
    /// The class's name on the `tier_move` line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Window => "window",
            Self::Prefetch => "prefetch",
            Self::Background | Self::StoreDemotion | Self::Idle => "background",
        }
    }

    /// **Why the move was made**, on the `tier_move` line: the class, or `idle` for an idle session's.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Request | Self::Window => "request",
            Self::Prefetch => "prefetch",
            Self::Background => "watermark",
            Self::StoreDemotion => "store-demotion",
            Self::Idle => "idle",
        }
    }
}

/// **What a collected move did.**
#[derive(Debug)]
pub enum FinishedMove {
    /// A cached prefix's export: its image in the pool's chunks (`None` where the move failed or missed; the handle is
    /// then as it was).
    Demoted {
        handle: u64,
        positions: usize,
        image: Option<Arc<crate::prefix_cache::TierBytes>>,
        took: Duration,
        class: MoveClass,
    },
    /// A seat image exported from the seat `slot` (`None` where the move failed or missed; the seat is then as it was).
    SeatExported {
        slot: u32,
        positions: usize,
        image: Option<Arc<crate::prefix_cache::TierBytes>>,
        took: Duration,
        class: MoveClass,
    },
    /// An image imported into the seat `slot`: the positions it stands at (0 where the move failed or missed; the seat
    /// is then empty). For an import in windows (ABI 60) its last window.
    Imported {
        slot: u32,
        positions: usize,
        took: Duration,
        class: MoveClass,
    },
    /// **A window short of the image's end of an import in windows into the seat `slot`** (ABI 60): from `offset`, and
    /// whether it landed (a window that did not ends the chain, the seat given back empty).
    ImportWindow {
        slot: u32,
        offset: u64,
        landed: bool,
        took: Duration,
    },
}

/// **What [`TierMoves::finish`] answers**: the move that ended.
#[derive(Debug)]
pub(crate) struct Ended {
    pub(crate) handle: u64,
    /// The seat an import wrote; `None` for an export.
    pub(crate) slot: Option<u32>,
    /// The seat a seat image's export read.
    pub(crate) seat_export: Option<u32>,
    /// Where an import window short of the image's end starts (ABI 60); `None` for a whole move or a chain's last window.
    pub(crate) window: Option<u64>,
    pub(crate) positions: usize,
    pub(crate) image_bytes: u64,
    pub(crate) pieces: Vec<TransferSegmentRepr>,
    pub(crate) took: Duration,
    pub(crate) class: MoveClass,
}

/// **Grains of one chunk**, a bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Grains([u64; (CHUNK_GRAINS / 64) as usize]);

impl Grains {
    const ALL: Self = Self([u64::MAX; (CHUNK_GRAINS / 64) as usize]);

    /// The grains `[offset, offset + length)` of a chunk touches.
    fn of(offset: u64, length: u64) -> Self {
        let first = (offset / MOVE_GRAIN_BYTES).min(u64::from(CHUNK_GRAINS)) as u32;
        let end = offset
            .saturating_add(length)
            .div_ceil(MOVE_GRAIN_BYTES)
            .min(u64::from(CHUNK_GRAINS)) as u32;
        let mut grains = Self::default();
        for (word, start) in grains.0.iter_mut().zip((0..CHUNK_GRAINS).step_by(64)) {
            let (from, to) = (first.max(start) - start, end.max(start) - start);
            let below = |bit: u32| 1_u64.checked_shl(bit).map_or(u64::MAX, |one| one - 1);
            *word = below(to) & !below(from);
        }
        grains
    }

    fn with(mut self, other: Self) -> Self {
        for (word, more) in self.0.iter_mut().zip(other.0) {
            *word |= more;
        }
        self
    }

    fn without(mut self, other: Self) -> Self {
        for (word, less) in self.0.iter_mut().zip(other.0) {
            *word &= !less;
        }
        self
    }

    /// The runs of grains, `(first, count)`, in order.
    fn runs(self) -> Vec<(u32, u32)> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let bits = (self.0.into_iter()).flat_map(|word| (0..64).map(move |bit| word >> bit & 1));
        for (grain, bit) in (0..CHUNK_GRAINS).zip(bits) {
            if bit == 0 {
                continue;
            }
            match runs.last_mut() {
                Some((first, count)) if *first + *count == grain => *count += 1,
                _ => runs.push((grain, 1)),
            }
        }
        runs
    }
}

/// One registered chunk, [`MOVE_CHUNK_BYTES`] long.
#[derive(Debug)]
struct Chunk {
    id: u64,
    /// The grains moves in flight write.
    moving: Grains,
    /// What the executor handed its readers and where each part starts, to know when a reader let go.
    readers: Vec<(Grains, u64, Weak<RegionPart>)>,
    /// The writer the whole chunk was lent to, until it ends.
    writer: Option<Weak<TransferRegion>>,
}

impl Chunk {
    const fn new(id: u64) -> Self {
        Self {
            id,
            moving: Grains([0; (CHUNK_GRAINS / 64) as usize]),
            readers: Vec::new(),
            writer: None,
        }
    }

    /// The grains no move writes and no reader or writer holds.
    fn free(&self) -> Grains {
        // (the backend's own reference is the one left once a writer and the reader it became let go)
        if self
            .writer
            .as_ref()
            .is_some_and(|region| region.strong_count() > 1)
        {
            return Grains::default();
        }
        self.readers
            .iter()
            .filter(|(_, _, part)| part.strong_count() > 0)
            .fold(Grains::ALL.without(self.moving), |free, (held, _, _)| {
                free.without(*held)
            })
    }
}

/// One move in flight.
#[derive(Debug)]
struct Live {
    ticket: u64,
    handle: u64,
    positions: usize,
    image_bytes: u64,
    /// The pieces it lands in, in image order.
    pieces: Vec<TransferSegmentRepr>,
    /// The seat an import writes.
    slot: Option<u32>,
    /// The seat a seat image's export reads.
    seat_export: Option<u32>,
    /// Where an import window short of the image's end starts (ABI 60).
    window: Option<u64>,
    /// Why it is made.
    class: MoveClass,
    /// The regions an import reads, held so the tier giving the image up frees no chunk under the move.
    _held: Vec<Arc<RegionPart>>,
    started: Instant,
}

/// **A model's move pool and its moves in flight.**
#[derive(Debug, Default)]
pub(crate) struct TierMoves {
    /// Every chunk reserved at start; none is added or given back while serving.
    chunks: Vec<Chunk>,
    live: Vec<Live>,
    next_ticket: u64,
}

impl TierMoves {
    /// **Reserves the pool once** (owner decision of 2026-11-18): the chunks `share` asks for under the backend's `bound`
    /// ([`chunks_for`]), made and touched on [`TOUCH_AHEAD`] threads and handed to `register` as each is touched, one by one in
    /// order (the backend's `register_region`, answering the refusal's text). A refused chunk is tried
    /// [`REGISTER_RETRY_PAUSES`]' four more times over a chunk made afresh, and only a chunk refused every time ends the
    /// reservation (the chunks left over freed), said by name with the last refusal's text. A pool already reserved
    /// registers nothing more and answers what it holds. The answer's `memory_budget` is the caller's to fill.
    pub(crate) fn reserve(
        &mut self,
        share: u64,
        bound: u64,
        mut register: impl FnMut(TransferRegion) -> Result<u64, String>,
    ) -> MovePool {
        if !self.chunks.is_empty() || share == 0 {
            return MovePool {
                share,
                reserved: self.registered(),
                chunks: self.chunks.len(),
                ..MovePool::default()
            };
        }
        let (wanted, mut cut_by) = chunks_for(share, bound);
        let started = Instant::now();
        let mut refused = None;
        let mut registered = std::time::Duration::ZERO;
        let mut made = 0_usize;
        let threads = TOUCH_AHEAD.min(wanted).max(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (touched_tx, touched_rx) = std::sync::mpsc::sync_channel::<TransferRegion>(threads);
            for _ in 0..threads {
                let touched_tx = touched_tx.clone();
                let (next, stop) = (&next, &stop);
                scope.spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed)
                        && next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < wanted
                    {
                        let Some(region) = TransferRegion::touched(MOVE_CHUNK_BYTES) else {
                            break;
                        };
                        if touched_tx.send(region).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(touched_tx);
            for region in touched_rx {
                made += 1;
                if refused.is_some() {
                    continue;
                }
                let registering = Instant::now();
                match register_retrying(region, &mut register) {
                    Ok(id) => self.chunks.push(Chunk::new(id)),
                    Err(text) => {
                        cut_by = Some(MovePoolCut::Refused);
                        refused = Some(text);
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                registered += registering.elapsed();
            }
        });
        if refused.is_none() && made < wanted {
            cut_by = Some(MovePoolCut::Refused);
            refused = Some(format!("the allocator gave {made} of {wanted} chunks"));
        }
        MovePool {
            share,
            reserved: self.registered(),
            chunks: self.chunks.len(),
            lent: false,
            touched: started.elapsed().saturating_sub(registered),
            registered,
            cut_by,
            refused,
            memory_budget: 0,
        }
    }

    /// **Reserves the pool once from the backend's own memory** (ABI 76, group 49; ADR-0013 amendment of 2026-12-08 on
    /// lent regions): the chunks `share` asks for under the backend's `bound` ([`chunks_for`]), each lent by `lend` (the
    /// backend's `lend_region` of [`MOVE_CHUNK_BYTES`], answering its id or the refusal's text) in order, nothing touched:
    /// the backend allocates the pages. A refused lend is tried [`REGISTER_RETRY_PAUSES`]' four more times, and only a
    /// chunk refused every time ends the reservation, said by name with the last refusal's text. A pool already reserved
    /// lends nothing more and answers what it holds. The answer's `memory_budget` is the caller's to fill.
    pub(crate) fn reserve_lent(
        &mut self,
        share: u64,
        bound: u64,
        mut lend: impl FnMut(u64) -> Result<u64, String>,
    ) -> MovePool {
        if !self.chunks.is_empty() || share == 0 {
            return MovePool {
                share,
                reserved: self.registered(),
                chunks: self.chunks.len(),
                lent: true,
                ..MovePool::default()
            };
        }
        let (wanted, mut cut_by) = chunks_for(share, bound);
        let started = Instant::now();
        let mut refused = None;
        for _ in 0..wanted {
            let mut answer = lend(MOVE_CHUNK_BYTES);
            for pause in REGISTER_RETRY_PAUSES {
                if answer.is_ok() {
                    break;
                }
                std::thread::sleep(pause);
                answer = lend(MOVE_CHUNK_BYTES);
            }
            match answer {
                Ok(id) => self.chunks.push(Chunk::new(id)),
                Err(text) => {
                    cut_by = Some(MovePoolCut::Refused);
                    refused = Some(text);
                    break;
                }
            }
        }
        MovePool {
            share,
            reserved: self.registered(),
            chunks: self.chunks.len(),
            lent: true,
            touched: Duration::ZERO,
            registered: started.elapsed(),
            cut_by,
            refused,
            memory_budget: 0,
        }
    }

    /// Moves in flight.
    pub(crate) fn in_flight(&self) -> usize {
        self.live.len()
    }

    /// **Whether a move of `class` may be enqueued now**, under the model's `most` in flight: a background move only
    /// while no request's move is in flight and at least one more move stays free for one; a chain's window only while
    /// one more stays free for a request's move that is no window.
    pub(crate) fn admits(&self, class: MoveClass, most: u64) -> bool {
        let in_flight = self.live.len() as u64;
        match class {
            MoveClass::Window => in_flight.saturating_add(1) < most,
            MoveClass::Background | MoveClass::StoreDemotion | MoveClass::Idle => {
                in_flight.saturating_add(1) < most
                    && !self
                        .live
                        .iter()
                        .any(|live| live.class < MoveClass::Background)
            }
            MoveClass::Request | MoveClass::Prefetch => in_flight < most,
        }
    }

    /// Whether `handle` is being moved.
    pub(crate) fn moving(&self, handle: u64) -> bool {
        self.live
            .iter()
            .any(|live| live.slot.is_none() && live.seat_export.is_none() && live.handle == handle)
    }

    /// The ticket of the prefix export in flight of `handle`.
    pub(crate) fn export_of(&self, handle: u64) -> Option<u64> {
        self.live
            .iter()
            .find(|live| live.slot.is_none() && live.seat_export.is_none() && live.handle == handle)
            .map(|live| live.ticket)
    }

    /// Records a seat image's export the backend accepted from `slot` into `pieces`.
    pub(crate) fn start_seat_export(
        &mut self,
        ticket: u64,
        slot: u32,
        positions: usize,
        image_bytes: u64,
        pieces: Vec<TransferSegmentRepr>,
        class: MoveClass,
    ) {
        self.live.push(Live {
            ticket,
            handle: 0,
            positions,
            image_bytes,
            pieces,
            slot: None,
            seat_export: Some(slot),
            window: None,
            class,
            _held: Vec::new(),
            started: Instant::now(),
        });
    }

    /// Whether a move in flight reads or writes `slot`.
    pub(crate) fn holds_seat(&self, slot: u32) -> bool {
        self.live
            .iter()
            .any(|live| live.slot == Some(slot) || live.seat_export == Some(slot))
    }

    /// Registered bytes: the pool reserved at start.
    pub(crate) fn registered(&self) -> u64 {
        (self.chunks.len() as u64).saturating_mul(MOVE_CHUNK_BYTES)
    }

    /// The chunks the pool holds in all, free or moving.
    pub(crate) fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// The chunks nothing holds a grain of now.
    pub(crate) fn free_chunks(&self) -> usize {
        self.chunks
            .iter()
            .filter(|chunk| chunk.free() == Grains::ALL)
            .count()
    }

    /// **Takes free grains for an image of `image_bytes`**, all or none: the pieces in image order (marked moving), every one
    /// whole grains but the last, or `None` for an image in more than `most_segments` pieces or larger than what the pool has
    /// free now (a move short of room is no move now: nothing is registered for it).
    ///
    /// Whole chunks for whole chunks of the image; what is left over goes into the gaps of chunks already in use, the
    /// smallest that holds it or else the largest first, and only then into a fresh chunk, so the chunks a lend needs whole
    /// stay whole.
    pub(crate) fn take(
        &mut self,
        image_bytes: u64,
        most_segments: u64,
    ) -> Option<Vec<TransferSegmentRepr>> {
        if image_bytes == 0 {
            return None;
        }
        let mut need = image_bytes.div_ceil(MOVE_GRAIN_BYTES);
        let mut whole: Vec<usize> = Vec::new();
        let mut gaps: Vec<(usize, u32, u32)> = Vec::new();
        for (index, chunk) in self.chunks.iter().enumerate() {
            let free = chunk.free();
            if free == Grains::ALL {
                whole.push(index);
            } else {
                gaps.extend(
                    free.runs()
                        .into_iter()
                        .map(|(first, count)| (index, first, count)),
                );
            }
        }
        let mut taken: Vec<(usize, u32, u32)> = Vec::new();
        let mut whole = whole.into_iter();
        while need >= u64::from(CHUNK_GRAINS)
            && let Some(index) = whole.next()
        {
            taken.push((index, 0, CHUNK_GRAINS));
            need -= u64::from(CHUNK_GRAINS);
        }
        gaps.sort_by_key(|(_, _, count)| *count);
        while need > 0 {
            let at = gaps.partition_point(|(_, _, count)| u64::from(*count) < need);
            let (index, first, count) = if at < gaps.len() {
                gaps.remove(at)
            } else if let Some(index) = whole.next() {
                (index, 0, CHUNK_GRAINS)
            } else {
                gaps.pop()?
            };
            let used = u32::try_from(need).map_or(count, |need| need.min(count));
            taken.push((index, first, used));
            need -= u64::from(used);
        }
        if taken.len() as u64 > most_segments {
            return None;
        }
        let mut left = image_bytes;
        let mut pieces = Vec::with_capacity(taken.len());
        for (index, first, count) in taken {
            let chunk = self.chunks.get_mut(index)?;
            let (offset, held) = (
                u64::from(first) * MOVE_GRAIN_BYTES,
                u64::from(count) * MOVE_GRAIN_BYTES,
            );
            chunk.moving = chunk.moving.with(Grains::of(offset, held));
            chunk.readers.retain(|(_, _, part)| part.strong_count() > 0);
            // (a chunk with a free grain has no writer: the one it was lent to let go)
            chunk.writer = None;
            let length = left.min(held);
            left -= length;
            pieces.push(TransferSegmentRepr {
                region: chunk.id,
                offset,
                length,
            });
        }
        Some(pieces)
    }

    /// **The free chunks a lend of `bytes` takes**, each whole, all or none; `None` past `most` chunks. Held only once
    /// [`Self::note_writer`] names their writers.
    pub(crate) fn whole_chunks_for(&self, bytes: u64, most: u64) -> Option<Vec<u64>> {
        let need = bytes.div_ceil(MOVE_CHUNK_BYTES);
        if bytes == 0 || need > most {
            return None;
        }
        let free: Vec<u64> = (self.chunks.iter())
            .filter(|chunk| chunk.free() == Grains::ALL)
            .map(|chunk| chunk.id)
            .take(usize::try_from(need).ok()?)
            .collect();
        (free.len() as u64 == need).then_some(free)
    }

    /// Gives back pieces taken for a move that was not enqueued, or that ended.
    pub(crate) fn untake(&mut self, pieces: &[TransferSegmentRepr]) {
        for piece in pieces {
            if let Some(chunk) = self
                .chunks
                .iter_mut()
                .find(|chunk| chunk.id == piece.region)
            {
                chunk.moving = chunk.moving.without(Grains::of(piece.offset, piece.length));
            }
        }
    }

    /// The next ticket.
    pub(crate) fn ticket(&mut self) -> u64 {
        self.next_ticket = self.next_ticket.wrapping_add(1);
        self.next_ticket
    }

    /// Records a move the backend accepted.
    pub(crate) fn start(
        &mut self,
        ticket: u64,
        handle: u64,
        positions: usize,
        image_bytes: u64,
        pieces: Vec<TransferSegmentRepr>,
        class: MoveClass,
    ) {
        self.live.push(Live {
            ticket,
            handle,
            positions,
            image_bytes,
            pieces,
            slot: None,
            seat_export: None,
            window: None,
            class,
            _held: Vec::new(),
            started: Instant::now(),
        });
    }

    /// Records an import of `class` the backend accepted into `slot`, reading `held` (the image's own parts of the pool,
    /// read in place: nothing here takes them); `window` is where an import window short of the image's end starts (ABI 60), `None` for a whole image
    /// or a chain's last window.
    pub(crate) fn start_import(
        &mut self,
        ticket: u64,
        (slot, class): (u32, MoveClass),
        (positions, image_bytes, window): (usize, u64, Option<u64>),
        held: Vec<Arc<RegionPart>>,
    ) {
        self.live.push(Live {
            ticket,
            handle: 0,
            positions,
            image_bytes,
            pieces: Vec::new(),
            slot: Some(slot),
            seat_export: None,
            window,
            class,
            _held: held,
            started: Instant::now(),
        });
    }

    /// **Where `part` lies in the pool**, its chunk's id and its first byte there; `None` for memory it never handed out.
    pub(crate) fn place_of(&self, part: &Arc<RegionPart>) -> Option<(u64, u64)> {
        self.chunks.iter().find_map(|chunk| {
            // (the reader a writer became holds its whole chunk)
            let written = (chunk.writer.as_ref())
                .is_some_and(|region| part.is_in(region))
                .then_some(0);
            chunk
                .readers
                .iter()
                .find(|(_, _, held)| std::ptr::eq(held.as_ptr(), Arc::as_ptr(part)))
                .map(|(_, offset, _)| *offset)
                .or(written)
                .map(|offset| (chunk.id, offset))
        })
    }

    /// Whether an import into `slot` is in flight.
    pub(crate) fn importing(&self, slot: u32) -> bool {
        self.live.iter().any(|live| live.slot == Some(slot))
    }

    /// **The tickets in flight, in ticket order**, which is the order they were enqueued in (a ticket is the next of
    /// one counter): `finish` removes by `swap_remove`, so the list's own order is not it, and a chain's windows
    /// must be collected in the order they were enqueued.
    pub(crate) fn tickets(&self) -> Vec<u64> {
        let mut tickets: Vec<u64> = self.live.iter().map(|live| live.ticket).collect();
        tickets.sort_unstable();
        tickets
    }

    /// **Whether `ticket` is an import into a seat that an earlier import of the same seat is still in flight for**:
    /// a later window of a chain (ABI 60). It is not collected until the earlier one was: the adapter refuses that
    /// collect `INVALID` before the backend, and the host reads `INVALID` as a ticket nobody knows (the review of
    /// 0582f2261: with the list in `swap_remove` order a chain's second window was collected first, taken as lost,
    /// and its seat left import-pending for good).
    pub(crate) fn waits_for_an_earlier_window(&self, ticket: u64) -> bool {
        self.live
            .iter()
            .find(|live| live.ticket == ticket)
            .and_then(|live| live.slot)
            .is_some_and(|slot| {
                self.live
                    .iter()
                    .any(|other| other.slot == Some(slot) && other.ticket < ticket)
            })
    }

    /// **Ends the move `ticket`**: its chunks are no longer moving (an import's held regions are let go).
    pub(crate) fn finish(&mut self, ticket: u64) -> Option<Ended> {
        let at = self.live.iter().position(|live| live.ticket == ticket)?;
        let live = self.live.swap_remove(at);
        self.untake(&live.pieces);
        Some(Ended {
            handle: live.handle,
            slot: live.slot,
            seat_export: live.seat_export,
            window: live.window,
            positions: live.positions,
            image_bytes: live.image_bytes,
            pieces: live.pieces,
            took: live.started.elapsed(),
            class: live.class,
        })
    }

    /// Notes the reader `part`, from `offset` of the chunk `id`, was handed to.
    pub(crate) fn note_reader(&mut self, id: u64, offset: u64, part: &Arc<RegionPart>) {
        if let Some(chunk) = self.chunks.iter_mut().find(|chunk| chunk.id == id) {
            let grains = Grains::of(offset, part.len());
            chunk.readers.push((grains, offset, Arc::downgrade(part)));
        }
    }

    /// Notes the writer the whole chunk `id` was lent to.
    pub(crate) fn note_writer(&mut self, id: u64, region: &Arc<TransferRegion>) {
        if let Some(chunk) = self.chunks.iter_mut().find(|chunk| chunk.id == id) {
            chunk.writer = Some(Arc::downgrade(region));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// A pool of `count` chunks under ids 1..=count, reserved without memory behind them (the ids alone).
    fn pool_of(count: u64) -> TierMoves {
        let mut moves = TierMoves::default();
        for id in 1..=count {
            moves.chunks.push(Chunk::new(id));
        }
        moves
    }

    /// `(region, offset, length)` of each piece, in MiB.
    fn places(pieces: &[TransferSegmentRepr]) -> Vec<(u64, u64, u64)> {
        (pieces.iter())
            .map(|piece| (piece.region, piece.offset >> 20, piece.length >> 20))
            .collect()
    }

    /// A reader's part of `length` MiB, as the adapter shares it.
    fn part_of(length: u64) -> Arc<RegionPart> {
        let region = TransferRegion::zeroed(length << 20).expect("a region");
        Arc::new(RegionPart::whole(region))
    }

    /// **Images of mixed sizes share the pool, and each gives back its own grains and no other's** (ADR-0052 amendment of
    /// 2026-12-26): beside an image of 600 MiB (two chunks and 88 MiB of a third) one of 100 lies behind it in the third
    /// chunk; one of 3 goes into the smallest gap; the first one's end frees its two chunks whole while its neighbours'
    /// grains stay held; a move that ended (its reader not yet noted) frees what it wrote alone; an image larger than any one
    /// gap takes several; nothing is taken twice, and the last image out leaves every chunk whole.
    ///
    /// **Mutation.** Free a chunk with its first image, take a gap a reader holds, or open a fresh chunk beside a gap that
    /// fits: a row moves.
    #[test]
    fn images_share_chunks_and_give_back_their_own_grains() {
        let mut moves = pool_of(4);
        let note = |moves: &mut TierMoves, pieces: &[TransferSegmentRepr]| {
            moves.untake(pieces);
            (pieces.iter())
                .map(|piece| {
                    let part = part_of(held_in_grains(piece.length) >> 20);
                    moves.note_reader(piece.region, piece.offset, &part);
                    part
                })
                .collect::<Vec<_>>()
        };
        let large = moves.take(600 << 20, 64).expect("a large image");
        assert_eq!(places(&large), vec![(1, 0, 256), (2, 0, 256), (3, 0, 88)]);
        // (100 MiB and a byte: 101 grains, the last nearly empty)
        let middle = moves.take((100 << 20) + 1, 64).expect("a middle image");
        assert_eq!(places(&middle), vec![(3, 88, 100)]);
        assert_eq!(middle[0].length, (100 << 20) + 1);
        assert_eq!(moves.free_chunks(), 1);
        let held_large = note(&mut moves, &large);
        let held_middle = note(&mut moves, &middle);
        assert_eq!(moves.place_of(&held_middle[0]), Some((3, 88 << 20)));
        assert_eq!(moves.place_of(&part_of(1)), None);
        // the smallest gap that fits, not the fresh chunk
        let small = moves.take(3 << 20, 64).expect("a small image");
        assert_eq!(places(&small), vec![(3, 189, 3)]);
        // the first image goes: its two chunks whole, its 88 grains of the third, the neighbours' still held
        drop(held_large);
        assert_eq!(moves.free_chunks(), 3);
        let again = moves.take(80 << 20, 64).expect("an image in the gap");
        assert_eq!(places(&again), vec![(3, 0, 80)]);
        // the small move ends in the middle of the chunk with its neighbours held: its grains alone come back
        moves.untake(&small);
        let next = moves.take(64 << 20, 64).expect("the chunk's end");
        assert_eq!(places(&next), vec![(3, 189, 64)]);
        moves.untake(&next);
        // three whole chunks and the two gaps left of the third: 768 + 67 + 8 MiB
        assert!(moves.take((843 << 20) + 1, 64).is_none());
        assert!(
            moves.take(843 << 20, 4).is_none(),
            "more pieces than a move may name"
        );
        let all = moves.take(843 << 20, 5).expect("every free grain");
        assert_eq!(
            places(&all),
            vec![
                (1, 0, 256),
                (2, 0, 256),
                (4, 0, 256),
                (3, 189, 67),
                (3, 80, 8)
            ]
        );
        assert!(moves.take(1, 64).is_none(), "a grain was taken twice");
        moves.untake(&all);
        moves.untake(&again);
        assert_eq!(moves.free_chunks(), 3);
        drop(held_middle);
        assert_eq!(moves.free_chunks(), 4);
    }

    /// **A lend takes whole chunks alone, and a writer's chunk holds no image beside it**: with an image of 1 MiB in one of
    /// two chunks a lend of two is refused and one of one takes the other; lent, it is no image's until the writer and the
    /// reader it becomes let go, and the reader's place is the chunk's start.
    ///
    /// **Mutation.** Lend a chunk with a held grain, or put an image beside a writer: a row moves.
    #[test]
    fn a_lend_takes_whole_chunks_alone() {
        let mut moves = pool_of(2);
        let image = moves.take(1 << 20, 64).expect("a small image");
        assert_eq!(moves.whole_chunks_for(MOVE_CHUNK_BYTES + 1, 64), None);
        assert_eq!(moves.whole_chunks_for(MOVE_CHUNK_BYTES, 64), Some(vec![2]));
        let mut backend = Arc::new(TransferRegion::zeroed(4096).expect("a region"));
        let writer = tenta_device::plugin::ffi::RegionWriter::lend(&mut backend).expect("lent");
        moves.note_writer(2, writer.region().expect("the writer's region"));
        assert_eq!(moves.whole_chunks_for(1, 64), None);
        assert!(moves.take(256 << 20, 64).is_none());
        let reader = writer.into_shared();
        assert_eq!(moves.place_of(&reader), Some((2, 0)));
        assert_eq!(moves.free_chunks(), 0);
        drop(reader);
        assert_eq!(moves.whole_chunks_for(1, 64), Some(vec![2]));
        moves.untake(&image);
        assert_eq!(moves.whole_chunks_for(2 * MOVE_CHUNK_BYTES, 1), None);
        assert_eq!(
            moves.whole_chunks_for(2 * MOVE_CHUNK_BYTES, 2),
            Some(vec![1, 2])
        );
    }

    /// **A chunk comes back when its reader lets go** (ABI 54): an image of 600 MiB takes two chunks whole and a part of a
    /// third; while a move or a reader holds a grain it is not taken again; once the reader drops it, it is.
    ///
    /// **Mutation.** Count a held chunk as free, or cut the last segment whole: a row below moves.
    #[test]
    fn a_chunk_comes_back_when_its_reader_lets_go() {
        let mut moves = pool_of(4);
        let taken = moves.take(600 << 20, 64).expect("an image that fits");
        assert_eq!(places(&taken), vec![(1, 0, 256), (2, 0, 256), (3, 0, 88)]);
        let ticket = moves.ticket();
        moves.start(
            ticket,
            7,
            1024,
            600 << 20,
            taken.clone(),
            MoveClass::Request,
        );
        // a background move yields: never beside a request's move, never the last one free
        assert!(!moves.admits(MoveClass::Background, 4));
        assert!(moves.admits(MoveClass::Request, 4));
        assert!(moves.moving(7));
        let beside = moves.take(256 << 20, 64).expect("the chunk left");
        assert_eq!(
            places(&beside),
            vec![(4, 0, 256)],
            "a moving grain was taken"
        );
        moves.untake(&beside);
        let ended = moves.finish(ticket).expect("the move");
        assert_eq!((ended.handle, ended.pieces), (7, taken));
        // the reader holds the first grain of chunk 1
        let reader = part_of(1);
        moves.note_reader(1, 0, &reader);
        let reused = moves.take(1, 64).expect("a small image");
        assert_eq!((reused[0].region, reused[0].offset), (1, 1 << 20));
        moves.untake(&reused);
        drop(reader);
        assert_eq!(moves.free_chunks(), 4);
        assert!(moves.take(65 * MOVE_CHUNK_BYTES, 64).is_none());
        assert!(moves.admits(MoveClass::Background, 2));
        assert!(!moves.admits(MoveClass::Background, 1));
    }

    /// **A chain's window never takes the last move while a request's move that is none waits** (AMD's review of
    /// 2026-11-18: the adapter refuses any move past `max_in_flight`, and one chain took every one, starving the exports,
    /// the demotions and another seat's first window): under every bound read (three, four, eight), windows are admitted
    /// until one move is left, which a window is refused and a request's move (an export for room, a whole image's import)
    /// still takes; a background move yields to the windows as to any request's move.
    ///
    /// **Mutation.** Admit a window as a request's move (`in_flight < most`): the last move goes to a window.
    /// **A chain's windows are collected in the order they were enqueued, whatever ended before them** (the review
    /// of 0582f2261): with an export `B` and two windows `W0`, `W1` in flight, `B` ending first leaves the list
    /// `[W1, W0]`; the tickets still come out in ticket order, and `W1` waits while `W0` is in flight.
    ///
    /// **Mutation.** Answer the list's own order: `W1` comes before `W0`.
    #[test]
    fn a_chains_windows_are_collected_in_the_order_they_were_enqueued() {
        let mut moves = pool_of(4);
        let class = MoveClass::Window;
        let (export, first, second) = (moves.ticket(), moves.ticket(), moves.ticket());
        moves.start(export, 7, 64, 1, Vec::new(), class);
        moves.start_import(first, (3, class), (0, 2, Some(0)), Vec::new());
        moves.start_import(second, (3, class), (64, 2, None), Vec::new());
        assert_eq!(moves.tickets(), vec![export, first, second]);
        assert!(moves.finish(export).is_some());
        assert_eq!(
            moves.tickets(),
            vec![first, second],
            "the windows are not in the order they were enqueued"
        );
        assert!(!moves.waits_for_an_earlier_window(first));
        assert!(moves.waits_for_an_earlier_window(second));
        assert!(moves.finish(first).is_some());
        assert!(!moves.waits_for_an_earlier_window(second));
        // an import into another seat waits for nobody, nor does an export
        let (other, again) = (moves.ticket(), moves.ticket());
        moves.start_import(other, (5, class), (64, 2, None), Vec::new());
        moves.start(again, 9, 64, 1, Vec::new(), class);
        assert!(!moves.waits_for_an_earlier_window(other));
        assert!(!moves.waits_for_an_earlier_window(again));
    }

    #[test]
    fn a_chains_window_never_takes_the_last_move() {
        for most in [3_u64, 4, 8] {
            let mut moves = pool_of(0);
            for window in 0..most - 1 {
                assert!(
                    moves.admits(MoveClass::Window, most),
                    "window {window} of {most}"
                );
                let ticket = moves.ticket();
                moves.start_import(
                    ticket,
                    (1, MoveClass::Window),
                    (1024, 64 * MOVE_CHUNK_BYTES, Some(window * MOVE_CHUNK_BYTES)),
                    Vec::new(),
                );
            }
            assert!(
                !moves.admits(MoveClass::Window, most),
                "a window took the last of {most} moves"
            );
            assert!(moves.admits(MoveClass::Request, most));
            assert!(!moves.admits(MoveClass::Background, most));
        }
    }

    /// **A move short of free chunks takes none and the pool grows by none** (owner decision of 2026-11-18: no
    /// registration at run time): with three of four chunks moving, an image of two chunks is no move now, the free chunk
    /// stays free and the pool keeps its four.
    ///
    /// **Mutation.** Take what is free though it falls short (the old `missing` count), or add a chunk for the rest: the
    /// answer is `Some` or the pool holds five.
    #[test]
    fn a_move_short_of_free_chunks_takes_none() {
        let mut moves = pool_of(4);
        let three = moves.take(3 * MOVE_CHUNK_BYTES, 64).expect("three chunks");
        assert_eq!(moves.take(2 * MOVE_CHUNK_BYTES, 64), None);
        assert_eq!(moves.free_chunks(), 1, "the free chunk was taken");
        assert_eq!(moves.registered(), 4 * MOVE_CHUNK_BYTES);
        moves.untake(&three);
        let two = moves.take(2 * MOVE_CHUNK_BYTES, 64).expect("two chunks");
        assert_eq!(places(&two), vec![(1, 0, 256), (2, 0, 256)]);
    }

    /// **A share asks for the whole chunks it holds, and a backend's bound cuts it, said by name**: 600 MiB is two chunks,
    /// never a third past the share; under a bound of one chunk and a half the pool holds one, cut by the registered
    /// bound; a share of nothing asks none.
    ///
    /// **Mutation.** Round the share up, or let the bound pass: a row moves.
    #[test]
    fn a_share_is_its_whole_chunks_under_the_backends_bound() {
        assert_eq!(chunks_for(600 << 20, u64::MAX), (2, None));
        assert_eq!(chunks_for(3 * MOVE_CHUNK_BYTES, u64::MAX), (3, None));
        assert_eq!(
            chunks_for(600 << 20, 3 * MOVE_CHUNK_BYTES / 2),
            (1, Some(MovePoolCut::RegisteredBound))
        );
        assert_eq!(chunks_for(0, u64::MAX), (0, None));
        assert_eq!(MovePoolCut::RegisteredBound.name(), "registered-bound");
    }

    /// **The reservation registers the share's chunks once, touched** (owner decision of 2026-11-18): a share of two chunks
    /// under a bound of one chunk registers that one chunk, every page of it touched, cut by the bound; asked again,
    /// it registers nothing more and answers what it holds; a refused registration ends it, said by name.
    ///
    /// **Mutation.** Reserve again when asked again, or register past the bound: the count of registrations moves.
    #[test]
    fn the_reservation_registers_its_chunks_once() {
        let mut moves = TierMoves::default();
        let mut registered = Vec::new();
        let pool = moves.reserve(2 * MOVE_CHUNK_BYTES, MOVE_CHUNK_BYTES, |region| {
            registered.push(region.len());
            Ok(registered.len() as u64)
        });
        assert_eq!(registered, vec![MOVE_CHUNK_BYTES]);
        assert_eq!(
            (pool.reserved, pool.chunks, pool.cut_by),
            (MOVE_CHUNK_BYTES, 1, Some(MovePoolCut::RegisteredBound))
        );
        let again = moves.reserve(2 * MOVE_CHUNK_BYTES, u64::MAX, |_| {
            panic!("a pool already reserved registered again")
        });
        assert_eq!((again.reserved, again.chunks), (MOVE_CHUNK_BYTES, 1));
        assert_eq!(moves.whole_chunks_for(1, 64), Some(vec![1]));
        let mut refused = TierMoves::default();
        let pool = refused.reserve(MOVE_CHUNK_BYTES, u64::MAX, |_| Err("refused".to_owned()));
        assert_eq!(
            (pool.reserved, pool.cut_by),
            (0, Some(MovePoolCut::Refused))
        );
        assert_eq!(
            TierMoves::default()
                .reserve(0, u64::MAX, |_| Err("refused".to_owned()))
                .chunks,
            0
        );
    }

    /// **A pool the backend lends is its chunks, lent one by one, nothing touched** (ABI 76): a share of three chunks under
    /// a bound of two lends two chunks of [`MOVE_CHUNK_BYTES`], cut by the bound, said `lent`; asked again it lends nothing;
    /// a lend refused once is tried again, and one refused every time cuts the pool with the backend's text.
    ///
    /// **Mutation.** Lend past the bound, or drop the retry: a row moves.
    #[test]
    fn a_lent_pool_is_lent_chunk_by_chunk_under_the_bound() {
        let mut moves = TierMoves::default();
        let mut asked = Vec::new();
        let pool = moves.reserve_lent(3 * MOVE_CHUNK_BYTES, 2 * MOVE_CHUNK_BYTES, |bytes| {
            asked.push(bytes);
            if asked.len() == 1 {
                return Err("busy once".to_owned());
            }
            Ok(asked.len() as u64)
        });
        assert_eq!(asked, vec![MOVE_CHUNK_BYTES; 3]);
        assert_eq!(
            (pool.reserved, pool.chunks, pool.lent, pool.cut_by),
            (
                2 * MOVE_CHUNK_BYTES,
                2,
                true,
                Some(MovePoolCut::RegisteredBound)
            )
        );
        let again = moves.reserve_lent(3 * MOVE_CHUNK_BYTES, u64::MAX, |_| {
            panic!("a pool already reserved lent again")
        });
        assert_eq!((again.chunks, again.lent), (2, true));
        assert_eq!(moves.whole_chunks_for(1, 64), Some(vec![2]));
        let mut refused = TierMoves::default();
        let pool = refused.reserve_lent(MOVE_CHUNK_BYTES, u64::MAX, |_| Err("refused".to_owned()));
        assert_eq!(
            (pool.reserved, pool.cut_by, pool.refused.as_deref()),
            (0, Some(MovePoolCut::Refused), Some("refused"))
        );
    }

    /// **A registration refused a few times is tried again, and only one refused every time cuts the pool, saying why**
    /// (AMD's coordinator, 2026-11-18: a start cut its pool to 20 of 30 GiB `cut_by=refused`, most likely a transient
    /// userptr refusal): a backend that refuses the first chunk twice and then takes it reserves the whole share of two
    /// chunks with no cut (four registrations asked, each a chunk of its own size); one that keeps refusing the second
    /// chunk stops at the first, cut `refused`, with the backend's own text, after the first try and the four retries.
    ///
    /// **Mutation.** Try a refused chunk once (no retry), or drop the refusal's text: a row moves.
    #[test]
    fn a_refused_registration_is_tried_again_and_a_lasting_one_says_why() {
        let mut moves = TierMoves::default();
        let mut asked = 0_usize;
        let mut refusals_left = 2_usize;
        let pool = moves.reserve(2 * MOVE_CHUNK_BYTES, u64::MAX, |region| {
            assert_eq!(region.len(), MOVE_CHUNK_BYTES);
            asked += 1;
            if refusals_left > 0 {
                refusals_left -= 1;
                return Err("BUSY (reason memory: userptr EAGAIN)".to_owned());
            }
            Ok(asked as u64)
        });
        assert_eq!(asked, 4);
        assert_eq!(
            (pool.reserved, pool.chunks, pool.cut_by, pool.refused),
            (2 * MOVE_CHUNK_BYTES, 2, None, None)
        );
        let mut lasting = TierMoves::default();
        let mut tries = 0_usize;
        let pool = lasting.reserve(2 * MOVE_CHUNK_BYTES, u64::MAX, |_| {
            tries += 1;
            if tries == 1 {
                Ok(1)
            } else {
                Err(format!("BUSY try {tries}"))
            }
        });
        assert_eq!(tries, 1 + 1 + REGISTER_RETRY_PAUSES.len());
        assert_eq!(
            (pool.reserved, pool.chunks, pool.cut_by),
            (MOVE_CHUNK_BYTES, 1, Some(MovePoolCut::Refused))
        );
        assert_eq!(pool.refused.as_deref(), Some("BUSY try 6"));
    }

    /// **The memory tier keeps what a cut pool holds less a disk stream's chunks**, and all of its own where the whole share
    /// was reserved.
    #[test]
    fn the_memory_tier_beside_a_cut_pool_keeps_the_pool_less_the_stream() {
        let chunk = MOVE_CHUNK_BYTES;
        assert_eq!(
            memory_budget_beside(5 * chunk, 5 * chunk, 5 * chunk),
            5 * chunk
        );
        assert_eq!(
            memory_budget_beside(4 * chunk, 5 * chunk, 5 * chunk),
            4 * chunk
        );
        assert_eq!(
            memory_budget_beside(4 * chunk, 7 * chunk, 5 * chunk),
            2 * chunk
        );
        assert_eq!(memory_budget_beside(chunk, 7 * chunk, 5 * chunk), 0);
    }

    /// **How long reserving four chunks takes on this machine** (a measurement, not a gate): four chunks of
    /// [`MOVE_CHUNK_BYTES`] touched on [`TOUCH_AHEAD`] threads and handed to a registration that takes them at once, printed.
    /// Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement: allocates and touches 1 GiB"]
    fn reserving_four_chunks_takes() {
        let mut moves = TierMoves::default();
        let mut held = Vec::new();
        let started = Instant::now();
        let pool = moves.reserve(4 * MOVE_CHUNK_BYTES, u64::MAX, |region| {
            held.push(region);
            Ok(held.len() as u64)
        });
        let took = started.elapsed();
        assert_eq!(pool.chunks, 4);
        println!(
            "reserve chunks=4 bytes={} threads={TOUCH_AHEAD} took_ms={:.1} rate_gib_s={:.2}",
            4 * MOVE_CHUNK_BYTES,
            took.as_secs_f64() * 1e3,
            4.0 * MOVE_CHUNK_BYTES as f64 / (1u64 << 30) as f64 / took.as_secs_f64()
        );
    }
}
