// =============================================================================
// File: transfer.rs
// Description: A prefix's transfer image on one card (ABI 28 group 30, ADR-0054): the layout of
//              every attention layer's key then value bytes of a list of physical blocks, and the
//              card's two persistent staging banks of registered user pages that the SDMA queue
//              fills from the cache (an export) or drains into it (an import), bank by bank.
// Example: let (pieces, kv) = image_pieces(&layers, &block_runs(&blocks), (key, value))?;
// =============================================================================

//! **One layout, both engines, both directions.** A transfer image's key/value part is, for each
//! attention layer in order, the key bytes of the prefix's blocks in block order and then their value
//! bytes — the layout the dense engine's parked prefixes already have (`move_prefix`). The block a
//! byte comes from is the handle's (an export) or the seat's freshly mapped one (an import); the
//! image offset depends only on the block's place in the list, so an image exported from one list of
//! physical blocks imports into any other list of the same length. [`image_pieces`] answers that
//! layout as pieces: a range of the image and the place on the card it is the bytes of (a block, a
//! record), in image order, covering the part without a gap; the engine's resolve answers where a
//! place lies when its copies are submitted ([`ResolvedQueue`]), a bank's among them. A block in the host store is addressed at its id in its
//! arena's range, as the card's are, so it is a piece like any other. The layout and the span cut
//! are `tenta-pool-runtime`'s codec since slice 3a-1 (`tenta_pool_runtime::transfer`), which reads
//! where a run lies from this card's resolve ([`image_resolve`]).
//!
//! **The banks** (the async tier-move design's A0, 2026-11-17). An export used to allocate a host
//! buffer of the whole image (GBs) and copy into it with the copy program on the compute queue; the
//! host then read the uncached buffer out a window at a time, about 0.7 GB/s end to end. Each card
//! now keeps [`STREAM_BANKS`] banks of [`STREAM_BANK_BYTES`] of registered user pages
//! (`MemoryKind::UserPagesCoherent`: the card reads and writes them over the link at its rate,
//! mapped uncached on the card, and the host reads and writes them as ordinary cached memory),
//! allocated at the card's first transfer and kept for the engine's life, and its own SDMA queue
//! (`queue::sdma`) that moves the bytes between a bank and the pieces. **The stream through the
//! banks is the shared crate's** (`tenta_pool_runtime::transfer::BankStream`, ADR-0069 item A5):
//! this card supplies the banks, each a region it maps ([`bank_region`]), and a bank's copy as one
//! job of its job table ([`AmdBanks`], [`JobKey::Stream`]). The image is cut in slots of a
//! bank's length; slot `k` is staged in bank `k % 2`:
//!
//! - **an export** fills slots 0 and 1 at the query; a window read waits for its slot's fill and
//!   copies out of the bank, and the read that consumes a slot's last byte starts the fill of slot
//!   `k + 2` into the same bank, so the copy engine fills one bank while the host reads the other;
//! - **an import** writes each window into its slot's bank (after that bank's previous drain is
//!   waited), and the write that completes a slot starts its drain into the seat's blocks, so the host
//!   fills one bank while the copy engine drains the other; the import's settle waits the last drain.
//!
//! **A window that is a registered region's crosses no bank** ([`CardTransfer::land`], the shared
//! `tenta_pool_runtime::transfer::land_export`): where the host's buffer for an export window lies
//! in a region this card maps (its sink lent the image's own span in the move pool's chunks), the
//! window is one job straight from the card into that region ([`LANDING_STREAM`]), waited by the
//! word, and the host copies nothing. Such an export makes no bank and begins no stream.
//!
//! **What orders the copies.** A group 30 call runs between steps: the engine finishes every plan it
//! left on the compute queue before a stream begins, and every other word of the model waits the
//! streams' copies in flight first ([`CardTransfer::settle`], from `settle_in_flight`), so no step
//! reads a block an import is still writing. A bank's copy is a job of the card's table, so a
//! move of blocks is ordered behind it as behind any job (`Jobs::order_before`), with no staging
//! of the queue's own to settle. An export reads frozen blocks no step writes. A stream that
//! answers an error has settled the banks; a wait that fails gives the queue and the banks back
//! (they retire through the card's retention owner once the card is quiescent) and the stream is
//! gone: its later windows are a miss.

use std::io;
use std::time::Duration;

use crate::kernels::deep_store::{AmdDeepQueue, StageHold};
#[cfg(test)]
use crate::kernels::program::{Dispatch, MAX_DISPATCHES};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::sdma::{COPY_BYTES_MOST, COPY_DWORDS, SdmaQueue, copy_linear};
use crate::submit::NativeContext;
use tenta_pool_runtime::{
    ArenaId, BatchAt, CardJobs, CopyOp, CopyQueue, DeviceAddr, DeviceErrors, Failure, Fence,
    FenceState, JobError, JobKey, JobWay, Loc, PoolRefusal, Resolve, Submitted,
};

/// **A card's job table lives in `tenta-pool-runtime`** (slice 3a-0); its answers keep their names
/// here.
pub(crate) use tenta_pool_runtime::{JobProgress, JobState};

/// **The host bytes a card holds for its transfers once it has moved one**: its banks (the SDMA
/// queue's ring and control pages are a few hundred KiB beside them).
pub(crate) const TRANSFER_STAGING_BYTES: u64 = (STREAM_BANKS * STREAM_BANK_BYTES) as u64;

/// How long a bank's copy may take before the transfer is given up (the copy of 64 MiB takes a few
/// milliseconds at the link's rate).
pub(crate) const TRANSFER_WAIT: Duration = Duration::from_secs(60);

/// **Linear copies one SDMA submission carries at most**: 32 KiB of packets, an eighth of the
/// queue's ring ([`crate::queue::sdma::RING_BYTES`]). A part fragmented into single blocks can need
/// more than the ring holds for two slots in flight; a submission that finds the ring full waits
/// the copies before it and asks again ([`Banks::submit`]), so it costs the overlap, never the
/// transfer.
pub(crate) const COPIES_A_SUBMISSION: usize = 1_024;

/// **Submits a copy plan in parts the runner takes** ([`MAX_DISPATCHES`] dispatches each). Every
/// copy touches a range no other copy touches, so the parts need no order between them. The card
/// tests' reference export alone: no served road moves an image by the copy program since group
/// 43's windows went through the banks (ADR-0069 item A5).
#[cfg(test)]
pub(crate) fn submit_in_parts(
    plan: &[Dispatch],
    mut submit: impl FnMut(&[Dispatch]) -> io::Result<()>,
) -> io::Result<()> {
    for part in plan.chunks(MAX_DISPATCHES) {
        submit(part)?;
    }
    Ok(())
}

use tenta_pool_runtime::transfer::{
    BankStream, LANDING_STREAM, STREAM_BANK_BYTES, STREAM_BANKS, StreamBanks,
};

/// Whose word began a card's stream through the banks: the shared stream's own record.
pub(crate) use tenta_pool_runtime::transfer::StreamOf;
/// **The transfer codec is `tenta-pool-runtime`'s** (ADR-0069 step 3, slice 3a-1): its names keep
/// their paths here.
pub(crate) use tenta_pool_runtime::transfer::{
    CopyDirection, HostSpan, ImagePiece, block_runs, clip_pieces, kv_image_bytes, piece_ranges,
};

/// **The most bytes a batch of this card's copy queue carries**: no cap (`CopyQueue::max_batch_bytes`
/// answers it), so the span cut is [`COPY_BYTES_MOST`] alone.
pub(crate) const CARD_MAX_BATCH_BYTES: Option<u64> = None;

/// **Where a card's attention layers' blocks lie, as the codec reads them**: every layer's key arena
/// at `(key va, key bytes)`, then every layer's value arena at `(value va, value bytes)`, the order
/// the pool device declares them in (`ScheduleEngine::kv_block_layout`), and each layer's pair of
/// arenas. A block is `va + block * bytes`, card and store ids alike.
pub(crate) fn image_resolve(
    layers: &[(u64, u64)],
    block_bytes: (usize, usize),
) -> (
    crate::kernels::schedule::AmdResolve,
    Vec<(ArenaId, ArenaId)>,
) {
    image_resolve_beside(layers, block_bytes, &[])
}

/// **[`image_resolve`] with `beside` arenas past the layers'** (`(va, block bytes)` each, ids from twice the layers on):
/// Gemma 4's drafter's arenas, where an image carries its part (ADR-0054 amendment of 2026-12-11).
pub(crate) fn image_resolve_beside(
    layers: &[(u64, u64)],
    (key_block, value_block): (usize, usize),
    beside: &[(u64, u64)],
) -> (
    crate::kernels::schedule::AmdResolve,
    Vec<(ArenaId, ArenaId)>,
) {
    let count = layers.len();
    let vas: Vec<u64> = layers
        .iter()
        .map(|(keys, _)| *keys)
        .chain(layers.iter().map(|(_, values)| *values))
        .chain(beside.iter().map(|(va, _)| *va))
        .collect();
    let bytes: Vec<u64> = std::iter::repeat_n(key_block as u64, count)
        .chain(std::iter::repeat_n(value_block as u64, count))
        .chain(beside.iter().map(|(_, bytes)| *bytes))
        .collect();
    let arenas = (0..count)
        .filter_map(|layer| {
            let key = u32::try_from(layer).ok()?;
            let value = u32::try_from(count + layer).ok()?;
            Some((ArenaId(key), ArenaId(value)))
        })
        .collect();
    (
        crate::kernels::schedule::AmdResolve::new(&vas, &bytes),
        arenas,
    )
}

/// **The pieces of the key/value part of an image of a list of blocks** over the card's layers
/// `(key va, value va)`: the codec's [`tenta_pool_runtime::transfer::image_pieces`] over
/// [`image_resolve`].
///
/// # Errors
/// The codec's refusal, its text and kind AMD's.
pub(crate) fn image_pieces(
    layers: &[(u64, u64)],
    runs: &[(u32, usize)],
    block_bytes: (usize, usize),
) -> io::Result<(Vec<ImagePiece>, usize)> {
    let (resolve, arenas) = image_resolve(layers, block_bytes);
    Ok(tenta_pool_runtime::transfer::image_pieces(
        &resolve,
        &arenas,
        runs,
        block_bytes,
    )?)
}

/// **The copies that move a part's pieces straight between the card and host spans**: the codec's
/// [`tenta_pool_runtime::transfer::span_copies`] at this card's span cut ([`COPY_BYTES_MOST`],
/// [`CARD_MAX_BATCH_BYTES`]), each copy's host side a region (`Loc::Region`), then checked as the
/// SDMA packet the queue will build over the engine's `resolve` and this card's `regions`
/// ([`copy_packet`]), so a copy the card cannot carry, a place the engine does not resolve or a
/// region the card does not map is refused here as before. The copies keep their places: the
/// queue resolves them again at submit ([`ResolvedQueue`]).
///
/// # Errors
/// Pieces out of order or past the spans' bytes, an export that leaves a gap, a place the engine
/// does not resolve, a region this card does not map or a range past it.
pub(crate) fn span_copies(
    pieces: &[ImagePiece],
    spans: &[HostSpan],
    direction: CopyDirection,
    resolve: &dyn Resolve,
    regions: &CardRegions,
) -> io::Result<Vec<CopyOp>> {
    let cut = tenta_pool_runtime::transfer::copy_cut(COPY_BYTES_MOST as u64, CARD_MAX_BATCH_BYTES);
    let copies = tenta_pool_runtime::transfer::span_copies(pieces, spans, direction, cut)?;
    for copy in &copies {
        copy_packet(copy, resolve, regions)?;
    }
    Ok(copies)
}

/// **The regions this card maps** (ABI 54 group 44): a region's id to the address this card's
/// registration of it sits at and its bytes. Filled when a region is registered on the card's model,
/// emptied of it when its registration is given back; a copy's `Loc::Region` resolves through it.
pub(crate) type CardRegions = std::collections::BTreeMap<u64, (u64, u64)>;

/// **The card address of `bytes` at `place`**: a region's byte at this card's registration of it
/// (the whole range inside the region), any other place where the engine's `resolve` says it lies
/// now; `None` for a place neither resolves or a range past its region.
fn resolve_place(
    regions: &CardRegions,
    resolve: &dyn Resolve,
    place: Loc,
    bytes: u64,
) -> Option<u64> {
    match place {
        Loc::Region { region, offset } => {
            let (address, length) = regions.get(&region.0)?;
            offset.checked_add(bytes).filter(|end| end <= length)?;
            address.checked_add(offset)
        }
        place => resolve.resolve(place).map(|at| at.0),
    }
}

/// **The SDMA packet of a copy**, each side resolved to this card's address now
/// ([`resolve_place`]: a region through this card's `regions`, every other place through the
/// engine's `resolve`); a copy naming a place neither resolves, or a range past its region, is
/// refused.
///
/// # Errors
/// A place the card has not resolved, or a copy of no byte or past [`COPY_BYTES_MOST`].
pub(crate) fn copy_packet(
    copy: &CopyOp,
    resolve: &dyn Resolve,
    regions: &CardRegions,
) -> io::Result<[u32; COPY_DWORDS]> {
    match (
        resolve_place(regions, resolve, copy.dst, copy.bytes),
        resolve_place(regions, resolve, copy.src, copy.bytes),
    ) {
        (Some(destination), Some(source))
            if (destination | source) & tenta_pool_runtime::host_copy::DISK_SPACE != 0 =>
        {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a transfer copy names a block of the key/value disk tier, which only the tier's \
                 own queue copies",
            ))
        }
        (Some(destination), Some(source)) => copy_linear(
            destination,
            source,
            usize::try_from(copy.bytes).map_err(io::Error::other)?,
        ),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a transfer copy names a place the card has not resolved",
        )),
    }
}

/// **One batch's packets, in order** ([`copy_packet`] each, laid end to end): what one SDMA
/// submission carries, the old table's `part.iter().flatten()` of the producer's packets.
///
/// # Errors
/// As [`copy_packet`].
pub(crate) fn batch_packets(
    copies: &[CopyOp],
    resolve: &dyn Resolve,
    regions: &CardRegions,
) -> io::Result<Vec<u32>> {
    let mut packets = Vec::with_capacity(copies.len() * COPY_DWORDS);
    for copy in copies {
        packets.extend(copy_packet(copy, resolve, regions)?);
    }
    Ok(packets)
}

/// **Device ranges as the job table holds them.**
pub(crate) fn device_ranges(ranges: &[(u64, u64)]) -> Vec<(DeviceAddr, DeviceAddr)> {
    ranges
        .iter()
        .map(|(start, end)| (DeviceAddr(*start), DeviceAddr(*end)))
        .collect()
}

/// **The job table's refusal as AMD's error**, each text and kind the one the table answered when it
/// was AMD's own.
pub(crate) fn job_error(error: JobError<io::Error>) -> io::Error {
    match error {
        JobError::Queue(error) => error,
        JobError::InFlight(_) => io::Error::new(io::ErrorKind::AlreadyExists, error.to_string()),
        JobError::Stalled(_) => io::Error::new(io::ErrorKind::TimedOut, error.to_string()),
        JobError::PastSubmission { .. } => {
            io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
        }
        JobError::Failed(_) => io::Error::other(error.to_string()),
    }
}

/// **A card's copy queue**: the SDMA queue its transfers run on and the last submission made
/// (waiting it waits every copy before it). The shared job table feeds it
/// through a [`ResolvedQueue`], which lends it the engine's resolve for one call.
#[derive(Debug)]
pub(crate) struct CardQueue {
    /// The SDMA queue, until it is given up ([`tenta_pool_runtime::CopyQueue::lose`]).
    sdma: Option<SdmaQueue>,
    last: Option<u64>,
    /// Whether a submission was refused or a wait failed: what the queue still holds in flight is
    /// unknown, so the queue goes.
    failed: bool,
    /// How the queue was given up, once it was.
    lost: Option<Failure>,
    /// **The regions this card maps**, as its [`CardTransfer`] holds them: what a job's
    /// `Loc::Region` resolves through at submit.
    regions: CardRegions,
}

/// **A card's copy queue for one call, beside the engine's resolve**: what the shared job table
/// feeds (`tenta_pool_runtime::CopyQueue`). A job's copies keep naming their places (a block, a
/// record, a region), never an address, and are resolved here at submit: a region at this card's
/// registration of it, every other place where the engine's pool says it lies now. **Sound because
/// no block or record moves under a job**: every move of blocks is ordered after the jobs that touch
/// them ([`CardTransfer::order_before_block_moves`]), a relocation waits while any job is pending, an
/// exported handle is neither dropped nor spilled, and a seat a move names is held (the book's
/// `admit_not_moving`, the engine's `transfer_holds_seat`); so a place resolves at submit where it
/// resolved at enqueue. The resolve is built from the engine's arenas each call, never kept.
pub(crate) struct ResolvedQueue<'a> {
    queue: &'a mut CardQueue,
    /// **The card's queue over the key/value disk tier**, where its pool has one
    /// ([`crate::kernels::deep_store`]): a submission whose copies name the tier is its, and so are
    /// the fences it answered.
    deep: Option<&'a mut AmdDeepQueue>,
    resolve: &'a dyn Resolve,
}

impl<'a> ResolvedQueue<'a> {
    /// The card's `queue` beside the engine's `resolve`, for this call.
    pub(crate) fn new(queue: &'a mut CardQueue, resolve: &'a dyn Resolve) -> Self {
        Self {
            queue,
            deep: None,
            resolve,
        }
    }

    /// The same beside the card's queue over the disk tier, where it has one.
    #[must_use]
    pub(crate) fn beside(mut self, deep: Option<&'a mut AmdDeepQueue>) -> Self {
        self.deep = deep;
        self
    }
}

impl CardQueue {
    fn open(context: &NativeContext, regions: &CardRegions) -> io::Result<Self> {
        Ok(Self {
            sdma: Some(SdmaQueue::create(context)?),
            last: None,
            failed: false,
            lost: None,
            regions: regions.clone(),
        })
    }

    fn sdma(&self) -> io::Result<&SdmaQueue> {
        self.sdma
            .as_ref()
            .ok_or_else(|| io::Error::other("this card's transfer queue was given up"))
    }

    /// **Submits `packets` as one submission** and answers its index, or `None` when the ring has no
    /// room for it until the engine reads on (nothing was written).
    fn submit_raw(&mut self, packets: &[u32]) -> io::Result<Option<u64>> {
        let sdma = self
            .sdma
            .as_mut()
            .ok_or_else(|| io::Error::other("this card's transfer queue was given up"))?;
        match sdma.submit(packets) {
            Ok(index) => Ok(Some(index)),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn wait(&mut self, index: u64) -> io::Result<()> {
        if let Err(error) = self.sdma().and_then(|sdma| sdma.wait(index, TRANSFER_WAIT)) {
            self.failed = true;
            return Err(error);
        }
        self.waited(index);
        Ok(())
    }

    /// Submission `index` and every one before it are complete.
    fn waited(&mut self, index: u64) {
        if self.last.is_some_and(|last| last <= index) {
            self.last = None;
        }
    }

    fn wait_all(&mut self) -> io::Result<()> {
        match self.last {
            Some(index) => self.wait(index),
            None => Ok(()),
        }
    }

    /// **Zero: no other table shares this ring.** Each model's engine has its own SDMA queue on the
    /// card, and only its own ring answers it `Full`, so a `Full` with no batch of the table's own is
    /// never another table's slot: the table keeps counting its stall, as before the stall rule
    /// (a ring the banks' copies fill after `forget_export`, whose fence nothing waits, is a lost queue
    /// after `stall_is_loss`, never a wait without end).
    pub(crate) const fn batches_held_on_card(&self) -> usize {
        0
    }

    /// **Destroys the queue now**: a certain retirement is [`Failure::MoveFailed`], an uncertain one
    /// [`Failure::DeviceLost`] (whatever its copies named may still be written, ADR-0032).
    fn lose(&mut self) -> Failure {
        if let Some(sdma) = self.sdma.take() {
            self.lost = Some(if sdma.retire() {
                Failure::MoveFailed
            } else {
                Failure::DeviceLost
            });
        }
        self.lost.unwrap_or(Failure::DeviceLost)
    }
}

impl DeviceErrors for ResolvedQueue<'_> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        crate::kernels::schedule::pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        crate::kernels::schedule::io_ordinary_busy(error)
    }

    /// AMD's error as it is: its plugin classifies the card's own error.
    fn torn(error: io::Error) -> io::Error {
        error
    }
}

/// **The card resolves the regions it maps, the engine everything else** ([`resolve_place`]).
impl Resolve for ResolvedQueue<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.resolve.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        resolve_place(&self.queue.regions, self.resolve, place, 1).map(DeviceAddr)
    }
}

/// **A job's copies go through the card's copy queue**, so the queue's last submission names them
/// too: waiting it ([`CardTransfer::settle`]) waits the jobs' copies as well as the banks'. AMD
/// answers today's feeding: no batch done at its submission, no cap on the batches in flight (the
/// ring's room) or on a batch's bytes, [`TRANSFER_WAIT`], the banks as the staging.
impl CopyQueue for ResolvedQueue<'_> {
    fn copy_bytes_most(&self) -> u64 {
        COPY_BYTES_MOST as u64
    }

    fn copies_a_submission(&self) -> usize {
        COPIES_A_SUBMISSION
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    /// The same figure at every point and in both directions: no cap.
    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        CARD_MAX_BATCH_BYTES
    }

    /// The card queue's own ([`CardQueue::batches_held_on_card`]) and the disk tier's queue's.
    fn batches_held_on_card(&self) -> usize {
        self.queue.batches_held_on_card() + self.deep.as_ref().map_or(0, |deep| deep.batches_held())
    }

    /// The engine finishes its compute work before it enqueues a move (`finish_pending` and
    /// `wait_behind`, `kernels/schedule/snapshot.rs`) until the transfer engine's words move (3a-4).
    fn after_compute(&mut self) -> io::Result<()> {
        Ok(())
    }

    /// **The raw SDMA submit of one batch**: each copy's packet ([`copy_packet`]) in order, its
    /// places resolved now, one submission; a full ring answers `Full`, a refusal marks the queue
    /// failed.
    ///
    /// **A submission whose copies name the key/value disk tier is the tier's queue's**
    /// ([`AmdDeepQueue::takes`]): a sink's or a rise's, copied by the host between the store's pages
    /// and the tier's file, its fence marked as that queue's.
    fn try_submit(&mut self, copies: &[CopyOp]) -> io::Result<Submitted> {
        if let Some(deep) = self.deep.as_mut()
            && deep.takes(copies)?
        {
            return deep.try_submit(copies);
        }
        let packets = batch_packets(copies, self.resolve, &self.queue.regions)?;
        match self.queue.submit_raw(&packets) {
            Ok(Some(index)) => {
                self.queue.last = Some(index);
                Ok(Submitted::At(Fence(index)))
            }
            Ok(None) => Ok(Submitted::Full),
            Err(error) => {
                self.queue.failed = true;
                Err(error)
            }
        }
    }

    /// A queue that cannot read its fence has failed; the kind is its retirement's
    /// ([`Self::lose`]).
    fn poll(&mut self, fence: Fence) -> FenceState {
        if tenta_pool_runtime::deep_queue::is_deep(fence) {
            return self
                .deep
                .as_mut()
                .map_or(FenceState::Failed(Failure::MoveFailed), |deep| {
                    deep.poll(fence)
                });
        }
        match self.queue.sdma().and_then(|sdma| sdma.completed(fence.0)) {
            Ok(true) => {
                self.queue.waited(fence.0);
                FenceState::Done
            }
            Ok(false) => FenceState::Pending,
            Err(_) => {
                self.queue.failed = true;
                FenceState::Failed(Failure::MoveFailed)
            }
        }
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> io::Result<()> {
        if tenta_pool_runtime::deep_queue::is_deep(fence) {
            return match self.deep.as_mut() {
                Some(deep) => deep.wait(fence, timeout),
                None => Err(io::Error::other(
                    "a fence of the key/value disk tier's queue on a card that has none",
                )),
            };
        }
        let waited = self
            .queue
            .sdma()
            .and_then(|sdma| sdma.wait(fence.0, timeout));
        match waited {
            Ok(()) => self.queue.waited(fence.0),
            Err(_) => self.queue.failed = true,
        }
        waited
    }

    fn stall_is_loss(&self) -> Duration {
        TRANSFER_WAIT
    }

    /// The card queue's own ([`CardQueue::lose`]), and the disk tier's queue with it where that
    /// one failed or holds a batch ([`AmdDeepQueue::lose`]): the table that asks fails
    /// every job, so no copy of either queue may still run. The answer is the worse of the two.
    fn lose(&mut self) -> Failure {
        let card = self.queue.lose();
        match self.deep.as_mut().and_then(|deep| deep.lose()) {
            Some(Failure::DeviceLost) => Failure::DeviceLost,
            _ => card,
        }
    }

    /// **No staging outside the table**: the banks' copies are jobs of it ([`JobKey::Stream`]),
    /// ordered as every job. Refused once the queue was given up without a certain retirement.
    fn settle_staging(&mut self) -> io::Result<()> {
        if self.queue.lost == Some(Failure::DeviceLost) {
            return Err(io::Error::other(
                "a transfer queue was lost without a certain retirement: no block moves",
            ));
        }
        Ok(())
    }
}

/// AMD's answers to the shared job table's refusals: the texts and kinds the table answered when it
/// was AMD's own ([`job_error`]), and the plain error of a queue lost uncertainly (the plugin fences
/// the model by it).
impl tenta_pool_runtime::JobQueue for ResolvedQueue<'_> {
    fn job_refused(error: JobError<io::Error>) -> io::Error {
        job_error(error)
    }

    fn lost(detail: String) -> io::Error {
        io::Error::other(detail)
    }
}

/// The region ids this card's banks are registered under, from the top of the ids down: the
/// book numbers a model's regions up from one ([`tenta_pool_runtime::transfer::Book`]), so the two
/// never meet.
const fn bank_region(bank: usize) -> u64 {
    u64::MAX - bank as u64
}

/// **The copies of a slot between its bank and the slot's pieces** (`pieces` cut to the slot, the
/// slot `bytes` long from its bank's first byte): the codec's span cut against the bank's region,
/// as a move straight to a host region.
fn bank_copies(
    bank: usize,
    pieces: &[ImagePiece],
    bytes: usize,
    direction: CopyDirection,
    resolve: &dyn Resolve,
    regions: &CardRegions,
) -> io::Result<Vec<CopyOp>> {
    let spans = [HostSpan {
        region: tenta_pool_runtime::HostRegionId(bank_region(bank)),
        offset: 0,
        bytes,
    }];
    span_copies(pieces, &spans, direction, resolve, regions)
}

/// **This card's banks and its job table, as the shared stream asks them**
/// ([`tenta_pool_runtime::transfer::StreamBanks`]): a bank is a region the card maps
/// ([`bank_region`]), a bank's copy the job [`JobKey::Stream`] of the slot's pieces against that
/// region (the codec's span cut, as a move straight to a host region), its places resolved through
/// the engine's `resolve` when the table submits it.
struct AmdBanks<'a> {
    queue: &'a mut CardQueue,
    deep: Option<&'a mut AmdDeepQueue>,
    jobs: &'a mut CardJobs,
    banks: &'a [MemoryBuffer],
    regions: &'a CardRegions,
    resolve: &'a dyn Resolve,
}

impl AmdBanks<'_> {
    fn bank(&self, bank: usize) -> io::Result<&MemoryBuffer> {
        self.banks
            .get(bank)
            .ok_or_else(|| io::Error::other("a transfer bank that is not there"))
    }

    /// Waits the stream job `key` by the table's stall rule, at most [`TRANSFER_WAIT`]: done and
    /// retired, or an error with the job as it stands.
    fn wait_stream(&mut self, key: u64) -> io::Result<()> {
        let key = JobKey::Stream(key);
        let mut queue =
            ResolvedQueue::new(self.queue, self.resolve).beside(self.deep.as_deref_mut());
        let deadline = std::time::Instant::now() + TRANSFER_WAIT;
        let state = self
            .jobs
            .wait(&mut queue, key, deadline)
            .map(|progress| progress.state);
        match state {
            Some(JobState::Done) => {
                let _ = self.jobs.retire(&mut queue, key);
                Ok(())
            }
            Some(JobState::Pending) => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "a transfer bank's copy did not complete",
            )),
            _ => Err(io::Error::other("a transfer bank's copy failed")),
        }
    }
}

impl StreamBanks for AmdBanks<'_> {
    fn bank_bytes(&self) -> usize {
        STREAM_BANK_BYTES
    }

    fn settle(&mut self) -> io::Result<()> {
        let mut queue =
            ResolvedQueue::new(self.queue, self.resolve).beside(self.deep.as_deref_mut());
        // (a landing's job among them: the word that enqueued it waited it, so none is left
        // unless that wait was refused)
        for key in 0..=LANDING_STREAM {
            // (fed no further, its copies in flight waited, forgotten; a wait that fails gives
            // the queue up inside the table)
            let _ = self.jobs.abandon(&mut queue, JobKey::Stream(key));
        }
        if self.jobs.uncertain() || self.queue.lost.is_some() {
            return Err(io::Error::other(
                "the transfer queue was given up under a bank's copy",
            ));
        }
        Ok(())
    }

    fn enqueue(
        &mut self,
        bank: usize,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        bytes: usize,
    ) -> io::Result<()> {
        let copies = bank_copies(bank, pieces, bytes, direction, self.resolve, self.regions)?;
        let touches = piece_ranges(self.resolve, pieces)?;
        self.jobs.enqueue(
            &mut ResolvedQueue::new(self.queue, self.resolve).beside(self.deep.as_deref_mut()),
            BatchAt::Elsewhere,
            JobKey::Stream(bank as u64),
            direction,
            copies,
            touches,
        )
    }

    fn wait(&mut self, bank: usize) -> io::Result<()> {
        self.wait_stream(bank as u64)
    }

    /// The window's copies are the codec's span cut against the region, either way, as a group
    /// 44 move's ([`span_copies`]: a region this card does not map or a range past it is refused
    /// there, nothing enqueued); a job that does not end `Done` is abandoned before this answers, its
    /// copies in flight waited.
    fn land(
        &mut self,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        span: HostSpan,
    ) -> io::Result<()> {
        let copies = span_copies(pieces, &[span], direction, self.resolve, self.regions)?;
        let touches = piece_ranges(self.resolve, pieces)?;
        self.jobs.enqueue(
            &mut ResolvedQueue::new(self.queue, self.resolve).beside(self.deep.as_deref_mut()),
            BatchAt::Elsewhere,
            JobKey::Stream(LANDING_STREAM),
            direction,
            copies,
            touches,
        )?;
        let landed = self.wait_stream(LANDING_STREAM);
        if landed.is_err() {
            let mut queue =
                ResolvedQueue::new(self.queue, self.resolve).beside(self.deep.as_deref_mut());
            let _ = self
                .jobs
                .abandon(&mut queue, JobKey::Stream(LANDING_STREAM));
        }
        landed
    }

    fn read(&mut self, bank: usize, at: usize, into: &mut [u8]) -> io::Result<()> {
        self.bank(bank)?.shared_pages()?.read(at, into)
    }

    fn write(&mut self, bank: usize, at: usize, from: &[u8]) -> io::Result<()> {
        self.bank(bank)?.shared_pages()?.write(at, from)
    }
}

/// **A card's transfer staging**: the copy queue (made at the first transfer, kept), the banks
/// (made at the first windowed transfer, kept), the stream through the banks in progress, at most
/// one, and the jobs straight to and from registered regions.
#[derive(Debug, Default)]
pub(crate) struct CardTransfer {
    queue: Option<CardQueue>,
    banks: Vec<MemoryBuffer>,
    stream: Option<BankStream>,
    /// **The card's jobs** (the shared table and whether the queue was lost uncertainly,
    /// `tenta_pool_runtime::CardJobs`): every job function below is the crate's over this card's
    /// queue lent for the call; what is AMD's own around them is the banks ([`Self::after_loss`]).
    jobs: CardJobs,
    /// **What a queue whose retirement was uncertain left** (ADR-0032, A0's open L3): its banks,
    /// held and never handed out again; the caller holds the blocks, pages and regions its copies
    /// named. Set once, for the engine's life.
    held: Vec<MemoryBuffer>,
    /// **The regions this card maps** (ABI 54 group 44, [`CardRegions`]), copied into the queue
    /// whenever it is made and kept in step with it.
    regions: CardRegions,
    /// **The card's queue over the key/value disk tier** ([`crate::kernels::deep_store`]), on a
    /// pool whose table has deep slots: lent beside the SDMA queue to every call of the job table.
    deep: Option<AmdDeepQueue>,
    /// **The pool's stage window** (decision 8), where its cut left one: held with the tier,
    /// dropped after its queue.
    stage: Option<StageHold>,
}

impl CardTransfer {
    /// **This card's pool has a disk tier below its host store**: `deep` carries the copies of its
    /// sinks and rises from now on, under the card's one job table, and the tier keeps the
    /// pool's stage window `stage` where its cut left one (decision 8).
    pub(crate) fn hold_deep_store(
        &mut self,
        deep: AmdDeepQueue,
        stage: Option<crate::kernels::deep_store::StageWindow>,
    ) {
        self.deep = Some(deep);
        self.stage = stage.map(StageHold::of);
    }

    /// The pool's stage window, where its tier holds one.
    pub(crate) fn stage_window(&self) -> Option<&crate::kernels::deep_store::StageWindow> {
        self.stage.as_ref().map(StageHold::window)
    }

    /// What a staged pass of `layers` attention layers reads the tier with
    /// ([`StageHold::reads`]).
    ///
    /// # Errors
    /// A card with no tier or no window, or the tier's refusal.
    pub(crate) fn stage_reads(
        &self,
        layers: usize,
    ) -> io::Result<tenta_pool_runtime::stage_reads::StageReads> {
        let deep = self
            .deep
            .as_ref()
            .ok_or_else(|| io::Error::other("a staged pass on a card with no disk tier"))?;
        self.stage
            .as_ref()
            .ok_or_else(|| io::Error::other("a staged pass on a tier that holds no window"))?
            .reads(deep, layers)
    }

    /// **Ends the disk tier's queue**: its copy thread is joined (every piece of work not begun
    /// skipped), so nothing reads or writes the store's pages after this. The engine calls it
    /// before its arenas go.
    pub(crate) fn end_deep_store(&mut self) {
        self.deep = None;
        self.stage = None;
    }

    /// The block ids on the disk tier and one block's bytes in each arena, on a card with one.
    pub(crate) fn deep_geometry(
        &self,
    ) -> Option<std::sync::Arc<tenta_pool_runtime::KvDiskGeometry>> {
        self.deep
            .as_ref()
            .map(|deep| std::sync::Arc::clone(deep.geometry()))
    }

    /// **Whether `copies` are the disk tier's queue's** ([`AmdDeepQueue::takes`]), `false` on a card
    /// with no tier: such copies are no SDMA packets and are not checked as ones.
    ///
    /// # Errors
    /// A submission whose copies are part the tier's and part not.
    pub(crate) fn deep_takes(&self, copies: &[CopyOp]) -> io::Result<bool> {
        self.deep
            .as_ref()
            .map_or(Ok(false), |deep| deep.takes(copies))
    }

    /// Whether the disk tier's queue was given up: the pool plans no sink onto it
    /// (`SpillQueue::deep_lost`) and [`Self::deep_takes`] refuses every job of the tier's.
    pub(crate) fn deep_lost(&self) -> bool {
        self.deep.as_ref().is_some_and(AmdDeepQueue::is_lost)
    }

    /// **The card's queues for one call**, beside the engine's `resolve` ([`ResolvedQueue`]): what
    /// the pool device submits through, polls and waits, the same the job table feeds. `None`
    /// before [`Self::prepare_queue`] made the card's queue or after it was given up.
    pub(crate) fn lent<'a>(&'a mut self, resolve: &'a dyn Resolve) -> Option<ResolvedQueue<'a>> {
        let queue = self.queue.as_mut()?;
        Some(ResolvedQueue::new(queue, resolve).beside(self.deep.as_mut()))
    }

    /// **Region `id` is registered on this card** at `address`, `bytes` long: a job's copies naming
    /// it resolve there.
    pub(crate) fn hold_region(&mut self, id: u64, address: u64, bytes: u64) {
        self.regions.insert(id, (address, bytes));
        if let Some(queue) = self.queue.as_mut() {
            queue.regions.insert(id, (address, bytes));
        }
    }

    /// **Region `id`'s registration on this card is given back**: no later copy resolves it.
    pub(crate) fn drop_region(&mut self, id: u64) {
        self.regions.remove(&id);
        if let Some(queue) = self.queue.as_mut() {
            queue.regions.remove(&id);
        }
    }

    /// The regions this card maps.
    pub(crate) const fn regions(&self) -> &CardRegions {
        &self.regions
    }

    /// Whether this card has a copy queue: one with none holds no job to move.
    pub(crate) const fn has_queue(&self) -> bool {
        self.queue.is_some()
    }

    /// **Begins a stream over `pieces`**, which lie in a part of `bytes`
    /// ([`tenta_pool_runtime::transfer::BankStream::begin`]): the queue and banks are made if this
    /// card has none, whatever a stream before it left on the banks is settled, and an export
    /// starts filling its first two slots, its places resolved through `resolve` (the engine's)
    /// when the table submits them. The caller has finished every plan on the compute queue that
    /// writes the pieces.
    ///
    /// # Errors
    ///
    /// Pieces out of order or past the part, an export whose pieces leave a gap, a queue or banks
    /// the system refuses (the caller's miss), or a copy the engine refuses.
    pub(crate) fn begin(
        &mut self,
        context: &NativeContext,
        (direction, of): (CopyDirection, StreamOf),
        pieces: &[ImagePiece],
        bytes: usize,
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        self.stream = None;
        self.prepare(context)?;
        let stream = self.with_banks(resolve, |banks| {
            BankStream::begin(banks, (direction, of), pieces.to_vec(), bytes)
        })?;
        if self.queue.is_none() {
            // (given up inside the table under the stream's first fills)
            return Err(io::Error::other(
                "the transfer queue was given up under a bank's copy",
            ));
        }
        self.stream = Some(stream);
        Ok(())
    }

    /// **Makes this card's queue and banks if it has none**, moving nothing: what every card of a
    /// model asks before any card maps a seat for a windowed import, so a queue or pages the system
    /// refuses are a miss with nothing moved.
    ///
    /// # Errors
    ///
    /// A card whose queue was lost uncertainly, or the queue's or the pages' refusal.
    pub(crate) fn prepare(&mut self, context: &NativeContext) -> io::Result<()> {
        self.prepare_queue(context)?;
        while self.banks.len() < STREAM_BANKS {
            // the lock is a hint, never a gate (unlocked pages cost time, never a bit)
            let (page, _locked) = MemoryBuffer::allocate_user_pages(
                context,
                STREAM_BANK_BYTES as u64,
                MemoryKind::UserPagesCoherent,
            )?;
            // a bank is a region this card maps: its copies resolve as a host region's do
            self.hold_region(
                bank_region(self.banks.len()),
                page.va(),
                STREAM_BANK_BYTES as u64,
            );
            self.banks.push(page);
        }
        Ok(())
    }

    /// **Makes this card's copy queue if it has none**: what a job straight to a region needs, and
    /// no bank.
    ///
    /// # Errors
    ///
    /// A card whose queue was lost uncertainly, or the queue's refusal.
    pub(crate) fn prepare_queue(&mut self, context: &NativeContext) -> io::Result<()> {
        if self.jobs.uncertain() {
            return Err(io::Error::other(
                "this card's transfer queue was lost without a certain retirement",
            ));
        }
        if self.queue.is_none() {
            self.queue = Some(CardQueue::open(context, &self.regions)?);
        }
        Ok(())
    }

    /// **The bytes `[at, at + span.bytes)` of an export's part of `bytes`, copied by this card
    /// straight into `span`** ([`tenta_pool_runtime::transfer::land_export`]): the queue is made
    /// if this card has none (the caller asks [`Self::prepare_queue`] first where a queue it
    /// cannot have is its miss), no bank is, and a stream in progress on the banks is left as it is.
    /// The caller has finished every plan on the compute queue that writes the pieces.
    ///
    /// # Errors
    ///
    /// A queue the system refuses, a span past the part, a region this card does not map, or a
    /// copy that failed (nothing of it is in flight; [`Self::uncertain`] says whether the queue
    /// went without a certain retirement, and the caller then holds the region).
    pub(crate) fn land(
        &mut self,
        context: &NativeContext,
        pieces: &[ImagePiece],
        bytes: usize,
        at: usize,
        span: HostSpan,
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        self.prepare_queue(context)?;
        self.with_banks(resolve, |banks| {
            tenta_pool_runtime::transfer::land_export(banks, pieces, bytes, at, span)
        })
    }

    /// **The part's bytes `[at, at + into.len())` of the export in progress**
    /// ([`tenta_pool_runtime::transfer::BankStream::read`]): each slot's fill waited, copied out of
    /// its bank, the next fill of a bank started once its slot is read.
    ///
    /// # Errors
    ///
    /// No export in progress, a range past the part, or a copy that failed (the stream is gone).
    pub(crate) fn read(
        &mut self,
        at: usize,
        into: &mut [u8],
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        self.streamed(resolve, |stream, banks| stream.read(banks, at, into))
    }

    /// **Writes `from` at `at` of the import in progress**, in order
    /// ([`tenta_pool_runtime::transfer::BankStream::write`]): each slot's bank is waited free of
    /// its previous drain before the host writes it, and a slot written to its end is drained
    /// into its pieces.
    ///
    /// # Errors
    ///
    /// No import in progress, a write out of order or past the part, or a copy that failed (the
    /// stream is gone).
    pub(crate) fn write(
        &mut self,
        at: usize,
        from: &[u8],
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        self.streamed(resolve, |stream, banks| stream.write(banks, at, from))
    }

    /// **Completes the import in progress**: every byte of the part was written and drained, and
    /// the last drains are waited. The stream ends either way.
    ///
    /// # Errors
    ///
    /// No import in progress, a part not wholly written, or a copy that failed.
    pub(crate) fn finish(&mut self, resolve: &dyn Resolve) -> io::Result<()> {
        let stream = self
            .stream
            .take()
            .ok_or_else(|| io::Error::other("no transfer is in progress on this card"))?;
        self.with_banks(resolve, |banks| stream.finish(banks))
    }

    /// **Waits every copy in flight on the queue**, the stream and the jobs kept. A wait that fails
    /// gives the queue up ([`Self::lose_queue`]).
    pub(crate) fn settle(&mut self) {
        let settled = match self.queue.as_mut() {
            Some(queue) => queue.wait_all(),
            None => return,
        };
        // (the jobs, a bank's among them, count what the wait covered at their next advance)
        if settled.is_err() {
            self.lose_queue();
        }
    }

    /// **Ends the stream in progress**, the banks' copies waited first
    /// ([`tenta_pool_runtime::transfer::StreamBanks::settle`]; every other job is left running);
    /// the banks and the jobs stay.
    pub(crate) fn end(&mut self, resolve: &dyn Resolve) {
        self.stream = None;
        if self.queue.is_some() {
            // (a settle that fails gave the queue up, which `with_banks` has seen to)
            let _ = self.with_banks(resolve, |banks| banks.settle());
        }
    }

    /// **Forgets the export through the banks in progress without waiting its fills**: a move
    /// straight to a region replaces it (ABI 54). Its copies read frozen blocks into the banks
    /// alone, jobs a block move is ordered behind as behind any, and the next stream settles
    /// them before it touches a bank ([`Self::begin`]).
    pub(crate) fn forget_export(&mut self) {
        if self.direction() == Some(CopyDirection::Out) {
            self.stream = None;
        }
    }

    /// The direction of the stream in progress, if there is one.
    pub(crate) fn direction(&self) -> Option<CopyDirection> {
        self.stream.as_ref().map(BankStream::direction)
    }

    /// Whether the stream in progress moves exactly `pieces` in `direction`
    /// ([`BankStream::carries`]).
    pub(crate) fn carries(&self, direction: CopyDirection, pieces: &[ImagePiece]) -> bool {
        self.stream
            .as_ref()
            .is_some_and(|stream| stream.carries(direction, pieces))
    }

    /// **Whose word began the stream in progress**, if there is one: a prefix image's and a seat
    /// image's windows go through the same two banks, and a window of one never reads or writes
    /// the other's stream.
    pub(crate) fn stream_of(&self) -> Option<StreamOf> {
        self.stream.as_ref().map(BankStream::of)
    }

    /// **Orders a move of the blocks at `moved` (device ranges) after every copy that names them**:
    /// the banks' stream waited, and every job whose copies touch them run to its end (a spill or a
    /// relocation would otherwise move a block a copy still reads or writes), its places resolved
    /// through `resolve`; a job that touches none of them keeps running beside the move. A failure
    /// gives the queue up.
    ///
    /// # Errors
    ///
    /// A card whose queue was lost without a certain retirement (now or before): its copies may still
    /// write anything they named, so no block may move or be freed (A1 review M1); the caller refuses
    /// the word, which fences the model.
    pub(crate) fn order_before_block_moves(
        &mut self,
        moved: &[(u64, u64)],
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        // the banks waited first (the queue's staging), then every touching job drained
        let moved = device_ranges(moved);
        let ordered = match self.queue.as_mut() {
            Some(queue) => self.jobs.order_before_block_moves(
                &mut ResolvedQueue::new(queue, resolve).beside(self.deep.as_mut()),
                &moved,
            ),
            None if self.jobs.uncertain() => {
                Err(io::Error::other(self.jobs.lost_detail("no block moves")))
            }
            None => Ok(()),
        };
        self.after_loss();
        ordered
    }

    /// Whether no job of this card has a copy pending.
    pub(crate) fn jobs_idle(&self) -> bool {
        self.jobs.jobs_idle()
    }

    /// **Whether no job of a move has a copy pending**: every job but a bank's
    /// ([`JobKey::Stream`]). A bank's copy names the blocks and its bank, never a region the host
    /// registered, so a region's registration does not wait on it (its copies in flight are waited
    /// by [`Self::settle`], as an export's forgotten fills always were).
    pub(crate) fn moves_idle(&self) -> bool {
        self.jobs
            .jobs()
            .iter()
            .all(|job| matches!(job.key(), JobKey::Stream(_)) || job.state() != JobState::Pending)
    }

    // ---- jobs straight between the card and registered regions (ABI 54 group 44) ----------------

    /// **Enqueues a job of `copies` under `ticket`, going `toward` the card (an import) or the host
    /// (an export),** and feeds what the ring takes now, its places resolved through `resolve`: the
    /// queue is made if this card has none. Nothing of the job runs when this refuses.
    ///
    /// # Errors
    ///
    /// A ticket in flight on this card, a queue the system refuses, or a card whose queue was lost
    /// uncertainly.
    pub(crate) fn enqueue_job(
        &mut self,
        context: &NativeContext,
        ticket: u64,
        toward: CopyDirection,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        self.prepare_queue(context)?;
        self.enqueue(ticket, Some(toward), copies, touches, resolve)
    }

    /// The crate's enqueue over this card's queue (made by the caller), the banks settled where the
    /// queue was given up meanwhile.
    fn enqueue(
        &mut self,
        key: impl Into<JobKey>,
        way: impl Into<JobWay>,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        let queue = self
            .queue
            .as_mut()
            .ok_or_else(|| io::Error::other("this card has no transfer queue"))?;
        let enqueued = self.jobs.enqueue(
            &mut ResolvedQueue::new(queue, resolve).beside(self.deep.as_mut()),
            BatchAt::Elsewhere,
            key,
            way,
            copies,
            touches,
        );
        self.after_loss();
        enqueued
    }

    /// **Moves every job on without waiting** (each completion read once, what the ring takes
    /// submitted, its places resolved through `resolve`, the engine's pool now): what a poll and
    /// any other word of the model does. The engine's spills are fed first (`Jobs::advance`: a
    /// step's room waits on them, a host move does not). A queue that fails is given up and every
    /// job fails.
    pub(crate) fn advance(&mut self, resolve: &dyn Resolve) {
        let Some(queue) = self.queue.as_mut() else {
            return;
        };
        // (AMD states one batch figure at every point of a word)
        self.jobs.advance(
            &mut ResolvedQueue::new(queue, resolve).beside(self.deep.as_mut()),
            BatchAt::Elsewhere,
        );
        self.after_loss();
    }

    /// **Whether a host job of this card has copies pending** (an import or export of group 44): an
    /// engine job enqueued now runs behind the copies already in the queue's ring.
    pub(crate) fn host_jobs_pending(&self) -> bool {
        self.jobs.host_jobs_pending()
    }

    /// `ticket`'s state and bytes moved, `None` for no such job on this card.
    pub(crate) fn job(&self, ticket: u64) -> Option<JobProgress> {
        self.jobs.job(ticket)
    }

    /// Stops feeding `ticket`'s copies; `false` for no such job on this card.
    pub(crate) fn cancel_job(&mut self, ticket: u64) -> bool {
        self.jobs.cancel(ticket)
    }

    /// **Removes `ticket`'s job once nothing of it is in flight**, answering its last progress
    /// (kept, `Pending`, while copies are in flight); `None` for no such job. The jobs are moved on
    /// first ([`Self::advance`] through `resolve`).
    pub(crate) fn retire_job(&mut self, ticket: u64, resolve: &dyn Resolve) -> Option<JobProgress> {
        self.advance(resolve);
        self.jobs.jobs_mut().retire(ticket)
    }

    /// **Ends `ticket`'s job now**: no more of it is fed, every copy in flight on the queue is
    /// waited (the queue given up if a wait fails), and the job is removed. What a rollback does
    /// before the blocks the job wrote go back. `false` for no such job.
    pub(crate) fn abandon_job(&mut self, ticket: u64, resolve: &dyn Resolve) -> bool {
        if !self.jobs.cancel(ticket) {
            return false;
        }
        self.settle();
        // what the wait covered is counted, and the job, with nothing in flight, goes
        self.advance(resolve);
        let _ = self.jobs.jobs_mut().retire(ticket);
        true
    }

    // ---- the engine's own jobs (a spill of seats' blocks to the host store) --------------------

    /// **Enqueues the engine's job `id` of `copies` going `way`** ([`JobKey::Engine`]; a spill to
    /// the host, a fill to the card, `None` both ways, a sink or a rise the disk tier's) and feeds
    /// what the ring takes now through `resolve`, the queue made if this card has none. Nothing of
    /// the job runs when this refuses.
    ///
    /// # Errors
    ///
    /// An id in flight, a queue the system refuses, or a card whose queue was lost uncertainly.
    pub(crate) fn enqueue_engine_job(
        &mut self,
        context: &NativeContext,
        id: u64,
        way: JobWay,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
        resolve: &dyn Resolve,
    ) -> io::Result<()> {
        if self.jobs.uncertain() {
            return Err(io::Error::other(
                self.jobs.lost_detail("no job is enqueued"),
            ));
        }
        self.prepare_queue(context)?;
        self.enqueue(JobKey::Engine(id), way, copies, touches, resolve)
    }

    /// The engine's job `id`'s state and bytes moved, `None` for no such job on this card.
    pub(crate) fn engine_job(&self, id: u64) -> Option<JobProgress> {
        self.jobs.job(JobKey::Engine(id))
    }

    /// **Removes the engine's job `id` once nothing of it is in flight** ([`Self::retire_job`]).
    pub(crate) fn retire_engine_job(
        &mut self,
        id: u64,
        resolve: &dyn Resolve,
    ) -> Option<JobProgress> {
        self.advance(resolve);
        self.jobs.jobs_mut().retire(JobKey::Engine(id))
    }

    /// **Polls the engine's job `id` until it is no longer pending or `deadline` passes**, moving
    /// every job on meanwhile (each completion read without a blocking wait, whose timeout would give
    /// the queue up); answers its progress, `None` for no such job.
    pub(crate) fn wait_engine_job(
        &mut self,
        id: u64,
        deadline: std::time::Instant,
        resolve: &dyn Resolve,
    ) -> Option<JobProgress> {
        let Some(queue) = self.queue.as_mut() else {
            return self.engine_job(id);
        };
        let progress = self.jobs.wait(
            &mut ResolvedQueue::new(queue, resolve).beside(self.deep.as_mut()),
            JobKey::Engine(id),
            deadline,
        );
        self.after_loss();
        progress
    }

    /// The serial the card's retention owner counts this card's copy queue under, once it is made
    /// (a diagnostic's name for it).
    pub(crate) fn queue_serial(&self) -> Option<u64> {
        self.queue
            .as_ref()
            .and_then(|queue| queue.sdma.as_ref())
            .and_then(SdmaQueue::serial)
    }

    /// **The jobs this card holds and the copy queue's last submission not seen complete** (a
    /// diagnostic, `--diagnostics seat-trace`): `transfer_jobs=<n> copy_last=<index|none>`.
    pub(crate) fn left_work_named(&self) -> String {
        format!(
            "transfer_jobs={} copy_last={}",
            self.jobs.jobs().len(),
            self.queue
                .as_ref()
                .and_then(|queue| queue.last)
                .map_or_else(|| "none".to_owned(), |index| index.to_string())
        )
    }

    /// **Whether this card's queue was lost without a certain retirement**: the blocks, pages and
    /// regions its copies named must be held, never handed out again (ADR-0032).
    pub(crate) fn uncertain(&self) -> bool {
        self.jobs.uncertain()
    }

    /// **The sentence of this card's lost queue**: the shared table's ([`CardJobs::lost_detail`]), which names
    /// what the table gave the queue up for where it knows.
    pub(crate) fn lost_detail(&self, effect: &str) -> String {
        self.jobs.lost_detail(effect)
    }

    /// **Submits `copies` (at their places, going `toward` the card or the host, fed elsewhere) as
    /// one submission of the shared pool manager's** (ADR-0069, the pool device), the queue made if
    /// this card has none: the shared table keeps it
    /// under its fence ([`JobKey::Pool`]) and feeds it through the raw submit
    /// ([`ResolvedQueue`]'s `try_submit`, its places resolved through `resolve`), so
    /// [`Self::order_before_block_moves`] orders a block move behind it as behind every job. `Full`
    /// when the ring has no room, nothing written.
    ///
    /// # Errors
    /// A card whose queue was lost uncertainly, a queue the system refuses, more copies than a
    /// submission carries, or the queue's refusal (the caller gives the queue up).
    #[allow(dead_code)] // first called once the pool manager runs its jobs (2b-3b)
    pub(crate) fn submit_tracked(
        &mut self,
        context: &NativeContext,
        toward: Option<CopyDirection>,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
        resolve: &dyn Resolve,
    ) -> io::Result<Submitted> {
        if self.jobs.uncertain() {
            return Err(io::Error::other(
                self.jobs.lost_detail("no copy is submitted"),
            ));
        }
        self.prepare_queue(context)?;
        let queue = self
            .queue
            .as_mut()
            .ok_or_else(|| io::Error::other("this card has no transfer queue"))?;
        self.jobs
            .jobs_mut()
            .submit_tracked(
                &mut ResolvedQueue::new(queue, resolve).beside(self.deep.as_mut()),
                toward,
                BatchAt::Elsewhere,
                copies,
                touches,
            )
            .map_err(job_error)
    }

    /// **The batches this card's copy queue holds in flight** ([`CardQueue::batches_held_on_card`]),
    /// zero with no queue.
    pub(crate) fn batches_held(&self) -> usize {
        self.queue
            .as_ref()
            .map_or(0, CardQueue::batches_held_on_card)
            + self.deep.as_ref().map_or(0, AmdDeepQueue::batches_held)
    }

    /// **Gives the queue up after a failure** ([`Self::lose_queue`]) and answers its kind: a certain
    /// retirement (no queue lost uncertainly, now or before) or a lost device.
    pub(crate) fn give_up_queue(&mut self) -> Failure {
        self.lose_queue();
        if self.jobs.uncertain() {
            Failure::DeviceLost
        } else {
            Failure::MoveFailed
        }
    }

    /// **Gives the queue up**: it is destroyed now, and its retirement answers whether the engine
    /// can still write anything its copies named. A certain retirement drops the banks (they retire
    /// through the card's retention owner once the card is quiescent); an uncertain one holds them
    /// for the engine's life and marks the card. The stream ends and every job fails.
    fn lose_queue(&mut self) {
        // the disk tier's queue goes with the card's where it failed or holds a batch: every job
        // fails here, so no copy of either queue may still run
        let deep = self.deep.as_mut().and_then(AmdDeepQueue::lose);
        match self.queue.take() {
            Some(mut queue) => {
                let card = queue.lose();
                self.jobs.fail(match deep {
                    Some(Failure::DeviceLost) => Failure::DeviceLost,
                    _ => card,
                });
            }
            None => match deep {
                Some(failure) => self.jobs.fail(failure),
                None => self.jobs.jobs_mut().fail_all(),
            },
        }
        if self.jobs.uncertain() {
            self.held.append(&mut self.banks);
        } else {
            self.banks.clear();
        }
        // the banks' registrations and their failed jobs go with them
        for bank in 0..STREAM_BANKS {
            self.regions.remove(&bank_region(bank));
            let _ = self.jobs.jobs_mut().retire(JobKey::Stream(bank as u64));
        }
        self.stream = None;
    }

    /// **What is AMD's own after the shared table gave the queue up** (`CardJobs::lose` inside an
    /// advance, a drain or an enqueue): the dead queue goes and the banks with it
    /// ([`Self::lose_queue`]); nothing where the queue stands.
    fn after_loss(&mut self) {
        if self
            .queue
            .as_ref()
            .is_some_and(|queue| queue.lost.is_some())
        {
            self.lose_queue();
        }
    }

    /// Runs `step` over this card's banks ([`AmdBanks`]) with the engine's `resolve`; what is
    /// AMD's own follows where the table gave the queue up meanwhile ([`Self::after_loss`]).
    fn with_banks<T>(
        &mut self,
        resolve: &dyn Resolve,
        step: impl FnOnce(&mut AmdBanks<'_>) -> io::Result<T>,
    ) -> io::Result<T> {
        let Some(queue) = self.queue.as_mut() else {
            return Err(io::Error::other("this card has no transfer queue"));
        };
        let answer = step(&mut AmdBanks {
            queue,
            deep: self.deep.as_mut(),
            jobs: &mut self.jobs,
            banks: &self.banks,
            regions: &self.regions,
            resolve,
        });
        self.after_loss();
        answer
    }

    /// Runs `step` over the stream in progress and the banks; a failure ends the stream (it has
    /// settled the banks: no copy of it is in flight). The next transfer begins another.
    fn streamed<T>(
        &mut self,
        resolve: &dyn Resolve,
        step: impl FnOnce(&mut BankStream, &mut AmdBanks<'_>) -> io::Result<T>,
    ) -> io::Result<T> {
        let Some(mut stream) = self.stream.take() else {
            return Err(io::Error::other("no transfer is in progress on this card"));
        };
        let answer = self.with_banks(resolve, |banks| step(&mut stream, banks));
        // (a queue the table gave up under an answer that is `Ok` took the banks with it: the
        // stream is over, and a bank made anew never answers its bytes)
        if answer.is_ok() && self.queue.is_some() {
            self.stream = Some(stream);
        }
        answer
    }
}

/// **A card's import map refused on purpose** (the A1 review's H2 card test): the `at`-th call of
/// [`ScheduleEngine::enqueue_import`] in this process, counted from zero, fails before it maps.
#[cfg(test)]
pub(crate) mod import_map_failure_for_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FAIL_AT: AtomicUsize = AtomicUsize::new(usize::MAX);
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// The call that fails from now on (`None`: none), the count started again.
    pub(crate) fn fail_call(at: Option<usize>) {
        CALLS.store(0, Ordering::SeqCst);
        FAIL_AT.store(at.unwrap_or(usize::MAX), Ordering::SeqCst);
    }

    pub(crate) fn fails_now() -> bool {
        CALLS.fetch_add(1, Ordering::SeqCst) == FAIL_AT.load(Ordering::SeqCst)
    }
}

/// **The copy program's plan of `pieces` out to a host buffer at `host`** (cache to host, every
/// piece at its image offset): the export the cards made before the banks, kept as the card tests'
/// reference that the banks' image is the same bytes.
#[cfg(test)]
pub(crate) fn reference_export_plan(
    pieces: &[ImagePiece],
    host: u64,
    resolve: &dyn Resolve,
) -> io::Result<Vec<Dispatch>> {
    use crate::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
    use crate::kernels::program::Program;
    pieces
        .iter()
        .map(|piece| {
            let device = resolve.resolve(piece.place).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a transfer piece names a place the card has not resolved",
                )
            })?;
            if !piece.bytes.is_multiple_of(COPY_QUAD_BYTES) {
                return Err(io::Error::other("a piece that is not whole copy quads"));
            }
            let quads = piece.bytes / COPY_QUAD_BYTES;
            Ok(Dispatch {
                program: Program::CopyFlat,
                workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                barrier: false,
                arguments: vec![
                    (0, host + piece.image as u64),
                    (8, device.0),
                    (16, quads as u64),
                ],
            })
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// **A bank's job cuts the pieces at the slot's edges**: every byte of the part is moved by
    /// exactly one copy of exactly one slot, at the bank's address of its place in the slot and the
    /// device address of its place in its piece, in both directions; an FP8 block of 16,640 bytes,
    /// not a whole number of anything, is cut anywhere. The copies are the codec's span cut of the
    /// slot's pieces against the bank's region, the packets what the queue builds at submit.
    ///
    /// **Mutation.** Start a slot's span past its bank's first byte, or name another bank's region
    /// than the slot's: this fails.
    #[test]
    fn a_slots_copies_move_each_byte_of_the_part_once() {
        let block = crate::kernels::catalogue::CacheRow::Fp8Scaled.bytes(16 * 4 * 256);
        assert_eq!(block, 16_640);
        let layers = [(0x1_0000_0000_u64, 0x2_0000_0000_u64); 3];
        let mut list: Vec<u32> = (0..600).collect();
        list.swap(3, 400);
        let (pieces, bytes) = image_pieces(&layers, &block_runs(&list), (block, block)).unwrap();
        let (resolve, _) = image_resolve(&layers, (block, block));
        let slot = 1 << 20; // a small slot, so the part spans many
        let bank = 0x7000_0000_0000_u64;
        let mut regions = CardRegions::new();
        regions.insert(bank_region(1), (bank, slot as u64));
        for direction in [CopyDirection::Out, CopyDirection::In] {
            let mut covered = 0_usize;
            let mut start = 0;
            while start < bytes {
                let end = (start + slot).min(bytes);
                let clipped = clip_pieces(&pieces, (start, end)).unwrap();
                let copies =
                    bank_copies(1, &clipped, end - start, direction, &resolve, &regions).unwrap();
                let mut expected_bank = bank;
                for copy in &copies {
                    let packet = copy_packet(copy, &resolve, &regions).unwrap();
                    let length = packet[1] as usize + 1;
                    let source = u64::from(packet[3]) | (u64::from(packet[4]) << 32);
                    let destination = u64::from(packet[5]) | (u64::from(packet[6]) << 32);
                    let (host, device) = match direction {
                        CopyDirection::Out => (destination, source),
                        CopyDirection::In => (source, destination),
                    };
                    assert_eq!(host, expected_bank, "the slot's bytes in order in its bank");
                    let image = start + (host - bank) as usize;
                    let piece = pieces
                        .iter()
                        .find(|piece| piece.image <= image && image < piece.image + piece.bytes)
                        .unwrap();
                    let at = resolve.resolve(piece.place).unwrap().0;
                    assert_eq!(device, at + (image - piece.image) as u64);
                    assert!(image + length <= piece.image + piece.bytes);
                    expected_bank += length as u64;
                    covered += length;
                }
                assert_eq!(expected_bank - bank, (end - start) as u64);
                start = end;
            }
            assert_eq!(covered, bytes);
        }
        assert_ne!(bank_region(0), bank_region(1), "a bank a region");
    }

    /// **A plan of more dispatches than one submission takes is submitted in parts**, every
    /// dispatch once.
    #[test]
    fn a_long_plan_is_submitted_in_parts() {
        let resolve = crate::kernels::schedule::AmdResolve::new(&[1 << 40], &[8_192]);
        let pieces: Vec<ImagePiece> = (0..MAX_DISPATCHES + 300)
            .map(|index| ImagePiece {
                image: index * 8_192,
                place: Loc::Block {
                    arena: ArenaId(0),
                    block: 0,
                    offset: 0,
                },
                bytes: 8_192,
            })
            .collect();
        let plan = reference_export_plan(&pieces, 0, &resolve).unwrap();
        assert!(plan.len() > MAX_DISPATCHES);
        let mut parts = Vec::new();
        submit_in_parts(&plan, |part| {
            parts.push(part.len());
            Ok(())
        })
        .unwrap();
        assert!(parts.iter().all(|part| *part <= MAX_DISPATCHES));
        assert_eq!(parts.iter().sum::<usize>(), plan.len());
    }

    /// **The table's refusals are AMD's errors**: the text and kind the AMD table answered.
    #[test]
    fn the_tables_refusals_keep_amds_texts_and_kinds() {
        let in_flight = job_error(JobError::InFlight(JobKey::Host(7)));
        assert_eq!(in_flight.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(
            in_flight.to_string(),
            "transfer ticket Host(7) is already in flight on this card"
        );
        let stalled = job_error(JobError::Stalled(TRANSFER_WAIT));
        assert_eq!(stalled.kind(), io::ErrorKind::TimedOut);
        assert_eq!(stalled.to_string(), "a transfer job moved nothing for 60s");
        let past = job_error(JobError::PastSubmission {
            copies: COPIES_A_SUBMISSION + 1,
            most: COPIES_A_SUBMISSION,
            bytes: 0,
            cap: None,
        });
        assert_eq!(past.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            past.to_string(),
            "1025 copies in one submission (at most 1024)"
        );
    }

    /// **A region resolves at this card's registration of it** (ADR-0069 step 3, the copies'
    /// card addresses removed, commit 1): a copy whose host side is `Loc::Region` becomes the packet at the card's
    /// address plus the offset; a region the card does not map, or a range past it, is refused with
    /// the queue's sentence; the card's map is the queue's too, and a region given back resolves no
    /// more.
    ///
    /// **Mutation.** Resolve a region at offset zero, skip the range check, or leave the queue's map
    /// behind the card's: this fails.
    #[test]
    fn a_region_resolves_at_this_cards_registration() {
        let mut regions = CardRegions::new();
        regions.insert(7, (0x8000_1000_0000, 8192));
        let copy = |offset, bytes| CopyOp {
            dst: Loc::Region {
                region: tenta_pool_runtime::HostRegionId(7),
                offset,
            },
            src: Loc::Block {
                arena: ArenaId(0),
                block: 0,
                offset: 0,
            },
            bytes,
        };
        let resolve = crate::kernels::schedule::AmdResolve::new(&[0x5_0000_0000], &[4096]);
        assert_eq!(
            copy_packet(&copy(4096, 4096), &resolve, &regions).unwrap(),
            copy_linear(0x8000_1000_1000, 0x5_0000_0000, 4096).unwrap()
        );
        let refused = copy_packet(&copy(4096, 4097), &resolve, &regions).unwrap_err();
        assert_eq!(
            refused.to_string(),
            "a transfer copy names a place the card has not resolved"
        );
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
        assert!(
            copy_packet(&copy(0, 16), &resolve, &CardRegions::new()).is_err(),
            "a region not mapped"
        );
        // the card's map is the queue's: held and dropped in step
        let mut transfer = CardTransfer::default();
        transfer.hold_region(7, 0x8000_1000_0000, 8192);
        assert_eq!(transfer.regions(), &regions);
        transfer.drop_region(7);
        assert!(transfer.regions().is_empty());
        assert_eq!(
            resolve_place(&regions, &resolve, copy(8192, 0).dst, 0),
            Some(0x8000_1000_2000),
            "an empty range at the region's end"
        );
    }

    /// **A sink's and a rise's copies go through the disk tier's queue, under the card's one
    /// table's fences** (ADR-0069 amendment of 2026-11-23, step 3): a submission whose copies name
    /// a deep block is the host's (the store's own pages to the tier's file and back), its fence
    /// marked and polled and waited there; the card builds no packet for it, a submission of both
    /// kinds is refused whole, and a queue that neither failed nor holds a batch outlives the
    /// card's loss.
    ///
    /// **Mutation.** Send a deep submission to the SDMA queue, drop the fence's mark, answer a deep
    /// block as an address of the card, or give a healthy idle tier queue up with the card's: this
    /// fails.
    #[test]
    fn a_sink_and_a_rise_go_through_the_disk_tiers_queue_beside_the_cards() {
        use crate::kernels::schedule::AmdResolve;
        use crate::memory::store_pages::StorePages;
        use std::sync::Arc;
        use tenta_pool_runtime::deep_queue::{DEEP_FENCE, DeepQueue};
        use tenta_pool_runtime::host_copy::HostPlaces;
        use tenta_pool_runtime::{KvDisk, KvDiskGeometry};
        const BLOCK: usize = 4096;
        // one arena of eight blocks in host memory (the store's pages), four deep slots behind it
        let mut store = vec![0_u8; 8 * BLOCK];
        let base = store.as_mut_ptr() as u64;
        store[2 * BLOCK..3 * BLOCK]
            .iter_mut()
            .enumerate()
            .for_each(|(at, byte)| *byte = (at % 251) as u8);
        let pattern = store[2 * BLOCK..3 * BLOCK].to_vec();
        let geometry = KvDiskGeometry {
            first: 8,
            slots: 4,
            block_bytes: vec![BLOCK as u64],
        };
        let disk = Arc::new(KvDisk::create(&std::env::temp_dir(), geometry).expect("the tier"));
        let on_card = AmdResolve::new(&[base], &[BLOCK as u64]);
        let mut deep = DeepQueue::start(
            on_card.clone(),
            Arc::new(StorePages::over(&[(base, (8 * BLOCK) as u64)])) as Arc<dyn HostPlaces>,
            disk,
            crate::kernels::deep_store::limits(),
        )
        .expect("the queue");
        let resolve = on_card.with_deep(Some(Arc::clone(deep.geometry())));
        let block = |block: u32| Loc::Block {
            arena: ArenaId(0),
            block,
            offset: 0,
        };
        let copy = |from: u32, to: u32| CopyOp {
            dst: block(to),
            src: block(from),
            bytes: BLOCK as u64,
        };
        let regions = CardRegions::new();
        // the card builds no packet for a block of the tier, in either direction
        for refused in [copy(2, 9), copy(9, 5)] {
            let error = batch_packets(&[refused], &resolve, &regions).unwrap_err();
            assert!(error.to_string().contains("disk tier"), "{error}");
        }
        let mut queue = CardQueue {
            sdma: None,
            last: None,
            failed: false,
            lost: None,
            regions,
        };
        let wait = Duration::from_secs(20);
        {
            let mut lent = ResolvedQueue::new(&mut queue, &resolve).beside(Some(&mut deep));
            // a sink: store block 2 to deep block 9
            let Submitted::At(sink) = lent.try_submit(&[copy(2, 9)]).expect("the sink") else {
                panic!("a sink is fenced");
            };
            assert_ne!(sink.0 & DEEP_FENCE, 0, "the fence is the tier's queue's");
            lent.wait(sink, wait).expect("the sink landed");
            assert!(matches!(lent.poll(sink), FenceState::Done));
            // a rise: deep block 9 into store block 5
            let Submitted::At(rise) = lent.try_submit(&[copy(9, 5)]).expect("the rise") else {
                panic!("a rise is fenced");
            };
            lent.wait(rise, wait).expect("the rise landed");
            assert_eq!(lent.batches_held_on_card(), 0);
            // a submission of both kinds is refused whole
            let both = lent.try_submit(&[copy(2, 10), copy(2, 3)]).unwrap_err();
            assert!(both.to_string().contains("whole or not at all"), "{both}");
            // the card's queue is given up; the tier's, idle and whole, stays
            let _ = lent.lose();
        }
        assert_eq!(&store[5 * BLOCK..6 * BLOCK], &pattern[..]);
        assert!(!deep.is_lost());
        // a fence of the tier's queue with no tier beside the card fails by name
        let mut alone = ResolvedQueue::new(&mut queue, &resolve);
        assert!(matches!(
            alone.poll(Fence(DEEP_FENCE | 1)),
            FenceState::Failed(Failure::MoveFailed)
        ));
        assert!(alone.wait(Fence(DEEP_FENCE | 1), wait).is_err());
        // a copy the store does not hold fails the tier's queue, which then goes with the card's
        let mut lent = ResolvedQueue::new(&mut queue, &resolve).beside(Some(&mut deep));
        let past = CopyOp {
            dst: block(9),
            src: Loc::Block {
                arena: ArenaId(3),
                block: 0,
                offset: 0,
            },
            bytes: BLOCK as u64,
        };
        match lent.try_submit(&[past]) {
            Ok(Submitted::At(fence)) => assert!(lent.wait(fence, wait).is_err()),
            Ok(other) => panic!("submitted {other:?}"),
            Err(_) => {}
        }
        let _ = lent.lose();
        assert!(deep.is_lost());
        // **a tier whose queue is gone takes no later job, and the card's table is not asked**
        // (the review of this change, High): a sink handed to the lost queue would be the
        // table's queue failure, which gives the card's SDMA queue up and fails every job of the
        // card; it is refused by name before any enqueue, and a job of the card's own is not
        let refused = deep.takes(&[copy(2, 10)]).unwrap_err();
        assert!(
            refused.to_string().contains("was given up"),
            "the tier's refusal by name: {refused}"
        );
        assert!(!deep.takes(&[copy(2, 3)]).expect("a job of the card's own"));
        let mut transfer = CardTransfer::default();
        assert!(!transfer.deep_lost() && !transfer.deep_takes(&[copy(2, 10)]).expect("no tier"));
        transfer.hold_deep_store(deep, None);
        assert!(transfer.deep_lost());
        assert!(transfer.deep_takes(&[copy(2, 10)]).is_err());
        assert!(transfer.deep_takes(&[copy(9, 5)]).is_err());
        assert!(
            !transfer
                .deep_takes(&[copy(2, 3)])
                .expect("a job of the card's own")
        );
        assert!(
            transfer.jobs_idle() && !transfer.uncertain(),
            "nothing was enqueued and the card is not marked"
        );
    }

    /// **A bank's copy is a job of the card's table, and no move's**: while one is pending the
    /// card's jobs are not idle (a relocation waits its turn, a block move is ordered behind it),
    /// yet no move of a registered region is pending, so a region's registration is given back; a
    /// host job pending keeps it.
    ///
    /// **Mutation.** Count a bank's job as a move's: this fails.
    #[test]
    fn a_banks_copy_is_a_job_and_no_move() {
        let fill = |bank: u64| CopyOp {
            dst: Loc::Region {
                region: tenta_pool_runtime::HostRegionId(bank_region(bank as usize)),
                offset: 0,
            },
            src: Loc::Block {
                arena: ArenaId(0),
                block: 1,
                offset: 0,
            },
            bytes: 64,
        };
        let mut transfer = CardTransfer::default();
        assert!(transfer.jobs_idle() && transfer.moves_idle());
        transfer
            .jobs
            .jobs_mut()
            .add::<io::Error>(
                JobKey::Stream(1),
                CopyDirection::Out,
                vec![fill(1)],
                Vec::new(),
            )
            .unwrap();
        assert!(!transfer.jobs_idle(), "the table holds the bank's copy");
        assert!(transfer.moves_idle(), "and no move's");
        transfer
            .jobs
            .jobs_mut()
            .add::<io::Error>(
                JobKey::Host(4),
                CopyDirection::Out,
                vec![fill(0)],
                Vec::new(),
            )
            .unwrap();
        assert!(!transfer.moves_idle(), "a host job is a move's");
    }

    /// **A job's places resolve through the call's resolve, at submit** (ADR-0069 step 3,
    /// the copies' card addresses removed, commit 2, option (i)): a copy that names a block keeps naming it,
    /// and the queue lent the engine's resolve for one call builds the packet at the block's address
    /// in that resolve (the same copy over a resolve whose arena lies elsewhere lands there), its
    /// region side at the card's registration; a block no arena of the resolve holds is refused with
    /// the queue's sentence before anything is submitted.
    ///
    /// **Mutation.** Resolve every non-region place as nothing, or let the queue resolve through a
    /// resolve of its own instead of the call's: this fails.
    #[test]
    fn a_jobs_places_resolve_through_the_calls_resolve_at_submit() {
        use crate::kernels::schedule::AmdResolve;
        let mut regions = CardRegions::new();
        regions.insert(7, (0x8000_1000_0000, 8192));
        let copy = CopyOp {
            dst: Loc::Region {
                region: tenta_pool_runtime::HostRegionId(7),
                offset: 4096,
            },
            src: Loc::Block {
                arena: ArenaId(1),
                block: 3,
                offset: 16,
            },
            bytes: 64,
        };
        let here = AmdResolve::new(&[0x1_0000_0000, 0x2_0000_0000], &[4096, 8192]);
        assert_eq!(
            copy_packet(&copy, &here, &regions).unwrap(),
            copy_linear(0x8000_1000_1000, 0x2_0000_0000 + 3 * 8192 + 16, 64).unwrap()
        );
        let elsewhere = AmdResolve::new(&[0x1_0000_0000, 0x3_0000_0000], &[4096, 8192]);
        assert_eq!(
            batch_packets(&[copy], &elsewhere, &regions).unwrap(),
            copy_linear(0x8000_1000_1000, 0x3_0000_0000 + 3 * 8192 + 16, 64)
                .unwrap()
                .to_vec()
        );
        // the queue answers the call's resolve and its own regions
        let mut queue = CardQueue {
            sdma: None,
            last: None,
            failed: false,
            lost: None,
            regions: regions.clone(),
        };
        let lent = ResolvedQueue::new(&mut queue, &here);
        assert_eq!(
            Resolve::resolve(&lent, copy.src),
            Some(DeviceAddr(0x2_0000_0000 + 3 * 8192 + 16))
        );
        assert_eq!(
            Resolve::resolve(&lent, copy.dst),
            Some(DeviceAddr(0x8000_1000_1000))
        );
        // a copy the call's resolve places reaches the submit itself (this queue has no ring)
        let resolved = ResolvedQueue::new(&mut queue, &here)
            .try_submit(&[copy])
            .unwrap_err();
        assert_eq!(
            resolved.to_string(),
            "this card's transfer queue was given up"
        );
        queue.failed = false;
        let outside = CopyOp {
            src: Loc::Block {
                arena: ArenaId(2),
                block: 0,
                offset: 0,
            },
            ..copy
        };
        let refused = ResolvedQueue::new(&mut queue, &here)
            .try_submit(&[outside])
            .unwrap_err();
        assert_eq!(
            refused.to_string(),
            "a transfer copy names a place the card has not resolved"
        );
        assert!(!queue.failed, "refused before anything was submitted");
        // the span cut is checked at enqueue as the queue will build it: a region this card does
        // not map is refused there
        let pieces = [ImagePiece {
            image: 0,
            place: copy.src,
            bytes: 4096,
        }];
        let spans = [HostSpan {
            region: tenta_pool_runtime::HostRegionId(8),
            offset: 0,
            bytes: 4096,
        }];
        let refused =
            span_copies(&pieces, &spans, CopyDirection::Out, &here, &regions).unwrap_err();
        assert_eq!(
            refused.to_string(),
            "a transfer copy names a place the card has not resolved"
        );
    }
}
