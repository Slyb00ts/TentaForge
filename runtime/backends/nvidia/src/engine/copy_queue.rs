// =============================================================================
// File: copy_queue.rs
// Description: NVIDIA's device side of ADR-0069 step 3 (group 44's moves): host regions registered for the card
//              (`HostRegions`) and a transfer queue (`CopyQueue`) on a non-blocking stream of its own, one batch in the
//              driver a card over every model. The shared job table (`tenta_pool_runtime::Jobs`) feeds it; the rules of
//              moves, holds, windows and pending seats are the shared ticket book's, none of them here.
// Example: let mut side = TransferSide::new(&card)?; let region = side.regions().register(range)?;
//          jobs.add(JobKey::Host(1), Some(CopyDirection::Out), copies, touches)?;
//          jobs.advance_at(&mut side.queue(&compute, &resolve), BatchAt::Elsewhere)?;
// =============================================================================
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the device side waits for the shared ticket book's words (the group 44 note's N4)"
    )
)]

//! **What this is** (`evidence/TF-P02-104/nvidia-group44-design-note-20261121.md` §2.1-2.2, as the AMD coordinator agreed
//! it on 2026-11-22): what a device states to the shared book, and nothing else.
//!
//! - [`NvidiaRegions`]: host memory the host's move pool hands over, registered with `cuMemHostRegister` (portable), read
//!   by the card at its host address (unified addressing). Whether a region may be given back now is the book's answer;
//!   the device only gives the registration back.
//! - [`TransferSide`] and its view [`NvidiaCopies`]: one non-blocking stream an engine, one event a batch, and the model's
//!   regions, which the side owns so that its stream (waited at its drop) is gone before any registration is given back.
//!   The card's one window ([`Card::copy_batch`]) holds every batch any model's queue on the card submitted and has not
//!   seen complete (weakly: the submitting side holds the batch until it sees it complete), by way, and a batch is
//!   submitted only where its way's window admits it ([`Submitted::Full`] before, [`copy_window_bytes`]): the 3a-pre
//!   finding (a step's own copies, every free and every trim wait behind every byte a transfer has queued) bounds what
//!   one way may hold queued ahead of the card's own copies that go the same way.
//! - A copy names a pool's or the store's block ([`NvidiaResolve`]), a snapshot page ([`SNAPSHOT_PAGES`]) or a region
//!   ([`Loc::Region`]), each held to lie inside one place ([`NvidiaResolve::holds`]). Each copy is one
//!   `cuMemcpyAsync` on the stream.
//! - A side's fences are its own: the job table that feeds it lives as long as it does.
//!
//! - **A batch's size is a per-target table by direction and point** ([`batch_bytes`]), and the card's batches in flight
//!   are read from the card's slot by its event ([`CopyQueue::batches_held_on_card`]), so a table held back by another
//!   model's batch waits and is not stalled (the shared stall rule).

use super::EngineError;
use super::deep_store::NvidiaDeepQueue;
use super::pool_device::{Located, NvidiaResolve, ordinary_busy, pool_refusal, torn};
use crate::driver::PinnedBuffer;
use crate::driver::ffi::CUDA_ERROR_OUT_OF_MEMORY;
use crate::driver::{
    Card, CopyWay, CopyWindow, Event, HostRange, HostRegistration, Stream, StreamKind,
};
use crate::kernel::Target;
use crate::plugin::error::NvidiaRefusal;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Weak};
use std::time::Duration;
use tenta_pool_runtime::deep_queue::is_deep;
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::{
    ArenaId, BatchAt, CopyOp, CopyQueue, DeviceAddr, DeviceErrors, Failure, Fence, FenceState,
    HostRegionId, HostRegions, JobError, JobQueue, Loc, PoolRefusal, Resolve, Submitted,
};

/// The most copies one batch carries (the book cuts its batches at it).
pub(crate) const COPIES_A_BATCH: usize = 1024;

/// **How long a batch may stand before its queue counts as lost** (AMD's figure): a copy engine that has not completed a
/// bounded batch in a minute has failed.
pub(crate) const STALL_IS_LOSS: Duration = Duration::from_secs(60);

/// `CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED`: a range some registration already holds.
const ALREADY_REGISTERED: i32 = 712;

/// **The most bytes one copy carries, a way**: `(card, tier)`. The card's queue cuts at the smaller of its two directions'
/// figures elsewhere ([`batch_bytes`]; 32 MiB on sm_121a, 16 MiB on sm_86 and sm_89); the disk tier's queue at its own
/// copy figure (`deep_store`'s, 16 MiB), which its host queue refuses a copy past. A target the table does not know
/// (`None`) answers the card's figure both ways (16 MiB, never above the tier's).
#[must_use]
pub(crate) const fn copy_figures(target: Option<Target>) -> (u64, u64) {
    let (out, into) = (
        batch_bytes(target, CopyDirection::Out, BatchAt::Elsewhere),
        batch_bytes(target, CopyDirection::In, BatchAt::Elsewhere),
    );
    let card = if out < into { out } else { into };
    match target {
        Some(_) => (card, super::deep_store::DEEP_COPY_BYTES),
        None => (card, card),
    }
}

/// **The most bytes one batch carries `toward` the card or the host, fed `at` a point of the word**, a per-target table
/// (`evidence/TF-P02-104/adr0069-crate-batch-20261122.md`): sm_121a, one host copy queue across streams, 256 MiB at the
/// feed point (4.54 ms, nothing of the word's own copies behind it) and 32 MiB elsewhere (0.59 ms), both ways (Spark's
/// sweep); sm_86, one host copy queue a direction, 16 MiB both ways at both points (about 0.64 ms at 26.3 GB/s), the safe
/// figure until its sweep a direction; sm_89 sm_86's row, unmeasured. Elsewhere is never above the feed point.
#[must_use]
pub(crate) const fn batch_bytes(target: Option<Target>, toward: CopyDirection, at: BatchAt) -> u64 {
    match (target, toward, at) {
        (Some(Target::Sm121a), _, BatchAt::FeedPoint) => 256 << 20,
        (Some(Target::Sm121a), _, BatchAt::Elsewhere) => 32 << 20,
        (Some(Target::Sm86 | Target::Sm89) | None, _, _) => 16 << 20,
    }
}

/// **The bytes of batches one card holds in flight going `way`, a per-target table**: what its copy engine of that way
/// may hold queued ahead of the card's own copies going the same way (a step's rows back to the host, a streamed pass's
/// key/value fill to the card). A batch is admitted while its way holds nothing or the bytes held and its own fit; so a
/// way's window is at least one batch ([`batch_bytes`]).
#[must_use]
pub(crate) const fn copy_window_bytes(target: Option<Target>, way: CopyWay) -> u64 {
    match (target, way) {
        (Some(Target::Sm86 | Target::Sm89) | None, CopyWay::ToHost) => 608 << 20,
        (Some(Target::Sm86 | Target::Sm89) | None, CopyWay::ToCard) => 608 << 20,
        (Some(Target::Sm121a), _) => 32 << 20,
    }
}

/// **The batches both ways' windows hold at most on a card of `target`** ([`copy_window_bytes`] over the batch a way's
/// jobs are cut at elsewhere, [`batch_bytes`]), at least one a way.
#[must_use]
pub(crate) const fn window_batches(target: Option<Target>) -> usize {
    let out = copy_window_bytes(target, CopyWay::ToHost)
        / batch_bytes(target, CopyDirection::Out, BatchAt::Elsewhere);
    let into = copy_window_bytes(target, CopyWay::ToCard)
        / batch_bytes(target, CopyDirection::In, BatchAt::Elsewhere);
    let (out, into) = (
        if out > 1 { out } else { 1 },
        if into > 1 { into } else { 1 },
    );
    (out + into) as usize
}

/// **The way a batch of `copies` goes**: to the card where its first copy reads host memory (a registered region or a
/// store slot) and writes the card's, else to the host.
fn way_of(resolve: &NvidiaResolve, copies: &[CopyOp]) -> CopyWay {
    let host = |place: Loc| match place {
        Loc::Region { .. } => true,
        Loc::Block { .. } => matches!(resolve.locate(place), Some(Located::Store { .. })),
        Loc::Record { .. } => false,
    };
    match copies.first() {
        // a landing reads the store and writes the card's copy of a stored lane alone
        Some(copy) if tenta_pool_runtime::StoredLanes::is_landing(copy) => CopyWay::ToCard,
        Some(copy) if host(copy.src) && !host(copy.dst) => CopyWay::ToCard,
        _ => CopyWay::ToHost,
    }
}

/// **The point the advance at the end of a word whose own host copies are all done feeds the pool's jobs at, by
/// target**: sm_121a's feed point, where [`batch_bytes`] states 256 MiB against 32 MiB elsewhere; **elsewhere on sm_86
/// and sm_89**, said here by target (their row is one figure at both points, so the answer changes no batch there), and
/// on a card of no known target.
#[must_use]
pub(crate) const fn words_end_fed_at(target: Option<Target>) -> BatchAt {
    match target {
        Some(Target::Sm121a) => BatchAt::FeedPoint,
        Some(Target::Sm86 | Target::Sm89) | None => BatchAt::Elsewhere,
    }
}

/// **Whether a batch of the card's window is complete**: its event gone (its side saw it complete) or done; a state the
/// driver cannot read is its error.
fn event_done(event: &Weak<Event>) -> Result<bool, crate::driver::DriverError> {
    event.upgrade().map_or(Ok(true), |event| event.is_done())
}

/// **Why a copy between a seat and a range of host memory did not land, by who may still have the range.** An engine that
/// copies its seats by itself says it where it knows it, at the step that failed; nobody reads it out of an error's words, so
/// there is no conversion from an [`EngineError`].
#[derive(Debug)]
pub(crate) enum CopyRefused {
    /// No card was told of a copy: the range and the blocks are as they were, and whoever gave them may use them again.
    Before(EngineError),
    /// A card may have a copy, and may still run it: neither the range nor the blocks may go to anybody else.
    Begun(EngineError),
}

impl CopyRefused {
    /// The words alone, for a caller that gives nothing back behind them.
    pub(crate) fn into_error(self) -> EngineError {
        match self {
            Self::Before(error) | Self::Begun(error) => error,
        }
    }
}

/// **Copy behind an admission**: what `admitted` refuses is refused before any copy, and from the first word of `copy` on every
/// error may have left one on its way, also where another card or another thread is the one that runs it.
///
/// # Errors
/// The admission's refusal as [`CopyRefused::Before`], the failure of `copy` as [`CopyRefused::Begun`].
pub(crate) fn copy_admitted<A>(
    admitted: Result<A, EngineError>,
    copy: impl FnOnce(A) -> Result<(), EngineError>,
) -> Result<(), CopyRefused> {
    copy(admitted.map_err(CopyRefused::Before)?).map_err(CopyRefused::Begun)
}

/// The side's lost-queue refusal: the device's lost class (a driver call), so the refusal layer fences.
const fn lost() -> NvidiaRefusal {
    NvidiaRefusal::Driver {
        call: "transfer-queue",
        code: -1,
    }
}

// ---- regions --------------------------------------------------------------------------------------------------------

/// **The host regions one model registered on its card**, under the ids the book numbers them by, and the ranges of
/// them the batches still in the driver name (each under its batch's event), which no header write and no
/// unregistration reaches.
pub(crate) struct NvidiaRegions {
    card: Arc<Card>,
    regions: Vec<(HostRegionId, HostRegistration)>,
    /// Where the regions lie that another card of the same model registered: `(address, bytes)`.
    learned: Vec<(HostRegionId, (u64, u64))>,
    next: u64,
    named: Vec<(HostRegionId, Range<u64>, Weak<Event>)>,
    /// Copies may still run that no event follows (a batch whose event was not recorded and whose stream's wait failed):
    /// no header write or unregistration is answered after.
    torn: bool,
    /// **The card's staging banks** (the shared `BankStream`'s, `super::transfer`): page-locked when the side is made and
    /// kept for its life, each a region under [`bank_region`] so a bank's copy resolves as a region's does. The book never
    /// hands their ids out, and no host slice or unregistration reaches them.
    banks: Vec<PinnedBuffer>,
    /// **The model's parked-seat store** (group 16, `tenta_pool_runtime::ParkRanges` over its bytes): page-locked when the
    /// host sets its budget, at the start, and kept until the budget is set again; the region [`PARK_REGION`], which the
    /// book never hands out and no host slice or unregistration reaches.
    park: Option<PinnedBuffer>,
}

/// The region id bank `bank` is held under, from the top of the ids down: the book numbers a model's regions up from
/// one, so the two never meet.
#[must_use]
pub(crate) const fn bank_region(bank: usize) -> HostRegionId {
    HostRegionId(u64::MAX - bank as u64)
}

/// **The region id of the parked-seat store**: the one below the banks' ids, which the book's ids never reach.
pub(crate) const PARK_REGION: HostRegionId =
    HostRegionId(u64::MAX - tenta_pool_runtime::transfer::STREAM_BANKS as u64);

impl NvidiaRegions {
    fn new(card: &Arc<Card>) -> Self {
        Self {
            card: Arc::clone(card),
            regions: Vec::new(),
            learned: Vec::new(),
            next: 1,
            named: Vec::new(),
            torn: false,
            banks: Vec::new(),
            park: None,
        }
    }

    /// **Reserves the parked-seat store of `bytes`**: the store before it given back first, so the two never stand
    /// together, then `bytes` allocated, touched and page-locked for the card now; zero holds none. The caller has no copy
    /// in flight that names the store.
    ///
    /// # Errors
    /// The driver's refusal of the pages: no store is held then.
    pub(crate) fn hold_park(&mut self, bytes: usize) -> Result<(), crate::driver::DriverError> {
        self.park = None;
        if bytes > 0 {
            self.park = Some(self.card.alloc_pinned(bytes)?);
        }
        Ok(())
    }

    /// The bank a region id names, `None` for a region the book registered.
    fn bank_of(&self, region: HostRegionId) -> Option<&PinnedBuffer> {
        let bank = usize::try_from(u64::MAX - region.0).ok()?;
        self.banks.get(bank)
    }

    /// **Copies `into.len()` bytes of bank `bank` from `at`**, no copy of the bank in flight (the stream's order).
    ///
    /// # Errors
    /// A bank that is not there, or a range past it.
    pub(crate) fn read_bank(
        &self,
        bank: usize,
        at: usize,
        into: &mut [u8],
    ) -> Result<(), NvidiaRefusal> {
        let bytes = self
            .banks
            .get(bank)
            .map(PinnedBuffer::as_slice)
            .and_then(|bytes| bytes.get(at..at.checked_add(into.len())?))
            .ok_or(NvidiaRefusal::InvalidCall("a read past a transfer bank"))?;
        into.copy_from_slice(bytes);
        Ok(())
    }

    /// **Writes `from` into bank `bank` at `at`**, no copy of the bank in flight (the stream's order).
    ///
    /// # Errors
    /// A bank that is not there, or a range past it.
    pub(crate) fn write_bank(
        &mut self,
        bank: usize,
        at: usize,
        from: &[u8],
    ) -> Result<(), NvidiaRefusal> {
        self.banks
            .get_mut(bank)
            .ok_or(NvidiaRefusal::InvalidCall("a write past a transfer bank"))?
            .copy_in(at, from)
            .map_err(NvidiaRefusal::from)
    }

    fn position(&self, region: HostRegionId) -> Result<usize, NvidiaRefusal> {
        self.regions
            .iter()
            .position(|(id, _)| *id == region)
            .ok_or(NvidiaRefusal::InvalidCall(
                "a region this card never registered",
            ))
    }

    fn region(&self, region: HostRegionId) -> Option<&HostRegistration> {
        self.position(region)
            .ok()
            .and_then(|at| self.regions.get(at))
            .map(|(_, registration)| registration)
    }

    /// Forgets the named ranges of batches seen complete; a batch whose state cannot be read stays named.
    fn forget_completed(&mut self) {
        self.named.retain(|(_, _, event)| {
            event
                .upgrade()
                .is_some_and(|event| !matches!(event.is_done(), Ok(true)))
        });
    }

    /// **Whether a batch still in the driver names `range` of `region`** (any of it for `None`), the completed ones
    /// forgotten first; every range is named once the regions are torn.
    pub(crate) fn named_in_flight(
        &mut self,
        region: HostRegionId,
        range: Option<&Range<u64>>,
    ) -> bool {
        if self.torn {
            return true;
        }
        self.forget_completed();
        self.named.iter().any(|(id, named, _)| {
            *id == region
                && range.is_none_or(|range| named.start < range.end && range.start < named.end)
        })
    }

    /// Whether `bytes` from `offset` lie wholly inside the registered `region`.
    pub(crate) fn holds_range(&self, region: HostRegionId, offset: u64, bytes: u64) -> bool {
        self.range(region, offset, bytes).is_some()
    }

    /// Where the region lies that this card registered or learned.
    pub(crate) fn extent(&self, region: HostRegionId) -> Option<(u64, u64)> {
        let own = self.region(region);
        own.map(|own| (own.address(), own.len() as u64))
            .or_else(|| {
                let mut learned = self.learned.iter();
                learned.find(|(id, _)| *id == region).map(|(_, at)| *at)
            })
    }

    /// Have the copies of this card find a region that another card of the model registered, or find it no more.
    pub(crate) fn learn(&mut self, region: HostRegionId, extent: Option<(u64, u64)>) {
        self.learned.retain(|(id, _)| *id != region);
        self.learned.extend(extent.map(|extent| (region, extent)));
    }

    /// The address of `bytes` of `region` from `offset`, `None` unless they lie wholly inside it.
    fn range(&self, region: HostRegionId, offset: u64, bytes: u64) -> Option<u64> {
        let (address, len) = match self.extent(region) {
            Some(extent) => extent,
            None => {
                let pinned = if region == PARK_REGION {
                    self.park.as_ref()?
                } else {
                    self.bank_of(region)?
                };
                (pinned.as_slice().as_ptr() as u64, pinned.len() as u64)
            }
        };
        let end = offset.checked_add(bytes)?;
        (end <= len && offset < len).then(|| address + offset)
    }
}

impl DeviceErrors for NvidiaRegions {
    type Error = NvidiaRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        torn(error)
    }
}

impl HostRegions for NvidiaRegions {
    type Grant = HostRange;

    /// No bound of the device's own: the host's move pool, under `--ram`, bounds what it hands over.
    fn registrable(&self) -> Option<u64> {
        None
    }

    /// One card, one registration, never a lost device: pages the system cannot pin now are an ordinary `BUSY` (the host
    /// gives regions back and asks again), a range already registered is the caller's error, any other refusal of the
    /// registration is named as not computed here; only a context the card could not bind is the driver's class.
    fn register(&mut self, grant: HostRange) -> Result<HostRegionId, NvidiaRefusal> {
        let registration = self.card.register_host(grant).map_err(|error| {
            if error.call != "cuMemHostRegister" {
                return NvidiaRefusal::from(error);
            }
            match error.code {
                CUDA_ERROR_OUT_OF_MEMORY => NvidiaRefusal::pool_short(format!(
                    "the region's registration was refused: {error}"
                )),
                ALREADY_REGISTERED => NvidiaRefusal::InvalidCall("a region already registered"),
                _ => NvidiaRefusal::NotComputed(format!(
                    "the region's registration was refused: {error}"
                )),
            }
        })?;
        let id = HostRegionId(self.next);
        self.next += 1;
        self.regions.push((id, registration));
        Ok(id)
    }

    /// Card 0 alone (a model of one card), at the pages' host address plus `offset`.
    fn device_addr(&self, card: usize, region: HostRegionId, offset: u64) -> Option<DeviceAddr> {
        if card != 0 {
            return None;
        }
        self.range(region, offset, 1).map(DeviceAddr)
    }

    /// The region's bytes in `range`, refused as an ordinary `BUSY` while a batch in the driver names any of them.
    fn host_slice(
        &mut self,
        region: HostRegionId,
        range: Range<u64>,
    ) -> Result<&mut [u8], NvidiaRefusal> {
        let at = self.position(region)?;
        if self.named_in_flight(region, Some(&range)) {
            return Err(NvidiaRefusal::pool_short(
                "a copy in flight names the region's range".to_owned(),
            ));
        }
        let range = usize::try_from(range.start).map_err(|_| NvidiaRefusal::TooLarge)?
            ..usize::try_from(range.end).map_err(|_| NvidiaRefusal::TooLarge)?;
        self.regions
            .get_mut(at)
            .and_then(|(_, registration)| registration.bytes_mut(range))
            .ok_or(NvidiaRefusal::InvalidCall("a range past the region"))
    }

    /// The registration given back, refused as an ordinary `BUSY` while a batch in the driver names the region; a
    /// refusal of the driver keeps it, to be asked again.
    fn unregister(&mut self, region: HostRegionId) -> Result<(), NvidiaRefusal> {
        let at = self.position(region)?;
        if self.named_in_flight(region, None) {
            return Err(NvidiaRefusal::pool_short(
                "a copy in flight names the region".to_owned(),
            ));
        }
        let (id, registration) = self.regions.remove(at);
        registration.unregister().map_err(|(registration, error)| {
            self.regions.insert(at, (id, registration));
            NvidiaRefusal::pool_short(format!(
                "the region's registration was not given back: {error}"
            ))
        })
    }
}

// ---- the transfer queue ---------------------------------------------------------------------------------------------

/// **One engine's transfer stream, its batches in flight and its model's regions**: what lasts between the words the book
/// advances in. Fields drop in order: the stream (its drop waits it) before the batches and before the regions, so no
/// registration is given back under a copy.
pub(crate) struct TransferSide {
    card: Arc<Card>,
    stream: Stream,
    /// Recorded on the compute stream and waited by the transfer stream before a job's first batch.
    after: Event,
    /// The batches submitted and not yet seen complete, oldest first, each under its fence.
    batches: VecDeque<(Fence, Arc<Event>)>,
    next: u64,
    lost: bool,
    regions: NvidiaRegions,
}

impl TransferSide {
    /// The staging banks the side page-locked at its start.
    #[cfg(test)]
    pub(crate) fn staging_banks(&self) -> usize {
        self.regions.banks.len()
    }

    /// A side with its own non-blocking stream: no wait of a blocking stream and no legacy-stream operation orders against
    /// its copies, so a step never waits a transfer (`Card::synchronize` waits blocking streams only).
    ///
    /// # Errors
    /// The driver's refusal of the stream or the event.
    pub(crate) fn new(card: &Arc<Card>) -> Result<Self, NvidiaRefusal> {
        Ok(Self {
            card: Arc::clone(card),
            stream: card.create_stream(StreamKind::non_blocking())?,
            after: card.create_sync_event()?,
            batches: VecDeque::new(),
            next: 1,
            lost: false,
            regions: NvidiaRegions::new(card),
        })
    }

    /// **The side with its staging banks**, `count` of `bytes` page-locked now (a model's start, never while it serves).
    ///
    /// # Errors
    /// The driver's refusal of the stream, the event or the pages.
    pub(crate) fn with_banks(
        card: &Arc<Card>,
        (count, bytes): (usize, usize),
    ) -> Result<Self, NvidiaRefusal> {
        let mut side = Self::new(card)?;
        for _ in 0..count {
            side.regions.banks.push(card.alloc_pinned(bytes)?);
        }
        Ok(side)
    }

    /// The model's registered regions (the book's `HostRegions`).
    pub(crate) fn regions(&mut self) -> &mut NvidiaRegions {
        &mut self.regions
    }

    /// Whether the side's queue was given up: no copy is submitted on it again.
    pub(crate) const fn is_lost(&self) -> bool {
        self.lost
    }

    /// **This side as the book's copy queue** for one advance: `compute` the stream the engine's steps run on, `resolve`
    /// where its blocks and pages lie, read for this advance (`Engine::pool_resolve` after the last map, trim or unmap,
    /// its pages the ones the book holds now): the queue holds every copy to it, and the driver layer holds each side
    /// again to memory the process holds for the card.
    pub(crate) fn queue<'a>(
        &'a mut self,
        compute: &'a Stream,
        resolve: &'a NvidiaResolve,
    ) -> NvidiaCopies<'a> {
        NvidiaCopies {
            side: self,
            deep: None,
            legs_only: false,
            compute,
            resolve,
            lanes: None,
        }
    }
}

/// **The book's copy queue over one engine's [`TransferSide`]** (the device side alone).
pub(crate) struct NvidiaCopies<'a> {
    side: &'a mut TransferSide,
    /// **The card's queue over the key/value disk tier**, where its pool has one ([`super::deep_store`]): a submission
    /// whose copies name the tier is its, and so are the fences it answered.
    deep: Option<&'a mut NvidiaDeepQueue>,
    /// **The deep queue is one depth's tier queue**: it takes only a leg between a tier set's page and a tier id
    /// ([`super::tier_store::one_depth_leg`]); any other copy naming a tier id is refused here. A backstop that fences:
    /// every error of `try_submit` loses the queue, so what the card cannot move is refused at its resolve
    /// (`TransferJobs::deep_geometry`) and never reaches this.
    legs_only: bool,
    compute: &'a Stream,
    resolve: &'a NvidiaResolve,
    /// **The host store's indexer lanes on the card** ([`tenta_pool_runtime::stored_lanes`]): a copy into a store slot's lane lands at the
    /// slot's id in the card's lane arena too, where the reach covers it.
    lanes: Option<&'a tenta_pool_runtime::StoredLanes>,
}

impl<'a> NvidiaCopies<'a> {
    /// The same, a store lane's copy landing on the card too where `lanes` cover it ([`tenta_pool_runtime::stored_lanes`]).
    #[must_use]
    pub(crate) const fn with_lanes(
        mut self,
        lanes: Option<&'a tenta_pool_runtime::StoredLanes>,
    ) -> Self {
        self.lanes = lanes;
        self
    }

    /// The same beside the card's queue over the disk tier, where it has one.
    #[must_use]
    pub(crate) fn beside(mut self, deep: Option<&'a mut NvidiaDeepQueue>) -> Self {
        self.deep = deep;
        self
    }

    /// The same, its deep queue one depth's tier queue where `one_depth` (`legs_only`).
    #[must_use]
    pub(crate) const fn legs_only(mut self, one_depth: bool) -> Self {
        self.legs_only = one_depth;
        self
    }
}

impl NvidiaCopies<'_> {
    /// The model's regions on this card, its staging banks among them.
    pub(crate) fn regions(&mut self) -> &mut NvidiaRegions {
        &mut self.side.regions
    }

    /// Whether the side's queue was given up.
    pub(crate) const fn is_lost(&self) -> bool {
        self.side.lost
    }

    /// **Whether this queue resolves both places of `copy`** whole: a copy it does not would lose the queue at submission.
    pub(crate) fn resolves(&self, copy: &CopyOp) -> bool {
        self.address(copy.src, copy.bytes).is_some() && self.address(copy.dst, copy.bytes).is_some()
    }

    /// **The address the card reads or writes `bytes` of `place` at, `None` unless the whole range is one piece this card
    /// holds**: a region's bytes inside the registration; a block or a page whose last byte the resolver places
    /// `bytes - 1` past its first, inside a pool's card blocks, a store chunk or a page ([`NvidiaResolve::holds`]).
    fn address(&self, place: Loc, bytes: u64) -> Option<u64> {
        if let Loc::Region { region, offset } = place {
            return self.side.regions.range(region, offset, bytes);
        }
        let first = self.resolve.resolve(place)?.0;
        let last = bytes.checked_sub(1)?;
        (self.resolve.resolve(place.past(last)?)?.0 == first.checked_add(last)?
            && self.resolve.holds(first, bytes))
        .then_some(first)
    }

    pub(crate) fn target(&self) -> Option<Target> {
        Target::of_capability(self.side.card.info().compute_capability)
    }

    fn event_of(&self, fence: Fence) -> Option<&Arc<Event>> {
        self.side
            .batches
            .iter()
            .find(|(at, _)| *at == fence)
            .map(|(_, event)| event)
    }

    /// **Holds `event`, recorded after the copies queued on the stream, in the card's window** as a batch of `bytes`
    /// going `way`, and names the region ranges those copies read or write under it; the side keeps the batch under the
    /// next fence.
    fn hold_slot(
        &mut self,
        slot: &mut CopyWindow<Weak<Event>>,
        (way, bytes): (CopyWay, u64),
        event: Arc<Event>,
        regions: &[(HostRegionId, Range<u64>)],
    ) -> Result<Fence, NvidiaRefusal> {
        if let Err(error) = event.record(Some(&self.side.stream)) {
            // no event follows the copies: they are waited here, so none runs beside another model's batch or under a
            // header write; where the wait fails too the regions refuse every header write and unregistration after
            if self.side.stream.synchronize().is_err() {
                self.side.regions.torn = true;
            }
            return Err(error.into());
        }
        self.side.regions.forget_completed();
        self.side.regions.named.extend(
            regions
                .iter()
                .map(|(region, range)| (*region, range.clone(), Arc::downgrade(&event))),
        );
        slot.hold(way, bytes, Arc::downgrade(&event));
        let fence = Fence(self.side.next);
        self.side.next += 1;
        self.side.batches.push_back((fence, event));
        Ok(fence)
    }
}

impl DeviceErrors for NvidiaCopies<'_> {
    type Error = NvidiaRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        torn(error)
    }
}

/// **The job table's refusals as NVIDIA's**: a key in flight or a job past one submission is the caller's (`INVALID`); a
/// failed batch, a stall or a lost queue is the context's (the lost class, which fences).
impl JobQueue for NvidiaCopies<'_> {
    fn job_refused(error: JobError<NvidiaRefusal>) -> NvidiaRefusal {
        match error {
            JobError::Queue(refusal) => refusal,
            JobError::InFlight(_) => {
                NvidiaRefusal::InvalidCall("a ticket already in flight on this card")
            }
            JobError::PastSubmission { .. } => {
                NvidiaRefusal::InvalidCall("a job past one submission of the card's copy queue")
            }
            JobError::Failed(_) | JobError::Stalled(_) => lost(),
        }
    }

    /// The lost class, its sentence on the standard error (the driver refusal carries no text).
    fn lost(detail: String) -> NvidiaRefusal {
        eprintln!("tenta-backend-nvidia transfer_queue_lost {detail}");
        lost()
    }
}

impl Resolve for NvidiaCopies<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.resolve.pieces(arena, first, count)
    }

    /// A region at its registration's address, a block or a page where the resolver places it.
    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match place {
            Loc::Region { region, offset } => self.side.regions.device_addr(0, region, offset),
            _ => self.resolve.resolve(place),
        }
    }
}

impl CopyQueue for NvidiaCopies<'_> {
    /// A copy is cut at the smaller figure elsewhere, so one copy never holds the driver longer than a batch fed anywhere.
    fn copy_bytes_most(&self) -> u64 {
        copy_figures(self.target()).0
    }

    /// **One depth's store is reached only through the queues** (the store is the disk tier and no copy of the card
    /// reaches it: a move crosses the spill sets in two legs): every spill is a job, never the synchronous road.
    fn store_only_behind_the_queue(&self) -> bool {
        self.legs_only
    }

    /// **A tier job's copy** (a sink, a rise, a two-leg move's tier leg) is cut at the disk tier's queue's own figure
    /// ([`copy_figures`]), never the card's.
    fn tier_copy_bytes_most(&self) -> u64 {
        copy_figures(self.target()).1
    }

    fn copies_a_submission(&self) -> usize {
        COPIES_A_BATCH
    }

    /// **The batches both ways' windows hold at most, over every model** ([`Card::copy_batch`], [`copy_window_bytes`]
    /// over [`batch_bytes`]): the table feeds until the card's window answers [`Submitted::Full`].
    fn batches_in_flight(&self) -> Option<usize> {
        Some(window_batches(self.target()))
    }

    fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64> {
        Some(batch_bytes(self.target(), toward, at))
    }

    /// **The card's window, read by its events** (`cuEventQuery`, never a count a poll lowers): the batches any model's
    /// queue on the card submitted that are not complete, a batch whose state cannot be read counted in flight.
    fn batches_held_on_card(&self) -> usize {
        let mut window = self.side.card.copy_batch();
        let _ = window.settle(event_done);
        window.held() + self.deep.as_ref().map_or(0, |deep| deep.batches_held())
    }

    /// The transfer stream waits what the compute stream has queued so far (an event recorded there): a word that
    /// queued device work it did not wait for has it ordered before the job's first copy.
    fn after_compute(&mut self) -> Result<(), NvidiaRefusal> {
        self.side.after.record(Some(self.compute))?;
        self.side.stream.wait_event(&self.side.after)?;
        Ok(())
    }

    /// **One batch, all or nothing at the card's slot**: a batch past the copy count, a copy past [`Self::copy_bytes_most`],
    /// a batch past [`Self::max_batch_bytes`], a place this card does not hold or a copy that is not one piece refuses
    /// the batch with nothing queued, and the refusal loses the queue (the shared contract: every error here does);
    /// [`Submitted::Full`] while the last batch any model submitted on the card is still
    /// in the driver; else one `cuMemcpyAsync` a copy on the transfer stream and one event after the last, which the
    /// card's slot then names. A copy the driver refuses after others were queued still closes them under the slot, and
    /// the side is lost (the refusal layer fences).
    ///
    /// **A submission whose copies name the key/value disk tier is the tier's queue's** ([`NvidiaDeepQueue::takes`]): a sink's
    /// or a rise's, copied by the host between the store's pinned chunks and the tier's file, its fence marked as that
    /// queue's.
    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, NvidiaRefusal> {
        if let Some(deep) = self.deep.as_mut()
            && deep.takes(copies)?
        {
            if self.legs_only
                && !copies
                    .iter()
                    .all(|copy| super::tier_store::one_depth_leg(copy, deep.geometry()))
            {
                return Err(NvidiaRefusal::InvalidCall(
                    "a copy names the key/value disk tier's id and no tier set's page: no leg of one depth's tier",
                ));
            }
            return deep.try_submit(copies);
        }
        if self.side.lost {
            return Err(lost());
        }
        if copies.len() > COPIES_A_BATCH {
            return Err(NvidiaRefusal::InvalidCall(
                "more copies in one batch than the queue takes",
            ));
        }
        // the most a batch carries at any point: the table cuts each batch to its own direction's and point's figure
        let target = self.target();
        let (most, batch) = (
            self.copy_bytes_most(),
            batch_bytes(target, CopyDirection::Out, BatchAt::FeedPoint).max(batch_bytes(
                target,
                CopyDirection::In,
                BatchAt::FeedPoint,
            )),
        );
        let mut resolved = Vec::with_capacity(copies.len());
        let mut total = 0_u64;
        for copy in copies {
            if copy.bytes > most {
                return Err(NvidiaRefusal::InvalidCall(
                    "a copy past the queue's copy figure",
                ));
            }
            total = total.saturating_add(copy.bytes);
            // a landing (`tenta_pool_runtime::stored_lanes`): a stored lane copied onto its card copy alone, wholly
            // inside the map, behind every copy this queue took before it
            if tenta_pool_runtime::StoredLanes::is_landing(copy) {
                let (Some(source), Some((arena, at, card_bytes))) = (
                    self.address(copy.src, copy.bytes),
                    self.lanes
                        .and_then(|lanes| lanes.card_part(copy.dst, copy.bytes)),
                ) else {
                    return Err(NvidiaRefusal::InvalidCall(
                        "a landing of no stored lane this card keeps",
                    ));
                };
                if card_bytes != copy.bytes {
                    return Err(NvidiaRefusal::InvalidCall("a landing past the lanes' map"));
                }
                let base = self
                    .resolve
                    .pools
                    .get(arena.0 as usize)
                    .copied()
                    .ok_or(NvidiaRefusal::InvalidCall("a lane past the pools"))?;
                let bytes = usize::try_from(copy.bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
                resolved.push((base.saturating_add(at), source, bytes));
                continue;
            }
            let (Some(source), Some(target)) = (
                self.address(copy.src, copy.bytes),
                self.address(copy.dst, copy.bytes),
            ) else {
                return Err(NvidiaRefusal::InvalidCall(
                    "a copy names a place this card does not hold",
                ));
            };
            if source < target.saturating_add(copy.bytes)
                && target < source.saturating_add(copy.bytes)
            {
                return Err(NvidiaRefusal::InvalidCall(
                    "a copy whose source and target overlap",
                ));
            }
            let bytes = usize::try_from(copy.bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
            resolved.push((target, source, bytes));
            // a store lane's copy lands at the slot's id on the card too, inside the map (`tenta_pool_runtime::stored_lanes`'s rule): on the
            // same stream before the same event, so a row naming the slot after the spill committed reads equal bytes
            if let Some((arena, at, card_bytes)) = self
                .lanes
                .and_then(|lanes| lanes.card_part(copy.dst, copy.bytes))
            {
                let base = self
                    .resolve
                    .pools
                    .get(arena.0 as usize)
                    .copied()
                    .ok_or(NvidiaRefusal::InvalidCall("a lane past the pools"))?;
                let card_bytes =
                    usize::try_from(card_bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
                resolved.push((base.saturating_add(at), source, card_bytes));
            }
        }
        if total > batch {
            return Err(NvidiaRefusal::InvalidCall(
                "a batch past the queue's batch figure",
            ));
        }
        let card = Arc::clone(&self.side.card);
        let way = way_of(&self.resolve, copies);
        let mut slot = card.copy_batch();
        // a CUDA failure is the context's: this side cannot submit past it either
        if let Err(error) = slot.settle(event_done) {
            self.side.lost = true;
            return Err(error.into());
        }
        if !slot.admits(way, total, copy_window_bytes(target, way)) {
            return Ok(Submitted::Full);
        }
        // the event is made before any copy is queued, so a copy refused after others still closes them under the slot
        let event = Arc::new(
            card.create_sync_event()
                .inspect_err(|_| self.side.lost = true)?,
        );
        let regions: Vec<(HostRegionId, Range<u64>)> = copies
            .iter()
            .flat_map(|copy| [copy.src, copy.dst].map(|place| (place, copy.bytes)))
            .filter_map(|(place, bytes)| match place {
                Loc::Region { region, offset } => Some((region, offset..offset + bytes)),
                _ => None,
            })
            .collect();
        for (target, source, bytes) in resolved {
            // both ranges lie wholly inside a pool's mapped card blocks, a registered store chunk, a listed snapshot page
            // or a registration of the model's regions (`Self::address`), and the driver layer holds each side again to
            // memory the process holds for the card
            let queued = self.side.stream.copy_held_async(target, source, bytes);
            if let Err(error) = queued {
                self.side.lost = true;
                // the copies already queued are closed under the slot, so no other model's batch enters beside them
                let _ = self.hold_slot(&mut slot, (way, total), event, &regions);
                return Err(error.into());
            }
        }
        self.hold_slot(&mut slot, (way, total), event, &regions)
            .inspect_err(|_| self.side.lost = true)
            .map(Submitted::At)
    }

    /// The batch's event, without waiting; a fence this side no longer holds was seen complete before, and one it never
    /// answered is the caller's error, answered as the queue's failure (the side's fences are its table's).
    fn poll(&mut self, fence: Fence) -> FenceState {
        if is_deep(fence) {
            return self
                .deep
                .as_mut()
                .map_or(FenceState::Failed(Failure::MoveFailed), |deep| {
                    deep.poll(fence)
                });
        }
        if self.side.lost {
            return FenceState::Failed(Failure::DeviceLost);
        }
        let Some(event) = self.event_of(fence) else {
            return if fence.0 < self.side.next {
                FenceState::Done
            } else {
                FenceState::Failed(Failure::DeviceLost)
            };
        };
        match event.is_done() {
            Ok(true) => {
                self.side.batches.retain(|(at, _)| *at != fence);
                FenceState::Done
            }
            Ok(false) => FenceState::Pending,
            Err(_) => {
                self.side.lost = true;
                FenceState::Failed(Failure::DeviceLost)
            }
        }
    }

    /// The batch's event, up to `timeout`; a timeout loses the side, as the shared contract reads it.
    fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), NvidiaRefusal> {
        if is_deep(fence) {
            return match self.deep.as_mut() {
                Some(deep) => deep.wait(fence, timeout),
                None => Err(NvidiaRefusal::InvalidCall(
                    "a fence of the key/value disk tier's queue on a card that has none",
                )),
            };
        }
        if self.side.lost {
            return Err(lost());
        }
        let Some(event) = self.event_of(fence).cloned() else {
            return if fence.0 < self.side.next {
                Ok(())
            } else {
                Err(NvidiaRefusal::InvalidCall(
                    "a fence this queue never answered",
                ))
            };
        };
        match event.wait_within(timeout) {
            Ok(true) => {
                self.side.batches.retain(|(at, _)| *at != fence);
                Ok(())
            }
            Ok(false) => {
                self.side.lost = true;
                Err(NvidiaRefusal::Driver {
                    call: "transfer-wait",
                    code: -1,
                })
            }
            Err(error) => {
                self.side.lost = true;
                Err(error.into())
            }
        }
    }

    fn stall_is_loss(&self) -> Duration {
        STALL_IS_LOSS
    }

    /// Any failure of an asynchronous copy is the context's (`DeviceLost`): the copies may still write what they named.
    /// The disk tier's queue goes with it where that one failed or holds a batch ([`NvidiaDeepQueue::lose`]):
    /// the table that asks fails every job, so no copy of either queue may still run.
    fn lose(&mut self) -> Failure {
        self.side.lost = true;
        if let Some(deep) = self.deep.as_mut() {
            let _ = deep.lose();
        }
        Failure::DeviceLost
    }

    /// No staging of the device's own; refused after a loss (the refusal layer fences).
    fn settle_staging(&mut self) -> Result<(), NvidiaRefusal> {
        if self.side.lost {
            return Err(lost());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::pool_device::{PageSpot, SNAPSHOT_PAGES};
    use super::*;
    use tenta_pool_runtime::{JobKey, JobState, Jobs};

    /// **Whether a copy began is told by the step that failed, never by its words**, and it is there to be read until the refusal
    /// is turned into an error: the same words come back from both sides of the admission, and only the kind tells them apart. A
    /// refused admission runs no copy.
    #[test]
    fn a_refused_copy_tells_whether_it_began_until_it_is_an_error() {
        for words in ["a card failed", crate::engine::NO_STATE_PAGE_ROOM, ""] {
            let mut ran = 0;
            let mut go = |admitted: Result<(), EngineError>| {
                let copy = |()| {
                    ran += 1;
                    Err(words.into())
                };
                copy_admitted(admitted, copy).unwrap_err()
            };
            let (before, begun) = (go(Err(words.into())), go(Ok(())));
            assert_eq!(ran, 1);
            assert!(matches!(&before, CopyRefused::Before(own) if own.0 == words));
            assert!(matches!(&begun, CopyRefused::Begun(own) if own.0 == words));
            assert_eq!(before.into_error().0, words);
            assert_eq!(begun.into_error().0, words);
        }
        assert!(copy_admitted(Ok(7), |_| Ok(())).is_ok());
    }

    /// **A way's window admits a batch while it holds nothing or the batch fits, each way on its own**: a batch past the
    /// window enters an empty way, the other way's bytes never count, and a settled batch frees its bytes.
    #[test]
    fn a_copy_window_admits_by_its_own_way_bytes() {
        let mut window = CopyWindow::default();
        assert!(window.admits(CopyWay::ToHost, 64, 16));
        window.hold(CopyWay::ToHost, 64, 1_u32);
        assert!(!window.admits(CopyWay::ToHost, 1, 16));
        assert!(window.admits(CopyWay::ToCard, 16, 16));
        window.hold(CopyWay::ToCard, 8, 2);
        assert!(window.admits(CopyWay::ToCard, 8, 16));
        assert!(!window.admits(CopyWay::ToCard, 9, 16));
        assert_eq!(
            (
                window.held(),
                window.held_bytes(CopyWay::ToHost),
                window.held_bytes(CopyWay::ToCard)
            ),
            (2, 64, 8)
        );
        assert_eq!(
            window.settle(|batch| Ok::<_, ()>(*batch == 1)),
            Ok(()),
            "a settle that reads every batch"
        );
        assert_eq!(window.held(), 1);
        assert!(window.admits(CopyWay::ToHost, 1, 16));
        assert_eq!(window.settle(|_| Err("unread")), Err("unread"));
        assert_eq!(window.held(), 1, "a batch whose state cannot be read stays");
    }

    /// **One advance issues a demote's whole window on a 3090**: the shared table over a queue that states NVIDIA's
    /// figures ([`window_batches`], [`batch_bytes`]) and admits as the card's window does ([`copy_window_bytes`]), none
    /// of its batches completing: a 38-batch demote (the 7,936-position image of the 27B, 603 MB in 16 MiB batches) puts
    /// the window's batches in flight in one advance at the feed point, and a second advance adds none.
    #[test]
    fn one_advance_issues_the_window_of_a_demote() {
        const BATCHES: u64 = 38;
        struct Windowed {
            window: CopyWindow<()>,
            submitted: Vec<u64>,
        }
        impl DeviceErrors for Windowed {
            type Error = NvidiaRefusal;
            fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
                pool_refusal(refusal)
            }
            fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
                ordinary_busy(error)
            }
            fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
                torn(error)
            }
        }
        impl tenta_pool_runtime::Resolve for Windowed {
            fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
                Vec::new()
            }
            fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
                match place {
                    Loc::Block { offset, .. } => Some(DeviceAddr(1 << 40 | offset)),
                    Loc::Region { offset, .. } => Some(DeviceAddr(2 << 40 | offset)),
                    Loc::Record { .. } => None,
                }
            }
        }
        impl CopyQueue for Windowed {
            fn copy_bytes_most(&self) -> u64 {
                1 << 30
            }
            fn copies_a_submission(&self) -> usize {
                COPIES_A_BATCH
            }
            fn batches_in_flight(&self) -> Option<usize> {
                Some(window_batches(Some(Target::Sm86)))
            }
            fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64> {
                Some(batch_bytes(Some(Target::Sm86), toward, at))
            }
            fn batches_held_on_card(&self) -> usize {
                self.window.held()
            }
            fn after_compute(&mut self) -> Result<(), NvidiaRefusal> {
                Ok(())
            }
            fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, NvidiaRefusal> {
                let total = copies.iter().map(|copy| copy.bytes).sum::<u64>();
                if !self.window.admits(
                    CopyWay::ToHost,
                    total,
                    copy_window_bytes(Some(Target::Sm86), CopyWay::ToHost),
                ) {
                    return Ok(Submitted::Full);
                }
                self.window.hold(CopyWay::ToHost, total, ());
                self.submitted.push(total);
                Ok(Submitted::At(Fence(self.submitted.len() as u64 - 1)))
            }
            fn poll(&mut self, _fence: Fence) -> FenceState {
                FenceState::Pending
            }
            fn wait(&mut self, _fence: Fence, _timeout: Duration) -> Result<(), NvidiaRefusal> {
                Ok(())
            }
            fn stall_is_loss(&self) -> Duration {
                STALL_IS_LOSS
            }
            fn lose(&mut self) -> Failure {
                Failure::MoveFailed
            }
            fn settle_staging(&mut self) -> Result<(), NvidiaRefusal> {
                Ok(())
            }
        }
        let batch = batch_bytes(Some(Target::Sm86), CopyDirection::Out, BatchAt::FeedPoint);
        let copies = (0..BATCHES)
            .map(|index| CopyOp {
                dst: Loc::Region {
                    region: HostRegionId(1),
                    offset: index * batch,
                },
                src: Loc::Block {
                    arena: ArenaId(0),
                    block: 0,
                    offset: index * batch,
                },
                bytes: batch,
            })
            .collect();
        let mut queue = Windowed {
            window: CopyWindow::default(),
            submitted: Vec::new(),
        };
        let mut jobs = Jobs::default();
        jobs.add::<NvidiaRefusal>(
            JobKey::Host(1),
            Some(CopyDirection::Out),
            copies,
            Vec::new(),
        )
        .expect("the demote");
        let window =
            (copy_window_bytes(Some(Target::Sm86), CopyWay::ToHost) / batch).clamp(1, BATCHES);
        jobs.advance_at(&mut queue, BatchAt::FeedPoint)
            .expect("an advance");
        assert_eq!(
            queue.submitted.len() as u64,
            window,
            "the window in one advance"
        );
        assert!(queue.submitted.iter().all(|bytes| *bytes == batch));
        jobs.advance_at(&mut queue, BatchAt::FeedPoint)
            .expect("an advance");
        assert_eq!(
            queue.submitted.len() as u64,
            window,
            "nothing past a full window"
        );
    }

    /// **A batch's figure by target, direction and point**: the GB10's 256 MiB at the feed point and 32 MiB elsewhere, the
    /// 3090's (and the sm_89 row's) 16 MiB everywhere, both ways; on every target the figure elsewhere is never above the
    /// feed point's (the shared contract), and the copy figure is the smaller elsewhere.
    #[test]
    fn a_batch_figure_is_never_larger_elsewhere_than_at_the_feed_point() {
        for target in [
            Some(Target::Sm86),
            Some(Target::Sm89),
            Some(Target::Sm121a),
            None,
        ] {
            for toward in [CopyDirection::Out, CopyDirection::In] {
                assert!(
                    batch_bytes(target, toward, BatchAt::Elsewhere)
                        <= batch_bytes(target, toward, BatchAt::FeedPoint)
                );
            }
        }
        for toward in [CopyDirection::Out, CopyDirection::In] {
            assert_eq!(
                batch_bytes(Some(Target::Sm121a), toward, BatchAt::FeedPoint),
                256 << 20
            );
            assert_eq!(
                batch_bytes(Some(Target::Sm121a), toward, BatchAt::Elsewhere),
                32 << 20
            );
            for at in [BatchAt::FeedPoint, BatchAt::Elsewhere] {
                assert_eq!(batch_bytes(Some(Target::Sm86), toward, at), 16 << 20);
                assert_eq!(batch_bytes(Some(Target::Sm89), toward, at), 16 << 20);
            }
        }
    }

    fn card() -> Arc<Card> {
        crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card")
    }

    fn pattern(bytes: usize, seed: u8) -> Vec<u8> {
        (0..bytes)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed) ^ (i >> 12) as u8)
            .collect()
    }

    /// Copies of `bytes` cut at `piece` from `src(at)` to `dst(at)`.
    fn copies(
        bytes: u64,
        piece: u64,
        dst: impl Fn(u64) -> Loc,
        src: impl Fn(u64) -> Loc,
    ) -> Vec<CopyOp> {
        (0..bytes.div_ceil(piece))
            .map(|index| {
                let at = index * piece;
                CopyOp {
                    dst: dst(at),
                    src: src(at),
                    bytes: piece.min(bytes - at),
                }
            })
            .collect()
    }

    /// Advances `jobs` until `key` is no longer pending, at most a few seconds.
    fn run_to_end(jobs: &mut Jobs, queue: &mut NvidiaCopies<'_>, key: JobKey) -> JobState {
        let started = std::time::Instant::now();
        loop {
            jobs.advance_at(queue, BatchAt::Elsewhere)
                .expect("an advance");
            let state = jobs.get(key).expect("the job").progress().state;
            if state != JobState::Pending || started.elapsed() > Duration::from_secs(20) {
                return state;
            }
            std::thread::yield_now();
        }
    }

    /// A resolver over `pools` (each a "pool" arena of `blocks` 1 MiB blocks, `2l + s` by position) and `pages`.
    fn resolver(
        pools: &[&crate::driver::DeviceBuffer],
        blocks: u32,
        pages: Vec<PageSpot>,
    ) -> NvidiaResolve {
        NvidiaResolve {
            pools: pools.iter().map(|pool| pool.address()).collect(),
            block_bytes: 1 << 20,
            arena_block_bytes: Vec::new(),
            resident: blocks,
            store: None,
            pages,
            mapped: blocks,
            disk: None,
        }
    }

    /// **A move through the shared job table lands the bytes both ways, over every kind of place**: 72 card blocks of
    /// 1 MiB (`Loc::Block`, in copies of 4 MiB across blocks) and a 1 MiB snapshot page (`Loc::Record` of
    /// [`SNAPSHOT_PAGES`]) moved into one registered region (five batches at the 16 MiB figure on sm_86, three at 32 MiB
    /// on sm_121a), the region's bytes then the blocks' and the page's; the region moved back into the second pool's
    /// blocks (`Loc::Block` of arena 1, in copies of 4 MiB across blocks) and a second page, equal again. The job counts
    /// every byte; the region is given back after.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn a_move_through_the_job_table_lands_the_bytes_in_a_region_and_back() {
        const BLOCKS: usize = 72;
        const BYTES: usize = BLOCKS << 20;
        const PAGE: usize = 1 << 20;
        let card = card();
        let compute = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let source = card.alloc(BYTES).expect("a pool");
        let landed = card.alloc(BYTES).expect("a second pool");
        let page = card.alloc(PAGE).expect("a page");
        let page_back = card.alloc(PAGE).expect("a second page");
        let written = pattern(BYTES, 7);
        let paged = pattern(PAGE, 91);
        source.write(&written).expect("the blocks' bytes");
        page.write(&paged).expect("the page's bytes");
        let resolve = resolver(
            &[&source, &landed],
            u32::try_from(BLOCKS).expect("blocks"),
            vec![
                PageSpot {
                    slot: 5,
                    address: page.address(),
                    bytes: PAGE as u64,
                },
                PageSpot {
                    slot: 6,
                    address: page_back.address(),
                    bytes: PAGE as u64,
                },
            ],
        );
        let mut side = TransferSide::new(&card).expect("a transfer side");
        let region = side
            .regions()
            .register(crate::driver::leaked_host_pages(BYTES + PAGE))
            .expect("a region");
        let mut jobs = Jobs::default();
        let mut to_host = copies(
            BYTES as u64,
            4 << 20,
            |at| Loc::Region { region, offset: at },
            |at| Loc::Block {
                arena: ArenaId(0),
                block: u32::try_from(at >> 20).expect("a block"),
                offset: 0,
            },
        );
        to_host.push(CopyOp {
            dst: Loc::Region {
                region,
                offset: BYTES as u64,
            },
            src: Loc::Record {
                arena: SNAPSHOT_PAGES,
                slot: 5,
                offset: 0,
            },
            bytes: PAGE as u64,
        });
        jobs.add::<NvidiaRefusal>(
            JobKey::Host(1),
            Some(CopyDirection::Out),
            to_host,
            Vec::new(),
        )
        .expect("the export");
        {
            let mut queue = side.queue(&compute, &resolve);
            assert_eq!(
                run_to_end(&mut jobs, &mut queue, JobKey::Host(1)),
                JobState::Done
            );
        }
        let progress = jobs.retire(JobKey::Host(1)).expect("the export's end");
        assert_eq!(progress.bytes_moved, (BYTES + PAGE) as u64);
        {
            let held = side
                .regions()
                .host_slice(region, 0..(BYTES + PAGE) as u64)
                .expect("the region's bytes");
            assert!(
                held[..BYTES] == written[..],
                "the region holds the blocks' bytes"
            );
            assert!(held[BYTES..] == paged[..], "and then the page's");
        }
        let mut to_card = copies(
            BYTES as u64,
            4 << 20,
            |at| Loc::Block {
                arena: ArenaId(1),
                block: u32::try_from(at >> 20).expect("a block"),
                offset: 0,
            },
            |at| Loc::Region { region, offset: at },
        );
        to_card.push(CopyOp {
            dst: Loc::Record {
                arena: SNAPSHOT_PAGES,
                slot: 6,
                offset: 0,
            },
            src: Loc::Region {
                region,
                offset: BYTES as u64,
            },
            bytes: PAGE as u64,
        });
        jobs.add::<NvidiaRefusal>(
            JobKey::Host(2),
            Some(CopyDirection::In),
            to_card,
            Vec::new(),
        )
        .expect("the import");
        {
            let mut queue = side.queue(&compute, &resolve);
            assert_eq!(
                run_to_end(&mut jobs, &mut queue, JobKey::Host(2)),
                JobState::Done
            );
        }
        let mut read = vec![0_u8; BYTES];
        landed.read(&mut read).expect("the landed bytes");
        assert!(read == written, "the second pool holds the blocks' bytes");
        let mut read = vec![0_u8; PAGE];
        page_back.read(&mut read).expect("the landed page");
        assert!(read == paged, "the second page holds the page's bytes");
        side.regions()
            .unregister(region)
            .expect("the region given back");
        assert!(side.regions().device_addr(0, region, 0).is_none());
    }

    /// **A demote's window lands the bytes it would land a batch at a time**: two windows and two batches more of 16 MiB
    /// batches (a 3090's figure) from a card pool into a registered region, behind compute work so nothing completes
    /// before the first advance ends: that advance puts the out way's whole window on the copy stream (the card's window
    /// holds [`copy_window_bytes`] over the batch, and its events say so), and the move then lands every byte; the region
    /// moved back to a second pool through the in way lands them again. Byte equality with the source is what one batch
    /// at a time lands too.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn a_window_of_batches_lands_a_demote_whole() {
        let card = card();
        let target = Target::of_capability(card.info().compute_capability);
        let batch = batch_bytes(target, CopyDirection::Out, BatchAt::FeedPoint);
        let window = (copy_window_bytes(target, CopyWay::ToHost) / batch).max(1);
        let bytes = usize::try_from((2 * window + 2) * batch).expect("bytes");
        let blocks = u32::try_from(bytes >> 20).expect("blocks");
        let compute = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let source = card.alloc(bytes).expect("a pool");
        let landed = card.alloc(bytes).expect("a second pool");
        let written = pattern(bytes, 23);
        source.write(&written).expect("the blocks' bytes");
        let resolve = resolver(&[&source, &landed], blocks, Vec::new());
        let mut side = TransferSide::new(&card).expect("a transfer side");
        let region = side
            .regions()
            .register(crate::driver::leaked_host_pages(bytes))
            .expect("a region");
        let block = |arena| {
            move |at: u64| Loc::Block {
                arena: ArenaId(arena),
                block: u32::try_from(at >> 20).expect("a block"),
                offset: 0,
            }
        };
        let mut jobs = Jobs::default();
        jobs.add::<NvidiaRefusal>(
            JobKey::Host(1),
            Some(CopyDirection::Out),
            copies(
                bytes as u64,
                batch,
                |at| Loc::Region { region, offset: at },
                block(0),
            ),
            Vec::new(),
        )
        .expect("the demote");
        let scratch = [
            card.alloc(256 << 20).expect("scratch"),
            card.alloc(256 << 20).expect("scratch"),
        ];
        let (from, to) = (
            scratch[0].view(0, 256 << 20).expect("a view"),
            scratch[1].view(0, 256 << 20).expect("a view"),
        );
        for _ in 0..32 {
            from.copy_to_async(&to, &compute).expect("compute work");
        }
        {
            let mut queue = side.queue(&compute, &resolve);
            queue.after_compute().expect("the order behind compute");
            jobs.advance_at(&mut queue, BatchAt::FeedPoint)
                .expect("an advance");
            assert_eq!(
                queue.batches_held_on_card() as u64,
                window,
                "one advance puts the out way's window in flight"
            );
            assert_eq!(
                card.copy_batch().held_bytes(CopyWay::ToHost),
                window * batch
            );
            assert_eq!(
                run_to_end(&mut jobs, &mut queue, JobKey::Host(1)),
                JobState::Done
            );
        }
        let progress = jobs.retire(JobKey::Host(1)).expect("the demote's end");
        assert_eq!(progress.bytes_moved, bytes as u64);
        assert!(
            side.regions()
                .host_slice(region, 0..bytes as u64)
                .expect("the region's bytes")
                == &written[..],
            "the region holds the blocks' bytes"
        );
        jobs.add::<NvidiaRefusal>(
            JobKey::Host(2),
            Some(CopyDirection::In),
            copies(bytes as u64, batch, block(1), |at| Loc::Region {
                region,
                offset: at,
            }),
            Vec::new(),
        )
        .expect("the promote");
        {
            let mut queue = side.queue(&compute, &resolve);
            assert_eq!(
                run_to_end(&mut jobs, &mut queue, JobKey::Host(2)),
                JobState::Done
            );
        }
        let mut read = vec![0_u8; bytes];
        landed.read(&mut read).expect("the landed bytes");
        assert!(read == written, "the second pool holds the blocks' bytes");
        side.regions()
            .unregister(region)
            .expect("the region given back");
    }

    /// **One window a way in the driver a card, over every model, and a batch refused whole**: two transfer sides of one
    /// card (two models); while the first side's batches (copies of the batch figure, as many as the out way's window
    /// holds, behind compute work) are in the driver the second side's batch going the same way answers `Full` and one
    /// going the other way is submitted, and the first's region refuses a header write over the batches' range and its
    /// unregistration; once the batches completed the second side submits, and the region holds the bytes. A copy past
    /// the region, a copy from a pool arena the card does not hold, a bare card address (inside the pool, so only its
    /// kind refuses it), a copy whose source and target overlap, a copy past the copy figure,
    /// a batch past the most a batch carries at any point and a one-byte block past a pool's mapped frontier are each refused, and the side
    /// still submits after them; the driver layer refuses a side in pageable memory on its own.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn one_window_a_way_in_the_driver_a_card() {
        const BYTES: usize = 640 << 20;
        let card = card();
        let compute = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let source = card.alloc(BYTES).expect("a pool");
        let written = pattern(BYTES, 3);
        source.write(&written).expect("the pattern");
        let resolve = resolver(&[&source], 640, Vec::new());
        let mut first = TransferSide::new(&card).expect("a side");
        let mut second = TransferSide::new(&card).expect("a side");
        let region = first
            .regions()
            .register(crate::driver::leaked_host_pages(BYTES))
            .expect("a region");
        let other = second
            .regions()
            .register(crate::driver::leaked_host_pages(1 << 20))
            .expect("a region");
        let figure = first
            .queue(&compute, &resolve)
            .max_batch_bytes(CopyDirection::Out, BatchAt::Elsewhere)
            .expect("a figure");
        // the source pool's first block: a copy of the batch figure runs through its blocks
        let pool_start = Loc::Block {
            arena: ArenaId(0),
            block: 0,
            offset: 0,
        };
        let window = (copy_window_bytes(first.queue(&compute, &resolve).target(), CopyWay::ToHost)
            / figure)
            .max(1);
        let batch = |index: u64| {
            [CopyOp {
                dst: Loc::Region {
                    region,
                    offset: index * figure,
                },
                src: Loc::Block {
                    arena: ArenaId(0),
                    block: u32::try_from((index * figure) >> 20).expect("a block"),
                    offset: 0,
                },
                bytes: figure,
            }]
        };
        // the other way: the second side's region into the pool's last block, which no batch of the first side reads
        let inbound = [CopyOp {
            dst: Loc::Block {
                arena: ArenaId(0),
                block: 639,
                offset: 0,
            },
            src: Loc::Region {
                region: other,
                offset: 0,
            },
            bytes: 4096,
        }];
        let small = [CopyOp {
            dst: Loc::Region {
                region: other,
                offset: 0,
            },
            src: pool_start,
            bytes: 4096,
        }];
        // the first batches wait behind compute work (32 copies of 256 MiB on the compute stream, about 20 ms on a
        // 3090), so it is still in the driver when the second side asks
        let scratch = [
            card.alloc(256 << 20).expect("scratch"),
            card.alloc(256 << 20).expect("scratch"),
        ];
        let (from, to) = (
            scratch[0].view(0, 256 << 20).expect("a view"),
            scratch[1].view(0, 256 << 20).expect("a view"),
        );
        for _ in 0..32 {
            from.copy_to_async(&to, &compute).expect("compute work");
        }
        let fences = {
            let mut queue = first.queue(&compute, &resolve);
            queue.after_compute().expect("the order behind compute");
            (0..window)
                .map(|index| match queue.try_submit(&batch(index)) {
                    Ok(Submitted::At(fence)) => fence,
                    other => panic!("batch {index} of the window answered {other:?}"),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            second
                .queue(&compute, &resolve)
                .try_submit(&small)
                .expect("an answer"),
            Submitted::Full,
            "a batch past a full window of its way"
        );
        {
            let mut queue = second.queue(&compute, &resolve);
            let across = match queue.try_submit(&inbound).expect("an answer") {
                Submitted::At(fence) => fence,
                other => panic!("a batch the other way answered {other:?}"),
            };
            queue
                .wait(across, Duration::from_secs(10))
                .expect("the batch the other way");
        }
        assert!(
            matches!(
                first.regions().host_slice(region, 0..4096),
                Err(NvidiaRefusal::PoolShort { .. })
            ),
            "a header write over a range a batch in the driver names"
        );
        assert!(
            matches!(
                first.regions().unregister(region),
                Err(NvidiaRefusal::PoolShort { .. })
            ),
            "an unregistration of a region a batch in the driver names"
        );
        {
            let mut queue = first.queue(&compute, &resolve);
            let last = *fences.last().expect("a window");
            queue
                .wait(last, Duration::from_secs(10))
                .expect("the batches");
            for fence in &fences {
                assert_eq!(queue.poll(*fence), FenceState::Done);
            }
        }
        {
            let mut queue = second.queue(&compute, &resolve);
            let next = match queue.try_submit(&small).expect("the second batch") {
                Submitted::At(fence) => fence,
                other => panic!("the second batch answered {other:?}"),
            };
            queue
                .wait(next, Duration::from_secs(10))
                .expect("the batch");
        }
        {
            let held = first
                .regions()
                .host_slice(region, 0..window * figure)
                .expect("the region's bytes");
            assert!(
                held == &written[..usize::try_from(window * figure).expect("bytes")],
                "the region holds the batches' bytes"
            );
        }
        let mut queue = first.queue(&compute, &resolve);
        let refused = |queue: &mut NvidiaCopies<'_>, copies: &[CopyOp]| {
            matches!(queue.try_submit(copies), Err(NvidiaRefusal::InvalidCall(_)))
        };
        let copy = |dst, src, bytes| CopyOp { dst, src, bytes };
        let at_source = pool_start;
        assert!(refused(
            &mut queue,
            &[copy(
                Loc::Region {
                    region,
                    offset: BYTES as u64 - 2048
                },
                at_source,
                4096
            )]
        ));
        assert!(refused(
            &mut queue,
            &[copy(
                Loc::Region { region, offset: 0 },
                Loc::Block {
                    arena: ArenaId(7),
                    block: 0,
                    offset: 0
                },
                4096
            )]
        ));
        assert!(refused(
            &mut queue,
            &[copy(
                Loc::Region { region, offset: 0 },
                at_source,
                figure + 1
            )]
        ));
        // a batch past the most a batch carries at any point (the larger direction's feed-point figure)
        let feed = queue
            .max_batch_bytes(CopyDirection::Out, BatchAt::FeedPoint)
            .expect("a figure")
            .max(
                queue
                    .max_batch_bytes(CopyDirection::In, BatchAt::FeedPoint)
                    .expect("a figure"),
            );
        let past: Vec<CopyOp> = (0..=feed / figure)
            .map(|_| copy(Loc::Region { region, offset: 0 }, at_source, figure))
            .collect();
        assert!(refused(&mut queue, &past));
        assert!(refused(
            &mut queue,
            &[copy(
                Loc::Block {
                    arena: ArenaId(0),
                    block: 0,
                    offset: 4096
                },
                at_source,
                8192
            )]
        ));
        // a block past a growable pool's mapped frontier is no place, even for one byte
        let mut frontier = resolver(&[&source], 64, Vec::new());
        frontier.mapped = 8;
        {
            let mut short = second.queue(&compute, &frontier);
            let block = |block| Loc::Block {
                arena: ArenaId(0),
                block,
                offset: 0,
            };
            assert!(refused(
                &mut short,
                &[copy(
                    Loc::Region {
                        region: other,
                        offset: 0
                    },
                    block(8),
                    1
                )]
            ));
            let fence = match short.try_submit(&[copy(
                Loc::Region {
                    region: other,
                    offset: 0,
                },
                block(7),
                1,
            )]) {
                Ok(Submitted::At(fence)) => fence,
                answer => panic!("a byte below the frontier answered {answer:?}"),
            };
            short
                .wait(fence, Duration::from_secs(10))
                .expect("the batch");
        }
        // the driver layer itself refuses a side in pageable memory, whatever its caller resolved
        let pageable = vec![0_u8; 4096];
        assert!(
            compute
                .copy_held_async(pageable.as_ptr() as u64, source.address(), 4096)
                .is_err()
        );
        assert!(
            compute
                .copy_held_async(source.address(), pageable.as_ptr() as u64, 4096)
                .is_err()
        );
        let after = match queue
            .try_submit(&[copy(Loc::Region { region, offset: 0 }, at_source, 4096)])
            .expect("a batch after the refusals")
        {
            Submitted::At(fence) => fence,
            other => panic!("the batch after the refusals answered {other:?}"),
        };
        queue
            .wait(after, Duration::from_secs(10))
            .expect("the batch");
        first
            .regions()
            .unregister(region)
            .expect("the region given back");
        second
            .regions()
            .unregister(other)
            .expect("the region given back");
    }

    /// **A copy across two granules mapped apart in one reservation is held, and one into its unmapped part is not**: a
    /// growable buffer (a pool's kind) with its first two granules mapped one at a time, a copy of two pages across their
    /// edge into a registered region lands, byte for byte; a copy reaching into the third granule, never mapped, is refused by the
    /// driver layer with nothing queued.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn a_copy_across_two_mapped_granules_is_held_and_one_into_the_unmapped_part_is_not() {
        let card = card();
        let compute = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let mut pool = card
            .reserve_growable(64 << 20, 1 << 20)
            .expect("a reservation");
        let granule = pool.granule();
        pool.map(0, granule).expect("the first granule");
        pool.map(granule, granule).expect("the second granule");
        let base = pool.buffer().address();
        let mut side = TransferSide::new(&card).expect("a side");
        let region = side
            .regions()
            .register(crate::driver::leaked_host_pages(1 << 20))
            .expect("a region");
        let into = side
            .regions()
            .device_addr(0, region, 0)
            .expect("the region's address")
            .0;
        let edge = base + granule as u64 - 4096;
        let written = pattern(8192, 17);
        pool.buffer()
            .view(granule - 4096, 8192)
            .expect("a view across the edge")
            .write(&written)
            .expect("the bytes across the edge");
        compute
            .copy_held_async(into, edge, 8192)
            .expect("a copy across two mapped granules");
        compute.synchronize().expect("the copy");
        assert!(
            side.regions()
                .host_slice(region, 0..8192)
                .expect("the region's bytes")
                == &written[..],
            "the bytes across the edge landed"
        );
        assert!(
            compute
                .copy_held_async(into, base + 2 * granule as u64 - 4096, 8192)
                .is_err(),
            "a copy into the unmapped granule"
        );
        side.regions()
            .unregister(region)
            .expect("the region given back");
    }
}
