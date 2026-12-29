// =============================================================================
// File: transfer.rs
// Description: One card's transfer jobs on NVIDIA (ADR-0069 step 3, group 44): the shared job table (`Jobs`), the
//              card's transfer side (its non-blocking stream and the model's registered regions, `copy_queue.rs`) and
//              the snapshot pages its jobs name, lent by an engine with its card, compute stream and resolve. Every
//              rule of moves, holds, windows and roll-backs is the shared book's; this is the device side alone.
// Example: let mut lender = engine.card_transfer()?; lender.enqueue(ticket, CopyDirection::Out, copies, touches)?;
// =============================================================================

//! **One table a card** (the coordinator's ruling of 2026-11-22): the engine owns its [`TransferJobs`], as AMD's engine
//! owns its `CardTransfer`, so the same table carries every job of the card: the spill and relocation roads borrow it
//! per call ([`super::pool_device::NvidiaPoolDevice::with_jobs`]). The model's book (tickets, moves, chains, holds)
//! lives on the plugin's `ServedModel` and calls the card through [`CardLender`].
//!
//! **A synchronous image word's stream** (groups 30 and 43, ADR-0069 item A5): a card part moves through the card's two
//! page-locked staging banks (the shared [`BankStream`]), each bank's copy one job of this same table under
//! [`JobKey::Stream`], so a block move is ordered behind it as behind any job and the next bank fills (or drains) while
//! the host reads (or writes) this one. One stream a card at a time; [`StreamOf`] names whose word began it.
//!
//! **A page a job names** (a handle's page-locked or card page, or a seat's state page ranges) is listed under the
//! job's ticket and handed to the resolve of every advance as a [`PageSpot`] of `SNAPSHOT_PAGES`; it is forgotten when
//! the job is retired or abandoned. Every failure of an asynchronous copy is the context's on NVIDIA (`DeviceLost`):
//! a card whose queue failed is uncertain for good (the shared `CardJobs`), so what its copies named stays held and the model fences.

use super::copy_queue::{NvidiaCopies, NvidiaRegions, TransferSide};
use super::copy_queue::{STALL_IS_LOSS, bank_region};
use super::deep_store::NvidiaDeepQueue;
use super::pool_device::{NvidiaResolve, PageSpot};
use super::tier_store::{StoreTier, TIER_SET_PAGES};
use crate::driver::{Card, Stream};
use crate::plugin::error::NvidiaRefusal;
use std::io;
use std::sync::Arc;
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::transfer::LANDING_STREAM;
use tenta_pool_runtime::transfer::{BankStream, HostSpan, ImagePiece, STREAM_BANKS, StreamBanks};
use tenta_pool_runtime::transfer::{STREAM_BANK_BYTES, StreamOf};
use tenta_pool_runtime::{BatchAt, CardJobs, CopyOp, DeviceAddr, HostRegionId, JobProgress, Loc};
use tenta_pool_runtime::{CopyQueue, JobKey, JobState, Resolve};

/// **A card's stream through its staging banks, as a synchronous image word drives it** (groups 30 and 43): at most one
/// stream a card, [`BankStream::of`] naming whose word began it; the card's lender ([`CardLender`]) is the device's, a test
/// engine's host banks are the host tests'.
pub(crate) trait LentBankStream {
    /// **Begins `of`'s stream over `pieces`**, which lie in a part of `bytes` ([`BankStream::begin`]): whatever a stream
    /// before it left on the banks is settled first, and an export starts filling its first two slots.
    ///
    /// # Errors
    /// Pieces that do not lie in the part, a settle or a fill that failed, or a queue given up meanwhile.
    fn begin(
        &mut self,
        way: (StreamOf, CopyDirection),
        pieces: Vec<ImagePiece>,
        bytes: usize,
    ) -> io::Result<()>;

    /// Whether `of`'s stream in progress moves exactly `pieces` in `direction` ([`BankStream::carries`]).
    fn carries(&self, of: StreamOf, direction: CopyDirection, pieces: &[ImagePiece]) -> bool;

    /// **The part's bytes `[at, at + into.len())` of the export in progress** ([`BankStream::read`]).
    ///
    /// # Errors
    /// No export in progress, a range past the part, or a copy that failed (the stream is gone).
    fn read(&mut self, at: usize, into: &mut [u8]) -> io::Result<()>;

    /// **Writes `from` at `at` of the import in progress**, in order ([`BankStream::write`]).
    ///
    /// # Errors
    /// No import in progress, a write out of order or past the part, or a copy that failed (the stream is gone).
    fn write(&mut self, at: usize, from: &[u8]) -> io::Result<()>;

    /// **Completes the import in progress**: every byte written and drained, the last drains waited. The stream ends
    /// either way.
    ///
    /// # Errors
    /// No import in progress, a part not wholly written, or a drain that failed.
    fn finish(&mut self) -> io::Result<()>;

    /// **Ends `of`'s stream in progress**, its copies in flight waited, so none reads or writes blocks given back after;
    /// nothing where the banks carry another word's stream or none.
    fn end(&mut self, of: StreamOf);

    /// **Whether this card can land an export now**: its copy queue is there and was never given up (a queue the card
    /// cannot have is the export's miss, as on the banks' road).
    fn lands(&self) -> bool;

    /// **The bytes `[at, at + span.bytes)` of `of`'s export of `pieces`, a part of `bytes`, copied by the card straight
    /// into `span`** ([`tenta_pool_runtime::transfer::land_export`]), **or `span`'s bytes written straight into that range
    /// of an import's part** (`direction` [`CopyDirection::In`], [`tenta_pool_runtime::transfer::land_import`]), behind
    /// the work the compute stream has queued: a stream of `of` moving the same pieces the same way left on the banks is
    /// ended first (an export's banks were filled before whatever the seat stepped since), no stream begins and no bank
    /// is touched; nothing of the copy is in flight when this answers.
    ///
    /// # Errors
    /// A span past the part, a region this card does not map, or a copy that failed ([`Self::uncertain`] then says
    /// whether the queue went without a certain retirement, and the caller holds the region).
    fn land(
        &mut self,
        way: (StreamOf, CopyDirection),
        pieces: &[ImagePiece],
        part: (usize, usize),
        span: HostSpan,
    ) -> io::Result<()>;

    /// **Reserves the model's parked-seat store of `bytes` on this card** (group 16, the region
    /// [`super::copy_queue::PARK_REGION`]): the store before it given back, then `bytes` of host memory allocated, touched
    /// and page-locked now, once, when the host sets the store's budget; zero holds none. Refused, the store before it
    /// kept, where the card's copy queue went without a certain retirement (a lost copy may still write the store).
    ///
    /// # Errors
    /// That queue, or the driver's refusal of the pages (no store is held then).
    fn hold_park_store(&mut self, bytes: usize) -> io::Result<()>;

    /// Whether the card's copy queue went without a certain retirement.
    fn uncertain(&self) -> bool;
}

/// **The pieces of the key/value part of `blocks`** over `resolve`, the order of the image's part: every cached layer's
/// keys (arena `2l`) of the blocks, then its values (arena `2l + 1`), `(key, value)` bytes a block, and past every layer the
/// blocks' bytes in each arena behind them (the `Stream` engine's indexer lanes, and the one arena of an engine that counts no
/// cached layer, NemoChonk Nano's); a run of no byte is no piece, and no block
/// is no piece.
///
/// # Errors
/// A block the resolve does not place, or figures past this host's addresses.
pub(crate) fn kv_pieces(
    resolve: &NvidiaResolve,
    layers: usize,
    (key, value): (u64, u64),
    blocks: &[u32],
) -> io::Result<Vec<ImagePiece>> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let arenas: Vec<(tenta_pool_runtime::ArenaId, tenta_pool_runtime::ArenaId)> = (0..layers)
        .map(|layer| {
            let at = u32::try_from(2 * layer).unwrap_or(u32::MAX);
            (
                tenta_pool_runtime::ArenaId(at),
                tenta_pool_runtime::ArenaId(at.saturating_add(1)),
            )
        })
        .collect();
    let bytes = |figure: u64| {
        usize::try_from(figure).map_err(|_| io::Error::other("a block past this host's addresses"))
    };
    let runs = tenta_pool_runtime::transfer::block_runs(blocks);
    let (mut pieces, mut at) = if arenas.is_empty() {
        (Vec::new(), 0)
    } else {
        tenta_pool_runtime::transfer::image_pieces(
            resolve,
            &arenas,
            &runs,
            (bytes(key)?, bytes(value)?),
        )
        .map_err(io::Error::other)?
    };
    for arena in arenas.len() * 2..resolve.pools.len() {
        let one = bytes(resolve.block_of(arena))?;
        let arena = u32::try_from(arena)
            .map(tenta_pool_runtime::ArenaId)
            .map_err(io::Error::other)?;
        at =
            tenta_pool_runtime::transfer::arena_pieces(resolve, arena, &runs, one, at, &mut pieces)
                .map_err(io::Error::other)?;
    }
    pieces.retain(|piece| piece.bytes != 0);
    Ok(pieces)
}

/// **One card's transfer jobs**: the transfer side (made with the engine: what a move needs is held from the start),
/// the card's one job table (the shared [`CardJobs`]) and the pages its jobs name. The side drops first (its stream is
/// waited at its drop) so no registration is given back under a copy.
pub(crate) struct TransferJobs {
    side: TransferSide,
    /// **The card's queue over the key/value disk tier below its host store** ([`super::deep_store`]), on a pool whose
    /// table has deep slots: lent beside the transfer stream to every call of the job table. It drops with this value,
    /// before the engine's host store (the engine's field order), so its copy thread never outlives the store's pages.
    deep: Option<NvidiaDeepQueue>,
    /// **The card's one-depth tier** ([`super::tier_store`]), on a one-memory card whose store is the disk itself: its
    /// queue over the tier's file and the bounce sets its places are.
    store_tier: Option<StoreTier>,
    jobs: CardJobs,
    pages: Vec<(u64, PageSpot)>,
    next_page: u32,
    stream: Option<BankStream>,
    /// **The host store's indexer lanes on the card** ([`tenta_pool_runtime::stored_lanes`]), lent to every copy view of the card.
    lanes: Option<tenta_pool_runtime::StoredLanes>,
}

impl TransferJobs {
    /// **The card's transfer jobs, its side made now** (the non-blocking stream, its event and, for an engine whose card
    /// `moves_images` (groups 30 and 43), the two staging banks of [`STREAM_BANK_BYTES`], page-locked at the engine's
    /// start and kept). A rank of a tensor group is offered no image word, so it pins no bank.
    ///
    /// # Errors
    /// The driver's refusal of the side's stream, event or pages.
    pub(crate) fn new(card: &Arc<Card>, moves_images: bool) -> Result<Self, NvidiaRefusal> {
        let banks = if moves_images { STREAM_BANKS } else { 0 };
        Ok(Self {
            side: TransferSide::with_banks(card, (banks, STREAM_BANK_BYTES))?,
            deep: None,
            store_tier: None,
            jobs: CardJobs::default(),
            pages: Vec::new(),
            next_page: TIER_SET_PAGES,
            stream: None,
            lanes: None,
        })
    }

    /// **The host store's lanes kept on the card** (`None`: every stored lane is read where it lies).
    pub(crate) fn hold_stored_lanes(&mut self, lanes: Option<tenta_pool_runtime::StoredLanes>) {
        self.lanes = lanes;
    }

    /// Whether the card lost its copy queue uncertainly: its copies may still write what they named.
    pub(crate) const fn uncertain(&self) -> bool {
        self.jobs.uncertain()
    }

    /// **This card's pool has a disk tier below its host store**: `deep` carries the copies of its sinks and rises.
    pub(crate) fn hold_deep_store(&mut self, deep: NvidiaDeepQueue) {
        self.deep = Some(deep);
    }

    /// **This card's store is the disk tier itself** (one depth): `tier` carries its copies.
    pub(crate) fn hold_store_tier(&mut self, tier: StoreTier) {
        self.store_tier = Some(tier);
    }

    /// The card's one-depth tier, `None` on a card whose store is not the tier.
    pub(crate) const fn store_tier(&self) -> Option<&StoreTier> {
        self.store_tier.as_ref()
    }

    /// **Which block ids lie on the disk tier the card's resolve names** ([`tier_named`]): a tier below a host store, and
    /// one depth's (the store itself) exactly where the lender answers the tier's staging ([`Self::tier_staging`],
    /// `CardJobsLender::tier_staging`), so the pool cuts its moves in two legs and the cut gets a tier leg's pieces.
    /// Where no staging is answered the card's resolve names no tier id on one depth: a card job naming one (a
    /// single-leg spill into the store, group 44's pieces) is refused at resolve with no effect. Every error of the
    /// card's `try_submit` loses the queue, so the backstop there (`NvidiaCopies::legs_only`) fences; what this card
    /// cannot move is refused here, at resolve.
    pub(crate) fn deep_geometry(&self) -> Option<Arc<tenta_pool_runtime::KvDiskGeometry>> {
        tier_named(
            self.deep.as_ref().map(|deep| Arc::clone(deep.geometry())),
            self.store_tier.is_some(),
            self.tier_staging().is_some(),
        )
    }

    /// Whether the disk tier's queue the card's resolve names ([`Self::deep_geometry`]) was given up
    /// (`SpillQueue::deep_lost`): no sink or tier leg is planned onto it.
    pub(crate) fn deep_lost(&self) -> bool {
        self.deep_geometry().is_some() && self.deep.as_ref().is_some_and(NvidiaDeepQueue::is_lost)
    }

    /// **The staging the two-leg road crosses**, the one-depth tier's (`StoreTier::staging`); `None` on a card whose
    /// store is not the tier.
    pub(crate) fn tier_staging(&self) -> Option<tenta_pool_runtime::TierStaging> {
        self.store_tier.as_ref().map(|tier| tier.staging().clone())
    }

    /// `ticket`'s job's progress, `None` for no such job on this card.
    pub(crate) fn job(&self, ticket: u64) -> Option<JobProgress> {
        self.jobs.job(ticket)
    }

    /// No more of `ticket` is fed; what was submitted drains.
    pub(crate) fn cancel(&mut self, ticket: u64) {
        self.jobs.cancel(ticket);
    }

    /// **Runs `call` over the card's jobs and its copy queue**, `compute` the stream the engine's steps run on and every
    /// place resolved through `resolve` and the named pages.
    pub(crate) fn with_queue<R>(
        &mut self,
        compute: &Stream,
        resolve: &NvidiaResolve,
        call: impl FnOnce(&mut CardJobs, NvidiaCopies<'_>) -> R,
    ) -> R {
        let mut resolve = resolve.clone();
        resolve.pages.extend(card_queue_pages(
            self.store_tier.as_ref().map(StoreTier::pages),
            &self.pages,
        ));
        let legs_only = self.store_tier.is_some();
        let Self {
            side,
            jobs,
            deep,
            lanes,
            ..
        } = self;
        call(
            jobs,
            side.queue(compute, &resolve)
                .beside(deep.as_mut())
                .legs_only(legs_only)
                .with_lanes(lanes.as_ref()),
        )
    }
}

/// **The tier the card's resolve names**: `deep`'s geometry where it lies below a host store (not `one_depth`), and on
/// one depth exactly where the tier's staging is answered (`staging_answered`); none otherwise.
#[must_use]
pub(crate) fn tier_named(
    deep: Option<Arc<tenta_pool_runtime::KvDiskGeometry>>,
    one_depth: bool,
    staging_answered: bool,
) -> Option<Arc<tenta_pool_runtime::KvDiskGeometry>> {
    deep.filter(|_| !one_depth || staging_answered)
}

/// **The pages the card's queue names beside its blocks**: a one-depth tier's sets first (slots 0 to 7,
/// [`StoreTier::pages`]), then every page a job named (from [`TIER_SET_PAGES`] on).
pub(crate) fn card_queue_pages(
    tier: Option<Vec<PageSpot>>,
    named: &[(u64, PageSpot)],
) -> Vec<PageSpot> {
    tier.into_iter()
        .flatten()
        .chain(named.iter().map(|(_, spot)| *spot))
        .collect()
}

/// **An engine's card transfer lent for one word**: the table, the card, the compute stream the engine's steps run on
/// and where its blocks lie now ([`super::Engine::pool_resolve`], read after the last map, trim or unmap).
pub(crate) struct CardLender<'a> {
    pub transfer: &'a mut TransferJobs,
    pub card: &'a Arc<Card>,
    pub compute: &'a Stream,
    pub resolve: NvidiaResolve,
}

impl CardLender<'_> {
    /// The model's regions on this card.
    pub(crate) fn regions(&mut self) -> &mut NvidiaRegions {
        self.transfer.side.regions()
    }

    /// **The most bytes one copy carries**: the smaller of the two directions' batch figures elsewhere, as the copy
    /// queue cuts them (`CopyQueue::copy_bytes_most`).
    pub(crate) fn copy_cut(&self) -> u64 {
        let target = crate::kernel::Target::of_capability(self.card.info().compute_capability);
        super::copy_queue::batch_bytes(target, CopyDirection::Out, BatchAt::Elsewhere).min(
            super::copy_queue::batch_bytes(target, CopyDirection::In, BatchAt::Elsewhere),
        )
    }

    /// **Names `spots` (`(address, bytes)`, each one place the card reads or writes whole) for `ticket`'s copies**,
    /// answering each one's slot in `SNAPSHOT_PAGES`.
    pub(crate) fn name_pages(&mut self, ticket: u64, spots: &[(u64, u64)]) -> Vec<u32> {
        spots
            .iter()
            .map(|(address, bytes)| {
                let slot = self.transfer.next_page;
                // past the one-depth tier's set pages, which keep their slots for the process
                self.transfer.next_page = self
                    .transfer
                    .next_page
                    .checked_add(1)
                    .unwrap_or(TIER_SET_PAGES);
                self.transfer.pages.push((
                    ticket,
                    PageSpot {
                        slot,
                        address: *address,
                        bytes: *bytes,
                    },
                ));
                slot
            })
            .collect()
    }

    /// Forgets the pages named for `ticket` (a job that was never enqueued, or is gone).
    pub(crate) fn forget_pages(&mut self, ticket: u64) {
        self.transfer.pages.retain(|(owner, _)| *owner != ticket);
    }

    /// [`TransferJobs::with_queue`] under the engine's compute stream and resolve.
    fn with_queue<R>(&mut self, call: impl FnOnce(&mut CardJobs, &mut NvidiaCopies<'_>) -> R) -> R {
        self.transfer
            .with_queue(self.compute, &self.resolve, |jobs, mut queue| {
                call(jobs, &mut queue)
            })
    }

    /// **Enqueues `ticket`'s job of `copies` going `toward` the card or the host** and feeds what the queue takes now.
    /// Nothing of the job runs when this refuses; its pages are forgotten then. A copy naming a region range the card
    /// has not registered is refused here, before the table takes the job: refused at its submission it would lose the
    /// card's queue and fail every job on it.
    ///
    /// The job's copies run behind all that the engine's stream has queued by now, a published page's copy among it.
    ///
    /// # Errors
    /// A copy naming an unregistered region range, a ticket in flight on this card, a queue that was lost.
    pub(crate) fn enqueue(
        &mut self,
        ticket: u64,
        toward: CopyDirection,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), NvidiaRefusal> {
        let regions = self.transfer.side.regions();
        let enqueued = if regions_named(&copies, |region, offset, bytes| {
            regions.holds_range(region, offset, bytes)
        }) {
            self.with_queue(|jobs, queue| {
                // an export reads what the engine's stream still writes, an import lands behind it
                queue.after_compute()?;
                jobs.enqueue(
                    queue,
                    BatchAt::Elsewhere,
                    ticket,
                    Some(toward),
                    copies,
                    touches,
                )
            })
        } else {
            Err(NvidiaRefusal::InvalidCall(
                "a transfer names a region range this card has not registered",
            ))
        };
        if enqueued.is_err() {
            self.forget_pages(ticket);
        }
        enqueued
    }

    /// **Moves every job of the card on without waiting**: completions read once, what the queue takes submitted. A
    /// queue that fails fails every job, and the card is uncertain for good.
    pub(crate) fn advance(&mut self) {
        self.with_queue(|jobs, queue| jobs.advance(queue, BatchAt::Elsewhere));
    }

    /// **Removes `ticket`'s job once nothing of it is in flight**, answering its last progress (kept, `Pending`,
    /// while copies are in flight); its pages are forgotten with it. The jobs are moved on first.
    pub(crate) fn retire(&mut self, ticket: u64) -> Option<JobProgress> {
        let progress = self.with_queue(|jobs, queue| jobs.retire(queue, ticket));
        if self.transfer.jobs.job(ticket).is_none() {
            self.forget_pages(ticket);
        }
        progress
    }

    /// **Ends `ticket`'s job now**: no more of it fed, its own copies in flight waited (the queue given up if a wait
    /// fails), the job removed; its pages are forgotten unless the card is uncertain (its copies may still name them).
    pub(crate) fn abandon(&mut self, ticket: u64) {
        self.with_queue(|jobs, queue| jobs.abandon(queue, ticket));
        if !self.transfer.jobs.uncertain() && self.transfer.jobs.job(ticket).is_none() {
            self.forget_pages(ticket);
        }
    }
}

impl CardLender<'_> {
    /// **Runs `step` over the card's banks** ([`NvidiaBanks`]) and answers whether the queue is still there after it.
    fn with_banks<T>(
        &mut self,
        step: impl FnOnce(&mut NvidiaBanks<'_, '_>) -> io::Result<T>,
    ) -> (io::Result<T>, bool) {
        let answer = self
            .transfer
            .with_queue(self.compute, &self.resolve, |jobs, mut queue| {
                step(&mut NvidiaBanks {
                    jobs,
                    queue: &mut queue,
                })
            });
        let kept = !self.transfer.jobs.uncertain() && !self.transfer.side.is_lost();
        (answer, kept)
    }

    /// **Runs `step` over the stream in progress**: kept only where it answered `Ok` and the queue is still there (a
    /// failed step has settled the banks).
    fn streamed(
        &mut self,
        step: impl FnOnce(&mut BankStream, &mut NvidiaBanks<'_, '_>) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(mut stream) = self.transfer.stream.take() else {
            return Err(io::Error::other("no transfer is in progress on this card"));
        };
        let (answer, kept) = self.with_banks(|banks| step(&mut stream, banks));
        if answer.is_ok() && kept {
            self.transfer.stream = Some(stream);
        } else if answer.is_ok() {
            // a queue given up under a step that answered: the copies the stream left are waited before it is dropped
            let _ = self.with_banks(|banks| stream.end(banks));
        }
        answer
    }
}

/// **The card's stream**: a bank's fill is ordered after the work the compute stream has queued.
impl LentBankStream for CardLender<'_> {
    fn begin(
        &mut self,
        (of, direction): (StreamOf, CopyDirection),
        pieces: Vec<ImagePiece>,
        bytes: usize,
    ) -> io::Result<()> {
        self.transfer.stream = None;
        let (stream, kept) =
            self.with_banks(|banks| BankStream::begin(banks, (direction, of), pieces, bytes));
        let stream = stream?;
        if !kept {
            let _ = self.with_banks(|banks| stream.end(banks));
            return Err(io::Error::other(
                "the transfer queue was given up under a bank's copy",
            ));
        }
        self.transfer.stream = Some(stream);
        Ok(())
    }

    fn carries(&self, of: StreamOf, direction: CopyDirection, pieces: &[ImagePiece]) -> bool {
        self.transfer
            .stream
            .as_ref()
            .is_some_and(|stream| stream.of() == of && stream.carries(direction, pieces))
    }

    fn read(&mut self, at: usize, into: &mut [u8]) -> io::Result<()> {
        self.streamed(|stream, banks| stream.read(banks, at, into))
    }

    fn write(&mut self, at: usize, from: &[u8]) -> io::Result<()> {
        self.streamed(|stream, banks| stream.write(banks, at, from))
    }

    fn finish(&mut self) -> io::Result<()> {
        let stream = self
            .transfer
            .stream
            .take()
            .ok_or_else(|| io::Error::other("no transfer is in progress on this card"))?;
        self.with_banks(|banks| stream.finish(banks)).0
    }

    fn end(&mut self, of: StreamOf) {
        if self
            .transfer
            .stream
            .as_ref()
            .is_some_and(|stream| stream.of() == of)
            && let Some(stream) = self.transfer.stream.take()
        {
            let _ = self.with_banks(|banks| stream.end(banks));
        }
    }

    fn lands(&self) -> bool {
        !self.transfer.jobs.uncertain() && !self.transfer.side.is_lost()
    }

    fn land(
        &mut self,
        (of, direction): (StreamOf, CopyDirection),
        pieces: &[ImagePiece],
        (bytes, at): (usize, usize),
        span: HostSpan,
    ) -> io::Result<()> {
        if self.carries(of, direction, pieces) {
            self.end(of);
        }
        self.with_banks(|banks| match direction {
            CopyDirection::Out => {
                tenta_pool_runtime::transfer::land_export(banks, pieces, bytes, at, span)
            }
            CopyDirection::In => {
                tenta_pool_runtime::transfer::land_import(banks, pieces, bytes, at, span)
            }
        })
        .0
    }

    fn hold_park_store(&mut self, bytes: usize) -> io::Result<()> {
        if self.transfer.jobs.uncertain() {
            return Err(io::Error::other(
                "the card's transfer queue went without a certain retirement: its copies may still write the store",
            ));
        }
        self.transfer
            .side
            .regions()
            .hold_park(bytes)
            .map_err(io::Error::other)
    }

    fn uncertain(&self) -> bool {
        self.transfer.jobs.uncertain()
    }
}

/// **The card's banks and its job table, as the shared stream asks them** ([`StreamBanks`]): a bank is a region of the
/// card's queue ([`bank_region`]), a bank's copy the job [`JobKey::Stream`] of the slot's pieces against that region (the
/// codec's span cut, as a move straight to a host region), its places resolved when the table submits it.
struct NvidiaBanks<'a, 'q> {
    jobs: &'a mut CardJobs,
    queue: &'a mut NvidiaCopies<'q>,
}

/// A refusal of the card as the stream's error.
fn stream_error(refusal: NvidiaRefusal) -> io::Error {
    io::Error::other(refusal.to_string())
}

impl StreamBanks for NvidiaBanks<'_, '_> {
    fn bank_bytes(&self) -> usize {
        STREAM_BANK_BYTES
    }

    fn settle(&mut self) -> io::Result<()> {
        // the banks' keys and the landing's, the one past them
        for key in 0..=LANDING_STREAM {
            // fed no further, its copies in flight waited, forgotten; a wait that fails gives the queue up in the table
            let _ = self.jobs.abandon(self.queue, JobKey::Stream(key));
        }
        if self.jobs.uncertain() || self.queue.is_lost() {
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
        let span = HostSpan {
            region: bank_region(bank),
            offset: 0,
            bytes,
        };
        self.enqueue_on(JobKey::Stream(bank as u64), direction, pieces, span)
    }

    fn wait(&mut self, bank: usize) -> io::Result<()> {
        self.wait_job(JobKey::Stream(bank as u64))
    }

    fn read(&mut self, bank: usize, at: usize, into: &mut [u8]) -> io::Result<()> {
        self.queue
            .regions()
            .read_bank(bank, at, into)
            .map_err(stream_error)
    }

    fn write(&mut self, bank: usize, at: usize, from: &[u8]) -> io::Result<()> {
        self.queue
            .regions()
            .write_bank(bank, at, from)
            .map_err(stream_error)
    }

    fn land(
        &mut self,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        span: HostSpan,
    ) -> io::Result<()> {
        // a landing is keyed past the banks' own keys, so it never meets a stream's job on the banks (AMD's key)
        let landing = JobKey::Stream(LANDING_STREAM);
        self.enqueue_on(landing, direction, pieces, span)?;
        let landed = self.wait_job(landing);
        if landed.is_err() {
            let _ = self.jobs.abandon(self.queue, landing);
        }
        landed
    }
}

impl NvidiaBanks<'_, '_> {
    /// **One job `key` of `pieces` against `span`** (the codec's span cut, a move straight to a host region), refused with
    /// no effect where a copy names a place this card does not hold.
    fn enqueue_on(
        &mut self,
        key: JobKey,
        direction: CopyDirection,
        pieces: &[ImagePiece],
        span: HostSpan,
    ) -> io::Result<()> {
        let cut = tenta_pool_runtime::transfer::copy_cut(
            self.queue.copy_bytes_most(),
            self.queue.max_batch_bytes(direction, BatchAt::Elsewhere),
        );
        let copies = tenta_pool_runtime::transfer::span_copies(pieces, &[span], direction, cut)
            .map_err(io::Error::other)?;
        // a place the queue does not hold would lose it at submission: refused here, with no effect
        if !copies.iter().all(|copy| self.queue.resolves(copy)) {
            return Err(io::Error::other(
                "a transfer copy names a place this card does not hold",
            ));
        }
        // the job's copies wait the work the compute stream has queued (an export reads what a step wrote, an import
        // writes blocks a step may still read)
        self.queue.after_compute().map_err(stream_error)?;
        let touches = pieces
            .iter()
            .filter(|piece| matches!(piece.place, Loc::Block { .. }))
            .filter_map(|piece| {
                let first = self.queue.resolve(piece.place)?;
                Some((first, DeviceAddr(first.0 + piece.bytes as u64)))
            })
            .collect();
        self.jobs
            .enqueue(
                self.queue,
                BatchAt::Elsewhere,
                key,
                direction,
                copies,
                touches,
            )
            .map_err(stream_error)
    }

    /// **Waits job `key` by the table's stall rule** and retires it where it is done.
    fn wait_job(&mut self, key: JobKey) -> io::Result<()> {
        let deadline = std::time::Instant::now() + STALL_IS_LOSS;
        match self
            .jobs
            .wait(self.queue, key, deadline)
            .map(|progress| progress.state)
        {
            Some(JobState::Done) => {
                let _ = self.jobs.retire(self.queue, key);
                Ok(())
            }
            Some(JobState::Pending) => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "a transfer copy did not complete",
            )),
            _ => Err(io::Error::other("a transfer copy failed")),
        }
    }
}

/// **Whether every host region range `copies` name is one `held` answers registered** (`(region, offset, bytes)`); a
/// card or store place is the resolve's at submission.
fn regions_named(copies: &[CopyOp], held: impl Fn(HostRegionId, u64, u64) -> bool) -> bool {
    copies.iter().all(|copy| {
        [copy.src, copy.dst].into_iter().all(|place| match place {
            Loc::Region { region, offset } => held(region, offset, copy.bytes),
            _ => true,
        })
    })
}

impl super::Engine {
    /// The staging banks the card's transfer side page-locked at the engine's start.
    #[cfg(test)]
    pub(crate) fn staging_banks(&self) -> usize {
        self.transfer.side.staging_banks()
    }

    /// **This engine's card transfer lent for one word** (its card, its compute stream, where its blocks lie now).
    pub(crate) fn card_transfer(&mut self) -> CardLender<'_> {
        let resolve = self.pool_resolve();
        CardLender {
            transfer: &mut self.transfer,
            card: &self.card,
            compute: &self.stream,
            resolve,
        }
    }

    /// **The card ranges of `slot`'s state page, in the snapshot page's order** (every delta layer's window, then its
    /// state, `Engine::snapshot_slot`'s layout): `None` for a seat that holds no page or an engine with no recurrence.
    pub(crate) fn state_page_spots(&self, slot: usize) -> Option<Vec<(u64, u64)>> {
        let page = self.page_held(slot)?;
        Some(self.page_spots(page))
    }

    /// **[`Self::state_page_spots`] of the page `slot` takes for an image written into it**: the seat's page taken where
    /// it holds none, and the prompt pass's interior pages forgotten, as `Engine::restore_slot` does before it writes.
    ///
    /// # Errors
    /// A slot outside the limits, or no page to take.
    pub(crate) fn take_state_page_spots(&self, slot: usize) -> super::R<Vec<(u64, u64)>> {
        if slot >= self.limits.seats {
            return Err(super::EngineError(format!(
                "seat {slot} is outside the limits"
            )));
        }
        let page = self.page_for(slot)?;
        self.forget_interior();
        Ok(self.page_spots(page))
    }

    fn page_spots(&self, page: usize) -> Vec<(u64, u64)> {
        let window = self.shape.taps as usize * super::channels(&self.shape) as usize * 4;
        let state = self.state_bytes_per_seat();
        self.layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                super::Mixer::Delta {
                    window: w,
                    state: s,
                    ..
                } => Some([
                    (w.address() + (page * window) as u64, window as u64),
                    (s.address() + (page * state) as u64, state as u64),
                ]),
                _ => None,
            })
            .flatten()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(src: Loc, dst: Loc, bytes: u64) -> CopyOp {
        CopyOp { src, dst, bytes }
    }

    /// Bytes of one pool block of one arena in the codec tests below.
    const BLOCK_BYTES: u64 = 24;

    /// **Host "pools" a resolve places at `(arena + 1) << 32`**: `arenas` arenas of `blocks` blocks, each byte a pattern of
    /// its arena and offset.
    fn host_pools(arenas: usize, blocks: u32) -> (Vec<Vec<u8>>, NvidiaResolve) {
        let pools = (0..arenas)
            .map(|arena| {
                (0..blocks as usize * BLOCK_BYTES as usize)
                    .map(|at| (at * 7 + arena * 31 + 1) as u8)
                    .collect()
            })
            .collect();
        let resolve = NvidiaResolve {
            pools: (0..arenas as u64).map(|arena| (arena + 1) << 32).collect(),
            block_bytes: BLOCK_BYTES,
            arena_block_bytes: Vec::new(),
            resident: blocks,
            store: None,
            pages: Vec::new(),
            mapped: blocks,
            disk: None,
        };
        (pools, resolve)
    }

    /// **The key/value image the window copies read** (`Engine::visit_blocks`'s order): every cached layer's key pool
    /// over the blocks' runs, then its value pool.
    fn window_order(pools: &[Vec<u8>], layers: usize, blocks: &[u32]) -> Vec<u8> {
        let mut image = Vec::new();
        for layer in 0..layers {
            for pool in [&pools[2 * layer], &pools[2 * layer + 1]] {
                for block in blocks {
                    let at = *block as usize * BLOCK_BYTES as usize;
                    image.extend_from_slice(&pool[at..at + BLOCK_BYTES as usize]);
                }
            }
        }
        image
    }

    /// **Host banks over the host pools**: a bank's copy is the codec's span cut against the bank as a region, each
    /// copy's card side resolved and copied at once; a landing copies into `landed` as its region.
    struct HostBanks<'a> {
        pools: &'a mut [Vec<u8>],
        resolve: &'a NvidiaResolve,
        banks: [Vec<u8>; STREAM_BANKS],
        landed: Vec<u8>,
        cut: u64,
    }

    /// **`copies` run at once between the host pools and `host`**, the region `region` (each copy's card side resolved).
    fn run_copies(
        (pools, resolve): (&mut [Vec<u8>], &NvidiaResolve),
        copies: Vec<CopyOp>,
        direction: CopyDirection,
        (host, region): (&mut [u8], HostRegionId),
        cut: u64,
    ) {
        for copy in copies {
            assert!(copy.bytes <= cut, "a copy past the cut");
            let (card, host_place) = match direction {
                CopyDirection::Out => (copy.src, copy.dst),
                CopyDirection::In => (copy.dst, copy.src),
            };
            let Loc::Region {
                region: named,
                offset,
            } = host_place
            else {
                panic!("a copy names its region");
            };
            assert_eq!(named, region);
            let address = resolve.resolve(card).expect("a placed block").0;
            let (arena, at) = (
                (address >> 32) as usize - 1,
                (address & 0xffff_ffff) as usize,
            );
            let (offset, length) = (offset as usize, copy.bytes as usize);
            let pool = &mut pools[arena][at..at + length];
            let staged = &mut host[offset..offset + length];
            match direction {
                CopyDirection::Out => staged.copy_from_slice(pool),
                CopyDirection::In => pool.copy_from_slice(staged),
            }
        }
    }

    impl StreamBanks for HostBanks<'_> {
        fn bank_bytes(&self) -> usize {
            self.banks[0].len()
        }

        fn settle(&mut self) -> io::Result<()> {
            Ok(())
        }

        fn enqueue(
            &mut self,
            bank: usize,
            direction: CopyDirection,
            pieces: &[ImagePiece],
            bytes: usize,
        ) -> io::Result<()> {
            let spans = [HostSpan {
                region: bank_region(bank),
                offset: 0,
                bytes,
            }];
            let copies =
                tenta_pool_runtime::transfer::span_copies(pieces, &spans, direction, self.cut)
                    .map_err(io::Error::other)?;
            run_copies(
                (self.pools, self.resolve),
                copies,
                direction,
                (&mut self.banks[bank], bank_region(bank)),
                self.cut,
            );
            Ok(())
        }

        fn wait(&mut self, _bank: usize) -> io::Result<()> {
            Ok(())
        }

        fn read(&mut self, bank: usize, at: usize, into: &mut [u8]) -> io::Result<()> {
            into.copy_from_slice(&self.banks[bank][at..at + into.len()]);
            Ok(())
        }

        fn write(&mut self, bank: usize, at: usize, from: &[u8]) -> io::Result<()> {
            self.banks[bank][at..at + from.len()].copy_from_slice(from);
            Ok(())
        }

        fn land(
            &mut self,
            direction: CopyDirection,
            pieces: &[ImagePiece],
            span: HostSpan,
        ) -> io::Result<()> {
            let copies =
                tenta_pool_runtime::transfer::span_copies(pieces, &[span], direction, self.cut)
                    .map_err(io::Error::other)?;
            let end = span.offset as usize + span.bytes;
            if self.landed.len() < end {
                self.landed.resize(end, 0);
            }
            run_copies(
                (self.pools, self.resolve),
                copies,
                direction,
                (&mut self.landed, span.region),
                self.cut,
            );
            Ok(())
        }
    }

    /// **The banks' image is the window copies' byte for byte, both ways**: three cached layers over blocks in four runs
    /// (one out of order), moved through banks of 40 bytes in copies of at most 7, read out in windows of 13 and written
    /// back in windows of 11 into zeroed pools, which then hold every block's bytes as they were.
    #[test]
    fn the_banks_move_the_key_value_part_in_the_window_copies_order() {
        const LAYERS: usize = 3;
        let (mut pools, resolve) = host_pools(2 * LAYERS, 10);
        let blocks = [7, 2, 3, 4, 9, 0];
        let expected = window_order(&pools, LAYERS, &blocks);
        let pieces =
            kv_pieces(&resolve, LAYERS, (BLOCK_BYTES, BLOCK_BYTES), &blocks).expect("pieces");
        assert_eq!(
            pieces.iter().map(|piece| piece.bytes).sum::<usize>(),
            expected.len()
        );
        let original = pools.clone();

        let mut banks = HostBanks {
            pools: &mut pools,
            resolve: &resolve,
            banks: [vec![0; 40], vec![0; 40]],
            landed: Vec::new(),
            cut: 7,
        };
        let mut stream = BankStream::begin(
            &mut banks,
            (CopyDirection::Out, StreamOf::Seat),
            pieces.clone(),
            expected.len(),
        )
        .expect("an export");
        let mut read = vec![0_u8; expected.len()];
        for (index, window) in read.chunks_mut(13).enumerate() {
            stream
                .read(&mut banks, index * 13, window)
                .expect("a window");
        }
        assert_eq!(read, expected, "the export is the window copies' image");

        for pool in banks.pools.iter_mut() {
            pool.fill(0);
        }
        let mut stream = BankStream::begin(
            &mut banks,
            (CopyDirection::In, StreamOf::Seat),
            pieces,
            expected.len(),
        )
        .expect("an import");
        for (index, window) in expected.chunks(11).enumerate() {
            stream
                .write(&mut banks, index * 11, window)
                .expect("a window");
        }
        stream.finish(&mut banks).expect("the import lands");
        for block in blocks {
            let at = block as usize * BLOCK_BYTES as usize;
            for (arena, pool) in pools.iter().enumerate() {
                assert_eq!(
                    pool[at..at + BLOCK_BYTES as usize],
                    original[arena][at..at + BLOCK_BYTES as usize],
                    "arena {arena}, block {block}"
                );
            }
        }
    }

    /// **An arena past the layers follows every key and value, at its own bytes a block** (the `Stream` engine's indexer
    /// lanes): two layers of 24-byte blocks and two lanes of 6 over blocks in three runs. The pieces cover the image without
    /// a gap, and each names the block's own bytes in its arena; a resolve of equal arenas answers what it did.
    #[test]
    fn the_lanes_past_the_layers_follow_the_keys_and_values() {
        const LAYERS: usize = 2;
        const LANE_BYTES: u64 = 6;
        let (_, mut resolve) = host_pools(2 * LAYERS + 2, 10);
        let blocks = [7_u32, 2, 3, 0];
        resolve.arena_block_bytes = [BLOCK_BYTES; 2 * LAYERS]
            .into_iter()
            .chain([LANE_BYTES; 2])
            .collect();
        let pieces =
            kv_pieces(&resolve, LAYERS, (BLOCK_BYTES, BLOCK_BYTES), &blocks).expect("pieces");
        let mut expected = Vec::new();
        for arena in 0..2 * LAYERS + 2 {
            let one = resolve.block_of(arena);
            for block in blocks {
                let first = resolve.pools[arena] + u64::from(block) * one;
                expected.extend(first..first + one);
            }
        }
        let mut addresses = Vec::new();
        for piece in &pieces {
            assert_eq!(piece.image, addresses.len(), "no gap and no overlap");
            let first = resolve.resolve(piece.place).expect("a card place").0;
            addresses.extend(first..first + piece.bytes as u64);
        }
        assert_eq!(addresses, expected);
    }

    /// **No block is no piece, and no piece is of no byte**: a stream over no block refuses to begin, the word's miss.
    #[test]
    fn a_run_of_no_byte_is_no_piece() {
        let (_, resolve) = host_pools(2, 4);
        assert!(
            kv_pieces(&resolve, 1, (BLOCK_BYTES, BLOCK_BYTES), &[])
                .expect("pieces")
                .is_empty()
        );
        let pieces =
            kv_pieces(&resolve, 1, (BLOCK_BYTES, BLOCK_BYTES), &[1, 2, 0]).expect("pieces");
        assert!(!pieces.is_empty() && pieces.iter().all(|piece| piece.bytes != 0));
        let (mut pools, _) = host_pools(2, 4);
        let mut banks = HostBanks {
            pools: &mut pools,
            resolve: &resolve,
            banks: [vec![0; 40], vec![0; 40]],
            landed: Vec::new(),
            cut: 7,
        };
        assert!(
            BankStream::begin(
                &mut banks,
                (CopyDirection::Out, StreamOf::Seat),
                Vec::new(),
                0
            )
            .is_err()
        );
    }

    /// **A copy naming a region range the card has not registered is refused before the table takes it**: only a
    /// range wholly inside a registered region passes, on either side of a copy, and card places are not asked.
    #[test]
    fn a_copy_naming_an_unregistered_region_range_is_refused_before_it_is_queued() {
        let held = |region: HostRegionId, offset: u64, bytes: u64| {
            region == HostRegionId(1) && offset + bytes <= 4096
        };
        let card = Loc::Block {
            arena: tenta_pool_runtime::ArenaId(0),
            block: 3,
            offset: 0,
        };
        let inside = Loc::Region {
            region: HostRegionId(1),
            offset: 1024,
        };
        let unknown = Loc::Region {
            region: HostRegionId(2),
            offset: 0,
        };
        let past = Loc::Region {
            region: HostRegionId(1),
            offset: 4000,
        };
        assert!(regions_named(
            &[copy(card, inside, 2048), copy(inside, card, 2048)],
            held
        ));
        assert!(!regions_named(
            &[copy(card, inside, 2048), copy(card, unknown, 16)],
            held
        ));
        assert!(!regions_named(&[copy(unknown, card, 16)], held));
        assert!(!regions_named(&[copy(card, past, 200)], held));
        assert!(regions_named(&[copy(card, card, 16)], held));
    }

    /// **A job's copies run behind what the engine's stream had queued before it**, both ways: an export reads the block and the
    /// page as the stream's last write leaves them, and an import stays over the zeros that were queued before it. The stream is
    /// held back by fills of a buffer of its own, so that copies in no order would be done first.
    ///
    /// **Mutation.** Take `after_compute` out of [`CardLender::enqueue`]: the export brings the bytes from before the write.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn a_job_runs_behind_what_the_engines_stream_has_queued() {
        use tenta_pool_runtime::HostRegions as _;
        const BLOCK: usize = 1 << 20;
        const PAGE: usize = 2 << 20;
        const HELD_BACK: usize = 256 << 20;
        const FILLS: usize = 200;
        let driver = crate::driver::Driver::load().expect("the driver");
        let card = driver.open(0).expect("a card");
        let compute = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let [block, page, slow] =
            [BLOCK, PAGE, HELD_BACK].map(|bytes| card.alloc(bytes).expect("room on the card"));
        let mut transfer = TransferJobs::new(&card, false).expect("the card's jobs");
        let mut lender = CardLender {
            transfer: &mut transfer,
            card: &card,
            compute: &compute,
            resolve: NvidiaResolve {
                pools: vec![block.address()],
                block_bytes: BLOCK as u64,
                arena_block_bytes: Vec::new(),
                resident: 1,
                store: None,
                pages: Vec::new(),
                mapped: 1,
                disk: None,
            },
        };
        let region = lender
            .regions()
            .register(crate::driver::leaked_host_pages(BLOCK + PAGE))
            .expect("a region");
        let places = [&block, &page];
        let queue_fill = |byte: u8| {
            let fill = |buffer: &crate::driver::DeviceBuffer| {
                let whole = buffer.view(0, buffer.len()).expect("the whole buffer");
                whole.fill_async(byte, &compute).expect("a queued fill");
            };
            (0..FILLS).for_each(|_| fill(&slow));
            places.into_iter().for_each(fill);
            let end = card.create_event().expect("an event");
            end.record(Some(&compute)).expect("the end of the fills");
            end
        };
        for (ticket, toward) in [(1, CopyDirection::Out), (2, CopyDirection::In)] {
            // what stood on the card before: neither the export's bytes nor the import's
            for place in places {
                place.fill(0x11).expect("the bytes before");
            }
            card.synchronize().expect("the card at rest");
            let brought = if toward == CopyDirection::Out {
                0
            } else {
                0x77
            };
            let all = 0..(BLOCK + PAGE) as u64;
            let held = lender.regions().host_slice(region, all.clone());
            held.expect("the region").fill(brought);
            let written = queue_fill(0xa5);
            let slot = lender.name_pages(ticket, &[(page.address(), PAGE as u64)])[0];
            let arena = tenta_pool_runtime::ArenaId(0);
            let on_card = [
                Loc::Block {
                    arena,
                    block: 0,
                    offset: 0,
                },
                Loc::Record {
                    arena: super::super::pool_device::SNAPSHOT_PAGES,
                    slot,
                    offset: 0,
                },
            ];
            let on_host = [0, BLOCK as u64].map(|offset| Loc::Region { region, offset });
            let copies = (0..2).map(|at| {
                let (src, dst) = match toward {
                    CopyDirection::Out => (on_card[at], on_host[at]),
                    CopyDirection::In => (on_host[at], on_card[at]),
                };
                copy(src, dst, [BLOCK, PAGE][at] as u64)
            });
            lender
                .enqueue(ticket, toward, copies.collect(), Vec::new())
                .expect("the job");
            assert!(
                !written.is_done().expect("the fills' state"),
                "the stream was done before the job was queued: the test shows nothing"
            );
            while lender.retire(ticket).expect("the job").state == JobState::Pending {
                std::thread::yield_now();
            }
            card.synchronize().expect("the card at rest");
            if toward == CopyDirection::Out {
                let held = lender.regions().host_slice(region, all);
                let held = held.expect("the region");
                assert!(
                    held.iter().all(|&byte| byte == 0xa5),
                    "an export from before the write"
                );
            } else {
                for place in places {
                    let mut seen = vec![0; place.len()];
                    place.read(&mut seen).expect("the card's bytes");
                    assert!(
                        seen.iter().all(|&byte| byte == 0x77),
                        "an import under what was queued before it"
                    );
                }
            }
        }
    }
}
