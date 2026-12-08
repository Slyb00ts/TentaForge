// =============================================================================
// File: pool_spill.rs
// Description: The Apple GPU's side of the pool's copy queue and spill roads (ADR-0069 B3, commit 2 of 3): the arenas'
//              shared storage as the host copy thread's places, the queue's device, the key/value disk tier made at
//              pool set-up, and the engine's backing as the shared spill and room roads' host.
// Example: pool_spill::attach_disk_store(&mut engine, directory, disk_bytes, sealed, rows)?;
// =============================================================================

//! The job table and the card's queue are [`crate::pool_copies`]'s (every build has them: group 44's words use them);
//! what reaches Metal's memory is here.

use crate::device::MetalBuffer;
use crate::ffi::SharedMemory;
use crate::pool_copies::{
    IMPORT_SPILL_JOB_WAIT, LOG_PREFIX, PoolCardQueue, PoolJobs, PoolSpillRule, PoolStore,
    STEP_SPILL_JOB_WAIT, arena_base, arena_of, disk_slots, job_refused, queue_lost,
};
use crate::pool_view::{
    AppleArenas, AppleBacking, ArenaHost, ordinary_busy, pool_refusal_of, torn_of,
};
use crate::refusal::{AppleRefusal, AppleResult};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};
use tenta_cache::device_ledger::Account;
use tenta_pool_runtime::host_copy::{
    HostCopyCard, HostCopyDevice, HostCopyLimits, HostCopyQueue, HostPlaces,
};
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ArenaKind, CardJobs, ComputeOrder, CopyOp, Cut, CutDone, CutError,
    DeviceAddr, DeviceCaps, DeviceErrors, ExtentsMapped, InFlight, JobError, JobsPerCall, KvDisk,
    KvDiskGeometry, LendJobs, Loc, MapOutcome, MoveHolds, PoolArena, PoolConstants, PoolRefusal,
    Resolve, RowTable, SpillConstants, SpillDevice, SpillHost,
};

/// **The place of the stream window's keys in the copy queue's places** (ADR-0069 B3, commit 3): past every arena a
/// pool cuts, so a re-cut's swap of the arenas never moves it; the values' window is the next place.
pub(crate) const WINDOW_KEYS_PLACE: usize = 1 << 20;

/// The place of the stream window's values ([`WINDOW_KEYS_PLACE`]'s next).
pub(crate) const WINDOW_VALUES_PLACE: usize = WINDOW_KEYS_PLACE + 1;

/// **The batches the copy thread holds in flight**: one queued behind the one it runs.
const COPY_BATCHES: usize = 2;

// ---- the places -----------------------------------------------------------------------------------------------------

/// One arena's buffer as the copy thread reaches it.
struct Place {
    memory: Arc<SharedMemory>,
    block_bytes: u64,
}

/// **The arenas' buffers of the moment, held by retain** ([`HostPlaces`]): swapped after every re-cut; a buffer the
/// engine dropped stays alive while the thread holds it.
#[derive(Default)]
pub(crate) struct AppleHostPlaces {
    arenas: Mutex<Vec<Place>>,
    /// **A pass's stream window** (ADR-0069 B3, commit 3; the dense or the hybrid engine's): its key and value buffers at
    /// [`WINDOW_KEYS_PLACE`] and on, registered once at the engine's cut; a swap of the arenas leaves them.
    windows: Mutex<Vec<Place>>,
}

impl AppleHostPlaces {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Place>> {
        self.arenas.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_windows(&self) -> std::sync::MutexGuard<'_, Vec<Place>> {
        self.windows.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// **Holds the stream window's buffers** (`(block bytes, buffer)`, keys then values) at [`WINDOW_KEYS_PLACE`] and
    /// on, from now on.
    pub(crate) fn set_windows(&self, windows: &[(u64, &MetalBuffer)]) {
        *self.lock_windows() = windows
            .iter()
            .map(|(block_bytes, buffer)| Place {
                memory: Arc::new(buffer.shared_memory()),
                block_bytes: *block_bytes,
            })
            .collect();
    }

    /// `(block bytes, memory)` of place `place`: an arena, or a window past [`WINDOW_KEYS_PLACE`].
    fn held(&self, place: usize) -> Option<(u64, Arc<SharedMemory>)> {
        let of = |held: &Place| (held.block_bytes, Arc::clone(&held.memory));
        match place.checked_sub(WINDOW_KEYS_PLACE) {
            Some(window) => self.lock_windows().get(window).map(of),
            None => self.lock().get(place).map(of),
        }
    }

    /// **Holds `arenas` (`(block bytes, buffer)` in arena order) from now on.**
    pub(crate) fn swap(&self, arenas: &[(u64, &MetalBuffer)]) {
        *self.lock() = arenas
            .iter()
            .map(|(block_bytes, buffer)| Place {
                memory: Arc::new(buffer.shared_memory()),
                block_bytes: *block_bytes,
            })
            .collect();
    }

    /// `(block bytes, bytes held)` of arena `place`.
    fn arena(&self, place: usize) -> Option<(u64, u64)> {
        self.held(place)
            .map(|(block_bytes, memory)| (block_bytes, memory.len() as u64))
    }

    /// The memory and the offset `bytes` from `at` lie in, whole.
    fn place(&self, at: DeviceAddr, bytes: u64) -> Option<(Arc<SharedMemory>, usize, usize)> {
        let (arena, offset) = arena_of(at)?;
        let (_, memory) = self.held(arena)?;
        let end = offset.checked_add(bytes)?;
        if end > memory.len() as u64 {
            return None;
        }
        Some((
            memory,
            usize::try_from(offset).ok()?,
            usize::try_from(bytes).ok()?,
        ))
    }
}

fn not_held(at: DeviceAddr, bytes: u64) -> io::Error {
    io::Error::other(format!(
        "{bytes} B at {:#x} are not memory the pool's arenas hold",
        at.0
    ))
}

impl HostPlaces for AppleHostPlaces {
    fn holds(&self, at: DeviceAddr, bytes: u64) -> bool {
        self.place(at, bytes).is_some()
    }

    fn copy(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()> {
        let (to, to_at, count) = self.place(dst, bytes).ok_or_else(|| not_held(dst, bytes))?;
        let (from, from_at, _) = self.place(src, bytes).ok_or_else(|| not_held(src, bytes))?;
        if to.copy_from(to_at, &from, from_at, count) {
            Ok(())
        } else {
            Err(not_held(dst, bytes))
        }
    }

    fn read_with(
        &self,
        src: DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let (memory, at, count) = self.place(src, bytes).ok_or_else(|| not_held(src, bytes))?;
        memory
            .read_with(at, count, |from| read(from))
            .unwrap_or_else(|| Err(not_held(src, bytes)))
    }

    fn write_with(
        &self,
        dst: DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let (memory, at, count) = self.place(dst, bytes).ok_or_else(|| not_held(dst, bytes))?;
        memory
            .write_with(at, count, |to| write(to))
            .unwrap_or_else(|| Err(not_held(dst, bytes)))
    }
}

/// **The host copy queue's device**: places resolved over the arenas' buffers of the moment (the swapped places, the
/// same numbers the arena view answers).
pub(crate) struct AppleHostCopy {
    places: Arc<AppleHostPlaces>,
}

impl DeviceErrors for AppleHostCopy {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        pool_refusal_of(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        torn_of(error)
    }
}

impl Resolve for AppleHostCopy {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        let place = arena.0 as usize;
        let Some((block_bytes, held)) = self.places.arena(place).filter(|(bytes, _)| *bytes > 0)
        else {
            return Vec::new();
        };
        let end = (u64::from(first) + u64::from(count)) * block_bytes;
        if count == 0 || end > held {
            return Vec::new();
        }
        vec![(
            DeviceAddr(arena_base(place) + u64::from(first) * block_bytes),
            u64::from(count) * block_bytes,
        )]
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            return None;
        };
        let index = arena.0 as usize;
        let (block_bytes, held) = self.places.arena(index)?;
        let at = u64::from(block) * block_bytes + offset;
        (offset < block_bytes && at < held).then(|| DeviceAddr(arena_base(index) + at))
    }
}

impl HostCopyDevice for AppleHostCopy {
    /// **Nothing is open**: every pass completes inside its word (the module's note).
    fn finish_compute(&mut self) -> AppleResult<()> {
        Ok(())
    }

    fn job_refused(error: JobError<AppleRefusal>) -> AppleRefusal {
        job_refused(error)
    }

    fn lost(detail: String) -> AppleRefusal {
        queue_lost(detail)
    }
}

/// **The copy queue's places swapped to `arenas`** (the engine's buffers of the moment); nothing without a store.
pub(crate) fn swap_places(jobs: &PoolJobs, arenas: &[(ArenaKind, &MetalBuffer)]) {
    if let Some(store) = jobs.store() {
        let blocks: Vec<(u64, &MetalBuffer)> = arenas
            .iter()
            .enumerate()
            .map(|(place, (_, buffer))| {
                (
                    store
                        .disk
                        .geometry()
                        .block_bytes_of(ArenaId(u32::try_from(place).unwrap_or(u32::MAX)))
                        .unwrap_or(0),
                    *buffer,
                )
            })
            .collect();
        store.places.swap(&blocks);
    }
}

/// One block's bytes of each of `host`'s arenas, in arena order.
fn arena_block_bytes<H: ArenaHost>(host: &H) -> Vec<u64> {
    let paging = host.pool().paging();
    host.arenas()
        .into_iter()
        .map(|(kind, _)| match kind {
            ArenaKind::Key { .. } => paging.key_block_bytes() as u64,
            ArenaKind::Value { .. } => paging.value_block_bytes() as u64,
            ArenaKind::Records | ArenaKind::RingBank => 0,
        })
        .collect()
}

/// **Gives `host`'s pool the key/value disk tier at pool set-up** (role 21's `kv_disk_bytes` in `directory`, the
/// load's group 46 directory), before any seat maps a block: `slots = disk_bytes / one block of every arena`, the
/// block table's store of them (its ids from the pool's block count up, fixed at set-up), the tier's file over them
/// (sealed where `sealed`), and the copy queue over the arenas with the tier behind it. `rows` is the widest step's positions (the keep
/// tail of [`PoolSpillRule::for_rows`]).
///
/// # Errors
/// A tier of no slot, a second store, a pool that maps a block already, a file the directory refuses, a copy thread
/// the system refuses: each by name.
pub(crate) fn attach_disk_store<H: ArenaHost>(
    host: &mut H,
    directory: &std::path::Path,
    disk_bytes: u64,
    sealed: bool,
    rows: usize,
) -> AppleResult<()> {
    if host.pool().jobs().has_store() {
        return Err(AppleRefusal::PrecisionRefused(
            "a second key/value disk store on one pool".to_owned(),
        ));
    }
    if host.pool().held_extent()? > 0 {
        return Err(AppleRefusal::PrecisionRefused(
            "a key/value disk store given to a pool that maps a block already".to_owned(),
        ));
    }
    let block_bytes = arena_block_bytes(host);
    let slots = disk_slots(disk_bytes, &block_bytes)?;
    let rule = PoolSpillRule::for_rows(rows, crate::engine::CACHE_BLOCK_POSITIONS as usize);
    let (first, card) = host.pool_mut().add_store(slots as usize, rule.keep)?;
    let disk = KvDisk::create(
        directory,
        KvDiskGeometry {
            first,
            slots,
            block_bytes,
        },
    )
    // sealed exactly where the plan asks it (role 21's `parameters[1]`): unsealed by default, the owner's rule
    .and_then(|disk| if sealed { disk.sealed() } else { Ok(disk) })
    .map(Arc::new)
    .map_err(|error| {
        AppleRefusal::PrecisionRefused(format!(
            "the key/value disk tier's file in {} could not be made: {error}",
            directory.display()
        ))
    })?;
    let places = Arc::new(AppleHostPlaces::default());
    let queue = HostCopyQueue::start(
        AppleHostCopy {
            places: Arc::clone(&places),
        },
        Arc::clone(&places) as Arc<dyn HostPlaces>,
        HostCopyLimits::default(),
        &HostCopyCard::new(COPY_BATCHES),
    )
    .map_err(|error| {
        AppleRefusal::NotComputed(format!("the pool's copy thread was refused: {error}"))
    })?
    .with_disk(Arc::clone(&disk));
    host.pool_mut()
        .jobs_mut()
        .set_store(PoolStore::new(queue, places, disk, rule));
    swap_places(host.pool().jobs(), &host.arenas());
    // the tier's rule as a cell's reader needs it: a request whose need passes `tier_card_blocks` is the one streamed
    // from the tier, every other is promised the card alone and waits for it
    let (p, records, caches) = host.pool().budget().map_or((0, 0, 0), |budget| {
        (
            budget.p(),
            host.pool().budget_records().unwrap_or(0),
            host.pool().budget_caches().unwrap_or(0),
        )
    });
    eprintln!(
        "{LOG_PREFIX} kv_disk_tier slots={slots} first={first} tier_card_blocks={card} tier_floor_blocks={} p={p} records={records} \
         caches={caches} committed={} sealed={sealed}",
        rule.keep,
        host.pool().committed_blocks()
    );
    Ok(())
}

// ---- the spill roads' device ----------------------------------------------------------------------------------------

/// **The engine's arenas shared by the spill device's views** (each call borrows them for its own length).
type Shared<'a, H> = Rc<RefCell<AppleArenas<'a, H>>>;

/// **The arenas as a spill road reaches them**, the pool's account answered by reference.
pub(crate) struct PoolSpillArena<'a, H: ArenaHost> {
    arenas: Shared<'a, H>,
    account: Option<Arc<Account>>,
}

/// **The compute order as a spill road reaches it.**
pub(crate) struct PoolSpillCompute<'a, H: ArenaHost> {
    arenas: Shared<'a, H>,
}

/// **The card's jobs and copy queue lent per call** ([`LendJobs`]): the pool's [`PoolJobs`].
pub(crate) struct PoolSpillJobs<'a, H: ArenaHost> {
    arenas: Shared<'a, H>,
}

/// **The engine as the shared spill and room roads' device** (`SpillDevice`): the arenas, the compute order, the
/// card's jobs and the pool's constants.
pub(crate) struct AppleSpillDevice<'a, H: ArenaHost> {
    arena: PoolSpillArena<'a, H>,
    compute: PoolSpillCompute<'a, H>,
    queue: JobsPerCall<PoolSpillJobs<'a, H>>,
    constants: PoolConstants,
}

/// **The pool's constants for the spill roads**: the store's rule (a keep tail of `rule.keep` blocks), the granule of
/// the pool's account.
pub(crate) fn pool_constants(rule: PoolSpillRule, granule: u64) -> PoolConstants {
    let block = crate::engine::CACHE_BLOCK_POSITIONS as usize;
    PoolConstants {
        extents: tenta_cache::kv_extents::ExtentConstants {
            block_positions: block,
            extent_bytes: 0,
            granule,
            page_bytes: crate::platform::page_bytes().unwrap_or(16 << 10),
            most_pieces: u64::MAX,
            extents_in_p: 1,
        },
        spill: Some(SpillConstants {
            spill_blocks: rule.quantum,
            step_spill_wait: STEP_SPILL_JOB_WAIT,
            import_spill_wait: IMPORT_SPILL_JOB_WAIT,
        }),
        copies_a_compute_submit: usize::MAX,
        // the keep tail is the prompt pass's blocks and one more
        prompt_pass: rule.keep.saturating_sub(1) * block,
        store: None,
        log_prefix: LOG_PREFIX,
    }
}

macro_rules! apple_errors {
    ($($view:ident),*) => {$(
        impl<H: ArenaHost> DeviceErrors for $view<'_, H> {
            type Error = AppleRefusal;

            fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
                pool_refusal_of(refusal)
            }

            fn is_ordinary_busy(error: &AppleRefusal) -> bool {
                ordinary_busy(error)
            }

            fn torn(error: AppleRefusal) -> AppleRefusal {
                torn_of(error)
            }
        }
    )*};
}

apple_errors!(PoolSpillArena, PoolSpillCompute, AppleSpillDevice);

impl<H: ArenaHost> PoolArena for PoolSpillArena<'_, H> {
    fn caps(&self) -> DeviceCaps {
        self.arenas.borrow().caps()
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        self.arenas.borrow().geometry()
    }

    fn account(&self) -> Option<&Account> {
        self.account.as_deref()
    }

    fn map_extent(&mut self, index: u32) -> AppleResult<MapOutcome> {
        self.arenas.borrow_mut().map_extent(index)
    }

    fn map_extents(&mut self, first: u32, count: u32) -> AppleResult<ExtentsMapped> {
        self.arenas.borrow_mut().map_extents(first, count)
    }

    fn unmap_extent(&mut self, index: u32) -> AppleResult<bool> {
        self.arenas.borrow_mut().unmap_extent(index)
    }

    fn map_host_extent(&mut self, index: u32) -> AppleResult<bool> {
        self.arenas.borrow_mut().map_host_extent(index)
    }

    fn retired(&mut self) -> u64 {
        self.arenas.borrow_mut().retired()
    }

    fn free_now(&mut self) -> u64 {
        self.arenas.borrow_mut().free_now()
    }

    fn relocates_by(&self) -> tenta_pool_runtime::RelocationRule {
        self.arenas.borrow().relocates_by()
    }

    fn cuts_whole(&self) -> bool {
        self.arenas.borrow().cuts_whole()
    }

    fn cut_whole(&mut self, cut: Cut<'_>) -> Option<Result<CutDone, CutError<AppleRefusal>>> {
        self.arenas.borrow_mut().cut_whole(cut)
    }
}

impl<H: ArenaHost> Resolve for PoolSpillArena<'_, H> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.arenas.borrow().pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.arenas.borrow().resolve(place)
    }
}

impl<H: ArenaHost> Resolve for PoolSpillCompute<'_, H> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.arenas.borrow().pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.arenas.borrow().resolve(place)
    }
}

impl<H: ArenaHost> ComputeOrder for PoolSpillCompute<'_, H> {
    fn quiesce(&mut self) -> AppleResult<()> {
        self.arenas.borrow_mut().quiesce()
    }

    fn in_flight(&self) -> InFlight {
        self.arenas.borrow().in_flight()
    }

    /// **The card's jobs touching the arenas run to their end** before a cut moves blocks.
    fn settle_copy_jobs(&mut self) -> AppleResult<()> {
        self.arenas.borrow_mut().settle_copy_jobs()
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> AppleResult<()> {
        self.arenas.borrow_mut().copy_now(copies)
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> AppleResult<()> {
        self.arenas.borrow_mut().send_row(table, at, bytes)
    }
}

impl<H: ArenaHost> LendJobs for PoolSpillJobs<'_, H> {
    type Error = AppleRefusal;
    type Queue<'q>
        = PoolCardQueue<'q>
    where
        Self: 'q;

    fn with<R>(&self, call: impl for<'q> FnOnce(&mut CardJobs, &mut PoolCardQueue<'q>) -> R) -> R {
        let mut arenas = self.arenas.borrow_mut();
        arenas.host_mut().pool_mut().jobs_mut().lend(call)
    }

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        pool_refusal_of(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        torn_of(error)
    }

    fn lost(detail: String) -> AppleRefusal {
        queue_lost(detail)
    }
}

impl<'a, H: ArenaHost> SpillDevice for AppleSpillDevice<'a, H> {
    type Arena = PoolSpillArena<'a, H>;
    type Compute = PoolSpillCompute<'a, H>;
    type Queue = JobsPerCall<PoolSpillJobs<'a, H>>;

    fn arena(&self) -> &PoolSpillArena<'a, H> {
        &self.arena
    }

    fn compute(&self) -> &PoolSpillCompute<'a, H> {
        &self.compute
    }

    fn compute_mut(&mut self) -> &mut PoolSpillCompute<'a, H> {
        &mut self.compute
    }

    fn queue(&self) -> &JobsPerCall<PoolSpillJobs<'a, H>> {
        &self.queue
    }

    fn queue_mut(&mut self) -> &mut JobsPerCall<PoolSpillJobs<'a, H>> {
        &mut self.queue
    }

    fn constants(&self) -> &PoolConstants {
        &self.constants
    }

    fn split_mut(
        &mut self,
    ) -> (
        &mut PoolSpillArena<'a, H>,
        &mut PoolSpillCompute<'a, H>,
        &mut JobsPerCall<PoolSpillJobs<'a, H>>,
    ) {
        (&mut self.arena, &mut self.compute, &mut self.queue)
    }
}

// ---- the engine's backing as the roads' host ------------------------------------------------------------------------

/// **What group 44's moves hold** (the seats they name, the blocks an import took), as the executor wrote them at the
/// end of its last group 44 word ([`PoolJobs::set_moving`]).
impl<H: ArenaHost> MoveHolds for AppleBacking<'_, H> {
    fn holds_seat(&self, seat: usize) -> bool {
        self.host.pool().jobs().moving().0.contains(&seat)
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        self.host.pool().jobs().moving().1.clone()
    }
}

impl<H: ArenaHost> SpillHost for AppleBacking<'_, H> {
    type Device<'b>
        = AppleSpillDevice<'b, H>
    where
        Self: 'b;

    fn spill_parts(&mut self) -> (&mut tenta_pool_runtime::SeatPool, AppleSpillDevice<'_, H>) {
        let account = self.host.pool().account_shared();
        let rule = self
            .host
            .pool()
            .jobs()
            .spill_rule()
            .unwrap_or(PoolSpillRule {
                keep: 1,
                quantum: 0,
            });
        let granule = account.as_deref().map_or(0, Account::granule);
        let arenas = Rc::new(RefCell::new(AppleArenas::new(&mut *self.host, self.device)));
        (
            &mut self.shared,
            AppleSpillDevice {
                arena: PoolSpillArena {
                    arenas: Rc::clone(&arenas),
                    account,
                },
                compute: PoolSpillCompute {
                    arenas: Rc::clone(&arenas),
                },
                queue: JobsPerCall(PoolSpillJobs { arenas }),
                constants: pool_constants(rule, granule),
            },
        )
    }

    /// The promised seats' records still unbacked (their drafting ones with `optional`).
    fn records_beside_the_free_room(&self, optional: bool) -> u64 {
        self.host.records_still_wanted(None, optional)
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        eprintln!(
            "{LOG_PREFIX} kv_store at=spill seat={seat} slots={}",
            self.shared.table.store_slots()
        );
    }
}

impl<H: ArenaHost> tenta_pool_runtime::RoomHost for AppleBacking<'_, H> {
    /// No draft runs ahead of a word on this device.
    fn settle_ahead(&mut self) {}

    /// A pool with a disk store is one engine's on one device.
    fn whole_on_one_card(&self) -> bool {
        true
    }

    fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        self.host.pool().hold_promises()
    }

    fn store_registered_bytes(&self) -> u64 {
        self.host.pool().jobs().store_bytes()
    }

    /// Not stated for this device's word yet: its tails stay on the device, as before the rule.
    fn seats_rewind(&self) -> bool {
        false
    }

    fn store_refused(detail: String) -> AppleRefusal {
        AppleRefusal::NotComputed(detail)
    }
}

/// **The settle every word of a model runs** (NVIDIA's `settle_spill_jobs`, eaff22742): every spill job that landed
/// committed and every failed one ended (`SeatPool::settle` with no spill or fill ahead of need, which only a pass's
/// room road runs). Nothing on a pool with no store. A refusal is named on stderr and the job asked again by the next
/// word; a queue lost uncertainly under a job is answered, which fences the model.
///
/// # Errors
/// A copy queue lost without a certain retirement.
pub(crate) fn settle<H: ArenaHost>(
    host: &mut H,
    device: &crate::device::MetalDevice,
) -> AppleResult<()> {
    if !host.pool().jobs().has_store() {
        return Ok(());
    }
    let shared = host.pool_mut().lend_shared()?;
    let mut backing = AppleBacking {
        shared,
        host,
        device,
    };
    let settled = tenta_pool_runtime::SeatPool::settle(&mut backing, false);
    let AppleBacking { shared, host, .. } = backing;
    host.pool_mut().return_shared(shared);
    match settled {
        Err(error) if host.pool_mut().jobs_mut().table_mut().uncertain() => Err(error),
        Err(error) => {
            eprintln!("{LOG_PREFIX} spill_job_commit_refused cause=\"{error}\"");
            Ok(())
        }
        Ok(()) => Ok(()),
    }
}

/// **Makes room for a pass that writes `writes` (`(seat, first, reach)`) on a pool with a disk store** (the shared room
/// road, `tenta_pool_runtime::SeatPool::card_room_for`, over the engine's backing, the shared pool lent for the call):
/// every spill job that landed committed, the watermark's spill and fill ahead of need, then for each seat the
/// budget's backing and, where `P` cannot back it, the oldest blocks spilled to the store, each strictly below its
/// keep tail and below the block its own step writes from; a room still short is the road's `BUSY`. **`first` is the
/// step's first written position** (the road's "writing from `position`", as NVIDIA's and AMD's pass it): a rewind's
/// below what the seat holds, a hybrid's fresh start 0, never what the seat holds now.
///
/// # Errors
/// As `SeatPool::settle` and `SeatPool::card_room_for`.
pub(crate) fn room_for<H: ArenaHost>(
    host: &mut H,
    device: &crate::device::MetalDevice,
    writes: &[(usize, usize, usize)],
) -> AppleResult<()> {
    let firsts: Vec<(usize, usize)> = writes
        .iter()
        .map(|&(seat, first, _)| (seat, first))
        .collect();
    let shared = host.pool_mut().lend_shared()?;
    let mut backing = AppleBacking {
        shared,
        host,
        device,
    };
    let made = (|| {
        tenta_pool_runtime::SeatPool::settle(&mut backing, true)?;
        for &(seat, first, reach) in writes {
            tenta_pool_runtime::SeatPool::card_room_for(&mut backing, seat, first, reach, &firsts)?;
        }
        Ok(())
    })();
    let AppleBacking { shared, host, .. } = backing;
    host.pool_mut().return_shared(shared);
    made
}

/// The name of a step's wait on a fill of its own block (`a step is in flight: a-transfer-in-flight`, the shared word's
/// `StepWrite::InFlight`): the ordinary `BUSY` that moved nothing.
pub(crate) const WRITE_IN_FLIGHT: &str = "a-transfer-in-flight";

/// **Makes the blocks each step of `writes` (`(seat, base)`) writes the card's, on a pool whose seats rewind** (ADR-0069's
/// amendment of 2026-11-25, decision 2; the shared `SeatPool::write_ready_before_step` over the engine's backing, the
/// shared pool lent for each ask): a block at or past a step's base below the card, or leaving for it, is cut by the
/// seat pool's own truncation to the base, on that answer only, and the word asked again; a block the base lies inside
/// fills back, and while it is in flight the pass is the ordinary `BUSY` [`WRITE_IN_FLIGHT`], with nothing moved.
/// Nothing on a pool with no store. A one-memory device keeps one depth (decision 9): no slot is deep, so no rise is
/// asked before this.
///
/// # Errors
/// As the shared word; the `BUSY` above; a cut that still leaves a block below the card, by name.
pub(crate) fn write_ready<H: ArenaHost>(
    host: &mut H,
    device: &crate::device::MetalDevice,
    writes: &[(usize, usize)],
) -> AppleResult<()> {
    use tenta_pool_runtime::StepWrite;
    if !host.pool().jobs().has_store() {
        return Ok(());
    }
    let ask = |host: &mut H, seat: usize, base: usize| -> AppleResult<StepWrite> {
        let shared = host.pool_mut().lend_shared()?;
        let mut backing = AppleBacking {
            shared,
            host,
            device,
        };
        let answer =
            tenta_pool_runtime::SeatPool::write_ready_before_step(&mut backing, seat, base);
        let AppleBacking { shared, host, .. } = backing;
        host.pool_mut().return_shared(shared);
        answer
    };
    let mut waits = false;
    for (index, &(seat, base)) in writes.iter().enumerate() {
        if writes[..index].iter().any(|&(earlier, _)| earlier == seat) {
            continue;
        }
        let mut answer = ask(host, seat, base)?;
        // (cut on this answer only: a cut repeated while the fill is in flight would void it)
        if let StepWrite::Cut { to, .. } = answer {
            host.pool_mut().truncate(seat, to)?;
            answer = ask(host, seat, base)?;
        }
        match answer {
            StepWrite::Ready => {}
            StepWrite::InFlight => waits = true,
            StepWrite::Cut { to, past } => {
                return Err(AppleRefusal::NotComputed(format!(
                    "seat {seat} cut to {to} for its step still holds {past} blocks below the card from there"
                )));
            }
        }
    }
    if waits {
        return Err(AppleRefusal::TransferPending(WRITE_IN_FLIGHT.to_owned()));
    }
    Ok(())
}

#[cfg(test)]
#[path = "pool_spill_tests.rs"]
mod tests;
