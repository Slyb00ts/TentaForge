// =============================================================================
// File: pool_copies.rs
// Description: The Apple GPU's card jobs and its key/value disk tier (ADR-0069 B3, commit 2 of 3): one job table a
//              pool (group 44's moves and the pool's spills and fills), the crate's host copy queue over the arenas'
//              shared storage with the disk tier behind it, the store made at pool set-up, and the shared spill and
//              room roads over the engine's backing.
// Example: pool_copies::attach_disk_store(&mut engine, directory, disk_bytes, rows)?;
// =============================================================================

//! **One table a card, one queue.** The pool's [`PoolJobs`] holds the card's one [`CardJobs`]; on a pool with a disk
//! store it holds the crate's [`HostCopyQueue`] too, whose copy thread moves blocks between the arenas' shared storage
//! and the tier's sealed file ([`HostCopyQueue::with_disk`]). Group 44's copies (image bodies, read and written through
//! the engine's calls inside the word) and the pool's spills and fills are jobs of the same table: [`PoolCardQueue`] lends
//! the two roads as one queue, a body submission done in its call behind every copy already queued, a block copy fed
//! to the thread.
//!
//! **Addresses.** Arena `i`'s blocks live at `arena_base(i) + block * block_bytes`: a span of 2^40 bytes an arena, so
//! two arenas' ranges never meet in a job's touches, all below the disk tier's [`DISK_SPACE`]. An address expires at
//! the next map, unmap or re-cut (a new buffer, the old dropped): every replacement of an arena's buffer goes through
//! one road, `crate::pool_view::replace_ordered` (every engine's re-cut, a record's room, the shared manager's maps,
//! unmaps and cuts), which orders it behind every job touching the arenas first ([`PoolJobs::order_before`]) and
//! swaps the places to the new buffers after (`crate::pool_spill::swap_places`), so no job spans a re-cut.
//!
//! **No compute is open between words**: every pass of an engine is complete when its word returns
//! ([`crate::pool_view`]'s note on quiesce), so [`HostCopyDevice::finish_compute`] has nothing to end.

use crate::error::MetalError;
use crate::refusal::{AppleRefusal, AppleResult};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;
use tenta_pool_runtime::host_copy::{DISK_SPACE, HostCopyLimits, HostCopyQueue};
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::{
    ArenaId, BatchAt, CardJobs, CopyOp, CopyQueue, DeviceAddr, DeviceErrors, Failure, Fence,
    FenceState, JobError, JobQueue, KvDisk, Loc, PoolRefusal, Resolve, Submitted,
};

/// The places and the device of the pool's copy queue: Metal's shared storage ([`crate::pool_spill`]); none in a build
/// with no Metal (no store is ever made there).
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
use crate::pool_spill::{AppleHostCopy as StoreDevice, AppleHostPlaces as StorePlaces};
#[cfg(not(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
use no_metal::{StoreDevice, StorePlaces};

/// **The bits of one arena's span**: arena `i`'s addresses are `i << ARENA_SPAN_BITS` and up.
const ARENA_SPAN_BITS: u32 = 40;

/// **Where arena `place`'s blocks begin** in the pool's one address space (the module's note).
pub(crate) const fn arena_base(place: usize) -> u64 {
    (place as u64) << ARENA_SPAN_BITS
}

/// The arena and the offset into its buffer of an address; `None` in the disk tier's space.
pub(crate) const fn arena_of(at: DeviceAddr) -> Option<(usize, u64)> {
    if at.0 & DISK_SPACE != 0 {
        return None;
    }
    Some((
        (at.0 >> ARENA_SPAN_BITS) as usize,
        at.0 & ((1 << ARENA_SPAN_BITS) - 1),
    ))
}

/// **The positions a pass's stream window holds** (ADR-0069 B3, commit 3): one key and one value window of
/// this many positions' blocks of one attention layer, shared by every layer and staged layer by layer.
pub(crate) const STREAM_WINDOW_POSITIONS: u64 = 8192;

/// **What the pool's prefix logs start with**: scripts read the lines by it.
pub(crate) const LOG_PREFIX: &str = "tenta-backend-apple-gpu pool";

/// **The most a step waits for an idle seat's spill job to land** before the room road spills the asker's own
/// blocks: one store chunk sealed and written to a local disk.
pub(crate) const STEP_SPILL_JOB_WAIT: Duration = Duration::from_millis(20);

/// **The most an import waits for the spill jobs that make its room to land.**
pub(crate) const IMPORT_SPILL_JOB_WAIT: Duration = Duration::from_secs(10);

// ---- the queue's device ---------------------------------------------------------------------------------------------

/// The card job table's refusals as this backend's (group 44's words answer them).
pub(crate) fn job_refused(error: JobError<AppleRefusal>) -> AppleRefusal {
    match error {
        JobError::Queue(refusal) => refusal,
        JobError::InFlight(_) => {
            AppleRefusal::MalformedStepPayload("a transfer ticket already in flight on this device")
        }
        JobError::PastSubmission { .. } => AppleRefusal::MalformedStepPayload(
            "a job past one submission of the device's copy queue",
        ),
        JobError::Failed(_) | JobError::Stalled(_) => AppleRefusal::Device(MetalError::Execution(
            "the transfer queue failed".to_owned(),
        )),
    }
}

/// A queue lost without a certain retirement: the lost class, which fences the model.
pub(crate) fn queue_lost(detail: String) -> AppleRefusal {
    AppleRefusal::Device(MetalError::Execution(detail))
}

// ---- the store and the card's jobs ---------------------------------------------------------------------------------

/// **How a pool with a disk store spills** (NVIDIA's `PoolSpillRule`): the blocks one step writes at most and one more
/// (`keep`, every seat's minimum on the card) and the blocks a spill moves at least (`quantum`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolSpillRule {
    pub(crate) keep: usize,
    pub(crate) quantum: usize,
}

impl PoolSpillRule {
    /// **The rule of a pool whose widest step writes `rows` positions** in blocks of `block_positions`: a keep tail of
    /// the blocks it writes and one more, and a spill of at least one such tail.
    pub(crate) const fn for_rows(rows: usize, block_positions: usize) -> Self {
        let keep = rows.div_ceil(if block_positions == 0 {
            1
        } else {
            block_positions
        }) + 1;
        Self {
            keep,
            quantum: keep,
        }
    }
}

/// **The pool's disk store**: the copy queue over the arenas and the tier, the places it reads, the tier, the rule,
/// and the last fence handed out (a body copy is done behind it).
pub(crate) struct PoolStore {
    pub(crate) queue: HostCopyQueue<StoreDevice>,
    pub(crate) places: Arc<StorePlaces>,
    pub(crate) disk: Arc<KvDisk>,
    rule: PoolSpillRule,
    last: Option<Fence>,
}

impl PoolStore {
    /// The store over `queue` (reading `places`) and the tier `disk`, spilling by `rule`.
    pub(crate) const fn new(
        queue: HostCopyQueue<StoreDevice>,
        places: Arc<StorePlaces>,
        disk: Arc<KvDisk>,
        rule: PoolSpillRule,
    ) -> Self {
        Self {
            queue,
            places,
            disk,
            rule,
            last: None,
        }
    }
}

/// **The card's one job table, and on a pool with a disk store its copy queue** (the module's note), with what group
/// 44's moves hold between words (the seats they name, the blocks an import took), which the spill roads read.
#[derive(Default)]
pub(crate) struct PoolJobs {
    jobs: CardJobs,
    store: Option<PoolStore>,
    moving: (BTreeSet<usize>, BTreeSet<u32>),
}

impl std::fmt::Debug for PoolJobs {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PoolJobs")
            .field("jobs", &self.jobs)
            .field(
                "store",
                &self.store.as_ref().map(|store| store.disk.geometry()),
            )
            .finish_non_exhaustive()
    }
}

impl PoolJobs {
    /// The pool's disk store, `None` without one.
    pub(crate) const fn store(&self) -> Option<&PoolStore> {
        self.store.as_ref()
    }

    /// **Gives the pool its disk store** (at pool set-up, `crate::pool_spill::attach_disk_store`).
    pub(crate) fn set_store(&mut self, store: PoolStore) {
        self.store = Some(store);
    }

    /// **Takes the disk store out for one pass** (a dense or hybrid pass stages its stream window through the store's queue
    /// while the engine is borrowed for the pass's encoding); [`Self::set_store`] gives it back.
    pub(crate) const fn take_store(&mut self) -> Option<PoolStore> {
        self.store.take()
    }

    /// What group 44's moves hold: the seats they name and the blocks an import took.
    pub(crate) const fn moving(&self) -> &(BTreeSet<usize>, BTreeSet<u32>) {
        &self.moving
    }

    /// Whether the pool has a disk store (its spills are jobs).
    pub(crate) const fn has_store(&self) -> bool {
        self.store.is_some()
    }

    /// The card's job table.
    pub(crate) const fn table_mut(&mut self) -> &mut CardJobs {
        &mut self.jobs
    }

    /// The store's spill rule, `None` without a store.
    pub(crate) fn spill_rule(&self) -> Option<PoolSpillRule> {
        self.store.as_ref().map(|store| store.rule)
    }

    /// The tier's bytes over every arena, zero without a store.
    pub(crate) fn store_bytes(&self) -> u64 {
        self.store
            .as_ref()
            .and_then(|store| store.disk.geometry().bytes())
            .unwrap_or(0)
    }

    /// **The table and a queue of no body copy** (the spill roads' lending, and the arenas' ordering).
    pub(crate) fn lend<R>(
        &mut self,
        call: impl FnOnce(&mut CardJobs, &mut PoolCardQueue<'_>) -> R,
    ) -> R {
        let Self { jobs, store, .. } = self;
        call(
            jobs,
            &mut PoolCardQueue {
                store: store.as_mut(),
                body: None,
            },
        )
    }

    /// **The table and a queue whose body copies `body` makes** (group 44's lending).
    pub(crate) fn lend_with_body<R>(
        &mut self,
        body: &mut dyn FnMut(&[CopyOp]) -> AppleResult<()>,
        call: impl FnOnce(&mut CardJobs, &mut PoolCardQueue<'_>) -> R,
    ) -> R {
        let Self { jobs, store, .. } = self;
        call(
            jobs,
            &mut PoolCardQueue {
                store: store.as_mut(),
                body: Some(body),
            },
        )
    }

    /// **Orders a move of the blocks at `touched` behind every job whose copies name them** (the arenas' re-cut asks
    /// for their whole ranges).
    ///
    /// # Errors
    /// A queue lost without a certain retirement: no block may move.
    pub(crate) fn order_before(&mut self, touched: &[(DeviceAddr, DeviceAddr)]) -> AppleResult<()> {
        if self.store.is_none() && self.jobs.jobs_idle() && !self.jobs.uncertain() {
            return Ok(());
        }
        self.lend(|jobs, queue| jobs.order_before_block_moves(queue, touched))
    }

    /// **What group 44's moves hold from now on**: the seats they name and the blocks an import took.
    pub(crate) fn set_moving(&mut self, seats: BTreeSet<usize>, blocks: BTreeSet<u32>) {
        self.moving = (seats, blocks);
    }
}

/// **The slots a disk tier of `disk_bytes` holds**, a slot one block of every arena (`block_bytes`, in arena order).
///
/// # Errors
/// A tier of no slot, by name; a slot count past `u32`.
pub(crate) fn disk_slots(disk_bytes: u64, block_bytes: &[u64]) -> AppleResult<u32> {
    let slot: u64 = block_bytes.iter().sum();
    let slots = disk_bytes.checked_div(slot).unwrap_or(0);
    if slots == 0 {
        return Err(AppleRefusal::PrecisionRefused(format!(
            "the key/value disk tier's {disk_bytes} bytes hold no slot of {slot} bytes (one block of every \
             one of the pool's {} arenas)",
            block_bytes.len()
        )));
    }
    u32::try_from(slots).map_err(|_| AppleRefusal::OutOfRange)
}

/// **The host memory the key/value disk tier itself holds for a shape** (`kv-disk-store`'s working-set part, priced
/// before any engine exists): the crate's own figure, `KvDiskGeometry::resident_bytes`, over the arenas the engine
/// will cut (a key and a value arena a cached layer, each of [`crate::placement::kv_block_bytes`]' block) and the
/// tier's slots, for the pool's one copy thread. Nothing else is added: the arenas are shared storage, one range each,
/// so the copy thread lends no buffer of its own.
///
/// # Errors
/// A shape the cache cannot hold, a tier of no slot, or a figure past a word.
pub(crate) fn disk_tier_held_bytes(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    cache: crate::placement::CacheKind,
    disk_bytes: u64,
) -> AppleResult<u64> {
    let (key, value) = cache.encodings();
    let block = crate::placement::kv_block_bytes(shape, key, value)?;
    let layers = usize::try_from(block.cache_layers).map_err(|_| AppleRefusal::OutOfRange)?;
    let block_bytes: Vec<u64> = (0..layers)
        .flat_map(|_| [block.key_bytes_per_block, block.value_bytes_per_block])
        .collect();
    let slots = disk_slots(disk_bytes, &block_bytes)?;
    tenta_pool_runtime::KvDiskGeometry {
        first: 0,
        slots,
        block_bytes,
    }
    .resident_bytes(COPY_THREADS)
    .ok_or(AppleRefusal::OutOfRange)
}

/// **The bytes a pass's stream window holds for a shape** (`kv-disk-store`'s window part, ADR-0069 B3 commit 3, priced
/// only where the plan names the tier; the dense and the hybrid engine cut the same window): the key and the value
/// windows of the read-ahead (`tenta_pool_runtime::stream_plan::STREAM_WINDOWS` of each), each of
/// [`STREAM_WINDOW_POSITIONS`] positions of one attention layer (`crate::placement::kv_block_bytes`' block,
/// which a recurrent shape prices over its attention layers alone: its recurrent layers hold no block; Gemma 4's one
/// `KvRows` row), the prompt's carry for a pass of `rows` rows (`crate::shape::prompt_carry_bytes`, Gemma 4's
/// `crate::shape::gemma4_prompt_carry_bytes` at its widest head) and a pass's window tables (the plan's table,
/// `rows` rows of every block of `positions`, and each run's card table beside it).
///
/// # Errors
/// A shape the cache cannot hold, or a figure past a word.
pub(crate) fn stream_window_bytes(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    cache: crate::placement::CacheKind,
    positions: u64,
    rows: u64,
) -> AppleResult<u64> {
    let (key, value) = cache.encodings();
    let block = crate::placement::kv_block_bytes(shape, key, value)?;
    let block_positions = crate::placement::METAL_BLOCK_POSITIONS;
    let slots = STREAM_WINDOW_POSITIONS / block_positions;
    let window = block
        .key_bytes_per_block
        .checked_add(block.value_bytes_per_block)
        .and_then(|both| both.checked_mul(slots))
        .and_then(|one| one.checked_mul(tenta_pool_runtime::stream_plan::STREAM_WINDOWS as u64));
    // Gemma 4's walk keeps its own carry, priced at the widest head (the shape's `head_dim`)
    let carry_bytes = if tenta_pool_runtime::layered_of(shape)
        .and_then(tenta_pool_runtime::gemma4_or_refused)
        .map_err(AppleRefusal::PlacementUnanswered)?
        .is_some()
    {
        crate::shape::gemma4_prompt_carry_bytes
    } else {
        crate::shape::prompt_carry_bytes
    };
    let carry = carry_bytes(
        usize::try_from(shape.query_heads).map_err(|_| AppleRefusal::OutOfRange)?,
        usize::try_from(rows).map_err(|_| AppleRefusal::OutOfRange)?,
        usize::try_from(shape.head_dim).map_err(|_| AppleRefusal::OutOfRange)?,
    ) as u64;
    let tables = positions
        .div_ceil(block_positions)
        .checked_mul(4)
        .and_then(|row| row.checked_mul(rows.checked_mul(2)?));
    window
        .and_then(|window| window.checked_add(carry))
        .and_then(|held| held.checked_add(tables?))
        .ok_or(AppleRefusal::OutOfRange)
}

/// **The threads that write and read the disk tier**: the pool's one copy queue.
const COPY_THREADS: u32 = 1;

// ---- the card's queue -----------------------------------------------------------------------------------------------

/// **The maker of a word's body copies** (group 44: an image's body read or written through the engine's calls).
pub(crate) type BodyCopies<'a> = dyn FnMut(&[CopyOp]) -> AppleResult<()> + 'a;

/// **The card's one copy queue as one call is lent it**: the pool's host copy queue (on a pool with a disk store) and,
/// for group 44's words, the body copies the word makes. A body copy names an image's body and a host region (never
/// an address), so the two are told apart by their places.
pub(crate) struct PoolCardQueue<'a> {
    store: Option<&'a mut PoolStore>,
    body: Option<&'a mut BodyCopies<'a>>,
}

/// Whether `copy` is a body copy of group 44 (a record or a host region on either side).
const fn is_body(copy: &CopyOp) -> bool {
    matches!(copy.src, Loc::Record { .. } | Loc::Region { .. })
        || matches!(copy.dst, Loc::Record { .. } | Loc::Region { .. })
}

fn no_queue() -> AppleRefusal {
    AppleRefusal::NotComputed("this pool has no copy queue: it moves no block".to_owned())
}

/// The queue's device's errors (the pool view's, `crate::pool_view`).
impl DeviceErrors for PoolCardQueue<'_> {
    type Error = AppleRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
        StoreDevice::pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &AppleRefusal) -> bool {
        StoreDevice::is_ordinary_busy(error)
    }

    fn torn(error: AppleRefusal) -> AppleRefusal {
        StoreDevice::torn(error)
    }
}

impl Resolve for PoolCardQueue<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.store
            .as_ref()
            .map_or_else(Vec::new, |store| store.queue.pieces(arena, first, count))
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.store.as_ref()?.queue.resolve(place)
    }
}

impl CopyQueue for PoolCardQueue<'_> {
    fn copy_bytes_most(&self) -> u64 {
        match (&self.store, &self.body) {
            (Some(store), None) => store.queue.copy_bytes_most(),
            _ => u64::MAX,
        }
    }

    fn tier_copy_bytes_most(&self) -> u64 {
        match (&self.store, &self.body) {
            (Some(store), None) => store.queue.tier_copy_bytes_most(),
            _ => u64::MAX,
        }
    }

    fn copies_a_submission(&self) -> usize {
        HostCopyLimits::default().copies_a_submission
    }

    /// A body copy holds nothing in flight, so a word that makes them is not held back by the thread's count (a block
    /// copy past it answers `Full` itself).
    fn batches_in_flight(&self) -> Option<usize> {
        match (&self.store, &self.body) {
            (Some(store), None) => store.queue.batches_in_flight(),
            _ => None,
        }
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        match (&self.store, &self.body) {
            (Some(store), None) => store.queue.batches_held_on_card(),
            _ => 0,
        }
    }

    fn after_compute(&mut self) -> AppleResult<()> {
        self.store
            .as_mut()
            .map_or(Ok(()), |store| store.queue.after_compute())
    }

    /// **A body submission is done in the call, behind every copy already queued**; one lent no body maker (a spill
    /// road's call) waits for a word of group 44 (`Full`). A block submission goes to the copy thread.
    fn try_submit(&mut self, copies: &[CopyOp]) -> AppleResult<Submitted> {
        if copies.iter().any(is_body) {
            let Some(body) = self.body.as_mut() else {
                return Ok(Submitted::Full);
            };
            if let Some(store) = self.store.as_mut()
                && let Some(last) = store.last
            {
                let stall = store.queue.stall_is_loss();
                store.queue.wait(last, stall)?;
            }
            body(copies)?;
            return Ok(Submitted::Done);
        }
        let store = self.store.as_mut().ok_or_else(no_queue)?;
        let submitted = store.queue.try_submit(copies)?;
        if let Submitted::At(fence) = submitted {
            store.last = Some(fence);
        }
        Ok(submitted)
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        self.store
            .as_mut()
            .map_or(FenceState::Done, |store| store.queue.poll(fence))
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> AppleResult<()> {
        self.store
            .as_mut()
            .map_or(Ok(()), |store| store.queue.wait(fence, timeout))
    }

    fn stall_is_loss(&self) -> Duration {
        self.store
            .as_ref()
            .map_or(Duration::from_secs(60), |store| store.queue.stall_is_loss())
    }

    /// **The disk tier sits only behind the copy thread** (23ba5613d): a pool with a store answers its queue's word, so
    /// the room road's synchronous spill is one spill job of this queue, never a `copy_now` of a disk block.
    fn store_only_behind_the_queue(&self) -> bool {
        self.store
            .as_ref()
            .is_some_and(|store| store.queue.store_only_behind_the_queue())
    }

    /// A body copy's failure is certain (nothing of it runs after its call); the thread's is the queue's.
    fn lose(&mut self) -> Failure {
        self.store
            .as_mut()
            .map_or(Failure::MoveFailed, |store| store.queue.lose())
    }

    fn settle_staging(&mut self) -> AppleResult<()> {
        self.store
            .as_mut()
            .map_or(Ok(()), |store| store.queue.settle_staging())
    }
}

impl JobQueue for PoolCardQueue<'_> {
    fn job_refused(error: JobError<AppleRefusal>) -> AppleRefusal {
        job_refused(error)
    }

    fn lost(detail: String) -> AppleRefusal {
        queue_lost(detail)
    }
}

/// **No store in a build with no Metal**: the store's types are uninhabited.
#[cfg(not(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
mod no_metal {
    use crate::refusal::{AppleRefusal, AppleResult};
    use tenta_pool_runtime::{
        ArenaId, DeviceAddr, DeviceErrors, JobError, Loc, PoolRefusal, Resolve,
    };

    pub(crate) enum StoreDevice {}

    pub(crate) enum StorePlaces {}

    impl DeviceErrors for StoreDevice {
        type Error = AppleRefusal;

        fn pool_refusal(refusal: PoolRefusal) -> AppleRefusal {
            AppleRefusal::NotComputed(format!("{refusal:?}"))
        }

        fn is_ordinary_busy(_error: &AppleRefusal) -> bool {
            false
        }

        fn torn(error: AppleRefusal) -> AppleRefusal {
            error
        }
    }

    impl Resolve for StoreDevice {
        fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
            match *self {}
        }

        fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
            match *self {}
        }
    }

    impl tenta_pool_runtime::host_copy::HostCopyDevice for StoreDevice {
        fn finish_compute(&mut self) -> AppleResult<()> {
            match *self {}
        }

        fn job_refused(error: JobError<AppleRefusal>) -> AppleRefusal {
            super::job_refused(error)
        }

        fn lost(detail: String) -> AppleRefusal {
            super::queue_lost(detail)
        }
    }
}

#[cfg(test)]
#[path = "pool_copies_tests.rs"]
mod tests;
