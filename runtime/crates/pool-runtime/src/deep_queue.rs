// =============================================================================
// File: deep_queue.rs
// Description: A device's second copy queue: the shared host copy queue over the host store's memory and the key/value disk tier, which carries the copies of a sink (store to disk) and a rise (disk to store) beside the device's own copy queue, under the device's one job table. What a load's plan asks of the tier, the deep slots its bytes hold, and the mark of the queue's fences.
// Example: let deep = DeepQueue::open_below(&mut table, block_bytes, &ask, limits, "tenta-backend-amd", |geometry| side_of(geometry))?;
// =============================================================================

//! **The disk tier below a host store, every device's queue of it** (ADR-0069's amendment of
//! 2026-11-23, `decisions/ADR-0069-amendment-2026-11-23-disk-below-the-host-store.md`, decision
//! 2).
//!
//! A store slot's bytes are host memory the device reads; a deep slot's are a range of the tier's
//! file. A sink copies the first to the second and a rise the second to the first, and neither is
//! the device's work: the shared [`HostCopyQueue`] does it on its copy thread and hands, reading
//! and writing the store's own memory ([`HostPlaces`]) with no buffer between.
//!
//! **One job table over two queues.** The device keeps its one table ([`crate::CardJobs`]), so a
//! sink's touches order it against every job of its own copy queue over the same slots. A
//! submission is this queue's when its copies name the tier ([`DeepQueue::takes`]), and its fence
//! carries [`DEEP_FENCE`], which no fence of a device's own queue reaches, so the table's poll and
//! wait come back here ([`is_deep`]).
//!
//! **A failure**: a fence that fails here marks the queue, and the table's `lose` then gives both
//! queues up ([`DeepQueue::lose`]): every job of the table fails together, so no copy of either
//! may keep running. The copies this queue still holds are waited first (one thread runs them in
//! order, so its last fence waits them all), so the queue is given up with none running and its
//! loss is certain; only a copy that outlives the queue's stall bound (a disk that stopped
//! answering) leaves it uncertain. A queue that neither failed nor holds a batch stays. **A tier
//! whose queue is gone takes no later job**: [`DeepQueue::takes`] refuses a submission that names
//! the tier, by name, before anything is enqueued (the device's table and its own queue are
//! untouched: a job handed to a lost queue would be the table's queue failure and take every
//! other job of the device with it), the pool plans no sink onto it
//! ([`crate::SpillQueue::deep_lost`]), and a seat with blocks on it can no longer step: its rise is
//! refused as the pool manager's fault and its request ends there (nothing of the tier is read as
//! zeroes, and nothing else is fenced).
//!
//! **What a backend supplies**: its side of the queue ([`DeepSide`]: where a store block's bytes
//! lie, as a [`HostCopyDevice`], and the memory that holds them) and its queue's limits. Nothing
//! else of a sink or a rise is a backend's.

use crate::host_copy::{
    HostCopyCard, HostCopyDevice, HostCopyLimits, HostCopyQueue, HostPlaces, WindowReader,
    copy_names_disk,
};
use crate::{
    CopyOp, CopyQueue, Failure, Fence, FenceState, KvDisk, KvDiskGeometry, PoolRefusal, Submitted,
};
use std::io;
use std::sync::Arc;
use std::time::Duration;

/// **The key/value disk tier a load's plan asks below its host store** (plan role 21
/// `kv-disk-store`: the bytes and the seal; group 46: the directory).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskStoreAsk {
    /// The disk bytes the tier may hold over every arena.
    pub bytes: u64,
    /// Whether every block is sealed with AES-256-GCM (`--nvme-seal on`); unsealed by default.
    pub sealed: bool,
    /// The directory the tier's unnamed file is made in.
    pub directory: std::path::PathBuf,
}

/// **The deep slots `bytes` of disk hold**: whole slots of every arena (`slot_bytes`, one block
/// of each), at most the ids the table still has past `first` (the id past the store's last
/// slot).
#[must_use]
pub fn deep_slots_for(bytes: u64, slot_bytes: u64, first: u32) -> u32 {
    if slot_bytes == 0 {
        return 0;
    }
    let ids = (tenta_cache::capacity::UNMAPPED - 1).saturating_sub(first);
    u32::try_from(bytes / slot_bytes)
        .unwrap_or(u32::MAX)
        .min(ids)
}

/// **The bit of a fence of the deep queue**: no fence of a device's own copy queue reaches it.
pub const DEEP_FENCE: u64 = 1 << 62;

/// **The batches the deep queue holds in flight at once**: a sink and a rise beside it.
pub const DEEP_BATCHES: usize = 2;

/// **The most bytes one batch of a job of the deep queue carries** ([`crate::jobs::JobWay::Tier`]):
/// the cut of a sink's and a rise's batches on every device, the tier's own figure and never the
/// card's host copy queue's. A batch is what a job table's stall clock waits on
/// ([`crate::CopyQueue::stall_is_loss`], a minute on the devices that state one), so it is bounded:
/// 256 MiB ends within a minute on any disk that writes 5 MiB/s (51 s, the queue's one thread
/// running its batches in order with nothing else ahead of them: a figure to read again if other
/// work ever shares that thread), and with [`DEEP_BATCHES`] of them a word feeds half a gibibyte,
/// which the copy thread's hands move off the loop.
pub const DEEP_BATCH_BYTES: u64 = 256 << 20;

/// Whether `fence` is the deep queue's.
#[must_use]
pub const fn is_deep(fence: Fence) -> bool {
    fence.0 & DEEP_FENCE != 0
}

/// **A backend's side of its deep queue**, made once the tier's geometry is known
/// ([`DeepQueue::open_below`]).
pub struct DeepSide<R> {
    /// Where a store block's bytes lie in host memory, blocks only, and the backend's errors.
    pub resolve: R,
    /// The store's memory as the queue's threads read and write it. **The value owns that
    /// memory** (AMD's store pages hold the pool's range, NVIDIA's places its store's chunks):
    /// a thread lost with a copy running is never joined (`HostCopyQueue`'s drop), so memory a
    /// backend merely promised to free after the queue would be freed under it.
    pub places: Arc<dyn HostPlaces>,
    /// The bytes of the store that memory holds (named on the tier's start line).
    pub store_bytes: u64,
}

/// **A device's queue over its host store and the disk tier below it.**
pub struct DeepQueue<R: HostCopyDevice> {
    queue: HostCopyQueue<R>,
    geometry: Arc<KvDiskGeometry>,
    /// The last fence this queue answered (its own, unmarked): what waits every copy it holds.
    last: Option<Fence>,
    /// A fence of this queue failed, or a wait or a submission of it was refused.
    failed: bool,
    /// How long the copies still held are waited when the queue is given up.
    stall_is_loss: Duration,
}

impl<R: HostCopyDevice> std::fmt::Debug for DeepQueue<R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeepQueue")
            .field("geometry", &self.geometry)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl<R: HostCopyDevice> DeepQueue<R> {
    /// **Starts the queue** over the store's memory `places` and the tier `disk`, a store block
    /// resolved through `resolve`, at most [`DEEP_BATCHES`] batches in flight.
    ///
    /// # Errors
    /// The copy thread's spawn refused.
    pub fn start(
        resolve: R,
        places: Arc<dyn HostPlaces>,
        disk: Arc<KvDisk>,
        limits: HostCopyLimits,
    ) -> io::Result<Self> {
        let stall_is_loss = limits.stall_is_loss;
        let geometry = Arc::new(disk.geometry().clone());
        let queue =
            HostCopyQueue::start(resolve, places, limits, &HostCopyCard::new(DEEP_BATCHES))?
                .with_disk(disk);
        Ok(Self {
            queue,
            geometry,
            last: None,
            failed: false,
            stall_is_loss,
        })
    }

    /// **Gives a pool's table its deep slots and opens the tier under them**: `ask`'s bytes in
    /// whole slots of every arena (one block of arena `a` is `block_bytes[a]` bytes), the tier's
    /// unnamed file in `ask`'s directory, sealed where asked, and the queue over the backend's
    /// `side` of the store as it stands now (the store is reserved whole at load, so that is all
    /// it will ever hold). `None`, named on stderr under `backend`'s name, where the table has no
    /// store or the bytes hold no slot; the table is then as it was.
    ///
    /// # Errors
    /// The table's refusal of the slots, a directory that takes no unnamed file, a generator that
    /// gives no key for a sealed tier, or the copy thread's spawn refused.
    pub fn open_below(
        table: &mut tenta_cache::BlockTable,
        block_bytes: Vec<u64>,
        ask: &DiskStoreAsk,
        limits: HostCopyLimits,
        backend: &str,
        side: impl FnOnce(&KvDiskGeometry) -> DeepSide<R>,
    ) -> io::Result<Option<Self>> {
        let slot_bytes = block_bytes
            .iter()
            .fold(0_u64, |sum, bytes| sum.saturating_add(*bytes));
        let first = table
            .store_base()
            .saturating_add(u32::try_from(table.store_slots()).unwrap_or(u32::MAX));
        let slots = if table.store_slots() == 0 {
            0
        } else {
            deep_slots_for(ask.bytes, slot_bytes, first)
        };
        if slots == 0 {
            eprintln!(
                "{backend} kv_disk_store asked={} slots=0 slot_bytes={slot_bytes} cut=\"{}\"",
                ask.bytes,
                if table.store_slots() == 0 {
                    "the pool holds no host store for the tier to lie below"
                } else {
                    "the bytes hold no slot of every arena"
                }
            );
            return Ok(None);
        }
        let geometry = KvDiskGeometry {
            first,
            slots,
            block_bytes,
        };
        let disk = KvDisk::create(&ask.directory, geometry)?;
        let disk = if ask.sealed { disk.sealed()? } else { disk };
        let DeepSide {
            resolve,
            places,
            store_bytes,
        } = side(disk.geometry());
        let deep = Self::start(resolve, places, Arc::new(disk), limits)?;
        table
            .add_deep_store(slots as usize)
            .map_err(io::Error::other)?;
        eprintln!(
            "{backend} kv_disk_store asked={} slots={slots} slot_bytes={slot_bytes} bytes={} \
             first={first} seal={} store_pages={store_bytes}",
            ask.bytes,
            u64::from(slots) * slot_bytes,
            if ask.sealed { "aes-256-gcm" } else { "off" },
        );
        Ok(Some(deep))
    }

    /// Which block ids lie on the tier, and one block's bytes in each arena.
    pub const fn geometry(&self) -> &Arc<KvDiskGeometry> {
        &self.geometry
    }

    /// **What a pass reads the tier with, off the queue** ([`WindowReader`]: a staged request's
    /// staging memory, decision 8; a backend takes it as [`crate::stage_reads::StageReads`]).
    pub(crate) fn window_reader(&self) -> Option<WindowReader> {
        self.queue.window_reader()
    }

    /// **Whether a submission is this queue's**: every copy of it names the tier. One whose copies
    /// are part the tier's and part not is no job the pool makes (a sink's and a rise's all name
    /// it, no other job's does) and is refused before anything is queued; so is one that names
    /// the tier once its queue was given up.
    ///
    /// # Errors
    /// A submission of both kinds, or one of the tier's after its queue failed or was lost (the
    /// pool manager's fault by name, [`PoolRefusal::Fault`]: the request that needs it ends,
    /// nothing is fenced).
    pub fn takes(&self, copies: &[CopyOp]) -> Result<bool, R::Error> {
        let named = copies
            .iter()
            .filter(|copy| copy_names_disk(&self.geometry, copy))
            .count();
        if named != 0 && named != copies.len() {
            return Err(R::pool_refusal(PoolRefusal::Fault {
                detail: format!(
                    "{named} of a submission's {} copies name the key/value disk tier: a job is \
                     the tier's whole or not at all",
                    copies.len()
                ),
            }));
        }
        if named != 0 && self.failed {
            return Err(R::pool_refusal(PoolRefusal::Fault {
                detail: "the key/value disk tier's copy queue was given up: no block sinks to it \
                         or rises from it any more"
                    .to_owned(),
            }));
        }
        Ok(named != 0)
    }

    /// One submission on the copy thread, its fence marked [`DEEP_FENCE`].
    ///
    /// # Errors
    /// A place the store does not hold, a copy between two blocks of the tier, or a queue lost.
    pub fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, R::Error> {
        match self.queue.try_submit(copies) {
            Ok(Submitted::At(fence)) => {
                self.last = Some(fence);
                Ok(Submitted::At(Fence(fence.0 | DEEP_FENCE)))
            }
            Ok(other) => Ok(other),
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }

    /// The state of one of this queue's fences.
    pub fn poll(&mut self, fence: Fence) -> FenceState {
        let state = self.queue.poll(Fence(fence.0 & !DEEP_FENCE));
        if matches!(state, FenceState::Failed(_)) {
            self.failed = true;
        }
        state
    }

    /// Waits one of this queue's fences.
    ///
    /// # Errors
    /// The copy's failure, or the wait's timeout.
    pub fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), R::Error> {
        let waited = self.queue.wait(Fence(fence.0 & !DEEP_FENCE), timeout);
        if waited.is_err() {
            self.failed = true;
        }
        waited
    }

    /// The batches this queue holds in flight.
    pub fn batches_held(&self) -> usize {
        self.queue.batches_held_on_card()
    }

    /// **Gives this queue up with the device's own** where it failed or holds a batch (the table
    /// that calls `lose` fails every job, so no copy of one may still run): its failure's kind,
    /// `None` for a queue that goes on.
    pub fn lose(&mut self) -> Option<Failure> {
        (self.failed || self.batches_held() > 0).then(|| {
            self.failed = true;
            // the copies still held end first, so none is running when the queue goes
            if let Some(last) = self.last.take() {
                let _ = self.queue.wait(last, self.stall_is_loss);
            }
            self.queue.lose()
        })
    }

    /// Whether this queue was given up or failed: no later sink or rise runs.
    pub const fn is_lost(&self) -> bool {
        self.failed
    }
}

#[cfg(test)]
#[path = "deep_queue_tests.rs"]
mod deep_queue_tests;
