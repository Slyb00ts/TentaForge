// =============================================================================
// File: deep_store.rs
// Description: NVIDIA's side of the key/value disk tier below its host store: the shared deep queue
//              (`tenta_pool_runtime::deep_queue`) over the store's pinned chunks and the tier's file, beside the card's
//              transfer stream under the card's one job table.
// Example: if engine.open_disk_tier(table, &ask)? { /* the table has its deep slots */ }
// =============================================================================

//! **The disk tier below a host store, NVIDIA's device side** (ADR-0069's amendment of 2026-11-23,
//! `decisions/ADR-0069-amendment-2026-11-23-disk-below-the-host-store.md`, decision 2). The queue, its fences and its
//! loss are the shared [`DeepQueue`]'s; NVIDIA supplies its resolve ([`NvidiaResolve`], whose store slots are the
//! `kv_stream` `HostStore`'s pinned chunks, read by the card at their host address), the chunks' own pages as the
//! queue's memory ([`StorePlaces`]) and its copy limits. Its copy queue routes a submission that names the tier here
//! (`copy_queue::NvidiaCopies`, by [`DeepQueue::takes`] and [`tenta_pool_runtime::deep_queue::is_deep`]).
//!
//! **What orders the card's reads before a sink's write** (point 4 of the amendment): `SeatPool::start_sink_job` and
//! `start_rise_job` drain the compute order before their copies are enqueued, and NVIDIA's drain is `Card::synchronize`
//! over every blocking stream, the KV ring's copy stream among them (`StreamKind::blocking()` in `kv_stream`); so a ring
//! write-back to a store slot of a step still in flight (async step, group 35, until its `finished` event) has landed
//! before the slot's bytes are read for a sink. **No pass maps a deep slot**: a seat's step asks
//! `SeatPool::rise_before_step` first (`ServedModel::card_room`) and waits with the ordinary `BUSY`
//! (`a-transfer-in-flight`) while a rise is in flight, and `Engine::begin_streamed_step` refuses a row naming one before
//! any dispatch.

use super::pool_device::{NvidiaResolve, ordinary_busy, pool_refusal, torn};
pub(crate) use crate::driver::PinnedPlaces as StorePlaces;
use crate::plugin::error::NvidiaRefusal;
use std::sync::Arc;
use tenta_pool_runtime::deep_queue::{DeepQueue, DeepSide, DiskStoreAsk};
use tenta_pool_runtime::host_copy::{HostCopyDevice, HostCopyLimits};
use tenta_pool_runtime::{DeviceErrors, JobError, PoolRefusal};

/// **NVIDIA's queue over its host store and the disk tier below it.**
pub(crate) type NvidiaDeepQueue = DeepQueue<NvidiaResolve>;

/// **The most bytes one copy of the deep queue carries** (the tier's file is written in these pieces, and one copy's
/// time on the queue's thread is bounded by them).
pub(super) const DEEP_COPY_BYTES: u64 = 16 << 20;

/// **The most copies one submission of the deep queue carries.**
const DEEP_COPIES: usize = 1024;

/// The deep queue's limits: its copy pieces, its submissions, and the card's transfer stall as its loss (the one-depth
/// tier's queue's too, `engine::tier_store`).
pub(super) const fn limits() -> HostCopyLimits {
    HostCopyLimits {
        copy_bytes_most: DEEP_COPY_BYTES,
        copies_a_submission: DEEP_COPIES,
        max_batch_bytes: None,
        stall_is_loss: super::copy_queue::STALL_IS_LOSS,
    }
}

impl DeviceErrors for NvidiaResolve {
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

impl HostCopyDevice for NvidiaResolve {
    /// Nothing: the pool drains the compute order before it starts a sink or a rise (`SeatPool::start_sink_job`,
    /// `start_rise_job`: `Card::synchronize`, the module's note), and no pass maps a deep slot.
    fn finish_compute(&mut self) -> Result<(), NvidiaRefusal> {
        Ok(())
    }

    fn job_refused(error: JobError<NvidiaRefusal>) -> NvidiaRefusal {
        match error {
            JobError::Queue(refusal) => refusal,
            JobError::InFlight(_) => {
                NvidiaRefusal::InvalidCall("a ticket already in flight on this card")
            }
            JobError::PastSubmission { .. } => NvidiaRefusal::InvalidCall(
                "a job past one submission of the disk tier's copy queue",
            ),
            JobError::Failed(_) | JobError::Stalled(_) => lost(),
        }
    }

    fn lost(detail: String) -> NvidiaRefusal {
        eprintln!("tenta-backend-nvidia kv_disk_queue_lost {detail}");
        lost()
    }
}

/// The tier queue's lost refusal: the device's lost class (a driver call), so the refusal layer fences.
const fn lost() -> NvidiaRefusal {
    NvidiaRefusal::Driver {
        call: "kv-disk-queue",
        code: -1,
    }
}

impl super::Engine {
    /// **Opens the key/value disk tier below this engine's host store** (`ask`'s bytes in whole slots of every arena,
    /// [`DeepQueue::open_below`], one store block of every arena in arena order `2l+s`) and keeps its queue beside the
    /// card's transfer stream: `table` is the pool's, which takes the deep slots behind its store's. `false`, named on
    /// stderr, for an engine that streams no store or bytes that hold no slot; nothing changes then.
    ///
    /// # Errors
    /// A second tier, or [`DeepQueue::open_below`]'s refusal.
    pub(crate) fn open_disk_tier(
        &mut self,
        table: &mut tenta_cache::BlockTable,
        ask: &DiskStoreAsk,
    ) -> super::R<bool> {
        if self.transfer.deep_geometry().is_some() || self.store_is_the_tier() {
            return Err(super::EngineError(
                "a second key/value disk tier below one host store".to_owned(),
            ));
        }
        let resolve = self.pool_resolve();
        let (Some(streaming), Some(store)) = (self.kv.streaming.as_ref(), resolve.store.as_ref())
        else {
            eprintln!(
                "tenta-backend-nvidia kv_disk_store asked={} slots=0 cut=\"the engine streams no host store\"",
                ask.bytes
            );
            return Ok(false);
        };
        let block_bytes = (0..resolve.pools.len())
            .map(|arena| store.layout.arena_bytes(arena) as u64)
            .collect();
        // the store's pinned chunks, shared with the places, which own them: a queue given up with a copy still
        // running on a hung disk is not joined at its drop, and its pages stay allocated until its thread lets go
        let places = StorePlaces::of(streaming.store_chunk_owners());
        let opened = DeepQueue::open_below(
            table,
            block_bytes,
            ask,
            limits(),
            "tenta-backend-nvidia",
            |_| DeepSide {
                resolve: resolve.clone(),
                store_bytes: places.bytes(),
                places: Arc::new(places),
            },
        );
        match opened {
            Ok(Some(deep)) => {
                // one seat whose own window passes the card and the store is staged from the tier (decision 8): a window
                // of the tier's slots, at most the served window's blocks
                let window = (deep.geometry().slots as usize).min(self.limits.max_blocks);
                let staged = match self.kv.streaming.as_mut() {
                    Some(streaming) => streaming.open_tier_stage(&deep, window)?,
                    None => 0,
                };
                if staged > 0 {
                    table.set_stage_window(staged).map_err(|refusal| {
                        super::EngineError(format!(
                            "the pool's stage window of {staged} blocks: {refusal}"
                        ))
                    })?;
                }
                self.transfer.hold_deep_store(deep);
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(error) => Err(super::EngineError(format!(
                "the key/value disk tier below the host store did not open: {error}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tenta_pool_runtime::deep_queue::is_deep;
    use tenta_pool_runtime::host_copy::HostPlaces;
    use tenta_pool_runtime::{
        ArenaId, CopyOp, DeviceAddr, FenceState, KvDisk, KvDiskGeometry, Loc, Resolve, Submitted,
    };

    /// **Only a range lying whole inside one run of the store's pages is held**, and a copy, a read and a write of one
    /// are the bytes' own; a range past a run's end, between two runs or across them is refused by name.
    ///
    /// **Mutation.** Hold a range by its first byte alone: the across-runs and past-the-end checks fail.
    #[test]
    fn a_range_whole_inside_one_store_chunk_is_held_and_no_other() {
        let mut first: Vec<u8> = (0..64).collect();
        let mut second = vec![0_u8; 32];
        let (a, b) = (first.as_mut_ptr(), second.as_mut_ptr());
        let places = StorePlaces::over(vec![(a, 64), (b, 32)]);
        let (a, b) = (a as u64, b as u64);
        assert_eq!(places.bytes(), 96);
        assert!(places.holds(DeviceAddr(a), 64));
        assert!(places.holds(DeviceAddr(a + 60), 4));
        assert!(!places.holds(DeviceAddr(a + 60), 5));
        assert!(!places.holds(DeviceAddr(b + 32), 1));
        assert!(!places.holds(DeviceAddr(u64::MAX), 2));
        places
            .copy(DeviceAddr(b), DeviceAddr(a + 8), 32)
            .expect("a copy between two chunks");
        let mut seen = Vec::new();
        places
            .read_with(DeviceAddr(b), 32, &mut |bytes| {
                seen.extend_from_slice(bytes);
                Ok(())
            })
            .expect("a read");
        assert_eq!(seen, (8..40).collect::<Vec<u8>>());
        places
            .write_with(DeviceAddr(a), 4, &mut |bytes| {
                bytes.fill(0xEE);
                Ok(())
            })
            .expect("a write");
        assert!(places.copy(DeviceAddr(a + 60), DeviceAddr(b), 8).is_err());
        drop(places);
        assert_eq!(&first[..5], &[0xEE, 0xEE, 0xEE, 0xEE, 4]);
        assert_eq!(second[0], 8);
    }

    /// **A sink and a rise go through the tier's queue over the store's own pages, and its fences are marked**
    /// (ADR-0069 amendment of 2026-11-23, decision 2): a store slot's bytes copied to a deep slot and back into another
    /// store slot bit for bit; a deep run resolves in the tier's space, never as a place the card holds; a submission of
    /// both kinds is refused whole; a queue that failed is given up with the card's, and a tier whose queue is gone takes
    /// no later job, by name, while a job of the card's own is still the card's.
    ///
    /// **Mutation.** Drop the fence's mark, answer a deep block as a store address, or let a lost tier take a job: this
    /// fails.
    #[test]
    fn a_sink_and_a_rise_go_through_the_disk_tiers_queue_over_the_stores_pages() {
        use super::super::kv_stream::StoreLayout;
        use super::super::pool_device::StoreSpots;
        const BLOCK: usize = 4096;
        // one attention layer (two arenas), four card blocks, a store of eight slots in one chunk, four deep slots
        let layout = StoreLayout {
            slots: 8,
            chunk_slots: 8,
            block_bytes: BLOCK,
            sides: 2,
            lanes: 0,
            lane_bytes: 0,
        };
        let mut chunk = vec![0_u8; 2 * 8 * BLOCK];
        let base = chunk.as_mut_ptr();
        let resolve = NvidiaResolve {
            pools: vec![1 << 40, 2 << 40],
            block_bytes: BLOCK as u64,
            arena_block_bytes: Vec::new(),
            resident: 4,
            store: Some(StoreSpots {
                layout,
                chunks: vec![base as u64],
                chunk_bytes: vec![chunk.len() as u64],
            }),
            pages: Vec::new(),
            mapped: 4,
            disk: None,
        };
        let block = |arena: u32, block: u32| Loc::Block {
            arena: ArenaId(arena),
            block,
            offset: 0,
        };
        let copy = |arena: u32, from: u32, to: u32| CopyOp {
            dst: block(arena, to),
            src: block(arena, from),
            bytes: BLOCK as u64,
        };
        let at = |resolve: &NvidiaResolve, arena: u32, id: u32| {
            (resolve.resolve(block(arena, id)).expect("a store slot").0 - base as u64) as usize
        };
        let (keys, values) = (at(&resolve, 0, 6), at(&resolve, 1, 6));
        chunk[keys..keys + BLOCK]
            .iter_mut()
            .enumerate()
            .for_each(|(at, byte)| *byte = (at % 251) as u8);
        chunk[values..values + BLOCK].fill(0x5A);
        let (key_bytes, value_bytes) = (
            chunk[keys..keys + BLOCK].to_vec(),
            chunk[values..values + BLOCK].to_vec(),
        );
        let geometry = KvDiskGeometry {
            first: 12,
            slots: 4,
            block_bytes: vec![BLOCK as u64; 2],
        };
        let disk = Arc::new(KvDisk::create(&std::env::temp_dir(), geometry).expect("the tier"));
        let places = StorePlaces::over(vec![(base, chunk.len() as u64)]);
        let mut deep = NvidiaDeepQueue::start(resolve.clone(), Arc::new(places), disk, limits())
            .expect("the queue");
        let over_disk = NvidiaResolve {
            disk: Some(Arc::clone(deep.geometry())),
            ..resolve.clone()
        };
        // a deep run is the tier's, never a place the card holds; a store run is as before
        let pieces = over_disk.pieces(ArenaId(0), 13, 2);
        assert_eq!(pieces.len(), 1);
        assert!(!over_disk.holds(pieces[0].0.0, pieces[0].1));
        assert_eq!(
            over_disk.pieces(ArenaId(0), 5, 2),
            resolve.pieces(ArenaId(0), 5, 2)
        );
        assert!(!over_disk.holds(over_disk.resolve(block(1, 14)).expect("a deep place").0, 1));
        let wait = Duration::from_secs(20);
        // a sink of slot 6 (both sides) to deep slot 13, then its rise into slot 9
        for (from, to) in [(6, 13), (13, 9)] {
            let copies = [copy(0, from, to), copy(1, from, to)];
            assert!(deep.takes(&copies).expect("the tier's whole"));
            let Submitted::At(fence) = deep.try_submit(&copies).expect("submitted") else {
                panic!("a sink and a rise are fenced");
            };
            assert!(is_deep(fence), "the fence is the tier's queue's");
            deep.wait(fence, wait).expect("landed");
            assert!(matches!(deep.poll(fence), FenceState::Done));
        }
        assert_eq!(deep.batches_held(), 0);
        let (keys, values) = (at(&resolve, 0, 9), at(&resolve, 1, 9));
        assert_eq!(&chunk[keys..keys + BLOCK], &key_bytes[..]);
        assert_eq!(&chunk[values..values + BLOCK], &value_bytes[..]);
        // a submission of both kinds is refused whole, and the card's own jobs are not the tier's
        assert!(deep.takes(&[copy(0, 6, 14), copy(0, 6, 7)]).is_err());
        assert!(
            !deep
                .takes(&[copy(0, 6, 7)])
                .expect("a job of the card's own")
        );
        // an idle whole queue outlives the card's loss
        assert_eq!(deep.lose(), None);
        assert!(!deep.is_lost());
        // a copy the store does not hold fails the queue, which then goes with the card's
        let past = CopyOp {
            dst: block(0, 14),
            src: block(5, 6),
            bytes: BLOCK as u64,
        };
        match deep.try_submit(&[past]) {
            Ok(Submitted::At(fence)) => assert!(deep.wait(fence, wait).is_err()),
            Ok(other) => panic!("submitted {other:?}"),
            Err(_) => {}
        }
        assert!(deep.lose().is_some());
        assert!(deep.is_lost());
        let refused = deep.takes(&[copy(0, 6, 14)]).unwrap_err();
        assert!(refused.to_string().contains("was given up"), "{refused}");
        assert!(
            !deep
                .takes(&[copy(0, 6, 7)])
                .expect("a job of the card's own")
        );
        drop(deep);
        drop(chunk);
    }
}
