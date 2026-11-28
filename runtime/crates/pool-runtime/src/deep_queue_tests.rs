// =============================================================================
// File: deep_queue_tests.rs
// Description: Scripted tests of a device's queue over its host store and the key/value disk tier (deep_queue.rs): the tier's slots, its opening below a store, a sink's and a rise's marked fences, a submission of both kinds refused whole, a healthy idle queue outliving the device's loss, and a failed queue taking no later job.
// Example: cargo test -p tenta-pool-runtime deep_queue
// =============================================================================

use super::*;
use crate::host_copy::tests::{Memory, PLACE_BYTES, ScriptedDevice, WAIT, copy, fence};
use tenta_cache::{BlockTable, CacheGeometry};

/// A pooled table of eight card blocks and `store` store slots behind them.
fn table(store: usize) -> BlockTable {
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
    if store > 0 {
        table.add_store(store).expect("a store");
    }
    table
}

/// The scripted device's tier of `bytes` below `table`'s store, one arena of `PLACE_BYTES` blocks.
fn open(
    table: &mut BlockTable,
    memory: &Arc<Memory>,
    bytes: u64,
) -> Option<DeepQueue<ScriptedDevice>> {
    let places = Arc::clone(memory) as Arc<dyn HostPlaces>;
    let ask = DiskStoreAsk {
        bytes,
        sealed: false,
        directory: std::env::temp_dir(),
    };
    let limits = HostCopyLimits {
        copies_a_submission: 4,
        copy_bytes_most: PLACE_BYTES,
        ..HostCopyLimits::default()
    };
    DeepQueue::open_below(table, vec![PLACE_BYTES], &ask, limits, "tenta-test", |_| {
        DeepSide {
            resolve: ScriptedDevice::default(),
            places,
            store_bytes: 3 * PLACE_BYTES,
        }
    })
    .expect("opened")
}

/// **A tier's slots are whole slots of every arena, inside the table's ids**: the bytes over
/// one slot's bytes, rounded down, never past the ids left before the table's unmapped mark.
///
/// **Mutation.** Round up, or leave the ids unbounded: this fails.
#[test]
fn a_tiers_slots_are_whole_and_inside_the_tables_ids() {
    assert_eq!(deep_slots_for(0, 4096, 100), 0);
    assert_eq!(deep_slots_for(4095, 4096, 100), 0);
    assert_eq!(deep_slots_for(4096, 4096, 100), 1);
    assert_eq!(deep_slots_for(3 * 4096 + 1, 4096, 100), 3);
    assert_eq!(deep_slots_for(u64::MAX, 0, 100), 0);
    // the last id is the table's unmapped mark and the one before it is never a slot's end
    assert_eq!(deep_slots_for(u64::MAX, 1, 0), u32::MAX - 1);
    assert_eq!(deep_slots_for(u64::MAX, 1, u32::MAX - 3), 2);
    assert_eq!(deep_slots_for(u64::MAX, 1, u32::MAX), 0);
}

/// **A tier opens below a store, in whole slots past the store's last id, and nowhere else**: a
/// table without a store, or bytes that hold no slot of every arena, open nothing and leave the
/// table as it was; otherwise the table has the slots the bytes hold and the tier's ids begin
/// past the store's.
///
/// **Mutation.** Open a tier on a table with no store, give the table its deep slots before the
/// bytes are known to hold one, or begin the tier's ids at the store's first: this fails.
#[test]
fn a_tier_opens_below_a_store_in_whole_slots_and_not_without_one() {
    let memory = Arc::new(Memory::new());
    let mut bare = table(0);
    assert!(open(&mut bare, &memory, 64 * PLACE_BYTES).is_none());
    assert_eq!(bare.deep_slots(), 0);
    let mut table = table(3);
    assert!(open(&mut table, &memory, PLACE_BYTES - 1).is_none());
    assert_eq!(table.deep_slots(), 0, "the table is as it was");
    let deep = open(&mut table, &memory, 4 * PLACE_BYTES + 100).expect("a tier");
    assert_eq!(table.deep_slots(), 4);
    let geometry = deep.geometry();
    assert_eq!(
        (geometry.first, geometry.slots, &geometry.block_bytes[..]),
        (11, 4, &[PLACE_BYTES][..]),
        "eight card blocks, three store slots, then the tier's four"
    );
    assert!(
        deep.window_reader().is_some(),
        "a queue over a tier reads it"
    );
}

/// **A sink's and a rise's copies are the deep queue's, their fences marked**: a submission
/// whose copies all name the tier is taken, runs on the copy thread and answers a fence with
/// [`DEEP_FENCE`], which the queue polls and waits by; one that names it in part is refused whole
/// with nothing queued, one that does not name it is not this queue's; and a queue that neither
/// failed nor holds a batch is not given up with the device's own.
///
/// **Mutation.** Drop the fence's mark, take a submission of both kinds, give a healthy idle
/// queue up with the device's, or answer a deep block as the device's memory: this fails.
#[test]
fn a_sink_and_a_rise_are_the_deep_queues_and_their_fences_are_marked() {
    let memory = Arc::new(Memory::new());
    let mut table = table(3);
    let mut deep = open(&mut table, &memory, 4 * PLACE_BYTES).expect("a tier");
    memory.set(2, 77);
    // a sink: store block 2 to deep block 12
    assert_eq!(deep.takes(&[copy(2, 12)]), Ok(true));
    let sink = fence(deep.try_submit(&[copy(2, 12)]).expect("the sink"));
    assert!(is_deep(sink), "the fence is the tier's queue's");
    assert!(!is_deep(Fence(sink.0 & !DEEP_FENCE)));
    deep.wait(sink, WAIT).expect("the sink landed");
    assert!(matches!(deep.poll(sink), FenceState::Done));
    // (the scripted memory holds a place at every id: a deep block answered as memory would
    // have written this one)
    assert_eq!(memory.block(12), vec![0; PLACE_BYTES as usize]);
    // a rise: deep block 12 into store block 5
    let rise = fence(deep.try_submit(&[copy(12, 5)]).expect("the rise"));
    deep.wait(rise, WAIT).expect("the rise landed");
    assert_eq!(memory.block(5), vec![77; PLACE_BYTES as usize]);
    assert_eq!(deep.batches_held(), 0);
    // a submission that names no block of the tier is the device's own queue's
    assert_eq!(deep.takes(&[copy(2, 3)]), Ok(false));
    // one of both kinds is refused whole, by name
    let both = deep.takes(&[copy(2, 13), copy(2, 3)]).unwrap_err();
    assert!(both.contains("whole or not at all"), "{both}");
    // the device's queue is given up; the tier's, idle and whole, stays
    assert_eq!(deep.lose(), None);
    assert!(!deep.is_lost());
    let again = fence(deep.try_submit(&[copy(2, 13)]).expect("a later sink"));
    deep.wait(again, WAIT).expect("it landed");
}

/// **A tier whose queue failed takes no later job, and goes with the device's own**: a
/// submission the queue refuses marks it; a later submission that names the tier is then refused
/// by name before anything is queued (a submission of the device's own queue is still not this
/// one's), and the table's loss gives the queue up with a certain retirement, none of its copies
/// running.
///
/// **Mutation.** Leave a refused submission unmarked, take a job of the tier's on a failed
/// queue, or keep a failed queue through the device's loss: this fails.
#[test]
fn a_failed_deep_queue_takes_no_later_job_and_goes_with_the_devices() {
    let memory = Arc::new(Memory::new());
    let mut table = table(3);
    let mut deep = open(&mut table, &memory, 4 * PLACE_BYTES).expect("a tier");
    // a copy between two blocks of the tier is no sink and no rise
    assert!(deep.try_submit(&[copy(12, 13)]).is_err());
    assert!(deep.is_lost());
    let gone = deep.takes(&[copy(2, 12)]).unwrap_err();
    assert!(gone.contains("was given up"), "{gone}");
    assert_eq!(deep.takes(&[copy(2, 3)]), Ok(false));
    assert_eq!(deep.lose(), Some(Failure::MoveFailed));
    assert!(deep.is_lost());
}
