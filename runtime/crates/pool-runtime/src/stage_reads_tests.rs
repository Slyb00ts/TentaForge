// =============================================================================
// File: stage_reads_tests.rs
// Description: Scripted tests of a staged pass's reads of the key/value disk tier (stage_reads.rs): a load's two arenas read into its set's two places and no other, a given-up queue refused by name, and the instrument's sums and line.
// Example: cargo test -p tenta-pool-runtime stage_reads
// =============================================================================

use super::*;
use crate::deep_queue::{DeepSide, DiskStoreAsk};
use crate::host_copy::HostCopyLimits;
use crate::host_copy::tests::{BASE, Memory, PLACE_BYTES, ScriptedDevice, WAIT, fence};
use crate::place::{CopyOp, Loc};
use tenta_cache::{BlockTable, CacheGeometry};

/// Block `block` of `arena`, whole.
fn place(arena: u32, block: u32) -> Loc {
    Loc::Block {
        arena: ArenaId(arena),
        block,
        offset: 0,
    }
}

/// A tier of two arenas (a layer's keys and values) below a store of three slots behind eight
/// card blocks: the tier's blocks are ids 11 and on.
fn tier(memory: &Arc<Memory>) -> DeepQueue<ScriptedDevice> {
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
    table.add_store(3).expect("a store");
    let places = Arc::clone(memory) as Arc<dyn HostPlaces>;
    let ask = DiskStoreAsk {
        bytes: 8 * PLACE_BYTES,
        sealed: false,
        directory: std::env::temp_dir(),
    };
    let limits = HostCopyLimits {
        copies_a_submission: 4,
        copy_bytes_most: PLACE_BYTES,
        ..HostCopyLimits::default()
    };
    DeepQueue::open_below(
        &mut table,
        vec![PLACE_BYTES, PLACE_BYTES],
        &ask,
        limits,
        "tenta-test",
        |_| DeepSide {
            resolve: ScriptedDevice::default(),
            places,
            store_bytes: 3 * PLACE_BYTES,
        },
    )
    .expect("opened")
    .expect("a tier")
}

/// The first byte of the scripted memory's block `block`.
fn at(block: u64) -> DeviceAddr {
    DeviceAddr(BASE + block * PLACE_BYTES)
}

/// **A load's two arenas are read into its set's two places, and into no other**: the keys'
/// block and the values' block of the tier land at the slot the run names in set `load % 2`,
/// the first arena at the set's first place and the second at its second, and the other set
/// stays as it was.
///
/// **Mutation.** Read every load into set 0, swap a set's two places, or read the first arena
/// twice: this fails.
#[test]
fn a_loads_two_arenas_are_read_into_its_sets_two_places() {
    let memory = Arc::new(Memory::new());
    let mut deep = tier(&memory);
    // the keys' block (arena 0) and the values' (arena 1) sink from store blocks 9 and 10 to the
    // tier's block 12 of each arena
    memory.set(9, 77);
    memory.set(10, 88);
    let sinks = [
        CopyOp {
            dst: place(0, 12),
            src: place(0, 9),
            bytes: PLACE_BYTES,
        },
        CopyOp {
            dst: place(1, 12),
            src: place(1, 10),
            bytes: PLACE_BYTES,
        },
    ];
    let sink = fence(deep.try_submit(&sinks).expect("the sinks"));
    deep.wait(sink, WAIT).expect("the sinks landed");
    // two sets of four slots a side: set 0 at blocks 20 (keys) and 24 (values), set 1 at 28 and 32
    let sets = [[at(20), at(24)], [at(28), at(32)]];
    let reads = StageReads::over(&deep, Arc::clone(&memory) as Arc<dyn HostPlaces>, sets)
        .expect("a whole queue")
        .expect("a tier");
    let runs = [StagedRun {
        store_first: 12,
        slot_first: 1,
        count: 1,
    }];
    // load 3 is set 1's
    reads
        .load(3, [ArenaId(0), ArenaId(1)], &runs)
        .expect("the load is read");
    let block = |value: u8| vec![value; PLACE_BYTES as usize];
    assert_eq!(
        memory.block(29),
        block(77),
        "the keys at set 1's first place"
    );
    assert_eq!(memory.block(33), block(88), "the values at its second");
    for untouched in (20..28).chain([28, 30, 31, 32, 34, 35]) {
        assert_eq!(memory.block(untouched), block(0), "block {untouched}");
    }
    // load 4 is set 0's
    reads
        .load(4, [ArenaId(0), ArenaId(1)], &runs)
        .expect("the load is read");
    assert_eq!(memory.block(21), block(77));
    assert_eq!(memory.block(25), block(88));
    // a block of the tier never written is refused, by the reader
    let never = [StagedRun {
        store_first: 13,
        slot_first: 0,
        count: 1,
    }];
    assert!(reads.load(0, [ArenaId(0), ArenaId(1)], &never).is_err());
}

/// **A queue that was given up reads nothing for a staged seat**: the pool manager's fault by
/// name, before any read.
///
/// **Mutation.** Hand out the reads of a given-up queue: this fails.
#[test]
fn a_given_up_queue_hands_out_no_reads() {
    let memory = Arc::new(Memory::new());
    let mut deep = tier(&memory);
    // a submission the queue refuses marks it (a block past the scripted memory)
    let refused = deep.try_submit(&[CopyOp {
        dst: place(0, 12),
        src: place(0, 4_000),
        bytes: PLACE_BYTES,
    }]);
    assert!(refused.is_err(), "{refused:?}");
    assert!(deep.is_lost());
    let sets = [[at(20), at(24)], [at(28), at(32)]];
    let refusal = StageReads::over(&deep, Arc::clone(&memory) as Arc<dyn HostPlaces>, sets)
        .expect_err("a given-up queue");
    assert!(refusal.contains("was given up"), "{refusal}");
}

/// **The instrument sums every pass and says one line every sixteen**, the sums so far under
/// the backend's name.
///
/// **Mutation.** Say the line every pass, count a run as one block, or leave a figure out of
/// the sums: this fails.
#[test]
fn the_instrument_sums_every_pass_and_says_one_line_every_sixteen() {
    let mut took = StageTook::default();
    let runs = [
        StagedRun {
            store_first: 12,
            slot_first: 0,
            count: 3,
        },
        StagedRun {
            store_first: 20,
            slot_first: 3,
            count: 2,
        },
    ];
    let pass = |took: &mut StageTook| {
        took.pass(
            "tenta-backend-test",
            &runs,
            Duration::from_millis(2),
            Duration::from_millis(3),
            Duration::from_millis(10),
        )
    };
    for _ in 0..STAGE_LINE_EVERY - 1 {
        assert_eq!(pass(&mut took), None);
    }
    assert_eq!(
        pass(&mut took).as_deref(),
        Some(
            "tenta-backend-test kv_stage passes=16 tier_blocks_read=80 read_ms=32.0 \
             consumed_wait_ms=48.0 pass_ms=160.0"
        )
    );
    assert_eq!(pass(&mut took), None);
    assert_eq!(took.passes, 17);
}

/// What a scripted device's order saw, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// The reading thread waited for load `0`'s set to be handed over, the keys' first byte of
    /// that set being what it was then.
    Waited(usize, u8),
    /// Load `0`'s gate was opened, the keys' first byte of set `1` being what it was then.
    Ready(usize, u8),
}

/// **A scripted device's order**: it logs every call, hands a set over at once, and abandons the
/// pass at the wait for `abandon_at`'s set where one is named.
struct Scripted<'a> {
    memory: &'a Memory,
    seen: std::sync::Mutex<Vec<Seen>>,
    abandon_at: Option<usize>,
}

impl Scripted<'_> {
    fn seen(&self) -> Vec<Seen> {
        std::mem::take(&mut *self.seen.lock().expect("the log"))
    }

    /// The first byte of slot 1 of the keys' place of `load`'s set: block 21 of set 0, block 29
    /// of set 1.
    fn keys_of(&self, load: usize) -> u8 {
        let keys = self
            .memory
            .block(if load.is_multiple_of(2) { 21 } else { 29 });
        keys.first().copied().unwrap_or(0)
    }
}

impl StageOrder for Scripted<'_> {
    fn wait_consumed(&self, load: usize, abandon: &AtomicBool) {
        let seen = Seen::Waited(load, self.keys_of(load));
        self.seen.lock().expect("the log").push(seen);
        if self.abandon_at == Some(load) {
            abandon.store(true, Ordering::Release);
        }
    }

    fn ready(&self, load: usize) {
        let seen = Seen::Ready(load, self.keys_of(load));
        self.seen.lock().expect("the log").push(seen);
    }
}

/// **The reading thread reads a pass's loads ahead in order, a set never rewritten before the
/// device handed it over** (`read_ahead`, AMD's `stage_layers` moved here): the first two loads
/// are read and opened at once; load `L` past them is read only after the wait for load `L - 2`'s
/// set, into set `L % 2`, from the arenas the backend names for it, and its gate opens after its
/// slice is in. A read the tier refuses, an arena a load does not name and an abandoned pass each
/// open every load's gate and fail the pass by name.
///
/// Two loads of a set never read the same byte here (a set's loads alternate between the two
/// arenas), so every entry of the log says whose slice the set held.
///
/// **Mutation.** Read a load before the wait for its set (the byte the wait saw), open a gate
/// before the read (the byte a gate saw), name another load's arenas or runs (the byte), leave a gate
/// shut on a failure or an abandoned pass (the log's length), or read on past an abandoned wait
/// (set 1's byte at the last gates): this fails.
#[test]
fn the_reading_thread_reads_ahead_in_order_and_opens_every_gate_on_a_failure() {
    let memory = Arc::new(Memory::new());
    let mut deep = tier(&memory);
    // the tier's block 12 of arena 0 holds 77 and of arena 1 holds 88 (the first test's sinks)
    memory.set(9, 77);
    memory.set(10, 88);
    let sinks = [
        CopyOp {
            dst: place(0, 12),
            src: place(0, 9),
            bytes: PLACE_BYTES,
        },
        CopyOp {
            dst: place(1, 12),
            src: place(1, 10),
            bytes: PLACE_BYTES,
        },
    ];
    let sink = fence(deep.try_submit(&sinks).expect("the sinks"));
    deep.wait(sink, WAIT).expect("the sinks landed");
    let sets = [[at(20), at(24)], [at(28), at(32)]];
    let reads = StageReads::over(&deep, Arc::clone(&memory) as Arc<dyn HostPlaces>, sets)
        .expect("a whole queue")
        .expect("a tier");
    let runs = [StagedRun {
        store_first: 12,
        slot_first: 1,
        count: 1,
    }];
    let order = |abandon_at| Scripted {
        memory: &memory,
        seen: std::sync::Mutex::new(Vec::new()),
        abandon_at,
    };
    // loads 0 and 1 read the keys from arena 0 (77), loads 2 and 3 from arena 1 (88), and so on:
    // the two loads that follow each other in a set read different bytes
    let arenas = |load: usize| {
        let first = ((load / 2) % 2) as u32;
        Ok([ArenaId(first), ArenaId(1 - first)])
    };
    let clear = || {
        for block in [21, 29] {
            memory.set(block, 0);
        }
    };

    let (whole, abandon) = (order(None), AtomicBool::new(false));
    // load 3 names no run of the tier (a ring round whose part of the span is resident)
    let by_load = |load: usize| -> &[StagedRun] { if load == 3 { &[] } else { &runs } };
    read_ahead(&reads, by_load, 5, arenas, &whole, &abandon).expect("five loads read");
    assert_eq!(
        whole.seen(),
        [
            Seen::Ready(0, 77),
            Seen::Ready(1, 77),
            Seen::Waited(0, 77),
            Seen::Ready(2, 88),
            Seen::Waited(1, 77),
            // nothing read for load 3: its set still holds load 1's slice, and its gate opens
            Seen::Ready(3, 77),
            Seen::Waited(2, 88),
            Seen::Ready(4, 77),
        ],
        "a set holds the load before's slice at the wait, and a load's own when its gate opens"
    );

    // a read the tier refuses (a block never written) at the first load: every gate opens
    clear();
    let never = [StagedRun {
        store_first: 13,
        slot_first: 1,
        count: 1,
    }];
    let (failed, abandon) = (order(None), AtomicBool::new(false));
    let error = read_ahead(&reads, |_| &never, 3, arenas, &failed, &abandon).expect_err("refused");
    assert!(
        error
            .to_string()
            .starts_with("load 0's slice of the key/value disk tier: "),
        "{error}"
    );
    assert_eq!(
        failed.seen(),
        [Seen::Ready(0, 0), Seen::Ready(1, 0), Seen::Ready(2, 0)]
    );

    // an arena the backend does not name for load 1: the same, load 0 already open
    clear();
    let (unnamed, abandon) = (order(None), AtomicBool::new(false));
    let error = read_ahead(
        &reads,
        |_| &runs,
        2,
        |load| {
            if load == 1 {
                Err(io::Error::other("no arena"))
            } else {
                arenas(load)
            }
        },
        &unnamed,
        &abandon,
    )
    .expect_err("no arena");
    assert_eq!(
        error.to_string(),
        "load 1's slice of the key/value disk tier: no arena"
    );
    assert_eq!(
        unnamed.seen(),
        [Seen::Ready(0, 77), Seen::Ready(0, 77), Seen::Ready(1, 0)]
    );

    // a pass abandoned while the thread waits for load 1's set: load 3 is never read
    clear();
    let (left, abandon) = (order(Some(1)), AtomicBool::new(false));
    let error = read_ahead(&reads, |_| &runs, 4, arenas, &left, &abandon).expect_err("abandoned");
    assert_eq!(
        error.to_string(),
        "a staged pass abandoned at its submission"
    );
    assert_eq!(
        left.seen(),
        [
            Seen::Ready(0, 77),
            Seen::Ready(1, 77),
            Seen::Waited(0, 77),
            Seen::Ready(2, 88),
            Seen::Waited(1, 77),
            // every gate opened: set 0 holds load 2's slice, and set 1 still load 1's (77), so
            // load 3's (88) was never read
            Seen::Ready(0, 88),
            Seen::Ready(1, 77),
            Seen::Ready(2, 88),
            Seen::Ready(3, 77),
        ]
    );
}

/// **A polled wait ends when its word says so or the pass is abandoned**, whichever is first.
///
/// **Mutation.** Ignore `abandon` (the second wait never returns), or return before `done`
/// (the count).
#[test]
fn a_polled_wait_ends_at_its_word_or_at_an_abandoned_pass() {
    let polls = std::cell::Cell::new(0_u32);
    let abandon = AtomicBool::new(false);
    wait_polled(
        || {
            polls.set(polls.get() + 1);
            polls.get() == 3_000
        },
        &abandon,
    );
    assert_eq!(polls.get(), 3_000, "past the spin, into the sleeps");
    polls.set(0);
    wait_polled(
        || {
            polls.set(polls.get() + 1);
            if polls.get() == 5 {
                abandon.store(true, Ordering::Release);
            }
            false
        },
        &abandon,
    );
    assert_eq!(polls.get(), 5);
}

/// **A pass's loads over the rows it reads**: a row read again while it is the latest load's or the one's before
/// continues that load, a row read again later is a load again, and every load's readers end before the first reader
/// of the load two after it. The sets of a row's loads: one where every load of it falls in one set, refused where two.
///
/// **Mutation caught:** a row read again apart continuing its first load (its set taken meanwhile), only the latest
/// load continued (the order of Gemma 4's shared layers, which read the last two rows, a load a reading), or a row's
/// loads in two sets admitted.
#[test]
fn a_row_read_again_apart_is_a_load_again() {
    // rows 0, 1, 0 (the load before: continued), 2, 3, 0 (apart: a new load), 3, 2 (continued)
    let reads = [
        Some(0),
        None,
        Some(1),
        Some(0),
        Some(2),
        Some(3),
        Some(0),
        Some(3),
        Some(2),
    ];
    let (loads, rows) = loads_of_rows(&reads);
    assert_eq!(
        loads,
        [
            Some(0),
            None,
            Some(1),
            Some(0),
            Some(2),
            Some(3),
            Some(4),
            Some(3),
            Some(5)
        ]
    );
    assert_eq!(rows, [0, 1, 2, 3, 0, 2]);
    // every load's last reader before the first reader of the load two after it
    let index = |load: usize, first: bool| {
        let found = loads
            .iter()
            .enumerate()
            .filter(|(_, at)| **at == Some(load))
            .map(|(index, _)| index);
        if first { found.min() } else { found.max() }.expect("read")
    };
    for load in 0..rows.len() - STAGE_SETS {
        assert!(
            index(load, false) < index(load + STAGE_SETS, true),
            "load {load}"
        );
    }
    // row 0 at loads 0 and 4 (set 0), row 2 at loads 2 and 5 (sets 0 and 1): refused
    assert_eq!(
        stage_sets_of_rows(&[0, 1, 0, 2, 3, 0, 3], 4),
        Some(vec![0, 1, 0, 1])
    );
    assert_eq!(stage_sets_of_rows(&[0, 1, 0, 2, 3, 0, 3, 2], 4), None);
    // a row no read names takes its own parity; a read past the rows is refused
    assert_eq!(stage_sets_of_rows(&[0, 1], 4), Some(vec![0, 1, 0, 1]));
    assert_eq!(stage_sets_of_rows(&[0, 4], 4), None);
}
