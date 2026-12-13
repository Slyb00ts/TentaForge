// =============================================================================
// File: pool_spill_tests.rs
// Description: Tests of the pool's disk store over Metal's shared storage (ADR-0069 B3, commit 2): a seat's oldest
//              blocks spilled to the key/value disk tier as a job of the card's one table and filled back bit for bit,
//              a re-cut ordered behind the copies, and the store's geometry. Buffers are made and copied by the host;
//              no kernel runs.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu pool_spill -- --include-ignored
// =============================================================================

use super::*;
use crate::device::MetalDevice;
use crate::placement::SeatPlan;
use crate::seats::SeatPool;
use std::time::{Duration, Instant};
use tenta_pool_runtime::spill_jobs::SpillCause;

/// 1,024 half elements a row over 16-position blocks: 32 KiB a block a buffer.
const BLOCK_BYTES: usize = 32 << 10;

/// A host of one cached layer: a pool, its key and value buffers, and the engines' re-cut in small.
struct OneLayer {
    pool: SeatPool,
    caches: Vec<MetalBuffer>,
    /// The re-cuts that moved blocks or gave memory back (`recut_moving`).
    recuts: usize,
}

impl ArenaHost for OneLayer {
    fn pool(&self) -> &SeatPool {
        &self.pool
    }

    fn pool_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    fn arenas(&self) -> Vec<(ArenaKind, &MetalBuffer)> {
        vec![
            (ArenaKind::Key { layer: 0 }, &self.caches[0]),
            (ArenaKind::Value { layer: 0 }, &self.caches[1]),
        ]
    }

    fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer> {
        self.caches.iter_mut().collect()
    }

    fn replace_arenas(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()> {
        self.pool.commit(blocks)?;
        let paging = self.pool.paging();
        for (place, bytes) in [paging.key_cache_bytes(), paging.value_cache_bytes()]
            .into_iter()
            .enumerate()
        {
            self.caches[place] =
                crate::seats::regrown(device, self.pool.holding(), &self.caches[place], bytes)?;
        }
        Ok(())
    }

    fn replace_arenas_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        _moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        self.recuts += 1;
        self.replace_arenas(device, blocks)
    }

    fn pending_verify(&self) -> bool {
        false
    }
}

fn turn() -> std::sync::MutexGuard<'static, ()> {
    crate::device_tests::DEVICE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// The test's own directory under the build directory (`runtime/target`), never the source tree.
fn directory() -> std::path::PathBuf {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/apple-gpu-kv-disk-store-test");
    std::fs::create_dir_all(&directory).expect("the test's directory");
    directory
}

/// A pool of 2,048 blocks cut at 256, two seats, its buffers made; a disk store of `slots` slots attached.
fn host(device: &MetalDevice, slots: u64) -> OneLayer {
    host_of(device, 2048, slots)
}

/// [`host_sealed`] with its tier unsealed, the default.
fn host_of(device: &MetalDevice, pool_blocks: usize, slots: u64) -> OneLayer {
    host_sealed(device, pool_blocks, slots, false)
}

/// [`host`] over a pool of `pool_blocks` blocks (two seats of 1,024 blocks each), its store's ids from `pool_blocks`, its
/// tier sealed where `sealed`.
fn host_sealed(device: &MetalDevice, pool_blocks: usize, slots: u64, sealed: bool) -> OneLayer {
    let mut pool = SeatPool::new(
        device,
        1024,
        128,
        SeatPlan {
            seats: 2,
            window: 16_384,
            pool_blocks,
            cache: crate::placement::CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        },
    )
    .expect("a pool");
    pool.start_lazy(256, 2).expect("256 blocks cut");
    let paging = pool.paging();
    let caches = vec![
        device.allocate(paging.key_cache_bytes()).expect("keys"),
        device.allocate(paging.value_cache_bytes()).expect("values"),
    ];
    let mut host = OneLayer {
        pool,
        caches,
        recuts: 0,
    };
    attach_disk_store(
        &mut host,
        &directory(),
        slots * 2 * BLOCK_BYTES as u64,
        sealed,
        64,
    )
    .expect("the store");
    host
}

/// The byte block `block` of arena `place` holds in the test's pattern.
fn pattern(place: usize, block: u32) -> u8 {
    (block % 251) as u8 ^ (place as u8 * 0x5a) ^ 0x33
}

/// Writes the pattern into every block of `blocks` in both arenas.
fn write_pattern(host: &mut OneLayer, blocks: &[u32]) {
    for (place, cache) in host.caches.iter_mut().enumerate() {
        for &block in blocks {
            let at = block as usize * BLOCK_BYTES;
            cache.as_bytes_mut()[at..at + BLOCK_BYTES].fill(pattern(place, block));
        }
    }
}

/// Seat 0's row as the table holds it, store ids included.
fn raw_row(host: &OneLayer, count: usize) -> Vec<u32> {
    host.pool
        .row_entries(0, count)
        .into_iter()
        .map(|entry| entry.expect("a mapped entry"))
        .collect()
}

/// Runs `work` over the host's backing, the shared pool lent for it.
fn over_backing<R>(
    host: &mut OneLayer,
    device: &MetalDevice,
    work: impl FnOnce(&mut AppleBacking<'_, OneLayer>) -> R,
) -> R {
    let shared = host.pool_mut().lend_shared().expect("the pool is here");
    let mut backing = AppleBacking {
        shared,
        host,
        device,
    };
    let answer = work(&mut backing);
    let AppleBacking { shared, host, .. } = backing;
    host.pool_mut().return_shared(shared);
    answer
}

/// **The tier is sealed exactly where the plan asks it** (role 21's `parameters[1]`, ADR-0050 amendment of 2026-11-23):
/// unsealed by default, sealed when asked.
///
/// **Mutation.** Seal always, or never: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_disk_tier_is_sealed_exactly_where_the_plan_asks_it() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    for sealed in [false, true] {
        let host = host_sealed(&device, 2048, 48, sealed);
        let store = host.pool.jobs().store().expect("a store");
        assert_eq!(store.disk.is_sealed(), sealed, "the tier sealed: {sealed}");
    }
}

/// **The store's geometry is laid at pool set-up**: its first id is the pool's block count (the table addresses every
/// seat's whole window, so it is fixed), its slots the tier's bytes over one block of both arenas, each arena's block
/// its own, and the caps name the spill road of jobs on the card's queue; a second store is refused by name.
///
/// **Mutation.** Take the first id from the blocks cut rather than the pool's, or leave the caps' road `None`: this
/// fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_store_is_laid_at_pool_set_up_from_the_pools_block_count() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    let store = host.pool.jobs().store().expect("a store");
    assert_eq!(
        store.disk.geometry(),
        &KvDiskGeometry {
            first: 2048,
            slots: 48,
            block_bytes: vec![BLOCK_BYTES as u64, BLOCK_BYTES as u64],
        }
    );
    assert_eq!(host.pool.store_figures(), (48, 48, 0));
    let caps = AppleArenas::new(&mut host, &device).caps();
    assert_eq!(
        (caps.spill_road, caps.copy_queue),
        (Some(tenta_pool_runtime::SpillRoad::CopyQueueJobs), true)
    );
    assert!(matches!(
        attach_disk_store(&mut host, &directory(), 1 << 20, false, 64),
        Err(AppleRefusal::PrecisionRefused(_))
    ));
}

/// **A seat's oldest blocks spilled to the disk tier and filled back give back their bytes bit for bit**, both moves
/// jobs of the card's one table: seat 0's 64 blocks written with the pattern, its 32 oldest spilled (the row names
/// store slots from the commit on, the card blocks free), the card blocks then overwritten, the 32 filled back onto
/// card blocks the table picks; every filled block holds its original block's bytes in both arenas.
///
/// **Mutation.** Resolve the arenas from one base, seal or open the wrong arena's range, or commit a job before its
/// copies landed: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_seat_spilled_to_disk_and_filled_back_keeps_its_blocks_bytes() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    host.pool
        .map_through(0, 64 * 16)
        .expect("seat 0's 64 blocks");
    let blocks = host.pool.mapped_blocks(0, 64).expect("its blocks");
    write_pattern(&mut host, &blocks);
    let free = host.pool.free_blocks();
    let deadline = || Instant::now() + Duration::from_secs(30);
    let spilled = over_backing(&mut host, &device, |backing| {
        let planned = {
            let (pool, mut spill) = backing.spill_parts();
            pool.start_spill_job(&mut spill, &[(0, 64)], 32, SpillCause::Step)
                .expect("the spill job")
        };
        let landed = tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline())
            .expect("the spill landed");
        (planned, landed)
    });
    assert_eq!(spilled, (32, true));
    let rows = raw_row(&host, 64);
    assert!(
        rows[..32].iter().all(|&id| id >= 2048),
        "the oldest 32 name store slots"
    );
    assert_eq!(rows[32..], blocks[32..], "the rest stay on the card");
    assert_eq!(host.pool.free_blocks(), free + 32);
    assert_eq!(host.pool.store_figures(), (48, 16, 0));
    // the card blocks the seat gave up, overwritten
    for cache in &mut host.caches {
        for &block in &blocks[..32] {
            let at = block as usize * BLOCK_BYTES;
            cache.as_bytes_mut()[at..at + BLOCK_BYTES].fill(0);
        }
    }
    let filled = over_backing(&mut host, &device, |backing| {
        let fill = backing.shared.table.plan_fill(0, 32).expect("the fill");
        let planned = {
            let (pool, mut spill) = backing.spill_parts();
            pool.enqueue_moves(&mut spill, Vec::new(), vec![fill], SpillCause::Fill)
                .expect("the fill job")
        };
        let landed = tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline())
            .expect("the fill landed");
        (planned, landed)
    });
    assert_eq!(filled, (32, true));
    let rows = raw_row(&host, 64);
    assert!(rows.iter().all(|&id| id < 2048), "every block on the card");
    assert_eq!(host.pool.store_figures(), (48, 48, 0));
    for (place, cache) in host.caches.iter().enumerate() {
        for (at_row, &card) in rows[..32].iter().enumerate() {
            let at = card as usize * BLOCK_BYTES;
            assert!(
                cache.as_bytes()[at..at + BLOCK_BYTES]
                    .iter()
                    .all(|&byte| byte == pattern(place, blocks[at_row])),
                "arena {place}: block {card} holds block {}'s bytes",
                blocks[at_row]
            );
        }
    }
}

/// **A re-cut waits for every copy naming the arenas**: a spill job enqueued (its copies on the copy thread), then a
/// growth that re-cuts both buffers; when the growth returns no job is pending, the places name the new buffers, and
/// the blocks the job read come back from the tier bit for bit.
///
/// **Mutation.** Drop the order before the re-cut or the places' swap after it (`replace_ordered`): this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_recut_is_ordered_behind_a_running_copy_and_the_places_follow_it() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    host.pool
        .map_through(0, 64 * 16)
        .expect("seat 0's 64 blocks");
    let blocks = host.pool.mapped_blocks(0, 64).expect("its blocks");
    write_pattern(&mut host, &blocks);
    let planned = over_backing(&mut host, &device, |backing| {
        let (pool, mut spill) = backing.spill_parts();
        pool.start_spill_job(&mut spill, &[(0, 64)], 32, SpillCause::Step)
            .expect("the spill job")
    });
    assert_eq!(planned, 32);
    // a growth: every arena re-cut while the job's copies may still run
    let grown = AppleArenas::new(&mut host, &device)
        .map_extents(256, 256)
        .expect("a growth");
    assert!(matches!(grown.outcome, MapOutcome::Mapped), "{grown:?}");
    assert!(
        host.pool.jobs_mut().table_mut().jobs_idle(),
        "the re-cut waited for the copies"
    );
    let (block_bytes, held) = host
        .pool
        .jobs()
        .store()
        .expect("a store")
        .places
        .arena(0)
        .expect("arena 0");
    assert_eq!(
        (block_bytes, held),
        (BLOCK_BYTES as u64, host.caches[0].byte_len() as u64),
        "the places name the new buffer"
    );
    let landed = over_backing(&mut host, &device, |backing| {
        tenta_pool_runtime::SeatPool::land_spill_jobs(
            backing,
            Instant::now() + Duration::from_secs(30),
        )
        .expect("the spill landed")
    });
    assert!(landed);
    // what the job sealed is the pattern: read straight from the tier
    let store = host.pool.jobs().store().expect("a store");
    let rows = raw_row(&host, 32);
    for (place, &slot) in rows.iter().enumerate().take(32) {
        for arena in 0..2_u32 {
            let mut bytes = vec![0_u8; BLOCK_BYTES];
            store
                .disk
                .read(ArenaId(arena), slot, 0, &mut bytes)
                .expect("the sealed block");
            assert!(
                bytes
                    .iter()
                    .all(|&byte| byte == pattern(arena as usize, blocks[place])),
                "arena {arena}: slot {slot} holds block {}'s bytes",
                blocks[place]
            );
        }
    }
}

/// **A seat with a block on the disk tier is refused `INVALID` by name by every reader of its body, and no store id
/// reaches the buffers** (the coordinator's ruling of ADR-0069 B3: a seat on disk never passes by waiting, so never
/// `BUSY`): seat 0's 32 oldest blocks spilled, then the seat's blocks as groups 16, 30, 43 and 44 read them
/// (`mapped_blocks`: `seat_range_blocks`, `park_kv`, an import's check) and a prefix published over them (`share`,
/// group 28's handle that group 30 exports) are `INVALID` naming the disk tier, and the seat reads as on disk (what
/// group 43's size query answers 0 for), while seat 1, all on the device, reads as before; a body read handed a store
/// id is refused, never resolved past the buffers. Filled back, the seat reads its 64 blocks again (the size query its
/// real size).
///
/// **Mutation.** Drop the check in `mapped_blocks`, in `share` or in a step's `row`/`row_from`, answer `BUSY` (`TransferPending`) for it, answer
/// `body_on_disk` false, or let `read_body` index past a buffer: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_seat_on_disk_is_refused_invalid_by_name_by_every_reader_of_its_body() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    host.pool
        .map_through(0, 64 * 16)
        .expect("seat 0's 64 blocks");
    host.pool
        .map_through(1, 16 * 16)
        .expect("seat 1's 16 blocks");
    let deadline = || Instant::now() + Duration::from_secs(30);
    let spilled = over_backing(&mut host, &device, |backing| {
        {
            let (pool, mut spill) = backing.spill_parts();
            pool.start_spill_job(&mut spill, &[(0, 64)], 32, SpillCause::Step)
                .expect("the spill job");
        }
        tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline())
            .expect("the spill landed")
    });
    assert!(spilled);
    assert!(host.pool.body_on_disk(0), "seat 0 moves as no image");
    assert!(!host.pool.body_on_disk(1), "seat 1 is all on the device");
    let named = |answer: AppleResult<Vec<u32>>| match answer {
        Err(refusal @ AppleRefusal::InputRefused(_)) => {
            assert!(
                refusal.to_string().contains("key/value disk tier"),
                "{refusal}"
            );
            assert_eq!(
                tenta_device::plugin::refusal::RefusalClass::Invalid,
                refusal.refusal_class()
            );
        }
        other => panic!("a seat on disk answered {other:?}"),
    };
    named(host.pool.mapped_blocks(0, 64));
    named(host.pool.mapped_blocks(0, 1));
    named(host.pool.share(0, 16 * 16));
    // no step binds a row naming a store id: refused by name before any dispatch, the resident seat's row bound
    let step_named = |answer: AppleResult<()>| match answer {
        Err(refusal @ AppleRefusal::InputRefused(_)) => {
            assert!(
                refusal.to_string().contains("before any dispatch"),
                "{refusal}"
            );
            assert_eq!(
                tenta_device::plugin::refusal::RefusalClass::Invalid,
                refusal.refusal_class()
            );
        }
        other => panic!("a step's row of a seat on disk answered {other:?}"),
    };
    step_named(host.pool.row(0).map(drop));
    step_named(host.pool.row_from(0, 0).map(drop));
    step_named(host.pool.row_from(0, 40).map(drop));
    assert!(host.pool.row(1).is_ok() && host.pool.row_from(1, 0).is_ok());
    let resident = host
        .pool
        .mapped_blocks(1, 16)
        .expect("seat 1 is on the device");
    assert!(resident.iter().all(|&block| block < 2048));
    // no store id reaches the buffers: a body read handed one is refused
    let caches: Vec<&MetalBuffer> = host.caches.iter().collect();
    let mut into = vec![0_u8; BLOCK_BYTES];
    assert!(
        crate::seats::read_body(
            &caches,
            &[2048],
            (BLOCK_BYTES, BLOCK_BYTES),
            &[],
            0,
            &mut into
        )
        .is_err()
    );
    // filled back, the seat moves as an image of its 64 blocks again
    let filled = over_backing(&mut host, &device, |backing| {
        let fill = backing.shared.table.plan_fill(0, 32).expect("the fill");
        {
            let (pool, mut spill) = backing.spill_parts();
            pool.enqueue_moves(&mut spill, Vec::new(), vec![fill], SpillCause::Fill)
                .expect("the fill job");
        }
        tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline()).expect("the fill landed")
    });
    assert!(filled);
    assert!(!host.pool.body_on_disk(0), "seat 0 is on the device again");
    assert!(host.pool.row(0).is_ok(), "seat 0's row is bound again");
    let blocks = host
        .pool
        .mapped_blocks(0, 64)
        .expect("seat 0's blocks again");
    assert_eq!(blocks.len(), 64);
    assert!(blocks.iter().all(|&block| block < 2048));
}

/// **A seat given back while a block of it lies on the disk tier leaves no slot held** (the ruling's cure for a seat
/// that moves as no image: a want for a record takes the seat, and its retire frees the disk blocks too): seat 0's 32
/// oldest blocks spilled, then the seat given back to nothing (`release`, the retire's give-back): the store's free
/// slots are all of them again and no block is leaving. A lib test over the pool: the hosting test has no road to a
/// pool with a disk store without a model (role 21 is unlisted until commit 3).
///
/// **Mutation.** Leave a store slot held by a truncate: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_spilled_seat_given_back_leaves_no_disk_slot_held() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    host.pool
        .map_through(0, 64 * 16)
        .expect("seat 0's 64 blocks");
    let spilled = over_backing(&mut host, &device, |backing| {
        {
            let (pool, mut spill) = backing.spill_parts();
            pool.start_spill_job(&mut spill, &[(0, 64)], 32, SpillCause::Step)
                .expect("the spill job");
        }
        tenta_pool_runtime::SeatPool::land_spill_jobs(
            backing,
            Instant::now() + Duration::from_secs(30),
        )
        .expect("the spill landed")
    });
    assert!(spilled);
    assert_eq!(host.pool.store_figures(), (48, 16, 0), "32 slots held");
    host.pool.release(0).expect("the seat given back");
    assert_eq!(host.pool.held_blocks(0), 0);
    assert_eq!(
        host.pool.store_figures(),
        (48, 48, 0),
        "every slot free again"
    );
}

/// **Every re-cut orders behind the card's jobs and swaps the places, whoever asks it** (HIGH 1 of the review of
/// 1cc6f6ec6): `room_for_record`'s road (a drafter ring or a state record needing room) re-cuts through
/// `ArenaHost::recut`, the lowest function it calls, as every replacement of an arena's buffer does now
/// (`replace_ordered`). Seat 0's 32 oldest blocks spilled, the card blocks cleared, a fill job of them enqueued (its
/// copies on the copy thread), then a re-cut asked straight through `recut`: when it returns no job is pending, the
/// places name the new buffers, and once the fill lands every filled block of the new buffers holds its original
/// block's bytes.
///
/// **Mutation.** Let `recut` call `replace_arenas` without `replace_ordered`, or drop the swap in it: the fill writes the
/// old buffers (or the places name them) and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_recut_asked_outside_the_view_orders_behind_a_fill_and_the_places_follow_it() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    host.pool
        .map_through(0, 64 * 16)
        .expect("seat 0's 64 blocks");
    let blocks = host.pool.mapped_blocks(0, 64).expect("its blocks");
    write_pattern(&mut host, &blocks);
    let deadline = || Instant::now() + Duration::from_secs(30);
    let spilled = over_backing(&mut host, &device, |backing| {
        {
            let (pool, mut spill) = backing.spill_parts();
            pool.start_spill_job(&mut spill, &[(0, 64)], 32, SpillCause::Step)
                .expect("the spill job");
        }
        tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline())
            .expect("the spill landed")
    });
    assert!(spilled);
    for cache in &mut host.caches {
        cache.as_bytes_mut().fill(0);
    }
    let planned = over_backing(&mut host, &device, |backing| {
        let fill = backing.shared.table.plan_fill(0, 32).expect("the fill");
        let (pool, mut spill) = backing.spill_parts();
        pool.enqueue_moves(&mut spill, Vec::new(), vec![fill], SpillCause::Fill)
            .expect("the fill job")
    });
    assert_eq!(planned, 32);
    let before = host.caches[0].byte_len();
    // the re-cut `room_for_record` asks (a growth here: the new buffers made beside the old ones)
    host.recut(&device, 512).expect("the re-cut");
    assert!(host.caches[0].byte_len() > before, "new buffers");
    assert!(
        host.pool.jobs_mut().table_mut().jobs_idle(),
        "the re-cut waited for the fill's copies"
    );
    let store = host.pool.jobs().store().expect("a store");
    for (place, cache) in host.caches.iter().enumerate() {
        assert_eq!(
            store.places.arena(place).expect("the arena's place"),
            (BLOCK_BYTES as u64, cache.byte_len() as u64),
            "the places name arena {place}'s new buffer"
        );
    }
    let landed = over_backing(&mut host, &device, |backing| {
        tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline()).expect("the fill landed")
    });
    assert!(landed);
    let rows = raw_row(&host, 64);
    assert!(rows.iter().all(|&id| id < 2048), "every block on the card");
    for (place, cache) in host.caches.iter().enumerate() {
        for (at_row, &card) in rows[..32].iter().enumerate() {
            let at = card as usize * BLOCK_BYTES;
            assert!(
                cache.as_bytes()[at..at + BLOCK_BYTES]
                    .iter()
                    .all(|&byte| byte == pattern(place, blocks[at_row])),
                "arena {place}: block {card} of the new buffer holds block {}'s bytes",
                blocks[at_row]
            );
        }
    }
}

/// **The room road keeps a step's blocks from its first written position, not from what the seat holds** (HIGH 2 of
/// the review of 1cc6f6ec6): seat 0 holds 500 blocks and steps from position 64 (block 4, a rewind) through 540 blocks,
/// beside seat 1's 500 blocks that its own step writes from 0, on a pool of 1,024: the card is 16 blocks short, and the
/// road may spill only seat 0's blocks below block 4. It spills those 4 and answers the room short; every block from 4
/// on stays on the card, and seat 1 gives nothing.
///
/// **Mutation** (both run). Pass what the seat holds as the road's `position`: seat 0's oldest 16 blocks spill, blocks
/// 4 to 15 among them; pass it in `writes` too: seat 1's blocks spill. Either fails this.
#[test]
#[ignore = "opens the Metal device"]
fn the_room_road_keeps_a_rewound_steps_blocks_from_its_first_position() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host_of(&device, 1024, 48);
    // the whole pool cut first (a growth of the view), so the room road finds it at its bound
    let grown = AppleArenas::new(&mut host, &device)
        .map_extents(0, 1024)
        .expect("the whole pool cut");
    assert!(matches!(grown.outcome, MapOutcome::Mapped), "{grown:?}");
    host.pool
        .map_through(0, 500 * 16)
        .expect("seat 0's 500 blocks");
    host.pool
        .map_through(1, 500 * 16)
        .expect("seat 1's 500 blocks");
    // both seats' passes wrote what they hold
    host.pool.set_held(0, 500 * 16);
    host.pool.set_held(1, 500 * 16);
    assert_eq!(host.pool.free_blocks(), 24);
    let answer = crate::pool_view::back_for(
        &mut host,
        &device,
        &[(0, 4 * 16, 540 * 16), (1, 0, 500 * 16)],
    );
    if let Err(refusal) = &answer {
        assert!(
            crate::pool_view::ordinary_busy(refusal),
            "a room short is the road's BUSY: {refusal:?}"
        );
    }
    let rows: Vec<u32> = host
        .pool
        .row_entries(0, 500)
        .into_iter()
        .map(|entry| entry.expect("a mapped entry"))
        .collect();
    assert!(
        rows[4..].iter().all(|&id| id < 1024),
        "every block the step writes stays on the card: {:?}",
        &rows[..16]
    );
    assert!(
        rows[..4].iter().all(|&id| id >= 1024),
        "the blocks below the step's first spilled: {:?}",
        &rows[..4]
    );
    let other: Vec<u32> = host
        .pool
        .row_entries(1, 500)
        .into_iter()
        .map(|entry| entry.expect("a mapped entry"))
        .collect();
    assert!(other.iter().all(|&id| id < 1024), "seat 1 gives nothing");
}

/// **A give-back after a spill of several blocks is one re-cut** (`PoolArena::cuts_whole`, 3dea2bce3): the shared road
/// (`SeatPool::give_back_after_a_spill`, through `Paired`) asks this device's own cut once for the whole range, where
/// the trait's default cuts an extent at a time (one block here: one full re-cut of every live byte a block).
///
/// **Mutation.** Answer `cuts_whole` false on either view: the re-cut count is the blocks given, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_give_back_after_a_spill_of_several_blocks_is_one_recut() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = host(&device, 48);
    // the tier sits only behind the copy thread (23ba5613d): the room road's own spill is a job of the queue too
    assert!(
        host.pool
            .jobs_mut()
            .lend(|_, queue| tenta_pool_runtime::CopyQueue::store_only_behind_the_queue(queue))
    );
    host.pool
        .map_through(0, 64 * 16)
        .expect("seat 0's 64 blocks");
    let deadline = Instant::now() + Duration::from_secs(30);
    let spilled = over_backing(&mut host, &device, |backing| {
        let planned = {
            let (pool, mut spill) = backing.spill_parts();
            pool.start_spill_job(&mut spill, &[(0, 64)], 32, SpillCause::Step)
                .expect("the spill job")
        };
        tenta_pool_runtime::SeatPool::land_spill_jobs(backing, deadline).expect("the spill landed");
        planned
    });
    assert_eq!(spilled, 32);
    let (committed, recuts) = (host.pool.committed_blocks(), host.recuts);
    let (_, given) = over_backing(&mut host, &device, |backing| {
        tenta_pool_runtime::SeatPool::give_back_after_a_spill(backing, 32, 0)
            .expect("the give-back")
    });
    assert!(given > 1, "several blocks given back, {given}");
    assert!(host.pool.committed_blocks() < committed, "the buffers cut");
    assert_eq!(
        host.recuts,
        recuts + 1,
        "one re-cut for {given} blocks given back"
    );
}

// ---- the tier promised to one request at a time (decision 9 of ADR-0069's amendment of 2026-11-23) ------------------

/// A pool of 2,048 blocks of 64 KiB (both arenas), three seats of 1,024 blocks, its buffers cut at 64 blocks, under one
/// budget of `p` (a ledger of its own), `record` bytes held beside its caches as a hybrid's resident set of recurrent
/// buffers is (one seat's state record), and a disk store of `slots` slots attached after both, as the load does.
fn budgeted(device: &MetalDevice, p: u64, record: u64, slots: u64) -> OneLayer {
    let page = crate::platform::page_bytes().expect("a page");
    let mut pool = SeatPool::new(
        device,
        1024,
        128,
        SeatPlan {
            seats: 3,
            window: 16_384,
            pool_blocks: 2048,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
            recurrent_state_f32: false,
        },
    )
    .expect("a pool");
    pool.start_lazy(64, 2).expect("64 blocks cut");
    pool.hold_under(&tenta_cache::device_ledger::DeviceLedger::new(), p, 2, page)
        .expect("the caches under the budget");
    if record > 0 {
        pool.hold_record(record).expect("one seat's state record");
    }
    let paging = pool.paging();
    let caches = vec![
        device.allocate(paging.key_cache_bytes()).expect("keys"),
        device.allocate(paging.value_cache_bytes()).expect("values"),
    ];
    let mut host = OneLayer {
        pool,
        caches,
        recuts: 0,
    };
    attach_disk_store(
        &mut host,
        &directory(),
        slots * 2 * BLOCK_BYTES as u64,
        false,
        64,
    )
    .expect("the store");
    host
}

/// `seat`'s promise of `blocks` blocks through the engines' road (`pool_view::reserve_backed`: what the table cannot
/// promise from the blocks backed is backed first and the table asked again): `None` granted, else the shortfall.
fn promise(
    host: &mut OneLayer,
    device: &MetalDevice,
    seat: usize,
    blocks: usize,
) -> Option<(usize, usize)> {
    crate::pool_view::reserve_backed(host, device, |host| host.pool.reserve(seat, blocks * 16))
        .expect("answered")
}

/// The room road for `seat`'s steps through its first `blocks` blocks, a pass of 64 rows (4 blocks) at a time as a
/// prompt steps (`pool_view::back_for` writing from each pass's first position), the spill jobs it starts landed and the
/// road asked again until it answers, then each pass's blocks mapped and written.
fn step_through(host: &mut OneLayer, device: &MetalDevice, seat: usize, blocks: usize) {
    let mut at = host.pool.held_blocks(seat);
    while at < blocks {
        let to = (at + 4).min(blocks);
        let mut made = false;
        for _ in 0..16 {
            match crate::pool_view::back_for(host, device, &[(seat, at * 16, to * 16)]) {
                Ok(()) => {
                    made = true;
                    break;
                }
                Err(refusal) if crate::pool_view::ordinary_busy(&refusal) => {
                    over_backing(host, device, |backing| {
                        tenta_pool_runtime::SeatPool::land_spill_jobs(
                            backing,
                            Instant::now() + Duration::from_secs(30),
                        )
                        .expect("the jobs landed")
                    });
                }
                Err(refusal) => panic!("the room road refused: {refusal:?}"),
            }
        }
        assert!(
            made,
            "the room road never made seat {seat}'s room at block {at}"
        );
        host.pool.map_through(seat, to * 16).expect("mapped");
        host.pool.set_held(seat, to * 16);
        at = to;
    }
}

/// **The tier's card is what the budget backs beside one live seat's state record**: a `P` of 16 MiB, a record of
/// 4 MiB, 64 KiB blocks: 192 blocks (256 with no record). A lone request of 250 blocks, short of the card only by its own
/// record, is promised the card and the tier together and is the tiered seat; it never waits on the card's branch.
/// **(e)** A request of 150 blocks, within the card but past the 64 blocks backed, is promised unstaged once the
/// engines' road backs its extents, and steps.
///
/// **Mutation.** Pass the plain `P` (256: the record not taken off), and the 250-block request is promised from the card
/// alone, at most 192 blocks, and refused for ever: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_lone_request_short_of_the_card_by_its_own_record_is_the_tiers() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    assert_eq!(
        budgeted(&device, 16 << 20, 0, 512).pool.tier_card_blocks(),
        256
    );
    let mut host = budgeted(&device, 16 << 20, 4 << 20, 512);
    assert_eq!(
        host.pool.tier_card_blocks(),
        192,
        "P less the seat's record"
    );
    // (e) within the card, past what is backed: backed, then promised from the card alone
    assert_eq!(host.pool.block_limit(), 64);
    assert_eq!(
        promise(&mut host, &device, 0, 150),
        None,
        "granted, the extents backed"
    );
    assert_eq!(host.pool.tiered_seat(), None, "unstaged");
    step_through(&mut host, &device, 0, 150);
    assert_eq!(host.pool.blocks_on_disk(0), 0, "on the card");
    host.pool.reserve(0, 0).expect("ended");
    host.pool.release(0).expect("its blocks back");
    // the lone request past the card, short of it only by its own record
    assert_eq!(
        promise(&mut host, &device, 1, 250),
        None,
        "granted, no wait"
    );
    assert_eq!(host.pool.tiered_seat(), Some(1));
}

/// **(a) Two live requests that each fit the card and together pass it: the second waits**, its promise refused with
/// the ordinary shortfall whatever the tier has free, and granted once the first has ended and given its blocks back.
/// **(c)** A request beside an idle seat that holds the card is granted: the idle row's blocks spill to the tier for it.
///
/// **Mutation.** Promise every seat from the card and the store (the rule before decision 9): the second live request
/// is granted onto the disk, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_second_live_request_past_the_card_waits_and_an_idle_seat_spills_for_it() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = budgeted(&device, 16 << 20, 4 << 20, 512);
    assert_eq!(promise(&mut host, &device, 0, 120), None, "the first");
    let short = promise(&mut host, &device, 1, 120);
    assert!(
        short.is_some_and(|(wanted, room)| wanted == 120 && room < 120),
        "the second waits: {short:?}"
    );
    assert_eq!(host.pool.tiered_seat(), None);
    step_through(&mut host, &device, 0, 120);
    // (a) the first ends and gives its blocks back: the second is granted
    host.pool.reserve(0, 0).expect("ended");
    host.pool.release(0).expect("its blocks back");
    assert_eq!(
        promise(&mut host, &device, 1, 120),
        None,
        "granted after the first"
    );
    step_through(&mut host, &device, 1, 120);
    // (c) seat 1 ends and stays idle on the card; a new request of 120 blocks is granted and the idle row spills
    host.pool.reserve(1, 0).expect("ended, idle");
    assert_eq!(
        promise(&mut host, &device, 2, 120),
        None,
        "the idle row's blocks count"
    );
    step_through(&mut host, &device, 2, 120);
    assert!(host.pool.blocks_on_disk(1) > 0, "the idle row spilled");
    assert_eq!(
        host.pool.blocks_on_disk(2),
        0,
        "the new request is on the card"
    );
}

/// **(d) A card full of published prefixes**: blocks a handle alone holds are neither free nor spillable, so a lone
/// request that fits the card is refused with the ordinary shortfall (`BUSY`, the host's give road), and granted once
/// the handles are given back (`reserve_or_evict` takes prefixes back), never refused for good.
///
/// **Mutation.** Count a handle's blocks as spillable: the request is granted while they stand, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_card_full_of_prefixes_answers_the_shortfall_the_give_road_resolves() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = budgeted(&device, 16 << 20, 4 << 20, 512);
    assert_eq!(promise(&mut host, &device, 0, 192), None);
    step_through(&mut host, &device, 0, 192);
    let prefix = host.pool.share(0, 192 * 16).expect("published");
    host.pool.reserve(0, 0).expect("ended");
    host.pool
        .release(0)
        .expect("the seat lets go: the handle alone holds them");
    let short = promise(&mut host, &device, 1, 100);
    assert!(
        short.is_some_and(|(wanted, _)| wanted == 100),
        "the ordinary shortfall: {short:?}"
    );
    assert_eq!(host.pool.tiered_seat(), None);
    assert_eq!(host.pool.unshare(&prefix).expect("given back"), 192);
    assert_eq!(
        promise(&mut host, &device, 1, 100),
        None,
        "granted after the give"
    );
}

/// **A checkpoint the budget cannot back beside a promise skips a draft, never the promise**: a request of 160 blocks
/// (within the card of 192) is promised from the card alone, unstaged; a verify checkpoint of the seat's record (4 MiB)
/// then has no room (`record_room` answers `None`, so `can_back_a_shadow` is false and the seat drafts nothing), while
/// the promise stands.
///
/// **Mutation.** Count a checkpoint in the tier's card (128 blocks): the request is tiered needlessly early, and this
/// fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_checkpoint_the_budget_cannot_back_skips_a_draft_not_the_promise() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = budgeted(&device, 16 << 20, 4 << 20, 512);
    assert_eq!(promise(&mut host, &device, 0, 160), None);
    assert_eq!(host.pool.tiered_seat(), None, "on the card alone");
    step_through(&mut host, &device, 0, 160);
    assert!(
        matches!(
            host.pool.record_room(4 << 20),
            crate::seats::RecordRoom::None(_)
        ),
        "no checkpoint beside the promise: {:?}",
        host.pool.record_room(4 << 20)
    );
    assert_eq!(host.pool.held_blocks(0), 160, "the promise stands");
}

/// **The tiered seat gives way down to its floor, never below** (9ce41cecf's rule): a card of 192 blocks, the floor
/// the spill rule's keep (5 blocks for 64 rows). Seat 0 is promised 250 blocks, the tier's, and steps. A request of 180
/// blocks the card holds is promised beside it, and its room road spills seat 0's oldest card blocks to the store for
/// it, leaving seat 0 at least its floor on the card. A third request past what is left once seat 0 stands at its floor
/// meets the ordinary shortfall and waits; when seat 0 ends it is granted.
///
/// **Mutation.** Pass a floor of one block: seat 0 spills below its keep tail's figure and the third request is
/// granted at once, so this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_tiered_seat_gives_way_to_its_floor_and_a_request_past_it_waits() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = budgeted(&device, 16 << 20, 4 << 20, 512);
    let floor = host.pool.jobs().spill_rule().expect("the rule").keep;
    assert_eq!((host.pool.tier_card_blocks(), floor), (192, 5));
    assert_eq!(promise(&mut host, &device, 0, 250), None, "the tier's");
    assert_eq!(host.pool.tiered_seat(), Some(0));
    step_through(&mut host, &device, 0, 250);
    // a request the card holds: promised beside the tiered seat, which gives way
    assert_eq!(promise(&mut host, &device, 1, 180), None, "the card's");
    step_through(&mut host, &device, 1, 180);
    let card_of =
        |host: &OneLayer, seat: usize| host.pool.held_blocks(seat) - host.pool.blocks_on_disk(seat);
    assert_eq!(card_of(&host, 1), 180, "on the card");
    assert!(
        card_of(&host, 0) >= floor,
        "seat 0 keeps its floor: {}",
        card_of(&host, 0)
    );
    // what is left beside seat 0 at its floor: 192 - 180 - 5 = 7 blocks; a request of 10 waits
    let short = promise(&mut host, &device, 2, 10);
    assert!(
        short.is_some(),
        "a request past the floor's room waits: {short:?}"
    );
    host.pool.reserve(0, 0).expect("the tiered seat ends");
    host.pool.release(0).expect("its blocks back");
    assert_eq!(
        promise(&mut host, &device, 2, 10),
        None,
        "granted once it ended"
    );
}

/// **A card that cannot hold the floor refuses the start by its whole sentence**, before the store is added: the floor
/// and the card in blocks and positions, and the two ways out.
#[test]
fn a_card_below_the_floor_refuses_the_tier_by_its_whole_sentence() {
    assert_eq!(
        crate::seats::floor_refusal(17, 12),
        "--nvme: the key/value disk tier needs the tiered request's floor of 17 card blocks (272 positions) and the \
         pool's budget backs 12 card blocks (192 positions): serve a smaller window (--positions) or give the device \
         more memory (--vram)"
    );
}

/// **The tiered seat's floor is the card's** (the table's `BlockTable::tier_gives`, which the ledger's hold reads):
/// seat 1 holds the 64 blocks the caches are cut for, then seat 0 is promised 250 blocks, the tier's, holding none. The
/// table first answers the floor short on the card (`(5, 0)`: the keep, 5 blocks, is the card's, never the store's);
/// the backing cuts the caches for it and the promise is granted. After it every block the table takes of the card is
/// cut or held ahead in the ledger: the blocks in use, the floor the tiered seat lacks and what the store cannot take.
#[test]
#[ignore = "opens the Metal device"]
fn the_tiered_seats_floor_is_the_cards_and_is_backed() {
    let _turn = turn();
    let device = MetalDevice::open_default().expect("the device");
    let mut host = budgeted(&device, 16 << 20, 4 << 20, 512);
    assert_eq!(promise(&mut host, &device, 1, 64), None, "the card's");
    step_through(&mut host, &device, 1, 64);
    assert_eq!(host.pool.committed_blocks(), 64);
    assert_eq!(
        host.pool.reserve(0, 250 * 16).expect("an answer"),
        Some((5, 0)),
        "the floor is the card's: short by its 5 blocks"
    );
    assert_eq!(
        promise(&mut host, &device, 0, 250),
        None,
        "the tier's, once backed"
    );
    assert_eq!(host.pool.tiered_seat(), Some(0));
    let (card, store, _) = host.pool.tier_gives();
    assert_eq!(
        (card, store),
        (5, 245),
        "the floor on the card, the rest the store's"
    );
    let backed =
        host.pool.committed_blocks() as u64 * 64 * 1024 + host.pool.held_ahead().expect("a budget");
    assert!(
        backed >= (64 + card) as u64 * 64 * 1024,
        "the blocks in use and the floor are backed: {backed}"
    );
}
