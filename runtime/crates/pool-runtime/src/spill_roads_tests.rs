// =============================================================================
// File: spill_roads_tests.rs
// Description: Host tests of the spill and fill jobs' roads (ADR-0069 slice 2b-3b, commit 3b-2) over a scripted host: a job's life from its start to its commit at rest, a commit held beside a chained pass, a seat a move holds cancelled at the commit, a queue lost certainly or uncertainly, a refused enqueue, the landing, the watermark's spill ahead of need, the fill-back and its drain's failure, the settle, and a device whose spills are not jobs.
// Example: cargo test -p tenta-pool-runtime spill_roads
// =============================================================================

use crate::transfer::CopyDirection;
use crate::*;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};
use tenta_cache::kv_extents::ExtentConstants;
use tenta_cache::kv_table::KvTable;
use tenta_cache::{BlockTable, CacheGeometry};

/// The scripted devices' one error type.
fn string_refusal(refusal: PoolRefusal) -> String {
    refusal.to_string()
}

macro_rules! string_errors {
    ($($ty:ty),*) => {$(
        impl DeviceErrors for $ty {
            type Error = String;

            fn pool_refusal(refusal: PoolRefusal) -> String {
                string_refusal(refusal)
            }

            fn is_ordinary_busy(error: &String) -> bool {
                error.starts_with("busy")
            }

            fn torn(error: String) -> String {
                format!("torn: {error}")
            }
        }
    )*};
}

/// **Two arenas** at `0x1000_0000` and `0x8000_0000`, blocks of 256 and 512 bytes, card and store
/// ids alike (AMD's resolve).
fn pieces(arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
    let (base, bytes) = match arena.0 {
        0 => (0x1000_0000_u64, 256_u64),
        1 => (0x8000_0000, 512),
        _ => return Vec::new(),
    };
    vec![(
        DeviceAddr(base + u64::from(first) * bytes),
        u64::from(count) * bytes,
    )]
}

/// The arenas: what the device has (its spill road) and their geometry; no budget.
#[derive(Clone, Copy)]
pub(crate) struct Arenas {
    pub(crate) road: Option<SpillRoad>,
    /// A device that gives memory back only by re-cutting (the room road's give rule).
    pub(crate) arenas_move: bool,
    /// The device's account (a leaked one, so the views stay `Copy`): with one, extents unmap.
    pub(crate) account: Option<&'static tenta_cache::device_ledger::Account>,
}

impl PoolArena for Arenas {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            extents: false,
            arenas_move: self.arenas_move,
            host_extents: true,
            copy_queue: true,
            unified: false,
            unmap_credit: UnmapCredit::AtRetirement,
            spill_road: self.road,
            zeroed_at_map: false,
            queue_loss_is_device_loss: false,
            registers_off_thread: false,
        }
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        [(0_u32, 256_u64), (1, 512)]
            .into_iter()
            .map(|(arena, block_bytes)| ArenaGeometry {
                kind: if arena == 0 {
                    ArenaKind::Key { layer: 0 }
                } else {
                    ArenaKind::Value { layer: 0 }
                },
                base: pieces(ArenaId(arena), 0, 0)[0].0,
                block_bytes,
                extent_bytes: 0,
                extents: 0,
                host_extents: 0,
                scratch_block: None,
            })
            .collect()
    }

    fn account(&self) -> Option<&tenta_cache::device_ledger::Account> {
        self.account
    }

    fn map_extent(&mut self, _index: u32) -> Result<MapOutcome, String> {
        Err("no extents".to_owned())
    }

    fn unmap_extent(&mut self, _index: u32) -> Result<bool, String> {
        if self.account.is_some() {
            return Ok(true);
        }
        Err("no extents".to_owned())
    }

    fn map_host_extent(&mut self, _index: u32) -> Result<bool, String> {
        Err("no extents".to_owned())
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        0
    }

    /// A device that re-cuts renumbers below (the Apple GPU's, NVIDIA's rule); another moves the
    /// single-holder blocks.
    fn relocates_by(&self) -> RelocationRule {
        if self.arenas_move {
            RelocationRule::RenumberBelow
        } else {
            RelocationRule::LowestFreeBelow
        }
    }
}

/// **The compute order**: a drain logged (and refused when the test says so), the chained passes
/// the test sets, every row sent kept.
#[derive(Default)]
pub(crate) struct Compute {
    pub(crate) log: Vec<String>,
    pub(crate) chained: usize,
    pub(crate) refuse_drain: bool,
    /// A row sent is refused (a failure after the table moved).
    pub(crate) refuse_rows: bool,
    pub(crate) rows: Vec<(usize, Vec<u8>)>,
    /// Every synchronous copy call's copies (the room road's spill).
    pub(crate) copies: Vec<Vec<CopyOp>>,
    /// A synchronous copy is refused (before any table move of a fill inside the word).
    pub(crate) refuse_copies: bool,
}

impl Resolve for Compute {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        pieces(arena, first, count)
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl ComputeOrder for Compute {
    fn quiesce(&mut self) -> Result<(), String> {
        self.log.push("quiesce".to_owned());
        if self.refuse_drain {
            return Err("the drain failed".to_owned());
        }
        Ok(())
    }

    fn in_flight(&self) -> InFlight {
        InFlight {
            chained: self.chained,
            ..InFlight::default()
        }
    }

    fn settle_copy_jobs(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> Result<(), String> {
        self.log.push("copy_now".to_owned());
        if self.refuse_copies {
            return Err("the copy was refused".to_owned());
        }
        self.copies.push(copies.to_vec());
        Ok(())
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> Result<(), String> {
        assert_eq!(table, RowTable::Pool);
        if self.refuse_rows {
            return Err("the row was refused".to_owned());
        }
        self.rows.push((at, bytes.to_vec()));
        Ok(())
    }
}

/// **The raw copy queue**: a submission completes when the test says so (or at a wait, where
/// `lands_on_wait`), a fence fails once the test says so, and a loss answers the kind the test set.
pub(crate) struct Copy {
    /// Every submission's copies, in order.
    pub(crate) seen: Vec<Vec<CopyOp>>,
    pub(crate) submitted: usize,
    pub(crate) completed: usize,
    pub(crate) failing: bool,
    pub(crate) lost: Failure,
}

impl Resolve for Copy {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        pieces(arena, first, count)
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl CopyQueue for Copy {
    fn copy_bytes_most(&self) -> u64 {
        1 << 30
    }

    fn copies_a_submission(&self) -> usize {
        1_024
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        self.submitted - self.completed
    }

    fn after_compute(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
        self.seen.push(copies.to_vec());
        self.submitted += 1;
        Ok(Submitted::At(Fence(self.submitted as u64 - 1)))
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        if self.failing {
            FenceState::Failed(Failure::MoveFailed)
        } else if (fence.0 as usize) < self.completed {
            FenceState::Done
        } else {
            FenceState::Pending
        }
    }

    fn wait(&mut self, fence: Fence, _timeout: Duration) -> Result<(), String> {
        self.completed = self.completed.max(fence.0 as usize + 1);
        Ok(())
    }

    fn stall_is_loss(&self) -> Duration {
        Duration::from_secs(60)
    }

    fn lose(&mut self) -> Failure {
        self.lost
    }

    fn settle_staging(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// **The card's spill queue** as AMD's transfer is one: the crate's job table over the raw queue,
/// given up on a failure (uncertain where the loss says so), every block move ordered by a drain.
pub(crate) struct Queue {
    pub(crate) jobs: Jobs,
    pub(crate) copy: Copy,
    pub(crate) uncertain: bool,
    pub(crate) lands_on_wait: bool,
    pub(crate) refuse_enqueue: bool,
    pub(crate) ordered: Vec<usize>,
    /// A host transfer's copies pending ahead of the spill jobs.
    pub(crate) host_pending: bool,
    /// The store is reached only through this queue (a disk tier behind a host copy thread).
    pub(crate) store_behind: bool,
    /// The waits asked of an engine job.
    pub(crate) waits: usize,
    /// The queue below the host store was given up.
    pub(crate) deep_lost: bool,
    /// The spill sets a move crosses in two legs, on a device no one queue of which runs a move.
    pub(crate) staging: Option<TierStaging>,
    /// The enqueues still taken before one, and one only, is refused; `None` for no such count.
    pub(crate) enqueues_left: Option<usize>,
}

impl Queue {
    fn lose_queue(&mut self) {
        if self.copy.lose() == Failure::DeviceLost {
            self.uncertain = true;
        }
        self.jobs.fail_all();
    }
}

impl Resolve for Queue {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        pieces(arena, first, count)
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl CopyQueue for Queue {
    fn store_only_behind_the_queue(&self) -> bool {
        self.store_behind
    }

    fn copy_bytes_most(&self) -> u64 {
        self.copy.copy_bytes_most()
    }

    fn copies_a_submission(&self) -> usize {
        self.copy.copies_a_submission()
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        self.copy.batches_held_on_card()
    }

    fn after_compute(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
        self.copy.try_submit(copies)
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        self.copy.poll(fence)
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> Result<(), String> {
        self.copy.wait(fence, timeout)
    }

    fn stall_is_loss(&self) -> Duration {
        self.copy.stall_is_loss()
    }

    fn lose(&mut self) -> Failure {
        self.copy.lose()
    }

    fn settle_staging(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl BlockMoveOrder for Queue {
    fn jobs_idle(&self) -> bool {
        self.jobs.pending() == 0
    }

    fn order_before_block_moves(
        &mut self,
        touched: &[(DeviceAddr, DeviceAddr)],
    ) -> Result<(), String> {
        self.ordered.push(touched.len());
        if self.jobs.drain(&mut self.copy, Some(touched)).is_err() {
            self.lose_queue();
        }
        if self.uncertain {
            return Err("a transfer queue was lost without a certain retirement".to_owned());
        }
        Ok(())
    }
}

impl SpillQueue for Queue {
    fn lost_uncertainly(&self) -> bool {
        self.uncertain
    }

    fn deep_lost(&self) -> bool {
        self.deep_lost
    }

    fn tier_staging(&self) -> Option<TierStaging> {
        self.staging.clone()
    }

    fn enqueue_engine_job(
        &mut self,
        id: u64,
        way: JobWay,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> Result<(), String> {
        if self.refuse_enqueue {
            return Err("the queue refused".to_owned());
        }
        match self.enqueues_left {
            Some(0) => {
                // one enqueue is refused; the next is taken again
                self.enqueues_left = None;
                return Err("the queue refused".to_owned());
            }
            Some(left) => self.enqueues_left = Some(left - 1),
            None => {}
        }
        self.jobs
            .add::<String>(JobKey::Engine(id), way, copies, touches)
            .map_err(|error| error.to_string())?;
        self.advance_jobs();
        Ok(())
    }

    fn advance_jobs(&mut self) {
        if self
            .jobs
            .advance_at(&mut self.copy, BatchAt::Elsewhere)
            .is_err()
        {
            self.lose_queue();
        }
    }

    fn engine_job(&self, id: u64) -> Option<JobProgress> {
        self.jobs.get(JobKey::Engine(id)).map(CardJob::progress)
    }

    fn retire_engine_job(&mut self, id: u64) -> Option<JobProgress> {
        self.advance_jobs();
        self.jobs.retire(JobKey::Engine(id))
    }

    fn wait_engine_job(&mut self, id: u64, _deadline: Instant) -> Option<JobProgress> {
        self.waits += 1;
        if self.lands_on_wait {
            self.copy.completed = self.copy.submitted;
        }
        self.advance_jobs();
        self.engine_job(id)
    }

    fn host_jobs_pending(&self) -> bool {
        self.host_pending
    }

    fn lost(detail: String) -> String {
        format!("lost: {detail}")
    }
}

string_errors!(Arenas, Compute, Copy, Queue, Host);

/// **The device views a road reaches**, borrowed from the host's fields.
pub(crate) struct Device<'a> {
    arenas: &'a mut Arenas,
    compute: &'a mut Compute,
    queue: &'a mut Queue,
    constants: &'a PoolConstants,
}

string_errors!(Device<'_>);

impl SpillDevice for Device<'_> {
    type Arena = Arenas;
    type Compute = Compute;
    type Queue = Queue;

    fn arena(&self) -> &Arenas {
        self.arenas
    }

    fn compute(&self) -> &Compute {
        self.compute
    }

    fn compute_mut(&mut self) -> &mut Compute {
        self.compute
    }

    fn queue(&self) -> &Queue {
        self.queue
    }

    fn queue_mut(&mut self) -> &mut Queue {
        self.queue
    }

    fn constants(&self) -> &PoolConstants {
        self.constants
    }

    fn split_mut(&mut self) -> (&mut Arenas, &mut Compute, &mut Queue) {
        (self.arenas, self.compute, self.queue)
    }
}

/// **The engine as the roads' host**: the pool, its device, the seats a move holds, the records'
/// figures, and the seats the store's first blocks came from.
pub(crate) struct Host {
    pub(crate) pool: SeatPool,
    pub(crate) arenas: Arenas,
    pub(crate) compute: Compute,
    pub(crate) queue: Queue,
    pub(crate) constants: PoolConstants,
    pub(crate) holds: BTreeSet<usize>,
    pub(crate) stored: Vec<usize>,
    pub(crate) shadow: u64,
    /// The bytes the promised seats' records still want of the budget.
    pub(crate) records: u64,
    /// How many times the records' want was asked past the optional rings (`optional` false): a
    /// backing that may take a ring's bytes.
    pub(crate) asked_past_rings: std::cell::Cell<usize>,
    /// Whether the pool's seats rewind (`RoomHost::seats_rewind`).
    pub(crate) rewinds: bool,
    /// The card blocks an import's chain has planned (`MoveHolds::chain_blocks`).
    pub(crate) chain: BTreeSet<u32>,
}

impl RecordDemand for Host {
    fn record_granule(&self) -> Option<u64> {
        None
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, optional: bool) -> u64 {
        if !optional {
            self.asked_past_rings.set(self.asked_past_rings.get() + 1);
        }
        self.records
    }

    fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges {
            shadow: self.shadow,
            ..RecordCharges::default()
        }
    }

    fn give_back_spare_records(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl PoolHost for Host {
    type Arena<'a> = Arenas;

    fn pool_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    fn pool_and_arena(&mut self) -> (&mut SeatPool, Arenas) {
        (&mut self.pool, self.arenas)
    }

    fn recut_wait(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl MoveHolds for Host {
    fn holds_seat(&self, seat: usize) -> bool {
        self.holds.contains(&seat)
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        self.chain.clone()
    }
}

impl SpillHost for Host {
    type Device<'a> = Device<'a>;

    fn spill_parts(&mut self) -> (&mut SeatPool, Device<'_>) {
        (
            &mut self.pool,
            Device {
                arenas: &mut self.arenas,
                compute: &mut self.compute,
                queue: &mut self.queue,
                constants: &self.constants,
            },
        )
    }

    fn records_beside_the_free_room(&self, _optional: bool) -> u64 {
        0
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        self.stored.push(seat);
    }
}

/// **A host of four seats over 16 card blocks and 16 store slots** (block ids 16 to 31), a prompt
/// pass of 16 positions (a keep tail of two blocks, free marks `(2, 4)` with no shadow), its seats
/// holding `held` blocks each, its spills riding `road`.
pub(crate) fn host(held: [usize; 4], road: Option<SpillRoad>) -> Host {
    host_over(256, 16, 16, held, road)
}

/// [`host`] over seats of `positions` positions, `card` card blocks and `store` store slots
/// (block ids from `card`).
pub(crate) fn host_over(
    positions: usize,
    card: usize,
    store: usize,
    held: [usize; 4],
    road: Option<SpillRoad>,
) -> Host {
    let geometry = CacheGeometry::new(positions, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, card).expect("a pool");
    table.add_store(store).expect("a store");
    for (seat, blocks) in held.into_iter().enumerate() {
        if blocks > 0 {
            table
                .map_through(seat, blocks * 16)
                .expect("the seat's blocks");
        }
    }
    let arenas = Arenas {
        road,
        arenas_move: false,
        account: None,
    };
    let pool = SeatPool::cut(KvTable::Whole(table), None, 4, None, &arenas.geometry());
    Host {
        pool,
        arenas,
        compute: Compute::default(),
        queue: Queue {
            jobs: Jobs::default(),
            copy: Copy {
                seen: Vec::new(),
                submitted: 0,
                completed: 0,
                failing: false,
                lost: Failure::MoveFailed,
            },
            uncertain: false,
            lands_on_wait: false,
            refuse_enqueue: false,
            ordered: Vec::new(),
            host_pending: false,
            store_behind: false,
            waits: 0,
            deep_lost: false,
            staging: None,
            enqueues_left: None,
        },
        constants: PoolConstants {
            extents: ExtentConstants {
                extent_bytes: 32 << 20,
                granule: 2 << 20,
                page_bytes: 4096,
                block_positions: 16,
                most_pieces: 16_384,
                extents_in_p: 8,
            },
            spill: Some(SpillConstants {
                spill_blocks: 64,
                step_spill_wait: Duration::from_millis(20),
                import_spill_wait: Duration::from_secs(10),
            }),
            copies_a_compute_submit: 256,
            prompt_pass: 16,
            store: None,
            log_prefix: "test",
        },
        holds: BTreeSet::new(),
        stored: Vec::new(),
        shadow: 0,
        records: 0,
        asked_past_rings: std::cell::Cell::new(0),
        rewinds: true,
        chain: BTreeSet::new(),
    }
}

/// Starts a spill of `seats` on the host's device.
fn start(host: &mut Host, seats: &[(usize, usize)], count: usize) -> Result<usize, String> {
    let (pool, mut device) = host.spill_parts();
    pool.start_spill_job(&mut device, seats, count, SpillCause::Step)
}

/// Every submission the queue holds seen complete.
pub(crate) fn land(host: &mut Host) {
    host.queue.copy.completed = host.queue.copy.submitted;
}

/// **A spill job lives from its start to its commit at rest**: the start drains the compute order
/// before it plans, plans at most what lies below the seat's tail, and enqueues one job; a word
/// that finds it still copying leaves it; the first that finds it landed drains again, orders behind
/// every copy touching the moved blocks, commits (the rows sent, the card blocks free, the counters
/// moved) and names the seat the store's first blocks came from, once.
///
/// **Mutation caught:** a commit of a job still copying, no drain before the plan or the commit, the
/// rest not ordered behind the copies, the rows not sent, the counters off the moves, the store's
/// first blocks named at every commit, or the spill's job enqueued toward the card (or both ways).
#[test]
fn spill_roads_a_spill_job_lives_from_its_start_to_its_commit_at_rest() {
    let mut host = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let free = host.pool.table.free_blocks();
    assert_eq!(free, 8);
    // seat 0's two blocks below its tail, though four are asked
    assert_eq!(start(&mut host, &[(0, 2)], 4), Ok(2));
    assert_eq!(host.compute.log, ["quiesce"]);
    // a spill goes to the host: its batches are cut at the toward-host cap
    assert_eq!(
        host.queue.jobs.iter().map(CardJob::way).collect::<Vec<_>>(),
        [JobWay::Card(Some(CopyDirection::Out))]
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.queue.copy.submitted
        ),
        (1, 2, 1)
    );
    // still copying: nothing commits
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    assert!(host.compute.rows.is_empty());
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert!(host.pool.spill_jobs.is_empty());
    assert_eq!(host.compute.log, ["quiesce", "quiesce"]);
    // one range a run in each arena
    assert_eq!(host.queue.ordered, [2]);
    assert_eq!(host.compute.rows.len(), 1, "seat 0's row names the store");
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
            host.pool.landing_blocks(),
            host.pool.kv_use.spilled,
        ),
        (free + 2, 2, 0, 2)
    );
    assert_eq!(
        (
            host.pool.spill_jobs.started,
            host.pool.spill_jobs.committed,
            host.pool.spill_jobs.cancelled
        ),
        (1, 2, 0)
    );
    assert_eq!(
        host.stored,
        [0],
        "the store's first blocks came from seat 0"
    );
    // seat 1's blocks follow: the store is not empty any more, so no second name
    assert_eq!(start(&mut host, &[(1, 2)], 2), Ok(2));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (host.pool.table.store_held(), host.stored.as_slice()),
        (4, [0].as_slice())
    );
}

/// **A landed job commits only at rest, and a prefix's spill starts only at rest**: beside a chained
/// pass a landed job is left for a later word and a dead prefix's spill answers zero with nothing
/// planned; once the pass is gone the next word commits it.
///
/// **Mutation caught:** a landed job committed beside a chained pass, or a prefix spill planned
/// beside one.
#[test]
fn spill_roads_a_landed_job_commits_only_at_rest() {
    let mut host = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    land(&mut host);
    host.compute.chained = 1;
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.compute.rows.len()
        ),
        (1, 2, 0),
        "a chained pass reads the rows the commit would rewrite"
    );
    // a dead prefix's blocks, beside the chained pass: nothing planned
    let handle = match &mut host.pool.table {
        KvTable::Whole(table) => {
            let handle = table.share(1, 4).expect("a handle over seat 1's blocks");
            assert!(table.release(1).expect("seat 1 released"));
            table.spill_frozen_blocks();
            handle
        }
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    };
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &handle, 4), Ok(0));
    assert_eq!(host.pool.spill_jobs.len(), 1);
    host.compute.chained = 0;
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.compute.rows.len()
        ),
        (0, 0, 1)
    );
    // at rest the prefix's spill plans, and is the host's leaving until it commits
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &handle, 4), Ok(4));
    assert_eq!(host.pool.leaving_blocks(), 4);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (host.pool.leaving_blocks(), host.pool.table.store_held()),
        (0, 6)
    );
}

/// **A seat a move holds at the commit is cancelled, not committed**: the hold is read at rest, so
/// a seat a move took between the start and the commit keeps its card blocks.
///
/// **Mutation caught:** the hold not read, or read before the job was started only.
#[test]
fn spill_roads_a_seat_a_move_holds_at_the_commit_keeps_its_blocks() {
    let mut host = host([4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    host.holds.insert(0);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert!(host.pool.spill_jobs.is_empty());
    assert!(host.compute.rows.is_empty(), "no row moves");
    assert_eq!(
        (
            host.pool.table.store_held(),
            host.pool.table.held(0).expect("seat 0"),
            host.pool.landing_blocks(),
            host.pool.spill_jobs.committed,
            host.pool.spill_jobs.cancelled,
            host.stored.len(),
        ),
        (0, 4, 0, 0, 2, 0)
    );
}

/// **A queue that fails ends its job: retired certainly it is cancelled, lost uncertainly it is
/// abandoned and fences the model by name**: the certain failure moves nothing and leaves no floor;
/// the uncertain loss keeps the copies' reach as a floor, its store slots never handed out again,
/// answers the device's error of the lost queue, and no later spill starts as a job.
///
/// **Mutation caught:** an uncertain loss answered `Ok`, its reach not floored, a certain one
/// floored, or a job started on a queue lost uncertainly.
#[test]
fn spill_roads_a_failed_queue_cancels_and_a_lost_one_abandons_and_fences() {
    let mut host = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let free = host.pool.table.free_blocks();
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    host.queue.copy.failing = true;
    SeatPool::advance_spill_jobs(&mut host).expect("a certain failure answers nothing");
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.spill_jobs.lost_reach(),
            host.pool.spill_jobs.cancelled,
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
        ),
        (0, 0, 2, free, 0)
    );
    // a new queue, then a loss without a certain retirement
    host.queue.copy.failing = false;
    host.queue.jobs = Jobs::default();
    host.queue.copy.lost = Failure::DeviceLost;
    assert_eq!(start(&mut host, &[(1, 2)], 2), Ok(2));
    host.queue.copy.failing = true;
    let lost = SeatPool::advance_spill_jobs(&mut host).expect_err("an uncertain loss fences");
    assert_eq!(
        lost,
        "lost: spill job 1's transfer queue was lost without a certain retirement: its copies may \
         still read the card's blocks and write the host store"
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.spill_jobs.lost_reach(),
            host.pool.spill_jobs.card_reach(),
            host.pool.spill_jobs.cancelled,
        ),
        (0, 6, 6, 4)
    );
    let store_free = match &mut host.pool.table {
        KvTable::Whole(table) => table.store_free(),
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    };
    assert_eq!(
        store_free, 14,
        "the abandoned plan's slots are never handed out again"
    );
    let (pool, device) = host.spill_parts();
    assert!(!pool.spills_as_jobs(&device));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(0));
    assert_eq!(host.queue.copy.submitted, 2, "nothing more submitted");
}

/// The host's table given `slots` deep slots behind its store (ids from 32).
fn deepen(host: &mut Host, slots: usize) {
    match &mut host.pool.table {
        KvTable::Whole(table) => table.add_deep_store(slots).expect("deep slots"),
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
}

/// Seat 0's two oldest blocks spilled into the store and committed.
fn two_in_the_store(host: &mut Host) {
    assert_eq!(start(host, &[(0, 2)], 2), Ok(2));
    land(host);
    SeatPool::advance_spill_jobs(host).expect("committed");
    assert_eq!(host.pool.table.store_held(), 2);
}

/// **A sink and a rise are jobs of the same table, committed at rest** (ADR-0069 amendment of
/// 2026-11-23): a sink drains the compute order, plans a seat's store slots into deep slots and
/// enqueues one job that names no direction (neither end is the card); the row is unchanged while
/// it copies; its commit at rest sends the row, frees the store slots and counts the blocks
/// shifted, never spilled, and is the settle's alone (a road inside a word leaves a landed sink);
/// a rise brings them back the same way; and a pool whose table has no deep slots starts neither.
///
/// **Mutation caught:** a sink committed while it copies or by a road inside a word, a rise's
/// copies enqueued with no drain or a drain for a rise of nothing, the row not sent, the store slots kept, a sink counted as a spill or a fill, the job enqueued toward the
/// card or the host, or a sink started on a table with no deep slots.
#[test]
fn spill_roads_a_sink_and_a_rise_are_jobs_committed_at_rest() {
    let mut host = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    two_in_the_store(&mut host);
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(pool.start_sink_job(&mut device, &[(0, 2)], 4), Ok(0));
        assert_eq!(pool.start_rise_job(&mut device, 0, 4), Ok(0));
    }
    deepen(&mut host, 8);
    let (rows, quiesced) = (host.compute.rows.len(), host.compute.log.len());
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_sink_job(&mut device, &[(1, 2), (0, 2)], 4),
            Ok(2)
        );
    }
    assert_eq!(
        host.compute.log.len(),
        quiesced + 1,
        "drained before the plan"
    );
    assert_eq!(
        host.queue.jobs.iter().map(CardJob::way).collect::<Vec<_>>(),
        [JobWay::Tier],
        "a sink is the disk tier's queue's job, cut and counted as that queue's"
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.table.deep_free(),
            host.pool.table.deep_held(0),
            host.pool.landing_blocks(),
        ),
        (1, 6, Ok(0), 0),
        "the deep slots are taken and the row still names the store"
    );
    SeatPool::settle(&mut host, false).expect("advanced");
    assert_eq!(host.pool.spill_jobs.len(), 1, "still copying");
    land(&mut host);
    // a road inside a word leaves a landed sink for the next settle
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(
        (host.pool.spill_jobs.len(), host.pool.table.deep_held(0)),
        (1, Ok(0)),
        "landed, not committed inside a word"
    );
    SeatPool::settle(&mut host, false).expect("committed");
    assert_eq!(
        host.compute.rows.len(),
        rows + 1,
        "seat 0's row names the deep slots"
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.table.deep_held(0),
            host.pool.table.store_held(),
            host.pool.table.deep_free(),
        ),
        (0, Ok(2), 0, 6)
    );
    assert_eq!(
        (
            host.pool.spill_jobs.shifted,
            host.pool.spill_jobs.committed,
            host.pool.spill_jobs.filled,
            host.pool.spill_jobs.cancelled,
            host.pool.kv_use.spilled,
        ),
        (2, 2, 0, 0, 2),
        "two blocks spilled once, then shifted"
    );
    assert_eq!(host.stored, [0], "a sink names no first blocks");
    // the rise: back into the store's slots, the compute order drained before its copies (the
    // slots it writes may have been freed under a pass still pending) and not for a rise of nothing
    let drains = host.compute.log.len();
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_rise_job(&mut device, 1, 8),
            Ok(0),
            "seat 1 holds none"
        );
    }
    assert_eq!(host.compute.log.len(), drains, "nothing rises: no drain");
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(pool.start_rise_job(&mut device, 0, 8), Ok(2));
    }
    assert_eq!(
        host.compute.log.len(),
        drains + 1,
        "drained before the copies"
    );
    assert_eq!(
        host.pool.store_room(),
        14,
        "the store slots are taken at the plan"
    );
    land(&mut host);
    SeatPool::settle(&mut host, false).expect("committed");
    assert_eq!(
        (
            host.pool.table.deep_held(0),
            host.pool.table.store_held(),
            host.pool.table.deep_free(),
            host.pool.spill_jobs.shifted,
        ),
        (Ok(0), 2, 8, 4)
    );
    assert_eq!(host.compute.rows.len(), rows + 2);
}

/// **A promised ring among a sink's seats is passed over** (ADR-0069 amendment of 2026-12-05,
/// decision 9): the room road visits every seat outside the step, live ones included, so a sink
/// over several seats skips a ring holding a promise and plans the others' store slots, where a
/// direct ask of the ring alone is still refused by name.
///
/// **Mutation caught:** a sink that gives back every plan and fails on the first promised ring it
/// meets (one live ring then blocks every sink of the room road), or a ring planned below the card.
#[test]
fn spill_roads_a_sink_passes_over_a_promised_ring() {
    let mut host = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    two_in_the_store(&mut host);
    deepen(&mut host, 8);
    match &mut host.pool.table {
        KvTable::Whole(table) => {
            table.hold_ring_on_card(1).expect("a ring");
            table.reserve(1, 96).expect("promised");
            assert!(matches!(
                table.plan_sink(1, 2, 4),
                Err(tenta_cache::CapacityRefusal::RingOnCard { region: 1 })
            ));
        }
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_sink_job(&mut device, &[(1, 4), (0, 2)], 4),
            Ok(2),
            "the ring passed over, seat 0's two store slots planned"
        );
    }
    land(&mut host);
    SeatPool::settle(&mut host, false).expect("committed");
    assert_eq!(
        (
            host.pool.table.deep_held(0),
            host.pool.table.deep_held(1),
            host.pool.table.store_held(),
        ),
        (Ok(2), Ok(0), 0)
    );
}

/// **A sink that cannot commit gives its deep slots back**: a seat a move holds at the commit keeps
/// its store slots; a queue that fails cancels the plans; a refused enqueue keeps no job.
///
/// **Mutation caught:** a held seat's row renamed, or the deep slots kept after a held commit, a
/// failed queue or a refused enqueue.
#[test]
fn spill_roads_a_sink_that_cannot_commit_gives_its_deep_slots_back() {
    let mut host = host([4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    two_in_the_store(&mut host);
    deepen(&mut host, 8);
    let sink = |host: &mut Host| {
        let (pool, mut device) = host.spill_parts();
        pool.start_sink_job(&mut device, &[(0, 2)], 2)
    };
    // held at the commit
    assert_eq!(sink(&mut host), Ok(2));
    land(&mut host);
    host.holds.insert(0);
    SeatPool::settle(&mut host, false).expect("ended");
    assert_eq!(
        (
            host.pool.table.deep_held(0),
            host.pool.table.deep_free(),
            host.pool.table.store_held(),
            host.pool.spill_jobs.shifted,
            host.pool.spill_jobs.cancelled,
        ),
        (Ok(0), 8, 2, 0, 2)
    );
    host.holds.clear();
    // a refused enqueue
    host.queue.refuse_enqueue = true;
    assert_eq!(sink(&mut host), Err("the queue refused".to_owned()));
    assert_eq!(
        (host.pool.table.deep_free(), host.pool.spill_jobs.len()),
        (8, 0)
    );
    host.queue.refuse_enqueue = false;
    // a queue that fails
    assert_eq!(sink(&mut host), Ok(2));
    assert_eq!(host.pool.table.deep_free(), 6);
    host.queue.copy.failing = true;
    SeatPool::settle(&mut host, false).expect("a certain failure answers nothing");
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.table.deep_free(),
            host.pool.table.deep_held(0),
            host.pool.table.store_held(),
        ),
        (0, 8, Ok(0), 2)
    );
}

/// **A refused enqueue gives its plans back and keeps no job**: the id is spent, the store slots and
/// card blocks the plan held are free again.
///
/// **Mutation caught:** the plans kept held, or a job kept, after the refusal.
#[test]
fn spill_roads_a_refused_enqueue_gives_its_plans_back() {
    let mut host = host([4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    host.queue.refuse_enqueue = true;
    assert_eq!(
        start(&mut host, &[(0, 2)], 2),
        Err("the queue refused".to_owned())
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.pool.store_room(),
            host.pool.spill_jobs.started,
        ),
        (0, 0, 16, 0)
    );
    host.queue.refuse_enqueue = false;
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    assert_eq!(
        host.pool.spill_jobs.ids(),
        [1],
        "the refused job's id was spent"
    );
}

/// **A landing waits the jobs in flight and commits what landed**: a step whose room depends on a
/// job waits it; a job that does not land by the deadline stays in flight and the answer says so.
///
/// **Mutation caught:** a landing that waits nothing, or answers `true` with a job in flight.
#[test]
fn spill_roads_a_landing_waits_the_jobs_and_commits_what_landed() {
    let mut host = host([4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    assert_eq!(
        SeatPool::land_spill_jobs(&mut host, Instant::now()),
        Ok(false)
    );
    assert_eq!(host.pool.spill_jobs.len(), 1);
    host.queue.lands_on_wait = true;
    assert_eq!(
        SeatPool::land_spill_jobs(&mut host, Instant::now() + Duration::from_secs(1)),
        Ok(true)
    );
    assert_eq!(
        (host.pool.table.store_held(), host.pool.landing_blocks()),
        (2, 0)
    );
}

/// **The watermark spills only the idle seats, below their tails, up to the high mark**: with the
/// card's free blocks below the low mark and nothing in flight, the seats nobody promised, unpinned
/// and no move's, least recently used first, spill their blocks below their tails for what lifts
/// the free blocks to the high mark; with a job in flight, or the free blocks at the low mark,
/// nothing starts.
///
/// **Mutation caught:** a promised, pinned or held seat spilled, a seat's tail spilled, the count
/// past the high mark, or a second job beside one in flight.
#[test]
fn spill_roads_the_watermark_spills_idle_seats_below_their_tails() {
    // 15 of 16 card blocks held: one free, the low mark 2 and the high mark 4
    let mut host = host([4, 4, 4, 3], Some(SpillRoad::CopyQueueJobs));
    host.pool.granted[0] = 64;
    host.pool.kv_use.pin(1, true);
    host.holds.insert(2);
    let (pool, device) = host.spill_parts();
    assert_eq!(pool.free_marks(None, device.constants(), 0), (2, 4));
    // a promised seat's verify shadow of three blocks' bytes lifts both marks (a pool cut at its
    // size counts a block a byte)
    assert_eq!(pool.free_marks(None, device.constants(), 3), (5, 10));
    SeatPool::spill_ahead(&mut host).expect("spilled");
    // seat 3 alone is idle: one block below its tail of two, though three are wanted
    assert_eq!(host.pool.landing_blocks(), 1);
    assert_eq!(host.pool.spill_jobs.ids(), [0]);
    // a job in flight: no second one
    host.pool.granted[0] = 0;
    host.pool.kv_use.pin(1, false);
    host.holds.clear();
    SeatPool::spill_ahead(&mut host).expect("nothing more");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(store_blocks(&host, 3), 1);
    // two free blocks now: at the low mark nothing starts
    SeatPool::spill_ahead(&mut host).expect("nothing");
    assert!(host.pool.spill_jobs.is_empty());

    // every seat idle; seat 3 was mapped last, seat 1 before it, so 0 and 2 go first
    let mut host = self::host([4, 4, 4, 3], Some(SpillRoad::CopyQueueJobs));
    host.pool.kv_use.stamp(1);
    host.pool.kv_use.stamp(3);
    SeatPool::spill_ahead(&mut host).expect("spilled");
    assert_eq!(
        host.pool.landing_blocks(),
        3,
        "one free, three more to the high mark"
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (0..4)
            .map(|seat| store_blocks(&host, seat))
            .collect::<Vec<_>>(),
        [2, 0, 1, 0],
        "seat 0's two blocks below its tail, then one of seat 2's"
    );
    assert_eq!(host.pool.table.free_blocks(), 4);
}

/// The store blocks `seat` maps.
fn store_blocks(host: &Host, seat: usize) -> usize {
    let held = host.pool.table.held(seat).expect("a seat");
    let from = host.pool.table.store_base();
    host.pool
        .table
        .region_blocks(seat, held)
        .expect("its blocks")
        .into_iter()
        .filter(|&block| block as usize >= from)
        .count()
}

/// **Beside a tiered request the fill-back keeps the card's side of the promises and fills the
/// tiered request last** (decision 9): on a table whose store is the tier, seat 3 is promised
/// sixteen blocks, holds six and has four of them in the store; seat 0, promised from the card,
/// has one. Ten blocks of seat 3's promise are unmapped and the store's free slots take them all,
/// so the fill's floor for seat 0 is the high mark alone and its one block fills, first although
/// seat 3 was used last. Seat 3 itself still writes those ten blocks on the card, more than the
/// card has free, so none of its own fill back (the GB10's cell of 2026-11-24: 574 blocks filled
/// after every pass of a lone tiered prompt and spilled again for the next); with three left to
/// write, its fill takes the free block past them and the high mark.
///
/// **Mutation caught:** the tiered request's whole unmapped promise kept from another seat's fill
/// (nothing fills while it is promised), the tiered request filled in its recency's turn, or
/// nothing of what it still writes kept from its own fill.
#[test]
fn spill_roads_the_fill_back_beside_a_tiered_request() {
    let mut host = host([4, 4, 0, 6], Some(SpillRoad::CopyQueueJobs));
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table
        .hold_the_store_for_one_region(8, 2)
        .expect("the store is the tier");
    table.reserve(3, 256).expect("the tiered promise");
    assert_eq!(table.tiered_region(), Some(3));
    host.pool.granted[3] = 256;
    host.pool.granted[0] = 64;
    assert_eq!(start(&mut host, &[(0, 1), (3, 4)], 5), Ok(5));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!((store_blocks(&host, 0), store_blocks(&host, 3)), (1, 4));
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.table.promised_unmapped(),
            host.pool.table.promised_card_unmapped()
        ),
        (7, 10, 0)
    );
    host.pool.kv_use.stamp(0);
    host.pool.kv_use.stamp(3);
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(
        host.pool.spill_jobs.get(0).map(SpillJob::blocks),
        Some(1),
        "seat 0's block alone: the tiered seat still writes more than the card has free"
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!((store_blocks(&host, 0), store_blocks(&host, 3)), (0, 4));
    // **the tiered request's own fill waits for its writes**: spilled whole with ten blocks still
    // to write on a card of eight free, nothing fills; with three left to write, the free block
    // past them and the high mark fills
    let mut host = self::host([4, 4, 0, 6], Some(SpillRoad::CopyQueueJobs));
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table
        .hold_the_store_for_one_region(8, 2)
        .expect("the store is the tier");
    table.reserve(3, 256).expect("the tiered promise");
    host.pool.granted[3] = 256;
    assert_eq!(start(&mut host, &[(3, 6)], 6), Ok(6));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.table.promised_card_unmapped(),
            host.pool.table.fill_keeps(3)
        ),
        (8, 2, 10)
    );
    SeatPool::fill_ahead(&mut host).expect("nothing");
    assert!(
        host.pool.spill_jobs.is_empty(),
        "a block the tiered seat's next pass would spill again was filled"
    );
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table.reserve(3, 144).expect("nine blocks: three to write");
    assert_eq!((table.tiered_region(), table.fill_keeps(3)), (Some(3), 3));
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(
        host.pool.spill_jobs.get(0).map(SpillJob::blocks),
        Some(1),
        "the free block past the high mark and what it still writes"
    );
}

/// **Over a host store a request whose prompt passes the card fills back only once it is written** (NVIDIA's cards with a
/// host store, 2026-12-09; two depths, the store not the tier): seat 3 holds six blocks and four of them lie in the
/// store, seat 0 holds four. While its prompt is still to write (promised sixteen blocks, ten unmapped) the ten free
/// blocks are the high mark's four and its own writes', and nothing fills; promised ten (four unmapped: its decode's
/// quantum), the two free blocks past them fill, the newest of its stored blocks first.
///
/// **Mutation caught:** the room of the promises left out of a seat's own fill (its prompt's blocks fill and spill again),
/// or the oldest stored blocks filled first.
#[test]
fn spill_roads_the_fill_back_over_a_host_store_waits_for_the_prompt() {
    let mut host = host([4, 0, 0, 6], Some(SpillRoad::CopyQueueJobs));
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table.reserve(3, 256).expect("the prompt's promise");
    host.pool.granted[3] = 256;
    assert_eq!(start(&mut host, &[(3, 4)], 4), Ok(4));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            store_blocks(&host, 3),
            host.pool.table.free_blocks(),
            host.pool.table.fill_keeps(3)
        ),
        (4, 10, 10)
    );
    SeatPool::fill_ahead(&mut host).expect("nothing");
    assert!(
        host.pool.spill_jobs.is_empty(),
        "a block the prompt's next chunk would spill again was filled"
    );
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table.reserve(3, 160).expect("the decode's quantum left");
    host.pool.granted[3] = 160;
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(host.pool.spill_jobs.get(0).map(SpillJob::blocks), Some(2));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(store_blocks(&host, 3), 2);
    let store_from = host.pool.table.store_base();
    let blocks = host.pool.table.region_blocks(3, 6).expect("seat 3");
    assert!(
        blocks[..2]
            .iter()
            .all(|&block| block as usize >= store_from)
            && blocks[2..]
                .iter()
                .all(|&block| (block as usize) < store_from),
        "the newest stored blocks came back first: {blocks:?}"
    );
}

/// **The fill-back brings the promised seats' store blocks back onto the card past the high mark**:
/// a promised seat no move holds has its store blocks planned onto the free blocks past the high
/// mark, newest first, after a drain; a drain that fails gives the plans back; an idle seat's store
/// blocks stay; and nothing fills while a job is in flight.
///
/// **Mutation caught:** a fill past the floor, an idle or held seat filled, a fill beside a job, a
/// failed drain that keeps its plans, or the fill's job enqueued toward the host.
#[test]
fn spill_roads_the_fill_back_takes_the_room_past_the_high_mark() {
    let mut host = host([4, 4, 4, 0], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2), (1, 2)], 4), Ok(4));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (host.pool.table.store_held(), host.pool.table.free_blocks()),
        (4, 8)
    );
    // no seat promised: nothing fills
    SeatPool::fill_ahead(&mut host).expect("nothing");
    assert!(host.pool.spill_jobs.is_empty());
    // seat 0 promised and held by a move, seat 1 promised: seat 1 alone fills
    host.pool.granted[0] = 64;
    host.pool.granted[1] = 64;
    host.holds.insert(0);
    host.compute.refuse_drain = true;
    assert_eq!(
        SeatPool::fill_ahead(&mut host),
        Err("the drain failed".to_owned())
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.table.free_blocks(),
            host.pool.table.store_held()
        ),
        (0, 8, 4),
        "the failed drain gave the fill's plans back"
    );
    host.compute.refuse_drain = false;
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    // a fill goes to the card
    assert_eq!(
        host.queue.jobs.iter().last().map(CardJob::way),
        Some(JobWay::Card(Some(CopyDirection::In)))
    );
    assert_eq!(
        host.pool.spill_jobs.get(0).map(SpillJob::blocks),
        Some(2),
        "seat 1's two store blocks alone are planned: seat 0 is a move's"
    );
    // nothing beside the job in flight
    SeatPool::fill_ahead(&mut host).expect("nothing");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.spill_jobs.filled,
            host.pool.table.store_held(),
            host.pool.table.card_blocks_in_tail(1, 4).expect("seat 1"),
            host.pool.table.card_blocks_in_tail(0, 4).expect("seat 0"),
        ),
        (2, 2, 4, 2)
    );
    // the floor: the high mark (4) of free blocks stays; seat 0 freed and every seat promised,
    // eight free blocks leave four past the floor, the two store blocks of seat 0 take two
    host.holds.clear();
    SeatPool::fill_ahead(&mut host).expect("filled");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (host.pool.table.store_held(), host.pool.table.free_blocks()),
        (0, 4)
    );

    // the floor binds: eight free blocks, every seat promised with two store blocks, the high mark
    // of four kept free, so four of the eight store blocks come back
    let mut host = self::host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(
        start(&mut host, &[(0, 2), (1, 2), (2, 2), (3, 2)], 8),
        Ok(8)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    host.pool.granted.fill(64);
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(host.pool.spill_jobs.get(0).map(SpillJob::blocks), Some(4));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (host.pool.table.store_held(), host.pool.table.free_blocks()),
        (4, 4)
    );
}

/// **The fill-back leaves the blocks a record's cut needs free** (AMD's served run of 2026-11-23):
/// where the promised seats' records still want bytes the budget does not hold, the whole extents
/// that cover them stay free on the card beside the high mark, so the device's next word can cut
/// them; with the records backed the same pool fills.
///
/// **Mutation caught:** the records' blocks left out of the floor (the fill takes back what a
/// record's spill freed), or counted in extents instead of blocks.
#[test]
fn spill_roads_the_fill_back_leaves_a_records_cut_its_blocks() {
    let pool = |records: u64| {
        let mut host = host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
        // extents of four blocks; this host's arenas charge an extent one byte
        host.pool.extents = Some(tenta_cache::kv_extents::KvExtents {
            extent_blocks: 4,
            slack_blocks: 0,
            extents: 4,
            pool_blocks: 16,
            backed: 4,
            host_extents: 4,
        });
        assert_eq!(
            start(&mut host, &[(0, 2), (1, 2), (2, 2), (3, 2)], 8),
            Ok(8)
        );
        land(&mut host);
        SeatPool::advance_spill_jobs(&mut host).expect("committed");
        host.pool.granted.fill(64);
        host.records = records;
        assert_eq!(
            host.pool.blocks_a_record_cut_frees(None, records),
            4 * records as usize
        );
        SeatPool::fill_ahead(&mut host).expect("asked");
        host.pool.spill_jobs.get(0).map(SpillJob::blocks)
    };
    // eight free blocks, the high mark keeps four: four fill where no record is wanted
    assert_eq!(pool(0), Some(4));
    // one extent's bytes wanted: its four blocks stay free too, and nothing fills
    assert_eq!(pool(1), None);
    assert_eq!(pool(2), None);
    // a pool cut at its size cuts no extent for a record
    let whole = host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(whole.pool.blocks_a_record_cut_frees(None, 1 << 30), 0);
}

/// **The settle commits, then with `ahead` spills and fills ahead of need**: a word that only reads
/// commits what landed and starts nothing; every other word's settle also starts the watermark's
/// spill.
///
/// **Mutation caught:** a settle that ignores `ahead` either way, or one that does not commit.
#[test]
fn spill_roads_the_settle_commits_and_only_then_spills_ahead() {
    let mut host = host([4, 4, 4, 3], Some(SpillRoad::CopyQueueJobs));
    SeatPool::settle(&mut host, false).expect("settled");
    assert!(host.pool.spill_jobs.is_empty(), "a read asks for no room");
    SeatPool::settle(&mut host, true).expect("settled");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    land(&mut host);
    SeatPool::settle(&mut host, false).expect("settled");
    assert!(host.pool.spill_jobs.is_empty());
    assert_eq!(host.pool.table.store_held(), 3);
}

/// **A device whose spills are not jobs starts none**: the synchronous road (a tensor group's ranks,
/// a span's stages, NVIDIA until its transfer stream) and a device that spills nothing answer zero
/// with nothing planned or drained, and the watermark and the fill start nothing.
///
/// **Mutation caught:** a job started on another spill road.
#[test]
fn spill_roads_a_device_whose_spills_are_not_jobs_starts_none() {
    for road in [Some(SpillRoad::Compute), None] {
        let mut host = host([4, 4, 4, 3], road);
        assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(0), "{road:?}");
        SeatPool::settle(&mut host, true).expect("settled");
        assert!(host.pool.spill_jobs.is_empty(), "{road:?}");
        assert!(host.compute.log.is_empty(), "{road:?}");
        assert_eq!(host.queue.copy.submitted, 0, "{road:?}");
    }
}

/// The table of a whole pool.
fn whole(host: &mut Host) -> &mut BlockTable {
    match &mut host.pool.table {
        KvTable::Whole(table) => table,
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
}

/// **A published prefix written through frees its card blocks at the room road's ask, with no copy then** (the 31B's
/// 2K behind an 8K on a 3090, 2026-12-09: the ask waited 83 ms for the prefix's copy): the write-through starts beside a
/// chained pass with no drain, frees nothing and is no host's `leaving`; it lands beside the chained pass as copies.
/// Once the seat is gone the ask commits all four in the call: the card blocks free, the handle renamed, no copy
/// submitted and nothing leaving.
///
/// **Mutation caught:** the ask planning a copy for blocks whose copy landed (it answers zero, the blocks still on the
/// card), a write-through that drains the compute order, one counted as leaving, or a landed one left beside a chained
/// pass.
#[test]
fn spill_roads_a_published_prefix_written_through_frees_its_card_blocks_at_the_ask() {
    let mut host = host_over(256, 16, 48, [4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let handle = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        table.share(0, 4).expect("a handle")
    };
    host.compute.chained = 1;
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &handle, 0), Ok(4));
    assert!(host.compute.log.is_empty(), "no drain");
    assert_eq!(
        (host.pool.leaving_blocks(), host.pool.landing_blocks()),
        (0, 0)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    assert!(host.pool.spill_jobs.is_empty(), "landed beside the pass");
    assert_eq!(host.pool.table.mirrored_slots(), 4);
    assert_eq!(host.pool.table.free_blocks(), 12);
    host.compute.chained = 0;
    assert!(whole(&mut host).release(0).expect("the seat is gone"));
    let submitted = host.queue.copy.submitted;
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &handle, 4), Ok(4));
    assert_eq!(host.queue.copy.submitted, submitted, "no copy");
    assert_eq!(host.pool.table.free_blocks(), 16);
    assert_eq!(host.pool.leaving_blocks(), 0);
    assert!(host.pool.spill_jobs.is_empty());
    assert_eq!(whole(&mut host).take_renamed().len(), 4);
}

/// **A write-through still in flight is waited as a spill, and a dropped handle's copies are void**: asked while its
/// copies are on their way, the write-through is the host's `leaving` and commits at its landing; a handle dropped under
/// its write-through frees its card blocks at once and its store slots only once the copies landed.
///
/// **Mutation caught:** an in-flight write-through left a copy at the ask (nothing leaving, the blocks still on the
/// card after the landing), or a void copy's slot given back under the copy (or never).
#[test]
fn spill_roads_a_write_through_in_flight_is_waited_as_a_spill_and_a_dropped_handle_voids_it() {
    let mut host = host_over(256, 16, 48, [4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let (first, second) = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        let first = table.share(0, 4).expect("a handle");
        let second = table.share(1, 4).expect("a handle");
        assert!(table.release(0).expect("released"));
        assert!(table.release(1).expect("released"));
        (first, second)
    };
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &first, 0), Ok(4));
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &first, 4), Ok(4));
    assert_eq!(host.pool.leaving_blocks(), 4);
    assert_eq!(host.pool.table.free_blocks(), 8);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.leaving_blocks(),
            host.pool.table.free_blocks(),
            host.pool.table.store_held()
        ),
        (0, 12, 4)
    );
    // a handle dropped under its write-through
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &second, 0), Ok(4));
    assert_eq!(host.pool.table.store_held(), 8);
    whole(&mut host).unshare(&second).expect("dropped");
    assert_eq!(host.pool.table.free_blocks(), 16);
    assert_eq!(
        host.pool.table.store_held(),
        8,
        "the copies may still write"
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    assert_eq!(
        (
            host.pool.table.store_held(),
            host.pool.table.mirrored_slots()
        ),
        (4, 0)
    );
}

/// **A write-through keeps one whole served window of the store, as the host's prefix spills read it** (the review of
/// 2f32b6b5a, its Medium 3): over a region of 256 positions a store of 48 slots gives a write-through what lies past
/// `window_reach(256, padding)`, the window, the padding and the 256-position quantum, in blocks: 16 slots with no
/// padding, 15 with one block's.
///
/// **Mutation caught:** the room read past the region alone (32), or past the window without the padding (16 with it).
#[test]
fn spill_roads_a_write_through_keeps_one_served_windows_reach() {
    let host = host_over(256, 16, 48, [0; 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(window_reach(256, 16), 256 + 16 + TOP_UP_QUANTUM);
    assert_eq!(host.pool.write_through_room(0), 16);
    assert_eq!(host.pool.write_through_room(16), 15);
}

/// **A write-through copies one chunk a call** (the review of 2f32b6b5a, its Medium 2: a step's spill rides the same
/// copy queue behind it): a handle of 200 blocks is planned 128 copies, and the next call, once they landed, the 72 left.
///
/// **Mutation caught:** a whole handle's copies in one job (200).
#[test]
fn spill_roads_write_through_chunks_a_word() {
    let mut host = host_over(
        4096,
        256,
        600,
        [200, 0, 0, 0],
        Some(SpillRoad::CopyQueueJobs),
    );
    let handle = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        table.share(0, 200).expect("a handle")
    };
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_write_through(&mut device, &handle, 0),
        Ok(WRITE_THROUGH_BLOCKS_A_WORD)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &handle, 0), Ok(72));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    assert_eq!(host.pool.table.mirrored_slots(), 200);
}

/// **The room road's ask takes only the asked handle's live copies of a write-through** (the review of 2f32b6b5a, its
/// Medium 1): one write-through copies two handles' blocks; the second handle is dropped under it and one of its card
/// blocks published again by a third. The third's ask finds no live copy of its block in flight and plans its own
/// spill; the first's ask makes its four copies a spill, leaving at the landing, and the voided ones land as nothing.
///
/// **Mutation caught:** a job converted by a voided move (the third's ask answers the first's four as coming), or a
/// whole job counted as leaving (eight), or the riding copies committed (the first's commit frees the others' slots).
#[test]
fn spill_roads_the_room_roads_ask_takes_the_asked_live_copies_alone() {
    let mut host = host_over(256, 16, 48, [4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let (first, second) = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        let first = table.share(0, 4).expect("a handle");
        let second = table.share(1, 4).expect("a handle");
        assert!(table.release(0).expect("released"));
        assert!(table.release(1).expect("released"));
        (first, second)
    };
    let both: Vec<u32> = first.iter().chain(&second).copied().collect();
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &both, 0), Ok(8));
    let third = {
        let table = whole(&mut host);
        table.unshare(&second).expect("dropped");
        table.map_through(2, 16).expect("a block again");
        table.share(2, 1).expect("a handle")
    };
    assert!(
        second.contains(&third[0]),
        "the dropped handle's block again"
    );
    assert!(whole(&mut host).release(2).expect("released"));
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &third, 1), Ok(1));
    assert_eq!(host.pool.leaving_blocks(), 1);
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &first, 4), Ok(4));
    assert_eq!(host.pool.leaving_blocks(), 5);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.leaving_blocks(),
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
            host.pool.table.mirrored_slots()
        ),
        (0, 16, 5, 0)
    );
}

/// **A seat's spill takes the blocks a write-through copied first, with no copy** (the 3090's 120K turn after two cached
/// 64K turns, 2026-12-09: the staging windows' room was the seat's own attached prefix): with the copies of its four
/// blocks landed, a job spill and a synchronous spill of the seat both commit them to the copies' slots, the row sent
/// and the handle renamed, no copy made.
///
/// **Mutation caught:** a spill that copies blocks whose copy landed (a job enqueued, a synchronous copy made).
#[test]
fn spill_roads_a_seats_spill_takes_its_landed_copies() {
    for by_a_job in [true, false] {
        let mut host = host_over(256, 16, 48, [4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
        let handle = {
            let table = whole(&mut host);
            table.spill_frozen_blocks();
            table.share(0, 4).expect("a handle")
        };
        let (pool, mut device) = host.spill_parts();
        assert_eq!(pool.start_write_through(&mut device, &handle, 0), Ok(4));
        land(&mut host);
        SeatPool::advance_spill_jobs(&mut host).expect("landed");
        let submitted = host.queue.copy.submitted;
        if by_a_job {
            assert_eq!(start(&mut host, &[(0, 4)], 4), Ok(4));
        } else {
            SeatPool::spill_seats(&mut host, &[(0, 4)], 4).expect("spilled");
        }
        assert_eq!(host.queue.copy.submitted, submitted, "no copy job");
        assert!(host.compute.copies.is_empty(), "no copy");
        assert!(host.pool.spill_jobs.is_empty());
        assert_eq!(store_blocks(&host, 0), 4);
        assert_eq!(host.pool.table.free_blocks(), 16);
        assert_eq!(host.compute.rows.len(), 1, "the row sent");
        assert_eq!(whole(&mut host).take_renamed().len(), 4);
    }
}

/// **A block only cached handles hold whose copy landed is the fill-back's room** (the 3090's 64K first turn of
/// 2026-12-09, slower to decode with the cache on): a promised seat's four store blocks find the card's free blocks at
/// the high mark, beside twelve handle-only blocks written through; four of the copies are committed, the handles
/// renamed, and the fill takes the four blocks they free.
///
/// **Mutation caught:** the fill reading only the free blocks (nothing fills), or committing more copies than it
/// lacks (eight free after).
#[test]
fn spill_roads_a_fill_takes_the_room_of_written_through_handles() {
    let mut host = host_over(256, 16, 48, [4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    let handles: Vec<u32> = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        let mut handles = Vec::new();
        for seat in 1..4 {
            handles.extend(table.share(seat, 4).expect("a handle"));
            assert!(table.release(seat).expect("released"));
        }
        handles
    };
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &handles, 0), Ok(12));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    assert_eq!(start(&mut host, &[(0, 4)], 4), Ok(4));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (store_blocks(&host, 0), host.pool.table.free_blocks()),
        (4, 4)
    );
    host.pool.granted[0] = 64;
    host.pool.kv_use.stamp(0);
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(host.pool.table.mirrored_slots(), 8);
    assert_eq!(whole(&mut host).take_renamed().len(), 4);
    assert_eq!(host.pool.spill_jobs.get(0).map(SpillJob::blocks), Some(4));
}

/// **A promised seat's fill short of card blocks pushes the idle seats out** (the 3090's 120K after a burst of 32
/// clients, 2026-12-10: every idle lane below its keep tail, so no spill order's class held a block): seat 0 is promised
/// with two blocks in the store and two card blocks free, below the high mark of four, and seats 1 to 3 are idle, four
/// blocks each. The fill asks the four it lacks of the idle seats, least recently mapped first, each down to its last
/// block (seat 1's three, then one of seat 2's), as one push-out job; once it lands, the next fill brings seat 0's two
/// blocks back.
///
/// **Mutation caught:** no push-out (nothing fills: seat 0's two blocks stay in the store), the idle seats' keep tail
/// kept (their two blocks below it give two, not four), or a seat's last block pushed out.
#[test]
fn spill_roads_a_fill_short_of_room_pushes_the_idle_seats_out() {
    let mut host = host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(host.pool.table.free_blocks(), 2);
    host.pool.granted[0] = 64;
    host.pool.kv_use.stamp(0);
    SeatPool::fill_ahead(&mut host).expect("pushed out");
    assert_eq!(
        host.pool
            .spill_jobs
            .get(0)
            .map(|job| (job.cause(), job.blocks())),
        Some((SpillCause::PushOut, 4))
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (1..4)
            .map(|seat| store_blocks(&host, seat))
            .collect::<Vec<_>>(),
        [3, 1, 0],
        "each idle seat keeps its last block, the least recently mapped first"
    );
    SeatPool::fill_ahead(&mut host).expect("filled");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(store_blocks(&host, 0), 0, "seat 0's blocks came back");
}

/// **A seat pushed out for a promised seat is not filled back while that seat stands** (the push-out's guard): seat 1
/// gives three blocks for seat 0's fill, then a request comes back to it (promised, the most recently mapped). The fill
/// takes seat 0's two blocks and none of seat 1's, and no push-out takes a promised seat's blocks: the two do not take
/// the room from each other in turn. Once seat 0's promise ends, seat 1 fills as any promised seat (seat 0, idle now,
/// pushed out for it).
///
/// **Mutation caught:** the guard left out (seat 1, the most recently mapped, takes the two free blocks and seat 0's
/// stay in the store), or the ledger never forgotten (seat 1's three blocks stay in the store).
#[test]
fn spill_roads_a_pushed_out_seat_waits_for_the_seat_it_gave_way_to() {
    let mut host = host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    host.pool.granted[0] = 64;
    host.pool.kv_use.stamp(0);
    SeatPool::fill_ahead(&mut host).expect("pushed out");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(store_blocks(&host, 1), 3);
    host.pool.granted[1] = 64;
    host.pool.kv_use.stamp(1);
    SeatPool::fill_ahead(&mut host).expect("filled");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            store_blocks(&host, 0),
            store_blocks(&host, 1),
            host.pool.table.card_blocks_in_tail(0, 4).expect("seat 0"),
        ),
        (0, 3, 4),
        "seat 0 filled, seat 1 kept below the card, seat 0's blocks never pushed out"
    );
    // seat 0's request ends: it is idle, and gives way to seat 1's fill in turn
    host.pool.granted[0] = 0;
    for _ in 0..2 {
        SeatPool::fill_ahead(&mut host).expect("pushed out, then filled");
        land(&mut host);
        SeatPool::advance_spill_jobs(&mut host).expect("committed");
    }
    assert!(!host.pool.pushed_for_a_standing_seat(1));
    assert_eq!(
        store_blocks(&host, 1),
        0,
        "seat 1 fills once seat 0's promise ended"
    );
}

/// **A push-out asks no more than the fill could take once it landed** (the review of 44aab14f8, its Medium 3): seat 0 is
/// promised and decodes with two blocks in the store, seat 2 is promised four blocks it does not map yet (the card's side
/// of the promises, which every fill leaves), seats 1 and 3 are idle with four card blocks each. Two blocks are free:
/// with the six the idle seats could give, past the high mark (4) and seat 2's four, the fill could take none, so nothing
/// is pushed out. With seat 2's promise ended the same ask pushes the idle seats out, and the fill waits for the push-out
/// to land (its Medium 4): no fill job starts beside it, although two free blocks past the high mark would take two of
/// seat 0's four stored blocks at once.
///
/// **Mutation caught:** the ask left uncapped (the idle seats pushed out for room no fill takes), or the fill started in
/// the call that started the push-out.
#[test]
fn spill_roads_a_push_out_asks_only_the_room_a_fill_takes() {
    let mut host = host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 2)], 2), Ok(2));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(host.pool.table.free_blocks(), 2);
    whole(&mut host)
        .reserve(2, 8 * 16)
        .expect("seat 2's promise");
    host.pool.granted[0] = 64;
    host.pool.granted[2] = 8 * 16;
    host.pool.kv_use.stamp(0);
    SeatPool::fill_ahead(&mut host).expect("nothing to push out");
    assert!(
        host.pool.spill_jobs.is_empty(),
        "no push-out for room the fill leaves seat 2"
    );
    assert_eq!(
        host.pool.table.card_blocks_in_tail(1, 4).expect("seat 1"),
        4
    );
    // seat 2's promise ends: the fill could take seat 0's two blocks once the idle seats gave way, so they are pushed out
    whole(&mut host)
        .reserve(2, 4 * 16)
        .expect("seat 2's promise ended");
    host.pool.granted[2] = 0;
    SeatPool::fill_ahead(&mut host).expect("pushed out");
    assert_eq!(
        host.pool.spill_jobs.get(0).map(SpillJob::cause),
        Some(SpillCause::PushOut)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    SeatPool::fill_ahead(&mut host).expect("filled");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(store_blocks(&host, 0), 0, "seat 0 filled back");

    // six blocks free, seat 0's four in the store: the push-out's job starts alone, the fill at the next settle
    let mut host = self::host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
    assert_eq!(start(&mut host, &[(0, 4), (3, 2)], 6), Ok(6));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    host.pool.granted[0] = 64;
    host.pool.kv_use.stamp(0);
    SeatPool::fill_ahead(&mut host).expect("pushed out");
    assert_eq!(
        host.pool
            .spill_jobs
            .iter()
            .map(SpillJob::cause)
            .collect::<Vec<_>>(),
        vec![SpillCause::PushOut],
        "the fill waits for the push-out"
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    SeatPool::fill_ahead(&mut host).expect("filled");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(store_blocks(&host, 0), 0, "seat 0 filled back");
}

/// **A push-out marks the seats that gave blocks, no other** (the review of 44aab14f8, its Medium 2), and the ledger
/// forgets a seat's entries where its promise changes or it is released, and its settled askers before any early return
/// of the fill (its Medium 1): seat 1's blocks are all a cached prefix's too, so it gives nothing and is not marked, seat
/// 2 gives and is.
///
/// **Mutation caught:** every seat the plan reaches marked (seat 1 waits for seat 0 though it gave nothing), an asker's or
/// a released seat's entry kept, or the settled askers forgotten only past the fill's early returns.
#[test]
fn spill_roads_a_push_out_marks_the_seats_that_gave() {
    let mut host = host([4, 4, 4, 0], Some(SpillRoad::CopyQueueJobs));
    let _handle = whole(&mut host).share(1, 4).expect("a handle over seat 1");
    for seat in [2, 1, 0] {
        host.pool.kv_use.stamp(seat);
    }
    host.pool.granted[0] = 64;
    assert_eq!(
        SeatPool::push_out_idle_seats(&mut host, &[0], 4, false),
        Ok(3)
    );
    assert_eq!(host.pool.pushed_out[1], None, "seat 1 gave nothing");
    assert_eq!(host.pool.pushed_out[2], Some(0), "seat 2 gave three blocks");
    // an asker's entries go where its promise changes, a released seat's own entries with it
    host.pool.pushed_out[3] = Some(1);
    host.pool.forget_push_outs_of(0, false);
    assert_eq!(host.pool.pushed_out, vec![None, None, None, Some(1)]);
    host.pool.forget_push_outs_of(3, true);
    assert_eq!(host.pool.pushed_out, vec![None; 4]);
    // the fill forgets a settled asker even where it returns at once (a job in flight)
    host.pool.pushed_out[2] = Some(0);
    host.pool.granted[0] = 0;
    assert!(!host.pool.spill_jobs.is_empty());
    SeatPool::fill_ahead(&mut host).expect("nothing beside the job");
    assert_eq!(host.pool.pushed_out[2], None);
}

/// **A seat promised again is filled back whoever pushed it out** (the review of 670c54766, its Medium 2): seat 2 was
/// pushed out for seat 0, whose promise stands; a new request promised on seat 2 forgets that entry, so the fill takes
/// seat 2's lanes back at once, not when seat 0's promise ends. A promise that ends keeps the seat's own entries (an idle
/// seat is not filled back anyway) and forgets what it asked.
///
/// **Mutation caught:** a promise that begins forgetting only the entries the seat asked.
#[test]
fn spill_roads_a_seat_promised_again_forgets_who_pushed_it_out() {
    let mut host = host([4, 4, 4, 0], Some(SpillRoad::CopyQueueJobs));
    for seat in [2, 1, 0] {
        host.pool.kv_use.stamp(seat);
    }
    host.pool.grant(0, 64);
    assert_eq!(
        SeatPool::push_out_idle_seats(&mut host, &[0], 4, false),
        Ok(4)
    );
    assert_eq!(host.pool.pushed_out[2], Some(0), "seat 2 gave its blocks");
    assert!(host.pool.pushed_for_a_standing_seat(2));
    host.pool.pushed_out[3] = Some(2);
    host.pool.grant(2, 64);
    assert_eq!(host.pool.granted[2], 64);
    assert!(
        !host.pool.pushed_for_a_standing_seat(2),
        "seat 2's own entry went with its new promise"
    );
    assert_eq!(host.pool.pushed_out[3], None, "and what it asked before");
    // a promise that ends forgets what the seat asked, not its own entries
    host.pool.pushed_out[1] = Some(0);
    host.pool.pushed_out[0] = Some(2);
    host.pool.grant(0, 0);
    assert_eq!(host.pool.pushed_out, vec![Some(2), None, None, None]);
}

/// **An ask splits no more copies off a write-through than it asks** (the review of d578e0aa9, its Medium 2): a handle's
/// four blocks are written through, and the room road asks two of them. Two copies leave at the landing, the other two
/// land as copies beside their card blocks.
///
/// **Mutation caught:** every asked copy split (four leaving and four card blocks freed for an ask of two).
#[test]
fn spill_roads_an_ask_splits_no_more_copies_than_it_asks() {
    let mut host = host_over(256, 16, 48, [4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let handle = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        let handle = table.share(0, 4).expect("a handle");
        assert!(table.release(0).expect("released"));
        handle
    };
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &handle, 0), Ok(4));
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &handle, 2), Ok(2));
    assert_eq!(host.pool.leaving_blocks(), 2);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
            host.pool.table.mirrored_slots()
        ),
        (14, 2, 2)
    );
}

/// **A second handle's ask takes its copies off a write-through an earlier ask made a prefix spill** (the review of
/// 164b75071, its Medium 4): one write-through copies two cached handles' blocks; the first handle's ask makes its four
/// copies the job's spill, the second's rides it as copies. The second's ask then splits its four off the riding copies
/// as well, leaving at the landing, and the commit frees all eight card blocks.
///
/// **Mutation caught:** a job made a prefix spill passed over (the second's ask answers nothing: its blocks are copies in
/// flight, which its own plan passes over, and they stay on the card).
#[test]
fn spill_roads_a_second_ask_takes_its_copies_off_a_converted_write_through() {
    let mut host = host_over(256, 16, 48, [4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let (first, second) = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        let first = table.share(0, 4).expect("a handle");
        let second = table.share(1, 4).expect("a handle");
        assert!(table.release(0).expect("released"));
        assert!(table.release(1).expect("released"));
        (first, second)
    };
    let both: Vec<u32> = first.iter().chain(&second).copied().collect();
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &both, 0), Ok(8));
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &first, 4), Ok(4));
    assert_eq!(host.pool.leaving_blocks(), 4);
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_prefix_spill(&mut device, &second, 4), Ok(4));
    assert_eq!(host.pool.leaving_blocks(), 8);
    assert_eq!(host.pool.spill_jobs.len(), 1, "no second job");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        (
            host.pool.leaving_blocks(),
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
            host.pool.table.mirrored_slots()
        ),
        (0, 16, 8, 0)
    );
}

/// **A seat's spill whose every block comes from landed copies names the store's first blocks** (the review of
/// 164b75071, its Medium 5: the `streaming=on` line was lost): seat 0's four blocks written through, an empty store, and
/// a synchronous spill of the seat that commits the four copies and copies nothing names seat 0 once.
///
/// **Mutation caught:** the spill returning before it names the seat where nothing was copied.
#[test]
fn spill_roads_a_spill_of_landed_copies_names_the_first_stored_seat() {
    let mut host = host_over(256, 16, 48, [4, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    let handle = {
        let table = whole(&mut host);
        table.spill_frozen_blocks();
        table.share(0, 4).expect("a handle")
    };
    let (pool, mut device) = host.spill_parts();
    assert_eq!(pool.start_write_through(&mut device, &handle, 0), Ok(4));
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    assert_eq!(host.pool.table.store_held(), 0, "an empty store");
    SeatPool::spill_seats(&mut host, &[(0, 4)], 4).expect("spilled");
    assert!(host.compute.copies.is_empty(), "no copy");
    assert_eq!(store_blocks(&host, 0), 4);
    assert_eq!(host.stored, [0], "the first stored seat named");
}
