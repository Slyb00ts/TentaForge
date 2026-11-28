// =============================================================================
// File: spill_jobs_tests.rs
// Description: Host tests of the spill jobs' state (ADR-0069 slice 2b-3b, commit 3b-1): ABI 62's leaving figure (AMD's test, moved with its function), and a job's commit, cancel and abandon over a scripted copy queue under the card's job table, with the floor a lost queue leaves.
// Example: cargo test -p tenta-pool-runtime spill_jobs
// =============================================================================

use crate::transfer::CopyDirection;
use crate::*;
use std::slice::from_ref;
use std::time::Duration;
use tenta_cache::kv_table::KvTable;
use tenta_cache::{BlockTable, CacheGeometry};

/// **ABI 62's `leaving` counts the spills the host asked for, until each ends**: a dead prefix's
/// spill (`spill_prefix`) counts from its plan; a seat's spill for its own step, an import's, a
/// record's and the watermark's spill ahead of need never do, though their blocks are landing
/// too; a drop that leaves planned blocks with no holder takes their moves out, and the prefix's
/// commit leaves zero while the others are still planned. (AMD's
/// `kernels/schedule/spill_jobs.rs` test, moved with [`leaving_of`] in slice 2b-3b's 3b-1, its
/// assertions and counts unchanged.)
///
/// **Mutation caught:** a step's, an import's, a record's or the watermark's spill counted (the
/// first figure 6 or 7, or a claimed cause's nonzero), a voided move still counted (4 after the
/// drop), or the table's whole `held_by_spills` answered (9).
#[test]
fn leaving_counts_the_spills_the_host_asked_for_until_each_ends() {
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 16).expect("a pool");
    table.add_store(16).expect("a store");
    table.spill_frozen_blocks();
    // seat 0 steps; seat 1 published a prefix and is gone; seat 2 is idle
    table.map_through(0, 64).expect("seat 0's four blocks");
    table.map_through(1, 64).expect("seat 1's four blocks");
    let handle = table.share(1, 4).expect("a handle over seat 1's blocks");
    assert!(table.release(1).expect("seat 1 released"));
    table.map_through(2, 64).expect("seat 2's four blocks");
    let prefix = table
        .plan_handle_spill(&handle, 4)
        .expect("the prefix's plan");
    let step = table.plan_spill(0, 2, 3).expect("the step's own plan");
    let ahead = table.plan_spill(2, 3, 4).expect("the watermark's plan");
    assert_eq!(
        (
            prefix.moves().len(),
            step.moves().len(),
            ahead.moves().len()
        ),
        (4, 2, 3)
    );
    let leaving = |table: &BlockTable, jobs: &[(SpillCause, &[tenta_cache::PlannedSpill])]| {
        leaving_of(jobs.iter().copied(), |plan| table.held_by_spill(plan))
    };
    assert_eq!(table.held_by_spills(), 9, "every planned block is landing");
    assert_eq!(
        leaving(
            &table,
            &[
                (SpillCause::Prefix, from_ref(&prefix)),
                (SpillCause::Step, from_ref(&step)),
                (SpillCause::Ahead, from_ref(&ahead)),
            ]
        ),
        4,
        "the prefix's blocks leave for the host, the step's and the watermark's are no host word's"
    );
    for claimed in [
        SpillCause::Step,
        SpillCause::Import,
        SpillCause::Record,
        SpillCause::Ahead,
        SpillCause::Fill,
    ] {
        assert!(!claimed.leaves_for_the_host(), "{claimed:?}");
        assert_eq!(
            leaving(&table, &[(claimed, from_ref(&step))]),
            0,
            "{claimed:?}"
        );
    }
    // the handle's first two blocks given back: no holder is left, so their moves are void
    assert_eq!(table.unshare(&handle[..2]).expect("dropped"), 2);
    assert_eq!(
        leaving(&table, &[(SpillCause::Prefix, from_ref(&prefix))]),
        2
    );
    // the prefix's job commits: it is no job any more, its blocks free, the others still planned
    let free = table.free_blocks();
    let (_, moved) = table.commit_spill(prefix).expect("the prefix committed");
    assert_eq!((moved.len(), table.free_blocks()), (2, free + 2));
    assert_eq!(
        leaving(
            &table,
            &[
                (SpillCause::Step, from_ref(&step)),
                (SpillCause::Ahead, from_ref(&ahead)),
            ]
        ),
        0
    );
    assert_eq!(
        table.held_by_spills(),
        5,
        "the step's and the watermark's still land"
    );
    // a cut voids the watermark's moves of the blocks it unmaps
    table.truncate(2, 16).expect("seat 2 cut");
    assert_eq!(table.held_by_spill(&ahead), 1);
    table.cancel_spill(ahead);
    table.cancel_spill(step);
    assert_eq!(table.held_by_spills(), 0);
}

/// **The jobs in flight answer the same `leaving` as their plans** ([`SpillJobs::leaving`]): a
/// prefix's job counts until it is taken out, a step's never; the causes' names are the
/// `spill_job` line's words.
///
/// **Mutation caught:** `SpillJobs::leaving` over every job's plans (5), or a cause named off its
/// word.
#[test]
fn leaving_counts_the_jobs_in_flight_by_their_causes() {
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 16).expect("a pool");
    table.add_store(16).expect("a store");
    table.spill_frozen_blocks();
    table.map_through(0, 64).expect("seat 0's four blocks");
    table.map_through(1, 64).expect("seat 1's four blocks");
    let handle = table.share(1, 4).expect("a handle over seat 1's blocks");
    assert!(table.release(1).expect("seat 1 released"));
    let prefix = table
        .plan_handle_spill(&handle, 3)
        .expect("the prefix's plan");
    let step = table.plan_spill(0, 2, 3).expect("the step's own plan");
    let mut jobs = SpillJobs::default();
    let first = jobs.next_id();
    jobs.push(SpillJob::new(
        first,
        vec![prefix],
        Vec::new(),
        SpillCause::Prefix,
    ));
    let second = jobs.next_id();
    jobs.push(SpillJob::new(
        second,
        vec![step],
        Vec::new(),
        SpillCause::Step,
    ));
    assert_eq!((first, second, jobs.started), (0, 1, 2));
    assert_eq!(jobs.leaving(|plan| table.held_by_spill(plan)), 3);
    assert_eq!(
        jobs.iter()
            .map(|job| (job.cause().name(), job.blocks()))
            .collect::<Vec<_>>(),
        [("prefix", 3), ("step", 2)]
    );
    let prefix = jobs.remove(0).expect("the prefix's job");
    assert_eq!(jobs.leaving(|plan| table.held_by_spill(plan)), 0);
    assert!(jobs.remove(1).is_none(), "nothing past the last job");
    let mut table = KvTable::Whole(table);
    prefix.release(&mut table, false);
    let step = jobs.remove(0).expect("the step's job");
    step.release(&mut table, false);
    assert_eq!(table.held_by_spills(), 0);
    let names: Vec<&str> = [
        SpillCause::Step,
        SpillCause::Import,
        SpillCause::Record,
        SpillCause::Ahead,
        SpillCause::Prefix,
        SpillCause::Fill,
    ]
    .into_iter()
    .map(SpillCause::name)
    .collect();
    assert_eq!(
        names,
        ["step", "import", "record", "ahead", "prefix", "fill"]
    );
}

/// **A copy queue of the host tests**: every submission completes when the test says so, a fence
/// fails once the test says so, and a loss answers the kind the test set.
struct Queue {
    submitted: usize,
    completed: usize,
    failing: bool,
    lost: Failure,
}

impl Queue {
    fn new() -> Self {
        Self {
            submitted: 0,
            completed: 0,
            failing: false,
            lost: Failure::MoveFailed,
        }
    }
}

impl DeviceErrors for Queue {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

/// **Two arenas** at `0x1000_0000` and `0x8000_0000`, blocks of 256 and 512 bytes, card and store
/// ids alike (AMD's resolve).
impl Resolve for Queue {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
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

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl CopyQueue for Queue {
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

    fn try_submit(&mut self, _copies: &[CopyOp]) -> Result<Submitted, String> {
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

/// **A job's copies enqueued on the card's job table** as a backend enqueues them: its moves
/// ([`job_moves`]) expanded over the device's pieces ([`expand_moves`]), the copies under
/// [`JobKey::Engine`] of the job's id; answers the job and its moves.
fn enqueue(
    jobs: &mut SpillJobs,
    card: &mut Jobs,
    queue: &Queue,
    (plans, fills, cause): (
        Vec<tenta_cache::PlannedSpill>,
        Vec<tenta_cache::PlannedFill>,
        SpillCause,
    ),
) -> (u64, Vec<(u32, u32)>) {
    let moves = job_moves(&plans, &fills);
    let id = jobs.next_id();
    let expansion = expand_moves(
        &moves,
        &[ArenaId(0), ArenaId(1)],
        queue,
        queue.copy_bytes_most(),
    )
    .expect("every run resolved");
    card.add::<String>(
        JobKey::Engine(id),
        Some(CopyDirection::Out),
        expansion.copies,
        expansion.touches,
    )
    .expect("a new key");
    jobs.push(SpillJob::new(id, plans, fills, cause));
    (id, moves)
}

fn whole(table: &mut KvTable) -> &mut BlockTable {
    match table {
        KvTable::Whole(table) => table,
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
}

/// **A landed job commits, a failed one is cancelled and a lost one abandoned, its reach a floor**
/// (AMD's `advance_spill_jobs`, `commit_spill_job` and `end_failed_spill_job` over the state they
/// keep, on a scripted queue): a spill's copies, fed and seen done, commit (the rows name the store,
/// the card blocks free, the counters move); a fill whose fence failed on a queue retired certainly
/// is cancelled (its card blocks free again, the slots still the row's, no floor); a spill whose queue
/// was lost uncertainly is abandoned (its store slots never handed out again, the rows' blocks the
/// rows' as they were) and the card blocks its copies read stay a floor of the jobs' reach with no
/// job in flight.
///
/// **Mutation caught:** a lost job's reach not kept (`card_reach` 0 after it), a certain failure
/// floored (`lost_reach` 4), an abandoned plan cancelled (the store's three slots back), a cancelled
/// fill abandoned (its card blocks gone), or the counters moved off the job's blocks.
#[test]
fn spill_jobs_a_job_commits_cancels_or_is_abandoned_and_a_lost_one_floors_the_reach() {
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut pool = BlockTable::pooled(geometry, 16).expect("a pool");
    pool.add_store(16).expect("a store");
    pool.map_through(0, 64).expect("seat 0's four blocks");
    pool.map_through(1, 64).expect("seat 1's four blocks");
    let mut table = KvTable::Whole(pool);
    let mut jobs = SpillJobs::default();
    let mut card = Jobs::default();
    let mut queue = Queue::new();
    let free = table.free_blocks();
    assert_eq!(free, 8);

    // 1. seat 0's three oldest blocks spill and land: the commit
    let plans = table
        .plan_spill_in_order(&[(0, 3)], 3)
        .expect("seat 0's plan");
    let (id, moves) = enqueue(
        &mut jobs,
        &mut card,
        &queue,
        (plans, Vec::new(), SpillCause::Step),
    );
    assert_eq!(moves, [(0, 16), (1, 17), (2, 18)]);
    assert_eq!(
        (jobs.len(), jobs.card_reach(), table.held_by_spills()),
        (1, 3, 3)
    );
    card.advance_at(&mut queue, BatchAt::Elsewhere)
        .expect("fed");
    assert_eq!(
        card.get(JobKey::Engine(id)).map(CardJob::state),
        Some(JobState::Pending)
    );
    // one run in each arena, one submission
    assert_eq!(queue.submitted, 1);
    queue.completed = 1;
    card.advance_at(&mut queue, BatchAt::Elsewhere)
        .expect("seen done");
    assert_eq!(
        card.retire(JobKey::Engine(id)).map(|done| done.state),
        Some(JobState::Done)
    );
    let job = jobs.remove(0).expect("the landed job");
    let blocks = job.blocks();
    let (plans, fills, _) = job.into_moves();
    assert!(fills.is_empty());
    let mut committed = 0;
    for plan in plans {
        let (row, moved) = table.commit_spill(plan).expect("committed");
        assert!(row.to_send().is_some(), "the row names the store");
        committed += moved.len();
    }
    jobs.note_committed(blocks, committed, 0);
    assert_eq!(
        (jobs.started, jobs.committed, jobs.cancelled, jobs.filled),
        (1, 3, 0, 0)
    );
    assert_eq!(
        (table.free_blocks(), table.store_held(), jobs.card_reach()),
        (free + 3, 3, 0)
    );

    // 2. the store blocks fill back and the fence fails on a queue retired certainly: cancelled
    let fill = table.plan_fill(0, 3).expect("seat 0's fill");
    assert_eq!(fill.moves().len(), 3);
    let (id, moves) = enqueue(
        &mut jobs,
        &mut card,
        &queue,
        (Vec::new(), vec![fill], SpillCause::Fill),
    );
    assert_eq!(
        moves,
        [(16, 0), (17, 1), (18, 2)],
        "a fill reads the store, writes the card"
    );
    assert_eq!((jobs.card_reach(), table.free_blocks()), (3, free));
    card.advance_at(&mut queue, BatchAt::Elsewhere)
        .expect("fed");
    queue.failing = true;
    assert!(matches!(
        card.advance_at(&mut queue, BatchAt::Elsewhere),
        Err(JobError::Failed(_))
    ));
    let uncertain = queue.lose() == Failure::DeviceLost;
    card.fail_all();
    assert_eq!(
        card.retire(JobKey::Engine(id)).map(|done| done.state),
        Some(JobState::Failed)
    );
    let job = jobs.remove(0).expect("the failed job");
    jobs.end_failed(job, &mut table, uncertain);
    assert_eq!(
        (jobs.lost_reach(), jobs.card_reach(), jobs.cancelled),
        (0, 0, 3)
    );
    assert_eq!(
        (table.free_blocks(), table.store_held()),
        (free + 3, 3),
        "the fill's card blocks free again, the slots still the row's"
    );

    // 3. seat 1's blocks spill and the queue is lost without a certain retirement: abandoned
    queue.failing = false;
    queue.lost = Failure::DeviceLost;
    let store_free = whole(&mut table).store_free();
    let plans = table
        .plan_spill_in_order(&[(1, 3)], 3)
        .expect("seat 1's plan");
    let (id, moves) = enqueue(
        &mut jobs,
        &mut card,
        &queue,
        (plans, Vec::new(), SpillCause::Ahead),
    );
    assert_eq!(moves.iter().map(|(card, _)| *card).max(), Some(6));
    card.advance_at(&mut queue, BatchAt::Elsewhere)
        .expect("fed");
    queue.failing = true;
    assert!(card.advance_at(&mut queue, BatchAt::Elsewhere).is_err());
    let uncertain = queue.lose() == Failure::DeviceLost;
    assert!(uncertain);
    card.fail_all();
    assert_eq!(
        card.retire(JobKey::Engine(id)).map(|done| done.state),
        Some(JobState::Failed)
    );
    let job = jobs.remove(0).expect("the lost job");
    assert_eq!(job.card_reach(), 7);
    jobs.end_failed(job, &mut table, uncertain);
    assert!(jobs.is_empty());
    assert_eq!(
        (jobs.lost_reach(), jobs.card_reach(), jobs.cancelled),
        (7, 7, 6),
        "the lost copies' reach stays a floor with no job in flight"
    );
    assert_eq!(
        whole(&mut table).store_free(),
        store_free - 3,
        "an abandoned plan's slots are never handed out again"
    );
    assert_eq!(
        (
            table.held(1).expect("seat 1"),
            table.held_by_spills(),
            table.free_blocks()
        ),
        (4, 0, free + 3),
        "the rows' blocks are the rows' as they were"
    );
    // a later job ends below the floor: the floor stays
    let fill = table.plan_fill(0, 1).expect("seat 0's fill");
    let (_, _) = enqueue(
        &mut jobs,
        &mut card,
        &queue,
        (Vec::new(), vec![fill], SpillCause::Fill),
    );
    let job = jobs.remove(0).expect("the job");
    jobs.end_failed(job, &mut table, false);
    assert_eq!(
        (jobs.lost_reach(), jobs.card_reach(), jobs.next_id()),
        (7, 7, 4)
    );
}

/// **The fill's hold beside another workspace turns once a change**: what the `fill_held` line is
/// printed on.
#[test]
fn spill_jobs_the_fill_hold_turns_once_a_change() {
    let mut jobs = SpillJobs::default();
    assert!(!jobs.fill_held_turns(false), "alone at the cut: no line");
    assert!(jobs.fill_held_turns(true));
    assert!(!jobs.fill_held_turns(true));
    assert!(jobs.fill_held_turns(false));
}
