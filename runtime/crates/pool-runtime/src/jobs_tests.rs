// =============================================================================
// File: jobs_tests.rs
// Description: Host tests of a card's job table (slice 3a-0): AMD's scripted copy-engine tests moved with their scripts, the feeding order pinned (engine jobs first, then host jobs oldest first, a full queue stopping every job going the way it refused), and a card that holds one batch in flight over every model's table with a byte cap a batch.
// Example: cargo test -p tenta-pool-runtime jobs
// =============================================================================

use crate::transfer::CopyDirection;
use crate::*;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

/// AMD's `COPIES_A_SUBMISSION`, the scripts' batch cap.
const COPIES: usize = 1_024;

/// **A copy queue of the host tests**: a ring of `room` submissions, each completing when the test
/// says so (AMD's scripted `CopyEngine`, moved with its script).
#[derive(Default)]
struct Scripted {
    room: usize,
    /// Copies of each submission, in order.
    submitted: Vec<usize>,
    /// The first copy's source of each submission (which job it was).
    sources: Vec<u64>,
    completed: usize,
    refuse: bool,
    /// **Room counted in copies** (the ring's bytes), past the submission count: a submission is
    /// `Full` when it would carry the copies in flight past this.
    copy_room: Option<usize>,
    /// The table's cap the queue states ([`CopyQueue::batches_in_flight`]); the scripted device
    /// itself never enforces it (a lax counter), so only the table holds it.
    batches: Option<usize>,
}

impl Scripted {
    fn copies_in_flight(&self) -> usize {
        self.submitted.iter().skip(self.completed).sum()
    }
}

impl DeviceErrors for Scripted {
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

impl Resolve for Scripted {
    fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
        Vec::new()
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        address_of(place)
    }
}

/// **A place the scripted queues resolve to `address`**: byte `address` of the one flat arena's
/// block zero.
const fn at(address: u64) -> Loc {
    Loc::Block {
        arena: ArenaId(0),
        block: 0,
        offset: address,
    }
}

/// Where the scripted queues put `place` ([`at`]'s inverse).
const fn address_of(place: Loc) -> Option<DeviceAddr> {
    match place {
        Loc::Block {
            arena: ArenaId(0),
            block: 0,
            offset,
        } => Some(DeviceAddr(offset)),
        _ => None,
    }
}

fn source(copies: &[CopyOp]) -> u64 {
    match copies.first().map(|copy| address_of(copy.src)) {
        Some(Some(at)) => at.0,
        _ => 0,
    }
}

impl CopyQueue for Scripted {
    fn copy_bytes_most(&self) -> u64 {
        1 << 30
    }

    fn copies_a_submission(&self) -> usize {
        COPIES
    }

    fn batches_in_flight(&self) -> Option<usize> {
        self.batches
    }

    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    fn batches_held_on_card(&self) -> usize {
        self.submitted.len() - self.completed
    }

    fn after_compute(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
        if self.refuse {
            return Err("the engine refused".to_owned());
        }
        if self.submitted.len() - self.completed >= self.room
            || self
                .copy_room
                .is_some_and(|room| self.copies_in_flight() + copies.len() > room)
        {
            return Ok(Submitted::Full);
        }
        self.submitted.push(copies.len());
        self.sources.push(source(copies));
        Ok(Submitted::At(Fence(self.submitted.len() as u64 - 1)))
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        if (fence.0 as usize) < self.completed {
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
        Failure::MoveFailed
    }

    fn settle_staging(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// `count` copies of 4,096 bytes from `from` (AMD's script: `copy_linear(0x1000 + i * 4096,
/// 0x9000_0000, 4096)`).
fn copies_from(from: u64, count: usize) -> Vec<CopyOp> {
    (0..count)
        .map(|index| CopyOp {
            dst: at(0x1000 + index as u64 * 4096),
            src: at(from),
            bytes: 4096,
        })
        .collect()
}

fn copies(count: usize) -> Vec<CopyOp> {
    copies_from(0x9000_0000, count)
}

fn range(start: u64, end: u64) -> Vec<(DeviceAddr, DeviceAddr)> {
    vec![(DeviceAddr(start), DeviceAddr(end))]
}

/// **A copy the pool manager submits is ordered before a block move like any job**: it is one
/// submission kept under its fence, a drain over a range it touches waits it and a drain over another
/// range does not, a queue with no room keeps nothing, and a submission seen complete is forgotten at
/// the next one.
///
/// **Mutation.** Submit without keeping the job, keep it without its touches, or never forget a
/// completed one: this fails.
#[test]
fn a_pool_submission_is_ordered_before_a_block_move_like_a_job() {
    let mut engine = Scripted {
        room: 2,
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    let first = jobs
        .submit_tracked(
            &mut engine,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(3),
            range(0x1000, 0x4000),
        )
        .unwrap();
    assert_eq!(first, Submitted::At(Fence(0)));
    assert_eq!(engine.submitted, [3], "one submission of every copy");
    assert_eq!(jobs.pending(), 1);
    // a move of other blocks keeps it running
    jobs.drain(&mut engine, Some(&range(0x8000, 0x9000)))
        .unwrap();
    assert_eq!(
        engine.completed, 0,
        "nothing waited for a range it does not touch"
    );
    // a move of a block it reads waits for it
    jobs.drain(&mut engine, Some(&range(0x2000, 0x3000)))
        .unwrap();
    assert_eq!(
        engine.completed, 1,
        "the move waited the copy that names its block"
    );
    assert_eq!(jobs.pending(), 0);
    // a full queue keeps nothing, and the completed submission is forgotten
    let mut full = Scripted::default();
    assert_eq!(
        jobs.submit_tracked(
            &mut full,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(1),
            range(0, 4096)
        )
        .unwrap(),
        Submitted::Full
    );
    assert!(
        jobs.is_empty(),
        "the completed one forgotten, the refused one never kept"
    );
    let past = jobs
        .submit_tracked(
            &mut engine,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(COPIES + 1),
            Vec::new(),
        )
        .unwrap_err();
    assert!(
        matches!(past, JobError::PastSubmission { copies, most, .. } if copies == COPIES + 1 && most == COPIES)
    );
    assert_eq!(
        past.to_string(),
        "1025 copies in one submission (at most 1024)",
        "AMD's text"
    );
}

/// **A job moves on without waiting**: an advance submits what the queue has room for and no more,
/// counts only submissions seen complete, and the job is done once every copy is submitted and
/// complete; a second job feeds behind the first; a key in flight is refused again; a pending job
/// cannot be retired, a done one is retired once.
///
/// **Mutation.** Count a submission's bytes when it is submitted, or answer `Done` once every copy
/// is submitted: this fails.
#[test]
fn a_job_moves_on_without_waiting_and_is_done_only_when_its_copies_complete() {
    let mut engine = Scripted {
        room: 2,
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(
        7,
        Some(CopyDirection::Out),
        copies(COPIES * 3 + 5),
        range(0, 4096),
    )
    .unwrap();
    jobs.add::<String>(9, Some(CopyDirection::Out), copies(3), range(8192, 12288))
        .unwrap();
    let again = jobs
        .add::<String>(7, Some(CopyDirection::Out), copies(1), Vec::new())
        .unwrap_err();
    assert!(matches!(again, JobError::InFlight(JobKey::Host(7))));
    assert_eq!(
        again.to_string(),
        "transfer ticket Host(7) is already in flight on this card",
        "AMD's text"
    );
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        engine.submitted,
        vec![COPIES; 2],
        "the queue's room, no more"
    );
    let progress = jobs.get(7).unwrap().progress();
    assert_eq!(progress.state, JobState::Pending);
    assert_eq!(progress.bytes_moved, 0, "nothing complete, nothing moved");
    assert_eq!(jobs.retire(7).unwrap().state, JobState::Pending);
    assert!(jobs.get(7).is_some(), "a pending job is kept");
    engine.completed = 1;
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        jobs.get(7).unwrap().progress().bytes_moved,
        (COPIES * 4096) as u64
    );
    while jobs.pending() > 0 {
        engine.completed = engine.submitted.len();
        jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    }
    assert_eq!(engine.submitted.iter().sum::<usize>(), COPIES * 3 + 8);
    for (ticket, count) in [(7, COPIES * 3 + 5), (9, 3)] {
        let progress = jobs.get(ticket).unwrap().progress();
        assert_eq!(progress.state, JobState::Done);
        assert_eq!(progress.bytes_moved, (count * 4096) as u64);
        assert_eq!(jobs.retire(ticket).unwrap().state, JobState::Done);
        assert!(jobs.retire(ticket).is_none(), "retired once");
    }
}

/// **A cancelled job stops feeding and ends only once what it submitted drains**; a refusing queue
/// fails the advance (the caller gives the queue up and every job fails); a drain runs a job to its
/// end.
///
/// **Mutation.** Answer `Cancelled` while a submission is in flight, or keep feeding a cancelled
/// job: this fails.
#[test]
fn a_cancelled_job_drains_what_it_submitted_and_feeds_no_more() {
    let mut engine = Scripted {
        room: 1,
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(
        1,
        Some(CopyDirection::Out),
        copies(COPIES * 4),
        range(0, 4096),
    )
    .unwrap();
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert!(jobs.cancel(1));
    assert!(!jobs.cancel(2), "no such job");
    assert_eq!(
        jobs.get(1).unwrap().state(),
        JobState::Pending,
        "one submission in flight"
    );
    engine.completed = 1;
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(engine.submitted.len(), 1, "a cancelled job feeds no more");
    assert_eq!(jobs.get(1).unwrap().state(), JobState::Cancelled);
    assert_eq!(jobs.retire(1).unwrap().state, JobState::Cancelled);

    jobs.add::<String>(
        2,
        Some(CopyDirection::Out),
        copies(COPIES * 3),
        range(0, 4096),
    )
    .unwrap();
    jobs.add::<String>(
        4,
        Some(CopyDirection::Out),
        copies(COPIES * 3),
        range(1 << 20, 2 << 20),
    )
    .unwrap();
    // a drain over blocks job 4 touches runs job 4 to its end and leaves job 2 running
    jobs.drain(
        &mut engine,
        Some(&range((1 << 20) + 4096, (1 << 20) + 8192)),
    )
    .unwrap();
    assert_eq!(
        jobs.get(4).unwrap().state(),
        JobState::Done,
        "the touching job ran out"
    );
    assert_eq!(
        jobs.get(2).unwrap().state(),
        JobState::Pending,
        "a job touching none of the moved blocks keeps running"
    );
    jobs.drain(&mut engine, None).unwrap();
    assert_eq!(
        jobs.get(2).unwrap().state(),
        JobState::Done,
        "a drain runs it to its end"
    );

    jobs.add::<String>(3, Some(CopyDirection::Out), copies(5), Vec::new())
        .unwrap();
    engine.refuse = true;
    assert!(jobs.advance_at(&mut engine, BatchAt::Elsewhere).is_err());
    jobs.fail_all();
    assert_eq!(jobs.get(3).unwrap().state(), JobState::Failed);
    assert_eq!(jobs.retire(3).unwrap().state, JobState::Failed);
}

/// **`order_before` answers where `drain` would wait, and never waits**: a touching job still to
/// feed behind a full queue is `Unfed` at the oldest batch in flight, a touching job wholly fed is
/// `Behind` its oldest batch, and nothing touching is `Clear`.
///
/// **Mutation.** Answer `Behind` while a touching job still feeds, or wait inside: this fails.
#[test]
fn order_before_defers_where_drain_waits() {
    let mut engine = Scripted {
        room: 1,
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(
        1,
        Some(CopyDirection::Out),
        copies(COPIES * 2),
        range(0, 4096),
    )
    .unwrap();
    let touched = range(0, 8);
    assert_eq!(
        jobs.order_before(&mut engine, Some(&touched)).unwrap(),
        Ordered::Unfed(Some(Fence(0)))
    );
    assert_eq!(engine.completed, 0, "nothing waited");
    engine.completed = 1;
    assert_eq!(
        jobs.order_before(&mut engine, Some(&touched)).unwrap(),
        Ordered::Behind(Fence(1))
    );
    assert_eq!(
        jobs.order_before(&mut engine, Some(&range(1 << 30, 1 << 31)))
            .unwrap(),
        Ordered::Clear,
        "another range is clear"
    );
    engine.completed = 2;
    assert_eq!(
        jobs.order_before(&mut engine, Some(&touched)).unwrap(),
        Ordered::Clear
    );
}

/// **The feeding order is pinned**: the engine's jobs first (a step's room waits on them), then the
/// host's oldest first, in batches of the queue's copies a submission, and a full queue stops every job going that way;
/// a pool submission rides beside them. The recorded `try_submit` sequence is AMD's table's.
///
/// **Mutation.** Feed host jobs before engine jobs, or cut a batch at another count: this fails.
/// (Room here is counted in submissions, so feeding on past a full queue is caught by
/// [`a_full_queue_stops_every_job_not_only_the_one_it_refused`], whose room is in copies.)
#[test]
fn the_feeding_order_is_engine_jobs_first_then_host_jobs_oldest_first() {
    let (host_one, engine_two, host_three, engine_four, pool) =
        (0x100_u64, 0x200_u64, 0x300_u64, 0x400_u64, 0x500_u64);
    let mut engine = Scripted {
        room: 3,
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(
        1,
        Some(CopyDirection::Out),
        copies_from(host_one, 2_500),
        Vec::new(),
    )
    .unwrap();
    jobs.add::<String>(
        JobKey::Engine(2),
        Some(CopyDirection::Out),
        copies_from(engine_two, 1_500),
        Vec::new(),
    )
    .unwrap();
    jobs.add::<String>(
        3,
        Some(CopyDirection::Out),
        copies_from(host_three, 10),
        Vec::new(),
    )
    .unwrap();
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        engine
            .submitted
            .iter()
            .zip(&engine.sources)
            .map(|(c, s)| (*s, *c))
            .collect::<Vec<_>>(),
        [(engine_two, 1_024), (engine_two, 476), (host_one, 1_024)],
        "the engine's job first, then the oldest host job until the queue is full"
    );
    // a later engine job still goes first; the pool's submission rides when it is made
    engine.completed = engine.submitted.len();
    jobs.add::<String>(
        JobKey::Engine(4),
        Some(CopyDirection::Out),
        copies_from(engine_four, 2),
        Vec::new(),
    )
    .unwrap();
    assert!(matches!(
        jobs.submit_tracked(
            &mut engine,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies_from(pool, 1),
            Vec::new()
        ),
        Ok(Submitted::At(_))
    ));
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    engine.completed = engine.submitted.len();
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    while jobs.pending() > 0 {
        engine.completed = engine.submitted.len();
        jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    }
    assert_eq!(
        engine
            .submitted
            .iter()
            .zip(&engine.sources)
            .map(|(c, s)| (*s, *c))
            .collect::<Vec<_>>(),
        [
            (engine_two, 1_024),
            (engine_two, 476),
            (host_one, 1_024),
            (pool, 1),
            (engine_four, 2),
            (host_one, 1_024),
            (host_one, 452),
            (host_three, 10),
        ]
    );
}

/// **A full queue stops every job going the refused way, not only the one it refused** (AMD's
/// `break 'feed`; the other way is [`a_full_way_holds_back_no_job_going_the_other_way`]): with room
/// counted in copies, a large job's next batch is refused and a small later job, which would fit
/// beside what is in flight, is not submitted in that advance.
///
/// **Mutation.** Break out of the refused job's loop alone (an inner `break`): the small job is
/// submitted and this fails.
#[test]
fn a_full_queue_stops_every_job_not_only_the_one_it_refused() {
    let mut engine = Scripted {
        room: usize::MAX,
        copy_room: Some(COPIES + 100),
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(
        1,
        Some(CopyDirection::Out),
        copies_from(0x100, 2 * COPIES),
        Vec::new(),
    )
    .unwrap();
    jobs.add::<String>(
        2,
        Some(CopyDirection::Out),
        copies_from(0x200, 10),
        Vec::new(),
    )
    .unwrap();
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        engine.sources,
        [0x100],
        "the small job waits behind the full queue"
    );
    engine.completed = engine.submitted.len();
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        engine.sources,
        [0x100, 0x100, 0x200],
        "the large job's next batch first, then the small job"
    );
}

/// **A way answered full holds back no job going the other way, and the table's own bound still
/// holds back both** (a device with a window of batches a way: NVIDIA's `CopyWindow`). One batch a
/// way: the demote's second batch is refused, the later demote behind it is not asked, the import
/// is fed in the same advance and refused its own second batch, and a job of copies both ways is
/// asked nothing while either way is full. Under `batches_in_flight = Some(1)` the same table feeds
/// one batch and asks nothing more, whatever its way.
///
/// **Mutations (four, run).** One flag for both of the card's ways (`ended` answering `to_card ||
/// to_host` for every card job): the import is not fed beside the full demote. A job of copies both
/// ways reading one way's flag alone (either one): it is asked while the other way is full.
/// `end_card` ending one way: the import is fed past the table's bound.
#[test]
fn a_full_way_holds_back_no_job_going_the_other_way() {
    /// Where a batch goes by its first source: toward the host below `0x8000`, toward the card
    /// below `0xC000`, both ways from there.
    const fn ways_of(source: u64) -> [bool; 2] {
        [source < 0x8000 || source >= 0xC000, source >= 0x8000]
    }
    /// A card that holds one batch in flight a way.
    #[derive(Default)]
    struct Windowed {
        batches: Option<usize>,
        sources: Vec<u64>,
        completed: usize,
        asked: usize,
    }
    impl DeviceErrors for Windowed {
        type Error = String;
        fn pool_refusal(refusal: PoolRefusal) -> String {
            refusal.to_string()
        }
        fn is_ordinary_busy(_error: &String) -> bool {
            false
        }
        fn torn(error: String) -> String {
            error
        }
    }
    impl Resolve for Windowed {
        fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
            Vec::new()
        }
        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            address_of(place)
        }
    }
    impl CopyQueue for Windowed {
        fn copy_bytes_most(&self) -> u64 {
            1 << 30
        }
        fn copies_a_submission(&self) -> usize {
            COPIES
        }
        fn batches_in_flight(&self) -> Option<usize> {
            self.batches
        }
        fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
            None
        }
        fn batches_held_on_card(&self) -> usize {
            self.sources.len() - self.completed
        }
        fn after_compute(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
            self.asked += 1;
            let wanted = ways_of(source(copies));
            let held = self.sources.get(self.completed..).unwrap_or_default();
            if held.iter().any(|&batch| {
                let holds = ways_of(batch);
                (wanted[0] && holds[0]) || (wanted[1] && holds[1])
            }) {
                return Ok(Submitted::Full);
            }
            self.sources.push(source(copies));
            Ok(Submitted::At(Fence(self.sources.len() as u64 - 1)))
        }
        fn poll(&mut self, fence: Fence) -> FenceState {
            if (fence.0 as usize) < self.completed {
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
            Failure::MoveFailed
        }
        fn settle_staging(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
    const DEMOTE: u64 = 0x100;
    const LATER_DEMOTE: u64 = 0x200;
    const IMPORT: u64 = 0x8100;
    const BOTH: u64 = 0xC100;
    let table = || {
        let mut jobs = Jobs::default();
        for (key, way, from, count) in [
            (1, Some(CopyDirection::Out), DEMOTE, 2 * COPIES),
            (2, Some(CopyDirection::Out), LATER_DEMOTE, 10),
            (3, Some(CopyDirection::In), IMPORT, 2 * COPIES),
            (4, None, BOTH, 10),
        ] {
            jobs.add::<String>(key, way, copies_from(from, count), Vec::new())
                .unwrap();
        }
        jobs
    };
    let (mut card, mut jobs) = (Windowed::default(), table());
    jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        card.sources,
        [DEMOTE, IMPORT],
        "the import is fed beside the demote's full way"
    );
    assert_eq!(
        card.asked, 4,
        "each way asked until it answered full: the later demote and the job both ways not at all"
    );
    card.completed = card.sources.len();
    jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        card.sources,
        [DEMOTE, IMPORT, DEMOTE, IMPORT],
        "the oldest job of each way first"
    );
    card.completed = card.sources.len();
    jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        card.sources.get(4..),
        Some(&[LATER_DEMOTE][..]),
        "the later demote; the job both ways waits behind its batch"
    );
    card.completed = card.sources.len();
    jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
    assert_eq!(card.sources.get(5..), Some(&[BOTH][..]));
    card.completed = card.sources.len();
    jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
    assert_eq!(jobs.pending(), 0);
    // a job of copies both ways is ended by either way alone
    for (way, from) in [(CopyDirection::Out, DEMOTE), (CopyDirection::In, IMPORT)] {
        let (mut card, mut jobs) = (Windowed::default(), Jobs::default());
        jobs.add::<String>(1, Some(way), copies_from(from, 2 * COPIES), Vec::new())
            .unwrap();
        jobs.add::<String>(2, None, copies_from(BOTH, 10), Vec::new())
            .unwrap();
        jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
        assert_eq!(
            (card.sources.as_slice(), card.asked),
            (&[from][..], 2),
            "{way:?} full: the job both ways is not asked"
        );
    }
    // the table's own bound is the card's, over both ways
    let (mut card, mut jobs) = (
        Windowed {
            batches: Some(1),
            ..Windowed::default()
        },
        table(),
    );
    jobs.advance_at(&mut card, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        (card.sources.as_slice(), card.asked),
        (&[DEMOTE][..], 1),
        "one batch in the table, and no way asked past it"
    );
}

/// **The table holds its own cap even where the device's counter is laxer**: a queue stating
/// `batches_in_flight = Some(1)` that never answers `Full` gets one batch from the table, and
/// no `try_submit` at all (a pool submission answered `Full` by the table) while that batch is in
/// flight; once it completes, the next batch goes.
///
/// **Mutation.** Ignore `batches_in_flight` in the table (feed or submit_tracked): this fails.
#[test]
fn the_table_holds_its_cap_where_the_device_counts_laxer() {
    let mut engine = Scripted {
        room: usize::MAX,
        batches: Some(1),
        ..Scripted::default()
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(1, Some(CopyDirection::Out), copies(3 * COPIES), Vec::new())
        .unwrap();
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        engine.submitted,
        [COPIES],
        "one batch, though the device would take more"
    );
    assert_eq!(
        jobs.submit_tracked(
            &mut engine,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(1),
            Vec::new()
        ),
        Ok(Submitted::Full)
    );
    assert_eq!(
        engine.submitted.len(),
        1,
        "no try_submit while the table is at its cap"
    );
    engine.completed = 1;
    // a pool submission reads the completion first, so the cap no longer holds it
    assert!(matches!(
        jobs.submit_tracked(
            &mut engine,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(1),
            Vec::new()
        ),
        Ok(Submitted::At(_))
    ));
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        engine.submitted,
        [COPIES, 1],
        "the pool's batch holds the one slot"
    );
    engine.completed = 2;
    jobs.advance_at(&mut engine, BatchAt::Elsewhere).unwrap();
    assert_eq!(engine.submitted, [COPIES, 1, COPIES]);
}

/// **A batch completed at its submission counts at once** and leaves nothing in flight.
#[test]
fn a_batch_done_at_its_submission_counts_at_once() {
    struct Memcpy(Scripted);
    impl DeviceErrors for Memcpy {
        type Error = String;
        fn pool_refusal(refusal: PoolRefusal) -> String {
            refusal.to_string()
        }
        fn is_ordinary_busy(_error: &String) -> bool {
            false
        }

        fn torn(error: String) -> String {
            format!("torn: {error}")
        }
    }
    impl Resolve for Memcpy {
        fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
            self.0.pieces(arena, first, count)
        }
        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            self.0.resolve(place)
        }
    }
    impl CopyQueue for Memcpy {
        fn copy_bytes_most(&self) -> u64 {
            self.0.copy_bytes_most()
        }
        fn copies_a_submission(&self) -> usize {
            self.0.copies_a_submission()
        }
        fn batches_in_flight(&self) -> Option<usize> {
            None
        }
        fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
            None
        }
        fn batches_held_on_card(&self) -> usize {
            0
        }
        fn after_compute(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
            self.0.submitted.push(copies.len());
            Ok(Submitted::Done)
        }
        fn poll(&mut self, _fence: Fence) -> FenceState {
            FenceState::Done
        }
        fn wait(&mut self, _fence: Fence, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
        fn stall_is_loss(&self) -> Duration {
            Duration::from_secs(60)
        }
        fn lose(&mut self) -> Failure {
            Failure::MoveFailed
        }
        fn settle_staging(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
    let mut queue = Memcpy(Scripted::default());
    let mut jobs = Jobs::default();
    jobs.add::<String>(1, Some(CopyDirection::Out), copies(COPIES + 1), Vec::new())
        .unwrap();
    jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
    assert_eq!(queue.0.submitted, [COPIES, 1]);
    assert_eq!(
        jobs.get(1).unwrap().progress(),
        JobProgress {
            state: JobState::Done,
            bytes_moved: ((COPIES + 1) * 4096) as u64
        }
    );
    assert_eq!(
        jobs.submit_tracked(
            &mut queue,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(1),
            Vec::new()
        ),
        Ok(Submitted::Done)
    );
    assert!(
        jobs.get(JobKey::Pool(0)).is_none(),
        "a done submission is not kept"
    );
}

/// **A card of one batch in flight and a byte cap** (NVIDIA's shape, 3.1): two models' tables
/// submit through queues that share the card's one counter; the card never holds two batches, a
/// table submits nothing while its own batch is in flight, a pool submission at the cap answers
/// `Full` and keeps nothing, and every batch is within the cap (cut by bytes before the copy count).
///
/// **Mutation.** Ignore `batches_in_flight` in the device or the table, or cut batches by copies
/// alone: this fails.
#[test]
fn one_batch_in_flight_a_card_over_every_model_and_job_each_within_the_byte_cap() {
    const CAP: u64 = 5 * 4096;
    #[derive(Default)]
    struct Card {
        /// `(model, copies, bytes)` of each batch, in order.
        batches: Vec<(usize, usize, u64)>,
        completed: usize,
        most_in_flight: usize,
    }
    struct Capped {
        model: usize,
        card: Rc<RefCell<Card>>,
        /// This queue's batches: indices into the card's list (monotonic, so fences are too).
        mine: Vec<usize>,
    }
    impl DeviceErrors for Capped {
        type Error = String;
        fn pool_refusal(refusal: PoolRefusal) -> String {
            refusal.to_string()
        }
        fn is_ordinary_busy(_error: &String) -> bool {
            false
        }

        fn torn(error: String) -> String {
            format!("torn: {error}")
        }
    }
    impl Resolve for Capped {
        fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
            Vec::new()
        }
        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            address_of(place)
        }
    }
    impl CopyQueue for Capped {
        fn copy_bytes_most(&self) -> u64 {
            CAP
        }
        fn copies_a_submission(&self) -> usize {
            COPIES
        }
        fn batches_in_flight(&self) -> Option<usize> {
            Some(1)
        }
        fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
            Some(CAP)
        }
        fn batches_held_on_card(&self) -> usize {
            let card = self.card.borrow();
            card.batches.len() - card.completed
        }
        fn after_compute(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
            let mut card = self.card.borrow_mut();
            let in_flight = card.batches.len() - card.completed;
            if in_flight >= 1 {
                return Ok(Submitted::Full);
            }
            let bytes = copies.iter().map(|copy| copy.bytes).sum();
            card.batches.push((self.model, copies.len(), bytes));
            card.most_in_flight = card.most_in_flight.max(in_flight + 1);
            let at = card.batches.len() - 1;
            self.mine.push(at);
            Ok(Submitted::At(Fence(at as u64)))
        }
        fn poll(&mut self, fence: Fence) -> FenceState {
            if (fence.0 as usize) < self.card.borrow().completed {
                FenceState::Done
            } else {
                FenceState::Pending
            }
        }
        fn wait(&mut self, fence: Fence, _timeout: Duration) -> Result<(), String> {
            let mut card = self.card.borrow_mut();
            card.completed = card.completed.max(fence.0 as usize + 1);
            Ok(())
        }
        fn stall_is_loss(&self) -> Duration {
            Duration::from_secs(60)
        }
        fn lose(&mut self) -> Failure {
            Failure::DeviceLost
        }
        fn settle_staging(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
    let card = Rc::new(RefCell::new(Card::default()));
    let mut queues = [0, 1].map(|model| Capped {
        model,
        card: Rc::clone(&card),
        mine: Vec::new(),
    });
    let mut tables = [Jobs::default(), Jobs::default()];
    // copies of 4 KiB and 8 KiB, so a batch is cut by bytes long before 1,024 copies
    let mixed = |from: u64, count: usize| -> Vec<CopyOp> {
        (0..count)
            .map(|index| CopyOp {
                dst: at(0x1000 + index as u64 * 8192),
                src: at(from),
                bytes: if index % 3 == 0 { 8192 } else { 4096 },
            })
            .collect()
    };
    tables[0]
        .add::<String>(1, Some(CopyDirection::Out), mixed(0x100, 40), Vec::new())
        .unwrap();
    tables[0]
        .add::<String>(
            JobKey::Engine(2),
            Some(CopyDirection::Out),
            mixed(0x200, 9),
            Vec::new(),
        )
        .unwrap();
    tables[1]
        .add::<String>(5, Some(CopyDirection::Out), mixed(0x300, 17), Vec::new())
        .unwrap();
    let mut refused_at_the_cap = false;
    for _ in 0..1_000 {
        for (table, queue) in tables.iter_mut().zip(queues.iter_mut()) {
            table.advance_at(queue, BatchAt::Elsewhere).unwrap();
        }
        let in_flight = {
            let card = card.borrow();
            card.batches.len() - card.completed
        };
        assert!(in_flight <= 1, "the card holds one batch at most");
        if in_flight == 1 && !refused_at_the_cap {
            // a pool submission of the other model at the cap: full, nothing kept
            let other = usize::from(card.borrow().batches.last().map(|b| b.0) == Some(0));
            let before = tables[other].len();
            assert_eq!(
                tables[other].submit_tracked(
                    &mut queues[other],
                    Some(CopyDirection::Out),
                    BatchAt::Elsewhere,
                    mixed(0x400, 2),
                    Vec::new()
                ),
                Ok(Submitted::Full)
            );
            assert_eq!(tables[other].len(), before, "nothing kept");
            refused_at_the_cap = true;
        }
        if tables.iter().all(|table| table.pending() == 0) {
            break;
        }
        let mut card = card.borrow_mut();
        card.completed = card.batches.len();
    }
    assert!(refused_at_the_cap);
    assert!(tables.iter().all(|table| table.pending() == 0));
    let card = card.borrow();
    assert_eq!(card.most_in_flight, 1);
    assert!(
        card.batches.iter().all(|batch| batch.2 <= CAP),
        "every batch within the cap"
    );
    assert!(
        card.batches
            .iter()
            .any(|batch| batch.1 == 3 && batch.2 == 4 * 4096),
        "a batch is cut where the next copy (8 KiB) would pass the cap"
    );
    assert_eq!(
        card.batches.iter().map(|batch| batch.1).sum::<usize>(),
        40 + 9 + 17,
        "every copy fed once"
    );
    // both models fed
    assert!(card.batches.iter().any(|batch| batch.0 == 1));
    assert!(
        tables[0]
            .submit_tracked(
                &mut queues[0],
                Some(CopyDirection::Out),
                BatchAt::Elsewhere,
                mixed(0x500, 6),
                Vec::new()
            )
            .is_err(),
        "a pool submission past the byte cap is refused"
    );
}

/// **A card of `slots` batches over every model's queue, each batch completing when the test says**,
/// a byte cap by direction and point, and a stall of a millisecond: the device the batch-cap and the
/// stall-rule tests share.
mod card {
    use super::*;

    #[derive(Default)]
    pub(super) struct Card {
        /// `(model, bytes)` of each batch, in order.
        pub(super) batches: Vec<(usize, u64)>,
        pub(super) completed: usize,
        /// **A leaked slot**: every submission answers `Full` though the card holds no batch.
        pub(super) leaked: bool,
        /// A queue given up may still write what its copies named ([`Failure::DeviceLost`]).
        pub(super) retires_uncertainly: bool,
        /// Every `(toward, at)` the cap was asked for.
        pub(super) asked: Vec<(CopyDirection, BatchAt)>,
    }

    pub(super) struct Queue {
        pub(super) model: usize,
        pub(super) card: Rc<RefCell<Card>>,
        pub(super) slots: usize,
    }

    impl Queue {
        pub(super) fn on(card: &Rc<RefCell<Card>>, model: usize, slots: usize) -> Self {
            Self {
                model,
                card: Rc::clone(card),
                slots,
            }
        }
    }

    impl DeviceErrors for Queue {
        type Error = String;
        fn pool_refusal(refusal: PoolRefusal) -> String {
            refusal.to_string()
        }
        fn is_ordinary_busy(_error: &String) -> bool {
            false
        }
        fn torn(error: String) -> String {
            format!("torn: {error}")
        }
    }

    impl Resolve for Queue {
        fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
            Vec::new()
        }
        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            address_of(place)
        }
    }

    impl CopyQueue for Queue {
        fn copy_bytes_most(&self) -> u64 {
            1 << 30
        }
        fn copies_a_submission(&self) -> usize {
            COPIES
        }
        fn batches_in_flight(&self) -> Option<usize> {
            Some(self.slots)
        }
        /// Toward the host 8 copies of 4 KiB at the feed point and 2 elsewhere; toward the card 6
        /// and 3.
        fn max_batch_bytes(&self, toward: CopyDirection, at: BatchAt) -> Option<u64> {
            self.card.borrow_mut().asked.push((toward, at));
            let copies = match (toward, at) {
                (CopyDirection::Out, BatchAt::FeedPoint) => 8,
                (CopyDirection::Out, BatchAt::Elsewhere) => 2,
                (CopyDirection::In, BatchAt::FeedPoint) => 6,
                (CopyDirection::In, BatchAt::Elsewhere) => 3,
            };
            Some(copies * 4096)
        }
        fn batches_held_on_card(&self) -> usize {
            let card = self.card.borrow();
            card.batches.len() - card.completed
        }
        fn after_compute(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
            let mut card = self.card.borrow_mut();
            if card.leaked || card.batches.len() - card.completed >= self.slots {
                return Ok(Submitted::Full);
            }
            let bytes = copies.iter().map(|copy| copy.bytes).sum();
            card.batches.push((self.model, bytes));
            Ok(Submitted::At(Fence(card.batches.len() as u64 - 1)))
        }
        fn poll(&mut self, fence: Fence) -> FenceState {
            if (fence.0 as usize) < self.card.borrow().completed {
                FenceState::Done
            } else {
                FenceState::Pending
            }
        }
        fn wait(&mut self, fence: Fence, _timeout: Duration) -> Result<(), String> {
            let mut card = self.card.borrow_mut();
            card.completed = card.completed.max(fence.0 as usize + 1);
            Ok(())
        }
        fn stall_is_loss(&self) -> Duration {
            Duration::from_millis(1)
        }
        fn lose(&mut self) -> Failure {
            if self.card.borrow().retires_uncertainly {
                Failure::DeviceLost
            } else {
                Failure::MoveFailed
            }
        }
        fn settle_staging(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
}

/// Past the card queue's millisecond stall.
fn past_the_stall() {
    std::thread::sleep(Duration::from_millis(5));
}

/// **A batch is cut at the cap of its job's direction and of the point it is fed at** (the 3090's
/// one host copy queue a direction, the GB10's larger batch at the feed point): fed elsewhere a job
/// toward the host goes in batches of two copies and one toward the card of three; fed at the feed
/// point eight and six; a job of copies both ways takes the smaller of the two; `advance_at` asks
/// with the point its caller names and nothing else, and a pool submission is held to the cap of its
/// own direction and point.
///
/// **Mutation caught:** the cap asked without the job's direction (one direction's figure for
/// both), the point dropped (always elsewhere, or always the feed point), a both-ways job given the
/// larger cap, or a pool submission checked against another point's cap.
#[test]
fn a_batch_is_cut_at_the_cap_of_its_direction_and_its_feed_point() {
    let card = Rc::new(RefCell::new(card::Card::default()));
    let mut queue = card::Queue::on(&card, 0, 64);
    let batches = |card: &Rc<RefCell<card::Card>>| -> Vec<u64> {
        let mut card = card.borrow_mut();
        let sizes = card.batches.iter().map(|(_, bytes)| bytes / 4096).collect();
        card.batches.clear();
        card.completed = 0;
        card.asked.clear();
        sizes
    };
    let mut jobs = Jobs::default();
    jobs.add::<String>(1, Some(CopyDirection::Out), copies(5), Vec::new())
        .unwrap();
    jobs.add::<String>(2, Some(CopyDirection::In), copies(7), Vec::new())
        .unwrap();
    jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
    assert_eq!(
        card.borrow().asked,
        [
            (CopyDirection::Out, BatchAt::Elsewhere),
            (CopyDirection::In, BatchAt::Elsewhere)
        ],
        "asked once a job, with its direction and the caller's point"
    );
    assert_eq!(batches(&card), [2, 2, 1, 3, 3, 1]);
    let mut jobs = Jobs::default();
    jobs.add::<String>(1, Some(CopyDirection::Out), copies(17), Vec::new())
        .unwrap();
    jobs.add::<String>(2, Some(CopyDirection::In), copies(7), Vec::new())
        .unwrap();
    jobs.add::<String>(3, None, copies(13), Vec::new()).unwrap();
    jobs.advance_at(&mut queue, BatchAt::FeedPoint).unwrap();
    // the both-ways job: the smaller of eight and six
    assert_eq!(batches(&card), [8, 8, 1, 6, 1, 6, 6, 1]);
    assert_eq!(jobs.get(3).unwrap().way(), JobWay::Card(None));
    assert_eq!(
        jobs.get(2).unwrap().way(),
        JobWay::Card(Some(CopyDirection::In))
    );
    // a pool submission: within its own point's cap, or refused before anything is written
    assert!(matches!(
        jobs.submit_tracked(
            &mut queue,
            Some(CopyDirection::Out),
            BatchAt::FeedPoint,
            copies(8),
            Vec::new()
        ),
        Ok(Submitted::At(_))
    ));
    assert!(matches!(
        jobs.submit_tracked(
            &mut queue,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(3),
            Vec::new()
        ),
        Err(JobError::PastSubmission {
            cap: Some(8192),
            ..
        })
    ));
    assert_eq!(batches(&card), [8]);
}

/// A card's jobs and its queue behind one handle, lent a call at a time, saying where in its word
/// the device stands.
struct PointLender(RefCell<(crate::CardJobs, card::Queue)>, BatchAt);

impl crate::JobQueue for card::Queue {
    fn job_refused(error: JobError<String>) -> String {
        format!("{error:?}")
    }
    fn lost(detail: String) -> String {
        detail
    }
}

impl crate::LendJobs for PointLender {
    type Error = String;
    type Queue<'a> = card::Queue;

    fn with<R>(
        &self,
        call: impl for<'a> FnOnce(&mut crate::CardJobs, &mut Self::Queue<'a>) -> R,
    ) -> R {
        let mut held = self.0.borrow_mut();
        let (jobs, queue) = &mut *held;
        call(jobs, queue)
    }
    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }
    fn is_ordinary_busy(_error: &String) -> bool {
        false
    }
    fn torn(error: String) -> String {
        error
    }
    fn lost(detail: String) -> String {
        detail
    }
    fn fed_at(&self) -> BatchAt {
        self.1
    }
}

/// **The pool's jobs are fed at the point their lender says, at the enqueue and at every advance**
/// ([`crate::LendJobs::fed_at`], [`crate::CardJobs::advance`]): over a card that holds one batch, a
/// job of 17 copies toward the host puts on two copies at its enqueue and two more at the next
/// advance where the lender says nothing (elsewhere), eight and eight where it says the feed point,
/// and the queue is asked its cap with that point alone. The card's own advance takes the point
/// from its caller the same way.
///
/// **Mutation caught:** the lender's point unread at the enqueue or at the advance (the feed
/// point's job goes in batches of two: the GB10's fill at one 32 MiB batch a word), or the card's
/// advance feeding at a point of its own.
#[test]
fn the_pools_jobs_are_fed_at_the_point_their_lender_says() {
    use crate::spill_roads::SpillQueue;
    for (at, copies_a_batch) in [(BatchAt::Elsewhere, 2), (BatchAt::FeedPoint, 8)] {
        let card = Rc::new(RefCell::new(card::Card::default()));
        let mut lent = crate::JobsPerCall(PointLender(
            RefCell::new((crate::CardJobs::default(), card::Queue::on(&card, 0, 1))),
            at,
        ));
        lent.enqueue_engine_job(
            7,
            JobWay::Card(Some(CopyDirection::Out)),
            copies(17),
            Vec::new(),
        )
        .expect("enqueued");
        let sizes = |card: &Rc<RefCell<card::Card>>| -> Vec<u64> {
            let card = card.borrow();
            card.batches.iter().map(|(_, bytes)| bytes / 4096).collect()
        };
        assert_eq!(sizes(&card), [copies_a_batch], "{at:?}: at the enqueue");
        card.borrow_mut().completed = 1;
        lent.advance_jobs();
        assert_eq!(
            sizes(&card),
            [copies_a_batch, copies_a_batch],
            "{at:?}: at the advance"
        );
        assert!(
            card.borrow().asked.iter().all(|asked| asked.1 == at),
            "{at:?}: asked {:?}",
            card.borrow().asked
        );
        // the card's own advance: the point is its caller's
        card.borrow_mut().completed = 2;
        card.borrow_mut().asked.clear();
        let other = if at == BatchAt::FeedPoint {
            BatchAt::Elsewhere
        } else {
            BatchAt::FeedPoint
        };
        let mut held = lent.0.0.borrow_mut();
        let (jobs, queue) = &mut *held;
        jobs.advance(queue, other);
        assert_eq!(sizes(&card).len(), 3, "a third batch went on");
        let asked = card.borrow().asked.clone();
        assert!(
            !asked.is_empty() && asked.iter().all(|asked| asked.1 == other),
            "{asked:?}"
        );
    }
}

/// **No stall while another table holds the card's slot; a stall while this table holds a batch
/// that moves nothing** (the stall rule, Q3): model 1's table answered `Full` behind model 0's batch
/// waits past the stall again and again with no error, while model 0's own batch, never completing,
/// is its stall.
///
/// **Mutation caught:** the old rule (any pending table that moved nothing for the stall counts), or
/// no stall counted for a table's own batch.
#[test]
fn no_stall_behind_another_tables_slot_and_a_stall_on_a_batch_of_its_own() {
    let card = Rc::new(RefCell::new(card::Card::default()));
    let mut queues = [card::Queue::on(&card, 0, 1), card::Queue::on(&card, 1, 1)];
    let mut tables = [Jobs::default(), Jobs::default()];
    tables[0]
        .add::<String>(1, Some(CopyDirection::Out), copies(1), Vec::new())
        .unwrap();
    tables[1]
        .add::<String>(2, Some(CopyDirection::In), copies(1), Vec::new())
        .unwrap();
    tables[0]
        .advance_at(&mut queues[0], BatchAt::Elsewhere)
        .unwrap();
    for _ in 0..3 {
        past_the_stall();
        assert_eq!(
            tables[1].advance_at(&mut queues[1], BatchAt::Elsewhere),
            Ok(()),
            "waiting behind model 0's batch is no stall of model 1's"
        );
    }
    assert_eq!(tables[1].get(2).unwrap().state(), JobState::Pending);
    // model 0's batch never completes: its own stall
    assert!(matches!(
        tables[0].advance_at(&mut queues[0], BatchAt::Elsewhere),
        Err(JobError::Stalled(_))
    ));
    // once it does, model 1 is fed and finishes
    card.borrow_mut().completed = 1;
    tables[1]
        .advance_at(&mut queues[1], BatchAt::Elsewhere)
        .unwrap();
    card.borrow_mut().completed = 2;
    tables[1]
        .advance_at(&mut queues[1], BatchAt::Elsewhere)
        .unwrap();
    assert_eq!(tables[1].get(2).unwrap().state(), JobState::Done);
}

/// **A table answered `Full` while no queue of the card holds a batch is stalled once the stall has
/// passed** (the stall rule's guard: a leaked slot never makes a table wait forever), its clock
/// starting at the first advance that sees the card hold no batch, not when the table last moved or
/// last waited: a table that waited behind another's batch past the stall is not stalled the moment
/// that batch completes into a leak, however long after its last advance.
///
/// **Mutation caught:** the guard dropped (a leaked slot waits forever), or the clock left running
/// while the table waits behind another's batch (stalled at once when the slot leaks).
#[test]
fn a_leaked_slot_is_a_stall_counted_from_the_first_advance_that_sees_it() {
    let card = Rc::new(RefCell::new(card::Card::default()));
    let mut queues = [card::Queue::on(&card, 0, 1), card::Queue::on(&card, 1, 1)];
    let mut tables = [Jobs::default(), Jobs::default()];
    tables[0]
        .add::<String>(1, Some(CopyDirection::Out), copies(1), Vec::new())
        .unwrap();
    tables[1]
        .add::<String>(2, Some(CopyDirection::Out), copies(1), Vec::new())
        .unwrap();
    tables[0]
        .advance_at(&mut queues[0], BatchAt::Elsewhere)
        .unwrap();
    past_the_stall();
    tables[1]
        .advance_at(&mut queues[1], BatchAt::Elsewhere)
        .unwrap();
    past_the_stall();
    // model 0's batch completes, but the card's slot leaks: nothing is held, everything is full
    {
        let mut card = card.borrow_mut();
        card.completed = 1;
        card.leaked = true;
    }
    assert_eq!(
        tables[1].advance_at(&mut queues[1], BatchAt::Elsewhere),
        Ok(()),
        "the clock starts at the first advance that sees no batch on the card"
    );
    past_the_stall();
    assert!(matches!(
        tables[1].advance_at(&mut queues[1], BatchAt::Elsewhere),
        Err(JobError::Stalled(_))
    ));
}

/// **A card's table says what it gave its queue up for** (`CardJobs::gave_up`): a stall met by an
/// advance is kept in the error's words, and the sentence of a card lost without a certain
/// retirement carries it after what the refused word does not do. Once the card is lost uncertainly
/// the cause stands (a later failure on the dead queue does not replace it); a loss of the device's
/// own forgets an earlier queue's cause, which is not that loss's. Before, `advance`, `abandon` and
/// `order_before_block_moves` dropped the failure where they gave the queue up, so a fenced card
/// said that its queue was lost and never why.
///
/// **Mutations caught (2026-11-26):** the failure dropped at the advance; a later failure written
/// over the one that lost the card; the sentence without the cause; an earlier queue's cause kept
/// under the device's own loss.
#[test]
fn a_card_says_what_it_gave_its_queue_up_for() {
    let enqueue = |jobs: &mut crate::CardJobs, queue: &mut card::Queue, key: u64| {
        jobs.enqueue(
            queue,
            BatchAt::Elsewhere,
            JobKey::Engine(key),
            Some(CopyDirection::Out),
            copies(1),
            Vec::new(),
        )
    };
    // a card whose queue retires uncertainly, its one slot leaked: the stall loses the card
    let card = Rc::new(RefCell::new(card::Card {
        leaked: true,
        retires_uncertainly: true,
        ..card::Card::default()
    }));
    let mut queue = card::Queue::on(&card, 0, 1);
    let mut jobs = crate::CardJobs::default();
    assert_eq!(jobs.gave_up(), None);
    assert_eq!(
        jobs.lost_detail("no block moves"),
        "a transfer queue was lost without a certain retirement: no block moves"
    );
    enqueue(&mut jobs, &mut queue, 1).expect("enqueued");
    past_the_stall();
    jobs.advance(&mut queue, BatchAt::Elsewhere);
    let cause = jobs.gave_up().expect("the stall is kept").to_owned();
    assert!(
        cause.starts_with("a transfer job moved nothing for"),
        "{cause}"
    );
    assert_eq!(
        jobs.job(JobKey::Engine(1)).map(|progress| progress.state),
        Some(JobState::Failed)
    );
    assert!(jobs.uncertain());
    assert_eq!(
        enqueue(&mut jobs, &mut queue, 2),
        Err(format!(
            "a transfer queue was lost without a certain retirement: no job is enqueued (the queue \
             was given up for: {cause})"
        ))
    );
    assert_eq!(
        jobs.order_before_block_moves(&mut queue, &[]),
        Err(format!(
            "a transfer queue was lost without a certain retirement: no block moves (the queue was \
             given up for: {cause})"
        ))
    );
    // the card is lost for the engine's life: what lost it stands under any later failure
    jobs.give_up(&mut queue, &"a later failure");
    jobs.fail(Failure::DeviceLost);
    assert_eq!(jobs.gave_up(), Some(cause.as_str()));

    // a queue that retires certainly: the table's cause is that loss's, and the device's own
    // loss of the next queue is not named by it
    let card = Rc::new(RefCell::new(card::Card {
        leaked: true,
        ..card::Card::default()
    }));
    let mut queue = card::Queue::on(&card, 0, 1);
    let mut jobs = crate::CardJobs::default();
    enqueue(&mut jobs, &mut queue, 3).expect("enqueued");
    past_the_stall();
    jobs.advance(&mut queue, BatchAt::Elsewhere);
    assert!(jobs.gave_up().is_some() && !jobs.uncertain());
    jobs.give_up(&mut queue, &"the next queue's failure");
    assert_eq!(jobs.gave_up(), Some("the next queue's failure"));
    jobs.fail(Failure::DeviceLost);
    assert_eq!(jobs.gave_up(), None, "the device's own loss");
    assert_eq!(
        jobs.lost_detail("no block moves"),
        "a transfer queue was lost without a certain retirement: no block moves"
    );
}

/// **A device with a disk tier below its host store**: the card's queue (one batch in flight, two
/// copies of 4 KiB a batch, as an RTX 3090's one host copy queue) and the tier's queue beside it
/// ([`crate::deep_queue::DEEP_BATCHES`] batches in flight, no cap of its own), a submission routed
/// by what its copies name as a device routes it.
mod tiered {
    use super::*;
    use crate::deep_queue::{DEEP_BATCHES, DEEP_FENCE, is_deep};

    /// One copy of a tier job in these tests: a block of the tier, 128 MiB.
    pub(super) const TIER_COPY: u64 = 128 << 20;

    #[derive(Default)]
    pub(super) struct Queue {
        /// `(the tier's, bytes)` of each submission, in order.
        pub(super) batches: Vec<(bool, u64)>,
        /// The fences in flight of the card's queue and of the tier's.
        pub(super) card: Vec<u64>,
        pub(super) tier: Vec<u64>,
    }

    impl DeviceErrors for Queue {
        type Error = String;
        fn pool_refusal(refusal: PoolRefusal) -> String {
            refusal.to_string()
        }
        fn is_ordinary_busy(_error: &String) -> bool {
            false
        }
        fn torn(error: String) -> String {
            format!("torn: {error}")
        }
    }

    impl Resolve for Queue {
        fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
            Vec::new()
        }
        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            address_of(place)
        }
    }

    impl CopyQueue for Queue {
        fn copy_bytes_most(&self) -> u64 {
            1 << 30
        }
        fn copies_a_submission(&self) -> usize {
            COPIES
        }
        fn batches_in_flight(&self) -> Option<usize> {
            Some(1)
        }
        fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
            Some(2 * 4096)
        }
        fn batches_held_on_card(&self) -> usize {
            self.card.len() + self.tier.len()
        }
        fn after_compute(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn try_submit(&mut self, copies: &[CopyOp]) -> Result<Submitted, String> {
            let bytes = copies.iter().map(|copy| copy.bytes).sum();
            let tier = copies.iter().all(|copy| copy.bytes == TIER_COPY);
            let (held, most) = if tier {
                (&mut self.tier, DEEP_BATCHES)
            } else {
                (&mut self.card, 1)
            };
            if held.len() >= most {
                return Ok(Submitted::Full);
            }
            let fence = self.batches.len() as u64 | if tier { DEEP_FENCE } else { 0 };
            held.push(fence);
            self.batches.push((tier, bytes));
            Ok(Submitted::At(Fence(fence)))
        }
        fn poll(&mut self, fence: Fence) -> FenceState {
            let held = if is_deep(fence) {
                &self.tier
            } else {
                &self.card
            };
            if held.contains(&fence.0) {
                FenceState::Pending
            } else {
                FenceState::Done
            }
        }
        fn wait(&mut self, fence: Fence, _timeout: Duration) -> Result<(), String> {
            self.card.retain(|held| *held != fence.0);
            self.tier.retain(|held| *held != fence.0);
            Ok(())
        }
        fn stall_is_loss(&self) -> Duration {
            Duration::from_secs(60)
        }
        fn lose(&mut self) -> Failure {
            Failure::MoveFailed
        }
        fn settle_staging(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    impl Queue {
        /// The submissions since the last read, forgotten.
        pub(super) fn sizes(&mut self) -> Vec<(bool, u64)> {
            std::mem::take(&mut self.batches)
        }
    }

    /// `count` copies of the tier's, [`TIER_COPY`] bytes each.
    pub(super) fn tier_copies(count: usize) -> Vec<CopyOp> {
        copies(count)
            .into_iter()
            .map(|copy| CopyOp {
                bytes: TIER_COPY,
                ..copy
            })
            .collect()
    }
}

/// **A job of the disk tier is cut and counted by the tier's queue, never by the card's** (the
/// 3090's reading of 2026-11-24: a sink of 512 MiB went out one 16 MiB batch a word, 13.7 s, because
/// its batches were cut at the card's cap and counted against the card's one slot, though no copy
/// of it touches the card). On a card of one batch in flight and 8 KiB a batch:
/// - a tier job of five 128 MiB copies goes out in batches of [`crate::deep_queue::DEEP_BATCH_BYTES`]
///   (two copies), as many as the tier's queue takes (two), in the one word;
/// - the card's job beside it still feeds its one batch, in either order of the two jobs: a tier
///   batch holds none of the card's slots, and a queue that is full ends its own jobs' feeding
///   alone;
/// - a tier batch seen complete lets the tier job on while the card's slot is still held;
/// - a pool submission of the card's is not answered full for the tier's batches.
///
/// **Mutation.** Cut the tier job at the card's cap (five batches of one copy); count its batches
/// against the card's slots, or end the whole feeding at one queue's full answer (the second job
/// feeds nothing); count them in the pool submission's check (it answers full): each fails.
#[test]
fn a_tier_job_is_cut_and_counted_by_the_tiers_queue() {
    use tiered::{TIER_COPY, tier_copies};
    for tier_first in [true, false] {
        let mut queue = tiered::Queue::default();
        let mut jobs = Jobs::default();
        let add = |jobs: &mut Jobs, tier: bool| {
            if tier {
                jobs.add::<String>(1, JobWay::Tier, tier_copies(5), Vec::new())
            } else {
                jobs.add::<String>(2, CopyDirection::Out, copies(5), Vec::new())
            }
            .unwrap();
        };
        add(&mut jobs, tier_first);
        add(&mut jobs, !tier_first);
        jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
        let tier = [(true, 2 * TIER_COPY), (true, 2 * TIER_COPY)];
        let card = [(false, 2 * 4096)];
        let expected: Vec<(bool, u64)> = if tier_first {
            tier.into_iter().chain(card).collect()
        } else {
            card.into_iter().chain(tier).collect()
        };
        assert_eq!(queue.sizes(), expected, "tier first: {tier_first}");
        // nothing more while both queues hold what they take
        jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
        assert_eq!(queue.sizes(), []);
        // the tier's first batch lands: its job goes on, the card's slot still held
        let landed = queue.tier.remove(0);
        assert!(crate::deep_queue::is_deep(Fence(landed)));
        jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
        assert_eq!(queue.sizes(), [(true, TIER_COPY)]);
        assert_eq!(jobs.get(1).unwrap().progress().bytes_moved, 2 * TIER_COPY);
        // the card's batch lands: its job goes on beside the tier's two in flight
        queue.card.clear();
        jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
        assert_eq!(queue.sizes(), [(false, 2 * 4096)]);
    }
    // a pool submission of the card's beside the tier's batches in flight
    let mut queue = tiered::Queue::default();
    let mut jobs = Jobs::default();
    jobs.add::<String>(1, JobWay::Tier, tier_copies(4), Vec::new())
        .unwrap();
    jobs.advance_at(&mut queue, BatchAt::Elsewhere).unwrap();
    assert_eq!(queue.tier.len(), 2);
    assert!(matches!(
        jobs.submit_tracked(
            &mut queue,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(1),
            Vec::new()
        ),
        Ok(Submitted::At(_))
    ));
    // and a second one waits for the card's one slot, as before
    assert!(matches!(
        jobs.submit_tracked(
            &mut queue,
            Some(CopyDirection::Out),
            BatchAt::Elsewhere,
            copies(1),
            Vec::new()
        ),
        Ok(Submitted::Full)
    ));
}
