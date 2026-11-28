// =============================================================================
// File: staged_legs_tests.rs
// Description: Host tests of a spill and a fill in two legs through a device's spill sets (staged_legs.rs), over the spill roads' scripted host: the legs' copies and queues, the order of a pair, the sets handed out pool-wide, a job's commit after its last leg, and a leg the queue refuses or fails.
// Example: cargo test -p tenta-pool-runtime staged_legs
// =============================================================================

use crate::spill_roads_tests::{Host, host, land};
use crate::staged_legs::{CutRefused, Legs};
use crate::transfer::CopyDirection;
use crate::*;
use std::time::{Duration, Instant};

/// The arena the scripted device keeps its spill sets in.
const SETS: ArenaId = ArenaId(9);

/// Side `side` of spill set `set`, `at` bytes in: slots 4 to 7 of the sets' arena, as NVIDIA's.
fn staged(set: u32, side: u32, at: u64) -> Loc {
    Loc::Record {
        arena: SETS,
        slot: 4 + 2 * set + side,
        offset: at,
    }
}

/// Spill sets of `set_blocks` blocks a side over the scripted device's one load (arena 0 beside
/// arena 1, blocks of 256 and 512 bytes).
fn staging(set_blocks: u32) -> TierStaging {
    TierStaging {
        sets: [
            [staged(0, 0, 0), staged(0, 1, 0)],
            [staged(1, 0, 0), staged(1, 1, 0)],
        ],
        // (a side holds `set_blocks` of the larger arena's blocks)
        side_bytes: u64::from(set_blocks) * 512,
        loads: vec![[ArenaId(0), ArenaId(1)]],
    }
}

/// A host of the spill roads' whose moves cross spill sets of `set_blocks` blocks.
fn staged_host(held: [usize; 4], set_blocks: u32) -> Host {
    let mut host = host(held, Some(SpillRoad::CopyQueueJobs));
    host.queue.staging = Some(staging(set_blocks));
    host
}

fn block(arena: u32, block: u32, offset: u64) -> Loc {
    Loc::Block {
        arena: ArenaId(arena),
        block,
        offset,
    }
}

fn copy(src: Loc, dst: Loc, bytes: u64) -> CopyOp {
    CopyOp { dst, src, bytes }
}

/// Every submission lands and the card's table reads it (what a word's first advance does).
fn landed(host: &mut Host) {
    land(host);
    host.queue.advance_jobs();
}

/// The ways of the jobs the card's table holds, in order.
fn ways(host: &Host) -> Vec<JobWay> {
    host.queue.jobs.iter().map(CardJob::way).collect()
}

/// **A spill crosses a spill set in two legs, and commits after its last**: seat 0's two oldest
/// blocks (card 0 and 1, to store slots 16 and 17) are one pair through set 0: both arenas' bytes
/// card -> set as a job of the card's queue going out, then, once that landed, set -> store as a
/// job of the tier's queue, the bytes of a side laid in move order. The job is in flight, its
/// card blocks the rows', until the second leg landed; then it commits as any spill job does.
///
/// **Mutation caught:** the second leg enqueued beside the first, a leg on the other queue, the
/// set read where it is written, a side's bytes laid at another side's offsets, or a commit
/// after the first leg.
#[test]
fn staged_legs_a_spill_crosses_a_set_in_two_legs_and_commits_after_its_last() {
    let mut host = staged_host([4, 4, 0, 0], 2);
    let free = host.pool.table.free_blocks();
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_spill_job(&mut device, &[(0, 2)], 2, SpillCause::Step),
        Ok(2)
    );
    assert_eq!(ways(&host), [JobWay::Card(Some(CopyDirection::Out))]);
    assert_eq!(
        host.queue.copy.seen,
        [vec![
            copy(block(0, 0, 0), staged(0, 0, 0), 512),
            copy(block(1, 0, 0), staged(0, 1, 0), 1024),
        ]]
    );
    // the first leg still copies: no second leg, nothing commits
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(
        (host.queue.copy.seen.len(), host.pool.spill_jobs.len()),
        (1, 1)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(ways(&host), [JobWay::Tier], "the first leg retired");
    assert_eq!(
        host.queue.copy.seen.last(),
        Some(&vec![
            copy(staged(0, 0, 0), block(0, 16, 0), 512),
            copy(staged(0, 1, 0), block(1, 16, 0), 1024),
        ])
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.compute.rows.len(),
            host.pool.table.free_blocks()
        ),
        (1, 2, 0, free),
        "the job is in flight until its second leg landed"
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert!(host.pool.spill_jobs.is_empty() && host.queue.jobs.iter().next().is_none());
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
            host.compute.rows.len(),
            host.pool.spill_jobs.committed
        ),
        (free + 2, 2, 1, 2)
    );
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[false, false]);
}

/// **A job of more blocks than a set holds runs a pair a set, and a fill is the mirror**: four
/// blocks over sets of one block are four pairs, two in flight at once, each through its own
/// set, the next pair taking the set a landed pair gave back. The fill of the same blocks reads
/// the store first on the tier's queue and writes the card second, going in.
///
/// **Mutation caught:** a pair of more blocks than a set holds, two pairs through one set, a set
/// never given back, or a fill's legs on a spill's queues.
#[test]
fn staged_legs_a_job_runs_a_pair_a_set_and_a_fill_is_the_mirror() {
    let mut host = staged_host([4, 4, 4, 0], 1);
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_spill_job(&mut device, &[(0, 2), (1, 2)], 4, SpillCause::Step),
        Ok(4)
    );
    // the enqueue starts one pair; the first word starts the second through the other set
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[true, true]);
    let sets_written = |host: &Host| -> Vec<u32> {
        host.queue
            .copy
            .seen
            .iter()
            .filter_map(|copies| match copies.first()?.dst {
                Loc::Record { slot, .. } => Some((slot - 4) / 2),
                _ => None,
            })
            .collect()
    };
    assert_eq!(sets_written(&host), [0, 1]);
    assert!(
        host.queue
            .copy
            .seen
            .iter()
            .all(|copies| copies.iter().map(|copy| copy.bytes).sum::<u64>() == 256 + 512),
        "a pair is one block of each side"
    );
    let mut words = 0;
    while !host.pool.spill_jobs.is_empty() {
        land(&mut host);
        SeatPool::advance_spill_jobs(&mut host).expect("advanced");
        words += 1;
        assert!(words < 16, "the job ends");
    }
    assert_eq!(sets_written(&host), [0, 1, 0, 1], "four pairs, two a set");
    assert_eq!(host.queue.copy.seen.len(), 8);
    assert_eq!(
        (host.pool.table.store_held(), host.pool.spill_jobs.committed),
        (4, 4)
    );

    // the fill of seat 1's two blocks: the tier's queue first, then the card's, going in
    host.pool.granted[1] = 64;
    let seen = host.queue.copy.seen.len();
    SeatPool::fill_ahead(&mut host).expect("filled");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    assert_eq!(ways(&host), [JobWay::Tier]);
    let first = host.queue.copy.seen.get(seen).expect("the first leg");
    assert!(
        first.iter().all(|copy| matches!(
            (copy.src, copy.dst),
            (Loc::Block { block, .. }, Loc::Record { .. }) if block >= 16
        )),
        "store -> set: {first:?}"
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert!(ways(&host).contains(&JobWay::Card(Some(CopyDirection::In))));
    let mut words = 0;
    while !host.pool.spill_jobs.is_empty() {
        land(&mut host);
        SeatPool::advance_spill_jobs(&mut host).expect("advanced");
        words += 1;
        assert!(words < 16, "the fill ends");
    }
    assert_eq!(
        (host.pool.table.store_held(), host.pool.spill_jobs.filled),
        (2, 2)
    );
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[false, false]);
}

/// **No two pairs of any jobs share a set**: a job whose pairs hold both sets leaves the next
/// job pending with nothing in flight; a set its landed pair gives back is the next job's.
///
/// **Mutation caught:** the sets kept a job (not the pool's), or a job that finds no set free
/// answered done or failed.
#[test]
fn staged_legs_the_sets_are_handed_out_pool_wide() {
    let mut host = staged_host([4, 4, 0, 0], 1);
    let staging = staging(1);
    let arenas = [ArenaId(0), ArenaId(1)];
    let cut = |moves: &[(u32, u32)], first: u64| {
        Legs::cut(
            moves,
            true,
            &staging,
            &arenas,
            &host.queue,
            (1 << 30, 1 << 30),
        )
        .expect("the pairs")
        .numbered(first)
    };
    let (mut one, mut two) = (cut(&[(0, 16), (1, 17), (2, 18)], 100), cut(&[(4, 20)], 200));
    assert_eq!((one.ids(), two.ids()), (6, 2));
    let mut busy = [false; SPILL_SETS];
    assert_eq!(one.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(busy, [true, true]);
    assert_eq!(two.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(two.in_flight().count(), 0, "it waits for a set");
    landed(&mut host);
    // both second legs
    assert_eq!(one.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(two.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!((busy, two.in_flight().count()), ([true, true], 0));
    landed(&mut host);
    // the two pairs landed: the first job's third pair takes one set, the second job's the other
    assert_eq!(one.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(two.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(
        (busy, one.in_flight().count(), two.in_flight().count()),
        ([true, true], 1, 1)
    );
    for _ in 0..2 {
        landed(&mut host);
        one.advance(&mut host.queue, &mut busy);
        two.advance(&mut host.queue, &mut busy);
    }
    assert_eq!(one.advance(&mut host.queue, &mut busy), JobState::Done);
    assert_eq!(two.advance(&mut host.queue, &mut busy), JobState::Done);
    assert_eq!(busy, [false, false]);
    // every set a first leg wrote was read by that pair's second leg before the next wrote it
    let mut written: [Option<usize>; SPILL_SETS] = [None; SPILL_SETS];
    for (at, copies) in host.queue.copy.seen.iter().enumerate() {
        let first = copies.first().expect("a copy");
        match (first.src, first.dst) {
            (_, Loc::Record { slot, .. }) => {
                let set = (slot as usize - 4) / 2;
                assert_eq!(written[set].replace(at), None, "set {set} written twice");
            }
            (Loc::Record { slot, .. }, _) => {
                let set = (slot as usize - 4) / 2;
                assert!(written[set].take().is_some(), "set {set} read unwritten");
            }
            other => panic!("a leg between no set and a block: {other:?}"),
        }
    }
}

/// **A leg the queue refuses or fails ends the job with nothing torn**: a first leg refused at
/// the start cancels the plans with no job and no set held; a second leg refused leaves the job
/// in flight while its other pair's leg is, then ends it failed, its card blocks the rows' as
/// they were and both sets given back; a queue that fails under a leg ends the job the same way.
///
/// **Mutation caught:** a refused start that keeps its plans or a set, a failed job ended while
/// a leg of it is in flight, a failed job that starts another pair, or one committed.
#[test]
fn staged_legs_a_refused_or_failed_leg_ends_the_job_with_nothing_torn() {
    let mut host = staged_host([4, 4, 0, 0], 1);
    let free = host.pool.table.free_blocks();
    host.queue.refuse_enqueue = true;
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_spill_job(&mut device, &[(0, 2)], 2, SpillCause::Step),
        Err("the queue refused".to_owned())
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.pool.table.free_blocks()
        ),
        (0, 0, free)
    );
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[false, false]);
    host.queue.refuse_enqueue = false;

    // three pairs; the first two first legs are taken, the first second leg is refused
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_spill_job(&mut device, &[(0, 2), (1, 1)], 3, SpillCause::Step),
        Ok(3)
    );
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(host.queue.copy.seen.len(), 2);
    // pair one's first leg lands alone
    host.queue.copy.completed = 1;
    host.queue.enqueues_left = Some(0);
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!(
        (host.pool.spill_jobs.len(), host.queue.copy.seen.len()),
        (1, 2),
        "failed, and in flight while pair two's first leg is; no third pair"
    );
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[false, true]);
    assert_eq!(host.queue.enqueues_left, None, "one enqueue was refused");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("ended");
    assert_eq!(host.queue.copy.seen.len(), 2, "a failed job starts nothing");
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.pool.table.free_blocks(),
            host.pool.table.store_held(),
            host.pool.spill_jobs.cancelled,
            host.compute.rows.len()
        ),
        (0, 0, free, 0, 3, 0)
    );
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[false, false]);
    assert!(host.queue.jobs.iter().next().is_none(), "every leg retired");

    // a queue that fails under a leg
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_spill_job(&mut device, &[(0, 2)], 1, SpillCause::Step),
        Ok(1)
    );
    host.queue.copy.failing = true;
    SeatPool::advance_spill_jobs(&mut host).expect("ended");
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.table.free_blocks(),
            host.pool.table.store_held()
        ),
        (0, free, 0)
    );
    assert_eq!(host.pool.spill_jobs.sets_mut(), &[false, false]);
}

/// **A wait for the spills in flight runs a job in legs to its commit**: each leg waited in turn,
/// the next enqueued as it lands, and the job committed; a wait that lands nothing ends at its
/// first leg still pending.
///
/// **Mutation caught:** a job in legs waited under its own id (no engine job has it), or the
/// wait ended after its first leg.
#[test]
fn staged_legs_a_wait_runs_a_job_in_legs_to_its_commit() {
    let mut host = staged_host([4, 4, 0, 0], 1);
    let (pool, mut device) = host.spill_parts();
    assert_eq!(
        pool.start_spill_job(&mut device, &[(0, 2)], 2, SpillCause::Step),
        Ok(2)
    );
    let soon = || Instant::now() + Duration::from_secs(5);
    assert_eq!(SeatPool::land_spill_jobs(&mut host, soon()), Ok(false));
    assert_eq!(host.pool.spill_jobs.len(), 1, "nothing landed");
    host.queue.lands_on_wait = true;
    assert_eq!(SeatPool::land_spill_jobs(&mut host, soon()), Ok(true));
    assert_eq!(
        (
            host.queue.copy.seen.len(),
            host.pool.table.store_held(),
            host.pool.spill_jobs.committed
        ),
        (4, 2, 2)
    );
}

/// A resolve of the scripted arenas whose arena 1 holds no store block (ids from 16).
struct NoStoreInArenaOne<'a>(&'a Host);

impl Resolve for NoStoreInArenaOne<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        if arena == ArenaId(1) && first >= 16 {
            return Vec::new();
        }
        self.0.queue.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.0.queue.resolve(place)
    }
}

/// **The cut refuses what it could not move whole, and cuts each leg at its own queue's copy
/// size**: an arena whose blocks hold bytes and no load names would be left behind; a run the
/// device resolves on one side only is refused as the one expansion refuses it; a block past a
/// side of a set has no pair. The card's leg is cut at the card queue's most bytes and the
/// tier's at the tier queue's, and two runs of a pair lie one after the other in each side.
///
/// **Mutation caught:** an arena in no load skipped (or looked for at the job's first block
/// alone), a run of one resolved side cut, a block past the set laid in it, a leg cut at the
/// other queue's size or not at all, a run laid at the set's start beside the run before it, an
/// arena named twice moved twice, or a run's second pair starting at the run's first block.
#[test]
fn staged_legs_the_cut_refuses_what_it_could_not_move_whole() {
    let mut host = staged_host([4, 4, 0, 0], 2);
    let arenas = [ArenaId(0), ArenaId(1)];
    let whole = (1 << 30, 1 << 30);
    let mut short = staging(2);
    short.loads = vec![[ArenaId(0), ArenaId(2)]];
    assert!(matches!(
        Legs::cut(&[(0, 16)], true, &short, &arenas, &host.queue, whole),
        Err(CutRefused::NoLoad(run)) if run.arena == ArenaId(1)
    ));
    // an arena in two places of the loads would be moved twice
    short.loads = vec![[ArenaId(0), ArenaId(1)], [ArenaId(2), ArenaId(0)]];
    assert_eq!(
        Legs::cut(&[(0, 16)], true, &short, &arenas, &host.queue, whole).err(),
        Some(CutRefused::NamedTwice(ArenaId(0)))
    );
    // an arena that holds no bytes is in no load and is no fault
    let with_empty = [ArenaId(0), ArenaId(1), ArenaId(2)];
    let legs = Legs::cut(
        &[(0, 16)],
        true,
        &staging(2),
        &with_empty,
        &host.queue,
        whole,
    )
    .expect("cut");
    assert_eq!(legs.ids(), 2);
    // arena 1's store side is not resolved
    assert!(matches!(
        Legs::cut(&[(0, 16)], true, &staging(2), &arenas, &NoStoreInArenaOne(&host), whole),
        Err(CutRefused::Unresolved(run)) if run.arena == ArenaId(1)
    ));
    // a side of 300 bytes holds arena 0's block of 256 and not arena 1's of 512
    let mut small = staging(2);
    small.side_bytes = 300;
    assert_eq!(
        Legs::cut(&[(0, 16)], true, &small, &arenas, &host.queue, whole).err(),
        Some(CutRefused::PastTheSet {
            arena: ArenaId(1),
            block_bytes: 512,
            side_bytes: 300
        })
    );

    // the card's leg cut at 200 bytes, the tier's at 300: arena 0's 512 bytes of two blocks
    let mut legs = Legs::cut(
        &[(0, 16), (1, 17)],
        true,
        &staging(2),
        &arenas,
        &host.queue,
        (200, 300),
    )
    .expect("cut")
    .numbered(7);
    let mut busy = [false; SPILL_SETS];
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Pending);
    let first = host.queue.copy.seen.first().expect("the first leg").clone();
    assert_eq!(
        first[..4],
        [
            copy(block(0, 0, 0), staged(0, 0, 0), 200),
            copy(block(0, 0, 200), staged(0, 0, 200), 200),
            copy(block(0, 0, 400), staged(0, 0, 400), 112),
            copy(block(1, 0, 0), staged(0, 1, 0), 200),
        ]
    );
    assert_eq!(
        first.iter().map(|copy| copy.bytes).sum::<u64>(),
        2 * (256 + 512)
    );
    landed(&mut host);
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Pending);
    let second = host.queue.copy.seen.last().expect("the second leg");
    assert_eq!(
        second[..3],
        [
            copy(staged(0, 0, 0), block(0, 16, 0), 300),
            copy(staged(0, 0, 300), block(0, 16, 300), 212),
            copy(staged(0, 1, 0), block(1, 16, 0), 300),
        ]
    );
    landed(&mut host);
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Done);

    // a run cut over two pairs goes on at its next block, at both ends
    let mut one = staging(1);
    one.loads = vec![[ArenaId(0), ArenaId(2)]];
    let mut legs = Legs::cut(
        &[(0, 16), (1, 17)],
        true,
        &one,
        &arenas[..1],
        &host.queue,
        whole,
    )
    .expect("cut")
    .numbered(40);
    assert_eq!(
        legs.ids(),
        2,
        "a side of 512 bytes holds both of arena 0's blocks"
    );
    one.side_bytes = 256;
    let mut legs_of_two = Legs::cut(
        &[(0, 16), (1, 17)],
        true,
        &one,
        &arenas[..1],
        &host.queue,
        whole,
    )
    .expect("cut")
    .numbered(50);
    assert_eq!(legs_of_two.ids(), 4);
    let seen = host.queue.copy.seen.len();
    assert_eq!(
        legs_of_two.advance(&mut host.queue, &mut busy),
        JobState::Pending
    );
    assert_eq!(
        host.queue.copy.seen[seen..],
        [
            vec![copy(block(0, 0, 0), staged(0, 0, 0), 256)],
            vec![copy(block(0, 1, 0), staged(1, 0, 0), 256)],
        ]
    );
    landed(&mut host);
    assert_eq!(
        legs_of_two.advance(&mut host.queue, &mut busy),
        JobState::Pending
    );
    assert_eq!(
        host.queue.copy.seen[seen + 2..],
        [
            vec![copy(staged(0, 0, 0), block(0, 16, 0), 256)],
            vec![copy(staged(1, 0, 0), block(0, 17, 0), 256)],
        ]
    );
    landed(&mut host);
    assert_eq!(
        legs_of_two.advance(&mut host.queue, &mut busy),
        JobState::Done
    );
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Pending);
    landed(&mut host);
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Pending);
    landed(&mut host);
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Done);

    // two runs of a pair lie one after the other in each side of the set
    let mut legs = Legs::cut(
        &[(0, 16), (2, 17)],
        true,
        &staging(2),
        &arenas,
        &host.queue,
        whole,
    )
    .expect("cut")
    .numbered(20);
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(
        host.queue.copy.seen.last(),
        Some(&vec![
            copy(block(0, 0, 0), staged(0, 0, 0), 256),
            copy(block(1, 0, 0), staged(0, 1, 0), 512),
            copy(block(0, 2, 0), staged(0, 0, 256), 256),
            copy(block(1, 2, 0), staged(0, 1, 512), 512),
        ])
    );
}

/// **A pair holds as many loads as a set's sides hold, and a leg the queue no longer knows fails
/// its job**: over two loads of one arena each (their other arena holds no bytes), a set whose
/// side holds both loads' blocks moves a block in one pair, the second load laid after the
/// first in the same side; a side that holds one of them alone makes two pairs. A leg whose
/// engine job the queue answers nothing for ends the job failed.
///
/// **Mutation caught:** a pair a load whatever the set holds, a load laid over the one before it,
/// or an unknown leg taken as landed.
#[test]
fn staged_legs_a_pair_holds_as_many_loads_as_a_set_holds() {
    let mut host = staged_host([4, 4, 0, 0], 2);
    let arenas = [ArenaId(0), ArenaId(1)];
    let whole = (1 << 30, 1 << 30);
    let mut loads = staging(2);
    loads.loads = vec![[ArenaId(0), ArenaId(2)], [ArenaId(1), ArenaId(3)]];
    let mut legs = Legs::cut(&[(0, 16)], true, &loads, &arenas, &host.queue, whole)
        .expect("cut")
        .numbered(30);
    assert_eq!(legs.ids(), 2, "one pair of both loads");
    let mut busy = [false; SPILL_SETS];
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Pending);
    assert_eq!(
        host.queue.copy.seen.last(),
        Some(&vec![
            copy(block(0, 0, 0), staged(0, 0, 0), 256),
            copy(block(1, 0, 0), staged(0, 0, 256), 512),
        ])
    );
    loads.side_bytes = 600;
    let two = Legs::cut(&[(0, 16)], true, &loads, &arenas, &host.queue, whole).expect("cut");
    assert_eq!(two.ids(), 4, "a side of 600 bytes holds one of the loads");

    // the leg's engine job is gone from the table behind the job's back
    landed(&mut host);
    assert!(host.queue.jobs.retire(JobKey::Engine(30)).is_some());
    assert_eq!(legs.advance(&mut host.queue, &mut busy), JobState::Failed);
    assert_eq!((busy, host.queue.copy.seen.len()), ([false, false], 1));
}
