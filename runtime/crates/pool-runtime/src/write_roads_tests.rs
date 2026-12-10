// =============================================================================
// File: write_roads_tests.rs
// Description: Host tests of the step that begins below what its seat holds (ADR-0069 amendment of 2026-11-25) over the scripted spill host: the cut of the blocks past the base, the fill of the block the base lies inside, its room, and the answer at once for every step that writes nothing below the card.
// Example: cargo test -p tenta-pool-runtime write_roads
// =============================================================================

use crate::spill_roads_tests::{Host, host, land};
use crate::transfer::CopyDirection;
use crate::*;
use tenta_cache::kv_table::KvTable;

/// The host's whole table.
fn table(host: &mut Host) -> &mut tenta_cache::BlockTable {
    match &mut host.pool.table {
        KvTable::Whole(table) => table,
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
}

/// Up to `count` blocks of `seat` below block `before` spilled into the store and committed.
fn spill(host: &mut Host, seat: usize, before: usize, count: usize) {
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_spill_job(&mut device, &[(seat, before)], count, SpillCause::Step),
            Ok(count)
        );
    }
    land(host);
    SeatPool::advance_spill_jobs(host).expect("committed");
}

/// Whether `seat`'s `block` is a card block.
fn on_card(host: &mut Host, seat: usize, block: usize) -> bool {
    table(host)
        .mapped(seat, block)
        .expect("a row")
        .is_some_and(|entry| entry < 16)
}

/// **A step that writes nothing below the card is answered at once, and so is every step of a
/// pool that spilled nothing**: growth, a rewind into the card's own blocks and a seat that holds
/// nothing ask no drain, start no job and move no row (what a seat that cannot rewind always
/// finds: its newest blocks are the card's).
///
/// **Mutation caught:** a drain or a job for a step with nothing below the card.
#[test]
fn write_roads_a_step_over_card_blocks_is_ready_at_once() {
    let mut host = host([6, 3, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    let (log, jobs) = (host.compute.log.len(), host.pool.spill_jobs.len());
    for (seat, base) in [(0, 96), (0, 200), (0, 70), (0, 64), (1, 0), (1, 17), (2, 0)] {
        assert_eq!(
            SeatPool::write_ready_before_step(&mut host, seat, base),
            Ok(StepWrite::Ready),
            "seat {seat} at {base}"
        );
    }
    assert_eq!(
        (host.compute.log.len(), host.pool.spill_jobs.len()),
        (log, jobs),
        "a step with nothing below the card drained or started a job"
    );
}

/// **A step that begins inside a spilled block cuts what lies past it and waits for that block's
/// fill**: the word names the cut, the device's truncation gives the slots past the base back, the
/// block the base lies inside is planned onto the card as one job toward it (cause `write`) after a
/// drain, the word waits while it copies and starts no second job, and once it landed the commit
/// leaves the block on the card and the step ready. On a block boundary the cut alone is owed.
///
/// **Mutation caught (run):** the cut skipped (the fill started with blocks past the base still
/// held), a drain while the fill copies, or a step answered ready with its block still in the store.
#[test]
fn write_roads_a_step_inside_a_spilled_block_cuts_and_fills() {
    let mut host = host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    assert_eq!(host.pool.table.store_held(), 4);
    // base 40 lies inside block 2; block 3 is wholly past it
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Cut { to: 40, past: 1 })
    );
    assert!(host.pool.spill_jobs.is_empty(), "a fill before the cut");
    table(&mut host).truncate(0, 40).expect("the device's cut");
    assert_eq!(host.pool.table.store_held(), 3);
    let drains = host.compute.log.len();
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert!(host.compute.log.len() > drains, "no drain before the fill");
    assert_eq!(host.pool.spill_jobs.len(), 1);
    assert_eq!(
        host.pool
            .spill_jobs
            .get(0)
            .map(|job| (job.cause(), job.blocks())),
        Some((SpillCause::Write, 1))
    );
    assert_eq!(
        host.queue.jobs.iter().last().map(CardJob::way),
        Some(JobWay::Card(Some(CopyDirection::In)))
    );
    // still copying: the step waits, nothing more starts and nothing is drained again
    let drains = host.compute.log.len();
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert_eq!(host.pool.spill_jobs.len(), 1);
    assert_eq!(
        host.compute.log.len(),
        drains,
        "a drain while the fill copies"
    );
    assert!(!on_card(&mut host, 0, 2));
    land(&mut host);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(on_card(&mut host, 0, 2), "the block the step writes");
    assert!(!on_card(&mut host, 0, 1), "a block below the base stays");
    assert_eq!(host.pool.table.store_held(), 2);
    assert!(host.pool.spill_jobs.is_empty());

    // a base on a block boundary: the cut alone
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 32),
        Ok(StepWrite::Cut { to: 32, past: 2 })
    );
    table(&mut host).truncate(0, 32).expect("the device's cut");
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 32),
        Ok(StepWrite::Ready)
    );
    assert!(host.pool.spill_jobs.is_empty());
    assert_eq!(host.pool.table.store_held(), 2);
}

/// **The fill's card block**: with no card block free the seat's own block below the base leaves
/// for the store first (the step only reads it), the word waiting for it and then for the fill;
/// with none of its own on the card and nothing in flight the word answers the pool's room refusal,
/// retryable, with no job started; and the promises' floor does not hold the write's fill back.
///
/// **Mutation caught (run):** the room refusal while a job is in flight, or the fill held back by
/// another seat's promise.
#[test]
fn write_roads_the_fill_takes_a_card_block_or_makes_one() {
    // seat 0: blocks 0, 1, 2 in the store, block 0 brought back, 3 to 5 on the card
    let mut host = host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 3, 3);
    let fill = table(&mut host)
        .plan_fill_for_write(0, 0)
        .expect("block 0 planned");
    table(&mut host).commit_fill(fill).expect("block 0 back");
    assert!(on_card(&mut host, 0, 0) && !on_card(&mut host, 0, 2));
    // base 40 is inside block 2 and blocks 3 to 5 are the card's: nothing to cut
    let free = host.pool.table.free_blocks();
    table(&mut host)
        .map_through(1, free * 16)
        .expect("the card's free blocks");
    assert_eq!(host.pool.table.free_blocks(), 0);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert_eq!(
        host.pool
            .spill_jobs
            .get(0)
            .map(|job| (job.cause(), job.blocks())),
        Some((SpillCause::Write, 1)),
        "the seat's own block below the base leaves for the fill's card block"
    );
    assert_eq!(
        host.queue.jobs.iter().last().map(CardJob::way),
        Some(JobWay::Card(Some(CopyDirection::Out)))
    );
    // copying: the word waits and refuses nothing
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    land(&mut host);
    // the spill committed, the fill planned on the block it freed
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert!(!on_card(&mut host, 0, 0));
    land(&mut host);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(on_card(&mut host, 0, 2));

    // none of the seat's own on the card below the base, nothing in flight: the room refusal
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    let free = host.pool.table.free_blocks();
    table(&mut host)
        .map_through(1, free * 16)
        .expect("the card's free blocks");
    let refused = SeatPool::write_ready_before_step(&mut host, 0, 40);
    assert!(
        refused
            .as_ref()
            .is_err_and(|error| error.contains("pool_room_short")),
        "{refused:?}"
    );
    assert!(host.pool.spill_jobs.is_empty());

    // another seat promised every free block: the write's fill is ahead of that floor
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    table(&mut host).reserve(1, 256).expect("a promise");
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert_eq!(
        host.pool.spill_jobs.get(0).map(SpillJob::cause),
        Some(SpillCause::Write)
    );
}

/// **A pool whose spills are not jobs fills inside the word** (a tensor group's rank, a span's
/// stage): the cut is the device's as on every pool, then the block the base lies inside is
/// copied from its store slot on the compute order after a drain, the row renamed and sent, and
/// the word answers ready at once, with no job and no wait; a second ask copies nothing. A step
/// with nothing below the card is still answered from one read. The copy reads the store slot
/// and writes the card block, behind whatever host transfer still reads the slot, and the fill
/// is counted with the pool's fills.
///
/// **Mutations caught (run):** the word answering ready without the copy (the block stays in the
/// store); the row not sent after the commit; the copy turned round (card to store); the order
/// behind the slot's readers not asked.
#[test]
fn write_roads_a_pool_without_spill_jobs_fills_inside_the_word() {
    let mut host = host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    host.arenas.road = None;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Cut { to: 40, past: 1 })
    );
    table(&mut host).truncate(0, 40).expect("the device's cut");
    let (rows, copies) = (host.compute.rows.len(), host.compute.copies.len());
    let slot = table(&mut host)
        .mapped(0, 2)
        .expect("a row")
        .expect("block 2's store slot");
    let filled = host.pool.spill_jobs.filled;
    host.compute.log.clear();
    host.queue.ordered.clear();
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert_eq!(host.compute.log, ["quiesce", "copy_now"]);
    // the lost queue's check, then the slot's pieces in the two arenas
    assert_eq!(host.queue.ordered, [0, 2]);
    assert!(host.pool.spill_jobs.is_empty(), "a job on a pool without");
    assert_eq!(host.pool.spill_jobs.filled, filled + 1);
    // one block's bytes in each of the two arenas, from the store slot to the card block
    let card = table(&mut host)
        .mapped(0, 2)
        .expect("a row")
        .expect("block 2's card block");
    assert!(slot >= 16 && card < 16);
    let copied = host.compute.copies.last().expect("the fill's copies");
    assert_eq!(host.compute.copies.len(), copies + 1);
    assert_eq!(
        copied
            .iter()
            .map(|copy| (copy.src, copy.dst, copy.bytes))
            .collect::<Vec<_>>(),
        [(0_u32, 256_u64), (1, 512)].map(|(arena, bytes)| (
            Loc::Block {
                arena: ArenaId(arena),
                block: slot,
                offset: 0
            },
            Loc::Block {
                arena: ArenaId(arena),
                block: card,
                offset: 0
            },
            bytes
        ))
    );
    assert_eq!(host.compute.rows.len(), rows + 1, "the renamed row is sent");
    assert!(on_card(&mut host, 0, 2), "the block the step writes");
    assert!(!on_card(&mut host, 0, 1), "a block below the base stays");
    assert_eq!(host.pool.table.store_held(), 2);
    // asked again: nothing below the card from the base, nothing copied
    host.compute.log.clear();
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(host.compute.log.is_empty());
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 48),
        Ok(StepWrite::Ready)
    );
}

/// **The fill inside the word makes its own card block and moves the table only after its copy**:
/// with no card block free the seat's own block below the base is spilled inside the word first
/// and the fill takes the block it freed, one word; with none of its own on the card the word
/// answers the pool's room refusal; a copy the device refuses leaves no plan and the row as it
/// was, so the next ask fills; a row refused after the commit is torn; a card whose copy
/// queue was lost uncertainly, and a store reached only through its queue, move no block and
/// answer the manager's fault by name; and a seat a transfer holds, or a step beside a chained
/// pass, waits with nothing moved.
///
/// **Mutations caught (run):** the plan kept after a refused copy (the next ask would wait for a
/// fill nobody copies); the room refusal answered where the seat's own block could leave.
#[test]
fn write_roads_the_fill_inside_the_word_makes_its_block_and_moves_after_the_copy() {
    // blocks 0 to 2 in the store, block 0 filled back, the card full: block 0 leaves, block 2 fills
    let mut host = host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 3, 3);
    let fill = table(&mut host)
        .plan_fill_for_write(0, 0)
        .expect("block 0 planned");
    table(&mut host).commit_fill(fill).expect("block 0 back");
    let free = host.pool.table.free_blocks();
    table(&mut host)
        .map_through(1, free * 16)
        .expect("the card's free blocks");
    host.arenas.road = None;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(on_card(&mut host, 0, 2) && !on_card(&mut host, 0, 0));
    assert!(host.pool.spill_jobs.is_empty());
    assert_eq!(host.pool.table.free_blocks(), 0);

    // none of the seat's own on the card below the base: the room refusal, nothing planned
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    let free = host.pool.table.free_blocks();
    table(&mut host)
        .map_through(1, free * 16)
        .expect("the card's free blocks");
    host.arenas.road = None;
    let refused = SeatPool::write_ready_before_step(&mut host, 0, 40);
    assert!(
        refused
            .as_ref()
            .is_err_and(|error| error.contains("pool_room_short")),
        "{refused:?}"
    );
    assert_eq!(table(&mut host).fill_planned_of(0, 2), Ok(false));

    // a refused copy: no plan left, the row as it was, and the next ask fills
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    host.arenas.road = None;
    let (free, rows) = (host.pool.table.free_blocks(), host.compute.rows.len());
    host.compute.refuse_copies = true;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Err("the copy was refused".to_owned())
    );
    assert_eq!(table(&mut host).fill_planned_of(0, 2), Ok(false));
    assert_eq!(host.pool.table.free_blocks(), free, "the card block back");
    assert!(!on_card(&mut host, 0, 2));
    assert_eq!(host.compute.rows.len(), rows);
    host.compute.refuse_copies = false;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(on_card(&mut host, 0, 2));

    // a row refused after the commit: torn
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    host.arenas.road = None;
    host.compute.refuse_rows = true;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Err("torn: the row was refused".to_owned())
    );

    // a copy queue lost uncertainly: its pool's spills are no jobs and no block moves
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    host.queue.uncertain = true;
    let copies = host.compute.copies.len();
    let refused = SeatPool::write_ready_before_step(&mut host, 0, 40);
    assert!(
        refused
            .as_ref()
            .is_err_and(|error| error.contains("copy queue was lost: no road fills it back")),
        "{refused:?}"
    );
    assert_eq!(host.compute.copies.len(), copies);
    assert!(!on_card(&mut host, 0, 2));
    assert_eq!(table(&mut host).fill_planned_of(0, 2), Ok(false));

    // a store only behind its queue, on a device whose spills are no jobs: the same fault
    let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    host.arenas.road = None;
    host.queue.store_behind = true;
    let refused = SeatPool::write_ready_before_step(&mut host, 0, 40);
    assert!(
        refused
            .as_ref()
            .is_err_and(|error| error.contains("runs no job: no road fills it back")),
        "{refused:?}"
    );
    assert!(!on_card(&mut host, 0, 2));

    // a seat a transfer holds, and a step beside a chained pass: the step waits, nothing moves
    for held in [true, false] {
        let mut host = self::host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
        spill(&mut host, 0, 4, 4);
        table(&mut host).truncate(0, 40).expect("the device's cut");
        host.arenas.road = None;
        if held {
            host.holds.insert(0);
        } else {
            host.compute.chained = 1;
        }
        let copies = host.compute.copies.len();
        host.compute.log.clear();
        assert_eq!(
            SeatPool::write_ready_before_step(&mut host, 0, 40),
            Ok(StepWrite::InFlight)
        );
        assert!(host.compute.log.is_empty(), "held={held}");
        assert_eq!(host.compute.copies.len(), copies);
        assert!(!on_card(&mut host, 0, 2));
        host.holds.clear();
        host.compute.chained = 0;
        assert_eq!(
            SeatPool::write_ready_before_step(&mut host, 0, 40),
            Ok(StepWrite::Ready)
        );
    }
}

/// **A spill in flight over a block the step writes is cut like a block below the card** (the
/// review of the word's first form: a live seat's blocks spilled for another seat's room, a step
/// word at a base inside them, the pass writing a card block whose earlier bytes the job's commit
/// then made the row's): the word names the cut while the job copies, the device's cut voids the
/// moves, the step is ready, and the landed job's commit leaves the block the step writes on the
/// card.
///
/// **Mutation caught (run):** a card block a planned spill holds read as the card's.
#[test]
fn write_roads_a_spill_in_flight_over_the_steps_blocks_is_cut() {
    let mut host = host([8, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    {
        let (pool, mut device) = host.spill_parts();
        // blocks 0 to 5 planned, copying
        assert_eq!(
            pool.start_spill_job(&mut device, &[(0, 6)], 6, SpillCause::Step),
            Ok(6)
        );
    }
    // base 70 lies inside block 4: blocks 4 and 5 are a spill's
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 70),
        Ok(StepWrite::Cut { to: 70, past: 2 })
    );
    table(&mut host).truncate(0, 70).expect("the device's cut");
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 70),
        Ok(StepWrite::Ready)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert!(
        on_card(&mut host, 0, 4),
        "the block the step writes was renamed to the store"
    );
    assert!(!on_card(&mut host, 0, 3), "a block below the base stayed");
    assert_eq!(host.pool.table.store_held(), 4);
}

/// **The word beside a refused queue and a chained pass**: an enqueue the queue refuses leaves no
/// plan in the table and no job (the fill's card block is free again), and beside a chained pass
/// the word waits and starts nothing.
///
/// **Mutation caught (run):** a job started beside a chained pass.
#[test]
fn write_roads_a_refused_enqueue_leaves_no_plan_and_a_chain_starts_nothing() {
    let mut host = host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 4, 4);
    table(&mut host).truncate(0, 40).expect("the device's cut");
    let free = host.pool.table.free_blocks();
    host.queue.refuse_enqueue = true;
    assert!(SeatPool::write_ready_before_step(&mut host, 0, 40).is_err());
    assert_eq!(
        (host.pool.spill_jobs.len(), host.pool.table.free_blocks()),
        (0, free),
        "a refused enqueue kept its plan"
    );
    assert_eq!(table(&mut host).fill_planned_of(0, 2), Ok(false));
    host.queue.refuse_enqueue = false;
    host.compute.chained = 1;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert!(
        host.pool.spill_jobs.is_empty(),
        "a job beside a chained pass"
    );
    host.compute.chained = 0;
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert_eq!(host.pool.spill_jobs.len(), 1);
}

/// **A full card whose seat's block below the base has a landed write-through copy fills in the same
/// word** (the review of 164b75071, its Medium 3): seat 0's blocks 0 and 1 are on the card with their
/// copies landed and block 2, where its step begins, is in the store; the card has no free block.
/// The spill for the fill's card block commits a landed copy, starting no job, and the word plans the
/// fill on the block it freed at once: one job toward the card, cause `write`.
///
/// **Mutation caught:** the step answered in flight for a commit that left nothing in flight (no job
/// started, the fill only at the next word).
#[test]
fn write_roads_a_landed_copy_frees_the_fills_block_in_the_word() {
    let mut host = crate::spill_roads_tests::host_over(
        256,
        16,
        48,
        [3, 0, 0, 0],
        Some(SpillRoad::CopyQueueJobs),
    );
    spill(&mut host, 0, 3, 3);
    for block in 0..2 {
        let fill = table(&mut host)
            .plan_fill_for_write(0, block)
            .expect("planned back");
        table(&mut host)
            .commit_fill(fill)
            .expect("back on the card");
    }
    assert!(on_card(&mut host, 0, 0) && on_card(&mut host, 0, 1) && !on_card(&mut host, 0, 2));
    let handle = {
        let table = table(&mut host);
        table.spill_frozen_blocks();
        table.share(0, 2).expect("a handle")
    };
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(pool.start_write_through(&mut device, &handle, 0), Ok(2));
    }
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("landed");
    let free = host.pool.table.free_blocks();
    table(&mut host)
        .map_through(1, free * 16)
        .expect("the card's free blocks");
    assert_eq!(host.pool.table.free_blocks(), 0);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    assert_eq!(
        host.pool
            .spill_jobs
            .get(0)
            .map(|job| (job.cause(), job.blocks())),
        Some((SpillCause::Write, 1)),
        "the fill planned in the word"
    );
    assert_eq!(
        host.queue.jobs.iter().last().map(CardJob::way),
        Some(JobWay::Card(Some(CopyDirection::In)))
    );
    land(&mut host);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(on_card(&mut host, 0, 2));
}
