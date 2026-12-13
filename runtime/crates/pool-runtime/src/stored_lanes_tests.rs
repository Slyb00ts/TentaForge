// =============================================================================
// File: stored_lanes_tests.rs
// Description: Host tests of the stored parts kept on the card (ADR-0069 amendment of 2026-12-13): a copy's card part
//              inside the map, the landing's copies, and a landing behind a spill still in flight at the prompt's end on
//              one copy queue that runs in submission order.
// Example: cargo test -p tenta-pool-runtime stored_lanes
// =============================================================================

use super::{LaneLanding, StoredLanes};
use crate::transfer::CopyDirection;
use crate::*;
use std::time::Duration;

/// Card blocks of the test pool; store ids from here.
const RESIDENT: u32 = 4;
/// Store slots of the test pool.
const SLOTS: u32 = 8;
/// A part's bytes: one value a block.
const PART: u64 = 8;

/// **One card's memory and its one copy queue, run in submission order**: a value a card block, a store slot and a
/// card copy of a store slot's part. A submission resolves its places at submission, as a device does (the card's part
/// read from the map then), and runs when the test completes it; `full_out` answers `Full` to a submission toward the
/// host, so a job going that way waits while one going toward the card is fed.
struct OneQueue {
    lanes: StoredLanes,
    card: Vec<u64>,
    store: Vec<u64>,
    card_parts: Vec<u64>,
    /// Each submission's resolved moves `(to, from)`, in order.
    submitted: Vec<Vec<(Place, Place)>>,
    completed: usize,
    full_out: bool,
}

#[derive(Clone, Copy, Debug)]
enum Place {
    Card(usize),
    Store(usize),
    CardPart(usize),
}

impl OneQueue {
    fn new(lanes: StoredLanes) -> Self {
        Self {
            lanes,
            card: (0..RESIDENT).map(|block| 100 + u64::from(block)).collect(),
            store: vec![0; SLOTS as usize],
            card_parts: vec![0; SLOTS as usize],
            submitted: Vec::new(),
            completed: 0,
            full_out: false,
        }
    }

    fn place(block: u32) -> Place {
        if block < RESIDENT {
            Place::Card(block as usize)
        } else {
            Place::Store((block - RESIDENT) as usize)
        }
    }

    fn read(&self, place: Place) -> u64 {
        match place {
            Place::Card(at) => self.card[at],
            Place::Store(at) => self.store[at],
            Place::CardPart(at) => self.card_parts[at],
        }
    }

    fn write(&mut self, place: Place, value: u64) {
        match place {
            Place::Card(at) => self.card[at] = value,
            Place::Store(at) => self.store[at] = value,
            Place::CardPart(at) => self.card_parts[at] = value,
        }
    }

    /// Runs every submission up to `count` in order.
    fn run_to(&mut self, count: usize) {
        while self.completed < count.min(self.submitted.len()) {
            for (to, from) in self.submitted[self.completed].clone() {
                let value = self.read(from);
                self.write(to, value);
            }
            self.completed += 1;
        }
    }
}

fn block_of(place: Loc) -> u32 {
    match place {
        Loc::Block { block, offset, .. } => block + (offset / PART) as u32,
        _ => panic!("the test names blocks alone"),
    }
}

impl DeviceErrors for OneQueue {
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

impl Resolve for OneQueue {
    fn pieces(&self, _arena: ArenaId, _first: u32, _count: u32) -> Vec<(DeviceAddr, u64)> {
        Vec::new()
    }

    fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
        None
    }
}

impl CopyQueue for OneQueue {
    fn copy_bytes_most(&self) -> u64 {
        1 << 20
    }

    fn copies_a_submission(&self) -> usize {
        64
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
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
        let landing = copies.iter().all(StoredLanes::is_landing);
        if !landing && self.full_out {
            return Ok(Submitted::Full);
        }
        let mut moves = Vec::new();
        for copy in copies {
            let blocks = (copy.bytes / PART) as u32;
            let (from, to) = (block_of(copy.src), block_of(copy.dst));
            let card = self.lanes.card_part(copy.dst, copy.bytes);
            let card_blocks = card.map_or(0, |(_, _, bytes)| (bytes / PART) as u32);
            for index in 0..blocks {
                if !StoredLanes::is_landing(copy) {
                    moves.push((Self::place(to + index), Self::place(from + index)));
                }
                if index < card_blocks {
                    let slot = (to + index - RESIDENT) as usize;
                    moves.push((Place::CardPart(slot), Self::place(from + index)));
                }
            }
            if StoredLanes::is_landing(copy) && card_blocks != blocks {
                return Err("a landing past the map".to_owned());
            }
        }
        self.submitted.push(moves);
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
        self.run_to(fence.0 as usize + 1);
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

impl JobQueue for OneQueue {
    fn job_refused(error: JobError<String>) -> String {
        format!("{error:?}")
    }

    fn lost(detail: String) -> String {
        detail
    }
}

/// A spill of card block `block` into store slot `slot`, arena 0's part.
fn spill(block: u32, slot: u32) -> Vec<CopyOp> {
    vec![CopyOp {
        dst: Loc::Block {
            arena: ArenaId(0),
            block: RESIDENT + slot,
            offset: 0,
        },
        src: Loc::Block {
            arena: ArenaId(0),
            block,
            offset: 0,
        },
        bytes: PART,
    }]
}

/// **A copy's card part is its prefix inside the map**, at the slot's own id; a copy into a card block, another arena,
/// or past the map has none, and a landing is a stored part copied onto itself, cut at the queue's bytes and where a
/// piece of the store ends.
///
/// **Mutation caught:** the card part read past the map, a landing run not cut at a piece's end.
#[test]
fn stored_lanes_a_copys_card_part_lies_inside_the_map() {
    let lanes = StoredLanes::new(2, 2, RESIDENT, PART);
    let part = |arena: u32, block: u32| Loc::Block {
        arena: ArenaId(arena),
        block,
        offset: 0,
    };
    assert_eq!(lanes.card_part(part(2, RESIDENT), PART), None);
    lanes.set_mapped(3);
    assert_eq!(
        lanes.card_part(part(3, RESIDENT + 1), 4 * PART),
        Some((ArenaId(3), u64::from(RESIDENT + 1) * PART, 2 * PART))
    );
    assert_eq!(lanes.card_part(part(1, RESIDENT), PART), None);
    assert_eq!(lanes.card_part(part(2, 1), PART), None);
    assert_eq!(lanes.card_part(part(2, RESIDENT + 3), PART), None);
    // slots 0..5 of two arenas, three slots a copy, a piece ending at slot 2
    let copies = lanes.landing_copies(
        (0, 5),
        3 * PART,
        |_, slot, count| if slot < 2 { 2 - slot } else { count },
    );
    let runs: Vec<(u32, u32, u64)> = copies
        .iter()
        .map(|copy| match copy.dst {
            Loc::Block { arena, block, .. } => (arena.0, block - RESIDENT, copy.bytes / PART),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(runs, vec![(2, 0, 2), (2, 2, 3), (3, 0, 2), (3, 2, 3)]);
    assert!(copies.iter().all(StoredLanes::is_landing));
}

/// **A landing behind spills still in flight at the prompt's end leaves the card's parts the store's**, whichever the
/// queue feeds first, and the reach rises only once it is done. Before the map, spill A is submitted (in flight, no card
/// copy of its own) and spill B waits unfed (the queue full toward the host). The prompt ends: the map is made, the
/// landing of the store's held slots is enqueued and fed at once (toward the card). The queue runs A, then the landing;
/// B is fed afterwards with the map made and writes its card copy itself. Every held slot's card copy then equals the
/// store's, and the reach covered no slot before the landing was done.
///
/// **Mutation caught:** the card part read from the landed reach instead of the map (B's card copy never written), the
/// reach raised at the landing's start.
#[test]
fn stored_lanes_a_landing_behind_a_spill_in_flight_at_the_prompts_end_leaves_the_stores_parts() {
    let lanes = StoredLanes::new(0, 1, RESIDENT, PART);
    let mut queue = OneQueue::new(lanes.clone());
    let mut jobs = CardJobs::default();
    jobs.enqueue(
        &mut queue,
        BatchAt::Elsewhere,
        JobKey::Engine(1),
        CopyDirection::Out,
        spill(0, 0),
        Vec::new(),
    )
    .expect("spill A");
    queue.full_out = true;
    jobs.enqueue(
        &mut queue,
        BatchAt::Elsewhere,
        JobKey::Engine(2),
        CopyDirection::Out,
        spill(1, 1),
        Vec::new(),
    )
    .expect("spill B");
    assert_eq!(queue.submitted.len(), 1, "A in flight, B unfed");
    // the prompt ends: the store holds slots 0 and 1 (one past its highest held slot is 2)
    let mut landing = LaneLanding::default();
    lanes.set_mapped(SLOTS);
    let (from, to) = landing.next(SLOTS, 2).expect("slots to land");
    assert_eq!((from, to), (0, 2));
    let copies = lanes.landing_copies((from, to), queue.copy_bytes_most(), |_, _, count| count);
    jobs.enqueue(
        &mut queue,
        BatchAt::Elsewhere,
        JobKey::Engine(3),
        CopyDirection::In,
        copies,
        Vec::new(),
    )
    .expect("the landing");
    landing.start(&lanes, 3, SLOTS, (from, to));
    assert_eq!(
        queue.submitted.len(),
        2,
        "the landing fed beside the waiting spill"
    );
    assert_eq!(landing.reach(RESIDENT), RESIDENT, "nothing landed yet");
    assert_eq!(landing.next(SLOTS, 2), None, "one landing at a time");
    queue.run_to(2);
    queue.full_out = false;
    jobs.advance(&mut queue, BatchAt::Elsewhere);
    assert_eq!(queue.submitted.len(), 3, "B fed after the map");
    queue.run_to(3);
    jobs.advance(&mut queue, BatchAt::Elsewhere);
    assert_eq!(
        jobs.job(JobKey::Engine(3)).map(|job| job.state),
        Some(JobState::Done)
    );
    landing.finish(&lanes);
    assert_eq!(landing.reach(RESIDENT), RESIDENT + SLOTS);
    assert_eq!(&queue.store[..2], &[100, 101]);
    assert_eq!(
        &queue.card_parts[..2],
        &queue.store[..2],
        "the card's parts are the store's"
    );
}

/// **A map past the store's held slots lands at once; a cut takes what landed past it**: nothing held past what landed
/// asks no job, and a landing that ended moving nothing lands nothing.
#[test]
fn stored_lanes_a_map_past_the_held_slots_lands_at_once() {
    let lanes = StoredLanes::new(0, 1, RESIDENT, PART);
    let mut landing = LaneLanding::default();
    assert_eq!(landing.next(4, 0), None);
    assert_eq!(landing.reach(RESIDENT), RESIDENT + 4);
    assert_eq!(landing.next(8, 6), Some((4, 6)));
    landing.start(&lanes, 9, 8, (4, 6));
    landing.cancel(&lanes);
    assert_eq!(landing.landed(), 4);
    landing.cut(2);
    assert_eq!(landing.reach(RESIDENT), RESIDENT + 2);
}

/// **A synchronous spill into a slot the landing in flight covers waits for it** (the review's High of 2026-12-13): the
/// store held slots 0 and 2 at the prompt's end and slot 1 is a free hole below its extent, so the landing covers slots
/// 0..3. A synchronous spill (the compute stream's, outside the job table) of card block 3 into the hole is covered and
/// one into slot 5 is not; the covered one waits for the landing, which then names no slot, and the card's parts end as
/// the store's.
///
/// **Mutations caught:** the cover read past its end or before its start (slot 5 covered, or slot 0 not), the cover
/// left standing once the landing is done.
#[test]
fn stored_lanes_a_synchronous_spill_into_a_slot_the_landing_covers_waits_for_it() {
    let lanes = StoredLanes::new(0, 1, RESIDENT, PART);
    let mut queue = OneQueue::new(lanes.clone());
    let mut jobs = CardJobs::default();
    (queue.store[0], queue.store[1], queue.store[2]) = (7, 5, 9);
    lanes.set_mapped(SLOTS);
    let mut landing = LaneLanding::default();
    let (from, to) = landing.next(SLOTS, 3).expect("slots to land");
    let copies = lanes.landing_copies((from, to), queue.copy_bytes_most(), |_, _, count| count);
    jobs.enqueue(
        &mut queue,
        BatchAt::Elsewhere,
        JobKey::Engine(1),
        CopyDirection::In,
        copies,
        Vec::new(),
    )
    .expect("the landing");
    landing.start(&lanes, 1, SLOTS, (from, to));
    let covers = |slot| lanes.landing_covers(spill(3, slot)[0].dst, PART);
    assert!(
        covers(0) && covers(1) && covers(2),
        "the landing covers slots 0..3"
    );
    assert!(!covers(3) && !covers(5), "a slot past it is not covered");
    assert!(
        !lanes.landing_covers(spill(3, 1)[0].src, PART),
        "a card block is no stored slot"
    );
    // the covered spill waits for the landing first
    queue.run_to(1);
    jobs.advance(&mut queue, BatchAt::Elsewhere);
    assert_eq!(
        jobs.job(JobKey::Engine(1)).map(|job| job.state),
        Some(JobState::Done)
    );
    landing.finish(&lanes);
    assert!(!covers(1), "a landing done covers nothing");
    // then it writes the store and, inside the map, the card's copy
    let value = queue.card[3];
    (queue.store[1], queue.card_parts[1]) = (value, value);
    assert_eq!(&queue.card_parts[..3], &queue.store[..3]);
    assert_eq!(landing.reach(RESIDENT), RESIDENT + SLOTS);
}
