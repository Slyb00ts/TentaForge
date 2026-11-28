// =============================================================================
// File: host_copy_tests.rs
// Description: Scripted tests of the host copy thread queue (host_copy.rs): submissions ordered and fenced in order, the card's count over two queues, a copy the places refuse or a panic failing the queue and skipping what follows, a queue lost with a copy running, a fill read ahead off the caller's thread, refusals with nothing queued, and the shared job table over it.
// Example: cargo test -p tenta-pool-runtime host_copy
// =============================================================================

use super::*;
use crate::jobs::{JobKey, JobState, JobWay, Jobs};
use crate::place::ArenaId;
use std::cell::Cell;
use std::io::Write;

pub(crate) const BASE: u64 = 0x10_000;
pub(crate) const PLACE_BYTES: u64 = 256;
const PLACES: u64 = 64;
pub(crate) const WAIT: Duration = Duration::from_secs(10);

/// **The scripted memory**: one range of `PLACES` blocks at `BASE`, a gate every copy waits at while
/// it is closed (counting the copies that entered it), and an address a copy to fails or panics.
#[derive(Default)]
pub(crate) struct Memory {
    bytes: Mutex<Vec<u8>>,
    gate: Mutex<(bool, usize)>,
    turned: Condvar,
    fail_at: Option<u64>,
    panic_at: Option<u64>,
}

impl Memory {
    pub(crate) fn new() -> Self {
        Self {
            bytes: Mutex::new(vec![0; (PLACE_BYTES * PLACES) as usize]),
            gate: Mutex::new((true, 0)),
            ..Self::default()
        }
    }

    fn closed() -> Self {
        let memory = Self::new();
        memory.gate.lock().expect("gate").0 = false;
        memory
    }

    fn open(&self) {
        self.gate.lock().expect("gate").0 = true;
        self.turned.notify_all();
    }

    fn entered(&self) -> usize {
        self.gate.lock().expect("gate").1
    }

    fn wait_entered(&self, copies: usize) {
        let mut gate = self.gate.lock().expect("gate");
        let until = Instant::now() + WAIT;
        while gate.1 < copies {
            assert!(Instant::now() < until, "the copy never entered");
            gate = self.turned.wait_timeout(gate, WAIT).expect("gate").0;
        }
    }

    pub(crate) fn block(&self, block: u64) -> Vec<u8> {
        let bytes = self.bytes.lock().expect("bytes");
        bytes[(block * PLACE_BYTES) as usize..((block + 1) * PLACE_BYTES) as usize].to_vec()
    }

    pub(crate) fn set(&self, block: u64, value: u8) {
        let mut bytes = self.bytes.lock().expect("bytes");
        bytes[(block * PLACE_BYTES) as usize..((block + 1) * PLACE_BYTES) as usize].fill(value);
    }

    fn offset(&self, at: DeviceAddr, bytes: u64) -> Option<usize> {
        (at.0 >= BASE && at.0 + bytes <= BASE + PLACE_BYTES * PLACES)
            .then(|| (at.0 - BASE) as usize)
    }
}

impl HostPlaces for Memory {
    fn holds(&self, at: DeviceAddr, bytes: u64) -> bool {
        self.offset(at, bytes).is_some()
    }

    fn copy(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()> {
        {
            let mut gate = self.gate.lock().expect("gate");
            gate.1 += 1;
            self.turned.notify_all();
            while !gate.0 {
                gate = self.turned.wait(gate).expect("gate");
            }
        }
        assert_ne!(Some(dst.0), self.panic_at, "the scripted panic");
        if Some(dst.0) == self.fail_at {
            return Err(io::Error::other("the scripted refusal"));
        }
        let (Some(to), Some(from)) = (self.offset(dst, bytes), self.offset(src, bytes)) else {
            return Err(io::Error::other("not held"));
        };
        self.bytes
            .lock()
            .expect("bytes")
            .copy_within(from..from + bytes as usize, to);
        Ok(())
    }

    fn read_with(
        &self,
        src: DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(at) = self.offset(src, bytes) else {
            return Err(io::Error::other("not held"));
        };
        read(&self.bytes.lock().expect("bytes")[at..at + bytes as usize])
    }

    fn write_with(
        &self,
        dst: DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(at) = self.offset(dst, bytes) else {
            return Err(io::Error::other("not held"));
        };
        write(&mut self.bytes.lock().expect("bytes")[at..at + bytes as usize])
    }
}

/// The scripted device: block `b` of any arena at `BASE + b x PLACE_BYTES`, a raw address as itself.
#[derive(Default)]
pub(crate) struct ScriptedDevice {
    finished: Cell<usize>,
}

impl Resolve for ScriptedDevice {
    fn pieces(&self, _arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        if u64::from(first) + u64::from(count) > PLACES {
            return Vec::new();
        }
        vec![(
            DeviceAddr(BASE + u64::from(first) * PLACE_BYTES),
            u64::from(count) * PLACE_BYTES,
        )]
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match place {
            Loc::Block { block, offset, .. } => {
                Some(DeviceAddr(BASE + u64::from(block) * PLACE_BYTES + offset))
            }
            _ => None,
        }
    }
}

impl DeviceErrors for ScriptedDevice {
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

impl HostCopyDevice for ScriptedDevice {
    fn finish_compute(&mut self) -> Result<(), String> {
        self.finished.set(self.finished.get() + 1);
        Ok(())
    }

    fn job_refused(error: JobError<String>) -> String {
        error.to_string()
    }

    fn lost(detail: String) -> String {
        detail
    }
}

/// **Opens the gate when dropped**: declared after the queues, so a failing assertion's unwind opens
/// the gate before a queue's drop joins a thread a closed gate holds.
struct Opens<'a>(&'a Memory);

impl Drop for Opens<'_> {
    fn drop(&mut self) {
        self.0.open();
    }
}

fn start(memory: &Arc<Memory>, card: &HostCopyCard) -> HostCopyQueue<ScriptedDevice> {
    let places: Arc<dyn HostPlaces> = Arc::clone(memory) as Arc<dyn HostPlaces>;
    HostCopyQueue::start(
        ScriptedDevice::default(),
        places,
        HostCopyLimits {
            copies_a_submission: 4,
            copy_bytes_most: PLACE_BYTES,
            ..HostCopyLimits::default()
        },
        card,
    )
    .expect("the thread")
}

pub(crate) fn block(block: u32) -> Loc {
    Loc::Block {
        arena: ArenaId(0),
        block,
        offset: 0,
    }
}

pub(crate) fn copy(from: u32, to: u32) -> CopyOp {
    CopyOp {
        dst: block(to),
        src: block(from),
        bytes: PLACE_BYTES,
    }
}

pub(crate) fn fence(submitted: Submitted) -> Fence {
    match submitted {
        Submitted::At(fence) => fence,
        other => panic!("submitted {other:?}"),
    }
}

/// Waits until the card holds `held` batches (the thread gives a skipped batch's slot back too).
fn settle(card: &HostCopyCard, held: usize) {
    let until = Instant::now() + WAIT;
    while card.held() != held {
        assert!(
            Instant::now() < until,
            "the card still holds {}",
            card.held()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// **Successive submissions are ordered, one call's copies all land, fences complete in order.**
///
/// **Mutation.** Run each submission on a thread of its own, or the copies of a batch only up to its
/// first; complete a fence before its batch ran; answer `Done` for a fence past the last done: this
/// fails.
#[test]
fn successive_submissions_are_ordered_and_their_fences_complete_in_order() {
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(8);
    let mut queue = start(&memory, &card);
    memory.set(0, 7);
    let first = fence(
        queue
            .try_submit(&[copy(0, 1), copy(0, 2)])
            .expect("submitted"),
    );
    let second = fence(
        queue
            .try_submit(&[copy(1, 3), copy(2, 4)])
            .expect("submitted"),
    );
    assert_eq!((first, second), (Fence(1), Fence(2)));
    queue.wait(second, WAIT).expect("the second batch");
    assert_eq!(
        queue.poll(first),
        FenceState::Done,
        "completing 2 completed 1"
    );
    for block in 1..=4 {
        assert_eq!(
            memory.block(block),
            vec![7; PLACE_BYTES as usize],
            "block {block}"
        );
    }
    assert_eq!(
        queue.poll(Fence(3)),
        FenceState::Pending,
        "a fence never handed out"
    );
    settle(&card, 0);
    assert_eq!(
        queue.lose(),
        Failure::MoveFailed,
        "lost idle: nothing writes"
    );
}

/// **The card's count is over every queue of the device**: two queues on one card of two slots;
/// a third batch is `Full` with nothing queued on either queue, every queue reads the card's count,
/// and once the batches land the other queue's first submission takes fence 1.
///
/// **Mutation.** Count a queue's own batches alone; claim a slot and keep it on `Full`; give the
/// slot back before the batch ran: this fails.
#[test]
fn the_cards_count_holds_every_queue_of_the_device() {
    let memory = Arc::new(Memory::closed());
    let card = HostCopyCard::new(2);
    let (mut one, mut two) = (start(&memory, &card), start(&memory, &card));
    let _opens = Opens(&memory);
    memory.set(0, 3);
    let first = fence(one.try_submit(&[copy(0, 1)]).expect("submitted"));
    let second = fence(one.try_submit(&[copy(1, 2)]).expect("submitted"));
    assert_eq!(card.held(), 2);
    assert_eq!(two.try_submit(&[copy(0, 5)]), Ok(Submitted::Full));
    assert_eq!(one.try_submit(&[copy(0, 6)]), Ok(Submitted::Full));
    assert_eq!(
        (one.batches_held_on_card(), two.batches_held_on_card()),
        (2, 2)
    );
    assert_eq!(one.batches_in_flight(), Some(2));
    assert_eq!(one.poll(first), FenceState::Pending);
    memory.open();
    one.wait(second, WAIT).expect("both batches");
    assert_eq!(
        memory.block(2),
        vec![3; PLACE_BYTES as usize],
        "the second read the first's"
    );
    settle(&card, 0);
    assert_eq!(
        two.try_submit(&[copy(0, 5)]),
        Ok(Submitted::At(Fence(1))),
        "the full answer queued nothing"
    );
    assert_eq!(
        memory.block(6),
        vec![0; PLACE_BYTES as usize],
        "never queued"
    );
}

/// **A copy the places refuse, or one that panics, fails the queue**: its fence and every later one
/// answer `Failed`, the later batch writes nothing, every slot comes back, the loss is certain
/// (`MoveFailed`), the staging still settles, and the queue refuses what follows.
///
/// **Mutation.** Run the batches after a failure; complete the failed fence; answer `DeviceLost` for
/// an idle thread; leak the skipped batch's slot; let a panic end the thread with its slots held:
/// this fails.
#[test]
fn a_failed_copy_fails_the_queue_and_skips_what_follows() {
    for panics in [false, true] {
        let mut memory = Memory::new();
        let bad = BASE + 9 * PLACE_BYTES;
        if panics {
            memory.panic_at = Some(bad);
        } else {
            memory.fail_at = Some(bad);
        }
        let memory = Arc::new(memory);
        let card = HostCopyCard::new(8);
        let mut queue = start(&memory, &card);
        memory.set(0, 5);
        let failed = fence(queue.try_submit(&[copy(0, 9)]).expect("submitted"));
        let after = fence(queue.try_submit(&[copy(0, 10)]).expect("submitted"));
        let refused = queue.wait(after, WAIT).expect_err("the queue failed");
        assert!(refused.contains("host_copy"), "panics {panics}: {refused}");
        assert_eq!(queue.poll(failed), FenceState::Failed(Failure::MoveFailed));
        assert_eq!(queue.poll(after), FenceState::Failed(Failure::MoveFailed));
        settle(&card, 0);
        assert_eq!(
            memory.block(10),
            vec![0; PLACE_BYTES as usize],
            "panics {panics}"
        );
        assert_eq!(queue.lose(), Failure::MoveFailed, "panics {panics}");
        assert_eq!(queue.settle_staging(), Ok(()));
        assert!(queue.try_submit(&[copy(0, 11)]).is_err(), "given up");
    }
}

/// **A queue lost with a copy running is lost uncertainly**: `DeviceLost`, the staging refused now
/// and at every later call, nothing more submitted, and the batch queued behind the running one never
/// runs once the copy ends; lost again it answers the same.
///
/// **Mutation.** Answer `MoveFailed` whatever runs; let the thread run what was queued after the
/// cancel; settle the staging after `DeviceLost`: this fails.
#[test]
fn a_queue_lost_with_a_copy_running_is_device_lost() {
    let memory = Arc::new(Memory::closed());
    let card = HostCopyCard::new(8);
    let mut queue = start(&memory, &card);
    let _opens = Opens(&memory);
    memory.set(0, 9);
    let running = fence(queue.try_submit(&[copy(0, 1)]).expect("submitted"));
    let behind = fence(queue.try_submit(&[copy(0, 2)]).expect("submitted"));
    memory.wait_entered(1);
    assert_eq!(queue.lose(), Failure::DeviceLost);
    assert!(queue.settle_staging().is_err());
    assert!(queue.settle_staging().is_err(), "at every later call");
    assert!(queue.try_submit(&[copy(0, 3)]).is_err());
    memory.open();
    settle(&card, 0);
    assert_eq!(memory.entered(), 1, "the batch behind never ran");
    assert_eq!(memory.block(2), vec![0; PLACE_BYTES as usize]);
    assert_eq!(
        memory.block(1),
        vec![9; PLACE_BYTES as usize],
        "the running copy ended"
    );
    assert_eq!(queue.poll(behind), FenceState::Failed(Failure::MoveFailed));
    assert_ne!(queue.poll(running), FenceState::Pending);
    assert_eq!(queue.lose(), Failure::DeviceLost, "lost again: the same");
}

/// **A fill is read ahead off the caller's thread**: a disk read into a slot submitted, the caller
/// goes on while it waits (its fence pending), and the slot holds the file's bytes once it is done;
/// a read that fails fails its fill alone (its fence done, its error taken once) and the queue goes
/// on; a fill to memory the device does not hold is refused with nothing queued.
///
/// **Mutation.** Run the fill on the caller's thread; fail the queue on a fill's own error; drop the
/// fill's error; queue a fill to a place not held: this fails.
#[test]
fn a_fill_is_read_ahead_off_the_callers_thread() {
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(8);
    let mut queue = start(&memory, &card);
    let path = std::env::temp_dir().join(format!(
        "tenta-host-copy-{}-{:?}.bin",
        std::process::id(),
        std::thread::current().id()
    ));
    let content: Vec<u8> = (0..PLACE_BYTES).map(|byte| byte as u8).collect();
    std::fs::File::create(&path)
        .and_then(|mut file| file.write_all(&content))
        .expect("the file");

    let (release, released) = std::sync::mpsc::channel::<()>();
    let reading = path.clone();
    let read: Fill = Box::new(move |slot| {
        released.recv().map_err(io::Error::other)?;
        std::io::Read::read_exact(&mut std::fs::File::open(&reading)?, slot)
    });
    let ahead = fence(
        queue
            .submit_fill(block(20), PLACE_BYTES, read)
            .expect("submitted"),
    );
    assert_eq!(queue.poll(ahead), FenceState::Pending, "the caller went on");
    release.send(()).expect("released");
    queue.wait(ahead, WAIT).expect("the read");
    assert_eq!(memory.block(20), content);
    assert!(queue.take_fill_error(ahead).is_none());

    let short: Fill = {
        let reading = path.clone();
        Box::new(move |slot: &mut [u8]| {
            let mut wider = vec![0; slot.len() * 2];
            std::io::Read::read_exact(&mut std::fs::File::open(&reading)?, &mut wider)
        })
    };
    let failed = fence(
        queue
            .submit_fill(block(21), PLACE_BYTES * 2, short)
            .expect("submitted"),
    );
    let after = fence(queue.try_submit(&[copy(20, 23)]).expect("submitted"));
    queue.wait(after, WAIT).expect("the queue went on");
    assert_eq!(queue.poll(failed), FenceState::Done);
    let error = queue.take_fill_error(failed).expect("the read's error");
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert!(queue.take_fill_error(failed).is_none(), "taken once");
    assert_eq!(memory.block(23), content);

    let nothing: Fill = Box::new(|_| Ok(()));
    assert!(queue.submit_fill(block(70), PLACE_BYTES, nothing).is_err());
    settle(&card, 0);
    assert_eq!(
        queue.try_submit(&[copy(20, 24)]).map(fence),
        Ok(Fence(4)),
        "the refused fill took no fence"
    );
    let _ = std::fs::remove_file(path);
}

/// **A submission the queue cannot take is refused with nothing queued**: more copies than a
/// submission carries, a copy past the most bytes, a place the device does not resolve, a range the
/// memory does not hold; an empty one is done at once.
///
/// **Mutation.** Queue the copies resolved before the refusal; skip the holding check; take a fence
/// for a refusal: this fails.
#[test]
fn a_submission_the_queue_cannot_take_is_refused_with_nothing_queued() {
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(8);
    let mut queue = start(&memory, &card);
    memory.set(0, 1);
    let unresolved = CopyOp {
        dst: Loc::Region {
            region: crate::place::HostRegionId(1),
            offset: 0,
        },
        ..copy(0, 1)
    };
    let past = CopyOp {
        dst: Loc::Block {
            arena: ArenaId(0),
            block: PLACES as u32 - 1,
            offset: PLACE_BYTES - 8,
        },
        ..copy(0, 1)
    };
    let wide = CopyOp {
        bytes: PLACE_BYTES + 1,
        ..copy(0, 1)
    };
    for refused in [
        vec![copy(0, 1); 5],
        vec![copy(0, 2), wide],
        vec![copy(0, 3), unresolved],
        vec![copy(0, 4), past],
    ] {
        assert!(queue.try_submit(&refused).is_err(), "{refused:?}");
        assert_eq!(card.held(), 0);
    }
    assert_eq!(queue.try_submit(&[]), Ok(Submitted::Done));
    let first = fence(queue.try_submit(&[copy(0, 5)]).expect("submitted"));
    assert_eq!(first, Fence(1), "no refusal took a fence");
    queue.wait(first, WAIT).expect("landed");
    for block in 1..=4 {
        assert_eq!(
            memory.block(block),
            vec![0; PLACE_BYTES as usize],
            "block {block}"
        );
    }
    assert_eq!(queue.after_compute(), Ok(()));
    assert_eq!(
        queue.device().finished.get(),
        1,
        "the device finished its compute"
    );
}

/// **The shared job table runs over the queue unchanged**: a job of six copies fed in batches of the
/// queue's four, drained to its end, every copy landed and its bytes counted.
///
/// **Mutation.** Answer `Done` for a batch still queued: the bytes or the order fail.
#[test]
fn the_shared_job_table_runs_over_it() {
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(2);
    let mut queue = start(&memory, &card);
    memory.set(0, 4);
    let copies = vec![
        copy(0, 1),
        copy(0, 2),
        copy(0, 3),
        copy(0, 4),
        copy(0, 5),
        copy(0, 6),
    ];
    let mut jobs = Jobs::default();
    jobs.add::<String>(JobKey::Host(1), Some(CopyDirection::In), copies, Vec::new())
        .expect("added");
    jobs.drain(&mut queue, None).expect("drained");
    let progress = jobs.get(JobKey::Host(1)).expect("the job").progress();
    assert_eq!(progress.state, JobState::Done);
    assert_eq!(progress.bytes_moved, 6 * PLACE_BYTES);
    for block in 1..=6 {
        assert_eq!(
            memory.block(block),
            vec![4; PLACE_BYTES as usize],
            "block {block}"
        );
    }
}

/// The disk tier of the scripted device: block ids `[1000, 1016)`, one arena of `PLACE_BYTES` blocks.
fn disk() -> Arc<KvDisk> {
    Arc::new(
        KvDisk::create(
            &std::env::temp_dir(),
            crate::KvDiskGeometry {
                first: 1000,
                slots: 16,
                block_bytes: vec![PLACE_BYTES],
            },
        )
        .and_then(KvDisk::sealed)
        .expect("the disk tier"),
    )
}

/// **A spill job's moves to the disk tier and a fill's moves back are jobs of the card's one
/// table over the queue** (ADR-0069's B2): the one expansion cuts a run of card blocks to a run of
/// disk slots through the queue's own pieces, the copy thread seals and writes them, the fill opens
/// them into other card blocks, and a relocation's order waits the job whose touches name the disk
/// slots. A copy between two disk blocks is refused with nothing queued.
///
/// **Mutation.** Answer a disk block through the device's resolve, drop the disk side of
/// `try_submit`, or leave the disk run out of `pieces`: this fails.
#[test]
fn a_spill_to_the_disk_tier_and_its_fill_back_are_jobs_of_the_cards_table() {
    use crate::spill_roads::SpillQueue;
    use crate::views::BlockMoveOrder;
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(2);
    let disk = disk();
    let mut queue = start(&memory, &card).with_disk(Arc::clone(&disk));
    for block in 3..6 {
        memory.set(block, 40 + block as u8);
    }
    let arenas = [ArenaId(0)];
    // card blocks 3, 4, 5 to disk slots 2, 3, 4: one run, cut at the queue's most bytes
    let spill = crate::expand_moves(
        &[(3, 1002), (4, 1003), (5, 1004)],
        &arenas,
        &queue,
        queue.copy_bytes_most(),
    )
    .expect("expanded");
    assert_eq!(spill.copies.len(), 3);
    let on_disk = spill
        .touches
        .iter()
        .filter(|(start, _)| start.0 & DISK_SPACE != 0)
        .count();
    assert_eq!(on_disk, 1, "the disk run is one piece: {:?}", spill.touches);
    let mut jobs = crate::CardJobs::default();
    let deadline = || Instant::now() + WAIT;
    {
        let mut lent = jobs.lent(&mut queue);
        lent.enqueue_engine_job(
            1,
            JobWay::Card(Some(CopyDirection::Out)),
            spill.copies,
            spill.touches.clone(),
        )
        .expect("enqueued");
        let landed = lent.wait_engine_job(1, deadline()).expect("the job");
        assert_eq!(landed.state, JobState::Done);
        assert_eq!(landed.bytes_moved, 3 * PLACE_BYTES);
        // a move of the disk slots is ordered behind the job that wrote them (it has landed)
        lent.order_before_block_moves(&spill.touches)
            .expect("ordered");
        assert!(lent.retire_engine_job(1).is_some() && lent.jobs_idle());
    }
    let mut read = vec![0_u8; 3 * PLACE_BYTES as usize];
    disk.read(ArenaId(0), 1002, 0, &mut read)
        .expect("read back");
    for (index, block) in read.chunks(PLACE_BYTES as usize).enumerate() {
        assert_eq!(block, vec![43 + index as u8; PLACE_BYTES as usize]);
    }
    // the fill back, into card blocks 10, 11, 12
    let fill = crate::expand_moves(
        &[(1002, 10), (1003, 11), (1004, 12)],
        &arenas,
        &queue,
        queue.copy_bytes_most(),
    )
    .expect("expanded");
    {
        let mut lent = jobs.lent(&mut queue);
        lent.enqueue_engine_job(
            2,
            JobWay::Card(Some(CopyDirection::In)),
            fill.copies,
            fill.touches,
        )
        .expect("enqueued");
        let landed = lent.wait_engine_job(2, deadline()).expect("the job");
        assert_eq!(landed.state, JobState::Done);
        let _ = lent.retire_engine_job(2);
    }
    for block in 10..13 {
        assert_eq!(
            memory.block(block),
            vec![33 + block as u8; PLACE_BYTES as usize],
            "block {block}"
        );
    }
    // a run that begins in the device's memory and goes on into the tier (ids 62, 63 are the
    // device's last, 1000 is not next to them here, so name the run by an offset past block 999:
    // the copy lands in the block its offset reaches, never in the device's memory past its place)
    memory.set(20, 77);
    let lands = fence(
        queue
            .try_submit(&[CopyOp {
                dst: Loc::Block {
                    arena: ArenaId(0),
                    block: 999,
                    offset: 7 * PLACE_BYTES,
                },
                src: block(20),
                bytes: PLACE_BYTES,
            }])
            .expect("submitted"),
    );
    queue.wait(lands, WAIT).expect("landed");
    let mut landed = vec![0_u8; PLACE_BYTES as usize];
    disk.read(ArenaId(0), 1006, 0, &mut landed).expect("slot 6");
    assert_eq!(landed, vec![77; PLACE_BYTES as usize]);
    let across = queue
        .try_submit(&[CopyOp {
            dst: Loc::Block {
                arena: ArenaId(0),
                block: 998,
                offset: PLACE_BYTES + PLACE_BYTES / 2,
            },
            src: block(20),
            bytes: PLACE_BYTES,
        }])
        .expect_err("a copy across the tier's edge");
    assert!(
        across.contains("across the key/value disk tier's edge"),
        "{across}"
    );
    // disk to disk is no copy of this queue
    let refused = queue
        .try_submit(&[CopyOp {
            dst: block(1006),
            src: block(1002),
            bytes: PLACE_BYTES,
        }])
        .expect_err("refused");
    assert!(
        refused.contains("two blocks of the key/value disk tier"),
        "{refused}"
    );
    assert_eq!(card.held(), 0, "nothing queued");
}

/// **A disk block that does not open under its seal fails the queue**: a fill of a slot never
/// written fails its job, and every later submission is refused, as after a copy the places refuse.
#[test]
fn a_disk_block_that_does_not_open_fails_the_queue() {
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(2);
    let mut queue = start(&memory, &card).with_disk(disk());
    let fence = fence(
        queue
            .try_submit(&[CopyOp {
                dst: block(1),
                src: block(1001),
                bytes: PLACE_BYTES,
            }])
            .expect("submitted"),
    );
    let failed = queue.wait(fence, WAIT).expect_err("the fill failed");
    assert!(failed.contains("was never written"), "{failed}");
    assert!(matches!(queue.poll(fence), FenceState::Failed(_)));
}

const WIDE_BLOCK: u64 = 100_000;
const WIDE_SLOTS: u32 = 24;
const WIDE_BYTES: usize = 6_000_000;

/// **A wide scripted memory**: one range of `WIDE_BYTES` at `BASE`, the threads that borrowed it,
/// and an address whose borrow panics.
struct Wide {
    bytes: Mutex<Vec<u8>>,
    threads: Mutex<std::collections::HashSet<std::thread::ThreadId>>,
    panic_at: Option<u64>,
}

impl Wide {
    fn new(panic_at: Option<u64>) -> Self {
        Self {
            bytes: Mutex::new(vec![0; WIDE_BYTES]),
            threads: Mutex::new(std::collections::HashSet::new()),
            panic_at,
        }
    }

    fn range(&self, at: DeviceAddr, bytes: u64) -> Option<std::ops::Range<usize>> {
        let from = at.0.checked_sub(BASE)? as usize;
        let to = from.checked_add(bytes as usize)?;
        (to <= WIDE_BYTES).then_some(from..to)
    }

    fn borrowed(&self, at: DeviceAddr, bytes: u64) -> io::Result<std::ops::Range<usize>> {
        self.threads
            .lock()
            .expect("threads")
            .insert(std::thread::current().id());
        let range = self
            .range(at, bytes)
            .ok_or_else(|| io::Error::other("not held"))?;
        assert!(
            self.panic_at
                .is_none_or(|panic| !(at.0..at.0 + bytes).contains(&panic)),
            "the scripted panic"
        );
        Ok(range)
    }
}

impl HostPlaces for Wide {
    fn holds(&self, at: DeviceAddr, bytes: u64) -> bool {
        self.range(at, bytes).is_some()
    }

    fn copy(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()> {
        let (to, from) = (self.borrowed(dst, bytes)?, self.borrowed(src, bytes)?);
        self.bytes
            .lock()
            .expect("bytes")
            .copy_within(from, to.start);
        Ok(())
    }

    fn read_with(
        &self,
        src: DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let range = self.borrowed(src, bytes)?;
        // a copy of the range, so the pieces of one copy seal at once
        let from = self.bytes.lock().expect("bytes")[range].to_vec();
        read(&from)
    }

    fn write_with(
        &self,
        dst: DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let range = self.borrowed(dst, bytes)?;
        let mut to = vec![0; range.len()];
        write(&mut to)?;
        self.bytes.lock().expect("bytes")[range].copy_from_slice(&to);
        Ok(())
    }
}

/// The wide device's disk tier: block ids `[1000, 1024)` of one arena of `WIDE_BLOCK` bytes,
/// sealed or as the device holds them.
fn wide_disk_of(sealed: bool) -> Arc<KvDisk> {
    let disk = KvDisk::create(
        &std::env::temp_dir(),
        crate::KvDiskGeometry {
            first: 1000,
            slots: WIDE_SLOTS,
            block_bytes: vec![WIDE_BLOCK],
        },
    )
    .expect("the disk tier");
    Arc::new(if sealed {
        disk.sealed().expect("the seal")
    } else {
        disk
    })
}

/// The wide device's disk tier, sealed.
fn wide_disk() -> Arc<KvDisk> {
    wide_disk_of(true)
}

/// A queue over the wide memory and `disk`, a disk copy on `threads` threads.
fn wide_queue(wide: &Arc<Wide>, disk: &Arc<KvDisk>, threads: u32) -> HostCopyQueue<ScriptedDevice> {
    let places: Arc<dyn HostPlaces> = Arc::clone(wide) as Arc<dyn HostPlaces>;
    HostCopyQueue::start(
        ScriptedDevice::default(),
        places,
        HostCopyLimits::default(),
        &HostCopyCard::new(2),
    )
    .expect("the thread")
    .with_disk_on(Arc::clone(disk), threads)
}

/// `offset` bytes into the wide memory.
fn wide_at(offset: u64) -> Loc {
    Loc::Block {
        arena: ArenaId(0),
        block: 0,
        offset,
    }
}

fn wide_pattern(bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|index| (index % 251) as u8 ^ (index / 977) as u8)
        .collect()
}

/// **A copy of the disk tier is cut over the queue's hands and lands the copy's bytes**: a spill of
/// 24 blocks is sealed by several threads and opens whole, and a fill of a range that begins and
/// ends inside a block (pieces cut on the tier's grid, the first and the last a part of a block)
/// lands byte for byte where the copy named.
///
/// **Mutation.** A piece's memory address left at the copy's (`Step::part` adding nothing) or a
/// piece's offset the copy's: this fails. A queue of one thread: the count of threads fails. (A
/// cut off the block grid is the next test's: here it would show only where two seals of one
/// block met in time.)
#[test]
fn a_disk_copy_is_cut_over_the_hands_and_lands_the_copys_bytes() {
    // a sealed tier and one that holds the device's bytes as they are
    a_disk_copy_lands_over_the_hands(true);
    a_disk_copy_lands_over_the_hands(false);
}

fn a_disk_copy_lands_over_the_hands(sealed: bool) {
    let tier = u64::from(WIDE_SLOTS) * WIDE_BLOCK;
    let pattern = wide_pattern(tier as usize);
    let wide = Arc::new(Wide::new(None));
    wide.bytes.lock().expect("bytes")[..pattern.len()].copy_from_slice(&pattern);
    let disk = wide_disk_of(sealed);
    let mut queue = wide_queue(&wide, &disk, 4);
    // the spill: the memory's first 24 blocks to the tier, from 7 bytes inside its first block on
    let spilled = tier - 7;
    let to_disk = fence(
        queue
            .try_submit(&[CopyOp {
                dst: Loc::Block {
                    arena: ArenaId(0),
                    block: 1000,
                    offset: 7,
                },
                src: wide_at(7),
                bytes: spilled,
            }])
            .expect("submitted"),
    );
    queue.wait(to_disk, WAIT).expect("the spill landed");
    assert!(
        wide.threads.lock().expect("threads").len() > 1,
        "the spill ran on one thread"
    );
    let mut sealed = vec![0_u8; spilled as usize];
    disk.read(ArenaId(0), 1000, 7, &mut sealed)
        .expect("the tier opens");
    assert_eq!(sealed, pattern[7..], "the tier holds the spill's bytes");
    // the fill: a range from inside block 1001 to inside block 1016, to memory past the pattern
    let (from, bytes, to) = (WIDE_BLOCK + 30_000, 1_500_000_u64, 3_000_000_u64);
    wide.threads.lock().expect("threads").clear();
    let filled = fence(
        queue
            .try_submit(&[CopyOp {
                dst: wide_at(to),
                src: Loc::Block {
                    arena: ArenaId(0),
                    block: 1001,
                    offset: 30_000,
                },
                bytes,
            }])
            .expect("submitted"),
    );
    queue.wait(filled, WAIT).expect("the fill landed");
    assert!(
        wide.threads.lock().expect("threads").len() > 1,
        "the fill ran on one thread"
    );
    let memory = wide.bytes.lock().expect("bytes");
    assert_eq!(
        memory[to as usize..(to + bytes) as usize],
        pattern[from as usize..(from + bytes) as usize],
        "the fill landed other bytes"
    );
    assert!(
        memory[(to + bytes) as usize..]
            .iter()
            .all(|byte| *byte == 0)
            && memory[tier as usize..to as usize]
                .iter()
                .all(|byte| *byte == 0),
        "the fill wrote outside its range"
    );
    drop(memory);
    // a memory copy beside the tier's (a streamed step's card blocks into the window): cut too
    wide.threads.lock().expect("threads").clear();
    let (from, bytes, to) = (1_000_u64, 1_200_000_u64, 4_600_000_u64);
    let copied = fence(
        queue
            .try_submit(&[CopyOp {
                dst: wide_at(to),
                src: wide_at(from),
                bytes,
            }])
            .expect("submitted"),
    );
    queue.wait(copied, WAIT).expect("the copy landed");
    assert!(
        wide.threads.lock().expect("threads").len() > 1,
        "the memory copy ran on one thread"
    );
    let memory = wide.bytes.lock().expect("bytes");
    assert_eq!(
        memory[to as usize..(to + bytes) as usize],
        pattern[from as usize..(from + bytes) as usize],
        "the memory copy landed other bytes"
    );
}

/// **The pieces of a disk copy are the copy's bytes, each once, in order, cut on the block grid**,
/// whatever its offset, its length and the block's size; a short copy and a queue of one thread
/// are not cut. A memory copy's pieces are its bytes once, both ranges moved together; one whose
/// ranges overlap is not cut.
///
/// **Mutation.** A piece ending off the grid, a gap or an overlap between two pieces, a piece
/// under the least where the copy has the bytes, a memory piece's source left at the copy's, or an
/// overlapping memory copy cut: this fails.
#[test]
fn a_disk_copys_pieces_are_its_bytes_once_on_the_block_grid() {
    let geometry = |block: u64| crate::KvDiskGeometry {
        first: 0,
        slots: 1 << 20,
        block_bytes: vec![block],
    };
    let parts = |pieces: &[Step]| -> Vec<(u64, u64, u64)> {
        pieces
            .iter()
            .map(|piece| match *piece {
                Step::FromDisk {
                    dst, offset, bytes, ..
                } => (dst.0, offset, bytes),
                _ => panic!("another step"),
            })
            .collect()
    };
    for (block, offset, bytes, most) in [
        (100_000_u64, 0_u64, 2_400_000_u64, 4_usize),
        (100_000, 130_000, 1_500_000, 4),
        (17_408, 5, 8_912_896, 8),
        (4_096, 4_095, 3_000_001, 8),
        (1 << 20, 0, 3 << 20, 8),
        (1 << 20, 700_000, 5_000_000, 3),
    ] {
        let step = Step::FromDisk {
            dst: DeviceAddr(BASE),
            arena: ArenaId(0),
            block: 3,
            offset,
            bytes,
        };
        let pieces = parts(&cut(step, &geometry(block), most));
        assert!(
            pieces.len() > 1 && pieces.len() <= most + 1,
            "{} pieces of {bytes} B over {most}",
            pieces.len()
        );
        let mut at = (BASE, offset);
        for (index, (memory, from, count)) in pieces.iter().enumerate() {
            assert_eq!(
                (*memory, *from),
                at,
                "piece {index} of {bytes} B at {offset}"
            );
            let last = index + 1 == pieces.len();
            assert!(
                last || (from + count) % block == 0,
                "piece {index} ends inside a block"
            );
            assert!(
                last || index == 0 || *count >= DISK_PIECE_BYTES_LEAST.min(block),
                "piece {index} is {count} B"
            );
            at = (memory + count, from + count);
        }
        assert_eq!(at, (BASE + bytes, offset + bytes), "the pieces' bytes");
    }
    let short = Step::FromDisk {
        dst: DeviceAddr(BASE),
        arena: ArenaId(0),
        block: 3,
        offset: 0,
        bytes: 2 * DISK_PIECE_BYTES_LEAST - 1,
    };
    assert_eq!(cut(short, &geometry(4096), 8).len(), 1, "a short copy");
    let long = |most| {
        let step = Step::ToDisk {
            arena: ArenaId(0),
            block: 3,
            offset: 0,
            src: DeviceAddr(BASE),
            bytes: 64 << 20,
        };
        cut(step, &geometry(4096), most).len()
    };
    assert_eq!((long(1), long(8)), (1, 8), "one thread, eight threads");
    // a memory copy: its bytes once, both ranges moved together, on the grain; overlapping, whole
    let memory = |src: u64, bytes: u64| {
        let step = Step::Memory {
            dst: DeviceAddr(BASE),
            src: DeviceAddr(BASE + src),
            bytes,
        };
        cut(step, &geometry(17_408), 8)
            .iter()
            .map(|piece| match *piece {
                Step::Memory { dst, src, bytes } => (dst.0, src.0, bytes),
                _ => panic!("another step"),
            })
            .collect::<Vec<_>>()
    };
    let bytes = 5_000_001_u64;
    let pieces = memory(bytes, bytes);
    assert_eq!(pieces.len(), 8, "a memory copy's pieces");
    let mut at = 0_u64;
    for (index, (dst, src, count)) in pieces.iter().enumerate() {
        assert_eq!(
            (*dst, *src),
            (BASE + at, BASE + bytes + at),
            "piece {index}"
        );
        at += count;
        assert!(
            index + 1 == pieces.len() || at.is_multiple_of(MEMORY_PIECE_GRAIN),
            "piece {index} ends off the grain"
        );
    }
    assert_eq!(at, bytes, "the pieces' bytes");
    assert_eq!(
        memory(bytes - 1, bytes).len(),
        1,
        "ranges one byte into each other"
    );
    assert_eq!(memory(0, bytes).len(), 1, "a copy onto itself");
    assert_eq!(
        [0, 1, 2, 10, 32, 33, 256].map(disk_threads_of),
        [1, 1, 2, 10, 32, 32, 32]
    );
    // a write is cut into at most eight pieces whatever the hands, a read into as many as they are
    let wide = |to_disk: bool| {
        let step = if to_disk {
            Step::ToDisk {
                arena: ArenaId(0),
                block: 3,
                offset: 0,
                src: DeviceAddr(BASE),
                bytes: 64 << 20,
            }
        } else {
            Step::FromDisk {
                dst: DeviceAddr(BASE),
                arena: ArenaId(0),
                block: 3,
                offset: 0,
                bytes: 64 << 20,
            }
        };
        cut(step, &geometry(4096), 32).len()
    };
    assert_eq!((wide(true), wide(false)), (8, 32));
}

/// **A piece that fails fails the queue with the first failing piece's error, once every piece
/// ended**: a fill over two slots never written, in two pieces, names the lower; a piece whose
/// borrow panics fails the queue as a copy that panics does, and nothing hangs.
///
/// **Mutation.** The last failing piece's error kept, or a hand's panic not answered (the copy
/// thread waits for it for ever): this fails.
#[test]
fn a_failing_piece_fails_the_queue_with_the_first_pieces_error() {
    let tier = u64::from(WIDE_SLOTS) * WIDE_BLOCK;
    let whole = |queue: &mut HostCopyQueue<ScriptedDevice>| {
        let fence = fence(
            queue
                .try_submit(&[CopyOp {
                    dst: wide_at(0),
                    src: Loc::Block {
                        arena: ArenaId(0),
                        block: 1000,
                        offset: 0,
                    },
                    bytes: tier,
                }])
                .expect("submitted"),
        );
        let failed = queue.wait(fence, WAIT).expect_err("the fill failed");
        assert!(matches!(queue.poll(fence), FenceState::Failed(_)));
        failed
    };
    // slots 5 and 17 never written: pieces 0 and 2 of the four
    let disk = wide_disk();
    let block = wide_pattern(WIDE_BLOCK as usize);
    for slot in (0..WIDE_SLOTS).filter(|slot| ![5, 17].contains(slot)) {
        disk.write(ArenaId(0), 1000 + slot, 0, &block)
            .expect("written");
    }
    let wide = Arc::new(Wide::new(None));
    let failed = whole(&mut wide_queue(&wide, &disk, 4));
    assert!(
        failed.contains("slot 5 of arena 0") && failed.contains("was never written"),
        "{failed}"
    );
    // every slot written, the third piece's borrow panics
    for slot in [5, 17] {
        disk.write(ArenaId(0), 1000 + slot, 0, &block)
            .expect("written");
    }
    let wide = Arc::new(Wide::new(Some(BASE + 13 * WIDE_BLOCK)));
    let failed = whole(&mut wide_queue(&wide, &disk, 4));
    assert!(failed.contains("a copy panicked"), "{failed}");
}

/// A device whose jobs and queue are reached through one shared handle, lent a call at a time,
/// whether its queue below the host store was given up, and its spill sets where its moves take
/// two legs.
struct Handle(
    std::cell::RefCell<(crate::CardJobs, HostCopyQueue<ScriptedDevice>)>,
    std::cell::Cell<bool>,
    Option<crate::TierStaging>,
);

impl crate::LendJobs for Handle {
    type Error = String;
    type Queue<'a> = HostCopyQueue<ScriptedDevice>;

    fn with<R>(
        &self,
        call: impl for<'a> FnOnce(&mut crate::CardJobs, &mut Self::Queue<'a>) -> R,
    ) -> R {
        let mut held = self.0.borrow_mut();
        let (card, queue) = &mut *held;
        call(card, queue)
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

    fn deep_lost(&self) -> bool {
        self.1.get()
    }

    fn tier_staging(&self) -> Option<crate::TierStaging> {
        self.2.clone()
    }
}

/// **A card's jobs lent a call at a time are the spill roads' queue** ([`crate::JobsPerCall`]): a
/// job enqueued, waited and retired through the per-call lender moves its copies and leaves the
/// table idle, each word taking and giving back the handle's borrow; a relocation's order answers
/// from the same table, and a tier's queue given up and the device's spill sets are the lender's
/// to say ([`crate::LendJobs::deep_lost`], [`crate::LendJobs::tier_staging`]: the pool cuts a
/// move in two legs only where the queue it holds answers the sets).
///
/// **Mutation.** Forward a word to the queue alone (the table unread), hold the borrow past a
/// word, or leave the lender's lost tier or its spill sets unread: the job is never seen done, the
/// second word panics, or one of the last assertions fails.
#[test]
fn jobs_lent_a_call_at_a_time_are_the_spill_roads_queue() {
    use crate::spill_roads::SpillQueue;
    use crate::views::BlockMoveOrder;
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(2);
    let queue = start(&memory, &card);
    memory.set(2, 9);
    let mut lent = crate::JobsPerCall(Handle(
        std::cell::RefCell::new((crate::CardJobs::default(), queue)),
        std::cell::Cell::new(false),
        None,
    ));
    let expansion = crate::expand_moves(&[(2, 7)], &[ArenaId(0)], &lent, lent.copy_bytes_most())
        .expect("expanded");
    assert!(lent.jobs_idle() && !lent.lost_uncertainly());
    lent.enqueue_engine_job(
        5,
        JobWay::Card(None),
        expansion.copies,
        expansion.touches.clone(),
    )
    .expect("enqueued");
    let landed = lent
        .wait_engine_job(5, Instant::now() + WAIT)
        .expect("the job");
    assert_eq!(landed.state, JobState::Done);
    lent.order_before_block_moves(&expansion.touches)
        .expect("ordered");
    assert_eq!(
        lent.engine_job(5).map(|job| job.state),
        Some(JobState::Done)
    );
    assert!(lent.retire_engine_job(5).is_some() && lent.engine_job(5).is_none());
    assert!(lent.jobs_idle() && !lent.host_jobs_pending());
    assert_eq!(memory.block(7), vec![9; PLACE_BYTES as usize]);
    assert!(!lent.deep_lost(), "a whole tier");
    lent.0.1.set(true);
    assert!(lent.deep_lost(), "the lender's lost tier is the queue's");
    assert_eq!(lent.tier_staging(), None, "one queue reaches both ends");
    let place = |slot| Loc::Record {
        arena: ArenaId(9),
        slot,
        offset: 0,
    };
    let staging = crate::TierStaging {
        sets: [[place(4), place(5)], [place(6), place(7)]],
        side_bytes: 512,
        loads: vec![[ArenaId(0), ArenaId(1)]],
    };
    lent.0.2 = Some(staging.clone());
    assert_eq!(
        lent.tier_staging(),
        Some(staging),
        "the lender's spill sets are the queue's"
    );
}

/// **A device answers a disk tier's blocks as the queue over the tier does** ([`pieces_over_disk`],
/// [`resolve_over_disk`]), and a copy is known to name the tier by the block either place's offset
/// lands in ([`copy_names_disk`]): what a device with a second copy queue routes a submission by.
///
/// **Mutation.** Answer the device's own piece for a block of the tier, or read a copy's named
/// block without its offset: this fails.
#[test]
fn a_device_names_the_disk_tiers_blocks_as_the_queue_over_it_does() {
    let memory = Arc::new(Memory::new());
    let card = HostCopyCard::new(2);
    let disk = disk();
    let queue = start(&memory, &card).with_disk(Arc::clone(&disk));
    let geometry = disk.geometry();
    let device = queue.device();
    for (first, count) in [(3, 2), (998, 4), (1000, 16), (1014, 4), (1016, 2)] {
        assert_eq!(
            pieces_over_disk(geometry, device, ArenaId(0), first, count),
            queue.pieces(ArenaId(0), first, count),
            "{first}+{count}"
        );
    }
    let on_disk = pieces_over_disk(geometry, device, ArenaId(0), 1002, 3);
    assert_eq!(
        on_disk,
        vec![(DeviceAddr(DISK_SPACE | (2 * PLACE_BYTES)), 3 * PLACE_BYTES)]
    );
    for place in [block(3), block(1000), block(1015), block(1016)] {
        assert_eq!(
            resolve_over_disk(geometry, device, place),
            queue.resolve(place),
            "{place:?}"
        );
    }
    assert_eq!(
        resolve_over_disk(geometry, device, block(1001)),
        Some(DeviceAddr(DISK_SPACE | PLACE_BYTES))
    );
    assert!(copy_names_disk(geometry, &copy(3, 1002)));
    assert!(copy_names_disk(geometry, &copy(1002, 3)));
    assert!(!copy_names_disk(geometry, &copy(3, 4)));
    assert!(!copy_names_disk(geometry, &copy(999, 1016)));
    // a run that begins below the tier and whose offset lands in it
    let lands = CopyOp {
        dst: block(3),
        src: Loc::Block {
            arena: ArenaId(0),
            block: 999,
            offset: PLACE_BYTES,
        },
        bytes: PLACE_BYTES,
    };
    assert!(copy_names_disk(geometry, &lands));
}

/// **A window read lands each run's blocks of the tier at its slots, over the hands**
/// (`WindowReader::read`, decision 8 of ADR-0069's amendment of 2026-11-23): two runs of a
/// staged table (blocks 1003 and 1004 into slots 0 and 1, blocks 1010 to 1016 into slots 5 to
/// 11) are read into a window of memory byte for byte, sealed or not, on several threads or
/// one, and nothing beside the slots named is written. A block never written, a window the
/// places do not hold and an arena the tier does not hold are refused by name.
///
/// **Mutation.** A run read from the block after the one it names, a run landed at the window's
/// first byte whatever its slot, or only the first run read: each fails (run 2026-11-23).
#[test]
fn a_window_read_lands_each_runs_blocks_at_its_slots() {
    use crate::stream_plan::StagedRun;
    for (sealed, threads) in [(true, 4), (false, 4), (false, 1)] {
        let tier = u64::from(WIDE_SLOTS) * WIDE_BLOCK;
        let pattern = wide_pattern(tier as usize);
        let wide = Arc::new(Wide::new(None));
        let disk = wide_disk_of(sealed);
        // blocks 1000 to 1019 are written, the last four never
        let written = 20 * WIDE_BLOCK as usize;
        disk.write(ArenaId(0), 1000, 0, &pattern[..written])
            .expect("the tier is written");
        let queue = wide_queue(&wide, &disk, threads);
        let reader = queue.window_reader().expect("a queue over a tier");
        let places: Arc<dyn HostPlaces> = Arc::clone(&wide) as Arc<dyn HostPlaces>;
        let runs = [
            StagedRun {
                store_first: 1003,
                slot_first: 0,
                count: 2,
            },
            StagedRun {
                store_first: 1010,
                slot_first: 5,
                count: 7,
            },
            StagedRun {
                store_first: 1019,
                slot_first: 20,
                count: 0,
            },
        ];
        let window = 1_000_000_u64;
        reader
            .read(ArenaId(0), &runs, DeviceAddr(BASE + window), &places)
            .expect("the window is read");
        assert_eq!(
            wide.threads.lock().expect("threads").len() > 1,
            threads > 1,
            "the threads of a read on {threads}"
        );
        {
            let memory = wide.bytes.lock().expect("bytes");
            let block = WIDE_BLOCK as usize;
            let at = |slot: usize| window as usize + slot * block;
            assert_eq!(
                memory[at(0)..at(2)],
                pattern[3 * block..5 * block],
                "the first run"
            );
            assert_eq!(
                memory[at(5)..at(12)],
                pattern[10 * block..17 * block],
                "the second run"
            );
            assert!(
                memory[..at(0)].iter().all(|byte| *byte == 0)
                    && memory[at(2)..at(5)].iter().all(|byte| *byte == 0)
                    && memory[at(12)..].iter().all(|byte| *byte == 0),
                "a byte beside the slots named was written"
            );
        }
        let refused = |runs: &[StagedRun], arena: u32, window: u64| {
            reader
                .read(ArenaId(arena), runs, DeviceAddr(window), &places)
                .expect_err("refused")
                .to_string()
        };
        let never = StagedRun {
            store_first: 1019,
            slot_first: 0,
            count: 2,
        };
        let unwritten = refused(&[never], 0, BASE + window);
        assert!(
            unwritten.contains("never written") || unwritten.contains("does not open"),
            "{unwritten}"
        );
        let outside = refused(&runs, 0, BASE + WIDE_BYTES as u64 - WIDE_BLOCK);
        assert!(outside.contains("not held"), "{outside}");
        let arena = refused(&runs, 3, BASE + window);
        assert!(arena.contains("is no arena"), "{arena}");
    }
}
