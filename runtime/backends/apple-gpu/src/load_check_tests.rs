// =============================================================================
// File: load_check_tests.rs
// Description: The crew that checks a load's leaves behind the writes, over host memory: which wrong leaf is told, a check that breaks
//              off, and the threads joined before the memory is let go.
// Example: cargo test -p tenta-backend-apple-gpu load_check
// =============================================================================

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Duration;

use tenta_execution_artifact::chunk_leaves;

use crate::load_check::{ArenaBytes, Leaf, LeafCrew, Wrong};

/// Host memory as a load's arena, whose checks wait while it is shut.
pub(crate) struct Room {
    bytes: RwLock<Vec<u8>>,
    shut: Mutex<bool>,
    opened: Condvar,
    lent: AtomicUsize,
}

impl Room {
    pub(crate) fn new(bytes: Vec<u8>, shut: bool) -> Arc<Self> {
        Arc::new(Self {
            bytes: RwLock::new(bytes),
            shut: Mutex::new(shut),
            opened: Condvar::new(),
            lent: AtomicUsize::new(0),
        })
    }

    pub(crate) fn open(&self) {
        *self.shut.lock().expect("the door") = false;
        self.opened.notify_all();
    }

    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.bytes.read().expect("the bytes").clone()
    }
}

impl ArenaBytes for Room {
    fn lend(&self, at: usize, length: usize, read: &mut dyn FnMut(&[u8])) -> bool {
        let shut = self.shut.lock().expect("the door");
        drop(
            self.opened
                .wait_while(shut, |shut| *shut)
                .expect("the door"),
        );
        self.lent.fetch_add(1, Ordering::Relaxed);
        let bytes = self.bytes.read().expect("the bytes");
        bytes.get(at..at + length).map(read).is_some()
    }

    fn fill(&self, at: usize, length: usize, write: &mut dyn FnMut(&mut [u8])) -> bool {
        let mut bytes = self.bytes.write().expect("the bytes");
        bytes.get_mut(at..at + length).map(write).is_some()
    }
}

const LEAF: usize = 1000;

fn leaves(bytes: &[u8]) -> Vec<Leaf> {
    let leaves = bytes.chunks(LEAF).enumerate().map(|(leaf, own)| Leaf {
        place: (leaf * LEAF) as u64,
        tensor: 7,
        leaf,
        digest: chunk_leaves(own)[0],
        at: leaf * LEAF,
        length: own.len(),
        bands: None,
    });
    leaves.collect()
}

fn image() -> Vec<u8> {
    (0..40 * LEAF + 3)
        .map(|i| (i * 31 + i / 251) as u8)
        .collect()
}

/// Every leaf is counted once all are right; of several wrong ones the first in the file's order is told, whatever the order they were
/// handed over and checked in.
///
/// **Mutation caught:** the last wrong leaf found told, a refusal before every leaf handed over was checked.
#[test]
fn the_first_wrong_leaf_of_the_file_is_told() {
    let image = image();
    let crew = LeafCrew::over(Room::new(image.clone(), false)).expect("threads");
    crew.check(leaves(&image));
    assert_eq!(crew.finish(), Ok(41));
    for wrong in [vec![0], vec![40], vec![3, 29], vec![40, 0, 17]] {
        let mut changed = image.clone();
        for leaf in &wrong {
            changed[leaf * LEAF + 1] ^= 0x10;
        }
        let room = Room::new(changed, true);
        let crew = LeafCrew::over(room.clone()).expect("threads");
        crew.check(leaves(&image).into_iter().rev());
        room.open();
        let leaf = *wrong.iter().min().expect("one");
        assert_eq!(crew.finish(), Err(Wrong::Leaf { tensor: 7, leaf }));
        assert_eq!(crew.room(usize::MAX), Err(Wrong::Leaf { tensor: 7, leaf }));
    }
}

/// A check that breaks off, by a panic or by a range past the arena, is a refusal and never a wait without end.
#[test]
fn a_check_that_breaks_off_refuses() {
    struct Falls;
    impl ArenaBytes for Falls {
        fn lend(&self, _: usize, _: usize, _: &mut dyn FnMut(&[u8])) -> bool {
            panic!("a test's own");
        }
        fn fill(&self, _: usize, _: usize, _: &mut dyn FnMut(&mut [u8])) -> bool {
            false
        }
    }
    let image = image();
    let falls = LeafCrew::over(Arc::new(Falls)).expect("threads");
    let short = LeafCrew::over(Room::new(image[..5 * LEAF].to_vec(), false)).expect("threads");
    for crew in [falls, short] {
        crew.check(leaves(&image));
        assert_eq!(crew.finish(), Err(Wrong::Broken));
    }
}

/// Dropping a crew lets go of what nobody has begun and joins every thread, so nobody holds the memory behind it.
#[test]
fn a_dropped_crew_leaves_nobody_in_the_memory() {
    let image = image();
    let room = Room::new(image.clone(), true);
    let beside = room.clone();
    let crew = LeafCrew::over(room.clone())
        .expect("threads")
        .beside(move || assert!(beside.lend(0, 1, &mut |_| ())));
    crew.check((0..50).flat_map(|_| leaves(&image)));
    let opens = room.clone();
    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        opens.open();
    });
    drop(crew);
    opener.join().expect("the opener");
    assert_eq!(Arc::strong_count(&room), 1);
    assert!(room.lent.load(Ordering::Relaxed) <= 17);
}
