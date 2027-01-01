// =============================================================================
// File: pool_lifecycle.rs
// Description: Pool lifecycle controls that need the process to themselves: no thread survives a dropped pool, and many concurrent requests on one pool stay correct and never share a worker.
// Example: cargo test -p tenta-cpu-simd --test pool_lifecycle
// =============================================================================
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::{self, Read};
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

use tenta_cpu_simd::WorkerPool;
use tenta_cpu_simd::pool::{LoadSignal, MAX_PARTICIPANTS, PoolConfig};

/// The tests below count threads and workers of the whole process; they must not overlap.
static SERIAL: Mutex<()> = Mutex::new(());

/// How long the entries of ended threads may stay in procfs. `join` returns once the kernel cleared the thread's id, which
/// is at its exit; the entry goes when the kernel reaps the task, a moment later. A leaked worker is never reaped.
#[cfg(target_os = "linux")]
const REAPED_WITHIN: Duration = Duration::from_secs(5);

/// "No such process", which `std` has no kind for.
#[cfg(target_os = "linux")]
const ESRCH: i32 = 3;

/// The name in an open `comm`, or `None` for a thread that ended since it was opened (`ESRCH`). Any other error stays one.
#[cfg(target_os = "linux")]
fn name_in(mut comm: File) -> io::Result<Option<String>> {
    let mut name = String::new();
    match comm.read_to_string(&mut name) {
        Err(error) if error.raw_os_error() == Some(ESRCH) => Ok(None),
        read => read.map(|_| Some(name)),
    }
}

/// The name of the thread listed at `task`, or `None` for one that ended since it was listed: `ENOENT` as its `comm` is
/// opened, `ESRCH` there with its entry gone (it ended between the lookup and the open), or as [`name_in`]. Any other error
/// stays one.
#[cfg(target_os = "linux")]
fn name_of(task: &Path) -> io::Result<Option<String>> {
    opened_name(task, File::open(task.join("comm")))
}

/// [`name_of`], with what the open of the `comm` at `task` answered.
#[cfg(target_os = "linux")]
fn opened_name(task: &Path, comm: io::Result<File>) -> io::Result<Option<String>> {
    match comm {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) if error.raw_os_error() == Some(ESRCH) && !task.try_exists()? => Ok(None),
        comm => name_in(comm?),
    }
}

/// Pool worker threads of this process (named `tenta-cpu-N`), from procfs. Counting only the
/// pool's own threads keeps the test runner's threads, which come and go, out of the figure.
/// A procfs that cannot be read is an error and never a count.
#[cfg(target_os = "linux")]
fn workers() -> io::Result<Vec<PathBuf>> {
    let mut workers = Vec::new();
    for task in std::fs::read_dir("/proc/self/task")? {
        let task = task?.path();
        if name_of(&task)?.is_some_and(|name| name.starts_with("tenta-cpu-")) {
            workers.push(task);
        }
    }
    Ok(workers)
}

#[cfg(target_os = "linux")]
fn threads() -> usize {
    workers().expect("the threads in procfs").len()
}

/// Waits until `count` pool threads are left, at most `patience`, and answers how many are left then.
#[cfg(target_os = "linux")]
fn settled(count: usize, patience: Duration) -> usize {
    let deadline = Instant::now() + patience;
    loop {
        let left = threads();
        if left == count || Instant::now() >= deadline {
            return left;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[cfg(target_os = "linux")]
fn pool_of(workers: usize) -> WorkerPool {
    let pool = WorkerPool::new(PoolConfig {
        workers: Some(workers),
        load: LoadSignal::Ignore,
        spin: Duration::from_micros(5),
        ..PoolConfig::default()
    });
    // a worker whose thread the system refused is left out
    assert_eq!(pool.stats().workers, workers);
    pool
}

// Linux only: the figure is read from procfs, which macOS does not have.
#[cfg(target_os = "linux")]
#[test]
fn a_dropped_pool_leaves_no_thread_behind() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // the pool of the test before this one is dropped, and its threads may still be listed
    assert_eq!(settled(0, REAPED_WITHIN), 0, "before the first pool");
    for round in 0..5 {
        let pool = pool_of(12);
        assert_eq!(threads(), 12, "round {round}");
        // Use it, including a step that panics, so drop meets workers that have run.
        let mut lease = pool.lease(MAX_PARTICIPANTS);
        lease.run(100, &|_| {});
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lease.run(10, &|i| assert_ne!(i, 3, "planted"));
        }));
        assert!(caught.is_err());
        drop(lease);
        drop(pool);
        let left = settled(0, REAPED_WITHIN);
        assert_eq!(left, 0, "round {round}: threads leaked");
    }
}

/// **A thread that stays is counted**, so the zero of [`a_dropped_pool_leaves_no_thread_behind`] means none: with a worker of
/// another pool alive, the twelve of a dropped pool go and that one is left however long the wait. An ended thread is the
/// one thing procfs may fail to answer for.
#[cfg(target_os = "linux")]
#[test]
fn a_thread_that_stays_is_counted() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(settled(0, REAPED_WITHIN), 0, "before the first pool");
    let kept = pool_of(1);
    assert_eq!(threads(), 1);
    let dropped = pool_of(12);
    assert_eq!(threads(), 13);
    drop(dropped);
    assert_eq!(settled(1, REAPED_WITHIN), 1, "the kept worker alone");
    let (asked, patience) = (Instant::now(), Duration::from_millis(50));
    assert_eq!(settled(0, patience), 1, "the kept worker is still there");
    assert!(asked.elapsed() >= patience, "the wait was cut short");

    let listed = workers().expect("the threads in procfs").remove(0);
    let opened = File::open(listed.join("comm")).expect("a live thread's name");
    let no_process = || Err(io::Error::from_raw_os_error(ESRCH));
    let denied = || Err(io::ErrorKind::PermissionDenied.into());
    let error = opened_name(&listed, no_process()).expect_err("its entry is still there");
    assert_eq!(error.raw_os_error(), Some(ESRCH));
    let error = opened_name(&listed, denied()).expect_err("no sign of an end");
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    drop(kept);
    assert_eq!(settled(0, REAPED_WITHIN), 0, "the kept worker leaked");
    assert_eq!(name_in(opened).expect("ended since it was opened"), None);
    assert!(!listed.try_exists().expect("procfs"));
    assert_eq!(name_of(&listed).expect("ended since it was listed"), None);
    let ended = opened_name(&listed, no_process());
    assert_eq!(ended.expect("ended as it was opened"), None);
    let error = opened_name(&listed, denied()).expect_err("no sign of an end");
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    // not a thread at all
    let error = name_of(Path::new("/proc/self/status")).expect_err("a file has no `comm`");
    assert_eq!(error.kind(), io::ErrorKind::NotADirectory);
}

#[test]
fn concurrent_requests_stay_correct_and_never_share_a_worker() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pool = WorkerPool::new(PoolConfig {
        workers: Some(8),
        load: LoadSignal::Ignore,
        ..PoolConfig::default()
    });
    // Each task records which thread ran it; a thread seen by two requests' steps at the same
    // time would mean a worker served two leases at once.
    let in_use: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(usize::MAX)).collect();
    let granted = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for request in 0..12 {
            let pool = &pool;
            let in_use = &in_use;
            let granted = &granted;
            scope.spawn(move || {
                for round in 0..200 {
                    let mut lease = pool.lease(MAX_PARTICIPANTS);
                    granted.fetch_max(lease.participants(), Ordering::Relaxed);
                    let tasks = 1 + (round * 7 + request) % 50;
                    let sum = AtomicUsize::new(0);
                    lease.run(tasks, &|task| {
                        let name = std::thread::current().name().map(str::to_owned);
                        if let Some(index) = name
                            .as_deref()
                            .and_then(|n| n.strip_prefix("tenta-cpu-"))
                            .and_then(|n| n.parse::<usize>().ok())
                        {
                            let owner = in_use[index].swap(request, Ordering::AcqRel);
                            assert!(
                                owner == usize::MAX || owner == request,
                                "worker {index} served {owner} and {request} at once"
                            );
                            sum.fetch_add(task + 1, Ordering::Relaxed);
                            in_use[index].store(usize::MAX, Ordering::Release);
                        } else {
                            sum.fetch_add(task + 1, Ordering::Relaxed);
                        }
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), tasks * (tasks + 1) / 2);
                }
            });
        }
    });
    assert!(granted.load(Ordering::Relaxed) <= MAX_PARTICIPANTS);
    let stats = pool.stats();
    assert_eq!(stats.leases, 12 * 200);
    // Bounded: the pool never grew.
    assert_eq!(stats.workers, 8);
}
