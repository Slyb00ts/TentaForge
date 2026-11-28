// =============================================================================
// File: pool_lifecycle.rs
// Description: Pool lifecycle controls that need the process to themselves: no thread survives a dropped pool, and many concurrent requests on one pool stay correct and never share a worker.
// Example: cargo test -p tenta-cpu-simd --test pool_lifecycle
// =============================================================================
#![forbid(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(target_os = "linux")]
use std::time::Duration;

use tenta_cpu_simd::WorkerPool;
use tenta_cpu_simd::pool::{LoadSignal, MAX_PARTICIPANTS, PoolConfig};

/// The two tests below count threads and workers of the whole process; they must not overlap.
static SERIAL: Mutex<()> = Mutex::new(());

/// Pool worker threads of this process (named `tenta-cpu-N`), from procfs. Counting only the
/// pool's own threads keeps the test runner's threads, which come and go, out of the figure.
#[cfg(target_os = "linux")]
fn threads() -> usize {
    std::fs::read_dir("/proc/self/task").map_or(0, |tasks| {
        tasks
            .filter_map(Result::ok)
            .filter(|task| {
                std::fs::read_to_string(task.path().join("comm"))
                    .is_ok_and(|name| name.starts_with("tenta-cpu-"))
            })
            .count()
    })
}

// Linux only: the figure is read from procfs, which macOS does not have.
#[cfg(target_os = "linux")]
#[test]
fn a_dropped_pool_leaves_no_thread_behind() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = threads();
    for round in 0..5 {
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(12),
            load: LoadSignal::Ignore,
            spin: Duration::from_micros(5),
            ..PoolConfig::default()
        });
        assert_eq!(pool.stats().workers, 12);
        assert_eq!(threads(), before + 12, "round {round}");
        // Use it, including a step that panics, so drop meets workers that have run.
        let mut lease = pool.lease(MAX_PARTICIPANTS);
        lease.run(100, &|_| {});
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lease.run(10, &|i| assert_ne!(i, 3, "planted"));
        }));
        assert!(caught.is_err());
        drop(lease);
        drop(pool);
        // `join` returns once the kernel cleared the thread's id, which is at its exit; the
        // procfs entry goes when the kernel reaps the task, a moment later. A leaked worker is
        // never reaped, so a bounded wait still catches it.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while threads() != before && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(threads(), before, "round {round}: threads leaked");
    }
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
