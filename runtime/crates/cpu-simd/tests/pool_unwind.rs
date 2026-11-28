// =============================================================================
// File: pool_unwind.rs
// Description: Regression controls for the pool's scoped borrow under hostile unwinding: a second panic whose payload panics again when dropped, raised on the caller or on a worker, must neither let a step return while a worker still runs its body nor leave the caller waiting forever.
// Example: cargo test -p tenta-cpu-simd --test pool_unwind
// =============================================================================
#![forbid(unsafe_code)]

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use tenta_cpu_simd::WorkerPool;
use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_cpu_simd::topology::{CacheDomain, CpuTopology};

/// A panic payload whose own drop panics.
struct PanicOnDrop;

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        panic!("the payload's drop panics");
    }
}

/// How long a scenario may take before it counts as a hang.
const DEADLINE: Duration = Duration::from_secs(30);

fn is_worker() -> bool {
    std::thread::current()
        .name()
        .is_some_and(|name| name.starts_with("tenta-cpu-"))
}

fn three_participant_pool() -> WorkerPool {
    WorkerPool::new(PoolConfig {
        workers: Some(4),
        topology: Some(CpuTopology::from_domains(
            vec![CacheDomain {
                cpus: Vec::new(),
                physical_cores: 4,
            }],
            false,
        )),
        load: LoadSignal::Ignore,
        pin_to_domains: false,
        ..PoolConfig::default()
    })
}

/// Runs `scenario` on its own thread and fails the test if it does not finish within the deadline
/// (a hung caller), returning what it returned otherwise.
fn within_deadline<T: Send + 'static>(scenario: fn() -> T) -> T {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(scenario());
    });
    match receiver.recv_timeout(DEADLINE) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("the step never returned: the caller waits for a worker that died")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("the scenario itself panicked"),
    }
}

/// A worker panics first; then the caller panics with a payload whose drop panics. The step must
/// still wait for every worker: when `run` unwinds, no worker may be inside the body.
#[test]
fn a_caller_payload_that_panics_on_drop_still_waits_for_every_worker() {
    let (still_running, first) = within_deadline(|| {
        let pool = three_participant_pool();
        let mut lease = pool.lease(3);
        assert_eq!(lease.participants(), 3);
        let inside = AtomicUsize::new(0);
        let started = AtomicUsize::new(0);
        let first_recorded = AtomicBool::new(false);
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            lease.run(3, &|_task| {
                if !is_worker() {
                    // Let both workers start and one of them record the first panic.
                    while !first_recorded.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    panic::panic_any(PanicOnDrop);
                }
                inside.fetch_add(1, Ordering::SeqCst);
                if started.fetch_add(1, Ordering::SeqCst) == 0 {
                    // Both workers are inside before the first panic stops further tasks.
                    while started.load(Ordering::SeqCst) < 2 {
                        std::thread::yield_now();
                    }
                    inside.fetch_sub(1, Ordering::SeqCst);
                    first_recorded.store(true, Ordering::SeqCst);
                    panic!("first");
                }
                std::thread::sleep(Duration::from_millis(400));
                inside.fetch_sub(1, Ordering::SeqCst);
            });
        }));
        let still_running = inside.load(Ordering::SeqCst);
        let first = outcome
            .err()
            .and_then(|payload| payload.downcast_ref::<&str>().copied());
        drop(lease);
        drop(pool);
        (still_running, first)
    });
    assert_eq!(
        still_running, 0,
        "run unwound while a worker was still inside the step"
    );
    // The first panic is the one resumed; the second payload was discarded.
    assert_eq!(first, Some("first"));
}

/// The caller panics first; then a worker panics with a payload whose drop panics. The worker
/// must still report that it finished, or the caller waits forever.
#[test]
fn a_worker_payload_that_panics_on_drop_still_releases_the_caller() {
    within_deadline(|| {
        let pool = three_participant_pool();
        let mut lease = pool.lease(3);
        assert_eq!(lease.participants(), 3);
        let started = AtomicUsize::new(0);
        let caller_panicked = AtomicBool::new(false);
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            lease.run(3, &|_task| {
                if is_worker() {
                    started.fetch_add(1, Ordering::SeqCst);
                    while !caller_panicked.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    panic::panic_any(PanicOnDrop);
                }
                while started.load(Ordering::SeqCst) < 2 {
                    std::thread::yield_now();
                }
                caller_panicked.store(true, Ordering::SeqCst);
                panic!("first");
            });
        }));
        let payload = outcome.expect_err("the step panicked");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"first"));
        // The workers are still usable: the next step runs every task.
        let count = AtomicUsize::new(0);
        lease.run(64, &|_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 64);
        drop(lease);
        drop(pool);
    });
}
