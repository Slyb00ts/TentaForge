// =============================================================================
// File: allocation.rs
// Description: The proof that a lease, a step, a scratch step and a dispatch allocate nothing once the pool exists. This test binary installs a counting global allocator, so "no per-run allocation" is a number.
// Example: cargo test -p tenta-cpu-simd --test allocation
// =============================================================================
//
// The crate's consumers are `forbid(unsafe_code)`. An integration test is a separate crate, and
// instrumenting the global allocator is the only way to measure the claim; the same pattern as
// `crates/transport/tests/allocation.rs`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_cpu_simd::{Isa, SimdKernel, WorkerPool};

static ALLOCATION_CALLS: AtomicU64 = AtomicU64::new(0);

struct CallCounting;

// SAFETY: every method forwards to `System`, a correct allocator, and adds only a relaxed atomic
// increment. No pointer is created, freed or reinterpreted here.
unsafe impl GlobalAlloc for CallCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded with the caller's own `layout`, under `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` came from `System` through this allocator with this `layout`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: as `dealloc`, with the caller's `new_size` under `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: as `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }
}

#[global_allocator]
static CALL_COUNTING_ALLOCATOR: CallCounting = CallCounting;

struct Sum<'a>(&'a [f32]);

impl SimdKernel for Sum<'_> {
    type Output = f32;
    fn scalar(self) -> f32 {
        self.0.iter().fold(0.0, |acc, x| acc + x)
    }
}

/// One test only: the counter is process-wide, and a second test thread would add its own.
#[test]
fn leases_steps_and_dispatch_allocate_nothing() {
    for load in [LoadSignal::Ignore, LoadSignal::System] {
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(6),
            load,
            ..PoolConfig::default()
        });
        let data = vec![1.0_f32; 1024];
        let mut scratch = vec![[0.0_f32; 64]; 8];
        let counter = AtomicUsize::new(0);
        let isa = Isa::detect();

        let mut work = |rounds: usize| {
            for _ in 0..rounds {
                let mut lease = pool.lease(8);
                lease.run(37, &|task| {
                    counter.fetch_add(task, Ordering::Relaxed);
                });
                lease
                    .run_with_scratch(23, &mut scratch, &|task, mine| {
                        mine[task % 64] += 1.0;
                    })
                    .unwrap();
                let total = isa.dispatch(Sum(&data));
                assert_eq!(total, 1024.0);
            }
        };
        // Warm-up: thread handles and thread-locals of the participating threads.
        work(50);
        let before = ALLOCATION_CALLS.load(Ordering::SeqCst);
        let started = Instant::now();
        // Long enough to cross several 10 ms `/proc/loadavg` windows and several 50 ms per-domain
        // `/proc/stat` windows.
        while started.elapsed() < Duration::from_millis(250) {
            work(20);
        }
        let after = ALLOCATION_CALLS.load(Ordering::SeqCst);
        assert_eq!(after - before, 0, "{load:?}: allocations per run");
        drop(pool);
    }
}
