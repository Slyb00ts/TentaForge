// =============================================================================
// File: pool_start.rs
// Description: Race a written participant limit with two kinds of cold start.
// Example: cargo test -p tenta-cpu-simd --test pool_start
// =============================================================================
#![forbid(unsafe_code)]

use std::sync::Barrier;
use tenta_cpu_simd::{WorkerPool, pool::cap_participants};

#[test]
fn an_accepted_cap_applies_to_both_callers() {
    let start = Barrier::new(3);
    std::thread::scope(|s| {
        let ordinary = s.spawn(|| {
            start.wait();
            WorkerPool::global()
        });
        let bounded = s.spawn(|| {
            start.wait();
            WorkerPool::global_under(usize::MAX).unwrap()
        });
        start.wait();
        let capped = cap_participants("1").is_ok();
        let pool = ordinary.join().unwrap();
        assert!(std::ptr::eq(pool, bounded.join().unwrap()));
        if capped {
            assert_eq!(pool.max_participants(), 1);
        }
        assert!(cap_participants("2").is_err());
    });
}
