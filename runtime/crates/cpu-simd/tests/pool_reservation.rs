// =============================================================================
// File: pool_reservation.rs
// Description: Check the cold price in a process with no other pool users.
// Example: cargo test -p tenta-cpu-simd --test pool_reservation
// =============================================================================
#![forbid(unsafe_code)]

use tenta_cpu_simd::{WorkerPool, pool::cap_participants};

#[test]
fn the_worker_price_does_not_start_the_pool_or_freeze_the_cap() {
    assert!(!WorkerPool::global_started());
    let initial = WorkerPool::global_reservation_bytes();
    assert!(!WorkerPool::global_started());
    cap_participants("3").unwrap();
    let capped = WorkerPool::global_reservation_bytes();
    assert!(capped > 0 && capped <= initial);
    assert_eq!(WorkerPool::global_under(capped - 1).unwrap_err(), capped);
    assert!(!WorkerPool::global_started());
    let pool = WorkerPool::global_under(capped).unwrap();
    assert_eq!(
        WorkerPool::global_under(pool.held_bytes() - 1).unwrap_err(),
        pool.held_bytes()
    );
    assert!(pool.held_bytes() <= capped);
    assert_eq!(WorkerPool::global_reservation_bytes(), pool.held_bytes());
}
