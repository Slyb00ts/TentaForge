// =============================================================================
// File: sync_probe_device_tests.rs
// Description: The persistent-kernel road's stage 0 (the pair decode series of 2026-12-17), a diagnostic: what a
//              one-way flag between the two R9700s costs inside a running kernel (a ping-pong of uncached words, the
//              wave of each card spinning on its own), what a barrier over 64 to 256 resident workgroups of one grid
//              costs, and what a dependent launch costs beside them. Each figure is printed; the tests assert only that
//              every round ran.
// Example: cargo test --release -p tenta-backend-amd --features amd sync_probe_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use crate::discovery::Device;
use crate::kernels::group::{FlagBlock, GroupCards, TensorRank};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::sync::Arc;
use tenta_tensor_parallel::flags::flag_offset;

/// Ticks of the device's real-time clock a microsecond (its 100 MHz).
const TICKS_A_MICROSECOND: f64 = 100.0;
/// The rounds a probe runs before it starts its clock (`kernel-forge`'s `sync_probe::WARM_ROUNDS`).
const WARM_ROUNDS: u32 = 64;
/// The mode word's barrier bit.
const BARRIER: u64 = 1 << 8;
/// The clock words of a probe whose wait gave up (`kernel-forge`'s `sync_probe::STRANDED`, both words).
const STRANDED: u64 = u64::MAX;

/// The probe's dispatch: `own` the word its waits read, `peer` the peer's, `rounds`, `mode`, `clock` the host words of
/// its times, over `workgroups` workgroups.
fn probe(own: u64, peer: u64, rounds: u32, mode: u64, clock: u64, workgroups: u32) -> Dispatch {
    Dispatch {
        program: Program::SyncProbe,
        barrier: true,
        workgroups,
        arguments: vec![
            (0, own),
            (8, peer),
            (16, u64::from(rounds) | (mode << 32)),
            (24, clock),
            (32, u64::from(workgroups)),
        ],
    }
}

/// The microseconds a round took, from the clock words at `offset` of `clock`, over the rounds past the warm ones.
fn round_us(clock: &MemoryBuffer, offset: usize, rounds: u32) -> io::Result<f64> {
    let start = clock.read_u64_volatile(offset)?;
    let end = clock.read_u64_volatile(offset + 8)?;
    if start == STRANDED {
        return Err(io::Error::other(
            "a probe's wait gave up: its peer or a workgroup never arrived",
        ));
    }
    assert!(
        end > start && start > 0,
        "the probe ran its rounds ({start}, {end})"
    );
    Ok((end - start) as f64 / TICKS_A_MICROSECOND / f64::from(rounds - WARM_ROUNDS))
}

/// **A one-way flag between the two cards inside running kernels**: rank 0 raises round `i` into rank 1's uncached word
/// and spins on its own until rank 1 raises it back; a round is two one-way flags. Each card's wave is one dispatch of
/// its own queue, launched together; printed: the one-way latency (half a round), best of five.
#[test]
#[ignore = "needs both cards: a diagnostic, run by hand under the three card locks"]
fn a_one_way_flag_between_the_cards() -> io::Result<()> {
    const ROUNDS: u32 = 20_000;
    let first = NativeContext::open(Device::First)?;
    let second = NativeContext::open(Device::Second)?;
    let cards = GroupCards::local(&[&first, &second]);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let zero = Arc::new(FlagBlock::open(
            &first,
            TensorRank::new(0, 2).expect("a pair"),
            &cards,
        )?);
        let one = Arc::new(FlagBlock::open(
            &second,
            TensorRank::new(1, 2).expect("a pair"),
            &cards,
        )?);
        let mut clocks = Vec::new();
        for context in [&first, &second] {
            let mut clock = MemoryBuffer::allocate(context, 64, MemoryKind::HostData)?;
            clock.zero()?;
            clocks.push(clock);
        }
        // rank 0 waits on the word rank 1 raises in rank 0's block and raises the word rank 1 waits on in rank 1's
        let plans = [
            probe(
                zero.va() + flag_offset(1) as u64,
                one.va() + flag_offset(0) as u64,
                ROUNDS,
                0,
                clocks[0].va(),
                1,
            ),
            probe(
                one.va() + flag_offset(0) as u64,
                zero.va() + flag_offset(1) as u64,
                ROUNDS,
                1,
                clocks[1].va(),
                1,
            ),
        ];
        let (a, b) = (first.clone(), second.clone());
        let [plan_zero, plan_one] = plans;
        let ones = std::thread::spawn(move || -> io::Result<()> {
            DispatchRunner::open_on(b)?.submit(&[plan_one])?;
            Ok(())
        });
        // rank 1's thread is joined whatever rank 0 answered (a rank that never ran leaves the other's waits to give
        // up, `sync_probe::WAIT_POLLS`), and both answers are read after
        let zeros = DispatchRunner::open_on(a).and_then(|mut runner| runner.submit(&[plan_zero]));
        let ones = ones
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("rank 1's thread panicked")));
        zeros?;
        ones?;
        let round = round_us(&clocks[0], 0, ROUNDS)?;
        println!(
            "sync-probe flag round_us={round:.3} one_way_us={:.3}",
            round / 2.0
        );
        best = best.min(round / 2.0);
    }
    println!("sync-probe flag one_way_us_best={best:.3}");
    Ok(())
}

/// **A barrier over every resident workgroup of one grid, against a dependent launch**: 64, 128 and 256 workgroups of
/// one wave each arrive at a device-scope counter (released at device scope before, acquired after) round after round;
/// printed: a barrier's time, best of five. Then a chain of dependent dispatches of the same program with no round, each
/// writing the clock as it ends: a launch's time is the distance between the first and the last over the launches.
#[test]
#[ignore = "needs the first card: a diagnostic, run by hand under its lock"]
fn a_grid_barrier_against_a_dependent_launch() -> io::Result<()> {
    const ROUNDS: u32 = 20_000;
    const LAUNCHES: usize = 512;
    let card = NativeContext::open(Device::First)?;
    let mut runner = DispatchRunner::open_on(card.clone())?;
    let mut counter = MemoryBuffer::allocate(&card, 64, MemoryKind::DeviceData)?;
    let mut clock = MemoryBuffer::allocate(&card, (LAUNCHES * 32) as u64, MemoryKind::HostData)?;
    for workgroups in [64_u32, 128, 256] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            counter.zero()?;
            clock.zero()?;
            runner.submit(&[probe(
                counter.va(),
                0,
                ROUNDS,
                BARRIER,
                clock.va(),
                workgroups,
            )])?;
            let round = round_us(&clock, 0, ROUNDS)?;
            best = best.min(round);
        }
        println!("sync-probe barrier workgroups={workgroups} barrier_us_best={best:.3}");
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        clock.zero()?;
        let plan: Vec<Dispatch> = (0..LAUNCHES)
            .map(|at| {
                probe(
                    counter.va(),
                    0,
                    0,
                    BARRIER,
                    clock.va() + (at * 32) as u64,
                    1,
                )
            })
            .collect();
        runner.submit(&plan)?;
        let first = clock.read_u64_volatile(8)?;
        let last = clock.read_u64_volatile((LAUNCHES - 1) * 32 + 8)?;
        assert!(last > first && first > 0, "every launch wrote its clock");
        let launch = (last - first) as f64 / TICKS_A_MICROSECOND / (LAUNCHES - 1) as f64;
        best = best.min(launch);
    }
    println!("sync-probe dependent_launch_us_best={best:.3}");
    Ok(())
}
