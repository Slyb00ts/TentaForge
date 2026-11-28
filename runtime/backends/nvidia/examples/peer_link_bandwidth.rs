// =============================================================================
// File: peer_link_bandwidth.rs
// Description: Measurement of the peer links between the cards of a group: a copy-engine copy (cuMemcpyPeer) and a store
//              kernel (the exchange's way) for every ordered pair, then the exchange's patterns with every rank running at once
//              (step at distance 1, step at distance 2, both in turn as the pairwise reduce-scatter does, every rank to every
//              other), by the store kernel and by the copy engines (each rank's copies on a thread of its own, the cards woken
//              first by a spin kernel on every card), each rank's rate a direction. The 16 MiB matrix copies by cuMemcpyPeer;
//              the exchange's copy-engine patterns, one pair alone and every rank at once, by cuMemcpyPeerAsync on a stream of
//              the sending card. Diagnostic harness.
// Example: CUDA_VISIBLE_DEVICES=0,1,3,4 CUDA_DEVICE_ORDER=PCI_BUS_ID cargo run --release -p tenta-backend-nvidia --example peer_link_bandwidth
// =============================================================================

// The loops index several parallel per-card vectors by the card's ordinal, and the pattern table is a one-off list of closures.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]

#[cfg(any(target_os = "linux", target_os = "windows"))]
const STORE: &str = r#"
.version 7.8
.target sm_86
.address_size 64
.visible .entry peer_store(.param .u64 dst, .param .u64 src, .param .u32 n16)
{
    .reg .pred %p;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    ld.param.u64 %rd1, [dst];
    ld.param.u64 %rd2, [src];
    ld.param.u32 %r1, [n16];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    mov.u32 %r6, %nctaid.x;
    mul.lo.u32 %r6, %r6, %r3;
loop:
    setp.ge.u32 %p, %r5, %r1;
    @%p bra done;
    mul.wide.u32 %rd3, %r5, 16;
    add.s64 %rd4, %rd2, %rd3;
    add.s64 %rd5, %rd1, %rd3;
    ld.global.v4.u32 {%r7, %r2, %r3, %r4}, [%rd4];
    st.global.v4.u32 [%rd5], {%r7, %r2, %r3, %r4};
    add.u32 %r5, %r5, %r6;
    bra loop;
done:
    ret;
}
"#;

/// A spin of `cycles` clock cycles on one thread: what raises an idle card's performance state and PCIe link speed (peer
/// copies alone do not).
#[cfg(any(target_os = "linux", target_os = "windows"))]
const SPIN: &str = r#"
.version 7.8
.target sm_86
.address_size 64
.visible .entry spin(.param .u64 cycles)
{
    .reg .pred %p;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [cycles];
    mov.u64 %rd2, %clock64;
again:
    mov.u64 %rd3, %clock64;
    sub.s64 %rd4, %rd3, %rd2;
    setp.lt.s64 %p, %rd4, %rd1;
    @%p bra again;
    ret;
}
"#;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{sync::Barrier, time::Instant};
    use tenta_backend_nvidia::driver::{Arg, Driver};
    let driver = Driver::load()?;
    let ordinals: Vec<u32> = std::env::args().nth(1).map_or_else(
        || vec![0, 1, 2, 3],
        |a| a.split(',').map(|c| c.parse().unwrap()).collect(),
    );
    let cards: Vec<_> = ordinals
        .iter()
        .map(|&o| driver.open(o))
        .collect::<Result<_, _>>()?;
    for a in &cards {
        for b in &cards {
            if !std::ptr::eq(&**a, &**b) {
                a.enable_peer_access(b)?;
            }
        }
    }
    let n = cards.len();
    let mb = 1usize << 20;
    let sources: Vec<_> = cards
        .iter()
        .map(|c| c.alloc(16 * mb))
        .collect::<Result<_, _>>()?;
    let sinks: Vec<_> = cards
        .iter()
        .map(|c| c.alloc(48 * mb))
        .collect::<Result<_, _>>()?;
    for s in &sources {
        s.fill(0x5a)?;
    }
    let modules: Vec<_> = cards
        .iter()
        .map(|c| c.load_ptx(STORE))
        .collect::<Result<_, _>>()?;
    let functions: Vec<_> = modules
        .iter()
        .map(|m| m.function("peer_store"))
        .collect::<Result<_, _>>()?;
    let gbs = |bytes: usize, seconds: f64| bytes as f64 / seconds / 1e9;

    println!("== copy engine (cuMemcpyPeer, 16 MiB, GB/s) rows: from, columns: to");
    for i in 0..n {
        let mut line = format!("  from {i}:");
        for j in 0..n {
            if i == j {
                line.push_str("     -  ");
                continue;
            }
            sinks[j].copy_from(&sources[i], 16 * mb)?;
            cards[j].synchronize()?;
            let reps = 30;
            let started = Instant::now();
            for _ in 0..reps {
                sinks[j].copy_from(&sources[i], 16 * mb)?;
            }
            // a copy between cards returns before it lands; `copy_from` queues it on the receiving card's legacy stream,
            // so it has landed once that card is synchronized
            cards[j].synchronize()?;
            line.push_str(&format!(
                " {:6.2} ",
                gbs(16 * mb * reps, started.elapsed().as_secs_f64())
            ));
        }
        println!("{line}");
    }

    let store = |i: usize,
                 j: usize,
                 bytes: usize,
                 blocks: u32,
                 stream: &tenta_backend_nvidia::driver::Stream|
     -> Result<(), Box<dyn std::error::Error>> {
        functions[i].launch(
            [blocks, 1, 1],
            [256, 1, 1],
            0,
            &[
                Arg::U64(sinks[j].address()),
                Arg::Ptr(&sources[i]),
                Arg::U32((bytes / 16) as u32),
            ],
            Some(stream),
        )?;
        Ok(())
    };
    for blocks in [16u32, 32, 64, 128] {
        println!("== store kernel, 16 MiB, {blocks} blocks of 256, one pair at a time (GB/s)");
        for i in 0..n {
            let stream =
                cards[i].create_stream(tenta_backend_nvidia::driver::StreamKind::blocking())?;
            let mut line = format!("  from {i}:");
            for j in 0..n {
                if i == j {
                    line.push_str("     -  ");
                    continue;
                }
                store(i, j, 16 * mb, blocks, &stream)?;
                stream.synchronize()?;
                let reps = 30;
                let started = Instant::now();
                for _ in 0..reps {
                    store(i, j, 16 * mb, blocks, &stream)?;
                }
                stream.synchronize()?;
                line.push_str(&format!(
                    " {:6.2} ",
                    gbs(16 * mb * reps, started.elapsed().as_secs_f64())
                ));
            }
            println!("{line}");
        }
    }

    // patterns with every rank running at once: (label, per-rank list of (peer, bytes) done in turn on one stream)
    let patterns: Vec<(&str, Box<dyn Fn(usize) -> Vec<(usize, usize)>>)> = vec![
        (
            "step 1: every rank to rank^1, 5.25 MB",
            Box::new(|r| vec![(r ^ 1, 5_242_880)]),
        ),
        (
            "step 2: every rank to rank^2, 2.6 MB",
            Box::new(|r| vec![(r ^ 2, 2_621_440)]),
        ),
        (
            "steps 1 then 2 (the pairwise reduce-scatter's bytes)",
            Box::new(|r| vec![(r ^ 1, 5_242_880), (r ^ 2, 2_621_440)]),
        ),
        (
            "every rank to each of the other three, 2.6 MB each (7.9 MB)",
            Box::new(move |r| (0..4).filter(|&p| p != r).map(|p| (p, 2_621_440)).collect()),
        ),
        (
            "step 1 only, 7.9 MB (one pair's link at its best)",
            Box::new(|r| vec![(r ^ 1, 7_864_320)]),
        ),
    ];
    if n == 4 {
        for blocks in [32u32, 64] {
            println!(
                "== concurrent patterns, store kernel with {blocks} blocks (time of the slowest rank in us, per-rank GB/s)"
            );
            for (label, plan) in &patterns {
                let barrier = Barrier::new(n);
                let times = std::sync::Mutex::new(Vec::new());
                std::thread::scope(|scope| {
                    for r in 0..n {
                        let steps = plan(r);
                        let (barrier, times, store, cards) = (&barrier, &times, &store, &cards);
                        scope.spawn(move || {
                            let stream = cards[r]
                                .create_stream(tenta_backend_nvidia::driver::StreamKind::blocking())
                                .unwrap();
                            let once = || {
                                for &(peer, bytes) in &steps {
                                    store(r, peer, bytes, blocks, &stream).unwrap();
                                }
                            };
                            for _ in 0..20 {
                                once();
                            }
                            stream.synchronize().unwrap();
                            barrier.wait();
                            let reps = 100;
                            let started = Instant::now();
                            for _ in 0..reps {
                                once();
                            }
                            stream.synchronize().unwrap();
                            times
                                .lock()
                                .unwrap()
                                .push(started.elapsed().as_secs_f64() / f64::from(reps) * 1e6);
                        });
                    }
                });
                let worst = times.into_inner().unwrap().into_iter().fold(0.0, f64::max);
                let bytes: usize = plan(0).iter().map(|s| s.1).sum();
                println!(
                    "  {label}: {worst:.0} us, {:.1} GB/s a rank",
                    bytes as f64 / (worst * 1e-6) / 1e9
                );
            }
        }
        copy_engine_patterns(&cards, &sources, &sinks)?;
    }
    Ok(())
}

/// **The pairwise exchange's patterns on the copy engines**, every rank at once on a thread of its own, each rank's copies
/// to its peers queued on a stream of its own card (cuMemcpyPeerAsync, so the two directions of a pair and the pairs run at
/// once; cuMemcpyPeer would order each copy after both cards' pending work), into a sink of its own on the peer, after a
/// spin kernel on every card: each rank's time and rate for its own direction (rank to peer), the median of `REPS` after
/// warm-ups; and one pair at a time, each direction alone, for comparison.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::cast_precision_loss)]
fn copy_engine_patterns(
    cards: &[std::sync::Arc<tenta_backend_nvidia::driver::Card>],
    sources: &[tenta_backend_nvidia::driver::DeviceBuffer],
    sinks: &[tenta_backend_nvidia::driver::DeviceBuffer],
) -> Result<(), Box<dyn std::error::Error>> {
    use std::{sync::Barrier, time::Instant};
    use tenta_backend_nvidia::driver::Arg;
    const REPS: usize = 50;
    const STEP_1: usize = 5_242_880;
    const STEP_2: usize = 2_621_440;
    let n = cards.len();
    // the pairs are the pairwise exchange's of four ranks
    assert_eq!(n, 4, "the exchange's patterns are of four ranks");
    let modules: Vec<_> = cards
        .iter()
        .map(|c| c.load_ptx(SPIN))
        .collect::<Result<_, _>>()?;
    let spins: Vec<_> = modules
        .iter()
        .map(|m| m.function("spin"))
        .collect::<Result<_, _>>()?;
    // 900M SM cycles, about half a second at the boost clock, every card at once
    let wake = || -> Result<(), Box<dyn std::error::Error>> {
        let streams: Vec<_> = cards
            .iter()
            .map(|c| c.create_stream(tenta_backend_nvidia::driver::StreamKind::blocking()))
            .collect::<Result<_, _>>()?;
        for (spin, stream) in spins.iter().zip(&streams) {
            spin.launch(
                [1, 1, 1],
                [1, 1, 1],
                0,
                &[Arg::U64(900_000_000)],
                Some(stream),
            )?;
        }
        for stream in &streams {
            stream.synchronize()?;
        }
        Ok(())
    };
    let median = |mut times: Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    let gbs = |bytes: usize, us: f64| bytes as f64 / (us * 1e-6) / 1e9;
    println!(
        "== copy engine, one pair at a time, one direction alone (cuMemcpyPeerAsync on the sender's stream, median of {REPS}, GB/s)"
    );
    for (from, to) in [(0, 1), (2, 3), (0, 2), (1, 3)] {
        for (a, b) in [(from, to), (to, from)] {
            wake()?;
            let stream =
                cards[a].create_stream(tenta_backend_nvidia::driver::StreamKind::blocking())?;
            let bytes = STEP_1 + STEP_2;
            let mut times = Vec::with_capacity(REPS);
            for round in 0..REPS + 5 {
                let started = Instant::now();
                sinks[b].copy_from_async(&sources[a], bytes, &stream)?;
                stream.synchronize()?;
                if round >= 5 {
                    times.push(started.elapsed().as_secs_f64() * 1e6);
                }
            }
            let us = median(times);
            println!(
                "  rank {a} -> rank {b}, {bytes} B: {us:.0} us, {:.1} GB/s",
                gbs(bytes, us)
            );
        }
    }
    // every rank's copies in turn, every rank at once: (label, per-rank list of (peer, bytes))
    let patterns: Vec<(&str, Box<dyn Fn(usize) -> Vec<(usize, usize)>>)> = vec![
        (
            "(0,1)+(2,3) both ways, 7.86 MB a rank",
            Box::new(|r| vec![(r ^ 1, STEP_1 + STEP_2)]),
        ),
        (
            "(0,2)+(1,3) both ways, 7.86 MB a rank",
            Box::new(|r| vec![(r ^ 2, STEP_1 + STEP_2)]),
        ),
        (
            "step 1 (0,1)+(2,3), 5.24 MB a rank",
            Box::new(|r| vec![(r ^ 1, STEP_1)]),
        ),
        (
            "step 2 (0,2)+(1,3), 2.62 MB a rank",
            Box::new(|r| vec![(r ^ 2, STEP_2)]),
        ),
        (
            "steps 1 then 2, 7.86 MB a rank (the pairwise reduce-scatter's bytes)",
            Box::new(|r| vec![(r ^ 1, STEP_1), (r ^ 2, STEP_2)]),
        ),
    ];
    // a sink on every card for every other rank's copies, so no two copies write the same bytes
    let peer_sinks: Vec<Vec<_>> = cards
        .iter()
        .map(|card| {
            (0..n)
                .map(|_| card.alloc(STEP_1 + STEP_2))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<_, _>>()?;
    println!(
        "== copy engine, every rank at once (each rank's own median of {REPS}, its own direction; a step of the exchange ends with the slowest)"
    );
    for (label, plan) in &patterns {
        wake()?;
        let barrier = Barrier::new(n);
        let times = std::sync::Mutex::new(vec![0.0; n]);
        std::thread::scope(|scope| {
            for r in 0..n {
                let steps = plan(r);
                let (barrier, times, peer_sinks) = (&barrier, &times, &peer_sinks);
                scope.spawn(move || {
                    let stream = cards[r]
                        .create_stream(tenta_backend_nvidia::driver::StreamKind::blocking())
                        .expect("a stream of the rank's card");
                    let mut own = Vec::with_capacity(REPS);
                    for round in 0..REPS + 5 {
                        // every round starts together, as a step of the exchange does
                        barrier.wait();
                        let started = Instant::now();
                        for &(peer, bytes) in &steps {
                            peer_sinks[peer][r]
                                .copy_from_async(&sources[r], bytes, &stream)
                                .expect("cuMemcpyPeerAsync");
                        }
                        stream.synchronize().expect("the rank's copies");
                        if round >= 5 {
                            own.push(started.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    times.lock().unwrap()[r] = median(own);
                });
            }
        });
        let bytes: usize = plan(0).iter().map(|s| s.1).sum();
        let times = times.into_inner().unwrap();
        let line: Vec<String> = times
            .iter()
            .enumerate()
            .map(|(r, us)| format!("rank {r} {us:.0} us {:.1} GB/s", gbs(bytes, *us)))
            .collect();
        println!("  {label}: {}", line.join(", "));
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
