// =============================================================================
// File: w4a8_bench.rs
// Description: Diagnostic benchmark of the W4A8 expert kernels (not a gate result): the host's plain stream-read bandwidth, then one Qwen3.8-Flash-Next expert unit (2,611,200 bytes) at 1, 2, 4, 8 and 16 rows on each kernel path (AVX-512 VNNI, AVX-512, AVX2, NEON), single thread and across 6, 16, 18 and 32 threads where the host has them (each thread its own experts), with the weights cold in DRAM, plus one expert split over the worker pool (the miss latency) and the L3-resident compute ceiling.
// Example: cargo run --release -p tenta-w4a8 --example w4a8_bench -- [--quick] [--path neon-dot]
// =============================================================================

use std::hint::black_box;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tenta_cpu_simd::Isa;
use tenta_cpu_simd::pool::{LoadSignal, PoolConfig, WorkerPool};
use tenta_w4a8::layout::{ROW_GROUP, TILE_BYTES, TILE_CODE_BYTES};
use tenta_w4a8::{
    Expert, ExpertScratch, ExpertShape, KernelPath, QuantizedRows, expert_on, gated_silu,
    product_on, unit_bytes,
};

/// Distinct units cycled through, so every expert reads its weights from DRAM (64 MiB of L3).
const UNITS: usize = 384;
const SHAPE: ExpertShape = ExpertShape::FLASH_NEXT;
/// The named SIMD paths, in the order the tables print them (each where the CPU runs it).
const PATHS: [KernelPath; 4] = [
    KernelPath::Avx512Vnni,
    KernelPath::Avx512,
    KernelPath::Avx2,
    KernelPath::NeonDot,
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Random code bytes and E8M0 bytes in `121..=128` (the layout's scale bytes at their places).
fn random_units(count: usize, unit: usize) -> Vec<u8> {
    let mut bytes = vec![0_u8; count * unit];
    std::thread::scope(|scope| {
        for (t, part) in bytes.chunks_mut(unit * count.div_ceil(16)).enumerate() {
            scope.spawn(move || {
                let mut s = SplitMix64(t as u64 + 1);
                for word in part.chunks_mut(8) {
                    let v = s.next().to_le_bytes();
                    word.copy_from_slice(&v[..word.len()]);
                }
                for u in part.chunks_mut(unit) {
                    let planes =
                        (TILE_BYTES * (2 * SHAPE.intermediate / ROW_GROUP) * (SHAPE.hidden / 32))
                            + TILE_BYTES * (SHAPE.hidden / ROW_GROUP) * (SHAPE.intermediate / 32);
                    for tile in u[..planes].chunks_mut(TILE_BYTES) {
                        for e in &mut tile[TILE_CODE_BYTES..] {
                            *e = 121 + (*e & 7);
                        }
                    }
                }
            });
        }
    });
    bytes
}

/// The best of three passes of a plain read of `buffer` over `threads` threads, in GB/s.
fn stream_read(buffer: &[u64], threads: usize) -> f64 {
    let mut best = 0.0_f64;
    for _ in 0..3 {
        let start = Instant::now();
        std::thread::scope(|scope| {
            for part in buffer.chunks(buffer.len().div_ceil(threads)) {
                scope.spawn(move || {
                    let mut acc = [0_u64; 8];
                    for chunk in part.as_chunks::<8>().0 {
                        for (a, v) in acc.iter_mut().zip(chunk) {
                            *a = a.wrapping_add(*v);
                        }
                    }
                    black_box(acc);
                });
            }
        });
        let seconds = start.elapsed().as_secs_f64();
        best = best.max((buffer.len() * 8) as f64 / seconds / 1e9);
    }
    best
}

fn activations(rows: usize, seed: u64) -> QuantizedRows {
    let mut s = SplitMix64(seed);
    let mut x = QuantizedRows::new(rows, SHAPE.hidden).expect("rows");
    for r in 0..rows {
        let values: Vec<f32> = (0..SHAPE.hidden)
            .map(|_| ((s.next() >> 40) as f32 / 8_388_608.0) - 1.0)
            .collect();
        x.quantize(r, &values).expect("a row");
    }
    x
}

/// Microseconds per expert and GB/s of weights for `threads` threads each running its own experts.
fn throughput(
    isa: Isa,
    path: KernelPath,
    units: &[Expert<'_>],
    rows: usize,
    threads: usize,
    hot: bool,
) -> (f64, f64) {
    let budget = Duration::from_millis(if threads == 1 { 400 } else { 600 });
    let per_thread: Vec<(usize, Duration)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let x = activations(rows, 77 + t as u64);
                    let xs = x.rows(0..rows).expect("rows");
                    let mut scratch = ExpertScratch::new(SHAPE, rows).expect("scratch");
                    let mut y = vec![0.0_f32; rows * SHAPE.hidden];
                    // Each thread walks its own disjoint run of units in order, so no unit is read by
                    // two threads and a unit's reuse distance is all the units (far past the L3).
                    let share = units.len() / threads;
                    let pick = |i: usize| {
                        if hot {
                            t % units.len()
                        } else {
                            t * share + i % share
                        }
                    };
                    for i in 0..4 {
                        expert_on(isa, path, &units[pick(i)], &xs, &mut scratch, &mut y)
                            .expect("expert");
                    }
                    let start = Instant::now();
                    let mut done = 0;
                    while start.elapsed() < budget {
                        for _ in 0..8 {
                            expert_on(isa, path, &units[pick(done)], &xs, &mut scratch, &mut y)
                                .expect("expert");
                            done += 1;
                        }
                    }
                    black_box(&y);
                    (done, start.elapsed())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a thread"))
            .collect()
    });
    let bytes = unit_bytes(SHAPE.hidden, SHAPE.intermediate).expect("unit") as f64;
    let wall = per_thread
        .iter()
        .map(|(_, d)| d.as_secs_f64())
        .fold(0.0, f64::max);
    let experts: usize = per_thread.iter().map(|(n, _)| n).sum();
    let mean_us = per_thread
        .iter()
        .map(|(n, d)| d.as_secs_f64() / *n as f64 * 1e6)
        .sum::<f64>()
        / threads as f64;
    (mean_us, experts as f64 * bytes / wall / 1e9)
}

/// One expert split over `participants` of the pool: microseconds per expert (the miss latency).
fn split_latency(
    pool: &WorkerPool,
    isa: Isa,
    units: &[Expert<'_>],
    rows: usize,
    participants: usize,
) -> f64 {
    let x = activations(rows, 5);
    let xs = x.rows(0..rows).expect("rows");
    let inter = SHAPE.intermediate;
    let gu_groups = 2 * inter / ROW_GROUP;
    let dn_groups = SHAPE.hidden / ROW_GROUP;
    let slices = participants;
    let cut = |groups: usize, k: usize| groups * k / slices..groups * (k + 1) / slices;
    let gu_out: Vec<Mutex<Vec<f32>>> = (0..slices)
        .map(|k| Mutex::new(vec![0.0; rows * cut(gu_groups, k).len() * ROW_GROUP]))
        .collect();
    let dn_out: Vec<Mutex<Vec<f32>>> = (0..slices)
        .map(|k| Mutex::new(vec![0.0; rows * cut(dn_groups, k).len() * ROW_GROUP]))
        .collect();
    let mut gu = vec![0.0_f32; rows * 2 * inter];
    let mut gated = vec![0.0_f32; inter];
    let mut a = QuantizedRows::new(rows, inter).expect("a");
    let mut run = |unit: &Expert<'_>| {
        let mut lease = pool.lease_spanning(participants);
        lease.run(slices, &|k| {
            let groups = cut(gu_groups, k);
            let mut out = gu_out[k].lock().expect("a slice");
            product_on(isa, KernelPath::Auto, unit.gate_up(), &xs, groups, &mut out)
                .expect("gate-up");
        });
        for (k, slice) in gu_out.iter().enumerate() {
            let out = slice.lock().expect("a slice");
            let groups = cut(gu_groups, k);
            let width = groups.len() * ROW_GROUP;
            for r in 0..rows {
                gu[r * 2 * inter + groups.start * ROW_GROUP..][..width]
                    .copy_from_slice(&out[r * width..(r + 1) * width]);
            }
        }
        for r in 0..rows {
            let (g, u) = gu[r * 2 * inter..(r + 1) * 2 * inter].split_at(inter);
            gated_silu(isa, g, u, &mut gated).expect("silu");
            a.quantize(r, &gated).expect("a");
        }
        let az = a.rows(0..rows).expect("a rows");
        lease.run(slices, &|k| {
            let groups = cut(dn_groups, k);
            let mut out = dn_out[k].lock().expect("a slice");
            product_on(isa, KernelPath::Auto, unit.down(), &az, groups, &mut out).expect("down");
        });
        black_box(&dn_out);
    };
    for i in 0..8 {
        run(&units[i % units.len()]);
    }
    let start = Instant::now();
    let mut done = 0;
    while start.elapsed() < Duration::from_millis(400) {
        run(&units[(done * 13) % units.len()]);
        done += 1;
    }
    start.elapsed().as_secs_f64() / done as f64 * 1e6
}

fn main() {
    let isa = Isa::detect();
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!(
        "w4a8_bench (diagnostic): level {:?}, auto path {}, loadavg {}",
        isa.level(),
        KernelPath::Auto.resolved(isa).name(),
        load.trim()
    );
    let unit = unit_bytes(SHAPE.hidden, SHAPE.intermediate).expect("unit");
    println!(
        "expert unit {unit} bytes, {UNITS} distinct units ({:.0} MiB)",
        (UNITS * unit) as f64 / 1048576.0
    );

    // `--quick`: the single-thread rows of the served path only; `--path <name>` names the path the
    // tables measure (one of the names `KernelPath::name` gives) in place of every path.
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let named = args
        .iter()
        .position(|a| a == "--path")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str);
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    // Thread counts that fit both hosts (an Apple M5 Max has 18 cores, 6 of them the big ones; the
    // Ryzen 9 7950X 16 cores, 32 threads), each counted only where the host has that many.
    let fits = |t: &usize| *t <= cores;
    let buffer: Vec<u64> = (0..(1_usize << 28)).map(|i| i as u64).collect(); // 2 GiB
    for threads in [1, 2, 4, 6, 8, 16, 18, 32]
        .into_iter()
        .filter(fits)
        .filter(|t| !quick || *t == 1)
    {
        println!(
            "stream read, {threads:2} threads: {:6.1} GB/s",
            stream_read(&buffer, threads)
        );
    }
    drop(buffer);

    let bytes = random_units(UNITS, unit);
    let units: Vec<Expert<'_>> = bytes
        .chunks_exact(unit)
        .map(|u| Expert::from_unit(u, SHAPE).expect("a unit"))
        .collect();

    println!("\n| path | threads | rows | us/expert | GB/s of weights |");
    println!("|---|---:|---:|---:|---:|");
    let served = KernelPath::Auto.resolved(isa);
    let measured = |path: KernelPath| match named {
        Some(name) => path.name() == name,
        None => !quick || path == served,
    };
    for path in PATHS {
        if !path.available(isa) || !measured(path) {
            continue;
        }
        for threads in [1, 6, 16, 18, 32]
            .into_iter()
            .filter(fits)
            .filter(|t| !quick || *t == 1)
        {
            for rows in [1, 2, 4, 8, 16] {
                let (us, gbs) = throughput(isa, path, &units, rows, threads, false);
                println!(
                    "| {} | {threads} | {rows} | {us:.1} | {gbs:.1} |",
                    path.name()
                );
            }
        }
    }
    if quick {
        return;
    }
    let (us, gbs) = throughput(isa, KernelPath::Scalar, &units, 1, 1, false);
    println!("| scalar | 1 | 1 | {us:.1} | {gbs:.2} |");

    println!("\nL3-resident (one unit per thread, reused): the compute ceiling");
    println!("| path | threads | rows | us/expert | GB/s of weights |");
    println!("|---|---:|---:|---:|---:|");
    for path in PATHS {
        if !path.available(isa) || named.is_some_and(|name| path.name() != name) {
            continue;
        }
        for rows in [1, 2, 4, 8, 16] {
            let (us, gbs) = throughput(isa, path, &units, rows, 1, true);
            println!("| {} | 1 | {rows} | {us:.1} | {gbs:.1} |", path.name());
        }
    }

    println!("\nOne expert split over the pool (cold weights): the miss latency");
    let pool = WorkerPool::new(PoolConfig {
        load: LoadSignal::Ignore,
        ..PoolConfig::default()
    });
    println!("| participants | rows | us/expert | GB/s of weights |");
    println!("|---:|---:|---:|---:|");
    for participants in [1, 4, 8, 16] {
        for rows in [1, 4, 8] {
            let us = split_latency(&pool, isa, &units, rows, participants);
            println!(
                "| {participants} | {rows} | {us:.1} | {:.1} |",
                unit as f64 / us / 1e3
            );
        }
    }
}
