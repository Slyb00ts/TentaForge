// =============================================================================
// File: jpeg_parallel.rs
// Description: The JPEG decoder on several participants (TF-P02-080 slice C) against its one-thread decode: the same pixels or the same refusal at 1, 2, 3 and 8 participants and every instruction-set level, over generated sampling, restart, progressive and multi-scan corpora, seeded corruptions, restart-marker damage at random sizes, every failing allocation, a pool leased only for the parallel phase, and (ignored) the photographs and the real-encoder corpus.
// Example: cargo test -p tenta-tensor-processors --test jpeg_parallel
//          TENTA_JPEG_PHOTOS=<dir> cargo test --release -p tenta-tensor-processors --test jpeg_parallel -- --ignored
// =============================================================================

//! **The reference** is the one-thread decode at the scalar level (`decode_rgb_at`), which the
//! differential suite holds equal to the `image-decode` v1 oracle. Every other way — a lease of
//! 1, 2, 3 or 8 participants at every level this CPU has — must return the same bytes or the
//! same refusal, refusal text included.
//!
//! **The pool** is this binary's own (seven workers, one cache domain, outside load ignored), so a
//! lease is granted exactly what it asks while no other test of the binary holds one; each test
//! asserts its grant.

mod jpeg_writer;

use jpeg_writer::{Coding, Component, Rng, Scan, Spec, Style, coefficients, encode, quant_table};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_cpu_simd::topology::{CacheDomain, CpuTopology};
use tenta_cpu_simd::{Isa, WorkerPool};
use tenta_tensor_processors::jpeg::{
    DecodeStage, StageClock, decode_rgb_at, decode_rgb_leased, decode_rgb_pooled,
};
use tenta_tensor_processors::{IMAGE_LIMITS, ImageHeader, ImageRefusal};

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize)> = const { Cell::new((false, 0, 0)) };
    static FAIL_AT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call is forwarded unchanged to the system allocator (or refused with a null
// pointer, which `GlobalAlloc` permits); the thread-local counters are only read and written with
// `try_with`, so a call during thread teardown is still forwarded.
unsafe impl GlobalAlloc for PeakCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let fail = FAIL_AT
            .try_with(|f| {
                let n = f.get();
                if n == 0 {
                    return false;
                }
                f.set(n - 1);
                n == 1
            })
            .unwrap_or(false);
        if fail {
            return std::ptr::null_mut();
        }
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current)));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PEAK_COUNTING: PeakCounting = PeakCounting;

fn counted<T>(work: impl FnOnce() -> T) -> (T, usize) {
    TRACK.with(|track| track.set((true, 0, 0)));
    let result = work();
    let (_, _, peak) = TRACK.with(|track| track.replace((false, 0, 0)));
    (result, peak)
}

/// The binary's pool, and a lock so that one test at a time leases from it (a lease's grant
/// shrinks while another is in flight).
fn pool() -> (&'static WorkerPool, MutexGuard<'static, ()>) {
    static POOL: OnceLock<WorkerPool> = OnceLock::new();
    static TURN: Mutex<()> = Mutex::new(());
    let pool = POOL.get_or_init(|| {
        WorkerPool::new(PoolConfig {
            workers: Some(7),
            load: LoadSignal::Ignore,
            pin_to_domains: false,
            topology: Some(CpuTopology::from_domains(
                vec![CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: 8,
                }],
                false,
            )),
            ..PoolConfig::default()
        })
    });
    (pool, TURN.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The participant counts every file is decoded with.
const PARTICIPANTS: [usize; 4] = [1, 2, 3, 8];

/// Every level this CPU has, scalar first.
fn levels() -> Vec<Isa> {
    let isa = Isa::detect();
    isa.available_levels()
        .map(|level| isa.restricted_to(level).expect("an available level"))
        .collect()
}

/// The one-thread scalar decode, after asserting that every participant count at every level
/// returns the same.
fn all_ways(pool: &WorkerPool, bytes: &[u8], label: &str) -> Result<Vec<u8>, ImageRefusal> {
    let header = ImageHeader::read(bytes, &IMAGE_LIMITS)?;
    let levels = levels();
    let reference = decode_rgb_at(bytes, &header, levels[0], &mut ());
    for participants in PARTICIPANTS {
        let mut lease = pool.lease(participants);
        assert_eq!(lease.participants(), participants, "{label}: the grant");
        for isa in &levels {
            let result = decode_rgb_leased(bytes, &header, *isa, &mut lease, &mut ());
            assert!(
                result == reference,
                "{label}: {participants} participants at {} decode differently: {:?} against {:?}",
                isa.level().name(),
                result.as_ref().map(Vec::len),
                reference.as_ref().map(Vec::len),
            );
        }
    }
    reference
}

/// Asserts that the pool ran at least `at_least` parallel steps since `before` (the decodes did
/// go parallel).
fn assert_parallel(pool: &WorkerPool, before: u64, at_least: u64) {
    let steps = pool.stats().parallel_steps - before;
    assert!(
        steps >= at_least,
        "{steps} parallel steps, expected {at_least}"
    );
}

fn spec(
    width: u16,
    height: u16,
    factors: &[(u8, u8)],
    coding: Coding,
    scans: Vec<Scan>,
    restart: u16,
    rng: &mut Rng,
) -> Spec {
    let components: Vec<Component> = factors
        .iter()
        .enumerate()
        .map(|(i, &(h, v))| Component {
            id: i as u8 + 1,
            h,
            v,
            tq: (i.min(1)) as u8,
        })
        .collect();
    let tables = if components.len() > 1 { 2 } else { 1 };
    Spec {
        width,
        height,
        components,
        coding,
        scans,
        restart,
        quant: (0..tables)
            .map(|slot| (slot as u8, false, quant_table(rng, false)))
            .collect(),
        adobe: None,
        exif_orientation: None,
        jfif: true,
    }
}

/// The samplings compared: grey, 4:4:4, the common subsamplings, a vertical-only filter, both
/// filters with a 4 × 4 luma, and a replicated component.
fn samplings() -> Vec<Vec<(u8, u8)>> {
    vec![
        vec![(1, 1)],
        vec![(1, 1), (1, 1), (1, 1)],
        vec![(2, 2), (1, 1), (1, 1)],
        vec![(2, 1), (1, 1), (1, 1)],
        vec![(1, 2), (1, 1), (1, 1)],
        vec![(2, 2), (2, 1), (1, 1)],
        vec![(4, 2), (2, 1), (2, 1)],
        vec![(4, 1), (1, 1), (1, 1)],
        vec![(2, 2), (2, 2), (2, 2)],
    ]
}

/// The MCU row's width in MCUs of a spec.
fn mcu_x(width: u16, factors: &[(u8, u8)]) -> u16 {
    let h_max = if factors.len() == 1 {
        1
    } else {
        factors.iter().map(|f| u16::from(f.0)).max().unwrap_or(1)
    };
    width.div_ceil(8 * h_max)
}

/// **Sequential files with and without restarts decode the same on every participant count**:
/// every sampling above at a narrow-tall, a square and a wide size, with no restart interval, an
/// interval of one MCU, of three, of a whole MCU row, of half a row, of a row and a half, and of
/// several rows; ordinary, extreme and flat coefficients.
///
/// **Mutations.** Shift a chunk's halo band by one, split the restart walk at the wrong marker,
/// skip the predictor reset of a chunk that starts after an `RSTn`, or drop the restart rule in
/// the chunk decoder: pixels differ from the one-thread decode.
#[test]
fn sequential_files_decode_the_same_on_every_participant_count() {
    let (pool, _turn) = pool();
    let mut rng = Rng(20261013);
    let mut compared = 0;
    let before = pool.stats().parallel_steps;
    for factors in samplings() {
        for (w, h) in [(24_u16, 260_u16), (130, 97), (300, 41)] {
            let row = mcu_x(w, &factors);
            let mut restarts = vec![0, 1, 3, row, row.div_ceil(2), row + row / 2, 3 * row];
            restarts.dedup();
            for restart in restarts {
                for style in [Style::Photo, Style::Extreme, Style::Flat] {
                    let coding = if style == Style::Extreme {
                        Coding::Extended
                    } else {
                        Coding::Baseline
                    };
                    let n = factors.len();
                    let s = spec(
                        w,
                        h,
                        &factors,
                        coding,
                        vec![Scan::sequential((0..n).collect())],
                        restart,
                        &mut rng,
                    );
                    let file = encode(&s, &coefficients(&s, rng.next(), style));
                    let label = format!("{w}x{h} {factors:?} rst{restart} {style:?}");
                    if all_ways(pool, &file, &label).is_ok() {
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 400, "{compared} files decoded");
    // Three participant counts above one, at every level, for every decoded file.
    assert_parallel(pool, before, 3 * compared);
}

/// **Progressive and multi-scan files decode the same on every participant count**: both
/// progressive scripts with and without restarts on every sampling above, and sequential files of
/// one scan per component.
#[test]
fn progressive_and_multi_scan_files_decode_the_same_on_every_participant_count() {
    let (pool, _turn) = pool();
    let mut rng = Rng(777_2026);
    let mut compared = 0;
    let before = pool.stats().parallel_steps;
    for factors in samplings() {
        let n = factors.len();
        for (w, h) in [(24_u16, 260_u16), (130, 97)] {
            for scans in [
                jpeg_writer::default_progression(n),
                jpeg_writer::deep_progression(n, 2),
            ] {
                for restart in [0_u16, 2] {
                    let s = spec(
                        w,
                        h,
                        &factors,
                        Coding::Progressive,
                        scans.clone(),
                        restart,
                        &mut rng,
                    );
                    let file = encode(&s, &coefficients(&s, rng.next(), Style::Photo));
                    let label = format!(
                        "progressive {w}x{h} {factors:?} {} rst{restart}",
                        scans.len()
                    );
                    if all_ways(pool, &file, &label).is_ok() {
                        compared += 1;
                    }
                }
            }
        }
    }
    for (w, h) in [(24_u16, 260_u16), (130, 97)] {
        // A restart interval of one MCU row: the scans' MCU counts are whole intervals.
        for restart in [0_u16, mcu_x(w, &[(1, 1)])] {
            let s = spec(
                w,
                h,
                &[(1, 1), (1, 1), (1, 1)],
                Coding::Baseline,
                vec![
                    Scan::sequential(vec![0]),
                    Scan::sequential(vec![2]),
                    Scan::sequential(vec![1]),
                ],
                restart,
                &mut rng,
            );
            let file = encode(&s, &coefficients(&s, rng.next(), Style::Photo));
            let label = format!("multi-scan {w}x{h} rst{restart}");
            all_ways(pool, &file, &label).expect("a multi-scan file decodes");
            compared += 1;
        }
    }
    assert!(compared > 60, "{compared} files decoded");
    assert_parallel(pool, before, 3 * compared);
}

/// The entropy-coded data of a file's (first) scan: from after its SOS segment to its EOI.
fn scan_data(file: &[u8]) -> std::ops::Range<usize> {
    let mut at = 2;
    while at + 4 <= file.len() {
        let length = usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
        if file[at + 1] == 0xDA {
            return at + 2 + length..file.len() - 2;
        }
        at += 2 + length;
    }
    panic!("no scan");
}

/// One corruption of `file`, inside its entropy-coded data when `data` (so the walk admits it and
/// the decoder meets it), or anywhere.
fn corrupt(file: &[u8], rng: &mut Rng, data: bool) -> Vec<u8> {
    let mut out = file.to_vec();
    let range = if data { scan_data(file) } else { 2..file.len() };
    if range.is_empty() {
        return out;
    }
    let at = range.start + rng.below((range.end - range.start) as u64) as usize;
    match rng.below(6) {
        0 => out[at] ^= 1 << rng.below(8),
        1 => out[at] = 0xFF,
        2 => {
            // A restart marker, or another marker, where data belongs.
            let code = [0xD0, 0xD3, 0xD9, 0xC4, 0xFE][rng.below(5) as usize];
            out.splice(at..at, [0xFF, code]);
        }
        3 => {
            let end = (at + 1 + rng.below(48) as usize).min(range.end);
            out.drain(at..end);
        }
        4 => {
            let end = (at + 1 + rng.below(48) as usize).min(range.end);
            for b in &mut out[at..end] {
                *b = rng.next() as u8;
            }
        }
        _ => out.truncate(at),
    }
    out
}

/// The corruption corpus: restart files whose interval divides the MCU row (the marker walk), a
/// restart file whose interval does not, files without restarts, subsampled with halos, and a
/// progressive file.
fn corruption_corpus(rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut files = Vec::new();
    for (w, h, factors, restart) in [
        (96_u16, 120_u16, vec![(1_u8, 1_u8), (1, 1), (1, 1)], 12_u16),
        (96, 120, vec![(1, 1), (1, 1), (1, 1)], 3),
        (96, 120, vec![(2, 2), (1, 1), (1, 1)], 6),
        (96, 120, vec![(2, 2), (1, 1), (1, 1)], 0),
        (80, 130, vec![(1, 2), (1, 1), (1, 1)], 7),
        (64, 200, vec![(1, 1)], 8),
        (64, 200, vec![(1, 1)], 0),
    ] {
        let n = factors.len();
        let s = spec(
            w,
            h,
            &factors,
            Coding::Baseline,
            vec![Scan::sequential((0..n).collect())],
            restart,
            rng,
        );
        files.push(encode(&s, &coefficients(&s, rng.next(), Style::Photo)));
    }
    let s = spec(
        64,
        96,
        &[(2, 2), (1, 1), (1, 1)],
        Coding::Progressive,
        jpeg_writer::default_progression(3),
        4,
        rng,
    );
    files.push(encode(&s, &coefficients(&s, rng.next(), Style::Photo)));
    files
}

/// **A corrupted file is refused, or decoded, the same on every participant count**: corruptions
/// inside the entropy-coded data (a flipped bit, a stray `0xFF`, an inserted restart or other
/// marker, deleted or noisy bytes, a truncation) and anywhere in the file; the refusal text is
/// the one-thread decoder's (its earliest band). Every decode on 8 participants stays within the
/// header's demand on this thread (where the lease's scratch is allocated).
///
/// **Mutations.** Report the first refusal any chunk meets instead of the earliest band's, or let
/// a chunk past an earlier refusal publish its own: a refusal text differs.
#[test]
fn corrupted_files_are_refused_the_same_on_every_participant_count() {
    let (decoded, refused, slowest) = corruption_rounds(0xC0FFEE, 1500);
    println!("decoded {decoded}, refused {refused}, slowest {slowest:?}");
    assert!(decoded > 100 && refused > 100, "{decoded} {refused}");
}

/// The long run of the corruption control: `TENTA_FUZZ_ITERATIONS` rounds from `TENTA_FUZZ_SEED`.
#[test]
#[ignore = "the long run; TENTA_FUZZ_ITERATIONS and TENTA_FUZZ_SEED set its size and seed"]
fn long_run() {
    let count = std::env::var("TENTA_FUZZ_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    let seed = std::env::var("TENTA_FUZZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let (decoded, refused, slowest) = corruption_rounds(seed, count);
    println!(
        "jpeg_parallel long run: seed {seed}, {count} rounds: decoded {decoded}, refused {refused}, slowest 8-participant decode {slowest:?}"
    );
}

/// `count` corruption rounds from `seed`: (decoded, refused, slowest decode on eight participants).
fn corruption_rounds(seed: u64, count: u64) -> (u64, u64, std::time::Duration) {
    let (pool, _turn) = pool();
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let files = corruption_corpus(&mut rng);
    let (mut decoded, mut refused) = (0, 0);
    let mut slowest = std::time::Duration::ZERO;
    for round in 0..count {
        let base = &files[rng.below(files.len() as u64) as usize];
        let file = corrupt(base, &mut rng, round % 4 != 0);
        let Ok(header) = ImageHeader::read(&file, &IMAGE_LIMITS) else {
            continue;
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            all_ways(pool, &file, &format!("seed {seed} round {round}"))
        }));
        match outcome {
            Ok(Ok(_)) => decoded += 1,
            Ok(Err(_)) => refused += 1,
            Err(payload) => std::panic::resume_unwind(payload),
        }
        let mut lease = pool.lease(8);
        let start = std::time::Instant::now();
        let (_, peak) =
            counted(|| decode_rgb_leased(&file, &header, Isa::detect(), &mut lease, &mut ()));
        slowest = slowest.max(start.elapsed());
        assert!(
            peak as u64 <= header.decode_demand(),
            "seed {seed} round {round}: peak {peak} above demand {}",
            header.decode_demand()
        );
    }
    (decoded, refused, slowest)
}

/// **A refusal met by a later chunk is the decode's refusal**: a restart file whose interval in
/// the image's last third has its data replaced by a code no table defines is refused on every
/// participant count with the one-thread decoder's refusal, never decoded.
#[test]
fn a_refusal_in_a_later_chunk_is_the_decodes_refusal() {
    let (pool, _turn) = pool();
    let mut rng = Rng(99);
    let s = spec(
        96,
        240,
        &[(1, 1), (1, 1), (1, 1)],
        Coding::Baseline,
        vec![Scan::sequential(vec![0, 1, 2])],
        12,
        &mut rng,
    );
    let mut file = encode(&s, &coefficients(&s, 5, Style::Photo));
    // The restart markers' offsets; the data after the 25th is overwritten with stuffed ones (no
    // Huffman table codes sixteen ones).
    let data = scan_data(&file);
    let markers: Vec<usize> = (data.start..data.end - 1)
        .filter(|&i| file[i] == 0xFF && (0xD0..=0xD7).contains(&file[i + 1]))
        .collect();
    assert_eq!(markers.len(), 29, "one restart per band");
    let (from, to) = (markers[24] + 2, markers[25]);
    for (i, b) in file[from..to].iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0xFF } else { 0x00 };
    }
    if (to - from) % 2 == 1 {
        file[to - 1] = 0xFE;
    }
    let result = all_ways(pool, &file, "a corrupt late interval");
    assert!(
        matches!(result, Err(ImageRefusal::Malformed(_))),
        "{result:?}"
    );
}

/// **The marker after the scan is the last band's**: a restart file (one interval per band)
/// and a restart file of three intervals a band, whose scan is followed by a marker
/// `image-decode` v1 does not know, are refused on every participant count as the one-thread
/// decoder refuses them; the reader state that finds the marker is the one after the last band.
///
/// **Mutation.** Record the reader after the band before the last: in the second file it meets a
/// restart marker of the last band first, and the file decodes.
#[test]
fn an_unknown_marker_after_a_restart_scan_is_refused_on_every_participant_count() {
    let (pool, _turn) = pool();
    let mut rng = Rng(31);
    // One interval per band (the marker walk), and three intervals in the last band.
    for restart in [8_u16, 3] {
        let s = spec(
            64,
            120,
            &[(1, 1), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![Scan::sequential(vec![0, 1, 2])],
            restart,
            &mut rng,
        );
        let mut file = encode(&s, &coefficients(&s, 1, Style::Photo));
        // Between the scan's data and EOI: an APP3 segment, which the walk admits as metadata
        // and the decoder does not know after a scan.
        let eoi = file.len() - 2;
        file.splice(eoi..eoi, [0xFF, 0xE3, 0x00, 0x02]);
        ImageHeader::read(&file, &IMAGE_LIMITS).expect("the walk admits it");
        let result = all_ways(
            pool,
            &file,
            &format!("an unknown marker after rst{restart}"),
        );
        assert_eq!(
            result,
            Err(ImageRefusal::Malformed(
                "an unknown marker ends a JPEG scan"
            )),
            "rst{restart}"
        );
    }
}

/// **Every allocation can fail on several participants too**: the `n`-th allocation of a decode on
/// 8 participants is refused, for every `n` until the decode makes no more; each refused run
/// returns `ImageAllocation`, and the decode then succeeds with the one-thread pixels.
// Linux only: a `std` `Mutex` of macOS allocates its system lock at first use and aborts the process
// where that allocation is refused, so the parallel decode's per-step slots cannot honour a refused
// allocation there (Linux's futex mutex allocates nothing).
#[cfg(target_os = "linux")]
#[test]
fn every_allocation_of_a_parallel_decode_can_fail() {
    let (pool, _turn) = pool();
    let mut rng = Rng(5);
    for file in corruption_corpus(&mut rng) {
        let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("header");
        let reference = decode_rgb_at(&file, &header, Isa::detect(), &mut ()).expect("decodes");
        let mut lease = pool.lease(8);
        assert_eq!(lease.participants(), 8);
        let mut n = 1;
        loop {
            FAIL_AT.with(|f| f.set(n));
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decode_rgb_leased(&file, &header, Isa::detect(), &mut lease, &mut ())
            }));
            let untouched = FAIL_AT.with(|f| f.replace(0)) > 0;
            let result = result.unwrap_or_else(|_| panic!("allocation {n} panicked"));
            if untouched {
                assert_eq!(result.as_ref().ok(), Some(&reference));
                break;
            }
            assert!(
                matches!(result, Err(ImageRefusal::Allocation { .. })),
                "allocation {n} failed as {result:?}"
            );
            n += 1;
        }
        assert!(n > 8, "the parallel decode allocates its scratch ({n})");
    }
}

/// **The participants' scratch is funded**: a frame whose components are all sampled 4 × 4 holds
/// the largest coefficient segments per participant (sixteen blocks per MCU per component), more
/// than the one-thread decoder's band allowance and its fixed allowance together at this width;
/// on eight participants its peak is within `decode_demand`.
///
/// **Mutation.** Fund only the one-thread decoder's rows in `decode_demand` (drop the parallel
/// scratch term): the peak exceeds the demand.
#[test]
fn the_largest_segments_are_within_the_demand() {
    let (pool, _turn) = pool();
    let mut rng = Rng(4444);
    let s = spec(
        512,
        256,
        &[(4, 4), (4, 4), (4, 4)],
        Coding::Baseline,
        vec![Scan::sequential(vec![0, 1, 2])],
        0,
        &mut rng,
    );
    let file = encode(&s, &coefficients(&s, 3, Style::Photo));
    let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("header");
    let reference = all_ways(pool, &file, "4x4 sampling").expect("decodes");
    let mut lease = pool.lease(8);
    let (result, peak) =
        counted(|| decode_rgb_leased(&file, &header, Isa::detect(), &mut lease, &mut ()));
    assert_eq!(result.expect("decodes"), reference);
    let demand = header.decode_demand();
    println!("4 x 4 sampling on eight participants: peak {peak} B, demand {demand} B");
    assert!(peak as u64 <= demand, "{peak} B past {demand} B");
}

/// Every `.jpg` of `dir` on every participant count and level.
fn directory(dir: &str) {
    let (pool, _turn) = pool();
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .expect("the directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        })
        .collect();
    names.sort();
    let (mut decoded, mut refused) = (0, 0);
    for path in &names {
        let bytes = std::fs::read(path).expect("readable");
        match all_ways(pool, &bytes, &path.display().to_string()) {
            Ok(_) => decoded += 1,
            Err(_) => refused += 1,
        }
    }
    println!(
        "{} files in {dir}: {decoded} decoded identically on 1, 2, 3 and 8 participants at every level, {refused} refused identically",
        names.len()
    );
    assert!(decoded > 0);
}

/// **The photographs and the real-encoder corpus** (`TENTA_JPEG_PHOTOS`, a directory of `.jpg`
/// files in the main checkout's git-ignored raw captures): every file the same on every
/// participant count and level.
#[test]
#[ignore = "needs TENTA_JPEG_PHOTOS (a directory of .jpg files)"]
fn photographs_decode_the_same_on_every_participant_count() {
    directory(&std::env::var("TENTA_JPEG_PHOTOS").expect("TENTA_JPEG_PHOTOS"));
}

/// Records, at each stage lap, how many leases and helpers the pool has granted so far, and the
/// workers held then.
struct LeaseClock<'p> {
    pool: &'p WorkerPool,
    laps: Vec<(DecodeStage, u64, u64, usize)>,
}

impl StageClock for LeaseClock<'_> {
    fn lap(&mut self, stage: DecodeStage) {
        let stats = self.pool.stats();
        self.laps.push((
            stage,
            stats.leases,
            stats.helpers_granted,
            stats.held_workers,
        ));
    }
}

/// **A decode on a pool holds workers only for its parallel phase**: on 1024 × 640 files (two
/// participants asked), the request's lease is in flight from the start (one lease, taken before
/// the first lap) and is widened only after the frame header — and, for a progressive or
/// multi-scan file, after its serial scans: every lap before the last sees no helper granted, the
/// last (after the phase, before the decode returns) sees them granted and given back. **A grant of one is the one-thread
/// decode**: on a pool with no worker the same files decode to the same pixels, a sequential file
/// entropy-decoded once (one entropy lap per band, which only the one-thread path takes).
///
/// **Mutations.** Widen before the header, or before a progressive or multi-scan file's scans: a
/// lap before the last sees a helper. Keep the helpers past the phase: the last lap sees them. Run a grant of one through the chunks: the sequential
/// file's entropy laps are missing.
#[test]
fn a_pool_holds_workers_only_for_the_parallel_phase() {
    let (pool, _turn) = pool();
    let lone = WorkerPool::new(PoolConfig {
        workers: Some(0),
        load: LoadSignal::Ignore,
        pin_to_domains: false,
        ..PoolConfig::default()
    });
    let mut rng = Rng(1013);
    let (w, h) = (1024_u16, 640_u16);
    let files = [
        (
            "sequential 4:2:0",
            vec![(2_u8, 2_u8), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![Scan::sequential(vec![0, 1, 2])],
            0_u16,
            Some(40),
        ),
        (
            "restart 4:4:4",
            vec![(1, 1), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![Scan::sequential(vec![0, 1, 2])],
            128,
            Some(80),
        ),
        (
            "progressive 4:2:0",
            vec![(2, 2), (1, 1), (1, 1)],
            Coding::Progressive,
            jpeg_writer::default_progression(3),
            0,
            None,
        ),
        (
            "multi-scan 4:4:4",
            vec![(1, 1), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![
                Scan::sequential(vec![0]),
                Scan::sequential(vec![1]),
                Scan::sequential(vec![2]),
            ],
            0,
            None,
        ),
    ];
    for (label, factors, coding, scans, restart, entropy_laps) in files {
        let s = spec(w, h, &factors, coding, scans, restart, &mut rng);
        let file = encode(&s, &coefficients(&s, rng.next(), Style::Photo));
        let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("header");
        let reference = decode_rgb_at(&file, &header, Isa::detect(), &mut ()).expect("decodes");

        let before = pool.stats();
        let mut clock = LeaseClock {
            pool,
            laps: Vec::new(),
        };
        let got = decode_rgb_pooled(&file, &header, Isa::detect(), pool, &mut clock);
        assert!(got.as_ref().ok() == Some(&reference), "{label}: pixels");
        let after = pool.stats();
        assert_eq!(after.leases, before.leases + 1, "{label}: one lease");
        assert!(
            after.parallel_steps > before.parallel_steps,
            "{label}: parallel"
        );
        assert!(
            clock
                .laps
                .iter()
                .all(|(_, leases, ..)| *leases == before.leases + 1),
            "{label}: one lease, in flight from the start: {:?}",
            clock.laps
        );
        let (last, earlier) = clock.laps.split_last().expect("laps");
        assert_eq!(last.0, DecodeStage::Output, "{label}");
        assert!(last.2 > before.helpers_granted, "{label}: widened");
        assert_eq!(
            last.3, 0,
            "{label}: the helpers are back when the phase ends"
        );
        assert!(
            earlier
                .iter()
                .all(|(_, _, helpers, held)| *helpers == before.helpers_granted && *held == 0),
            "{label}: workers held before the parallel phase: {:?}",
            clock.laps
        );
        // The workers were returned: the next lease is granted whole.
        assert_eq!(pool.lease(8).participants(), 8, "{label}");

        let mut clock = LeaseClock {
            pool: &lone,
            laps: Vec::new(),
        };
        let got = decode_rgb_pooled(&file, &header, Isa::detect(), &lone, &mut clock);
        assert!(got.as_ref().ok() == Some(&reference), "{label}: alone");
        if let Some(bands) = entropy_laps {
            let entropy = clock
                .laps
                .iter()
                .filter(|(stage, ..)| *stage == DecodeStage::Entropy)
                .count();
            assert_eq!(entropy, bands, "{label}: the one-thread path");
        }
    }
}

/// The entropy-coded data of a file's first scan, for [`damage_restarts`]: empty when it has none.
fn first_scan_data(file: &[u8]) -> std::ops::Range<usize> {
    let mut at = 2;
    while at + 4 <= file.len() {
        let length = usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
        if file[at + 1] == 0xDA {
            return at + 2 + length..file.len() - 2;
        }
        at += 2 + length;
    }
    0..0
}

/// One damage aimed at the restart walk (most of the time, when the scan has restart markers): a
/// wrong `RSTn` number, a missing marker, another marker in its place, an extra marker, fill
/// bytes after it, a shortened interval; else a bit flip, an inserted marker, deleted bytes,
/// stuffed zeros or a truncation in the scan's data.
fn damage_restarts(file: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut out = file.to_vec();
    let r = first_scan_data(file);
    if r.is_empty() {
        return out;
    }
    let rst: Vec<usize> = (r.start..r.end - 1)
        .filter(|&i| out[i] == 0xFF && (0xD0..=0xD7).contains(&out[i + 1]))
        .collect();
    let pick = rng.below(9);
    if !rst.is_empty() && pick < 6 {
        let at = rst[rng.below(rst.len() as u64) as usize];
        match pick {
            0 => out[at + 1] = 0xD0 + rng.below(8) as u8,
            1 => {
                out.drain(at..at + 2);
            }
            2 => {
                out[at + 1] =
                    [0xDC, 0xD9, 0xDA, 0xC4, 0xFE, 0xE1, 0xDD, 0xC0][rng.below(8) as usize]
            }
            3 => {
                out.splice(at..at, [0xFF, 0xD0 + rng.below(8) as u8]);
            }
            4 => {
                out.splice(at + 2..at + 2, [0xFF, 0xFF, 0xFF]);
            }
            _ => {
                let n = 1 + rng.below(6) as usize;
                let start = at.saturating_sub(n).max(r.start);
                out.drain(start..at);
            }
        }
        return out;
    }
    let at = r.start + rng.below((r.end - r.start) as u64) as usize;
    match rng.below(5) {
        0 => out[at] ^= 1 << rng.below(8),
        1 => {
            out.splice(
                at..at,
                [0xFF, [0xD0, 0xD5, 0xDC, 0xD9, 0xFE][rng.below(5) as usize]],
            );
        }
        2 => {
            let end = (at + 1 + rng.below(40) as usize).min(r.end);
            out.drain(at..end);
        }
        3 => {
            out.splice(at..at, [0xFF, 0x00, 0xFF, 0x00]);
        }
        _ => {
            out.truncate(at);
            out.extend_from_slice(&[0xFF, 0xD9]);
        }
    }
    out
}

/// Decodes `file` on three leases of random size (1 to 8) and checks each against the one-thread
/// decode, pixels or refusal, and each peak against the header's demand. `None` when the walk
/// refuses the file.
fn random_leases(pool: &WorkerPool, file: &[u8], rng: &mut Rng, label: &str) -> Option<bool> {
    let header = ImageHeader::read(file, &IMAGE_LIMITS).ok()?;
    let reference = decode_rgb_at(file, &header, Isa::detect(), &mut ());
    for _ in 0..3 {
        let participants = 1 + rng.below(8) as usize;
        let mut lease = pool.lease(participants);
        assert_eq!(lease.participants(), participants, "{label}: the grant");
        let (got, peak) =
            counted(|| decode_rgb_leased(file, &header, Isa::detect(), &mut lease, &mut ()));
        assert!(
            peak as u64 <= header.decode_demand(),
            "{label} on {participants}: peak {peak} above demand {}",
            header.decode_demand()
        );
        assert!(
            got == reference,
            "{label} on {participants}: {:?} against {:?}",
            got.as_ref().map(Vec::len),
            reference.as_ref().map(Vec::len)
        );
    }
    Some(reference.is_ok())
}

/// The samplings of the restart-damage rounds: those above and the less common ones (a 2 × 2
/// grey frame, 1 × 4 and 2 × 4 lumas, chroma sampled unlike each other, a 4 × 4 chroma).
fn every_sampling() -> Vec<Vec<(u8, u8)>> {
    vec![
        vec![(1, 1)],
        vec![(2, 2)],
        vec![(1, 1), (1, 1), (1, 1)],
        vec![(2, 2), (1, 1), (1, 1)],
        vec![(2, 1), (1, 1), (1, 1)],
        vec![(1, 2), (1, 1), (1, 1)],
        vec![(4, 1), (1, 1), (1, 1)],
        vec![(1, 4), (1, 1), (1, 1)],
        vec![(4, 4), (1, 1), (1, 1)],
        vec![(4, 2), (2, 1), (1, 1)],
        vec![(2, 4), (1, 2), (1, 1)],
        vec![(1, 2), (1, 2), (1, 1)],
        vec![(2, 2), (2, 1), (1, 2)],
        vec![(4, 4), (2, 2), (4, 4)],
    ]
}

/// `rounds` rounds from `seed` (the review's differential, `critic_random_differential`): a file of
/// random sampling, size (`big` scales it), restart interval (none, 1, 3, 7, a row, two rows, a
/// row ± 1, three rows, half a row + 1), coding and coefficient style, and four restart-damaged
/// copies, each on three random leases. Returns (clean decoded, clean refused, damaged decoded,
/// damaged refused).
fn restart_damage_rounds(seed: u64, rounds: u64, big: u64) -> (u64, u64, u64, u64) {
    let (pool, _turn) = pool();
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let all = every_sampling();
    let (mut ok, mut bad, mut damaged_ok, mut damaged_bad) = (0, 0, 0, 0);
    for round in 0..rounds {
        let factors = &all[rng.below(all.len() as u64) as usize];
        let w = 1 + rng.below(260 * big) as u16;
        let h = 33 + rng.below(300 * big) as u16;
        let row = mcu_x(w, factors);
        let choices = [
            0,
            1,
            3,
            7,
            row,
            2 * row,
            row + 1,
            row.saturating_sub(1).max(1),
            3 * row,
            row / 2 + 1,
        ];
        let restart = choices[rng.below(choices.len() as u64) as usize];
        let n = factors.len();
        let progressive = rng.below(5) == 0;
        let (coding, scans) = if progressive {
            (Coding::Progressive, jpeg_writer::default_progression(n))
        } else {
            let coding = if rng.below(3) == 1 {
                Coding::Extended
            } else {
                Coding::Baseline
            };
            (coding, vec![Scan::sequential((0..n).collect())])
        };
        let style = [Style::Photo, Style::Extreme, Style::Flat][rng.below(3) as usize];
        let style = if progressive && style == Style::Extreme {
            Style::Photo
        } else {
            style
        };
        let coding = if style == Style::Extreme {
            Coding::Extended
        } else {
            coding
        };
        let s = spec(w, h, factors, coding, scans, restart, &mut rng);
        let file = encode(&s, &coefficients(&s, rng.next(), style));
        let label =
            format!("seed {seed} round {round}: {w}x{h} {factors:?} rst{restart} {coding:?}");
        match random_leases(pool, &file, &mut rng, &label) {
            Some(true) => ok += 1,
            Some(false) => bad += 1,
            None => {}
        }
        for k in 0..4 {
            let damaged = damage_restarts(&file, &mut rng);
            match random_leases(pool, &damaged, &mut rng, &format!("{label} damage {k}")) {
                Some(true) => damaged_ok += 1,
                Some(false) => damaged_bad += 1,
                None => {}
            }
        }
    }
    (ok, bad, damaged_ok, damaged_bad)
}

/// **Restart-marker damage at random sizes decodes the same on every lease** (ported from the
/// slice C review's differential `critic_random_differential`): files of every sampling, random sizes and restart intervals, sequential, extended and progressive, and four
/// damaged copies each, on random leases, pixels or refusal equal to the one-thread decode and
/// every peak within the demand. The bounded run here; `restart_damage_long_run` takes the size
/// from `CRITIC_SEED`, `CRITIC_ROUNDS` and `CRITIC_BIG`.
#[test]
fn restart_damage_at_random_sizes_decodes_the_same_on_every_lease() {
    let (ok, bad, damaged_ok, damaged_bad) = restart_damage_rounds(1, 150, 1);
    println!(
        "clean decoded {ok}, refused {bad}; damaged decoded {damaged_ok}, refused {damaged_bad}"
    );
    assert!(
        ok > 80 && damaged_ok + damaged_bad > 400,
        "{ok} {bad} {damaged_ok} {damaged_bad}"
    );
}

/// The long run of the restart-damage differential.
#[test]
#[ignore = "the long run; CRITIC_SEED, CRITIC_ROUNDS (default 2,000) and CRITIC_BIG set it"]
fn restart_damage_long_run() {
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (seed, rounds, big) = (
        env("CRITIC_SEED", 1),
        env("CRITIC_ROUNDS", 2_000),
        env("CRITIC_BIG", 1),
    );
    let (ok, bad, damaged_ok, damaged_bad) = restart_damage_rounds(seed, rounds, big);
    println!(
        "restart damage long run: seed {seed}, {rounds} rounds, big {big}: clean decoded {ok}, refused {bad}; damaged decoded {damaged_ok}, refused {damaged_bad}"
    );
}
