// =============================================================================
// File: jpeg_hostile.rs
// Description: The project-owned JPEG decoder on hostile input (TF-P02-080 slice B1): seeded corruptions of generated and committed files decode or are refused without a panic, within their decode demand and a fixed number of allocations; every allocation the decoder makes can fail and is refused as an allocation; a long run is ignored by default.
// Example: cargo test -p tenta-tensor-processors --test jpeg_hostile
//          TENTA_FUZZ_ITERATIONS=200000 TENTA_FUZZ_SEED=7 cargo test --release -p tenta-tensor-processors --test jpeg_hostile -- --ignored long_run
// =============================================================================

//! **Mutations** (the TentaDICOM-style mutation test): each round takes one file of the corpus
//! and applies one to four of: a byte flipped at random, a byte set to `0xFF` or `0x00`, a run of
//! bytes inserted or deleted, the file truncated, a marker segment duplicated or moved, an
//! entropy-coded byte range replaced by noise. The header walk then runs; if it admits the file,
//! the decode runs under the counting allocator, inside `catch_unwind`.
//!
//! **What must hold**: no panic; a decode that returns has peaked within the header's
//! `decode_demand`; no decode of these small files makes more than a fixed number of allocations. A corrupt file may
//! decode to any pixels (owner decision 4 pending: decoder-detected malformation is refused, a
//! corruption it cannot detect is decoded as the bits say).

mod common;
mod jpeg_writer;

use common::assert_work_within;
use jpeg_writer::{Coding, Component, Rng, Scan, Spec, Style, coefficients, encode, quant_table};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tenta_tensor_processors::{IMAGE_LIMITS, ImageHeader, ImageRefusal, decode_rgb};

/// The allocations one decode makes beside one for each eight rows: a fixed set of buffers, never one a row, a block or a byte.
const DECODE_ALLOCATIONS: usize = 64;

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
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
            let (on, current, peak, count) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current), count + 1));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak, count) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak, count));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PEAK_COUNTING: PeakCounting = PeakCounting;

fn counted<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let result = work();
    let (_, _, peak, count) = TRACK.with(|track| track.replace((false, 0, 0, 0)));
    (result, peak, count)
}

fn spec(
    w: u16,
    h: u16,
    factors: &[(u8, u8)],
    coding: Coding,
    scans: Vec<Scan>,
    restart: u16,
) -> Spec {
    let mut rng = Rng(u64::from(w) * 31 + u64::from(h));
    Spec {
        width: w,
        height: h,
        components: factors
            .iter()
            .enumerate()
            .map(|(i, &(h, v))| Component {
                id: i as u8 + 1,
                h,
                v,
                tq: i.min(1) as u8,
            })
            .collect(),
        coding,
        scans,
        restart,
        quant: (0..factors.len().min(2))
            .map(|slot| (slot as u8, false, quant_table(&mut rng, false)))
            .collect(),
        adobe: None,
        exif_orientation: None,
        jfif: true,
    }
}

/// The seed files: every decoding mode, with restarts and subsampling.
fn corpus() -> Vec<Vec<u8>> {
    // Pool startup allocates on the calling thread. Finish it before counting or failing
    // individual decode allocations, even when either test runs alone.
    let _ = tenta_cpu_simd::WorkerPool::global();
    let three = vec![0, 1, 2];
    let specs = [
        spec(
            41,
            29,
            &[(2, 2), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![Scan::sequential(three.clone())],
            3,
        ),
        spec(
            33,
            17,
            &[(1, 1), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![Scan::sequential(three.clone())],
            0,
        ),
        spec(
            40,
            24,
            &[(2, 1), (1, 1), (1, 1)],
            Coding::Progressive,
            jpeg_writer::default_progression(3),
            2,
        ),
        spec(
            24,
            40,
            &[(1, 2), (1, 1), (1, 1)],
            Coding::Progressive,
            jpeg_writer::deep_progression(3, 3),
            0,
        ),
        spec(
            19,
            23,
            &[(1, 1)],
            Coding::Progressive,
            jpeg_writer::deep_progression(1, 2),
            1,
        ),
        spec(
            27,
            21,
            &[(1, 1), (1, 1), (1, 1)],
            Coding::Baseline,
            vec![
                Scan::sequential(vec![0]),
                Scan::sequential(vec![2]),
                Scan::sequential(vec![1]),
            ],
            0,
        ),
    ];
    let mut files: Vec<Vec<u8>> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| encode(s, &coefficients(s, i as u64 + 1, Style::Photo)))
        .collect();
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    for name in ["crop.jpg", "crop-progressive.jpg", "crop-gray.jpg"] {
        files.push(std::fs::read(dir.join(name)).expect("fixture"));
    }
    files
}

/// One to four seeded corruptions of `file`.
fn mutate(file: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut out = file.to_vec();
    for _ in 0..1 + rng.below(4) {
        if out.len() < 4 {
            break;
        }
        let at = 2 + rng.below(out.len() as u64 - 2) as usize;
        match rng.below(8) {
            0 => out[at] ^= 1 << rng.below(8),
            1 => out[at] = 0xFF,
            2 => out[at] = 0x00,
            3 => {
                let n = 1 + rng.below(16) as usize;
                let bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
                out.splice(at..at, bytes);
            }
            4 => {
                let end = (at + 1 + rng.below(32) as usize).min(out.len());
                out.drain(at..end);
            }
            5 => out.truncate(at),
            6 => {
                // Duplicate a slice somewhere else (a segment moved or repeated, more or less).
                let end = (at + 1 + rng.below(64) as usize).min(out.len());
                let piece = out[at..end].to_vec();
                let to = 2 + rng.below(out.len() as u64 - 2) as usize;
                out.splice(to..to, piece);
            }
            _ => {
                let end = (at + 1 + rng.below(64) as usize).min(out.len());
                for b in &mut out[at..end] {
                    *b = rng.next() as u8;
                }
            }
        }
    }
    out
}

/// Runs `count` mutations from `seed`; returns (decoded, refused, most allocations of one decode).
fn rounds(seed: u64, count: u64) -> (u64, u64, usize) {
    let files = corpus();
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let (mut decoded, mut refused, mut most) = (0, 0, 0);
    for round in 0..count {
        let base = &files[rng.below(files.len() as u64) as usize];
        let file = mutate(base, &mut rng);
        let outcome = std::panic::catch_unwind(|| {
            let Ok(header) = ImageHeader::read(&file, &IMAGE_LIMITS) else {
                return (false, 0, 0, 0, 0);
            };
            let demand = header.decode_demand();
            let (result, peak, count) = counted(|| decode_rgb(&file, &header));
            (
                result.is_ok(),
                count,
                peak as u64,
                demand,
                header.upright().1 as usize,
            )
        });
        let Ok((ok, count, peak, demand, rows)) = outcome else {
            panic!("seed {seed} round {round}: the decoder panicked");
        };
        assert!(
            peak <= demand,
            "seed {seed} round {round}: peak {peak} above demand {demand}"
        );
        assert_work_within(
            &format!("seed {seed} round {round}"),
            count,
            rows / 8,
            1,
            DECODE_ALLOCATIONS,
        );
        most = most.max(count);
        if ok {
            decoded += 1;
        } else {
            refused += 1;
        }
    }
    (decoded, refused, most)
}

/// **Seeded corruptions never panic** and stay within their demand and a fixed number of allocations: 3,000 rounds over
/// every decoding mode (baseline with restarts, 4:4:4, progressive with restarts, deep successive
/// approximation, grey progressive, sequential scans per component, three fixtures).
///
/// **Mutations.** Index a coefficient past a run, trust a scan's component index, or let a
/// marker's length run past the file: a round panics or is refused differently.
#[test]
fn seeded_corruptions_decode_or_refuse_without_panicking() {
    let (decoded, refused, most) = rounds(20261012, 3000);
    println!("decoded {decoded}, refused {refused}, most allocations {most}");
    assert!(decoded > 0 && refused > 0, "both outcomes are exercised");
}

/// The long run: `TENTA_FUZZ_ITERATIONS` rounds from `TENTA_FUZZ_SEED`.
#[test]
#[ignore = "the long run; TENTA_FUZZ_ITERATIONS and TENTA_FUZZ_SEED set its size and seed"]
fn long_run() {
    let count = std::env::var("TENTA_FUZZ_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100_000);
    let seed = std::env::var("TENTA_FUZZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let (decoded, refused, most) = rounds(seed, count);
    println!(
        "jpeg_hostile long run: seed {seed}, {count} rounds: decoded {decoded}, refused {refused}, most allocations {most}"
    );
}

/// **Every allocation can fail**: for each mode's file, the `n`-th allocation of its decode is
/// refused, for every `n` until the decode makes no more; each refused run returns
/// `ImageAllocation` (never a panic, never another refusal), and the decode then succeeds.
#[test]
fn every_decoder_allocation_can_fail_and_is_refused_as_an_allocation() {
    for (i, file) in corpus().iter().enumerate() {
        let header = ImageHeader::read(file, &IMAGE_LIMITS).expect("header");
        let mut n = 1;
        loop {
            FAIL_AT.with(|f| f.set(n));
            let result = std::panic::catch_unwind(|| decode_rgb(file, &header));
            let untouched = FAIL_AT.with(|f| f.replace(0)) > 0;
            let result = result.unwrap_or_else(|_| panic!("file {i}: allocation {n} panicked"));
            if untouched {
                assert!(result.is_ok(), "file {i}: decodes when nothing fails");
                break;
            }
            assert!(
                matches!(result, Err(ImageRefusal::Allocation { .. })),
                "file {i}: allocation {n} failed as {result:?}"
            );
            n += 1;
        }
        assert!(n > 2, "file {i}: the decode allocates");
    }
}

/// A marker segment: `FF kind`, the length, the body.
fn segment(kind: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFF, kind];
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// A DHT body (`class_id` = `class << 4 | id`) with one symbol per entry of `symbols`, each as
/// `(length, symbol)` in ascending length.
fn dht(class_id: u8, symbols: &[(usize, u8)]) -> Vec<u8> {
    let mut body = vec![class_id];
    let mut counts = [0_u8; 16];
    for (length, _) in symbols {
        counts[length - 1] += 1;
    }
    body.extend_from_slice(&counts);
    body.extend(symbols.iter().map(|(_, s)| *s));
    segment(0xC4, &body)
}

/// Bits (`'0'`/`'1'`) packed MSB first, padded with ones, `FF` stuffed with `00`.
fn pack(bits: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chars = bits.chars().peekable();
    while chars.peek().is_some() {
        let mut byte = 0_u8;
        for _ in 0..8 {
            byte = (byte << 1) | u8::from(chars.next().unwrap_or('1') == '1');
        }
        out.push(byte);
        if byte == 0xFF {
            out.push(0);
        }
    }
    out
}

fn header_prefix(progressive: bool, width: u16, restart: u16) -> Vec<u8> {
    let mut file = vec![0xFF, 0xD8];
    file.extend(segment(0xDB, &[&[0][..], &[255; 64][..]].concat()));
    let mut sof = vec![8, 0, 8];
    sof.extend_from_slice(&width.to_be_bytes());
    sof.extend_from_slice(&[1, 1, 0x11, 0]);
    file.extend(segment(if progressive { 0xC2 } else { 0xC0 }, &sof));
    if restart > 0 {
        file.extend(segment(0xDD, &restart.to_be_bytes()));
    }
    file
}

/// An AC run that lands exactly on coefficient 64 is refused, never wrapped onto the DC
/// coefficient (mutant M4, `k > 63` -> `k > 64`). The AC table's only symbol, `0xF1` (run 15,
/// size 1), is coded with 3 bits (the fused 9-bit lookup) or 10 bits (the slow path); the
/// sequence of four lands at k = 17, 33, 49 and 64.
#[test]
fn an_ac_run_landing_past_coefficient_63_is_refused_on_both_decode_paths() {
    for code_length in [3_usize, 10] {
        let mut file = header_prefix(false, 8, 0);
        file.extend(dht(0x00, &[(1, 0)]));
        // The slow path needs a short code in the table too (the walk refuses a shortest code
        // longer than 9 bits); the 10-bit code is then `1000000000`.
        let (code, table) = if code_length == 3 {
            ("000".to_string(), vec![(3, 0xF1)])
        } else {
            ("1000000000".to_string(), vec![(1, 0x00), (10, 0xF1)])
        };
        file.extend(dht(0x10, &table));
        file.extend(segment(0xDA, &[1, 1, 0x00, 0, 63, 0]));
        let symbol = format!("{code}1");
        file.extend(pack(&format!("0{}", symbol.repeat(4))));
        file.extend([0xFF, 0xD9]);
        let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("the walk admits it");
        let result = decode_rgb(&file, &header);
        assert!(
            matches!(result, Err(ImageRefusal::Malformed(_))),
            "a {code_length}-bit code: {result:?}"
        );
    }
}

/// An end-of-band run does not cross a restart marker (mutant M5, `eob_run = 0` dropped). Four
/// blocks, restart every two; the first AC block codes EOB1 + 1 (a run of three blocks), so only
/// the restart stops it: the third block then reads its own coefficient and is not flat.
#[test]
fn an_eob_run_does_not_cross_a_restart_marker() {
    let mut file = header_prefix(true, 32, 2);
    file.extend(dht(0x00, &[(1, 0)]));
    file.extend(dht(0x10, &[(2, 0x00), (2, 0x01), (2, 0x10)]));
    // DC first scan: four blocks of difference 0, restart after two.
    file.extend(segment(0xDA, &[1, 1, 0x00, 0, 0, 0]));
    file.extend(pack("00"));
    file.extend([0xFF, 0xD0]);
    file.extend(pack("00"));
    // AC first scan: coefficient 1 only.
    file.extend(segment(0xDA, &[1, 1, 0x00, 1, 1, 0]));
    file.extend(pack("101"));
    file.extend([0xFF, 0xD0]);
    file.extend(pack("01100"));
    file.extend([0xFF, 0xD9]);
    let header = ImageHeader::read(&file, &IMAGE_LIMITS).expect("the walk admits it");
    let image = decode_rgb(&file, &header).expect("decodes");
    let flat = |block: usize| {
        let row = &image.rgb[..3 * 32];
        row[3 * 8 * block..3 * 8 * (block + 1)]
            .windows(3)
            .all(|pixel| pixel == &row[3 * 8 * block..3 * 8 * block + 3])
    };
    assert!(
        flat(0) && flat(1),
        "the run covers the first restart interval"
    );
    assert!(
        !flat(2),
        "the run ended at the restart: the third block reads its own symbol"
    );
}
