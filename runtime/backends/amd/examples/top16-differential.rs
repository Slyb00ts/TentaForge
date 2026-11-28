// =============================================================================
// File: top16-differential.rs
// Description: Holds the gfx1201 `F32Top16` program to a host sort of the same rows (TF-P02-095
//              S28): the sixteen largest values of every row and their indices, largest first and
//              the lower index first among equals, not-a-number never chosen, over rows the
//              resident form holds and rows it streams, with many ties, infinities and
//              not-a-numbers; and times the two shapes a DFlash 2 draft runs.
// Example: cargo run --release -p tenta-backend-amd --features amd --example top16-differential
// =============================================================================

//! **A differential and a timing, and it says so: nothing it prints is a gate number.** The host
//! side is a plain sort under the program's documented order; it shares no code with the kernel.

use std::io;
use std::time::Instant;
use tenta_backend_amd::kernels::dflash::SELECTOR_TOP_K as K;
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::DispatchRunner;

/// A value with few distinct levels, so a row holds many ties (zero among them, beside negative
/// zero), and now and then an infinity or a not-a-number.
fn value(seed: u64, index: usize) -> f32 {
    let mut word = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    word ^= word >> 33;
    match word % 97 {
        0 => f32::NAN,
        1 => f32::NEG_INFINITY,
        2 if seed.is_multiple_of(3) => f32::INFINITY,
        3 | 4 => -0.0,
        _ => ((word >> 8) % 61) as f32 / 8.0 - 3.0,
    }
}

/// The first sixteen of `row` in the program's order: larger first, the lower index first among
/// equals, not-a-number and positive infinity never; past the row's eligible elements the program answers negative
/// infinity at index `u32::MAX`.
fn reference(row: &[f32]) -> Vec<(u32, u32)> {
    // the first round comes after positive infinity, so neither it nor a not-a-number is taken
    let mut order: Vec<usize> = (0..row.len())
        .filter(|at| !row[*at].is_nan() && row[*at] != f32::INFINITY)
        .collect();
    // the program's comparisons: the two zeros are equal, so the lower index comes first
    order.sort_by(|a, b| {
        row[*b]
            .partial_cmp(&row[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    let mut answers: Vec<(u32, u32)> = order
        .iter()
        .take(K)
        .map(|at| (row[*at].to_bits(), *at as u32))
        .collect();
    while answers.len() < K {
        answers.push((f32::NEG_INFINITY.to_bits(), u32::MAX));
    }
    answers
}

fn top16(
    indices: u64,
    values: u64,
    rows: usize,
    input: u64,
    count: usize,
    stride: usize,
) -> Dispatch {
    Dispatch {
        program: Program::F32Top16,
        barrier: true,
        workgroups: rows as u32,
        arguments: vec![
            (0, indices),
            (8, values),
            (16, input),
            (24, (count as u64) | ((stride as u64) << 32)),
        ],
    }
}

/// Runs one shape, compares every row and answers the rows that differ.
fn check(
    runner: &mut DispatchRunner,
    rows: usize,
    count: usize,
    stride: usize,
    seed: u64,
) -> io::Result<usize> {
    let logits: Vec<f32> = (0..rows * stride).map(|at| value(seed, at)).collect();
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut input = runner.allocate_device(bytes.len() as u64)?;
    input.write(0, &bytes)?;
    let indices = runner.allocate((rows * K * 4) as u64)?;
    let values = runner.allocate((rows * K * 4) as u64)?;
    let plan = [top16(
        indices.va(),
        values.va(),
        rows,
        input.va(),
        count,
        stride,
    )];
    runner.submit(&plan)?;
    let mut wrong = 0;
    for row in 0..rows {
        let expected = reference(&logits[row * stride..row * stride + count]);
        let mut chosen = vec![0u8; K * 4];
        indices.read(row * K * 4, &mut chosen)?;
        let mut kept = vec![0u8; K * 4];
        values.read(row * K * 4, &mut kept)?;
        let answered: Vec<(u32, u32)> = (0..K)
            .map(|at| {
                let word = |bytes: &[u8]| {
                    u32::from_le_bytes(bytes[4 * at..4 * at + 4].try_into().expect("four bytes"))
                };
                (word(&kept), word(&chosen))
            })
            .collect();
        if answered != expected {
            if wrong == 0 {
                eprintln!(
                    "top16-differential row={row} count={count} expected={expected:?} answered={answered:?}"
                );
            }
            wrong += 1;
        }
    }
    let started = Instant::now();
    let repeats = 50;
    let repeated: Vec<Dispatch> = (0..repeats).map(|_| plan[0].clone()).collect();
    runner.submit(&repeated)?;
    let us = started.elapsed().as_secs_f64() * 1e6 / repeats as f64;
    println!(
        "top16-differential rows={rows} count={count} stride={stride} wrong_rows={wrong} us_per_dispatch={us:.1}"
    );
    Ok(wrong)
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    let mut wrong = 0;
    // (a resident row is a whole number of four, as every caller cuts it; a streamed one any length)
    // a draft's two shapes (7 proposal rows, a 248,320 vocabulary cut in 32 slices of 7,760, then
    // the 512 candidates of each row), the resident form's edges and a streamed row
    for (rows, count, stride, seed) in [
        (224, 7_760, 7_760, 1),
        (7, 512, 512, 2),
        (8, 16, 16, 3),
        (8, 20, 24, 4),
        (5, 8_192, 8_192, 6),
        (3, 9_001, 9_004, 7),
        (64, 4_096, 4_100, 9),
        (16, 4, 8, 12),
    ] {
        wrong += check(&mut runner, rows, count, stride, seed)?;
    }
    println!("top16-differential wrong_rows_total={wrong}");
    if wrong == 0 {
        Ok(())
    } else {
        Err(io::Error::other("rows differ"))
    }
}
