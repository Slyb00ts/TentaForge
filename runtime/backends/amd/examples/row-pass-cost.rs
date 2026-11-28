// =============================================================================
// File: row-pass-cost.rs
// Description: Prices one workgroup's pass over a row of logits on the real card, in both residences the row can have, so a device sampler's cost can be built out of a measured unit instead of a byte floor alone.
// Example: cargo run --release -p tenta-backend-amd --features amd --example row-pass-cost
// =============================================================================

//! **Why this exists.** A device nucleus sampler is a small number of passes over one row of
//! logits. Before any of it is written, the unit it is made of has to be priced: what does *one*
//! pass over a row of `32 128` and of `248 320` `f32` cost, from one workgroup of 256 threads, and
//! how much of that is the residence the row happens to have?
//!
//! The instrument is `Program::F32Argmax` — the shipped greedy scan. It reads the whole row and writes
//! four bytes, which is exactly the shape of a sampler pass, and it already exists, so nothing here
//! measures code written for the occasion. Timing is `DispatchRunner::submit`'s own `Duration` around
//! one dispatch, best of many, which includes the packet.
//!
//! **Diagnostic, and declared as such.** This is not on any measured path and no threshold moves
//! on it. `ADR-0004` makes `tenta gate` diagnostic and this is a rung below that again.

use std::io;
use std::time::Duration;
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{DispatchRunner, argmax_arguments, half_arguments};

/// The two vocabularies the campaign's frozen models have, and a third that is neither, so the
/// reading is a line and not two points.
const ROWS: &[(&str, usize)] = &[
    ("bielik-11b-Q4_K_M", 32_128),
    ("qwen38-27b-Q4_K_M", 248_320),
    ("half-of-qwen", 124_160),
];

/// Passes per cell. The dispatch is submitted this many times and the best is reported, so a
/// transient on the card lengthens a reading and never shortens one.
const PASSES: usize = 64;

/// The board's own figure, from the target fingerprint the backend already carries.
const BYTES_PER_SECOND: f64 = 644.0e9;

fn write_floats(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    buffer.write(0, &bytes)
}

fn best_of(
    runner: &mut DispatchRunner,
    selection: u64,
    logits: u64,
    rows: usize,
) -> io::Result<Duration> {
    let mut best = Duration::MAX;
    for _ in 0..PASSES {
        let spent = runner.submit(&[Dispatch {
            program: Program::F32Argmax,
            barrier: true,
            workgroups: 1,
            arguments: argmax_arguments(selection, logits, rows),
        }])?;
        if spent < best {
            best = spent;
        }
    }
    Ok(best)
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    println!("row-pass-cost measured_path=diagnostic passes_per_cell={PASSES}");
    for (name, rows) in ROWS {
        let values: Vec<f32> = (0..*rows)
            .map(|token| 2.0_f32 - 0.000_01_f32 * token as f32)
            .collect();
        let bytes = (rows * 4) as u64;
        let floor = bytes as f64 / BYTES_PER_SECOND * 1.0e6;

        let selection = runner.allocate(4)?;

        let mut host_row = runner.allocate(bytes)?;
        write_floats(&mut host_row, &values)?;
        let host = best_of(&mut runner, selection.va(), host_row.va(), *rows)?;

        let mut device_row = runner.allocate_device(bytes)?;
        write_floats(&mut device_row, &values)?;
        let device = best_of(&mut runner, selection.va(), device_row.va(), *rows)?;

        let host_us = host.as_secs_f64() * 1.0e6;
        let device_us = device.as_secs_f64() * 1.0e6;
        println!(
            "model={name} vocabulary={rows} row_bytes={bytes} floor_us={floor:.3} \
             host_data_us={host_us:.3} host_data_gb_s={:.1} \
             device_data_us={device_us:.3} device_data_gb_s={:.1}",
            bytes as f64 / (host_us * 1.0e-6) / 1.0e9,
            bytes as f64 / (device_us * 1.0e-6) / 1.0e9,
        );
    }

    // **What the same row costs when the whole card reads it.** `Program::F32Argmax` is one workgroup
    // by construction — its fold is workgroup-local — so everything above is one compute unit of
    // sixty-four. `Program::HalfFlat` reads the same row across `width/2048` workgroups and writes
    // half of it back, so it prices the pass a *multi-workgroup* sampler would make. The bytes it
    // moves are the row plus a half of it, and the figure below names both.
    for (name, rows) in ROWS {
        let values: Vec<f32> = (0..*rows)
            .map(|token| 2.0_f32 - 0.000_01_f32 * token as f32)
            .collect();
        let mut source = runner.allocate_device((rows * 4) as u64)?;
        write_floats(&mut source, &values)?;
        let half = runner.allocate_device((rows * 2) as u64)?;
        let workgroups = rows.div_ceil(2_048) as u32;
        let mut best = Duration::MAX;
        for _ in 0..PASSES {
            let spent = runner.submit(&[Dispatch {
                program: Program::HalfFlat,
                barrier: true,
                workgroups,
                arguments: half_arguments(half.va(), source.va(), *rows),
            }])?;
            if spent < best {
                best = spent;
            }
        }
        let bytes = (rows * 6) as u64;
        let spent = best.as_secs_f64() * 1.0e6;
        println!(
            "wide model={name} vocabulary={rows} workgroups={workgroups} bytes={bytes} \
             floor_us={:.3} us={spent:.3} gb_s={:.1}",
            bytes as f64 / BYTES_PER_SECOND * 1.0e6,
            bytes as f64 / (spent * 1.0e-6) / 1.0e9,
        );
    }

    // The packet, priced the way `decode-rms-was-reading-its-row-three-times.md` priced it: the
    // same dispatch over a row of one element does no work worth naming, so what is left is what a
    // packet on this queue costs whatever it carries.
    let selection = runner.allocate(4)?;
    let mut tiny = runner.allocate_device(4_096)?;
    write_floats(&mut tiny, &[1.0_f32; 32])?;
    let packet = best_of(&mut runner, selection.va(), tiny.va(), 32)?;
    println!("packet_only rows=32 us={:.3}", packet.as_secs_f64() * 1.0e6);
    Ok(())
}
