// =============================================================================
// File: tile-column-products.rs
// Description: Prices the row-major Q4_K product forms the dense engine can stream for one token —
//              the wave32 product over a quantized token, the matrix-instruction tile over sixteen
//              tokens, and its single-token form over token zero of the tile — inside a chain of
//              distinct planes as large as a 7B model's feed-forward, and checks that the
//              single-token form answers token zero exactly as the tile does.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example tile-column-products
// =============================================================================

//! A diagnostic probe for speculation phase 2. The planes are valid synthetic `Q4_K` blocks: small
//! normal scales and random codes, so no lane meets a value a real model would not hold.

use std::io;
use std::time::Duration;
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{DispatchRunner, gemm_arguments};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

fn q6() -> bool {
    std::env::var_os("TF_Q6").is_some()
}

fn step_bytes() -> usize {
    if q6() { 210 } else { 144 }
}

fn value(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    value
}

/// A row-major plane of valid `Q4_K` blocks.
fn plane(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let blocks = rows * columns / 256;
    let step = step_bytes();
    let mut bytes = vec![0u8; blocks * step];
    if q6() {
        for (block, chunk) in bytes.chunks_exact_mut(step).enumerate() {
            for (at, byte) in chunk[..192].iter_mut().enumerate() {
                *byte = value(seed ^ 7, block * step + at) as u8;
            }
            for (at, byte) in chunk[192..208].iter_mut().enumerate() {
                *byte = (value(seed ^ 3, block * 16 + at) % 64) as u8;
            }
            chunk[208..210]
                .copy_from_slice(&(0x1c00u16 + (value(seed, block) % 256) as u16).to_le_bytes());
        }
        return bytes;
    }
    for (block, chunk) in bytes.chunks_exact_mut(step).enumerate() {
        // d and dmin: halves near 2^-8 and 2^-10.
        chunk[0..2].copy_from_slice(&(0x1c00u16 + (value(seed, block) % 256) as u16).to_le_bytes());
        chunk[2..4]
            .copy_from_slice(&(0x1400u16 + (value(seed ^ 1, block) % 256) as u16).to_le_bytes());
        for (at, byte) in chunk[4..].iter_mut().enumerate() {
            *byte = value(seed ^ 7, block * step + at) as u8;
        }
    }
    bytes
}

fn main() -> io::Result<()> {
    let rows: usize = std::env::var("TF_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(14_336);
    let columns: usize = std::env::var("TF_COLUMNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_096);
    let planes_count: usize = std::env::var("TF_PLANES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let t1c_rows: usize = std::env::var("TF_T1C_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let mut runner = DispatchRunner::open()?;
    let context = NativeContext::open_primary()?;
    let bytes = rows * columns / 256 * step_bytes();
    let (single, tile) = if q6() {
        (Program::Q6GemmF16T1c, Program::Q6GemmF16T16)
    } else {
        (Program::Q4GemmF16T1c, Program::Q4GemmF16T16)
    };
    let mut planes = Vec::with_capacity(planes_count);
    for index in 0..planes_count {
        let mut buffer = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::DeviceData)?;
        buffer.write(0, &plane(rows, columns, index as u64 + 11))?;
        planes.push(buffer);
    }
    // A tile of sixteen tokens of normal halves, lane-major; only token zero matters to t1c.
    let mut tile_bytes = vec![0u8; columns * 2 * 16];
    for (at, pair) in tile_bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let half =
            (0x3000u16 + (value(99, at) % 0x0c00) as u16) | (((value(5, at) & 1) as u16) << 15);
        pair.copy_from_slice(&half.to_le_bytes());
    }
    let mut activation =
        MemoryBuffer::allocate(&context, tile_bytes.len() as u64, MemoryKind::DeviceData)?;
    activation.write(0, &tile_bytes)?;
    let out_tile =
        MemoryBuffer::allocate(&context, (rows * 4 * 16) as u64, MemoryKind::DeviceData)?;
    let out_one = MemoryBuffer::allocate(&context, (rows * 4) as u64, MemoryKind::DeviceData)?;
    let tiled = |program: Program,
                 plane: &MemoryBuffer,
                 out: &MemoryBuffer,
                 group: usize,
                 barrier: bool| {
        Dispatch {
            program,
            barrier,
            workgroups: (rows / group) as u32,
            arguments: gemm_arguments(
                out.va(),
                plane.va(),
                activation.va(),
                rows,
                columns,
                1,
                0,
                false,
                std::env::var("TF_SHIFT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
            ),
        }
    };
    // Correctness first: token zero of the tile against the single-token form, on every plane.
    let mut equal = true;
    for plane in &planes {
        runner.submit(&[
            tiled(tile, plane, &out_tile, 128, true),
            tiled(single, plane, &out_one, t1c_rows, true),
        ])?;
        let a = out_tile.read_f32(0, rows)?;
        let b = out_one.read_f32(0, rows)?;
        let differing = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        if differing != 0 {
            equal = false;
            println!(
                "tile-column-products t1c_vs_t16 differing={differing} of {rows} first={:?}",
                a.iter().zip(&b).find(|(x, y)| x.to_bits() != y.to_bits())
            );
            break;
        }
    }
    println!("tile-column-products t1c_rows={t1c_rows} token_zero_bit_identical={equal}");
    let gigabytes = (bytes * planes_count) as f64 / 1e9;
    // The wave32 product's own token: per thirty-two elements a scale and thirty-two bytes.
    let mut quantized_bytes = vec![0u8; columns / 32 * 36];
    for (group, chunk) in quantized_bytes
        .as_chunks_mut::<36>()
        .0
        .iter_mut()
        .enumerate()
    {
        chunk[0..4].copy_from_slice(&0.01f32.to_le_bytes());
        for (at, byte) in chunk[4..].iter_mut().enumerate() {
            *byte = value(77, group * 32 + at) as u8;
        }
    }
    let mut quantized = MemoryBuffer::allocate(
        &context,
        quantized_bytes.len() as u64,
        MemoryKind::DeviceData,
    )?;
    quantized.write(0, &quantized_bytes)?;
    let wave32 = |plane: &MemoryBuffer, barrier: bool| Dispatch {
        program: if q6() {
            Program::Q6Gemv
        } else {
            Program::Q4GemvWave32
        },
        barrier,
        workgroups: (rows / 8) as u32,
        arguments: vec![
            (0, out_one.va()),
            (8, plane.va()),
            (16, quantized.va()),
            (24, (columns / 256) as u64),
            (28, (columns / 256 * step_bytes()) as u64),
            (32, 0),
        ],
    };
    let every = std::env::var_os("TF_BARRIER").is_some();
    for label in ["t1c", "t16", "wave32", "t1c", "t16", "wave32"] {
        let dispatches: Vec<Dispatch> = planes
            .iter()
            .enumerate()
            .map(|(index, plane)| match label {
                "t1c" => tiled(single, plane, &out_one, t1c_rows, every || index == 0),
                "wave32" => wave32(plane, every || index == 0),
                _ => tiled(tile, plane, &out_tile, 128, every || index == 0),
            })
            .collect();
        let mut total = Duration::ZERO;
        for pass in 0..6 {
            let spent = runner.submit(&dispatches)?;
            if pass > 0 {
                total += spent;
            }
        }
        let per = total.as_secs_f64() / 5.0;
        println!(
            "tile-column-products form={label} rows={rows} columns={columns} planes={planes_count} \
             ms={:.3} gbps={:.0}",
            per * 1e3,
            gigabytes / per
        );
    }
    Ok(())
}
