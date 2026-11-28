// =============================================================================
// File: attention-bench.rs
// Description: Diagnostic: the production prefill attention (matrix-unit kernel from 32 tokens) on Qwen 3.8's shape or Bielik's, in TFLOPS; TENTA_FLASH=off times the scalar kernel instead.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example attention-bench -- 256 2560 24 4 256
// =============================================================================
//! **Diagnostic, not a gate result.**

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::MetalDevice;
use tenta_backend_apple_gpu::kernels::KernelSet;
use tenta_backend_apple_gpu::shape::{AttentionShape, KvPaging};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("attention-bench: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let a: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let (tokens, history, query_heads, kv_heads, width) = (
        *a.first().unwrap_or(&256),
        *a.get(1).unwrap_or(&2560),
        *a.get(2).unwrap_or(&24),
        *a.get(3).unwrap_or(&4),
        *a.get(4).unwrap_or(&256),
    );
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let kernels = KernelSet::compile(&device).map_err(|e| e.to_string())?;
    let positions = history + tokens;
    let row_elements = kv_heads * width;
    let block_positions = 16;
    let blocks = positions.div_ceil(block_positions);
    let paging = KvPaging::new(row_elements, block_positions, blocks).map_err(|e| e.to_string())?;
    let shape = AttentionShape::new(
        query_heads,
        kv_heads,
        width,
        tokens,
        history,
        1.0 / (width as f32).sqrt(),
    )
    .map_err(|e| e.to_string())?;
    let table: Vec<u8> = (0..blocks).flat_map(|b| b.to_le_bytes()).collect();
    let mut table_buffer = device.allocate(table.len()).map_err(|e| e.to_string())?;
    table_buffer.as_bytes_mut().copy_from_slice(&table);
    let mut query = device
        .allocate(shape.query_bytes())
        .map_err(|e| e.to_string())?;
    for (i, w) in query
        .as_bytes_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        w.copy_from_slice(&((((i * 7) % 23) as f32) / 23.0 - 0.5).to_le_bytes());
    }
    let mut keys = device
        .allocate(paging.key_cache_bytes())
        .map_err(|e| e.to_string())?;
    let mut values = device
        .allocate(paging.value_cache_bytes())
        .map_err(|e| e.to_string())?;
    for (i, h) in keys
        .as_bytes_mut()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        // 0.3 * sign pattern in half: 0x34cd = 0.3
        h.copy_from_slice(&(if i % 3 == 0 { 0x34cd_u16 } else { 0xb4cd_u16 }).to_le_bytes());
    }
    for (i, h) in values
        .as_bytes_mut()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        h.copy_from_slice(&(if i % 5 == 0 { 0x3800_u16 } else { 0xb800_u16 }).to_le_bytes());
    }
    let mut output = device
        .allocate(shape.query_bytes())
        .map_err(|e| e.to_string())?;
    let mut best = f64::MAX;
    for round in 0..8 {
        let dispatch = kernels
            .attention_paged(
                shape,
                paging,
                &query,
                &table_buffer,
                (&keys, &values),
                &mut output,
            )
            .map_err(|e| e.to_string())?;
        let report = device.run(&[dispatch]).map_err(|e| e.to_string())?;
        if round >= 2 {
            best = best.min(report.gpu_seconds);
        }
    }
    // Causal: row r attends history + r + 1 positions; QK and PV are 2 * width MACs each.
    let attended: f64 = (0..tokens).map(|r| f64::from(history + r + 1)).sum();
    let flops = 4.0 * f64::from(width) * f64::from(query_heads) * attended;
    println!(
        "{tokens} tokens after {history}, {query_heads}/{kv_heads} x {width}: {:.3} ms = {:.2} TFLOPS",
        best * 1e3,
        flops / best / 1e12
    );
    Ok(())
}
