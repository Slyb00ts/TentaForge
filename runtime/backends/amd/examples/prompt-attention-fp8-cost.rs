// =============================================================================
// File: prompt-attention-fp8-cost.rs
// Description: What one prompt chunk's E4M3 attention costs on the card (TF-P02-095 S23): AttentionFlashFp8 over the half-precision cache against AttentionFlashFp8Cache over the FP8 cache, one card's 24 heads, a 2,048-row chunk at the end of a history of TF_COST_DEPTH positions.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example prompt-attention-fp8-cost
// =============================================================================

//! **A diagnostic, labelled one.** The kernel alone, over caches filled by their own appends from
//! random rows, `LAYERS` copies of each so the last-level cache holds no more of a layer than a
//! pass does. Each figure is the median of `REPEATS` submissions of `LAYERS` dispatches after a
//! warm one, device-inclusive wall clock, divided by `LAYERS`: one layer's attention.

use std::error::Error;
use std::time::Duration;

use tenta_backend_amd::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP, RowVa};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, attention_flash_wide_arguments, kv_append_arguments,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const ROW: usize = 1_024;
const HEADS: usize = 24;
const KV_HEADS: usize = 4;
const CHUNK: usize = 2_048;
const LAYERS: usize = 4;
const REPEATS: usize = 7;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 1_001.0
}

fn median(mut samples: Vec<Duration>) -> f64 {
    samples.sort();
    samples[samples.len() / 2].as_secs_f64() * 1e3
}

fn copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
    let quads = bytes / COPY_QUAD_BYTES;
    Dispatch {
        program: Program::CopyFlat,
        workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
        barrier: true,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

fn main() -> Result<()> {
    let depth: usize = std::env::var("TF_COST_DEPTH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(16_384);
    let first = depth - CHUNK;
    let blocks = depth.div_ceil(16) + 2;
    let mut runner = DispatchRunner::open()?;
    let mut table = runner.allocate((blocks * 4) as u64)?;
    let entries: Vec<u8> = (0..blocks)
        .flat_map(|block| (block as u32).to_le_bytes())
        .collect();
    table.write(0, &entries)?;
    let block_row = RowVa::flat(table.va());
    // the rows the appends read, a chunk at a time, through a device staging copy
    let chunk_bytes = CHUNK * ROW * 4;
    let mut host = runner.allocate(chunk_bytes as u64)?;
    let source_keys = runner.allocate_device(chunk_bytes as u64)?;
    let source_values = runner.allocate_device(chunk_bytes as u64)?;
    let fp8_block = 16 * ROW + ROW / 4;
    let mut half_caches = Vec::new();
    let mut fp8_caches = Vec::new();
    for _ in 0..LAYERS {
        half_caches.push((
            runner.allocate_device((blocks * 16 * ROW * 2) as u64)?,
            runner.allocate_device((blocks * 16 * ROW * 2) as u64)?,
        ));
        fp8_caches.push((
            runner.allocate_device((blocks * fp8_block) as u64)?,
            runner.allocate_device((blocks * fp8_block) as u64)?,
        ));
    }
    for start in (0..depth).step_by(CHUNK) {
        let count = CHUNK.min(depth - start);
        for (source, seed) in [(&source_keys, 0xa1u64), (&source_values, 0xa2)] {
            let rows: Vec<u8> = (0..count * ROW)
                .flat_map(|index| {
                    let position = start + index / ROW;
                    (pseudo_random(seed, start * ROW + index) * (1.0 + (position % 7) as f32))
                        .to_le_bytes()
                })
                .collect();
            host.write(0, &rows)?;
            runner.submit(&[copy(source.va(), host.va(), rows.len())])?;
        }
        let mut plan = Vec::new();
        for layer in 0..LAYERS {
            for (program, caches, workgroups) in [
                (
                    Program::KvAppendBatched,
                    &half_caches,
                    (count * ROW / 256) as u32,
                ),
                (
                    Program::KvAppendFp8R1024,
                    &fp8_caches,
                    (count * KV_HEADS) as u32,
                ),
            ] {
                plan.push(Dispatch {
                    program,
                    barrier: true,
                    workgroups,
                    arguments: kv_append_arguments(
                        caches[layer].0.va(),
                        caches[layer].1.va(),
                        source_keys.va(),
                        source_values.va(),
                        start,
                        0,
                        block_row,
                    ),
                });
            }
        }
        runner.submit(&plan)?;
    }
    let width = HEADS * 256;
    let query_bytes = CHUNK * width * 4;
    let mut host_query = runner.allocate(query_bytes as u64)?;
    let queries: Vec<u8> = (0..CHUNK * width)
        .flat_map(|index| (pseudo_random(0xa3, index) * 0.6).to_le_bytes())
        .collect();
    host_query.write(0, &queries)?;
    let query = runner.allocate_device(query_bytes as u64)?;
    runner.submit(&[copy(query.va(), host_query.va(), query_bytes)])?;
    let out = runner.allocate_device(query_bytes as u64)?;
    for (program, caches) in [
        (Program::AttentionFlashFp8, &half_caches),
        (Program::AttentionFlashFp8Cache, &fp8_caches),
    ] {
        let plan: Vec<Dispatch> = caches
            .iter()
            .map(|(keys, values)| Dispatch {
                program,
                barrier: true,
                workgroups: (CHUNK.div_ceil(program.query_tile()) * KV_HEADS) as u32,
                arguments: attention_flash_wide_arguments(
                    out.va(),
                    query.va(),
                    keys.va(),
                    values.va(),
                    first,
                    0,
                    CHUNK,
                    block_row,
                ),
            })
            .collect();
        runner.submit(&plan)?;
        let samples = (0..REPEATS)
            .map(|_| runner.submit(&plan))
            .collect::<std::io::Result<Vec<_>>>()?;
        println!(
            "prompt-attention-fp8-cost program={} depth={depth} chunk={CHUNK} ms_a_layer={:.3}",
            program.name(),
            median(samples) / LAYERS as f64
        );
    }
    Ok(())
}
