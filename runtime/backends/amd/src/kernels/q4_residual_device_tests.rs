// =============================================================================
// File: q4_residual_device_tests.rs
// Description: The interleaved Q4_K products' accumulate epilogue on the card, per model family: a product that adds itself into the residual answers the bits of the product followed by the flat Elementwise addition it replaces.
// Example: cargo test -p tenta-backend-amd --features amd --lib q4_residual -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What `fold_product_residuals` relies on for the `Q4_K` products** (`schedule::residual_product`):
//! `Q4GemmF16T1`, `Q4GemmF16T1c`, `Q4GemmF16T16` and `Q4GemmF16T32` with word `0x30` set
//! (`kernel-forge`'s `gemm_q4::ACCUMULATE_ARGUMENT`) write, into an output that holds the
//! residual, exactly the bits that the same product into a separate buffer followed by the flat
//! `Elementwise` `Add` (`hidden = hidden + projected`, the dispatch the fold deletes) writes. The
//! test runs every program at the shapes each family's residual products have (the attention output
//! and the feed-forward down product of OLMoE, dense Qwen 3, the Qwen 3.5 hybrid and Mistral-shaped
//! Bielik), over planes in the interleaved resident layout and residuals that hold signed zeros,
//! values that cancel the product and values that dwarf it; it also holds every output word to the
//! host's one `f32` addition of the two.

use super::gemm::half_bits;
use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, ElementwiseOp, GEMM_Q4_NARROW_ROWS_PER_GROUP, elementwise_flat, gemm_arguments,
    half_arguments, sliced_workgroups,
};
use super::resident::INTERLEAVE;
use crate::memory::MemoryBuffer;

/// Tokens of the widest tile any of the programs reads.
const TILE: usize = 32;
/// Bytes of one `Q4_K` block of 256 values.
const BLOCK: usize = 144;

/// The residual products of each family whose `Q4_K` planes the AMD engines serve: (family and
/// product, output rows, input columns).
const SHAPES: [(&str, usize, usize); 8] = [
    ("OLMoE-1B-7B attention output", 2_048, 2_048),
    ("Qwen 3 0.6B attention output", 1_024, 2_048),
    ("Qwen 3 0.6B feed-forward down", 1_024, 3_072),
    ("Qwen 3 8B feed-forward down", 4_096, 12_288),
    ("Qwen 3.5 0.8B feed-forward down", 1_024, 3_584),
    ("Qwen 3.5 27B attention output", 5_120, 6_144),
    ("Qwen 3.5 27B feed-forward down", 5_120, 17_408),
    ("Bielik 11B feed-forward down", 4_096, 14_336),
];

/// A well-mixed integer, a function of the seed and the index only.
fn mix(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 31;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 29)
}

/// A deterministic value in about `[-2, 2]`.
fn pseudo_random(seed: u64, index: usize) -> f32 {
    ((mix(seed, index) % 4_001) as f32 - 2_000.0) / 1_000.0
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A `Q4_K` plane of `rows` × `columns` in the interleaved resident layout (ADR-0016's 32-row
/// groups, written by `tenta_execution_artifact::write_resident_tensor` as the engine's load
/// writes it): every block's scale and minimum a small finite half, the rest of its bytes mixed.
fn interleaved_plane(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let blocks = rows * (columns / 256);
    let mut source = vec![0_u8; blocks * BLOCK];
    for (index, block) in source.chunks_mut(BLOCK).enumerate() {
        let d = 0.001 + (mix(seed, 2 * index) % 1_000) as f32 * 0.000_01;
        let dmin = (mix(seed, 2 * index + 1) % 1_000) as f32 * 0.000_005;
        block[0..2].copy_from_slice(&half_bits(d).to_le_bytes());
        block[2..4].copy_from_slice(&half_bits(dmin).to_le_bytes());
        for (at, byte) in block[4..].iter_mut().enumerate() {
            *byte = mix(seed ^ 0x51, index * BLOCK + at) as u8;
        }
    }
    let hash = tenta_core_types::ContentHash::new(
        tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("a schema"),
        [7; 32],
    );
    let record = tenta_execution_artifact::ResidentMetadataSource {
        name: "blk.0.attn_output.weight".to_owned(),
        source_artifact_hash: hash.clone(),
        source_byte_offset: 0,
        source_byte_length: source.len() as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: 3,
        source_content_hash: hash,
        destination_span: 0,
        destination_offset: 0,
        destination_length: source.len() as u64,
        destination_rows: rows as u32,
        destination_columns: columns as u32,
        destination_groups: (rows / 32) as u32,
        destination_encoding: 7,
        destination_group_shift: 5,
        destination_row_padding: 0,
        destination_block_bytes: BLOCK as u32,
        destination_alignment: 256,
    };
    let mut plane = vec![0_u8; source.len()];
    tenta_execution_artifact::write_resident_tensor(&record, &source, &mut plane)
        .expect("a plane transcoded");
    plane
}

/// The residual a product adds into: mostly ordinary values, with signed zeros, values far larger
/// than any product (the product rounds away) and values that the product may cancel.
fn residual(count: usize, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|index| match mix(seed, index) % 16 {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0e6 * pseudo_random(seed ^ 0x77, index),
            3 => 1.0e-6 * pseudo_random(seed ^ 0x78, index),
            _ => pseudo_random(seed ^ 0x79, index),
        })
        .collect()
}

/// One product dispatch over the shared activation tile.
fn product(
    program: Program,
    output: &MemoryBuffer,
    plane: &MemoryBuffer,
    tile: &MemoryBuffer,
    rows: usize,
    columns: usize,
    accumulate: bool,
) -> Dispatch {
    let rows_a_workgroup = match program {
        Program::Q4GemmF16T1 | Program::Q4GemmF16T1c => INTERLEAVE,
        _ => GEMM_Q4_NARROW_ROWS_PER_GROUP,
    };
    Dispatch {
        program,
        barrier: true,
        workgroups: (rows / rows_a_workgroup) as u32,
        arguments: gemm_arguments(
            output.va(),
            plane.va(),
            tile.va(),
            rows,
            columns,
            1,
            0,
            accumulate,
            5,
        ),
    }
}

/// **The accumulate epilogue is the deleted addition, bit for bit, on every family's shapes.**
///
/// **Mutation caught:** the epilogue adding the wrong half of a store pair (offset 16 off), adding
/// before the product's last partial lands, a fused multiply-add in place of the plain addition,
/// the flag word read from another slot (the product then overwrites the residual), or a
/// workgroup that skips its stores' residual load.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_q4_product_adding_its_residual_answers_the_product_and_the_addition_on_every_family() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (family, rows, columns)) in SHAPES.into_iter().enumerate() {
        let seed = 0x4b1d_0000 + shape as u64;
        let plane = upload(&runner, &interleaved_plane(rows, columns, seed));
        let input: Vec<f32> = (0..TILE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let input = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((TILE * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, TILE),
                arguments: half_arguments(tile.va(), input.va(), columns),
            }])
            .expect("the activation tile is written");
        for (program, tokens) in [
            (Program::Q4GemmF16T1, 1),
            (Program::Q4GemmF16T1c, 1),
            (Program::Q4GemmF16T16, 16),
            (Program::Q4GemmF16T32, 32),
        ] {
            let count = tokens * rows;
            let start = residual(count, seed ^ tokens as u64);
            let projected = runner
                .allocate_device((count * 4) as u64)
                .expect("a buffer");
            let unfolded = upload(&runner, &floats(&start));
            let folded = upload(&runner, &floats(&start));
            runner
                .submit(&[
                    product(program, &projected, &plane, &tile, rows, columns, false),
                    Dispatch {
                        program: Program::Elementwise,
                        barrier: true,
                        workgroups: count.div_ceil(256) as u32,
                        arguments: elementwise_flat(
                            unfolded.va(),
                            unfolded.va(),
                            projected.va(),
                            0,
                            count,
                            ElementwiseOp::Add,
                        ),
                    },
                    product(program, &folded, &plane, &tile, rows, columns, true),
                ])
                .expect("both forms run");
            let projected = projected.read_f32(0, count).expect("read");
            let unfolded = unfolded.read_f32(0, count).expect("read");
            let folded = folded.read_f32(0, count).expect("read");
            assert!(
                projected.iter().any(|value| *value != 0.0)
                    && projected.iter().all(|value| value.is_finite()),
                "{family} {program:?}: the product is finite and not all zero"
            );
            let mut differing = 0_usize;
            for index in 0..count {
                let host = start[index] + projected[index];
                if folded[index].to_bits() != unfolded[index].to_bits()
                    || folded[index].to_bits() != host.to_bits()
                {
                    if differing < 4 {
                        eprintln!(
                            "{family} {program:?} word {index}: folded {:#010x} unfolded {:#010x} \
                             host {:#010x}",
                            folded[index].to_bits(),
                            unfolded[index].to_bits(),
                            host.to_bits()
                        );
                    }
                    differing += 1;
                }
            }
            eprintln!(
                "q4-residual family=\"{family}\" rows={rows} columns={columns} program={program:?} \
                 words={count} differing={differing}"
            );
            assert_eq!(
                differing, 0,
                "{family} {program:?}: the folded product is the product and the addition"
            );
        }
    }
}
