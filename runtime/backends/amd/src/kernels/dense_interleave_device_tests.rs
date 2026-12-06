// =============================================================================
// File: dense_interleave_device_tests.rs
// Description: The dense engine's Q4_K and Q6_K products over Bielik 7B's shapes, row-major against the interleaved layout, timed on card 1 (a diagnostic, never a gate; evidence/TF-P02-104/bielik-amd-interleaved-planes-rejected-20261206.md).
// Example: cargo test -p tenta-backend-amd --release --lib dense_interleave -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Card 1 only.** The test opens the second card by name (`discovery::Device::Second`), so it can run beside work on
//! the first.

use super::product::{Product, matrix_product};
use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, RESIDENT_ROW_GROUP, gemm_arguments, half_arguments, sliced_workgroups,
};
use super::resident::{Kind, Plane, interleaved, kernel_block_bytes};
use crate::memory::MemoryBuffer;
use crate::submit::NativeContext;

/// Bielik 7B's products (`bielik-7b-Q4_K_M.gguf`): (name, encoding, output rows, input columns). The
/// engine joins planes whose bytes follow one another, so the query, key and value are one product
/// where the value is `Q4_K` and the query and key one where it is `Q6_K`; the gate and up are one.
pub(super) const BIELIK_SHAPES: [(&str, Kind, usize, usize); 10] = [
    ("query key value", Kind::Q4, 6_144, 4_096),
    ("query key", Kind::Q4, 5_120, 4_096),
    ("value q6", Kind::Q6, 1_024, 4_096),
    ("output", Kind::Q4, 4_096, 4_096),
    ("gate up", Kind::Q4, 22_528, 4_096),
    // a prompt chunk's products, one a plane: the query is the output's shape
    ("gate", Kind::Q4, 11_264, 4_096),
    ("key", Kind::Q4, 1_024, 4_096),
    ("down", Kind::Q4, 4_096, 11_264),
    ("down q6", Kind::Q6, 4_096, 11_264),
    ("head q6", Kind::Q6, 32_128, 4_096),
];

fn card() -> DispatchRunner {
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    DispatchRunner::open_unprobed_on(context).expect("the card opens")
}

fn mix(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 31;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 29)
}

fn pseudo_random(seed: u64, index: usize) -> f32 {
    ((mix(seed, index) % 4_001) as f32 - 2_000.0) / 1_000.0
}

fn half(value: f32) -> [u8; 2] {
    super::gemm::half_bits(value).to_le_bytes()
}

/// A row-major plane of mixed code bytes whose super-block scales are small finite halves, so every
/// product is finite: `Q4_K`'s `d` and `dmin` at bytes 0 and 2, `Q6_K`'s `d` at byte 208.
pub(super) fn plane_bytes(kind: Kind, rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let block = kernel_block_bytes(kind);
    let blocks = rows * columns / 256;
    let mut bytes = vec![0_u8; blocks * block];
    for (index, chunk) in bytes.chunks_mut(block).enumerate() {
        for (at, byte) in chunk.iter_mut().enumerate() {
            *byte = mix(seed, index * block + at) as u8;
        }
        let d = 0.0002 + (mix(seed ^ 0xd, index) % 1_000) as f32 * 0.000_002;
        match kind {
            Kind::Q4 => {
                chunk[0..2].copy_from_slice(&half(d));
                chunk[2..4].copy_from_slice(&half(d * 0.5));
            }
            Kind::Q6 => chunk[208..210].copy_from_slice(&half(d)),
            _ => unreachable!("a Q4_K or Q6_K plane"),
        }
    }
    bytes
}

/// The same plane in the resident layout: rows in groups of thirty-two whose steps lie together.
pub(super) fn interleave(kind: Kind, rows: usize, columns: usize, row_major: &[u8]) -> Vec<u8> {
    let block = kernel_block_bytes(kind);
    let steps = columns / 256;
    let mut bytes = vec![0_u8; row_major.len()];
    for row in 0..rows {
        for step in 0..steps {
            let from = (row * steps + step) * block;
            let to = interleaved(row, step, steps, block);
            bytes[to..to + block].copy_from_slice(&row_major[from..from + block]);
        }
    }
    bytes
}

pub(super) fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// The lane-major half tile of `tokens` rows the products read.
pub(super) fn activation_tile(
    runner: &mut DispatchRunner,
    columns: usize,
    tokens: usize,
    seed: u64,
) -> MemoryBuffer {
    let input: Vec<u8> = (0..tokens * columns)
        .flat_map(|index| pseudo_random(seed, index).to_le_bytes())
        .collect();
    let source = upload(runner, &input);
    let tile = runner
        .allocate_device((tokens * columns * 2) as u64)
        .expect("a buffer");
    runner
        .submit(&[Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: sliced_workgroups(columns, tokens),
            arguments: half_arguments(tile.va(), source.va(), columns),
        }])
        .expect("the activation tile is written");
    tile
}

/// The dense engine's single-token product (`row_stage`): the sixteen-token tile's column zero.
pub(super) fn one_row(plane: Plane, weights: u64, output: u64, activation: u64) -> Dispatch {
    Dispatch {
        program: match plane.kind {
            Kind::Q4 => Program::Q4GemmF16T1c,
            Kind::Q6 => Program::Q6GemmF16T1c,
            _ => unreachable!("a Q4_K or Q6_K plane"),
        },
        workgroups: (plane.rows / RESIDENT_ROW_GROUP) as u32,
        barrier: true,
        arguments: gemm_arguments(
            output,
            weights,
            activation,
            plane.rows,
            plane.columns,
            1,
            0,
            false,
            plane.group_shift,
        ),
    }
}

/// The product of `tokens` rows as the engine dispatches it: `row_stage` at one, the table past it.
pub(super) fn product(
    plane: Plane,
    weights: u64,
    output: u64,
    activation: u64,
    tokens: usize,
) -> Dispatch {
    if tokens == 1 {
        return one_row(plane, weights, output, activation);
    }
    matrix_product(Product {
        plane,
        weights,
        scales: 0,
        output,
        activation,
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
    .expect("a whole tile")
}

pub(super) fn plane(kind: Kind, rows: usize, columns: usize, shift: u32) -> Plane {
    let mut plane = Plane::row_major(0, rows, columns, kind, kernel_block_bytes(kind));
    plane.group_shift = shift;
    plane
}

/// **Bielik 7B's products, row-major against interleaved** (a diagnostic, never a gate): each shape at one
/// row (the decode's single-token form), 16 and 32 rows (a batched step's tiles) and 256 (a prompt chunk's
/// wide tile), over four planes of random blocks cycled through sixteen passes in one submission, so every
/// pass reads its weights from memory; the layouts alternate over ten submissions, each its best of five. The figure is a pass's microseconds and the weights'
/// gigabytes a second.
#[test]
#[ignore = "opens /dev/kfd on card 1; a diagnostic"]
fn bielik_products_priced_row_major_against_interleaved() {
    const PLANES: usize = 4;
    const PASSES: usize = 16;
    let mut runner = card();
    for (shape, (name, kind, rows, columns)) in BIELIK_SHAPES.into_iter().enumerate() {
        let row_major: Vec<Vec<u8>> = (0..PLANES)
            .map(|at| plane_bytes(kind, rows, columns, (shape * PLANES + at) as u64))
            .collect();
        let layouts = [
            row_major
                .iter()
                .map(|b| upload(&runner, b))
                .collect::<Vec<_>>(),
            row_major
                .iter()
                .map(|b| upload(&runner, &interleave(kind, rows, columns, b)))
                .collect::<Vec<_>>(),
        ];
        let weight_bytes = row_major[0].len() as f64;
        for tokens in [1_usize, 16, 32, 256] {
            let tile = activation_tile(&mut runner, columns, tokens.max(16), 0x77);
            let output = runner
                .allocate_device((tokens.max(16) * rows * 4) as u64)
                .expect("a buffer");
            // the two layouts' submissions alternate, five rounds, so a clock that is still rising
            // favours neither; each layout's figure is its best submission
            let passes: Vec<Vec<Dispatch>> = [0_u32, 5]
                .into_iter()
                .enumerate()
                .map(|(layout, shift)| {
                    let plane = plane(kind, rows, columns, shift);
                    (0..PASSES)
                        .map(|pass| {
                            product(
                                plane,
                                layouts[layout][pass % PLANES].va(),
                                output.va(),
                                tile.va(),
                                tokens,
                            )
                        })
                        .collect()
                })
                .collect();
            let mut figures = [f64::MAX; 2];
            for round in 0..10 {
                let layout = round % 2;
                let took = runner.submit(&passes[layout]).expect("the passes run");
                figures[layout] = figures[layout].min(took.as_secs_f64() / PASSES as f64);
            }
            println!(
                "bielik_product shape=\"{name}\" kind={kind:?} rows={rows} columns={columns} tokens={tokens} \
                 row_major_us={:.1} interleaved_us={:.1} row_major_gb_s={:.0} interleaved_gb_s={:.0}",
                figures[0] * 1e6,
                figures[1] * 1e6,
                weight_bytes / figures[0] / 1e9,
                weight_bytes / figures[1] / 1e9,
            );
        }
    }
}
