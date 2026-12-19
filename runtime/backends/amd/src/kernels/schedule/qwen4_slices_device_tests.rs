// =============================================================================
// File: qwen4_slices_device_tests.rs
// Description: Card tests of a cut contraction (product::contraction_slices) on Qwen4-35B-A3B's stream planes: each
//              slice of the Q8_0 and BF16 down-and-inject products is the product of its own columns bit for bit,
//              their sum is within the host's bound, a row's slices are the same bits alone and inside every batch
//              width, and SiLU and the stream write add the slices as the host adds them.
// Example: cargo test -p tenta-backend-amd --features amd --release --lib qwen4_slices -- --ignored --nocapture
// =============================================================================

//! **The slices are chosen by the plane's shape alone** (`contraction_slices`), so a pass of one row and a pass of
//! 256 cut the same plane the same way; what must hold is that every tile the products answer a row in (the one-row
//! form, the sixteen- and thirty-two-token tiles, the wide tile) gives each slice the same bits, and that the
//! consumers' ascending sum is the host's.

use super::*;
use crate::kernels::product::{contraction_slices, slice_contraction};
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::resident::{INTERLEAVE, interleaved};
use crate::kernels::stream::{Operand, STREAM_OP_SILU, STREAM_OP_WRITE, ops};
use crate::memory::MemoryBuffer;

/// A stream plane: 260 real rows laid at 384, a contraction of the four branches' 8,192.
const ROWS: usize = 384;
const REAL_ROWS: usize = 260;
const COLUMNS: usize = 8_192;
const STEPS: usize = COLUMNS / 256;
/// The most rows a pass carries here, and the rows a slice's output plane holds.
const MOST: usize = 256;
const RANK: usize = 256;
const HIDDEN: usize = 2_048;
const BRANCHES: usize = 4;

fn unit(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 4_001) as f32 - 2_000.0) / 2_000.0
}

fn f16_to_f64(bits: u16) -> f64 {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f64::from(bits & 0x3ff);
    let magnitude = if exponent == 0 {
        mantissa * 2f64.powi(-24)
    } else {
        (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// **A plane's resident bytes and its dequantized weights** (`[row][column]`, zero past the real rows).
struct Weights {
    plane: Plane,
    bytes: Vec<u8>,
    values: Vec<f64>,
}

fn weights(kind: Kind, seed: u64) -> Weights {
    shaped(kind, seed, ROWS, REAL_ROWS, COLUMNS)
}

/// [`weights`] of `rows` rows (`real_rows` of them real) over `columns`.
fn shaped(kind: Kind, seed: u64, rows: usize, real_rows: usize, columns: usize) -> Weights {
    let steps = columns / 256;
    let block = crate::kernels::resident::kernel_block_bytes(kind);
    let mut bytes = vec![0_u8; rows * steps * block];
    let mut values = vec![0.0_f64; rows * columns];
    let mut index = 0;
    for row in 0..real_rows {
        for step in 0..steps {
            let at = interleaved(row, step, steps, block);
            let out = &mut bytes[at..at + block];
            match kind {
                Kind::Q8 => {
                    let mut scales = [0_u16; 8];
                    for (block_index, scale) in scales.iter_mut().enumerate() {
                        index += 1;
                        // a normal half between about 0.004 and 0.008
                        *scale = 0x1c00 | ((unit(seed, index).to_bits() >> 8) as u16 & 0x03ff);
                        out[2 * block_index..2 * block_index + 2]
                            .copy_from_slice(&scale.to_le_bytes());
                    }
                    for element in 0..256 {
                        index += 1;
                        let code = (unit(seed ^ 0x55, index) * 127.0) as i8;
                        out[16 + element] = (code as u8) ^ 0x80;
                        values[row * columns + 256 * step + element] =
                            f16_to_f64(scales[element / 32]) * f64::from(code);
                    }
                }
                Kind::Bf16 => {
                    for element in 0..256 {
                        index += 1;
                        let value = unit(seed, index) * 0.05;
                        let bits = (value.to_bits() >> 16) as u16;
                        let at = tenta_execution_artifact::bf16_resident_offset(element);
                        out[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                        values[row * columns + 256 * step + element] =
                            f64::from(f32::from_bits(u32::from(bits) << 16));
                    }
                }
                _ => unreachable!("the stream planes are Q8_0 and BF16"),
            }
        }
    }
    let plane = Plane {
        offset: 0,
        scales: 0,
        rows,
        groups: real_rows.div_ceil(INTERLEAVE),
        columns,
        kind,
        bytes: bytes.len(),
        block_bytes: block,
        group_shift: INTERLEAVE.trailing_zeros(),
        tensor_scale: 1.0,
    };
    Weights {
        plane,
        bytes,
        values,
    }
}

/// **Slice `slice` of `weights` as a plane of its own**: the same rows over the slice's steps alone.
fn sub_plane(weights: &Weights, slice: usize, slices: usize) -> (Plane, Vec<u8>) {
    let block = weights.plane.block_bytes;
    let steps = STEPS / slices;
    let mut bytes = vec![0_u8; ROWS * steps * block];
    for row in 0..ROWS {
        for step in 0..steps {
            let from = interleaved(row, slice * steps + step, STEPS, block);
            let to = interleaved(row, step, steps, block);
            bytes[to..to + block].copy_from_slice(&weights.bytes[from..from + block]);
        }
    }
    let plane = Plane {
        columns: COLUMNS / slices,
        bytes: bytes.len(),
        ..weights.plane
    };
    (plane, bytes)
}

fn device(runner: &mut DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(256) as u64)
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

/// **The sliced product of rows `0..count` of `activations`** (`COLUMNS` `f32` a row): the rows converted to the pass's
/// half layout, then the product cut as the engine cuts it, each slice's plane `MOST · ROWS` elements apart. Answers
/// the slices' outputs, `[slice][row][ROWS]`.
fn sliced(
    runner: &mut DispatchRunner,
    plane: &Plane,
    base: u64,
    activations: &MemoryBuffer,
    count: usize,
    shift: u32,
) -> Vec<f32> {
    let slices = 1 << shift;
    let half_rows = runner
        .allocate_device((MOST.max(16) * COLUMNS * 2) as u64)
        .expect("the half rows");
    let output = runner
        .allocate_device((slices * MOST * ROWS * 4) as u64)
        .expect("the slices");
    let mut product = gemm(plane, output.va(), half_rows.va(), base, count);
    slice_contraction(&mut product, shift, (MOST * ROWS * 4) as u32);
    runner
        .submit(&[
            half(half_rows.va(), activations.va(), COLUMNS, count),
            product,
        ])
        .expect("the sliced product runs");
    output
        .read_f32(0, slices * MOST * ROWS)
        .expect("the slices read")
}

/// **Every slice is its own columns' product, the slices' sum is the host's within its bound, and a row's slices are
/// the same bits alone and in every batch width**, for the `Q8_0` and the BF16 stream planes.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_a_cut_contraction_answers_a_row_alone_and_in_every_batch() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows: Vec<f32> = (0..MOST * COLUMNS)
        .map(|index| unit(11, index) * 2.0)
        .collect();
    let activations = device(&mut runner, &floats(&rows));
    for (kind, seed) in [(Kind::Q8, 3), (Kind::Bf16, 5)] {
        let weights = weights(kind, seed);
        let shift = contraction_slices(&weights.plane);
        assert_eq!(
            shift, 4,
            "{kind:?}: a 384-row plane of 8,192 is cut in sixteen"
        );
        let slices = 1_usize << shift;
        let weight_buffer = device(&mut runner, &weights.bytes);
        let base = weight_buffer.va();
        // one row alone: each slice against its own columns' product, the sum against the host
        let single = sliced(&mut runner, &weights.plane, base, &activations, 1, shift);
        let mut worst = 0.0_f64;
        for row in 0..REAL_ROWS {
            let mut sum = 0.0_f64;
            let mut magnitude = 0.0_f64;
            for (column, value) in rows.iter().enumerate().take(COLUMNS) {
                let product = weights.values[row * COLUMNS + column] * f64::from(*value);
                sum += product;
                magnitude += product.abs();
            }
            let card: f64 = (0..slices)
                .map(|slice| f64::from(single[slice * MOST * ROWS + row]))
                .sum();
            worst = worst.max((card - sum).abs() / magnitude.max(1e-6));
        }
        assert!(
            worst < 4e-3,
            "{kind:?}: the slices' sum is {worst:.3e} off the host"
        );
        for slice in 0..slices {
            let (plane, bytes) = sub_plane(&weights, slice, slices);
            let sub = device(&mut runner, &bytes);
            let row_slice = device(
                &mut runner,
                &floats(&rows[slice * COLUMNS / slices..(slice + 1) * COLUMNS / slices]),
            );
            let half_row = runner
                .allocate_device((COLUMNS * 2) as u64)
                .expect("a half row");
            let output = runner
                .allocate_device((ROWS * 4) as u64)
                .expect("an output");
            runner
                .submit(&[
                    half(half_row.va(), row_slice.va(), COLUMNS / slices, 1),
                    gemm(&plane, output.va(), half_row.va(), sub.va(), 1),
                ])
                .expect("the slice's own product runs");
            let own = output.read_f32(0, ROWS).expect("read");
            for row in 0..REAL_ROWS {
                assert_eq!(
                    own[row].to_bits(),
                    single[slice * MOST * ROWS + row].to_bits(),
                    "{kind:?}: slice {slice} row {row} is not its own columns' product"
                );
            }
        }
        // every batch width: a row's slices inside the batch against the same row run alone
        let alone: Vec<Vec<f32>> = [0_usize, 1, 7, 15, 31, 63, 255]
            .iter()
            .map(|&row| {
                let one = device(
                    &mut runner,
                    &floats(&rows[row * COLUMNS..(row + 1) * COLUMNS]),
                );
                sliced(&mut runner, &weights.plane, base, &one, 1, shift)
            })
            .collect();
        let mut held = 0;
        for count in [16_usize, 32, 64, 128, 256] {
            let batch = sliced(
                &mut runner,
                &weights.plane,
                base,
                &activations,
                count,
                shift,
            );
            for (&row, alone) in [0_usize, 1, 7, 15, 31, 63, 255].iter().zip(&alone) {
                if row >= count {
                    continue;
                }
                for slice in 0..slices {
                    for column in 0..REAL_ROWS {
                        assert_eq!(
                            batch[(slice * MOST + row) * ROWS + column].to_bits(),
                            alone[slice * MOST * ROWS + column].to_bits(),
                            "{kind:?}: row {row} of {count}, slice {slice}, output {column}"
                        );
                    }
                }
                held += 1;
            }
        }
        println!(
            "qwen4-slices {kind:?} slices={slices} worst_relative={worst:.3e} rows_held_alone_and_batched={held}"
        );
    }
}

/// **SiLU and the stream write add a cut contraction's slices in ascending order**: the same bits as the one-plane
/// operation over the host's ascending sum of the slices.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_silu_and_the_write_add_the_slices_as_the_host_does() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (slices, count, columns) = (16_usize, 16_usize, ROWS);
    let stride = MOST * columns;
    let planes: Vec<f32> = (0..slices * stride)
        .map(|index| unit(17, index) * 3.0)
        .collect();
    let mut summed = vec![0.0_f32; stride];
    for (at, sum) in summed.iter_mut().enumerate() {
        *sum = planes[at];
        for slice in 1..slices {
            *sum += planes[slice * stride + at];
        }
    }
    let cut = device(&mut runner, &floats(&planes));
    let whole = device(&mut runner, &floats(&summed));
    let silu = |runner: &mut DispatchRunner, mix: u64, slices: usize| {
        let out = runner
            .allocate_device((count * RANK * 4) as u64)
            .expect("the low rows");
        let dispatch = ops(
            STREAM_OP_SILU,
            RANK,
            count,
            Operand::new(out.va(), RANK),
            Operand::new(mix, columns),
            Operand::default(),
            Operand::default(),
            [0; 3],
        )
        .map(|dispatch| dispatch.with_slices(slices as u32, stride as u32))
        .and_then(|dispatch| dispatch.mixed())
        .expect("SiLU");
        runner.submit(&[dispatch]).expect("SiLU runs");
        out.read_f32(0, count * RANK).expect("read")
    };
    let a = silu(&mut runner, cut.va(), slices);
    let b = silu(&mut runner, whole.va(), 1);
    assert!(
        a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
        "SiLU over the slices is not SiLU over their sum"
    );
    let width = BRANCHES * HIDDEN;
    let stream: Vec<f32> = (0..count * width).map(|index| unit(19, index)).collect();
    let y: Vec<f32> = (0..count * HIDDEN).map(|index| unit(23, index)).collect();
    let y = device(&mut runner, &floats(&y));
    let write = |runner: &mut DispatchRunner, mix: u64, slices: usize| {
        let out = device(runner, &floats(&stream));
        let dispatch = ops(
            STREAM_OP_WRITE,
            HIDDEN,
            count,
            Operand::new(out.va(), width),
            Operand::new(y.va(), HIDDEN),
            Operand::new(mix, columns),
            Operand::default(),
            [RANK as u32, 0, 0],
        )
        .map(|dispatch| dispatch.with_slices(slices as u32, stride as u32))
        .and_then(|dispatch| dispatch.mixed())
        .expect("the write");
        runner.submit(&[dispatch]).expect("the write runs");
        out.read_f32(0, count * width).expect("read")
    };
    let a = write(&mut runner, cut.va(), slices);
    let b = write(&mut runner, whole.va(), 1);
    assert!(
        a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
        "the write over the slices is not the write over their sum"
    );
    println!("qwen4-slices consumers slices={slices} rows={count} silu_and_write_equal=true");
}

/// **A write run inside the next read's norm, and the shared expert's gate and addition in one launch, answer the
/// unfused launches' bits**: the stream the fused norm leaves and its normed rows, quarter and single row's half form
/// against `OP_WRITE` then the norm, over sixteen slices and over one, at one row and at sixteen, `y` whole and cut in two
/// planes (against `OP_ADD` of the planes first); `OP_GATE_ADD` against
/// `OP_SIGMOID_GATE` then `OP_ADD`.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_fused_write_and_gated_addition_answer_the_unfused_bits() {
    use crate::kernels::stream::{
        FusedWrite, NormStrides, Quartered, STREAM_OP_ADD, STREAM_OP_GATE_ADD,
        STREAM_OP_SIGMOID_GATE, norm,
    };
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let width = BRANCHES * HIDDEN;
    let columns = ROWS;
    let stride = MOST * columns;
    let weight: Vec<f32> = (0..width)
        .map(|index| 1.0 + unit(29, index) * 0.5)
        .collect();
    let weight = device(&mut runner, &floats(&weight));
    let strides = NormStrides {
        row: width,
        group: HIDDEN,
    };
    for (count, slices, y_slices) in [
        (1_usize, 16_usize, 1_usize),
        (16, 16, 1),
        (16, 1, 1),
        (1, 16, 2),
        (16, 16, 2),
    ] {
        let stream: Vec<f32> = (0..count * width).map(|index| unit(31, index)).collect();
        let y_plane = count * HIDDEN;
        let y: Vec<f32> = (0..y_slices * y_plane)
            .map(|index| unit(37, index) * 2.0)
            .collect();
        let mix: Vec<f32> = (0..slices * stride)
            .map(|index| unit(41, index) * 3.0)
            .collect();
        let (y, mix) = (
            device(&mut runner, &floats(&y)),
            device(&mut runner, &floats(&mix)),
        );
        // `quartered`: the norm names its `f32` quarter rows; `halves`: it writes the half form at every count (the
        // tile past one row), as a stream read's norm does
        let run = |runner: &mut DispatchRunner, fused: bool, quartered: bool, halves: bool| {
            let rows = device(runner, &floats(&stream));
            let normed = runner
                .allocate_device((count * width * 4) as u64)
                .expect("normed");
            let quarter = runner
                .allocate_device((count * width * 4) as u64)
                .expect("quarter");
            let half = runner
                .allocate_device((count * width * 2) as u64)
                .expect("half");
            let summed = runner
                .allocate_device((y_plane * 4) as u64)
                .expect("summed");
            let mut plan = Vec::new();
            if !fused {
                let whole = if y_slices == 1 {
                    y.va()
                } else {
                    plan.push(
                        ops(
                            STREAM_OP_ADD,
                            HIDDEN,
                            count,
                            Operand::new(summed.va(), HIDDEN),
                            Operand::new(y.va(), HIDDEN),
                            Operand::default(),
                            Operand::new(y.va() + (y_plane * 4) as u64, HIDDEN),
                            [0; 3],
                        )
                        .and_then(|dispatch| dispatch.mixed())
                        .expect("the planes' sum"),
                    );
                    summed.va()
                };
                plan.push(
                    ops(
                        STREAM_OP_WRITE,
                        HIDDEN,
                        count,
                        Operand::new(rows.va(), width),
                        Operand::new(whole, HIDDEN),
                        Operand::new(mix.va(), columns),
                        Operand::default(),
                        [RANK as u32, 0, 0],
                    )
                    .map(|dispatch| dispatch.with_slices(slices as u32, stride as u32))
                    .and_then(|dispatch| dispatch.mixed())
                    .expect("the write"),
                );
            }
            let read = norm(
                normed.va(),
                rows.va(),
                weight.va(),
                HIDDEN,
                BRANCHES,
                count,
                strides,
                strides,
                BRANCHES,
                1e-6,
                Some(Quartered {
                    rows: quartered.then(|| quarter.va()),
                    half: (count == 1 || halves).then(|| half.va()),
                    tile: halves && count > 1,
                }),
            )
            .expect("the norm");
            let read = if fused {
                read.with_write(FusedWrite {
                    y: Operand::new(y.va(), HIDDEN),
                    inputs: Operand::new(mix.va(), columns),
                    first: RANK as u32,
                    slices: slices as u32,
                    slice_stride: stride as u32,
                    y_slices: y_slices as u32,
                    y_slice_stride: y_plane as u32,
                    received: None,
                })
                .expect("the fused write")
            } else {
                read
            };
            plan.push(read.mixed().expect("the norm in the mixed buffer"));
            runner.submit(&plan).expect("the read runs");
            let mut answer = rows.read_f32(0, count * width).expect("read");
            answer.extend(normed.read_f32(0, count * width).expect("read"));
            if quartered {
                answer.extend(quarter.read_f32(0, count * width).expect("read"));
            }
            let mut halves = vec![0_u8; count * width * 2];
            half.read(0, &mut halves).expect("read");
            (answer, halves)
        };
        let (fused, fused_half) = run(&mut runner, true, true, false);
        let (plain, plain_half) = run(&mut runner, false, true, false);
        // **a norm that names no quarter rows writes the stream, the normed rows and the half form it writes naming
        // them** (a stream read's norm, whose products read the half form alone: 2026-12-17)
        let (named, named_half) = run(&mut runner, true, true, true);
        let (unnamed, unnamed_half) = run(&mut runner, true, false, true);
        assert!(
            named[..2 * count * width]
                .iter()
                .zip(&unnamed)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{count} rows over {slices} slices, y in {y_slices}: naming no quarter rows moved the stream or the norm"
        );
        assert_eq!(
            named_half, unnamed_half,
            "{count} rows over {slices} slices, y in {y_slices}: naming no quarter rows moved the half form"
        );
        let differing = fused
            .iter()
            .zip(&plain)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{count} rows over {slices} slices, y in {y_slices}: the fused write differs"
        );
        if count == 1 {
            assert_eq!(fused_half, plain_half, "the single row's half form differs");
        }
        // the answer's digest, a norm's change held to the bits of the program before it
        let digest = fused
            .iter()
            .map(|value| u64::from(value.to_bits()))
            .chain(fused_half.iter().map(|byte| u64::from(*byte)))
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, word| {
                (hash ^ word).wrapping_mul(0x0100_0000_01b3)
            });
        println!(
            "qwen4-fused write rows={count} slices={slices} y_slices={y_slices} differing=0 digest={digest:016x}"
        );
    }
    let count = 16;
    let hidden: Vec<f32> = (0..count * HIDDEN).map(|index| unit(43, index)).collect();
    let shared: Vec<f32> = (0..count * HIDDEN)
        .map(|index| unit(47, index) * 2.0)
        .collect();
    let logits: Vec<f32> = (0..count).map(|index| unit(53, index) * 4.0).collect();
    let logits = device(&mut runner, &floats(&logits));
    let fused = {
        let (hidden, shared) = (
            device(&mut runner, &floats(&hidden)),
            device(&mut runner, &floats(&shared)),
        );
        let dispatch = ops(
            STREAM_OP_GATE_ADD,
            HIDDEN,
            count,
            Operand::new(hidden.va(), HIDDEN),
            Operand::new(shared.va(), HIDDEN),
            Operand::new(logits.va(), 1),
            Operand::new(hidden.va(), HIDDEN),
            [1, 0, 0],
        )
        .and_then(|dispatch| dispatch.mixed())
        .expect("the gated addition");
        runner.submit(&[dispatch]).expect("runs");
        hidden.read_f32(0, count * HIDDEN).expect("read")
    };
    let plain = {
        let (hidden, shared) = (
            device(&mut runner, &floats(&hidden)),
            device(&mut runner, &floats(&shared)),
        );
        let gate = ops(
            STREAM_OP_SIGMOID_GATE,
            HIDDEN,
            count,
            Operand::new(shared.va(), HIDDEN),
            Operand::new(shared.va(), HIDDEN),
            Operand::new(logits.va(), 1),
            Operand::default(),
            [1, 0, 0],
        )
        .and_then(|dispatch| dispatch.mixed())
        .expect("the gate");
        let add = ops(
            STREAM_OP_ADD,
            HIDDEN,
            count,
            Operand::new(hidden.va(), HIDDEN),
            Operand::new(hidden.va(), HIDDEN),
            Operand::default(),
            Operand::new(shared.va(), HIDDEN),
            [0; 3],
        )
        .and_then(|dispatch| dispatch.mixed())
        .expect("the addition");
        runner.submit(&[gate, add]).expect("runs");
        hidden.read_f32(0, count * HIDDEN).expect("read")
    };
    assert!(
        fused
            .iter()
            .zip(&plain)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the gated addition differs from the gate and the addition"
    );
    println!("qwen4-fused gate_add rows={count} differing=0");
}

/// **The products' tile of `width`-wide rows**: where row `row`'s column `column` sits, in halves (`PrefillHalf`'s
/// layout: a group of sixteen rows `16 · width` halves, a contraction step of 128 columns 2048, a run of sixteen
/// columns 256, a lane `row % 16 + 16 · (which eight)` eight, and its eight in `0, 2, 1, 3, 4, 6, 5, 7` order).
fn tile_at(row: usize, column: usize, width: usize) -> usize {
    let eight = column & 7;
    let within = (eight & !3) | ((eight & 1) << 1) | ((eight >> 1) & 1);
    (row / 16) * 16 * width
        + (column / 128) * 2048
        + ((column >> 4) & 7) * 256
        + ((row & 15) + 16 * ((column >> 3) & 1)) * 8
        + within
}

/// **The shared expert's gated activation sums its operands' slices, writes several rows' tile as the pass's
/// conversion does, and answers a row alone as inside a batch**: `silu(Σ gate) · Σ up` over four slices of sixteen rows
/// 512 wide; the batch's tile written by the activation itself is the bytes `PrefillHalf` makes of its `f32` rows, each
/// row's place in it the same row run alone (its flat half form, unpermuted) bit for bit, and every value within half
/// precision of the host's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_shared_activation_sums_its_slices_alone_and_batched() {
    use crate::kernels::stream::STREAM_OP_SILU_MUL;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (count, width, slices) = (16_usize, 512_usize, 4_usize);
    let slice = count * width;
    let gate: Vec<f32> = (0..slices * slice)
        .map(|index| unit(59, index) * 2.0)
        .collect();
    let up: Vec<f32> = (0..slices * slice)
        .map(|index| unit(61, index) * 2.0)
        .collect();
    let (gate_at, up_at) = (
        device(&mut runner, &floats(&gate)),
        device(&mut runner, &floats(&up)),
    );
    let halves = |buffer: &MemoryBuffer, length: usize| {
        let mut bytes = vec![0_u8; length * 2];
        buffer.read(0, &mut bytes).expect("read");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect::<Vec<u16>>()
    };
    // `None` the batch's `f32` rows then `PrefillHalf`, `Some(None)` the batch's own tile, `Some(Some(row))` one row's
    // flat half form
    let run = |runner: &mut DispatchRunner, form: Option<Option<usize>>| {
        let row = form.flatten();
        let rows = if row.is_some() { 1 } else { count };
        let skip = (row.unwrap_or(0) * width * 4) as u64;
        let out = runner
            .allocate_device((count * width * 4) as u64)
            .expect("out");
        let tile = runner
            .allocate_device((count * width * 2) as u64)
            .expect("tile");
        let mut dispatch = ops(
            STREAM_OP_SILU_MUL,
            width,
            rows,
            Operand::new(out.va(), width),
            Operand::new(gate_at.va() + skip, width),
            Operand::default(),
            Operand::new(up_at.va() + skip, width),
            [0; 3],
        )
        .expect("the activation")
        .with_slices(slices as u32, slice as u32);
        dispatch = match form {
            Some(Some(_)) => dispatch.with_flat_half(out.va()),
            Some(None) => dispatch.with_tile_half(tile.va()),
            None => dispatch,
        };
        let mut plan = vec![dispatch.mixed().expect("mixed")];
        if form.is_none() {
            plan.push(half(tile.va(), out.va(), width, count));
        }
        runner.submit(&plan).expect("runs");
        if rows == 1 {
            halves(&out, width)
        } else {
            halves(&tile, count * width)
        }
    };
    let converted = run(&mut runner, None);
    let batched = run(&mut runner, Some(None));
    assert!(
        converted == batched,
        "the activation's tile differs from PrefillHalf's of its f32 rows"
    );
    let mut worst = 0.0_f64;
    for row in 0..count {
        let flat = run(&mut runner, Some(Some(row)));
        for column in 0..width {
            // half_flat's order: within each four, the pairs' two halves swapped
            let at = (column & !3) | ((column & 1) << 1) | ((column >> 1) & 1);
            let in_tile = batched[tile_at(row, column, width)];
            assert_eq!(
                flat[at], in_tile,
                "row {row} column {column}: alone and batched differ"
            );
            let sum = |values: &[f32]| {
                (0..slices)
                    .map(|s| f64::from(values[s * slice + row * width + column]))
                    .sum::<f64>()
            };
            let (g, u) = (sum(&gate), sum(&up));
            let host = g / (1.0 + (-g).exp()) * u;
            let device = f16_to_f64(in_tile);
            worst = worst.max((device - host).abs() / host.abs().max(1.0));
        }
    }
    assert!(
        worst < 2e-3,
        "the activation strays {worst:.3e} from the host"
    );
    println!(
        "qwen4-shared activation rows={count} slices={slices} worst={worst:.3e} tile_equal=true alone_equal=true"
    );
}

/// **The stream read's folds answer the launches they replace** (the decode fusion series, step 4): at one row, the
/// `down`-and-inject product with its `silu` folded against the product then `OP_SILU` (the rank columns and their half
/// form, over the plane's sixteen slices), and the `up` product with the branches' mean folded against the product then
/// `OP_MIX` (`x` and its half form), for the `Q8_0` and the BF16 planes; each fold twice, and its counters back at zero.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_stream_read_folds_answer_the_unfolded_bits() {
    use super::stream_layer::{FOLD_GROUP_ROWS, fold};
    use crate::kernels::product::{STREAM_FOLD_MIX, STREAM_FOLD_SILU};
    use crate::kernels::stream::STREAM_OP_MIX;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let width = BRANCHES * HIDDEN;
    let allocate = |runner: &DispatchRunner, bytes: usize| {
        runner
            .allocate_device(bytes.max(256) as u64)
            .expect("a buffer")
    };
    let halves = |buffer: &MemoryBuffer, count: usize| {
        let mut bytes = vec![0_u8; 2 * count];
        buffer.read(0, &mut bytes).expect("the halves read");
        bytes
    };
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let row: Vec<f32> = (0..COLUMNS).map(|index| unit(29, index) * 2.0).collect();
    let row = device(&mut runner, &floats(&row));
    let half_row = allocate(&runner, 16 * COLUMNS * 2);
    let low: Vec<f32> = (0..RANK).map(|index| unit(31, index)).collect();
    let low = device(&mut runner, &floats(&low));
    let low_half = allocate(&runner, 16 * RANK * 2);
    runner
        .submit(&[
            half(half_row.va(), row.va(), COLUMNS, 1),
            half(low_half.va(), low.va(), RANK, 1),
        ])
        .expect("the half rows");
    let normed: Vec<f32> = (0..width).map(|index| unit(37, index) * 3.0).collect();
    let normed = device(&mut runner, &floats(&normed));
    let counters = allocate(&runner, 4_096);
    let zeroed = |counters: &MemoryBuffer| {
        counters
            .read_f32(0, 1_024)
            .expect("the counters")
            .iter()
            .all(|word| word.to_bits() == 0)
    };
    for (kind, seed) in [(Kind::Q8, 3), (Kind::Bf16, 5)] {
        // `silu` of the `down` product's rank columns
        let down = weights(kind, seed);
        let shift = contraction_slices(&down.plane);
        let slices = 1_usize << shift;
        let mix_slice = MOST * ROWS;
        let down_bytes = device(&mut runner, &down.bytes);
        let mix = allocate(&runner, slices * mix_slice * 4);
        let product = || {
            let mut product = gemm(&down.plane, mix.va(), half_row.va(), down_bytes.va(), 1);
            slice_contraction(&mut product, shift, (mix_slice * 4) as u32);
            product
        };
        let (low_a, low_half_a) = (allocate(&runner, RANK * 4), allocate(&runner, RANK * 2));
        let silu = ops(
            STREAM_OP_SILU,
            RANK,
            1,
            Operand::new(low_a.va(), RANK),
            Operand::new(mix.va(), ROWS),
            Operand::default(),
            Operand::default(),
            [0; 3],
        )
        .map(|dispatch| {
            dispatch
                .with_slices(slices as u32, mix_slice as u32)
                .with_flat_half(low_half_a.va())
        })
        .and_then(|dispatch| dispatch.mixed())
        .expect("SiLU");
        runner.submit(&[product(), silu]).expect("unfolded SiLU");
        let (low_a, low_half_a) = (
            low_a.read_f32(0, RANK).expect("read"),
            halves(&low_half_a, RANK),
        );
        for round in 0..2 {
            let (low_b, low_half_b) = (allocate(&runner, RANK * 4), allocate(&runner, RANK * 2));
            let mut folded = product();
            fold(
                &mut folded,
                counters.va(),
                low_b.va(),
                Some(low_half_b.va()),
                0,
                STREAM_FOLD_SILU,
                slices,
                RANK,
                u32::MAX as usize,
            );
            runner.submit(&[folded]).expect("folded SiLU");
            assert!(
                same(&low_a, &low_b.read_f32(0, RANK).expect("read")),
                "{kind:?} round {round}: the folded SiLU is not OP_SILU's"
            );
            assert_eq!(
                low_half_a,
                halves(&low_half_b, RANK),
                "{kind:?} round {round}: the folded SiLU's half form is not OP_SILU's"
            );
            assert!(
                zeroed(&counters),
                "{kind:?} round {round}: a SiLU key's counter stayed"
            );
        }
        // the branches' mean of the `up` product
        let up = shaped(kind, seed + 10, width, width, RANK);
        assert_eq!(
            contraction_slices(&up.plane),
            0,
            "{kind:?}: the up plane is whole"
        );
        let up_bytes = device(&mut runner, &up.bytes);
        let quarter = allocate(&runner, width * 4);
        let product = || gemm(&up.plane, quarter.va(), low_half.va(), up_bytes.va(), 1);
        let (x_a, x_half_a) = (allocate(&runner, HIDDEN * 4), allocate(&runner, HIDDEN * 2));
        let mean = ops(
            STREAM_OP_MIX,
            HIDDEN,
            1,
            Operand::new(x_a.va(), HIDDEN),
            Operand::new(quarter.va(), width),
            Operand::default(),
            Operand::new(normed.va(), width),
            [0; 3],
        )
        .map(|dispatch| dispatch.with_flat_half(x_half_a.va()))
        .and_then(|dispatch| dispatch.mixed())
        .expect("the mean");
        runner.submit(&[product(), mean]).expect("unfolded mean");
        let (x_a, x_half_a) = (
            x_a.read_f32(0, HIDDEN).expect("read"),
            halves(&x_half_a, HIDDEN),
        );
        for round in 0..2 {
            let (x_b, x_half_b) = (allocate(&runner, HIDDEN * 4), allocate(&runner, HIDDEN * 2));
            let mut folded = product();
            fold(
                &mut folded,
                counters.va() + 512,
                x_b.va(),
                Some(x_half_b.va()),
                normed.va(),
                STREAM_FOLD_MIX,
                BRANCHES,
                HIDDEN,
                HIDDEN / FOLD_GROUP_ROWS,
            );
            runner.submit(&[folded]).expect("folded mean");
            assert!(
                same(&x_a, &x_b.read_f32(0, HIDDEN).expect("read")),
                "{kind:?} round {round}: the folded mean is not OP_MIX's"
            );
            assert_eq!(
                x_half_a,
                halves(&x_half_b, HIDDEN),
                "{kind:?} round {round}: the folded mean's half form is not OP_MIX's"
            );
            assert!(
                zeroed(&counters),
                "{kind:?} round {round}: a mean key's counter stayed"
            );
        }
        println!("qwen4-stream-folds {kind:?} slices={slices} silu_equal=true mean_equal=true");
    }
}

/// **The shared expert's folds answer the launches they replace** (`stream_feed_plan`'s one-row chain): the gate and up
/// products meeting on one key and writing `half(silu(Σ gate) · Σ up)` against both products then `OP_SILU_MUL`'s flat
/// half, and the down product gating its rows in place by the logit it folds from sixteen partials against the product
/// then `OP_SIGMOID_GATE` over the logit `route_for`'s halving tree makes of the same partials; for the `Q8_0` and the
/// BF16 planes, each fold twice, and its counters back at zero.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_shared_expert_folds_answer_the_unfolded_bits() {
    use super::stream_layer::{FOLD_GROUP_ROWS, fold};
    use crate::kernels::product::{STREAM_FOLD_GATE, STREAM_FOLD_SILU_MUL};
    use crate::kernels::stream::{STREAM_OP_SIGMOID_GATE, STREAM_OP_SILU_MUL};
    const FEED: usize = 512;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let allocate = |runner: &DispatchRunner, bytes: usize| {
        runner
            .allocate_device(bytes.max(256) as u64)
            .expect("a buffer")
    };
    let halves = |buffer: &MemoryBuffer, count: usize| {
        let mut bytes = vec![0_u8; 2 * count];
        buffer.read(0, &mut bytes).expect("the halves read");
        bytes
    };
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let x: Vec<f32> = (0..HIDDEN).map(|index| unit(41, index) * 2.0).collect();
    let x = device(&mut runner, &floats(&x));
    let x_half = allocate(&runner, 16 * HIDDEN * 2);
    let feed: Vec<f32> = (0..FEED).map(|index| unit(43, index)).collect();
    let feed = device(&mut runner, &floats(&feed));
    let feed_half = allocate(&runner, 16 * FEED * 2);
    runner
        .submit(&[
            half(x_half.va(), x.va(), HIDDEN, 1),
            half(feed_half.va(), feed.va(), FEED, 1),
        ])
        .expect("the half rows");
    // the router's partials of 257 rows, the shared gate's last, and its logit by the halving tree
    let partials: Vec<f32> = (0..257 * 16).map(|index| unit(47, index) * 4.0).collect();
    let shared = &partials[256 * 16..];
    let eight: Vec<f32> = (0..8).map(|k| shared[k] + shared[k + 8]).collect();
    let four: Vec<f32> = (0..4).map(|k| eight[k] + eight[k + 4]).collect();
    let logit = (four[0] + four[2]) + (four[1] + four[3]);
    let partials = device(&mut runner, &floats(&partials));
    let logit = device(&mut runner, &floats(&[logit]));
    let counters = allocate(&runner, 4_096);
    let zeroed = |counters: &MemoryBuffer| {
        counters
            .read_f32(0, 1_024)
            .expect("the counters")
            .iter()
            .all(|word| word.to_bits() == 0)
    };
    for (kind, seed) in [(Kind::Q8, 51), (Kind::Bf16, 53)] {
        let gate = shaped(kind, seed, FEED, FEED, HIDDEN);
        let up = shaped(kind, seed + 1, FEED, FEED, HIDDEN);
        let shift = contraction_slices(&gate.plane);
        let slices = 1_usize << shift;
        let (gate_bytes, up_bytes) = (
            device(&mut runner, &gate.bytes),
            device(&mut runner, &up.bytes),
        );
        let (gate_at, up_at) = (
            allocate(&runner, slices * FEED * 4),
            allocate(&runner, slices * FEED * 4),
        );
        let products = || {
            [(&gate, &gate_bytes, &gate_at), (&up, &up_bytes, &up_at)].map(
                |(weights, bytes, at)| {
                    let mut product = gemm(&weights.plane, at.va(), x_half.va(), bytes.va(), 1);
                    slice_contraction(&mut product, shift, (FEED * 4) as u32);
                    product
                },
            )
        };
        let unfolded = allocate(&runner, FEED * 4);
        let unfolded_half = allocate(&runner, FEED * 2);
        let activation = ops(
            STREAM_OP_SILU_MUL,
            FEED,
            1,
            Operand::new(unfolded.va(), FEED),
            Operand::new(gate_at.va(), FEED),
            Operand::default(),
            Operand::new(up_at.va(), FEED),
            [0; 3],
        )
        .map(|dispatch| {
            dispatch
                .with_slices(slices as u32, FEED as u32)
                .with_flat_half(unfolded_half.va())
        })
        .and_then(|dispatch| dispatch.mixed())
        .expect("the activation");
        let [g, u] = products();
        runner
            .submit(&[g, u, activation])
            .expect("unfolded activation");
        let expected = halves(&unfolded_half, FEED);
        for round in 0..2 {
            let folded_half = allocate(&runner, FEED * 2);
            let [mut g, mut u] = products();
            for product in [&mut g, &mut u] {
                fold(
                    product,
                    counters.va(),
                    gate_at.va(),
                    Some(folded_half.va()),
                    up_at.va(),
                    STREAM_FOLD_SILU_MUL,
                    2 * slices,
                    FEED,
                    FEED / FOLD_GROUP_ROWS,
                );
            }
            runner.submit(&[g, u]).expect("folded activation");
            assert_eq!(
                expected,
                halves(&folded_half, FEED),
                "{kind:?} round {round}: the folded activation is not OP_SILU_MUL's"
            );
            assert!(
                zeroed(&counters),
                "{kind:?} round {round}: an activation key's counter stayed"
            );
        }
        // the down product gated by the shared gate's logit
        let down = shaped(kind, seed + 2, HIDDEN, HIDDEN, FEED);
        assert_eq!(
            contraction_slices(&down.plane),
            0,
            "{kind:?}: the down plane is whole"
        );
        let down_bytes = device(&mut runner, &down.bytes);
        let projected = allocate(&runner, HIDDEN * 4);
        let product = || {
            gemm(
                &down.plane,
                projected.va(),
                feed_half.va(),
                down_bytes.va(),
                1,
            )
        };
        let gated = ops(
            STREAM_OP_SIGMOID_GATE,
            HIDDEN,
            1,
            Operand::new(projected.va(), HIDDEN),
            Operand::new(projected.va(), HIDDEN),
            Operand::new(logit.va(), 1),
            Operand::default(),
            [1, 0, 0],
        )
        .and_then(|dispatch| dispatch.mixed())
        .expect("the gate");
        runner.submit(&[product(), gated]).expect("unfolded gate");
        let expected = projected.read_f32(0, HIDDEN).expect("read");
        for round in 0..2 {
            let mut folded = product();
            fold(
                &mut folded,
                counters.va(),
                projected.va(),
                None,
                partials.va() + (256 * 16 * 4) as u64,
                STREAM_FOLD_GATE,
                1,
                HIDDEN,
                HIDDEN / FOLD_GROUP_ROWS,
            );
            runner.submit(&[folded]).expect("folded gate");
            assert!(
                same(&expected, &projected.read_f32(0, HIDDEN).expect("read")),
                "{kind:?} round {round}: the folded gate is not OP_SIGMOID_GATE's"
            );
            assert!(
                zeroed(&counters),
                "{kind:?} round {round}: a gate key's counter stayed"
            );
        }
        println!(
            "qwen4-shared-folds {kind:?} slices={slices} activation_equal=true gate_equal=true"
        );
    }
}

/// **A pair's sum left to the read's norm answers the cleared row's all-reduce** (the pair scaling series of
/// 2026-12-12): the norm's fused write over this card's partial with the received one added in its forms, against the
/// exchange's own add (`AddAdd` of the two leaves into a cleared row) and the same norm over that row, `f32` and BF16
/// leaves, one row and sixteen, every row real and five of sixteen padding; with negative zeros, an infinity and a
/// subnormal among the leaves. The stream the norm leaves and its normed rows and quarter rows are compared over the
/// whole pass (a padding row reads the cleared row's `+0` on both roads).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_a_pairs_sum_folded_into_the_read_answers_the_cleared_rows_sum() {
    use crate::kernels::program::{Dispatch, Program};
    use crate::kernels::qwen::{OPERAND_B_SHIFT, OPERAND_ROUNDED, OPERAND_STORED};
    use crate::kernels::stream::{FusedWrite, NormStrides, Quartered, norm};
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let width = BRANCHES * HIDDEN;
    let columns = ROWS;
    let weight: Vec<f32> = (0..width)
        .map(|index| 1.0 + unit(53, index) * 0.5)
        .collect();
    let weight = device(&mut runner, &floats(&weight));
    let strides = NormStrides {
        row: width,
        group: HIDDEN,
    };
    let special = |index: usize, value: f32| match index % 997 {
        3 => -0.0,
        5 => 0.0,
        7 => f32::from_bits(0x0000_0123),
        11 => 3.0e38,
        13 if index.is_multiple_of(2) => f32::INFINITY,
        _ => value,
    };
    for (count, real, bf16) in [
        (1_usize, 1_usize, false),
        (1, 1, true),
        (16, 16, false),
        (16, 16, true),
        (16, 11, true),
    ] {
        let slices = 16;
        let stride = MOST * columns;
        let stream: Vec<f32> = (0..count * width).map(|index| unit(59, index)).collect();
        let own: Vec<f32> = (0..count * HIDDEN)
            .map(|index| special(index, unit(61, index) * 4.0))
            .collect();
        let received: Vec<f32> = (0..count * HIDDEN)
            .map(|index| special(index + 2, unit(67, index) * 4.0))
            .collect();
        let received_bytes: Vec<u8> = if bf16 {
            received
                .iter()
                .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        } else {
            floats(&received)
        };
        let mix: Vec<f32> = (0..slices * stride)
            .map(|index| unit(71, index) * 3.0)
            .collect();
        let (own, received, mix) = (
            device(&mut runner, &floats(&own)),
            device(&mut runner, &received_bytes),
            device(&mut runner, &floats(&mix)),
        );
        let leaves = if bf16 {
            OPERAND_ROUNDED | (OPERAND_STORED << OPERAND_B_SHIFT)
        } else {
            0
        };
        let run = |runner: &mut DispatchRunner, folded: bool| {
            let rows = device(runner, &floats(&stream));
            let cleared = device(runner, &floats(&vec![0.0; count * HIDDEN]));
            let normed = runner
                .allocate_device((count * width * 4) as u64)
                .expect("normed");
            let quarter = runner
                .allocate_device((count * width * 4) as u64)
                .expect("quarter");
            let mut plan = Vec::new();
            if !folded {
                plan.push(Dispatch {
                    program: Program::Elementwise,
                    barrier: true,
                    workgroups: (real * HIDDEN).div_ceil(256) as u32,
                    arguments: super::tensor::exchange_sum_arguments(
                        cleared.va(),
                        own.va(),
                        received.va(),
                        real * HIDDEN,
                        (0, leaves),
                    ),
                });
            }
            let read = norm(
                normed.va(),
                rows.va(),
                weight.va(),
                HIDDEN,
                BRANCHES,
                count,
                strides,
                strides,
                BRANCHES,
                1e-6,
                Some(Quartered {
                    rows: Some(quarter.va()),
                    half: None,
                    tile: false,
                }),
            )
            .expect("the norm")
            .with_write(FusedWrite {
                y: Operand::new(if folded { own.va() } else { cleared.va() }, HIDDEN),
                inputs: Operand::new(mix.va(), columns),
                first: RANK as u32,
                slices: slices as u32,
                slice_stride: stride as u32,
                y_slices: 1,
                y_slice_stride: 0,
                received: folded.then(|| (received.va(), if bf16 { 0b11 } else { 0 }, real as u32)),
            })
            .expect("the fused write");
            plan.push(read.mixed().expect("the norm in the mixed buffer"));
            runner.submit(&plan).expect("the read runs");
            let mut answer = rows.read_f32(0, count * width).expect("read");
            answer.extend(normed.read_f32(0, count * width).expect("read"));
            answer.extend(quarter.read_f32(0, count * width).expect("read"));
            answer
        };
        let folded = run(&mut runner, true);
        let plain = run(&mut runner, false);
        let differing: Vec<usize> = folded
            .iter()
            .zip(&plain)
            .enumerate()
            .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
            .map(|(at, _)| at)
            .take(8)
            .collect();
        assert!(
            differing.is_empty(),
            "{count} rows ({real} real), BF16 {bf16}: the folded read differs at {differing:?}"
        );
        println!("qwen4-folded read rows={count} real={real} bf16={bf16} differing=0");
    }
}

/// `value` rounded to BF16, nearest even, as the exchange's `round` does (a NaN the quiet NaN).
fn bf16_of(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// **Every `Q8_0` product mirrors its real rows into a pair's peer** (the pair scaling series of 2026-12-12,
/// `schedule::tensor::mirror_partial`; Qwen4's attention and mixer output products): the one-row form, the sixteen-
/// and thirty-two-token tiles and the wide tile, at real rows below the pass's width, under the exact and the BF16
/// exchange: the product's own rows are the bits of the same pass unmirrored, and the mirror holds those rows (`f32`,
/// or each rounded to BF16 two bytes a value) for the real tokens and the sentinel past them.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_every_q8_0_product_mirrors_its_real_rows() {
    const SENTINEL: u8 = 0xa5;
    const OUT_ROWS: usize = 2_048;
    const IN_COLUMNS: usize = 2_048;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let weights = shaped(Kind::Q8, 0x51, OUT_ROWS, OUT_ROWS, IN_COLUMNS);
    let weight_buffer = device(&mut runner, &weights.bytes);
    let base = weight_buffer.va();
    let rows: Vec<f32> = (0..MOST * IN_COLUMNS)
        .map(|index| unit(73, index) * 2.0)
        .collect();
    let activations = device(&mut runner, &floats(&rows));
    let mut total = 0_usize;
    for (tokens, real) in [
        (1_usize, 1_usize),
        (16, 5),
        (32, 29),
        (64, 64),
        (256, 200),
        (256, 256),
    ] {
        let half_rows = runner
            .allocate_device((tokens.max(16) * IN_COLUMNS * 2) as u64)
            .expect("the half rows");
        runner
            .submit(&[half(half_rows.va(), activations.va(), IN_COLUMNS, tokens)])
            .expect("the half rows are written");
        let count = tokens.max(16) * OUT_ROWS;
        let plain = device(&mut runner, &vec![SENTINEL; count * 4]);
        let unmirrored = gemm(&weights.plane, plain.va(), half_rows.va(), base, tokens);
        runner
            .submit(std::slice::from_ref(&unmirrored))
            .expect("the pass runs");
        let mut want = vec![0_u8; count * 4];
        plain.read(0, &mut want).expect("read");
        for bf16 in [false, true] {
            let own = device(&mut runner, &vec![SENTINEL; count * 4]);
            let mirror = device(&mut runner, &vec![SENTINEL; count * 4]);
            let mut mirrored = [gemm(&weights.plane, own.va(), half_rows.va(), base, tokens)];
            assert!(
                super::tensor::mirror_partial(
                    &mut mirrored,
                    own.va(),
                    mirror.va(),
                    real,
                    None,
                    bf16
                )
                .is_some(),
                "{:?} mirrors",
                mirrored[0].program
            );
            runner.submit(&mirrored).expect("the pass runs");
            let mut got = vec![0_u8; count * 4];
            own.read(0, &mut got).expect("read");
            let mut mirror_got = vec![0_u8; count * 4];
            mirror.read(0, &mut mirror_got).expect("read");
            let mut expected = vec![SENTINEL; count * 4];
            let kept = &want[..real * OUT_ROWS * 4];
            if bf16 {
                for (at, value) in kept.chunks(4).enumerate() {
                    let value = f32::from_le_bytes(value.try_into().expect("a word"));
                    expected[2 * at..2 * at + 2].copy_from_slice(&bf16_of(value).to_le_bytes());
                }
            } else {
                expected[..kept.len()].copy_from_slice(kept);
            }
            let own_differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            let mirror_differing = mirror_got
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a != b)
                .count();
            println!(
                "q8_0_mirror program={:?} tokens={tokens} real={real} bf16={bf16} own_differing={own_differing} mirror_differing={mirror_differing}",
                mirrored[0].program
            );
            total += own_differing + mirror_differing;
        }
    }
    assert_eq!(total, 0, "every byte of every output and every mirror");
}

/// **Several rows' read mixes over the stream itself as it mixed over the normed rows**, a prompt's or a decode step's
/// (2026-12-19): the norm storing each row's four scales and no rows, then `STREAM_OP_MIX_STREAM` recomputing
/// `(x · r) · w` from the stream, against the norm storing its rows and `STREAM_OP_MIX` reading them back; `x` and its
/// half form in the products' tile word for word, over rows of zeros, a NaN, squares past the largest `f32`, subnormals
/// and gains of `-0`, at 2, 9, 16 and 128 rows (a decode step's widths), 17 and 1,024.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_several_rows_read_mix_over_the_stream_answers_the_normed_rows_bits() {
    use crate::kernels::stream::{NormStrides, STREAM_OP_MIX, STREAM_OP_MIX_STREAM, norm};
    const MOST_ROWS: usize = 1_024;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let width = BRANCHES * HIDDEN;
    let allocate = |runner: &DispatchRunner, bytes: usize| {
        runner
            .allocate_device(bytes.max(256) as u64)
            .expect("a buffer")
    };
    let mut stream: Vec<f32> = (0..MOST_ROWS * width)
        .map(|index| unit(53, index) * 3.0)
        .collect();
    stream[..width].fill(0.0);
    stream[width + 77] = f32::NAN;
    for value in &mut stream[2 * width..3 * width] {
        *value *= 1.0e30;
    }
    for value in &mut stream[3 * width..4 * width] {
        *value *= 1.0e-39;
    }
    let mut gains: Vec<f32> = (0..width).map(|index| 1.0 + unit(59, index)).collect();
    gains[5] = -0.0;
    gains[HIDDEN + 9] = -0.0;
    let gates: Vec<f32> = (0..MOST_ROWS * width)
        .map(|index| unit(61, index) * 4.0)
        .collect();
    let stream = device(&mut runner, &floats(&stream));
    let gains = device(&mut runner, &floats(&gains));
    let gates = device(&mut runner, &floats(&gates));
    let normed = allocate(&runner, MOST_ROWS * width * 4);
    let strides = NormStrides {
        row: width,
        group: HIDDEN,
    };
    let tile_bytes = MOST_ROWS.div_ceil(16) * 16 * HIDDEN * 2;
    let halves = |buffer: &MemoryBuffer| {
        let mut bytes = vec![0_u8; tile_bytes];
        buffer.read(0, &mut bytes).expect("the halves read");
        bytes
    };
    // a decode step's padded widths (9, 16, 128) beside a prompt's
    for count in [2_usize, 9, 16, 17, 128, MOST_ROWS] {
        let mut run = |scales: bool| {
            let (x, x_half) = (
                allocate(&runner, MOST_ROWS * HIDDEN * 4),
                allocate(&runner, tile_bytes),
            );
            let norm = norm(
                if scales { 0 } else { normed.va() },
                stream.va(),
                gains.va(),
                HIDDEN,
                BRANCHES,
                count,
                strides,
                strides,
                BRANCHES,
                1.0e-6,
                None,
            )
            .map(|dispatch| {
                if scales {
                    dispatch.with_scales(normed.va())
                } else {
                    dispatch
                }
            })
            .and_then(|dispatch| dispatch.mixed())
            .expect("the norm");
            let mix = if scales {
                ops(
                    STREAM_OP_MIX_STREAM,
                    HIDDEN,
                    count,
                    Operand::new(x.va(), HIDDEN),
                    Operand::new(gates.va(), width),
                    Operand::new(normed.va(), BRANCHES),
                    Operand::new(stream.va(), width),
                    [HIDDEN as u32, 0, 0],
                )
                .map(|dispatch| dispatch.with_gains(gains.va()))
            } else {
                ops(
                    STREAM_OP_MIX,
                    HIDDEN,
                    count,
                    Operand::new(x.va(), HIDDEN),
                    Operand::new(gates.va(), width),
                    Operand::default(),
                    Operand::new(normed.va(), width),
                    [0; 3],
                )
            }
            .map(|dispatch| dispatch.with_tile_half(x_half.va()))
            .and_then(|dispatch| dispatch.mixed())
            .expect("the mix");
            runner.submit(&[norm, mix]).expect("the read");
            (
                x.read_f32(0, count * HIDDEN).expect("read"),
                halves(&x_half),
            )
        };
        let (x_a, half_a) = run(false);
        let (x_b, half_b) = run(true);
        let differing = x_a
            .iter()
            .zip(&x_b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{count} rows: the mix over the stream is not the normed rows' mix"
        );
        assert!(
            half_a == half_b,
            "{count} rows: the mix over the stream's half form is not the normed rows'"
        );
        assert!(x_a[HIDDEN..2 * HIDDEN].iter().any(|value| value.is_nan()));
        println!("qwen4-mix-over-the-stream rows={count} differing=0 half_equal=true");
    }
}
