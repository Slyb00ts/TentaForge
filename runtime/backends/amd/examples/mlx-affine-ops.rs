// =============================================================================
// File: mlx-affine-ops.rs
// Description: Checks every MLX affine program on the card against the independent reference: each product, at its four shapes, on real tensors of the MLX files and on GGUF Q4_1/Q5_1 blocks, against an f64 product of the reference's dequantized weights; the gather bit for bit; then measures each product's weight bandwidth beside the Q8_0 and Q4_K products (diagnostic).
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example mlx-affine-ops [-- --widths]
// =============================================================================

//! **What is compared** (TF-P02-079, the ADR-0016 amendment of 2026-10-07).
//!
//! - **The products.** A tensor is written into the resident affine layout by the transcoder,
//!   multiplied on the card by half-precision activations, and held to `Σ x · w` in `f64`, where
//!   `x` is the same activation rounded to half precision and `w` is
//!   `tenta_reference::mlx::dequantize`'s weight (for `Q4_1`/`Q5_1`, the registry's decode). The
//!   weights are exact on the card, so what remains is the matrix instruction's `f32`
//!   accumulation; the bound is the other half-precision products' — `max |error| < 2e-2` and
//!   cosine `≥ 0.99999` — and the figures printed are far inside it.
//! - **The gather**, bit for bit against the reference's rows, every bits value and group.
//! - **The bandwidth** of each product at one token and at 128, against `Q8GemmF16` and
//!   `Q4GemmF16` on a matrix of the same shape. Diagnostic: four copies of each plane are cycled so
//!   the card's cache does not hold them, and the figure is weight bytes over wall time.
//! - **The activation conversions at 384 and 896 columns** (`--widths` runs these alone; MLX
//!   serving, TF-P02-079): the engine's `PrefillHalf` writes the tile the products read bit for bit
//!   as this file's `tile` does, its `SiluHalf` the gated tile within half-precision rounding, and
//!   an affine product over the card's own tile meets the products' bound — widths that are whole
//!   128-column steps and not whole 256-element blocks.

use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;
use tenta_backend_amd::kernels::affine::{
    GEMM_AFFINE_NARROW_ROWS_PER_GROUP, GEMM_AFFINE_ROWS_PER_GROUP, affine_gather_arguments,
    affine_gemm_arguments,
};
use tenta_backend_amd::kernels::gemm::{HALF_LANE_ORDER, half_bits, half_value};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, RESIDENT_ROW_GROUP, gemm_arguments, half_arguments, silu_half_arguments,
    sliced_workgroups,
};
use tenta_backend_amd::memory::MemoryBuffer;
use tenta_execution_artifact::{
    AffineResident, AffineScaleEncoding, AffineSource, read_affine_resident_row,
    write_affine_resident, write_q4_1_resident, write_q5_1_resident,
};
use tenta_model_formats::{SafetensorsDocument, SafetensorsDtype, SafetensorsLimits};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, standard_alias,
};
use tenta_reference::mlx::{Affine, dequantize};
use tenta_reference::safetensors::{StoredType, widen};

fn mlx_file() -> &'static str {
    tenta_test_models::path("mlx")
}
const TOLERANCE: f32 = 2.0e-2;
const COSINE: f64 = 0.999_99;

/// A weight made resident, and the reference's value of every element.
struct Weight {
    label: String,
    rows: usize,
    columns: usize,
    layout: AffineResident,
    resident: Vec<u8>,
    values: Vec<f32>,
}

/// The shapes a product is dispatched at: the program, the tokens a workgroup covers, the rows a
/// workgroup answers, and whether the activation is the single token.
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    tokens_per_group: usize,
    rows_per_group: usize,
    flat: bool,
}

const SHAPES: [Shape; 4] = [
    Shape {
        name: "wide",
        tokens_per_group: 128,
        rows_per_group: GEMM_AFFINE_ROWS_PER_GROUP,
        flat: false,
    },
    Shape {
        name: "t32",
        tokens_per_group: 32,
        rows_per_group: GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
        flat: false,
    },
    Shape {
        name: "t16",
        tokens_per_group: 16,
        rows_per_group: GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
        flat: false,
    },
    Shape {
        name: "t1",
        tokens_per_group: 1,
        rows_per_group: RESIDENT_ROW_GROUP,
        flat: true,
    },
];

/// The product at `bits` and shape `shape` (an index into [`SHAPES`]).
fn product(bits: u32, shape: usize) -> io::Result<Program> {
    use Program as P;
    let row = match bits {
        2 => [
            P::MlxAffineQ2GemmF16,
            P::MlxAffineQ2GemmF16T32,
            P::MlxAffineQ2GemmF16T16,
            P::MlxAffineQ2GemmF16T1,
        ],
        3 => [
            P::MlxAffineQ3GemmF16,
            P::MlxAffineQ3GemmF16T32,
            P::MlxAffineQ3GemmF16T16,
            P::MlxAffineQ3GemmF16T1,
        ],
        4 => [
            P::MlxAffineQ4GemmF16,
            P::MlxAffineQ4GemmF16T32,
            P::MlxAffineQ4GemmF16T16,
            P::MlxAffineQ4GemmF16T1,
        ],
        5 => [
            P::MlxAffineQ5GemmF16,
            P::MlxAffineQ5GemmF16T32,
            P::MlxAffineQ5GemmF16T16,
            P::MlxAffineQ5GemmF16T1,
        ],
        6 => [
            P::MlxAffineQ6GemmF16,
            P::MlxAffineQ6GemmF16T32,
            P::MlxAffineQ6GemmF16T16,
            P::MlxAffineQ6GemmF16T1,
        ],
        8 => [
            P::MlxAffineQ8GemmF16,
            P::MlxAffineQ8GemmF16T32,
            P::MlxAffineQ8GemmF16T16,
            P::MlxAffineQ8GemmF16T1,
        ],
        other => return Err(io::Error::other(format!("no product reads {other} bits"))),
    };
    Ok(row[shape])
}

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn other<E: std::fmt::Display>(error: E) -> io::Error {
    io::Error::other(error.to_string())
}

/// The stored bytes of one tensor of a safetensors file, located by the engine's reader.
fn stored(path: &Path, document: &SafetensorsDocument, name: &str) -> io::Result<Vec<u8>> {
    let tensor = document
        .tensor(name)
        .ok_or_else(|| io::Error::other(format!("{path:?} holds no `{name}`")))?;
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start(
        document.data_offset() + tensor.relative_offset,
    ))?;
    let mut bytes = vec![0u8; usize::try_from(tensor.byte_len).map_err(other)?];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// **An MLX affine weight of a real file**, its first `limit` rows: the resident bytes the
/// transcoder writes and the reference's dequantization of the same rows.
fn mlx_weight(
    file: &str,
    base: &str,
    bits: u32,
    group: usize,
    limit: Option<usize>,
) -> io::Result<Weight> {
    let path = Path::new(mlx_file()).join(file);
    let document = SafetensorsDocument::read_file(&path, SafetensorsLimits::default())
        .map_err(|error| io::Error::other(format!("{path:?}: {error:?}")))?;
    let words_tensor = document
        .tensor(&format!("{base}.weight"))
        .ok_or_else(|| io::Error::other(format!("no {base}.weight")))?;
    let scales_tensor = document
        .tensor(&format!("{base}.scales"))
        .ok_or_else(|| io::Error::other(format!("no {base}.scales")))?;
    let (all_rows, word_columns) = (
        words_tensor.shape[0] as usize,
        words_tensor.shape[1] as usize,
    );
    let groups = scales_tensor.shape[1] as usize;
    let columns = groups * group;
    let affine = Affine::new(bits, group).map_err(other)?;
    if Affine::of_shapes(columns, word_columns, groups).map_err(other)? != affine {
        return Err(io::Error::other(format!(
            "{base}: the stored shapes are not {bits} bits at group {group}"
        )));
    }
    let (encoding, stored_type) = match scales_tensor.dtype {
        SafetensorsDtype::F16 => (AffineScaleEncoding::F16, StoredType::F16),
        SafetensorsDtype::Bf16 => (AffineScaleEncoding::Bf16, StoredType::Bf16),
        SafetensorsDtype::F32 => (AffineScaleEncoding::F32, StoredType::F32),
        other => return Err(io::Error::other(format!("{base}: scales as {other:?}"))),
    };
    let rows = limit.map_or(all_rows, |limit| limit.min(all_rows));
    let width = if encoding == AffineScaleEncoding::F32 {
        4
    } else {
        2
    };
    let words = stored(&path, &document, &format!("{base}.weight"))?;
    let scales = stored(&path, &document, &format!("{base}.scales"))?;
    let biases = stored(&path, &document, &format!("{base}.biases"))?;
    let (words, scales, biases) = (
        &words[..rows * word_columns * 4],
        &scales[..rows * groups * width],
        &biases[..rows * groups * width],
    );
    let layout = AffineResident::new(bits, group).map_err(other)?;
    let mut resident = vec![0u8; layout.tensor_bytes(rows, columns).map_err(other)?];
    write_affine_resident(
        &AffineSource {
            layout,
            rows,
            columns,
            words,
            scales,
            biases,
            encoding,
        },
        &mut resident,
    )
    .map_err(other)?;
    let packed: Vec<u32> = words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    let values = dequantize(
        &packed,
        &widen(stored_type, scales),
        &widen(stored_type, biases),
        affine,
        rows,
        columns,
    )
    .map_err(other)?;
    Ok(Weight {
        label: format!("{file}:{base} ({bits}b g{group} {encoding:?}, {rows}x{columns})"),
        rows,
        columns,
        layout,
        resident,
        values,
    })
}

/// **GGUF `Q4_1` or `Q5_1` blocks**, random but shaped like a real tensor's — `d` a small positive
/// half, `m` near `-8 d` or `-16 d` — through the route of the amendment's section 6, with the
/// registry's own decode as the reference.
fn block_affine_weight(bits: u32, rows: usize, columns: usize, seed: u64) -> io::Result<Weight> {
    let block_bytes = if bits == 4 { 20 } else { 24 };
    let blocks = rows * columns / 32;
    let mut file_blocks = vec![0u8; blocks * block_bytes];
    for (index, block) in file_blocks.chunks_exact_mut(block_bytes).enumerate() {
        for (at, byte) in block.iter_mut().enumerate() {
            *byte = (pseudo_random(seed, index * 32 + at).to_bits() >> 3) as u8;
        }
        let d = 0.002 + 0.02 * (pseudo_random(seed + 1, index).abs() / 2.0);
        let m = -d * (1u32 << (bits - 1)) as f32 * (1.0 + pseudo_random(seed + 2, index) / 8.0);
        block[0..2].copy_from_slice(&half_bits(d).to_le_bytes());
        block[2..4].copy_from_slice(&half_bits(m).to_le_bytes());
    }
    let layout = AffineResident::new(bits, 32).map_err(other)?;
    let mut resident = vec![0u8; layout.tensor_bytes(rows, columns).map_err(other)?];
    if bits == 4 {
        write_q4_1_resident(rows, columns, &file_blocks, &mut resident).map_err(other)?;
    } else {
        write_q5_1_resident(rows, columns, &file_blocks, &mut resident).map_err(other)?;
    }
    let alias = if bits == 4 { "gguf-q4-1" } else { "gguf-q5-1" };
    let registry = NumericRegistry::with_standard_formats().map_err(other)?;
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(&registry, alias).map_err(other)?)
            .map_err(other)?,
    )
    .map_err(other)?;
    let mut values = Vec::with_capacity(rows * columns);
    for block in file_blocks.chunks_exact(block_bytes) {
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: block_bytes as u64,
            output_elements: 32,
        });
        let mut out = [0u32; 32];
        decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut out,
            &mut budget,
        )
        .map_err(other)?;
        values.extend(out.iter().map(|bits| f32::from_bits(*bits)));
    }
    Ok(Weight {
        label: format!("GGUF {alias} ({rows}x{columns})"),
        rows,
        columns,
        layout,
        resident,
        values,
    })
}

/// The activation tile the tiled products read: per sixteen tokens, one 512-byte tile per sixteen
/// columns, lane `16 · half + token` at sixteen bytes a lane, its halves in the lane order.
fn tile(tokens: &[Vec<f32>], columns: usize) -> Vec<u8> {
    let chunks = columns / 16;
    let mut bytes = vec![0u8; tokens.len() * columns * 2];
    for (token, values) in tokens.iter().enumerate() {
        let (group, within) = (token / 16, token % 16);
        for (column, value) in values.iter().enumerate() {
            let (chunk, slot) = (column / 16, column % 16);
            let lane = slot / 8 * 16 + within;
            let at = (group * chunks + chunk) * 512 + lane * 16 + HALF_LANE_ORDER[slot % 8] * 2;
            bytes[at..at + 2].copy_from_slice(&half_bits(*value).to_le_bytes());
        }
    }
    bytes
}

/// The single token the flat product reads: eight values a sixteen-byte run, in the lane order.
fn flat(token: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; token.len() * 2];
    for (column, value) in token.iter().enumerate() {
        let at = (column / 8) * 16 + HALF_LANE_ORDER[column % 8] * 2;
        bytes[at..at + 2].copy_from_slice(&half_bits(*value).to_le_bytes());
    }
    bytes
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> io::Result<MemoryBuffer> {
    let mut buffer = runner.allocate_device(bytes.len() as u64)?;
    buffer.write(0, bytes)?;
    Ok(buffer)
}

fn read_floats(buffer: &MemoryBuffer, count: usize) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

/// `Σ x · w` in `f64` for every token and row, over the scoped threads of the host.
fn reference_product(weight: &Weight, activations: &[Vec<f32>]) -> Vec<f32> {
    let rows = weight.rows;
    let mut expected = vec![0.0f32; activations.len() * rows];
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let per = rows.div_ceil(threads);
    let columns = weight.columns;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for first in (0..rows).step_by(per) {
            let last = (first + per).min(rows);
            handles.push(scope.spawn(move || {
                let mut part = vec![0.0f32; activations.len() * (last - first)];
                for (token, x) in activations.iter().enumerate() {
                    for row in first..last {
                        let w = &weight.values[row * columns..(row + 1) * columns];
                        let sum: f64 = w
                            .iter()
                            .zip(x)
                            .map(|(w, x)| f64::from(*w) * f64::from(*x))
                            .sum();
                        part[token * (last - first) + row - first] = sum as f32;
                    }
                }
                (first, last, part)
            }));
        }
        for handle in handles {
            let (first, last, part) = handle.join().expect("a reference thread");
            for token in 0..activations.len() {
                expected[token * rows + first..token * rows + last]
                    .copy_from_slice(&part[token * (last - first)..(token + 1) * (last - first)]);
            }
        }
    });
    expected
}

/// **One product of one weight at one shape and token count**, on the card and in `f64`.
fn check_product(
    runner: &mut DispatchRunner,
    weight: &Weight,
    plane: &MemoryBuffer,
    shape_index: usize,
    tokens: usize,
) -> io::Result<()> {
    let shape = SHAPES[shape_index];
    let padded = weight.rows.next_multiple_of(GEMM_AFFINE_ROWS_PER_GROUP);
    let raw: Vec<Vec<f32>> = (0..tokens)
        .map(|token| {
            (0..weight.columns)
                .map(|column| pseudo_random(0x6d6c_7800 + token as u64, column))
                .collect()
        })
        .collect();
    let rounded: Vec<Vec<f32>> = raw
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| half_value(half_bits(*value)))
                .collect()
        })
        .collect();
    let encoded = if shape.flat {
        flat(&raw[0])
    } else {
        tile(&raw, weight.columns)
    };
    let activation = upload(runner, &encoded)?;
    let output = runner.allocate_device((tokens.max(16) * padded * 4) as u64)?;
    let token_groups = tokens.div_ceil(shape.tokens_per_group);
    let row_groups = padded / shape.rows_per_group;
    runner.submit(&[Dispatch {
        program: product(weight.layout.bits(), shape_index)?,
        barrier: true,
        workgroups: (row_groups * token_groups) as u32,
        arguments: affine_gemm_arguments(
            output.va(),
            plane.va(),
            activation.va(),
            padded,
            weight.columns,
            token_groups,
            weight.layout,
        ),
    }])?;
    let native = read_floats(&output, tokens * padded)?;
    let expected = reference_product(weight, &rounded);
    let (mut worst, mut largest) = (0.0f32, 0.0f32);
    let (mut dot, mut native_square, mut expected_square) = (0.0f64, 0.0f64, 0.0f64);
    for token in 0..tokens {
        for row in 0..padded {
            let got = native[token * padded + row];
            if row >= weight.rows {
                if got.to_bits() != 0 {
                    return Err(io::Error::other(format!(
                        "{}: padding row {row} answered {got}",
                        weight.label
                    )));
                }
                continue;
            }
            let want = expected[token * weight.rows + row];
            if !got.is_finite() {
                return Err(io::Error::other(format!(
                    "{} {}: token {token} row {row} is {got}",
                    weight.label, shape.name
                )));
            }
            worst = worst.max((got - want).abs());
            largest = largest.max(want.abs());
            dot += f64::from(got) * f64::from(want);
            native_square += f64::from(got) * f64::from(got);
            expected_square += f64::from(want) * f64::from(want);
        }
    }
    let cosine = dot / (native_square.sqrt() * expected_square.sqrt());
    println!(
        "mlx_affine_ops product={} shape={} tokens={tokens} weight=\"{}\" max_error={worst:.3e} \
         largest={largest:.3e} relative={:.3e} cosine={cosine:.9}",
        product(weight.layout.bits(), shape_index)?.name(),
        shape.name,
        weight.label,
        worst / largest
    );
    if !worst.lt(&TOLERANCE) || !cosine.is_finite() || cosine < COSINE {
        return Err(io::Error::other(format!(
            "{} at {} departs from the reference: {worst} / cosine {cosine}",
            weight.label, shape.name
        )));
    }
    Ok(())
}

/// **The gather over a whole table**, bit for bit against the reference's rows.
fn check_gather(runner: &mut DispatchRunner, table: &Weight, tokens: &[u32]) -> io::Result<()> {
    let plane = upload(runner, &table.resident)?;
    let ids: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
    let ids_buffer = upload(runner, &ids)?;
    let output = runner.allocate_device((tokens.len() * table.columns * 4) as u64)?;
    runner.submit(&[Dispatch {
        program: Program::MlxAffineGather,
        barrier: true,
        workgroups: tokens.len() as u32,
        arguments: affine_gather_arguments(
            output.va(),
            plane.va(),
            ids_buffer.va(),
            table.columns,
            table.layout,
        ),
    }])?;
    let native = read_floats(&output, tokens.len() * table.columns)?;
    let mut differing = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        let row = *token as usize;
        let expected = &table.values[row * table.columns..(row + 1) * table.columns];
        let read = read_affine_resident_row(table.layout, &table.resident, row, table.columns)
            .map_err(other)?;
        for column in 0..table.columns {
            let got = native[index * table.columns + column];
            let want = expected[column];
            if got.to_bits() != want.to_bits() || read[column].to_bits() != want.to_bits() {
                differing += 1;
            }
        }
    }
    println!(
        "mlx_affine_ops gather table=\"{}\" tokens={} values={} differing_bits={differing}",
        table.label,
        tokens.len(),
        tokens.len() * table.columns
    );
    if differing != 0 {
        return Err(io::Error::other(format!(
            "the gather differs from the reference in {differing} values of {}",
            table.label
        )));
    }
    Ok(())
}

fn check_products(runner: &mut DispatchRunner, weight: &Weight) -> io::Result<()> {
    let plane = upload(runner, &weight.resident)?;
    for (shape, tokens) in [
        (0, 128),
        (0, 256),
        (1, 32),
        (1, 64),
        (2, 16),
        (2, 64),
        (3, 1),
    ] {
        check_product(runner, weight, &plane, shape, tokens)?;
    }
    Ok(())
}

/// The half at `(token, column)` of a tile `tile` writes, as `f32`.
fn tile_value(bytes: &[u8], token: usize, column: usize, columns: usize) -> f32 {
    let (group, within) = (token / 16, token % 16);
    let (chunk, slot) = (column / 16, column % 16);
    let lane = slot / 8 * 16 + within;
    let at = (group * (columns / 16) + chunk) * 512 + lane * 16 + HALF_LANE_ORDER[slot % 8] * 2;
    half_value(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// **The engine's two tiled conversions, then a product over the tile the card wrote**, at the
/// width of `weight`, which is whole 128-column steps (TF-P02-079, MLX serving).
fn check_conversions(runner: &mut DispatchRunner, weight: &Weight) -> io::Result<()> {
    let plane = upload(runner, &weight.resident)?;
    let columns = weight.columns;
    for (shape_index, tokens) in [(2usize, 16usize), (1, 32), (0, 128)] {
        let values = |seed: u64| -> Vec<Vec<f32>> {
            (0..tokens)
                .map(|token| {
                    (0..columns)
                        .map(|column| pseudo_random(seed + token as u64, column))
                        .collect()
                })
                .collect()
        };
        let (gate, up) = (values(0x6861_6c66), values(0x7570_0000));
        let bytes = |rows: &[Vec<f32>]| -> Vec<u8> {
            rows.iter()
                .flatten()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let (gate_buffer, up_buffer) =
            (upload(runner, &bytes(&gate))?, upload(runner, &bytes(&up))?);
        let half = runner.allocate_device((tokens * columns * 2) as u64)?;
        let gated = runner.allocate_device((tokens * columns * 2) as u64)?;
        runner.submit(&[
            Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, tokens),
                arguments: half_arguments(half.va(), gate_buffer.va(), columns),
            },
            Dispatch {
                program: Program::SiluHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, tokens),
                arguments: silu_half_arguments(
                    gated.va(),
                    gate_buffer.va(),
                    up_buffer.va(),
                    columns,
                ),
            },
        ])?;
        let mut written = vec![0u8; tokens * columns * 2];
        half.read(0, &mut written)?;
        let identical = written == tile(&gate, columns);
        let mut gated_bytes = vec![0u8; tokens * columns * 2];
        gated.read(0, &mut gated_bytes)?;
        let mut worst_gated = 0.0f32;
        for (token, (gate, up)) in gate.iter().zip(&up).enumerate() {
            for column in 0..columns {
                let (g, u) = (gate[column], up[column]);
                let want = g / (1.0 + (-g).exp()) * u;
                let got = tile_value(&gated_bytes, token, column, columns);
                worst_gated = worst_gated.max((got - want).abs() / want.abs().max(1.0));
            }
        }
        println!(
            "mlx_affine_ops conversions columns={columns} tokens={tokens} \
             prefill_half_identical={identical} silu_half_worst_relative={worst_gated:.3e}"
        );
        if !identical || !worst_gated.lt(&2.0e-3) {
            return Err(io::Error::other(format!(
                "the conversions at {columns} columns depart from the tile: identical \
                 {identical}, gated {worst_gated}"
            )));
        }
        // the product over the card's own tile
        let shape = SHAPES[shape_index];
        let padded = weight.rows.next_multiple_of(GEMM_AFFINE_ROWS_PER_GROUP);
        let token_groups = tokens.div_ceil(shape.tokens_per_group);
        let output = runner.allocate_device((tokens * padded * 4) as u64)?;
        runner.submit(&[Dispatch {
            program: product(weight.layout.bits(), shape_index)?,
            barrier: true,
            workgroups: (padded / shape.rows_per_group * token_groups) as u32,
            arguments: affine_gemm_arguments(
                output.va(),
                plane.va(),
                half.va(),
                padded,
                columns,
                token_groups,
                weight.layout,
            ),
        }])?;
        let native = read_floats(&output, tokens * padded)?;
        let rounded: Vec<Vec<f32>> = gate
            .iter()
            .map(|row| row.iter().map(|x| half_value(half_bits(*x))).collect())
            .collect();
        let expected = reference_product(weight, &rounded);
        let (mut worst, mut dot, mut native_square, mut expected_square) =
            (0.0f32, 0.0f64, 0.0f64, 0.0f64);
        for token in 0..tokens {
            for row in 0..weight.rows {
                let (got, want) = (
                    native[token * padded + row],
                    expected[token * weight.rows + row],
                );
                worst = worst.max((got - want).abs());
                dot += f64::from(got) * f64::from(want);
                native_square += f64::from(got) * f64::from(got);
                expected_square += f64::from(want) * f64::from(want);
            }
        }
        let cosine = dot / (native_square.sqrt() * expected_square.sqrt());
        println!(
            "mlx_affine_ops conversion_product product={} columns={columns} tokens={tokens} \
             weight=\"{}\" max_error={worst:.3e} cosine={cosine:.9}",
            product(weight.layout.bits(), shape_index)?.name(),
            weight.label
        );
        if !worst.lt(&TOLERANCE) || !cosine.is_finite() || cosine < COSINE {
            return Err(io::Error::other(format!(
                "the product over the card's tile at {columns} columns departs: {worst} / {cosine}"
            )));
        }
    }
    Ok(())
}

/// **The wall time of one product**, the median of five plans of `dispatches` serial dispatches
/// that cycle `planes`; the planes are copies, so the cache holds none of them.
fn time_plan(
    runner: &mut DispatchRunner,
    dispatches: impl Fn(usize) -> Dispatch,
    count: usize,
) -> io::Result<Duration> {
    let plan: Vec<Dispatch> = (0..count).map(&dispatches).collect();
    runner.submit(&plan)?;
    let mut times = Vec::new();
    for _ in 0..5 {
        times.push(runner.submit(&plan)?);
    }
    times.sort();
    Ok(times[2] / count as u32)
}

/// **Each product's weight bandwidth at one token and at 128** on a 16 384 × 4 096 plane, beside
/// the `Q8_0` and `Q4_K` products on the same shape (diagnostic).
fn bandwidth(runner: &mut DispatchRunner) -> io::Result<()> {
    const ROWS: usize = 16_384;
    const COLUMNS: usize = 4_096;
    const COPIES: usize = 4;
    const COUNT: usize = 32;
    let tokens: Vec<Vec<f32>> = (0..128)
        .map(|token| {
            (0..COLUMNS)
                .map(|column| pseudo_random(0x7e57 + token as u64, column))
                .collect()
        })
        .collect();
    let wide = upload(runner, &tile(&tokens, COLUMNS))?;
    let single = upload(runner, &flat(&tokens[0]))?;
    let output = runner.allocate_device((128 * ROWS * 4) as u64)?;
    let report = |label: &str, tokens: usize, bytes: usize, time: Duration| {
        let seconds = time.as_secs_f64();
        println!(
            "mlx_affine_ops bandwidth product={label} rows={ROWS} columns={COLUMNS} \
             tokens={tokens} weight_bytes={bytes} wall_us={:.1} weight_gbs={:.1} tops={:.2}",
            seconds * 1.0e6,
            bytes as f64 / seconds / 1.0e9,
            2.0 * (ROWS * COLUMNS * tokens) as f64 / seconds / 1.0e12
        );
    };
    for bits in [2u32, 3, 4, 5, 6, 8] {
        let layout = AffineResident::new(bits, 64).map_err(other)?;
        let bytes = layout.tensor_bytes(ROWS, COLUMNS).map_err(other)?;
        let planes: Vec<MemoryBuffer> = (0..COPIES)
            .map(|copy| {
                let content: Vec<u8> = (0..bytes)
                    .map(|at| (pseudo_random(copy as u64 + 99, at).to_bits() >> 7) as u8)
                    .collect();
                upload(runner, &content)
            })
            .collect::<io::Result<_>>()?;
        for (shape_index, tokens, activation) in [(3usize, 1usize, &single), (0, 128, &wide)] {
            let shape = SHAPES[shape_index];
            let program = product(bits, shape_index)?;
            let time = time_plan(
                runner,
                |index| Dispatch {
                    program,
                    barrier: true,
                    workgroups: (ROWS / shape.rows_per_group
                        * tokens.div_ceil(shape.tokens_per_group))
                        as u32,
                    arguments: affine_gemm_arguments(
                        output.va(),
                        planes[index % COPIES].va(),
                        activation.va(),
                        ROWS,
                        COLUMNS,
                        tokens.div_ceil(shape.tokens_per_group),
                        layout,
                    ),
                },
                COUNT,
            )?;
            report(&program.name(), tokens, bytes, time);
        }
    }
    // The two K-quant products the engine already runs, on the same shape: their resident steps
    // are 272 bytes (`Q8_0`) and 144 (`Q4_K`) a 256-column step, interleaved the same way.
    for (label, step, programs) in [
        (
            "Q8_0",
            272usize,
            [
                (Program::Q8GemmF16T1, 1usize, 32usize, 16usize),
                (Program::Q8GemmF16, 128, 128, 128),
            ],
        ),
        (
            "Q4_K",
            144,
            [
                (Program::Q4GemmF16T1, 1, 32, 16),
                (Program::Q4GemmF16, 128, 256, 64),
            ],
        ),
    ] {
        let bytes = ROWS * COLUMNS / 256 * step;
        let planes: Vec<MemoryBuffer> = (0..COPIES)
            .map(|copy| {
                let mut content: Vec<u8> = (0..bytes)
                    .map(|at| (pseudo_random(copy as u64 + 7, at).to_bits() >> 7) as u8)
                    .collect();
                // finite half scales, so nothing slows on a special value
                for chunk in content.as_chunks_mut::<2>().0 {
                    chunk[1] &= 0x3b;
                }
                upload(runner, &content)
            })
            .collect::<io::Result<_>>()?;
        for (program, tokens, rows_per_group, tokens_per_group) in programs {
            let activation = if tokens == 1 { &single } else { &wide };
            let token_groups = tokens.div_ceil(tokens_per_group);
            let time = time_plan(
                runner,
                |index| Dispatch {
                    program,
                    barrier: true,
                    workgroups: (ROWS / rows_per_group * token_groups) as u32,
                    arguments: gemm_arguments(
                        output.va(),
                        planes[index % COPIES].va(),
                        activation.va(),
                        ROWS,
                        COLUMNS,
                        token_groups,
                        0,
                        false,
                        5,
                    ),
                },
                COUNT,
            )?;
            report(
                &format!("{} ({label})", program.name()),
                tokens,
                bytes,
                time,
            );
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    // The widths that are whole 128-column steps and not whole 256-element blocks: whisper tiny's
    // 384 and Qwen2.5-Coder's 896.
    for (file, base, bits, group) in [
        (
            "mlx-community__whisper-tiny-asr-5bit/model.safetensors",
            "decoder.blocks.0.mlp1",
            5u32,
            64usize,
        ),
        (
            "mlx-community__Qwen2.5-Coder-0.5B-4bit-gs32/model.safetensors",
            "model.layers.0.self_attn.q_proj",
            4,
            32,
        ),
    ] {
        let weight = mlx_weight(file, base, bits, group, None)?;
        check_conversions(&mut runner, &weight)?;
    }
    if std::env::args().any(|argument| argument == "--widths") {
        return Ok(());
    }
    let jina = "jinaai__jina-embeddings-v5-text-small-retrieval-mlx";
    let weights = [
        // jina v5 retrieval at 4 and 8 bits, F32 scales: attention and feed-forward
        (
            format!("{jina}/model-4bit.safetensors"),
            "model.layers.0.self_attn.q_proj",
            4,
            64,
        ),
        (
            format!("{jina}/model-4bit.safetensors"),
            "model.layers.0.mlp.down_proj",
            4,
            64,
        ),
        (
            format!("{jina}/model-8bit.safetensors"),
            "model.layers.0.self_attn.o_proj",
            8,
            64,
        ),
        (
            format!("{jina}/model-8bit.safetensors"),
            "model.layers.0.mlp.gate_proj",
            8,
            64,
        ),
        // Whisper large-v3-turbo at 4 bits, F16 scales: an attention matrix and the 5120-wide FFN
        (
            "mlx-community__whisper-large-v3-turbo-4bit/model.safetensors".to_owned(),
            "encoder.blocks.0.attn.query",
            4,
            64,
        ),
        (
            "mlx-community__whisper-large-v3-turbo-4bit/model.safetensors".to_owned(),
            "decoder.blocks.0.mlp2",
            4,
            64,
        ),
        // Qwen3-0.6B at 3 and 6 bits and the community 2-bit file, BF16 scales
        (
            "mlx-community__Qwen3-0.6B-3bit/model.safetensors".to_owned(),
            "model.layers.0.mlp.down_proj",
            3,
            64,
        ),
        (
            "mlx-community__Qwen3-0.6B-6bit/model.safetensors".to_owned(),
            "model.layers.0.self_attn.q_proj",
            6,
            64,
        ),
        (
            "cosmicgob__Qwen3-0.6B-mlx-2Bit/model.safetensors".to_owned(),
            "model.layers.0.mlp.gate_proj",
            2,
            64,
        ),
        // Qwen2.5-Coder at 4 bits, group 32, 896 columns: seven steps, not a multiple of 256
        (
            "mlx-community__Qwen2.5-Coder-0.5B-4bit-gs32/model.safetensors".to_owned(),
            "model.layers.0.self_attn.q_proj",
            4,
            32,
        ),
        // Whisper tiny at 5 bits, F16 scales, 384 columns
        (
            "mlx-community__whisper-tiny-asr-5bit/model.safetensors".to_owned(),
            "decoder.blocks.0.mlp1",
            5,
            64,
        ),
    ];
    for (file, base, bits, group) in &weights {
        let weight = mlx_weight(file, base, *bits, *group, None)?;
        check_products(&mut runner, &weight)?;
    }
    // MLX's own quantizations of every setting, group 128 included: 64 rows, so every one of them
    // is a padded row group as well.
    for dtype in ["f16", "bf16", "f32"] {
        for bits in [2u32, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let weight = mlx_weight(
                    "synthetic/model.safetensors",
                    &format!("t.{dtype}.b{bits}.g{group}"),
                    bits,
                    group,
                    None,
                )?;
                check_products(&mut runner, &weight)?;
            }
        }
    }
    // The GGUF route: Q4_1 and Q5_1 as groups of 32.
    for (bits, seed) in [(4u32, 41u64), (5, 51)] {
        let weight = block_affine_weight(bits, 1536, 1024, seed)?;
        check_products(&mut runner, &weight)?;
    }

    // The gather over whole embedding tables, every width the files have, and the synthetic
    // settings and the GGUF route for the rest.
    for (file, base, bits, group) in [
        (
            format!("{jina}/model-4bit.safetensors"),
            "model.embed_tokens",
            4u32,
            64usize,
        ),
        (
            format!("{jina}/model-8bit.safetensors"),
            "model.embed_tokens",
            8,
            64,
        ),
        (
            "mlx-community__Qwen3-0.6B-3bit/model.safetensors".to_owned(),
            "model.embed_tokens",
            3,
            64,
        ),
        (
            "mlx-community__Qwen3-0.6B-6bit/model.safetensors".to_owned(),
            "model.embed_tokens",
            6,
            64,
        ),
        (
            "cosmicgob__Qwen3-0.6B-mlx-2Bit/model.safetensors".to_owned(),
            "model.embed_tokens",
            2,
            64,
        ),
        (
            "mlx-community__whisper-large-v3-turbo-4bit/model.safetensors".to_owned(),
            "decoder.token_embedding",
            4,
            64,
        ),
        (
            "mlx-community__whisper-tiny-asr-5bit/model.safetensors".to_owned(),
            "decoder.token_embedding",
            5,
            64,
        ),
        (
            "mlx-community__Qwen2.5-Coder-0.5B-4bit-gs32/model.safetensors".to_owned(),
            "model.embed_tokens",
            4,
            32,
        ),
    ] {
        let table = mlx_weight(&file, base, bits, group, None)?;
        let last = (table.rows - 1) as u32;
        let tokens = [
            0u32,
            1,
            31,
            32,
            33,
            1000,
            12_345 % last,
            last / 2,
            last - 1,
            last,
        ];
        check_gather(&mut runner, &table, &tokens)?;
    }
    for dtype in ["f16", "bf16", "f32"] {
        for bits in [2u32, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let table = mlx_weight(
                    "synthetic/model.safetensors",
                    &format!("t.{dtype}.b{bits}.g{group}"),
                    bits,
                    group,
                    None,
                )?;
                check_gather(&mut runner, &table, &[0, 7, 31, 32, 63])?;
            }
        }
    }
    for (bits, seed) in [(4u32, 43u64), (5, 53)] {
        let table = block_affine_weight(bits, 300, 896, seed)?;
        check_gather(&mut runner, &table, &[0, 1, 31, 32, 255, 299])?;
    }

    bandwidth(&mut runner)?;
    println!("mlx_affine_ops verdict=pass");
    Ok(())
}
