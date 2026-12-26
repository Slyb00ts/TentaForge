// =============================================================================
// File: mxfp4-ops.rs
// Description: Checks the gfx1201 MXFP4 products, the MXFP4 activation quantization, the BF16 head product and the BF16 gather on real tensors of the converted Quark W4A4 file, through the production dispatch path, against tenta_reference::mxfp4, and measures each product's weight bandwidth in isolation.
// Example: cargo run --release -p tenta-backend-amd --features amd --example mxfp4-ops
// =============================================================================

//! **A differential and a bandwidth probe, and it says so: nothing it prints is a gate number.**
//!
//! Every product is dispatched through `kernels::product::matrix_product` over a plane re-laid by
//! `tenta_execution_artifact`'s transcoder, exactly as a load writes it. The CPU side is
//! `tenta_reference::mxfp4`, which shares no code with the kernels (ADR-0002):
//!
//! - **the activation quantization is held bit for bit**: the program's half-precision output
//!   against Quark's quantize-dequantize of the same half-precision input, rounded to half;
//! - **a product is held to the exact sum**: an MXFP4 weight is `E2M1 · 2^(e − 127)`, exact in the
//!   matrix operand, and the activations are already on their MXFP4 grid, so every product of the
//!   matrix instruction is exact and the card may differ from the `f64` sum only by its
//!   single-precision accumulation — a few units of `2^-24` of the sum of absolute terms;
//! - **a row is the same whatever the pass**: token zero's answer of the one-token, sixteen-,
//!   thirty-two-, sixty-four- and 128-token products are compared bit for bit, the row-exactness a
//!   speculative verify pass depends on;
//! - the BF16 head product the same way, and the BF16 gather bit for bit;
//! - **a product whose sum is cut answers what a tensor-parallel group of 2, 4 or 8 answers**
//!   (TF-P02-095 S9, ADR-0049 S24-3): the whole plane with its sum cut into the canonical depth's
//!   eight leaves (`product::canonical_word`) against the contraction shares the groups' cards hold
//!   (`split::contraction_share`), each cut into the leaves it holds and the cards' partials added
//!   by the rank tree, bit for bit, at every width, and the uncut product shown to differ; the
//!   shares and leaves of `ffn_down` (68 steps) and of a 5120-column plane (20) are not whole rounds
//!   of the pipelined forms, so the same check holds their tails. `--depth-price` prices depths
//!   zero, one and three of the same products on the same binary;
//! - **the streamed products of 64 tokens (and of 32 under `TF_MXFP4_STREAMED=32`)** (TF-P02-131)
//!   on 2,048 real rows and on random planes: every sixteen tokens of the pass the sixteen-token product's bits over those tokens
//!   alone, two tokens the single-token product's, the exact sum, the residual and the mirror, the
//!   gated forms against their two products and `SiluHalfMx`, and the cut sums against 2, 4 and 8
//!   cards; `--streamed` runs the random plane's check alone. `--shards --pair` prices a pair card's
//!   planes (`TF_SHARD_TOKENS`, `TF_SHARD_PLANES=name:rows:halve,..`, `TF_SHARD_REPEATS`,
//!   `TF_SHARD_MIRRORED=1` for the exchanged products' choice).

use std::io;
use std::time::Duration;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value, reference_half_activation_tile};
use tenta_backend_amd::kernels::product::{
    CutLevels, Product, canonical_word, cut, matrix_product, w4a8_product, w4a8_references,
};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, embed_arguments, half_arguments, silu_half_arguments, sliced_workgroups,
};
use tenta_backend_amd::kernels::resident::{Kind, Plane, kernel_block_bytes};
use tenta_backend_amd::kernels::split::{contraction_share, rank_steps};
use tenta_core_types::encoding_code::{BF16_RESIDENT, MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};
use tenta_reference::gguf::{ReferenceGguf, ReferenceQuantization};
use tenta_reference::mxfp4::quark_mxfp4_qdq;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}
/// Rows each product is compared on: eight 128-row workgroups of the tiled forms.
const ROWS: usize = 1_024;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// The record a load gives an interleaved plane of `rows` real rows, padded to 128.
fn record(source_encoding: u32, columns: usize, rows: usize) -> ResidentMetadataSource {
    let (destination, block, source_row) = if source_encoding == MXFP4_SOURCE {
        (MXFP4_RESIDENT, 136, columns / 32 * 17)
    } else {
        (BF16_RESIDENT, 512, columns * 2)
    };
    let stored = rows.next_multiple_of(128);
    ResidentMetadataSource {
        name: "differential.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: (rows * source_row) as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: (stored * columns / 256 * block) as u64,
        destination_rows: stored as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: destination,
        destination_group_shift: 5,
        destination_row_padding: (stored - rows) as u32,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    }
}

/// The single-token activation the flat product reads, thirty-two bytes a sixteen-element step.
fn flat_activation(values: &[f32]) -> Vec<u8> {
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    let mut bytes = vec![0u8; values.len() * 2];
    for (column, value) in values.iter().enumerate() {
        let step = column / 16;
        let within = column % 16;
        let offset = step * 32 + (within / 8) * 16 + ORDER[within % 8] * 2;
        bytes[offset..offset + 2].copy_from_slice(&half_bits(*value).to_le_bytes());
    }
    bytes
}

/// A token's activation as the W4A4 profile hands it to a product: half precision, then quantized
/// MXFP4 per 32 by Quark's rule — exact in half precision for these magnitudes.
fn quantized_token(seed: u64, columns: usize) -> Vec<f32> {
    let mut values: Vec<f32> = (0..columns)
        .map(|index| half_value(half_bits(pseudo_random(seed, index))))
        .collect();
    for block in values.chunks_mut(32) {
        quark_mxfp4_qdq(block);
    }
    for value in &mut values {
        *value = half_value(half_bits(*value));
    }
    values
}

struct Loaded {
    plane: Plane,
    resident: tenta_backend_amd::memory::MemoryBuffer,
    /// The exact weights, row-major, for the rows compared.
    exact: Vec<f32>,
    columns: usize,
    /// The resident plane's bytes, which a tensor-parallel split cuts.
    host: Vec<u8>,
}

fn load(
    runner: &DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    rows_wanted: usize,
    decode: bool,
) -> io::Result<Loaded> {
    let tensor = model.tensor(name).map_err(io::Error::other)?;
    let columns = tensor.columns().map_err(io::Error::other)?;
    let rows = tensor.rows().map_err(io::Error::other)?.min(rows_wanted);
    let source = model.read_rows(tensor, 0, rows).map_err(io::Error::other)?;
    let (kind, encoding) = match tensor.quantization {
        ReferenceQuantization::Mxfp4 => (Kind::Mxfp4, MXFP4_SOURCE),
        ReferenceQuantization::Bf16 => (Kind::Bf16, 1),
        other => return Err(io::Error::other(format!("{name} is {other:?}"))),
    };
    let layout = record(encoding, columns, rows);
    let mut resident = vec![0u8; layout.destination_length as usize];
    write_resident_tensor(&layout, &source, &mut resident).map_err(io::Error::other)?;
    let mut buffer = runner.allocate_device(resident.len() as u64)?;
    buffer.write(0, &resident)?;
    let row_bytes = source.len() / rows;
    let mut exact = vec![0f32; if decode { rows * columns } else { 0 }];
    for row in (0..rows).filter(|_| decode) {
        tensor
            .quantization
            .decode_row(
                &source[row * row_bytes..(row + 1) * row_bytes],
                &mut exact[row * columns..(row + 1) * columns],
            )
            .map_err(io::Error::other)?;
    }
    let stored = rows.next_multiple_of(128);
    Ok(Loaded {
        plane: Plane {
            offset: 0,
            scales: 0,
            rows: stored,
            groups: rows.div_ceil(32),
            columns,
            kind,
            bytes: resident.len(),
            block_bytes: kernel_block_bytes(kind),
            group_shift: 5,
            tensor_scale: 1.0,
        },
        resident: buffer,
        exact,
        columns,
        host: resident,
    })
}

/// One product over `tokens`, answering `[token][row]` for the plane's real rows.
fn product(
    runner: &mut DispatchRunner,
    loaded: &Loaded,
    tokens: &[Vec<f32>],
) -> io::Result<(Program, Vec<f32>, Duration)> {
    product_of(
        runner,
        loaded.plane,
        loaded.resident.va(),
        tokens,
        0,
        CutLevels::default(),
    )
}

/// The same over any plane at `weights`, with its rows' sums cut into the pieces `word` names
/// (zero: not cut; `product::cut_word`), levels one and two kept in `levels`.
fn product_of(
    runner: &mut DispatchRunner,
    plane: Plane,
    weights: u64,
    tokens: &[Vec<f32>],
    word: u64,
    levels: CutLevels,
) -> io::Result<(Program, Vec<f32>, Duration)> {
    product_as(runner, plane, weights, tokens, word, levels, None)
}

/// [`product_of`] with the program the dispatch runs replaced by `program` when one is named.
fn product_as(
    runner: &mut DispatchRunner,
    plane: Plane,
    weights: u64,
    tokens: &[Vec<f32>],
    word: u64,
    levels: CutLevels,
    program: Option<Program>,
) -> io::Result<(Program, Vec<f32>, Duration)> {
    let encoded = if tokens.len() == 1 {
        flat_activation(&tokens[0])
    } else {
        reference_half_activation_tile(tokens, plane.columns)?
    };
    let mut activation = runner.allocate(encoded.len() as u64)?;
    activation.write(0, &encoded)?;
    let output = runner.allocate((tokens.len().max(16) * plane.rows * 4) as u64)?;
    let mut dispatch = matrix_product(Product {
        plane,
        weights,
        scales: 0,
        output: output.va(),
        activation: activation.va(),
        tokens: tokens.len(),
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })?;
    if let Some(program) = program {
        dispatch.program = program;
    }
    cut(&mut dispatch, &plane, word, levels)?;
    let program = dispatch.program;
    let elapsed = runner.submit(&[dispatch])?;
    Ok((
        program,
        output.read_f32(0, tokens.len() * plane.rows)?,
        elapsed,
    ))
}

/// **The 48-token product against the wide one** (TF-P02-101): a 64-token pass whose real rows fit
/// 48 runs `Mxfp4GemmF16T48` in place of the wide product; every row of its 48 tokens must be the
/// wide product's bit for bit, uncut and cut at the canonical depth.
fn check_t48(runner: &mut DispatchRunner, model: &ReferenceGguf, name: &str) -> io::Result<bool> {
    let loaded = load(runner, model, name, ROWS, true)?;
    let real = loaded.exact.len() / loaded.columns;
    let stride = loaded.plane.rows;
    let tokens: Vec<Vec<f32>> = (0..64)
        .map(|token| quantized_token(0x4848 + token as u64, loaded.columns))
        .collect();
    let (_one, _two, levels) = level_buffers(runner)?;
    let steps = loaded.columns / 256;
    let mut passed = true;
    for depth in [0, 3] {
        let word = if depth == 0 {
            0
        } else {
            canonical_word(steps, &(0..steps), depth)?
        };
        let (wide_program, wide, _) = product_as(
            runner,
            loaded.plane,
            loaded.resident.va(),
            &tokens,
            word,
            levels,
            None,
        )?;
        // `narrow_products` swaps only a dispatch built for the wide program; a plane that takes
        // the shared-unpack tile ([`shared_batch_tile`]) is built for 64 tokens of another
        // geometry and keeps it, so forcing the 48-token program onto it would test nothing real.
        if wide_program != Program::Mxfp4GemmF16 {
            println!(
                "mxfp4-ops t48 {name} depth={depth} wide={wide_program:?} skipped: the plane takes the shared tile and the schedule keeps it"
            );
            continue;
        }
        let (program, narrow, _) = product_as(
            runner,
            loaded.plane,
            loaded.resident.va(),
            &tokens,
            word,
            levels,
            Some(Program::Mxfp4GemmF16T48),
        )?;
        let mut mismatched = 0usize;
        let mut nonzero = 0usize;
        for token in 0..48 {
            for row in 0..real {
                let (a, b) = (wide[token * stride + row], narrow[token * stride + row]);
                mismatched += usize::from(a.to_bits() != b.to_bits());
                nonzero += usize::from(b != 0.0);
            }
        }
        println!(
            "mxfp4-ops t48 {name} depth={depth} wide={wide_program:?} program={program:?} rows={real} tokens=48 mismatched={mismatched} nonzero={nonzero}/{}",
            48 * real
        );
        passed &= mismatched == 0 && nonzero * 2 > 48 * real;
    }
    Ok(passed)
}

/// Rows the streamed products are compared on (TF-P02-131): a plane takes them from 2,048 rows
/// (`product::STREAMED_MIN_ROWS`).
const STREAMED_ROWS: usize = 2_048;

/// **A plane of `rows` rows by `columns` of random MXFP4 codes under random admitted scales**
/// (TF-P02-131), laid out as a load lays the converted file's planes out, with its exact weights.
fn synthetic(
    runner: &DispatchRunner,
    rows: usize,
    columns: usize,
    seed: u64,
) -> io::Result<Loaded> {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // a GGUF MXFP4 block: one E8M0 scale byte, sixteen bytes of codes; the scales the transcoder
    // admits (`tenta_execution_artifact::MXFP4_EXACT_SCALES`), the file's own range
    let row_bytes = columns / 32 * 17;
    let mut source = vec![0u8; rows * row_bytes];
    for block in source.chunks_mut(17) {
        block[0] = 107 + (next() % 22) as u8;
        for byte in &mut block[1..] {
            *byte = next() as u8;
        }
    }
    let layout = record(MXFP4_SOURCE, columns, rows);
    let mut resident = vec![0u8; layout.destination_length as usize];
    write_resident_tensor(&layout, &source, &mut resident).map_err(io::Error::other)?;
    let mut buffer = runner.allocate_device(resident.len() as u64)?;
    buffer.write(0, &resident)?;
    let mut exact = vec![0f32; rows * columns];
    for row in 0..rows {
        ReferenceQuantization::Mxfp4
            .decode_row(
                &source[row * row_bytes..(row + 1) * row_bytes],
                &mut exact[row * columns..(row + 1) * columns],
            )
            .map_err(io::Error::other)?;
    }
    Ok(Loaded {
        plane: Plane {
            offset: 0,
            scales: 0,
            rows: rows.next_multiple_of(128),
            groups: rows.div_ceil(32),
            columns,
            kind: Kind::Mxfp4,
            bytes: resident.len(),
            block_bytes: kernel_block_bytes(Kind::Mxfp4),
            group_shift: 5,
            tensor_scale: 1.0,
        },
        resident: buffer,
        exact,
        columns,
        host: resident,
    })
}

/// **The streamed products of 32 and 64 tokens against the sixteen-token tile, the single token
/// and the exact sum** (TF-P02-131), every row and token bit for bit:
///
/// - each sixteen tokens of the pass answered by the pipelined sixteen-token product over those
///   tokens alone — a row's bits do not depend on the other rows of the pass or its width;
/// - two tokens of the pass answered by the single-token product;
/// - the sum held to the exact `f64` one (the first 256 rows);
/// - an accumulating product equal to the residual plus the plain one, one single-precision
///   addition;
/// - the mirror holding the output's rows for the real tokens only, and nothing past them.
fn check_streamed(runner: &mut DispatchRunner, loaded: &Loaded, name: &str) -> io::Result<bool> {
    use tenta_backend_amd::kernels::qwen::{GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT};
    let (columns, stride) = (loaded.columns, loaded.plane.rows);
    let real = loaded.exact.len() / columns;
    let mut passed = true;
    // the 32-token streamed product answers a pass only under `TF_MXFP4_STREAMED=32`
    let widths: &[usize] = if std::env::var("TF_MXFP4_STREAMED").is_ok_and(|value| value == "32") {
        &[32, 64]
    } else {
        &[64]
    };
    for &width in widths {
        let tokens: Vec<Vec<f32>> = (0..width)
            .map(|token| quantized_token(0x5e7 + token as u64, columns))
            .collect();
        let (program, whole, _) = product(runner, loaded, &tokens)?;
        let expected = if width == 32 {
            Program::Mxfp4GemmF16T32
        } else {
            Program::Mxfp4GemmF16T64
        };
        let mut tile_mismatched = 0usize;
        for first in (0..width).step_by(16) {
            let (tile_program, tile, _) = product(runner, loaded, &tokens[first..first + 16])?;
            assert_eq!(tile_program, Program::Mxfp4GemmF16T16);
            for token in 0..16 {
                for row in 0..real {
                    tile_mismatched += usize::from(
                        tile[token * stride + row].to_bits()
                            != whole[(first + token) * stride + row].to_bits(),
                    );
                }
            }
        }
        let mut single_mismatched = 0usize;
        for token in [0, width - 1] {
            let (single_program, single, _) =
                product(runner, loaded, std::slice::from_ref(&tokens[token]))?;
            assert_eq!(single_program, Program::Mxfp4GemmF16T1);
            for row in 0..real {
                single_mismatched +=
                    usize::from(single[row].to_bits() != whole[token * stride + row].to_bits());
            }
        }
        let mut worst = 0f64;
        for (token, values) in tokens.iter().enumerate() {
            for row in 0..real.min(256) {
                let weights = &loaded.exact[row * columns..(row + 1) * columns];
                let (mut exact, mut norm) = (0f64, 0f64);
                for (weight, value) in weights.iter().zip(values) {
                    exact += f64::from(*weight) * f64::from(*value);
                    norm += (f64::from(*weight) * f64::from(*value)).abs();
                }
                worst = worst
                    .max((f64::from(whole[token * stride + row]) - exact).abs() / norm.max(1e-30));
            }
        }
        // the accumulating product over a residual, and the mirror of the first `mirrored` tokens
        let encoded = reference_half_activation_tile(&tokens, columns)?;
        let mut activation = runner.allocate(encoded.len() as u64)?;
        activation.write(0, &encoded)?;
        let count = width * stride;
        let residual: Vec<f32> = (0..count)
            .map(|index| pseudo_random(0xa11 + width as u64, index))
            .collect();
        let residual_bytes: Vec<u8> = residual
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut output = runner.allocate((count * 4) as u64)?;
        output.write(0, &residual_bytes)?;
        let sentinel = vec![0xffu8; count * 4];
        let mut mirror = runner.allocate((count * 4) as u64)?;
        mirror.write(0, &sentinel)?;
        let mirrored = width - 3;
        let mut dispatch = matrix_product(Product {
            plane: loaded.plane,
            weights: loaded.resident.va(),
            scales: 0,
            output: output.va(),
            activation: activation.va(),
            tokens: width,
            residual: 0,
            accumulate: true,
            narrow_long: false,
        })?;
        for (at, word) in &mut dispatch.arguments {
            if *at == GEMM_MXFP4_SPLIT_ARGUMENT {
                *word |= (mirrored as u64) << 32;
            }
        }
        dispatch
            .arguments
            .push((GEMM_MXFP4_MIRROR_ARGUMENT, mirror.va()));
        runner.submit(&[dispatch])?;
        let added = output.read_f32(0, count)?;
        let copied = mirror.read_f32(0, count)?;
        let (mut residual_mismatched, mut mirror_mismatched) = (0usize, 0usize);
        for token in 0..width {
            for row in 0..real {
                let at = token * stride + row;
                residual_mismatched +=
                    usize::from(added[at].to_bits() != (residual[at] + whole[at]).to_bits());
                let want = if token < mirrored {
                    added[at].to_bits()
                } else {
                    u32::MAX
                };
                mirror_mismatched += usize::from(copied[at].to_bits() != want);
            }
        }
        println!(
            "mxfp4-ops streamed {name} program={program:?} tokens={width} rows={real} columns={columns} tiles_mismatched={tile_mismatched} single_mismatched={single_mismatched} worst_vs_exact={worst:.3e} residual_mismatched={residual_mismatched} mirror_mismatched={mirror_mismatched}"
        );
        if program != expected
            || tile_mismatched + single_mismatched + residual_mismatched + mirror_mismatched > 0
            || worst > 1e-5
        {
            println!("mxfp4-ops FAIL streamed {name} tokens={width}");
            passed = false;
        }
    }
    Ok(passed)
}

/// Level buffers for every cut product here: two of the widest output (512 tokens of 5,120 rows).
fn level_buffers(
    runner: &DispatchRunner,
) -> io::Result<(
    tenta_backend_amd::memory::MemoryBuffer,
    tenta_backend_amd::memory::MemoryBuffer,
    CutLevels,
)> {
    let bytes = (512 * 5_120 * 4) as u64;
    let one = runner.allocate_device(bytes)?;
    let two = runner.allocate_device(bytes)?;
    let levels = CutLevels {
        one: one.va(),
        two: two.va(),
        bytes,
    };
    Ok((one, two, levels))
}

/// **The whole plane with its sum cut at the canonical depth against the shards of 2, 4 and 8
/// cards** (ADR-0049 slice S24-3), bit for bit at every width: each card's contraction share
/// (`split::contraction_share` over `split::rank_steps`) cut into the leaves it holds
/// (`product::canonical_word`), the cards' partials summed by the rank tree; the uncut product
/// shown to differ; the cut product held to the exact sum.
fn check_split(runner: &mut DispatchRunner, model: &ReferenceGguf, name: &str) -> io::Result<bool> {
    let loaded = load(runner, model, name, ROWS, true)?;
    check_split_of(runner, &loaded, name)
}

/// **The same over the first `steps` steps of a tensor** (ADR-0049 S24-3, review L2): eight steps cut
/// into eight pieces of one step each, the shortest pieces the products walk, so a piece ends at every
/// step; against eight one-step shards summed by the explicit tree on the CPU, which holds the
/// programs' carry order itself.
fn check_split_steps(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    steps: usize,
) -> io::Result<bool> {
    let whole = load(runner, model, name, ROWS, true)?;
    let rows = whole.plane.rows;
    let bytes = contraction_share(
        &whole.host,
        rows,
        whole.columns,
        whole.plane.block_bytes,
        0..steps,
    )?;
    let mut resident = runner.allocate_device(bytes.len() as u64)?;
    resident.write(0, &bytes)?;
    let columns = steps * 256;
    let real = whole.exact.len() / whole.columns;
    let exact: Vec<f32> = (0..real)
        .flat_map(|row| whole.exact[row * whole.columns..row * whole.columns + columns].to_vec())
        .collect();
    let loaded = Loaded {
        plane: Plane {
            columns,
            bytes: bytes.len(),
            ..whole.plane
        },
        resident,
        exact,
        columns,
        host: bytes,
    };
    check_split_of(runner, &loaded, &format!("{name}[0..{steps}]"))
}

fn check_split_of(runner: &mut DispatchRunner, loaded: &Loaded, name: &str) -> io::Result<bool> {
    use tenta_tensor_parallel::partition::{CANONICAL_DEPTH, rank_tree_sum};
    let (columns, rows) = (loaded.columns, loaded.plane.rows);
    let steps = columns / 256;
    let real = loaded.exact.len() / columns;
    let (_one, _two, levels) = level_buffers(runner)?;
    let whole_word = canonical_word(steps, &(0..steps), CANONICAL_DEPTH)?;
    // every group's shards: (ranks, [(share, plane, buffer, word)])
    let mut groups = Vec::new();
    for ranks in [2usize, 4, 8] {
        let mut shards = Vec::new();
        for rank in 0..ranks {
            let share = rank_steps(columns, rank, ranks)?;
            let bytes = contraction_share(
                &loaded.host,
                rows,
                columns,
                loaded.plane.block_bytes,
                share.clone(),
            )?;
            let mut buffer = runner.allocate_device(bytes.len() as u64)?;
            buffer.write(0, &bytes)?;
            let plane = Plane {
                columns: share.len() * 256,
                bytes: bytes.len(),
                ..loaded.plane
            };
            let word = canonical_word(steps, &share, CANONICAL_DEPTH)?;
            shards.push((share, plane, buffer, word));
        }
        groups.push((ranks, shards));
    }
    let mut passed = true;
    let mut token_zero: Option<Vec<u32>> = None;
    for width in [1usize, 16, 32, 64, 256, 512] {
        // Half-precision activations off the MXFP4 grid: their products are not all exact in single
        // precision, so the order a row is summed in shows in its bits, and a cut that were not
        // made (or made at another step) would answer other bits than the groups'.
        let tokens: Vec<Vec<f32>> = (0..width)
            .map(|token| {
                (0..columns)
                    .map(|index| {
                        // spread over 2^-10..2^10 so that a row's terms span more than the 24 bits
                        // a single-precision sum keeps
                        let scale = 2f32.powi(((index * 7 + token) % 21) as i32 - 10);
                        half_value(half_bits(
                            pseudo_random(0x5917 + token as u64, index) * scale,
                        ))
                    })
                    .collect()
            })
            .collect();
        let (program, whole, _) = product_of(
            runner,
            loaded.plane,
            loaded.resident.va(),
            &tokens,
            whole_word,
            levels,
        )?;
        let (_, uncut, _) = product_of(
            runner,
            loaded.plane,
            loaded.resident.va(),
            &tokens,
            0,
            levels,
        )?;
        let mut line = format!(
            "mxfp4-ops split {name} depth={CANONICAL_DEPTH} program={program:?} tokens={width} rows={real} columns={columns} word={whole_word:#x}"
        );
        for (ranks, shards) in &groups {
            let mut parts = Vec::new();
            let mut shard_program = None;
            for (share, plane, buffer, word) in shards {
                let slice: Vec<Vec<f32>> = tokens
                    .iter()
                    .map(|token| token[share.start * 256..share.end * 256].to_vec())
                    .collect();
                let (shard, values, _) =
                    product_of(runner, *plane, buffer.va(), &slice, *word, levels)?;
                shard_program.get_or_insert(shard);
                parts.push(values);
            }
            let (mut mismatched, mut uncut_differs) = (0usize, 0usize);
            for token in 0..width {
                for row in 0..real {
                    let at = token * rows + row;
                    let partials: Vec<f32> = parts.iter().map(|part| part[at]).collect();
                    let group = rank_tree_sum(&partials);
                    mismatched += usize::from(group.to_bits() != whole[at].to_bits());
                    uncut_differs += usize::from(group.to_bits() != uncut[at].to_bits());
                }
            }
            line.push_str(&format!(
                " cards{ranks}_mismatched={mismatched}/{} cards{ranks}_program={:?} cards{ranks}_words={:x?} uncut_differs_from_cards{ranks}={uncut_differs}",
                width * real,
                shard_program.unwrap_or(program),
                shards.iter().map(|shard| shard.3).collect::<Vec<_>>(),
            ));
            if mismatched > 0 || uncut_differs == 0 {
                passed = false;
            }
        }
        let mut worst = 0f64;
        for (token, values) in tokens.iter().enumerate() {
            for row in 0..real {
                let at = token * rows + row;
                let weights = &loaded.exact[row * columns..(row + 1) * columns];
                let (mut exact, mut norm) = (0f64, 0f64);
                for (weight, value) in weights.iter().zip(values) {
                    exact += f64::from(*weight) * f64::from(*value);
                    norm += (f64::from(*weight) * f64::from(*value)).abs();
                }
                worst = worst.max((f64::from(whole[at]) - exact).abs() / norm.max(1e-30));
            }
        }
        let zero: Vec<u32> = (0..real).map(|row| whole[row].to_bits()).collect();
        let row_exact = match &token_zero {
            None => {
                token_zero = Some(zero);
                true
            }
            Some(first) => *first == zero,
        };
        println!("{line} worst_vs_exact={worst:.3e} token0_bit_identical_to_one_token={row_exact}");
        // single-precision accumulation of terms that are not exact: a few units of 2^-24 of
        // the sum of their magnitudes
        if worst > 1e-5 || !row_exact {
            passed = false;
        }
        if !passed {
            println!("mxfp4-ops FAIL split {name} tokens={width}");
        }
    }
    Ok(passed)
}

/// **The price of the canonical depth on one card** (ADR-0049 slice S24-3, the design note's
/// micro-benchmark): a whole tensor's product, every row, at depth one (TF-P02-095 S9's one cut)
/// and at depth three (eight pieces), on the same binary, at 1, 16, 32, 64, 256 and 512 tokens —
/// the single-token, sixteen-token, thirty-two-token, wide and 256-token programs. Best of seven
/// submissions of 32 repeats a cell, as the S14 W4A8 screen priced; the plane is resident in the
/// card's caches only as far as 32 repeats of one copy leave it. Diagnostic, not a gate number.
fn price_depths(runner: &mut DispatchRunner, model: &ReferenceGguf, name: &str) -> io::Result<()> {
    let loaded = load(runner, model, name, usize::MAX, false)?;
    let steps = loaded.columns / 256;
    let (_one, _two, mut levels) = level_buffers(runner)?;
    // the widest output here is 512 tokens of every row
    let level_bytes = (512 * loaded.plane.rows * 4) as u64;
    let (_one_wide, _two_wide) = if level_bytes > levels.bytes {
        let one = runner.allocate_device(level_bytes)?;
        let two = runner.allocate_device(level_bytes)?;
        levels = CutLevels {
            one: one.va(),
            two: two.va(),
            bytes: level_bytes,
        };
        (Some(one), Some(two))
    } else {
        (None, None)
    };
    for width in [1usize, 16, 32, 64, 256, 512] {
        let tokens: Vec<Vec<f32>> = (0..width)
            .map(|token| quantized_token(0x7a11 + token as u64, loaded.columns))
            .collect();
        let encoded = if width == 1 {
            flat_activation(&tokens[0])
        } else {
            reference_half_activation_tile(&tokens, loaded.columns)?
        };
        // the card's own memory, as a pass's buffers are: an output in host memory would price
        // a tiled product's level stores over the bus
        let mut activation = runner.allocate_device(encoded.len() as u64)?;
        activation.write(0, &encoded)?;
        let output = runner.allocate_device((width.max(16) * loaded.plane.rows * 4) as u64)?;
        let mut line = format!(
            "mxfp4-ops depth-price {name} rows={} columns={} tokens={width}",
            loaded.plane.rows, loaded.columns
        );
        for depth in [0u32, 1, 3] {
            let mut dispatch = matrix_product(Product {
                plane: loaded.plane,
                weights: loaded.resident.va(),
                scales: 0,
                output: output.va(),
                activation: activation.va(),
                tokens: width,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })?;
            let word = canonical_word(steps, &(0..steps), depth)?;
            cut(&mut dispatch, &loaded.plane, word, levels)?;
            let repeated: Vec<Dispatch> = (0..32).map(|_| dispatch.clone()).collect();
            runner.submit(&repeated)?;
            let mut best = Duration::MAX;
            for _ in 0..7 {
                best = best.min(runner.submit(&repeated)?);
            }
            line.push_str(&format!(
                " program={:?} d{depth}_us={:.2}",
                dispatch.program,
                best.as_secs_f64() / 32.0 * 1e6
            ));
        }
        println!("{line}");
    }
    Ok(())
}

/// Holds one tensor's products to the exact sum and to each other.
fn check_products(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
) -> io::Result<bool> {
    let loaded = load(runner, model, name, ROWS, true)?;
    let real = loaded.exact.len() / loaded.columns;
    let quantize = loaded.plane.kind == Kind::Mxfp4;
    let mut passed = true;
    let mut token_zero: Option<Vec<u32>> = None;
    // The 128-token answer, every bit, which the prompt product's wider passes are held to
    // (TF-P02-095 S11: the shared-unpack product must answer what the wide one answers).
    let mut wide: Option<Vec<u32>> = None;
    // The 64-token answer, every bit (TF-P02-101: the decode batch's 64-token product must answer
    // every one of its rows as the wide product answers the same tokens of a 128-token pass).
    let mut sixty_four: Option<Vec<u32>> = None;
    for width in [1usize, 16, 32, 64, 128, 256, 512] {
        let tokens: Vec<Vec<f32>> = (0..width)
            .map(|token| {
                if quantize {
                    quantized_token(0x5eed + token as u64, loaded.columns)
                } else {
                    (0..loaded.columns)
                        .map(|index| {
                            half_value(half_bits(pseudo_random(0x5eed + token as u64, index)))
                        })
                        .collect()
                }
            })
            .collect();
        let (program, answered, _) = product(runner, &loaded, &tokens)?;
        let stride = loaded.plane.rows;
        let mut worst = 0f64;
        let mut nonzero = 0usize;
        for (token, values) in tokens.iter().enumerate() {
            for row in 0..real {
                let weights = &loaded.exact[row * loaded.columns..(row + 1) * loaded.columns];
                let (mut exact, mut norm) = (0f64, 0f64);
                for (weight, value) in weights.iter().zip(values) {
                    exact += f64::from(*weight) * f64::from(*value);
                    norm += (f64::from(*weight) * f64::from(*value)).abs();
                }
                let got = f64::from(answered[token * stride + row]);
                if !got.is_finite() {
                    println!("mxfp4-ops FAIL {name} {program:?} token {token} row {row}: {got}");
                    return Ok(false);
                }
                nonzero += usize::from(got != 0.0);
                worst = worst.max((got - exact).abs() / norm.max(1e-30));
            }
        }
        let rows_of = |count: usize| -> Vec<u32> {
            (0..count)
                .flat_map(|token| (0..real).map(move |row| (token, row)))
                .map(|(token, row)| answered[token * stride + row].to_bits())
                .collect()
        };
        let wide_exact = match &wide {
            None if width == 128 => {
                wide = Some(rows_of(128));
                true
            }
            None => true,
            Some(first) => *first == rows_of(128),
        };
        let batch_exact = match width {
            64 => {
                sixty_four = Some(rows_of(64));
                true
            }
            128 => sixty_four
                .as_ref()
                .is_none_or(|first| *first == rows_of(64)),
            _ => true,
        };
        let zero: Vec<u32> = (0..real).map(|row| answered[row].to_bits()).collect();
        let row_exact = match &token_zero {
            None => {
                token_zero = Some(zero);
                true
            }
            Some(first) => *first == zero,
        };
        println!(
            "mxfp4-ops product {name} program={program:?} tokens={width} rows={real} columns={} worst_vs_exact={worst:.3e} nonzero={nonzero}/{} token0_bit_identical_to_one_token={row_exact} first128_bit_identical_to_128={wide_exact} first64_bit_identical_to_64={batch_exact}",
            loaded.columns,
            width * real
        );
        if worst > 1e-5 || !row_exact || !wide_exact || !batch_exact || nonzero * 2 < width * real {
            println!("mxfp4-ops FAIL {name} {program:?} tokens={width}");
            passed = false;
        }
    }
    Ok(passed)
}

/// The activation quantization over a row (one token) and a tile (thirty-two tokens).
fn check_quantize(runner: &mut DispatchRunner) -> io::Result<bool> {
    let columns = 5_120usize;
    let mut passed = true;
    for tokens in [1usize, 32] {
        // blocks of every magnitude from 2^-14 to 2^9, an all-zero block and exact ties
        let values: Vec<Vec<f32>> = (0..tokens)
            .map(|token| {
                (0..columns)
                    .map(|index| {
                        let block = index / 32;
                        if block == 7 {
                            return 0.0;
                        }
                        if block == 9 {
                            // ties on the grid of a block whose maximum is 6
                            const TIES: [f32; 8] = [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
                            return TIES[index % 8] * if index % 3 == 0 { -1.0 } else { 1.0 };
                        }
                        let magnitude = 2f32.powi((block as i32 + token as i32) % 24 - 14);
                        half_value(half_bits(
                            pseudo_random(0xabc + token as u64, index) * magnitude,
                        ))
                    })
                    .collect()
            })
            .collect();
        let encoded = if tokens == 1 {
            flat_activation(&values[0])
        } else {
            reference_half_activation_tile(&values, columns)?
        };
        let mut buffer = runner.allocate(encoded.len() as u64)?;
        buffer.write(0, &encoded)?;
        let blocks = tokens * columns / 32;
        runner.submit(&[Dispatch {
            program: Program::MxQuantizeHalf,
            barrier: true,
            workgroups: blocks.div_ceil(256) as u32,
            arguments: vec![
                (0, buffer.va()),
                (8, blocks as u64),
                (12, (columns / 32) as u64),
                (16, u64::from(tokens > 1)),
                (20, (columns / 256) as u64),
            ],
        }])?;
        let mut answered = vec![0u8; encoded.len()];
        buffer.read(0, &mut answered)?;
        let expected_rows: Vec<Vec<f32>> = values
            .iter()
            .map(|row| {
                let mut row = row.clone();
                for block in row.chunks_mut(32) {
                    quark_mxfp4_qdq(block);
                }
                row
            })
            .collect();
        let expected = if tokens == 1 {
            flat_activation(&expected_rows[0])
        } else {
            reference_half_activation_tile(&expected_rows, columns)?
        };
        // a value whose quantized half is ±0 on one side and ±0 on the other agrees
        let mismatched = answered
            .as_chunks::<2>()
            .0
            .iter()
            .zip(expected.as_chunks::<2>().0)
            .filter(|(got, want)| {
                let (got, want) = (u16::from_le_bytes(**got), u16::from_le_bytes(**want));
                got != want && !(got & 0x7fff == 0 && want & 0x7fff == 0)
            })
            .count();
        println!(
            "mxfp4-ops quantize tokens={tokens} columns={columns} layout={} values={} mismatched={mismatched}",
            if tokens == 1 { "row" } else { "tile" },
            tokens * columns
        );
        passed &= mismatched == 0;
    }
    Ok(passed)
}

/// **The folded conversion against the two programs it replaces** (TF-P02-095 S16): the same
/// single-precision rows through `PrefillHalf` then `MxQuantizeHalf`, and through `PrefillHalfMx`,
/// at the widths a prompt pass converts; every byte of the two tiles must be the same.
fn check_prefill_half_mx(runner: &mut DispatchRunner) -> io::Result<bool> {
    let mut passed = true;
    for (tokens, columns) in [
        (32usize, 5_120usize),
        (256, 5_120),
        (256, 6_144),
        (256, 8_704),
    ] {
        let rows: Vec<u8> = (0..tokens * columns)
            .flat_map(|index| {
                let (token, column) = (index / columns, index % columns);
                let block = column / 32;
                let value = if block % 13 == 7 {
                    0.0
                } else {
                    let magnitude = 2f32.powi((block as i32 + token as i32) % 30 - 18);
                    pseudo_random(0x51 + token as u64, column) * magnitude
                };
                value.to_le_bytes()
            })
            .collect();
        let tile_bytes = tokens * columns * 2;
        let mut input = runner.allocate(rows.len() as u64)?;
        input.write(0, &rows)?;
        // the up projection of the gated form: the same values turned around
        let mut up = runner.allocate(rows.len() as u64)?;
        let reversed: Vec<u8> = rows
            .as_chunks::<4>()
            .0
            .iter()
            .rev()
            .flatten()
            .copied()
            .collect();
        up.write(0, &reversed)?;
        let blocks = tokens * columns / 32;
        let quantize = |output: u64| Dispatch {
            program: Program::MxQuantizeHalf,
            barrier: true,
            workgroups: blocks.div_ceil(256) as u32,
            arguments: vec![
                (0, output),
                (8, blocks as u64),
                (12, (columns / 32) as u64),
                (16, 1),
                (20, (columns / 256) as u64),
            ],
        };
        for (name, plain, folded_program) in [
            (
                "prefill_half_mx",
                Program::PrefillHalf,
                Program::PrefillHalfMx,
            ),
            ("silu_half_mx", Program::SiluHalf, Program::SiluHalfMx),
        ] {
            let unfolded = runner.allocate(tile_bytes as u64)?;
            let folded = runner.allocate(tile_bytes as u64)?;
            let convert = |output: u64, program: Program| Dispatch {
                program,
                barrier: true,
                workgroups: sliced_workgroups(columns, tokens),
                arguments: if plain == Program::SiluHalf {
                    silu_half_arguments(output, input.va(), up.va(), columns)
                } else {
                    half_arguments(output, input.va(), columns)
                },
            };
            runner.submit(&[
                convert(unfolded.va(), plain),
                quantize(unfolded.va()),
                convert(folded.va(), folded_program),
            ])?;
            let (mut want, mut got) = (vec![0u8; tile_bytes], vec![0u8; tile_bytes]);
            unfolded.read(0, &mut want)?;
            folded.read(0, &mut got)?;
            let mismatched = want
                .as_chunks::<2>()
                .0
                .iter()
                .zip(got.as_chunks::<2>().0)
                .filter(|(a, b)| a != b)
                .count();
            let nonzero = got
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|half| u16::from_le_bytes(**half) & 0x7fff != 0)
                .count();
            println!(
                "mxfp4-ops {name} tokens={tokens} columns={columns} halves={} nonzero={nonzero} mismatched={mismatched}",
                tokens * columns
            );
            passed &= mismatched == 0 && nonzero * 4 > tokens * columns;
        }
    }
    Ok(passed)
}

/// **A single token's folded gated activation against the two programs it replaces**
/// (TF-P02-104, barrier levers): the same gate and up rows through `SiluHalfFlat` then
/// `MxQuantizeHalf`, and through `SiluHalfFlatMx`, at the widths a feed-forward step quantizes
/// (a pair card's 8,704, a whole card's 17,408, and two that leave a masked tail in the last
/// workgroup); every byte of the two rows must be the same.
fn check_silu_flat_mx(runner: &mut DispatchRunner) -> io::Result<bool> {
    let mut passed = true;
    for (seed, width) in [
        (0x77_u64, 8_704usize),
        (0x78, 17_408),
        (0x79, 4_128),
        (0x7a, 2_080),
        (0x7b, 8_704),
    ] {
        // gate and up rows of every magnitude from 2^-18 to 2^11 with all-zero blocks, exact ties
        // for the quantization's grid and both signs
        let row = |salt: u64| -> Vec<u8> {
            (0..width)
                .flat_map(|index| {
                    let block = index / 32;
                    let value = if block % 11 == 5 {
                        0.0
                    } else {
                        let magnitude = 2f32.powi((block as i32 * 7 + salt as i32) % 30 - 18);
                        pseudo_random(seed + salt, index) * magnitude
                    };
                    value.to_le_bytes()
                })
                .collect()
        };
        let (gate_bytes, up_bytes) = (row(1), row(2));
        let mut gate = runner.allocate(gate_bytes.len() as u64)?;
        gate.write(0, &gate_bytes)?;
        let mut up = runner.allocate(up_bytes.len() as u64)?;
        up.write(0, &up_bytes)?;
        let unfolded = runner.allocate(width as u64 * 2)?;
        let folded = runner.allocate(width as u64 * 2)?;
        let blocks = width / 32;
        let activation = |output: u64, program: Program| Dispatch {
            program,
            barrier: true,
            workgroups: width.div_ceil(2_048) as u32,
            arguments: silu_half_arguments(output, gate.va(), up.va(), width),
        };
        runner.submit(&[
            activation(unfolded.va(), Program::SiluHalfFlat),
            Dispatch {
                program: Program::MxQuantizeHalf,
                barrier: true,
                workgroups: blocks.div_ceil(256) as u32,
                arguments: vec![
                    (0, unfolded.va()),
                    (8, blocks as u64),
                    (12, blocks as u64),
                    (16, 0),
                    (20, (width / 256) as u64),
                ],
            },
            activation(folded.va(), Program::SiluHalfFlatMx),
        ])?;
        let (mut want, mut got) = (vec![0u8; width * 2], vec![0u8; width * 2]);
        unfolded.read(0, &mut want)?;
        folded.read(0, &mut got)?;
        let mismatched = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        let nonzero = got
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|half| u16::from_le_bytes(**half) & 0x7fff != 0)
            .count();
        println!(
            "mxfp4-ops silu_half_flat_mx seed={seed:#x} width={width} halves={width} nonzero={nonzero} mismatched_bytes={mismatched}"
        );
        passed &= mismatched == 0 && nonzero * 4 > width;
    }
    Ok(passed)
}

/// **The gate and up products with the gated activation as their epilogue** (TF-P02-095 S16),
/// against the gate product, the up product and `SiluHalfMx` over the same real planes: every half
/// of the tile the down product reads must be the same; then both priced.
fn check_glu(runner: &mut DispatchRunner, model: &ReferenceGguf, layer: usize) -> io::Result<bool> {
    let gate = load(
        runner,
        model,
        &format!("blk.{layer}.ffn_gate.weight"),
        usize::MAX,
        false,
    )?;
    let up = load(
        runner,
        model,
        &format!("blk.{layer}.ffn_up.weight"),
        usize::MAX,
        false,
    )?;
    let (columns, features) = (gate.columns, gate.plane.rows);
    let mut passed = true;
    // **Sixteen tokens too** (TF-P02-095 S18): the verify pass's gated product against its two
    // sixteen-token products and `SiluHalfMx`, every half of the tile
    for tokens in [16usize, 32, 64, 256, 512] {
        let values: Vec<Vec<f32>> = (0..tokens)
            .map(|token| quantized_token(0x91 + token as u64, columns))
            .collect();
        let encoded = reference_half_activation_tile(&values, columns)?;
        let mut activation = runner.allocate_device(encoded.len() as u64)?;
        activation.write(0, &encoded)?;
        let gate_out = runner.allocate_device((tokens * features * 4) as u64)?;
        let up_out = runner.allocate_device((tokens * features * 4) as u64)?;
        let tile_bytes = tokens * features * 2;
        let want_tile = runner.allocate_device(tile_bytes as u64)?;
        let got_tile = runner.allocate_device(tile_bytes as u64)?;
        let product = |loaded: &Loaded, output: u64| {
            matrix_product(Product {
                plane: loaded.plane,
                weights: loaded.resident.va(),
                scales: 0,
                output,
                activation: activation.va(),
                tokens,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })
        };
        let gate_product = product(&gate, gate_out.va())?;
        let mut up_product = product(&up, up_out.va())?;
        up_product.barrier = false;
        let silu = Dispatch {
            program: Program::SiluHalfMx,
            barrier: true,
            workgroups: sliced_workgroups(features, tokens),
            arguments: silu_half_arguments(want_tile.va(), gate_out.va(), up_out.va(), features),
        };
        let mut glu = gate_product.clone();
        for (at, word) in &mut glu.arguments {
            if *at == 0 {
                *word = got_tile.va();
            }
        }
        // two tiles of sixteen too (TF-P02-101): the gated product places each tile's group; the
        // streamed products of 32 and 64 tokens fold into their own gated forms (TF-P02-131)
        if tokens <= 64 {
            let (gated, tiles) = match gate_product.program {
                Program::Mxfp4GemmF16T16 => (Program::Mxfp4GemmF16T16Glu, tokens / 16),
                Program::Mxfp4GemmF16T64 => (Program::Mxfp4GemmF16T64Glu, 1),
                other => panic!("no gated form of {other:?}"),
            };
            glu.program = gated;
            glu.workgroups = (features
                / tenta_backend_amd::kernels::qwen::GEMM_MXFP4_MICRO_GLU_FEATURES
                * tiles) as u32;
            glu.arguments.push((
                tenta_backend_amd::kernels::qwen::GEMM_MXFP4_T16_GLU_UP_ARGUMENT,
                up.resident.va(),
            ));
        } else {
            glu.program = Program::Mxfp4GemmF16T256Glu;
            glu.arguments.push((0x80, up.resident.va()));
        }
        let three = vec![gate_product, up_product, silu];
        runner.submit(&three)?;
        runner.submit(std::slice::from_ref(&glu))?;
        let (mut want, mut got) = (vec![0u8; tile_bytes], vec![0u8; tile_bytes]);
        want_tile.read(0, &mut want)?;
        got_tile.read(0, &mut got)?;
        let mismatched = want
            .as_chunks::<2>()
            .0
            .iter()
            .zip(got.as_chunks::<2>().0)
            .filter(|(a, b)| a != b)
            .count();
        let nonzero = got
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|half| u16::from_le_bytes(**half) & 0x7fff != 0)
            .count();
        let repeats = 32usize;
        let price = |runner: &mut DispatchRunner, plan: &[Dispatch]| -> io::Result<f64> {
            let repeated: Vec<Dispatch> = (0..repeats).flat_map(|_| plan.iter().cloned()).collect();
            runner.submit(&repeated)?;
            let mut best = Duration::MAX;
            for _ in 0..3 {
                best = best.min(runner.submit(&repeated)?);
            }
            Ok(best.as_secs_f64() / repeats as f64 * 1e6)
        };
        let three_us = price(runner, &three)?;
        let glu_us = price(runner, std::slice::from_ref(&glu))?;
        println!(
            "mxfp4-ops glu blk.{layer} tokens={tokens} features={features} columns={columns} halves={} nonzero={nonzero} mismatched={mismatched} three_us={three_us:.1} glu_us={glu_us:.1}",
            tokens * features
        );
        passed &= mismatched == 0 && nonzero * 4 > tokens * features;
    }
    Ok(passed)
}

fn check_gather(runner: &mut DispatchRunner, model: &ReferenceGguf) -> io::Result<bool> {
    let tensor = model
        .tensor("token_embd.weight")
        .map_err(io::Error::other)?;
    let hidden = tensor.columns().map_err(io::Error::other)?;
    let rows = 96usize;
    let source = model.read_rows(tensor, 0, rows).map_err(io::Error::other)?;
    let layout = record(1, hidden, rows);
    let mut resident = vec![0u8; layout.destination_length as usize];
    write_resident_tensor(&layout, &source, &mut resident).map_err(io::Error::other)?;
    let mut table = runner.allocate(resident.len() as u64)?;
    table.write(0, &resident)?;
    let tokens: [u32; 6] = [0, 5, 31, 32, 63, 95];
    let mut ids = runner.allocate(4 * tokens.len() as u64)?;
    let id_bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
    ids.write(0, &id_bytes)?;
    let output = runner.allocate((tokens.len() * hidden * 4) as u64)?;
    runner.submit(&[Dispatch {
        program: Program::EmbedGatherBf16,
        barrier: true,
        workgroups: tokens.len() as u32,
        arguments: embed_arguments(output.va(), table.va(), ids.va(), hidden, hidden * 2),
    }])?;
    let answered = output.read_f32(0, tokens.len() * hidden)?;
    let mut mismatched = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        let row = &source[*token as usize * hidden * 2..(*token as usize + 1) * hidden * 2];
        for column in 0..hidden {
            let bits = u32::from(u16::from_le_bytes([row[2 * column], row[2 * column + 1]])) << 16;
            mismatched += usize::from(answered[index * hidden + column].to_bits() != bits);
        }
    }
    println!(
        "mxfp4-ops gather-bf16 tokens={tokens:?} hidden={hidden} mismatched_bits={mismatched}"
    );
    Ok(mismatched == 0)
}

/// Every product of a whole tensor, repeated in one submission: the weight bytes it streams over
/// the time it takes, which is what a memory-bound decode step is made of.
fn bandwidth(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    tokens: usize,
) -> io::Result<()> {
    bandwidth_of(runner, model, name, tokens, None)
}

/// [`bandwidth`], or with `program` dispatched over the same grid and arguments in place of the
/// product: the FP8 path's cost probe, whose answers are not compared.
fn bandwidth_of(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    tokens: usize,
    program: Option<Program>,
) -> io::Result<()> {
    let tensor = model.tensor(name).map_err(io::Error::other)?;
    let rows = tensor.rows().map_err(io::Error::other)?;
    let loaded = load(runner, model, name, rows, false)?;
    let columns = loaded.columns;
    let values: Vec<Vec<f32>> = (0..tokens)
        .map(|token| quantized_token(0x77 + token as u64, columns))
        .collect();
    let encoded = if tokens == 1 {
        flat_activation(&values[0])
    } else {
        reference_half_activation_tile(&values, columns)?
    };
    let mut activation = runner.allocate_device(encoded.len() as u64)?;
    activation.write(0, &encoded)?;
    let output = runner.allocate_device((tokens.max(16) * loaded.plane.rows * 4) as u64)?;
    let dispatch = matrix_product(Product {
        plane: loaded.plane,
        weights: loaded.resident.va(),
        scales: 0,
        output: output.va(),
        activation: activation.va(),
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })?;
    let mut dispatch = dispatch;
    if let Some(program) = program {
        // The probe is the wide product's grid with another weight path; a prompt pass that the
        // shared-unpack product answers has another grid (TF-P02-095 S11), so the probe is priced
        // only where the wide product runs.
        if dispatch.program != Program::Mxfp4GemmF16 {
            return Ok(());
        }
        dispatch.program = program;
    }
    let repeats = 32usize;
    // `TF_COLD=1`: every repeat reads its own copy of the plane, 512 MiB of copies or more, so no
    // repeat finds the plane in the card's caches (the infinity cache holds 64 MiB) — what a pass
    // that streams every layer once sees.
    let copies: Vec<tenta_backend_amd::memory::MemoryBuffer> =
        if std::env::var_os("TF_COLD").is_some() {
            let count = (512usize << 20)
                .div_ceil(loaded.host.len())
                .clamp(2, repeats);
            (0..count)
                .map(|_| -> io::Result<_> {
                    let mut buffer = runner.allocate_device(loaded.host.len() as u64)?;
                    buffer.write(0, &loaded.host)?;
                    Ok(buffer)
                })
                .collect::<io::Result<_>>()?
        } else {
            Vec::new()
        };
    let plan: Vec<Dispatch> = (0..repeats)
        .map(|repeat| {
            let mut moved = dispatch.clone();
            if let Some(copy) = copies.get(repeat % copies.len().max(1)) {
                let from = loaded.resident.va();
                for (_, word) in &mut moved.arguments {
                    if *word >= from && *word < from + loaded.host.len() as u64 {
                        *word = *word - from + copy.va();
                    }
                }
            }
            moved
        })
        .collect();
    runner.submit(&plan)?;
    let mut best = Duration::MAX;
    for _ in 0..3 {
        best = best.min(runner.submit(&plan)?);
    }
    let bytes = (loaded.plane.groups * 32 * columns / 256 * loaded.plane.block_bytes) as f64;
    let per = best.as_secs_f64() / repeats as f64;
    println!(
        "mxfp4-ops bandwidth {name} program={:?} tokens={tokens} rows={rows} columns={columns} weight_bytes={bytes:.0} us={:.1} gb_s={:.1} tflops={:.1}",
        dispatch.program,
        per * 1e6,
        bytes / per / 1e9,
        2.0 * (tokens * rows * columns) as f64 / per / 1e12
    );
    Ok(())
}

/// **A tensor-parallel card's share of a plane, priced as [`bandwidth`] prices a whole one**
/// (TF-P02-095 S18): the first `rows` rows of `name`, and with `halve` the first contraction half
/// of them, as a pair's card holds `ffn_down`, `ssm_out` and `attn_output`. Every repeat reads its
/// own copy of the shard (the card's caches never hold it); `TF_SHARD_UNORDERED=1` publishes the
/// repeats without their barriers, which is the cost of the work without its fill and drain.
fn bandwidth_shard(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    rows: usize,
    halve: bool,
    tokens: usize,
) -> io::Result<()> {
    let loaded = load(runner, model, name, rows, false)?;
    let (plane, host) = if halve {
        let bytes = contraction_share(
            &loaded.host,
            loaded.plane.rows,
            loaded.columns,
            loaded.plane.block_bytes,
            rank_steps(loaded.columns, 0, 2)?,
        )?;
        (
            Plane {
                columns: loaded.columns / 2,
                bytes: bytes.len(),
                ..loaded.plane
            },
            bytes,
        )
    } else {
        (loaded.plane, loaded.host.clone())
    };
    let columns = plane.columns;
    let values: Vec<Vec<f32>> = (0..tokens)
        .map(|token| quantized_token(0x77 + token as u64, columns))
        .collect();
    let encoded = if tokens == 1 {
        flat_activation(&values[0])
    } else {
        reference_half_activation_tile(&values, columns)?
    };
    let mut activation = runner.allocate_device(encoded.len() as u64)?;
    activation.write(0, &encoded)?;
    let output = runner.allocate_device((tokens.max(16) * plane.rows * 4) as u64)?;
    // `TF_SHARD_REPEATS=n` (TF-P02-131): products a submission carries, over at most 32 copies
    let repeats: usize = std::env::var("TF_SHARD_REPEATS")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(32);
    // `TF_SHARD_WARM=1`: one copy, so every repeat after the first finds the shard in the
    // card's 64 MiB memory-side cache
    let warm = std::env::var_os("TF_SHARD_WARM").is_some();
    let mut copies = Vec::with_capacity(repeats);
    for _ in 0..if warm { 1 } else { repeats.min(32) } {
        let mut buffer = runner.allocate_device(host.len() as u64)?;
        buffer.write(0, &host)?;
        copies.push(buffer);
    }
    let unordered = std::env::var_os("TF_SHARD_UNORDERED").is_some();
    let mut plan = Vec::with_capacity(repeats);
    // `TF_SHARD_MIRRORED=1` (TF-P02-131): the program an exchanged product takes
    // (`product::mirrored_program`), as the pair's planner asks for its shared planes
    let mirrored = std::env::var_os("TF_SHARD_MIRRORED").is_some();
    for repeat in 0..repeats {
        let copy = &copies[repeat % copies.len()];
        let described = Product {
            plane,
            weights: copy.va(),
            scales: 0,
            output: output.va(),
            activation: activation.va(),
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        };
        let mut dispatch = if mirrored {
            tenta_backend_amd::kernels::product::matrix_product_mirrored(described)
        } else {
            matrix_product(described)?
        };
        dispatch.barrier = repeat == 0 || !unordered;
        plan.push(dispatch);
    }
    runner.submit(&plan)?;
    let mut best = Duration::MAX;
    for _ in 0..3 {
        best = best.min(runner.submit(&plan)?);
    }
    let bytes = host.len() as f64;
    let per = best.as_secs_f64() / repeats as f64;
    println!(
        "mxfp4-ops shard {name} program={:?} tokens={tokens} rows={} columns={columns} workgroups={} unordered={unordered} warm={warm} bytes={bytes:.0} us={:.1} gb_s={:.1}",
        plan[0].program,
        plane.rows,
        plan[0].workgroups,
        per * 1e6,
        bytes / per / 1e9,
    );
    Ok(())
}

/// **The single-token product over several flat rows, against the sixteen-token tile** (`--flat-rows`,
/// TF-P02-104 window a49-step): a pair card's share of `name`, `rows` real rows written row-major in
/// the single token's layout and the single-token form told their count (word 36, the rows less one),
/// against the same rows in the lane-major tile through the sixteen-token form. Every row of the two
/// is held bit for bit (and row zero to the one-row product); then both are priced as a chain of 32
/// barriered products over cold copies of the shard, the cost a decode pass pays for each.
fn flat_rows(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    plane_rows: usize,
    halve: bool,
    rows: usize,
) -> io::Result<bool> {
    let loaded = load(runner, model, name, plane_rows, false)?;
    let (plane, host) = if halve {
        let bytes = contraction_share(
            &loaded.host,
            loaded.plane.rows,
            loaded.columns,
            loaded.plane.block_bytes,
            rank_steps(loaded.columns, 0, 2)?,
        )?;
        (
            Plane {
                columns: loaded.columns / 2,
                bytes: bytes.len(),
                ..loaded.plane
            },
            bytes,
        )
    } else {
        (loaded.plane, loaded.host.clone())
    };
    let columns = plane.columns;
    let values: Vec<Vec<f32>> = (0..rows)
        .map(|token| quantized_token(0x91 + token as u64, columns))
        .collect();
    let flat: Vec<u8> = values.iter().flat_map(|row| flat_activation(row)).collect();
    // the pass's tile: the rows, then the last row again up to sixteen, as a batched step pads
    let padded: Vec<Vec<f32>> = (0..16)
        .map(|row| values[row.min(rows - 1)].clone())
        .collect();
    let tile = reference_half_activation_tile(&padded, columns)?;
    let mut flat_buffer = runner.allocate_device(flat.len() as u64)?;
    flat_buffer.write(0, &flat)?;
    let mut tile_buffer = runner.allocate_device(tile.len() as u64)?;
    tile_buffer.write(0, &tile)?;
    let flat_out = runner.allocate_device((16 * plane.rows * 4) as u64)?;
    let tile_out = runner.allocate_device((16 * plane.rows * 4) as u64)?;
    let one_out = runner.allocate_device((16 * plane.rows * 4) as u64)?;
    // 32 products a chain over at most 4 GiB of cold copies (the head share is 1.27 GB a copy, so
    // its chain rereads three copies, each still past the 64 MiB memory-side cache)
    let repeats = 32;
    let held = (4usize << 30).div_ceil(host.len()).clamp(3, repeats);
    let mut copies = Vec::with_capacity(held);
    for _ in 0..held {
        let mut buffer = runner.allocate_device(host.len() as u64)?;
        buffer.write(0, &host)?;
        copies.push(buffer);
    }
    let dispatch = |weights: u64, output: u64, activation: u64, tokens: usize| {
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
    };
    let flat_dispatch = |weights: u64| -> io::Result<_> {
        let mut dispatch = dispatch(weights, flat_out.va(), flat_buffer.va(), 1)?;
        for (at, value) in &mut dispatch.arguments {
            if *at == 36 {
                *value = (rows - 1) as u64;
            }
        }
        Ok(dispatch)
    };
    runner.submit(&[flat_dispatch(copies[0].va())?])?;
    runner.submit(&[dispatch(
        copies[0].va(),
        tile_out.va(),
        tile_buffer.va(),
        16,
    )?])?;
    runner.submit(&[dispatch(copies[0].va(), one_out.va(), flat_buffer.va(), 1)?])?;
    let a = flat_out.read_f32(0, rows * plane.rows)?;
    let b = tile_out.read_f32(0, rows * plane.rows)?;
    let one = one_out.read_f32(0, plane.rows)?;
    let differing = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
        + a.iter()
            .zip(&one)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    let price = |plan: &mut Vec<_>, runner: &mut DispatchRunner| -> io::Result<f64> {
        runner.submit(plan)?;
        let mut best = Duration::MAX;
        for _ in 0..5 {
            best = best.min(runner.submit(plan)?);
        }
        Ok(best.as_secs_f64() / repeats as f64 * 1e6)
    };
    let mut flats = Vec::with_capacity(repeats);
    let mut tiles = Vec::with_capacity(repeats);
    for repeat in 0..repeats {
        let copy = &copies[repeat % copies.len()];
        flats.push(flat_dispatch(copy.va())?);
        tiles.push(dispatch(copy.va(), tile_out.va(), tile_buffer.va(), 16)?);
    }
    let flat_us = price(&mut flats, runner)?;
    let tile_us = price(&mut tiles, runner)?;
    println!(
        "mxfp4-ops flat-rows {name} rows={rows} plane_rows={} columns={columns} flat_program={:?} flat_us={flat_us:.1} tile_program={:?} tile_us={tile_us:.1} differing={differing}",
        plane.rows, flats[0].program, tiles[0].program,
    );
    Ok(differing == 0)
}

/// **The lossy decode mode's exact rerank** (TF-P02-095 S19, `--rerank`): the first 16,384 rows
/// of the BF16 vocabulary head, the half-precision tile of eight activation rows and a row of
/// random logits each; `F32Top16` over two slices of 4,096, then `Bf16Rerank` over the 32 candidates of every
/// row. Every candidate is held to the `f64` dot product of its BF16 row with the activation row
/// (within `1e-5` of the sum of the absolute terms), the scattered logit to the value beside the
/// candidate bit for bit, and every logit the rerank did not touch to negative infinity (the
/// mask, S20).
fn check_rerank(runner: &mut DispatchRunner, model: &ReferenceGguf) -> io::Result<bool> {
    use tenta_backend_amd::kernels::rerank::{
        Rerank, candidate_bytes, mask_bytes, rerank_plan, slices_of,
    };
    let vocabulary = 16_384;
    let rows = 8;
    let loaded = load(runner, model, "output.weight", vocabulary, true)?;
    let columns = loaded.columns;
    let activation: Vec<f32> = (0..rows * columns)
        .map(|index| pseudo_random(0x51, index) / 4.0)
        .collect();
    let logits: Vec<f32> = (0..rows * vocabulary)
        .map(|index| pseudo_random(0x52, index))
        .collect();
    let to_bytes = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    // the head's own half-precision tile of the rows, and the values it holds
    let activation_rows: Vec<Vec<f32>> = (0..16)
        .map(|row| {
            if row < rows {
                activation[row * columns..(row + 1) * columns].to_vec()
            } else {
                vec![0.0; columns]
            }
        })
        .collect();
    let tile = reference_half_activation_tile(&activation_rows, columns)?;
    let activation: Vec<f32> = activation
        .iter()
        .map(|value| half_value(half_bits(*value)))
        .collect();
    let mut activation_buffer = runner.allocate(tile.len() as u64)?;
    activation_buffer.write(0, &tile)?;
    let mut logits_buffer = runner.allocate((rows * vocabulary * 4) as u64)?;
    logits_buffer.write(0, &to_bytes(&logits))?;
    let slices = slices_of(vocabulary).unwrap_or(1);
    let indices = runner.allocate(candidate_bytes(rows, slices) as u64)?;
    let values = runner.allocate(candidate_bytes(rows, slices) as u64)?;
    // the negative infinities every logit the rerank does not touch is masked to (S20)
    let negative = |count: usize| -> Vec<u8> {
        (0..count / 4)
            .flat_map(|_| f32::NEG_INFINITY.to_le_bytes())
            .collect()
    };
    let mut mask = runner.allocate(mask_bytes(vocabulary) as u64)?;
    mask.write(0, &negative(mask_bytes(vocabulary)))?;
    let rerank = Rerank {
        logits: logits_buffer.va(),
        logits_stride: vocabulary * 4,
        vocabulary,
        rows,
        activation: activation_buffer.va(),
        weights: loaded.resident.va(),
        steps: columns / 256,
        indices: indices.va(),
        values: values.va(),
        mask: mask.va(),
    };
    let plan = rerank_plan(&rerank).ok_or_else(|| io::Error::other("no rerank plan"))?;
    let slices = plan[0].workgroups as usize;
    runner.submit(&plan)?;
    let per_row = slices * 16;
    let mut chosen = vec![0u8; candidate_bytes(rows, slices)];
    indices.read(0, &mut chosen)?;
    let exact = values.read_f32(0, rows * per_row)?;
    let after = logits_buffer.read_f32(0, rows * vocabulary)?;
    let slice = vocabulary / slices;
    let (mut worst, mut scattered_wrong, mut touched) =
        (0f64, 0usize, vec![false; rows * vocabulary]);
    for row in 0..rows {
        for candidate in 0..per_row {
            let at = row * per_row + candidate;
            let local =
                u32::from_le_bytes(chosen[4 * at..4 * at + 4].try_into().expect("four bytes"));
            let index = (candidate / 16) * slice + local as usize;
            let (mut sum, mut magnitude) = (0f64, 0f64);
            for column in 0..columns {
                let term = f64::from(loaded.exact[index * columns + column])
                    * f64::from(activation[row * columns + column]);
                sum += term;
                magnitude += term.abs();
            }
            worst = worst.max((f64::from(exact[at]) - sum).abs() / magnitude.max(1e-30));
            if after[row * vocabulary + index].to_bits() != exact[at].to_bits() {
                scattered_wrong += 1;
            }
            touched[row * vocabulary + index] = true;
        }
    }
    let untouched_wrong = (0..rows * vocabulary)
        .filter(|at| !touched[*at] && after[*at] != f32::NEG_INFINITY)
        .count();
    // the candidates are the slices' largest of the logits written before
    let mut order_wrong = 0;
    for row in 0..rows {
        for part in 0..slices {
            let mut want: Vec<(f32, usize)> = (0..slice)
                .map(|local| (logits[row * vocabulary + part * slice + local], local))
                .collect();
            want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (rank, (_, wanted)) in want.iter().take(16).enumerate() {
                let at = row * per_row + part * 16 + rank;
                let local =
                    u32::from_le_bytes(chosen[4 * at..4 * at + 4].try_into().expect("four bytes"));
                if local as usize != *wanted {
                    order_wrong += 1;
                }
            }
        }
    }
    let passed = worst <= 1e-5 && scattered_wrong == 0 && untouched_wrong == 0 && order_wrong == 0;
    // the price at a pair card's half of the head: 124,160 rows, eight rows of logits
    let half = 124_160;
    let timed = load(runner, model, "output.weight", half, false)?;
    let mut wide_logits = runner.allocate_device((rows * half * 4) as u64)?;
    wide_logits.write(
        0,
        &to_bytes(
            &(0..rows * half)
                .map(|index| pseudo_random(0x53, index))
                .collect::<Vec<f32>>(),
        ),
    )?;
    let wide_slices = slices_of(half).unwrap_or(1);
    let wide_indices = runner.allocate_device(candidate_bytes(rows, wide_slices) as u64)?;
    let wide_values = runner.allocate_device(candidate_bytes(rows, wide_slices) as u64)?;
    let mut wide_mask = runner.allocate_device(mask_bytes(half) as u64)?;
    wide_mask.write(0, &negative(mask_bytes(half)))?;
    let mut wide_activation = runner.allocate_device(tile.len() as u64)?;
    wide_activation.write(0, &tile)?;
    let wide = rerank_plan(&Rerank {
        activation: wide_activation.va(),
        logits: wide_logits.va(),
        logits_stride: half * 4,
        vocabulary: half,
        weights: timed.resident.va(),
        indices: wide_indices.va(),
        values: wide_values.va(),
        mask: wide_mask.va(),
        ..rerank
    })
    .ok_or_else(|| io::Error::other("no rerank plan"))?;
    let repeated = |part: &[Dispatch]| -> Vec<Dispatch> {
        (0..8).flat_map(|_| part.iter().cloned()).collect()
    };
    let whole = repeated(&wide);
    let tops = repeated(&wide[..rows]);
    let lone = repeated(&wide[rows..]);
    runner.submit(&whole)?;
    let (mut best, mut top_only, mut rerank_only) = (Duration::MAX, Duration::MAX, Duration::MAX);
    for _ in 0..3 {
        best = best.min(runner.submit(&whole)? / 8);
        top_only = top_only.min(runner.submit(&tops)? / 8);
        rerank_only = rerank_only.min(runner.submit(&lone)? / 8);
    }
    println!(
        "mxfp4-ops rerank-price rerank_alone_us={:.1}",
        rerank_only.as_secs_f64() * 1e6
    );
    println!(
        "mxfp4-ops rerank-price rows={rows} vocabulary={half} slices={wide_slices} plan_us={:.1} top16_us={:.1}",
        best.as_secs_f64() * 1e6,
        top_only.as_secs_f64() * 1e6
    );
    println!(
        "mxfp4-ops rerank rows={rows} vocabulary={vocabulary} slices={slices} candidates={} worst_relative={worst:.3e} scattered_wrong={scattered_wrong} untouched_wrong={untouched_wrong} order_wrong={order_wrong} {}",
        rows * per_row,
        if passed { "ok" } else { "MISMATCH" }
    );
    Ok(passed)
}

/// **The lossy decode mode's compressed exchange** (TF-P02-095 S19, `--exchange`): the
/// sixteen-token product over a pair card's `ffn_down` half (5,120 rows of 8,704) writes its tile
/// as E4M3 codes under one scale a token's sixteen features, into its output and, for the first
/// eight tokens, its mirror. Every code is held to the CPU's E4M3 rounding of the `f32` product's
/// value over the scale the card chose (within one code), every scale to `max |x| / 448` of its
/// sixteen, the mirror to the output byte for byte over the mirrored tokens; then the elementwise
/// pass's compressed sum (`c + (a + b)`, operation 8) of the output with itself over the eight
/// tokens is held bit for bit to the CPU's decoding.
fn check_exchange(runner: &mut DispatchRunner, model: &ReferenceGguf) -> io::Result<bool> {
    use tenta_backend_amd::kernels::qwen::{
        ELEMENTWISE_EXCHANGE_ARGUMENT, ElementwiseOp, GEMM_MXFP4_EXCHANGE_ARGUMENT,
        GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT, elementwise_flat,
    };
    use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
    let tokens = 16;
    let real = 8;
    let loaded = load(runner, model, "blk.0.ffn_down.weight", 5_120, false)?;
    let bytes = contraction_share(
        &loaded.host,
        loaded.plane.rows,
        loaded.columns,
        loaded.plane.block_bytes,
        rank_steps(loaded.columns, 0, 2)?,
    )?;
    let plane = Plane {
        columns: loaded.columns / 2,
        bytes: bytes.len(),
        ..loaded.plane
    };
    let mut weights = runner.allocate_device(bytes.len() as u64)?;
    weights.write(0, &bytes)?;
    let columns = plane.columns;
    let rows = plane.rows;
    let values: Vec<Vec<f32>> = (0..tokens)
        .map(|token| quantized_token(0x91 + token as u64, columns))
        .collect();
    let encoded = reference_half_activation_tile(&values, columns)?;
    let mut activation = runner.allocate_device(encoded.len() as u64)?;
    activation.write(0, &encoded)?;
    let plain = runner.allocate((tokens * rows * 4) as u64)?;
    let output = runner.allocate((tokens * rows * 4) as u64)?;
    let mirror = runner.allocate((tokens * rows * 4) as u64)?;
    let product = |out: u64| {
        matrix_product(Product {
            plane,
            weights: weights.va(),
            scales: 0,
            output: out,
            activation: activation.va(),
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
    };
    runner.submit(&[product(plain.va())?])?;
    let want = plain.read_f32(0, tokens * rows)?;
    let offset = (16 * rows) as u64;
    let mut compressed = product(output.va())?;
    compressed
        .arguments
        .push((GEMM_MXFP4_SPLIT_ARGUMENT, (real as u64) << 32));
    compressed
        .arguments
        .push((GEMM_MXFP4_MIRROR_ARGUMENT, mirror.va()));
    compressed
        .arguments
        .push((GEMM_MXFP4_EXCHANGE_ARGUMENT, offset));
    runner.submit(&[compressed])?;
    let mut codes = vec![0u8; tokens * rows * 4];
    output.read(0, &mut codes)?;
    let mut mirrored = vec![0u8; tokens * rows * 4];
    mirror.read(0, &mut mirrored)?;
    let scale = |buffer: &[u8], token: usize, group: usize| {
        let at = offset as usize + (token * rows / 16 + group) * 4;
        f32::from_le_bytes(buffer[at..at + 4].try_into().expect("four bytes"))
    };
    let (mut wrong_codes, mut wrong_scales, mut mirror_wrong) = (0usize, 0usize, 0usize);
    for token in 0..tokens {
        for group in 0..rows / 16 {
            let chosen = scale(&codes, token, group);
            let top = (0..16).fold(0f32, |top, index| {
                top.max(want[token * rows + group * 16 + index].abs())
            });
            if (chosen - top.max(1e-30) / 448.0).abs() > chosen.abs() * 1e-6 {
                wrong_scales += 1;
            }
            for index in 0..16 {
                let at = token * rows + group * 16 + index;
                let expected = e4m3_from_f32((want[at] / chosen).clamp(-448.0, 448.0));
                if codes[at].abs_diff(expected) > 1 && (codes[at] ^ expected) & 0x80 == 0 {
                    wrong_codes += 1;
                }
                if token < real && mirrored[at] != codes[at] {
                    mirror_wrong += 1;
                }
            }
            let at = offset as usize + (token * rows / 16 + group) * 4;
            if token < real && mirrored[at..at + 4] != codes[at..at + 4] {
                mirror_wrong += 1;
            }
        }
    }
    // the compressed sum, the output added to itself and to zero
    let zero = runner.allocate((real * rows * 4) as u64)?;
    let sum = runner.allocate((real * rows * 4) as u64)?;
    let mut arguments = elementwise_flat(
        sum.va(),
        output.va(),
        output.va(),
        zero.va(),
        real * rows,
        ElementwiseOp::AddAddCompressed,
    );
    arguments.push((ELEMENTWISE_EXCHANGE_ARGUMENT, offset));
    runner.submit(&[Dispatch {
        program: Program::Elementwise,
        barrier: true,
        workgroups: (real * rows).div_ceil(256) as u32,
        arguments,
    }])?;
    let summed = sum.read_f32(0, real * rows)?;
    let mut sum_wrong = 0usize;
    for at in 0..real * rows {
        let decoded =
            e4m3_to_f32(codes[at]).unwrap_or(f32::NAN) * scale(&codes, at / rows, (at % rows) / 16);
        let expected = 0.0 + (decoded + decoded);
        if summed[at].to_bits() != expected.to_bits() {
            sum_wrong += 1;
        }
    }
    let passed = wrong_codes == 0 && wrong_scales == 0 && mirror_wrong == 0 && sum_wrong == 0;
    println!(
        "mxfp4-ops exchange rows={rows} columns={columns} tokens={tokens} mirrored={real} wrong_codes={wrong_codes} wrong_scales={wrong_scales} mirror_wrong={mirror_wrong} sum_wrong={sum_wrong} {}",
        if passed { "ok" } else { "MISMATCH" }
    );
    encoder_equality(&want, &codes, offset as usize, tokens, rows);
    Ok(passed)
}

/// **Whether the tensor-parallel crate's E4M3 encoder is the pair's S19 kernel encoder, bit for
/// bit** (ADR-0049 slice S24-9, the question `partition::e4m3_encode` records): every block of
/// sixteen features of the `f32` product (`want`) encoded by the crate, held to the codes and the
/// scale the sixteen-token product wrote (`codes`, scales at `offset`), and to a model of the
/// kernel's arithmetic — the block maximum floored at the single `0x0da24260`, times the rounded
/// constant `1/448`, each value times the scale's reciprocal (correctly rounded here; the kernel's
/// `v_rcp_f32` is the hardware's), clamped to ±448 and narrowed to nearest. A finding, not a
/// contract: it prints counts and fails nothing.
fn encoder_equality(want: &[f32], codes: &[u8], offset: usize, tokens: usize, rows: usize) {
    use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
    use tenta_tensor_parallel::partition::{e4m3_decode, e4m3_encode};
    let kernel_scale = |block: &[f32]| {
        let top = block.iter().fold(0f32, |top, x| top.max(x.abs()));
        top.max(f32::from_bits(0x0da2_4260)) * (1.0f32 / 448.0)
    };
    let (mut blocks, mut crate_scales, mut crate_codes, mut crate_decoded) = (0, 0, 0, 0);
    let (mut model_scales, mut model_codes, mut zero_blocks) = (0, 0, 0);
    let (mut division_scales, mut reciprocal_codes) = (0, 0);
    for token in 0..tokens {
        for group in 0..rows / 16 {
            blocks += 1;
            let first = token * rows + group * 16;
            let block = &want[first..first + 16];
            let at = offset + (token * rows / 16 + group) * 4;
            let card_scale = f32::from_le_bytes(codes[at..at + 4].try_into().expect("four bytes"));
            let card_codes = &codes[first..first + 16];
            let (ours, scales) = e4m3_encode(block);
            if block.iter().all(|x| *x == 0.0) {
                zero_blocks += 1;
            }
            if scales[0].to_bits() != card_scale.to_bits() {
                crate_scales += 1;
            }
            // the crate's scale is a division, the kernel's a product by a rounded constant
            let top = block.iter().fold(0f32, |top, x| top.max(x.abs()));
            if (top / 448.0).to_bits() != (top * (1.0f32 / 448.0)).to_bits() {
                division_scales += 1;
            }
            crate_codes += ours.iter().zip(card_codes).filter(|(a, b)| a != b).count();
            let decoded = e4m3_decode(&ours, &scales);
            crate_decoded += card_codes
                .iter()
                .zip(&decoded)
                .filter(|(code, value)| {
                    (e4m3_to_f32(**code).unwrap_or(f32::NAN) * card_scale).to_bits()
                        != value.to_bits()
                })
                .count();
            let scale = kernel_scale(block);
            if scale.to_bits() != card_scale.to_bits() {
                model_scales += 1;
            }
            let inverse = 1.0 / scale;
            for (x, card) in block.iter().zip(card_codes) {
                let modelled = e4m3_from_f32((x * inverse).clamp(-448.0, 448.0));
                if modelled != *card {
                    model_codes += 1;
                }
                if e4m3_from_f32((x / scale).clamp(-448.0, 448.0))
                    != e4m3_from_f32((x * inverse).clamp(-448.0, 448.0))
                {
                    reciprocal_codes += 1;
                }
            }
        }
    }
    println!(
        "mxfp4-ops exchange-encoder blocks={blocks} values={} zero_blocks={zero_blocks} \
         crate_vs_card scale_bits_differ={crate_scales} codes_differ={crate_codes} \
         decoded_differ={crate_decoded} kernel_model_vs_card scale_bits_differ={model_scales} \
         codes_differ={model_codes} division_vs_product_scales={division_scales} \
         division_vs_reciprocal_codes={reciprocal_codes} equal={}",
        blocks * 16,
        crate_scales == 0 && crate_codes == 0
    );
}

/// **The W4A8 prototype's normalization into E4M3** (TF-P02-095 S17): `RmsFp8` over 32 tokens of
/// 5,120 and 6,144 values against the CPU's root mean square in `f64` and E4M3 rounding of
/// `x / (max |x| / 448)` — every code within one step of the CPU's and every scale within `1e-5`,
/// and the half-precision tile within one half-precision step of the normalized value.
fn check_rms_fp8(runner: &mut DispatchRunner) -> io::Result<bool> {
    use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
    let mut passed = true;
    for (columns, folded) in [(5_120usize, 0usize), (6_144, 0), (5_120, 16)] {
        let tokens = 32usize;
        let mut rows: Vec<f32> = (0..tokens * columns)
            .map(|index| {
                pseudo_random(0x515 + index as u64 / 997, index) * 2f32.powi((index % 7) as i32 - 3)
            })
            .collect();
        let weight: Vec<f32> = (0..columns)
            .map(|index| 0.5 + pseudo_random(0x77, index).abs())
            .collect();
        let as_bytes = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let mut input = runner.allocate_device((rows.len() * 4) as u64)?;
        input.write(0, &as_bytes(&rows))?;
        // a tensor-parallel exchange's two partials, folded into the first `folded` tokens
        let partials: Vec<Vec<f32>> = (0..2)
            .map(|which| {
                (0..tokens * columns)
                    .map(|index| pseudo_random(0x600 + which, index))
                    .collect()
            })
            .collect();
        let mut partial = runner.allocate_device((rows.len() * 4) as u64)?;
        partial.write(0, &as_bytes(&partials[0]))?;
        let mut received = runner.allocate_device((rows.len() * 4) as u64)?;
        received.write(0, &as_bytes(&partials[1]))?;
        let mut weights = runner.allocate_device((columns * 4) as u64)?;
        weights.write(0, &as_bytes(&weight))?;
        let narrow = runner.allocate_device((tokens * columns) as u64)?;
        let scales = runner.allocate_device((tokens * 4) as u64)?;
        let half = runner.allocate_device((tokens * columns * 2) as u64)?;
        let epsilon = 1e-6f32;
        runner.submit(&[Dispatch {
            program: Program::RmsFp8,
            barrier: true,
            workgroups: tokens as u32,
            arguments: vec![
                (0, input.va()),
                (8, weights.va()),
                (16, narrow.va()),
                (24, scales.va()),
                (32, columns as u64 | (u64::from(epsilon.to_bits()) << 32)),
                (40, u64::from((1.0 / columns as f32).to_bits())),
                (48, half.va()),
                (56, 0),
                (64, if folded > 0 { partial.va() } else { 0 }),
                (72, received.va()),
                (80, folded as u64),
            ],
        }])?;
        let written = input.read_f32(0, tokens * columns)?;
        let mut far_rows = 0usize;
        for token in 0..folded {
            for column in 0..columns {
                let at = token * columns + column;
                rows[at] += partials[0][at] + partials[1][at];
            }
        }
        for (got, expected) in written.iter().zip(&rows) {
            if got.to_bits() != expected.to_bits() {
                far_rows += 1;
            }
        }
        let mut codes = vec![0u8; tokens * columns];
        narrow.read(0, &mut codes)?;
        let token_scales = scales.read_f32(0, tokens)?;
        let mut halves = vec![0u8; tokens * columns * 2];
        half.read(0, &mut halves)?;
        let steps = columns / 256;
        let (mut far_codes, mut far_scales, mut far_halves) = (0usize, 0usize, 0usize);
        let mut normalized_tile: Vec<Vec<f32>> = Vec::with_capacity(tokens);
        for token in 0..tokens {
            let row = &rows[token * columns..(token + 1) * columns];
            let mean = row
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                / columns as f64;
            let inverse = 1.0 / (mean + f64::from(epsilon)).sqrt();
            let normalized: Vec<f32> = row
                .iter()
                .zip(&weight)
                .map(|(v, w)| (f64::from(*v) * inverse * f64::from(*w)) as f32)
                .collect();
            let largest = normalized.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = largest / 448.0;
            if ((token_scales[token] - scale) / scale).abs() > 1e-5 {
                far_scales += 1;
            }
            for (column, value) in normalized.iter().enumerate() {
                let within = column % 16;
                let lane = (within / 8) * 16 + token % 16;
                let at = ((token / 16 * steps + column / 256) * 16 + (column % 256) / 16) * 256
                    + lane * 8
                    + within % 8;
                let got = e4m3_to_f32(codes[at]).unwrap_or(f32::NAN);
                let expected =
                    e4m3_to_f32(e4m3_from_f32(value / token_scales[token])).unwrap_or(f32::NAN);
                let step = expected.abs().max(2f32.powi(-9)) / 8.0;
                if got.is_nan() || (got - expected).abs() > step * 1.01 {
                    far_codes += 1;
                }
            }
            normalized_tile.push(normalized);
        }
        let expected_half = reference_half_activation_tile(&normalized_tile, columns)?;
        for (got, expected) in halves.chunks(2).zip(expected_half.chunks(2)) {
            let got = half_value(u16::from_le_bytes([got[0], got[1]]));
            let expected = half_value(u16::from_le_bytes([expected[0], expected[1]]));
            if (got - expected).abs() > expected.abs() / 1024.0 + 1e-7 {
                far_halves += 1;
            }
        }
        println!(
            "mxfp4-ops rms-fp8 tokens={tokens} columns={columns} folded_tokens={folded} codes_beyond_one_step={far_codes}/{} scales_beyond_1e-5={far_scales} halves_beyond_one_step={far_halves} rows_not_bit_identical={far_rows}",
            tokens * columns
        );
        passed &= far_codes == 0 && far_scales == 0 && far_halves == 0 && far_rows == 0;
    }
    Ok(passed)
}

/// **The W4A8 gated product (mode 2) and its E4M3 quantization** (TF-P02-095 S17): blk.0's gate
/// and up planes over 256 tokens, mode 2 against the two plain W4A8 products' rows put through
/// `g * u * sigma(g)` on the CPU — every half within one half step, every token's maximum within
/// `1e-3` — and `HalfFp8`'s codes within one E4M3 step of the CPU's rounding of the halves under
/// those maxima. Then both forms priced over the whole planes at 2,048 tokens.
fn check_glu_w4a8(runner: &mut DispatchRunner, model: &ReferenceGguf) -> io::Result<bool> {
    use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
    let mut passed = true;
    for (tokens, check) in [(256usize, true), (2_048, false)] {
        let rows_wanted = if check { ROWS } else { usize::MAX };
        let gate = load(runner, model, "blk.0.ffn_gate.weight", rows_wanted, false)?;
        let up = load(runner, model, "blk.0.ffn_up.weight", rows_wanted, false)?;
        let (columns, features) = (gate.columns, gate.plane.rows);
        let values: Vec<Vec<f32>> = (0..tokens)
            .map(|token| {
                (0..columns)
                    .map(|index| half_value(half_bits(pseudo_random(0x91 + token as u64, index))))
                    .collect()
            })
            .collect();
        let encoded = reference_half_activation_tile(&values, columns)?;
        let mut half_tile = runner.allocate_device(encoded.len() as u64)?;
        half_tile.write(0, &encoded)?;
        let narrow = runner.allocate_device((tokens * columns) as u64)?;
        let scales = runner.allocate_device((tokens * 4) as u64)?;
        let parts = 8usize;
        let partial = runner.allocate_device((tokens * parts * 4) as u64)?;
        let quantize = [
            Dispatch {
                program: Program::MxActivationFp8Maximum,
                barrier: true,
                workgroups: (tokens / 16 * parts) as u32,
                arguments: vec![
                    (0, half_tile.va()),
                    (8, partial.va()),
                    (24, (columns / 256) as u64),
                    (28, parts as u64),
                ],
            },
            Dispatch {
                program: Program::MxActivationFp8,
                barrier: true,
                workgroups: (tokens / 16 * parts) as u32,
                arguments: vec![
                    (0, half_tile.va()),
                    (8, narrow.va()),
                    (16, scales.va()),
                    (24, (columns / 256) as u64),
                    (28, parts as u64),
                    (32, partial.va()),
                ],
            },
        ];
        let gate_rows = runner.allocate_device((tokens * features * 4) as u64)?;
        let up_rows = runner.allocate_device((tokens * features * 4) as u64)?;
        let gate_references = runner.allocate_device(features.next_multiple_of(256) as u64)?;
        let up_references = runner.allocate_device(features.next_multiple_of(256) as u64)?;
        let half_of = |loaded: &Loaded, output: u64| {
            matrix_product(Product {
                plane: loaded.plane,
                weights: loaded.resident.va(),
                scales: 0,
                output,
                activation: half_tile.va(),
                tokens,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })
        };
        let (gate_half, up_half) = (half_of(&gate, gate_rows.va())?, half_of(&up, up_rows.va())?);
        let missing = || io::Error::other("a plane the W4A8 product does not tile");
        let mut plan = vec![
            w4a8_references(&gate_half, gate_references.va()).ok_or_else(missing)?,
            w4a8_references(&up_half, up_references.va()).ok_or_else(missing)?,
        ];
        plan.extend(quantize);
        let gate_eight = w4a8_product(&gate_half, narrow.va(), scales.va(), gate_references.va())
            .ok_or_else(missing)?;
        let up_eight = w4a8_product(&up_half, narrow.va(), scales.va(), up_references.va())
            .ok_or_else(missing)?;
        plan.push(gate_eight.clone());
        plan.push(up_eight);
        let wide = runner.allocate_device((tokens * features * 2) as u64)?;
        let mut maxima = runner.allocate_device((tokens * 4) as u64)?;
        maxima.write(0, &vec![0u8; tokens * 4])?;
        let gated_codes = runner.allocate_device((tokens * features) as u64)?;
        let gated_scales = runner.allocate_device((tokens * 4) as u64)?;
        let mut glu = gate_eight.clone();
        for (at, word) in &mut glu.arguments {
            if *at == 0 {
                *word = wide.va();
            }
        }
        glu.arguments.extend([
            (0x48, 2),
            (0x80, up.resident.va()),
            (0x88, up_references.va()),
            (0x90, maxima.va()),
        ]);
        glu.workgroups = (features / 64 * (tokens / 256)) as u32;
        let fp8 = Dispatch {
            program: Program::HalfFp8,
            barrier: true,
            workgroups: (tokens * features / 2048) as u32,
            arguments: vec![
                (0, wide.va()),
                (8, maxima.va()),
                (16, gated_codes.va()),
                (24, gated_scales.va()),
                (32, features as u64),
            ],
        };
        runner.submit(&plan)?;
        runner.submit(&[glu.clone(), fp8.clone()])?;
        if check {
            let g = gate_rows.read_f32(0, tokens * features)?;
            let u = up_rows.read_f32(0, tokens * features)?;
            let mut halves = vec![0u8; tokens * features * 2];
            wide.read(0, &mut halves)?;
            let got_maxima = maxima.read_f32(0, tokens)?;
            let mut codes = vec![0u8; tokens * features];
            gated_codes.read(0, &mut codes)?;
            let got_scales = gated_scales.read_f32(0, tokens)?;
            let (mut far_halves, mut far_maxima, mut far_codes) = (0usize, 0usize, 0usize);
            for token in 0..tokens {
                let mut largest = 0f32;
                for feature in 0..features {
                    let (a, b) = (g[token * features + feature], u[token * features + feature]);
                    let sigma = 1.0 / (1.0 + (-a).exp());
                    let p = a * b * sigma;
                    largest = largest.max(p.abs());
                    let slot = ((token / 16) * (features / 16) + feature / 16) * 32
                        + ((feature % 16) / 8) * 16
                        + token % 16;
                    let at = slot * 8 + feature % 8;
                    let half = half_value(u16::from_le_bytes([halves[2 * at], halves[2 * at + 1]]));
                    if (half - p).abs() > p.abs() / 512.0 + 1e-6 {
                        far_halves += 1;
                    }
                    let expected =
                        e4m3_to_f32(e4m3_from_f32(half / got_scales[token])).unwrap_or(f32::NAN);
                    let got = e4m3_to_f32(codes[at]).unwrap_or(f32::NAN);
                    let step = expected.abs().max(2f32.powi(-9)) / 8.0;
                    if got.is_nan() || (got - expected).abs() > step * 1.01 {
                        far_codes += 1;
                    }
                }
                if (got_maxima[token] - largest).abs() > largest * 1e-3 {
                    far_maxima += 1;
                }
                if ((got_scales[token] - got_maxima[token] / 448.0) / got_scales[token]).abs()
                    > 1e-5
                {
                    far_maxima += 1;
                }
            }
            println!(
                "mxfp4-ops glu-w4a8 tokens={tokens} features={features} halves_beyond_one_step={far_halves}/{} maxima_beyond_1e-3={far_maxima} codes_beyond_one_step={far_codes}",
                tokens * features
            );
            passed &= far_halves == 0 && far_maxima == 0 && far_codes == 0;
        } else {
            let repeats = 16usize;
            let price = |runner: &mut DispatchRunner, plan: &[Dispatch]| -> io::Result<f64> {
                let all: Vec<Dispatch> = (0..repeats).flat_map(|_| plan.to_vec()).collect();
                runner.submit(&all)?;
                let mut best = Duration::MAX;
                for _ in 0..3 {
                    best = best.min(runner.submit(&all)?);
                }
                Ok(best.as_secs_f64() / repeats as f64)
            };
            let flops = 4.0 * (tokens * features * columns) as f64;
            let two = price(runner, &plan[plan.len() - 2..])?;
            let folded = price(runner, &[glu, fp8])?;
            println!(
                "mxfp4-ops glu-w4a8-rate tokens={tokens} features={features} columns={columns} two_products_us={:.1} two_tflops={:.1} gated_and_quantized_us={:.1} gated_tflops={:.1}",
                two * 1e6,
                flops / two / 1e12,
                folded * 1e6,
                flops / folded / 1e12
            );
        }
    }
    Ok(passed)
}

/// **The lossy W4A8 prompt product prototype** (TF-P02-095 S14, default off): the activation
/// quantization to E4M3 under a token's scale and the eight-bit product over the same plane, held
/// to the `f64` sum of the exact weights times the dequantized activations, with the distance to
/// the unquantized activations' sum beside it; then both products and the quantization priced over
/// the whole plane, the half-precision product first.
fn w4a8(
    runner: &mut DispatchRunner,
    model: &ReferenceGguf,
    name: &str,
    tokens: usize,
    check: bool,
) -> io::Result<bool> {
    use tenta_state::encoding::codec::e4m3_to_f32;
    let tensor = model.tensor(name).map_err(io::Error::other)?;
    // `TF_W4A8_ROWS_DIVIDE=n` prices a plane of a 1/n share of the rows, as a tensor-parallel card
    // holds one
    let divide = std::env::var("TF_W4A8_ROWS_DIVIDE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let all_rows = tensor.rows().map_err(io::Error::other)? / divide;
    let loaded = load(
        runner,
        model,
        name,
        if check { ROWS } else { all_rows },
        check,
    )?;
    let (columns, rows) = (loaded.columns, loaded.plane.rows);
    let values: Vec<Vec<f32>> = (0..tokens)
        .map(|token| {
            (0..columns)
                .map(|index| {
                    let scale = 2f32.powi(((index * 7 + token) % 9) as i32 - 4);
                    half_value(half_bits(
                        pseudo_random(0x4a8 + token as u64, index) * scale,
                    ))
                })
                .collect()
        })
        .collect();
    let encoded = reference_half_activation_tile(&values, columns)?;
    let mut half_tile = runner.allocate_device(encoded.len() as u64)?;
    half_tile.write(0, &encoded)?;
    let narrow = runner.allocate_device((tokens * columns) as u64)?;
    let scales = runner.allocate_device((tokens * 4) as u64)?;
    let output = runner.allocate_device((tokens * rows * 4) as u64)?;
    let half_output = runner.allocate_device((tokens * rows * 4) as u64)?;
    let parts = 8usize;
    let maxima = runner.allocate_device((tokens * parts * 4) as u64)?;
    let maximum = Dispatch {
        program: Program::MxActivationFp8Maximum,
        barrier: true,
        workgroups: (tokens / 16 * parts) as u32,
        arguments: vec![
            (0, half_tile.va()),
            (8, maxima.va()),
            (24, (columns / 256) as u64),
            (28, parts as u64),
        ],
    };
    let quantize = Dispatch {
        program: Program::MxActivationFp8,
        barrier: true,
        workgroups: (tokens / 16 * parts) as u32,
        arguments: vec![
            (0, half_tile.va()),
            (8, narrow.va()),
            (16, scales.va()),
            (24, (columns / 256) as u64),
            (28, parts as u64),
            (32, maxima.va()),
        ],
    };
    let half = matrix_product(Product {
        plane: loaded.plane,
        weights: loaded.resident.va(),
        scales: 0,
        output: half_output.va(),
        activation: half_tile.va(),
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })?;
    if half.program != Program::Mxfp4GemmF16T256 {
        return Err(io::Error::other(format!(
            "{tokens} tokens of {name} are not the 256-token product's"
        )));
    }
    let references = runner.allocate_device(rows.next_multiple_of(256) as u64)?;
    let mut into_eight = half.clone();
    for (at, word) in &mut into_eight.arguments {
        if *at == 0 {
            *word = output.va();
        }
    }
    let eight = w4a8_product(&into_eight, narrow.va(), scales.va(), references.va())
        .ok_or_else(|| io::Error::other(format!("{name}: rows the W4A8 product does not tile")))?;
    let reference = w4a8_references(&into_eight, references.va())
        .ok_or_else(|| io::Error::other(format!("{name}: rows the W4A8 product does not tile")))?;
    runner.submit(&[reference, maximum.clone(), quantize.clone(), eight.clone()])?;
    let mut passed = true;
    if check {
        let mut narrow_bytes = vec![0u8; tokens * columns];
        narrow.read(0, &mut narrow_bytes)?;
        let token_scales = scales.read_f32(0, tokens)?;
        let answered = output.read_f32(0, tokens * rows)?;
        let steps = columns / 256;
        let real = loaded.exact.len() / columns;
        let (mut worst, mut worst_unquantized) = (0f64, 0f64);
        for token in 0..tokens {
            let dequantized: Vec<f64> = (0..columns)
                .map(|column| {
                    let within = column % 16;
                    let lane = (within / 8) * 16 + token % 16;
                    let tile = ((token / 16 * steps + column / 256) * 16 + (column % 256) / 16)
                        * 256
                        + lane * 8
                        + within % 8;
                    f64::from(e4m3_to_f32(narrow_bytes[tile]).unwrap_or(f32::NAN))
                        * f64::from(token_scales[token])
                })
                .collect();
            for row in 0..real {
                let weights = &loaded.exact[row * columns..(row + 1) * columns];
                let (mut sum, mut unquantized, mut norm) = (0f64, 0f64, 0f64);
                for ((weight, value), raw) in weights.iter().zip(&dequantized).zip(&values[token]) {
                    sum += f64::from(*weight) * value;
                    unquantized += f64::from(*weight) * f64::from(*raw);
                    norm += (f64::from(*weight) * value).abs();
                }
                let got = f64::from(answered[token * rows + row]);
                worst = worst.max((got - sum).abs() / norm.max(1e-30));
                worst_unquantized =
                    worst_unquantized.max((got - unquantized).abs() / norm.max(1e-30));
            }
        }
        println!(
            "mxfp4-ops w4a8 {name} tokens={tokens} rows={real} columns={columns} worst_vs_dequantized={worst:.3e} worst_vs_unquantized_activations={worst_unquantized:.3e}"
        );
        // the products of the eight-bit instruction are exact and only its single-precision sum
        // rounds; a block flushed under its row's reference would show here
        passed = worst <= 1e-5;
        // **The W4A8 decode and verify shapes** (TF-P02-104 S2-3): the same plane, tile, scales
        // and references at each narrow shape over the tiles that cover the tokens, every row held
        // to the prompt product's bits and to the `f64` sum
        for (program, group_rows, group_tokens) in [
            (Program::Mxfp4W4a8R32T16, 32_usize, 16_usize),
            (Program::Mxfp4W4a8R64T16, 64, 16),
            (Program::Mxfp4W4a8R64T64, 64, 64),
        ] {
            let tiles = tokens / group_tokens;
            let mut narrow_product = eight.clone();
            narrow_product.program = program;
            narrow_product.workgroups = (rows / group_rows * tiles) as u32;
            let narrow_output = runner.allocate_device((tokens * rows * 4) as u64)?;
            for (at, word) in &mut narrow_product.arguments {
                match *at {
                    0 => *word = narrow_output.va(),
                    32 => *word = u64::from(tiles.trailing_zeros()),
                    36 => *word = (tiles - 1) as u64,
                    _ => {}
                }
            }
            runner.submit(&[narrow_product])?;
            let got = narrow_output.read_f32(0, tokens * rows)?;
            let (mut differ, mut first_differ, mut worst_narrow) = (0usize, None, 0f64);
            for token in 0..tokens {
                for row in 0..real {
                    let (a, b) = (answered[token * rows + row], got[token * rows + row]);
                    if a.to_bits() != b.to_bits() {
                        differ += 1;
                        first_differ.get_or_insert((token, row, a, b));
                    }
                }
            }
            for token in 0..tokens.min(4) {
                let dequantized: Vec<f64> = (0..columns)
                    .map(|column| {
                        let within = column % 16;
                        let lane = (within / 8) * 16 + token % 16;
                        let tile = ((token / 16 * steps + column / 256) * 16 + (column % 256) / 16)
                            * 256
                            + lane * 8
                            + within % 8;
                        f64::from(e4m3_to_f32(narrow_bytes[tile]).unwrap_or(f32::NAN))
                            * f64::from(token_scales[token])
                    })
                    .collect();
                for row in 0..real {
                    let weights = &loaded.exact[row * columns..(row + 1) * columns];
                    let (mut sum, mut norm) = (0f64, 0f64);
                    for (weight, value) in weights.iter().zip(&dequantized) {
                        sum += f64::from(*weight) * value;
                        norm += (f64::from(*weight) * value).abs();
                    }
                    let value = f64::from(got[token * rows + row]);
                    worst_narrow = worst_narrow.max((value - sum).abs() / norm.max(1e-30));
                }
            }
            println!(
                "mxfp4-ops w4a8-narrow {name} {program:?} tokens={tokens} differ_from_prompt={differ} first={first_differ:?} worst_vs_dequantized={worst_narrow:.3e}"
            );
            passed &= differ == 0 && worst_narrow <= 1e-5;
        }
        // **the compressed exchange** (TF-P02-095 S17): the same product written as E4M3 under a
        // scale a token and 64 rows, here and into a mirror, against the f32 rows; then RmsFp8's
        // decompression of the two back into f32 rows against the CPU's decoding
        let offset = (tokens * rows) as u64;
        let local = runner.allocate_device(offset + (tokens * rows / 16) as u64)?;
        let mirror = runner.allocate_device(offset + (tokens * rows / 16) as u64)?;
        let mut compressed = eight.clone();
        for (at, word) in &mut compressed.arguments {
            if *at == 0 {
                *word = local.va();
            }
        }
        compressed.arguments.extend([
            (0x58, offset),
            (0x68, (tokens as u64) << 32),
            (0x70, mirror.va()),
        ]);
        let first = runner.allocate_device((tokens * rows * 4) as u64)?;
        let second = runner.allocate_device((tokens * rows * 4) as u64)?;
        runner.submit(&[compressed])?;
        runner.submit(&[Dispatch {
            program: Program::RmsFp8,
            barrier: true,
            workgroups: tokens as u32,
            arguments: vec![
                // the row and weight it reads before it stops: any rows of the width
                (0, first.va()),
                (8, first.va()),
                (16, 0),
                (24, 0),
                (32, rows as u64),
                (40, 0),
                (48, 0),
                (56, 0),
                (64, local.va()),
                (72, mirror.va()),
                (80, tokens as u64),
                (88, offset),
                (96, first.va()),
                (104, second.va()),
            ],
        }])?;
        let mut bytes = vec![0u8; offset as usize + tokens * rows / 16];
        local.read(0, &mut bytes)?;
        let mut mirrored = vec![0u8; bytes.len()];
        mirror.read(0, &mut mirrored)?;
        let unpacked = [
            first.read_f32(0, tokens * rows)?,
            second.read_f32(0, tokens * rows)?,
        ];
        let (mut far, mut differs, mut wrong) = (0usize, 0usize, 0usize);
        for token in 0..tokens {
            for row in 0..rows {
                let block = token * (rows / 64) + row / 64;
                let at = offset as usize + 4 * block;
                let scale =
                    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                let code = bytes[token * rows + row];
                let value = e4m3_to_f32(code).unwrap_or(f32::NAN) * scale;
                let exact = answered[token * rows + row];
                if value.is_nan() || (value - exact).abs() > scale * 448.0 / 16.0 + 1e-30 {
                    far += 1;
                }
                if mirrored[token * rows + row] != code || mirrored[at..at + 4] != bytes[at..at + 4]
                {
                    differs += 1;
                }
                if unpacked[0][token * rows + row].to_bits() != value.to_bits()
                    || unpacked[1][token * rows + row].to_bits() != value.to_bits()
                {
                    wrong += 1;
                }
            }
        }
        println!(
            "mxfp4-ops w4a8-exchange {name} tokens={tokens} rows={rows} beyond_one_block_step={far} mirror_differs={differs} decompressed_not_bit_identical={wrong}"
        );
        passed &= far == 0 && differs == 0 && wrong == 0;
        if !passed {
            println!("mxfp4-ops FAIL w4a8 {name} tokens={tokens}");
        }
    } else {
        // `TF_W4A8_REPEATS` lengthens each price, long enough to read the card's power and clock
        let repeats = std::env::var("TF_W4A8_REPEATS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(32);
        let price = |runner: &mut DispatchRunner, dispatch: &Dispatch| -> io::Result<f64> {
            let plan: Vec<Dispatch> = (0..repeats).map(|_| dispatch.clone()).collect();
            runner.submit(&plan)?;
            let mut best = Duration::MAX;
            for _ in 0..3 {
                best = best.min(runner.submit(&plan)?);
            }
            Ok(best.as_secs_f64() / repeats as f64)
        };
        let flops = 2.0 * (tokens * all_rows * columns) as f64;
        let half_time = price(runner, &half)?;
        let eight_time = price(runner, &eight)?;
        let quantize_time = {
            let plan: Vec<Dispatch> = (0..repeats)
                .flat_map(|_| [maximum.clone(), quantize.clone()])
                .collect();
            runner.submit(&plan)?;
            let mut best = Duration::MAX;
            for _ in 0..3 {
                best = best.min(runner.submit(&plan)?);
            }
            best.as_secs_f64() / repeats as f64
        };
        // **A producer behind the product** (TF-P02-095 S22): `RmsFp8` over the product's rows
        // after each product, as the pass runs it, priced by the difference
        if rows == 5_120 && std::env::var_os("TF_W4A8_BEHIND").is_some() {
            let weight = runner.allocate_device((rows * 4) as u64)?;
            let narrow_out = runner.allocate_device((tokens * rows) as u64)?;
            let scales_out = runner.allocate_device((tokens * 4) as u64)?;
            let rms = Dispatch {
                program: Program::RmsFp8,
                barrier: true,
                workgroups: tokens as u32,
                arguments: vec![
                    (0, output.va()),
                    (8, weight.va()),
                    (16, narrow_out.va()),
                    (24, scales_out.va()),
                    (32, rows as u64 | u64::from(1e-6f32.to_bits()) << 32),
                    (40, u64::from((1.0f32 / rows as f32).to_bits())),
                    (48, 0),
                    (56, 0),
                    (64, 0),
                    (72, 0),
                    (80, 0),
                ],
            };
            let pairs: Vec<Dispatch> = (0..repeats)
                .flat_map(|_| [eight.clone(), rms.clone()])
                .collect();
            runner.submit(&pairs)?;
            let mut best = Duration::MAX;
            for _ in 0..3 {
                best = best.min(runner.submit(&pairs)?);
            }
            let alone = price(runner, &rms)?;
            println!(
                "mxfp4-ops w4a8-behind {name} tokens={tokens} rms_alone_us={:.1} rms_behind_product_us={:.1}",
                alone * 1e6,
                (best.as_secs_f64() / repeats as f64 - eight_time) * 1e6
            );
        }
        println!(
            "mxfp4-ops w4a8-rate {name} tokens={tokens} rows={all_rows} columns={columns} f16_t256_us={:.1} f16_tflops={:.1} w4a8_us={:.1} w4a8_tflops={:.1} quantize_us={:.1} w4a8_with_quantize_tflops={:.1} speedup={:.2}",
            half_time * 1e6,
            flops / half_time / 1e12,
            eight_time * 1e6,
            flops / eight_time / 1e12,
            quantize_time * 1e6,
            flops / (eight_time + quantize_time) / 1e12,
            half_time / (eight_time + quantize_time)
        );
    }
    Ok(passed)
}

/// **The W4A8 mode's memory-bound producers priced at a 2,048-token pass** (TF-P02-095 S22):
/// `RmsFp8` over the model width, `RmsFp8`'s gated per-head form over the recurrence's 6,144
/// values and `HalfFp8` over the feed-forward's 17,408 features, each 32 times back to back, with
/// the bytes each moves once. The values are a pattern, not a model's, and are not checked.
fn price_producers(runner: &mut DispatchRunner) -> io::Result<()> {
    let tokens = 2_048usize;
    let fill = |runner: &mut DispatchRunner, bytes: usize| -> io::Result<_> {
        let mut buffer = runner.allocate_device(bytes as u64)?;
        let words: Vec<u8> = (0..bytes / 4)
            .flat_map(|index| (0.25 + pseudo_random(0x5e2, index).abs()).to_le_bytes())
            .collect();
        buffer.write(0, &words)?;
        Ok(buffer)
    };
    let price = |runner: &mut DispatchRunner, dispatch: &Dispatch| -> io::Result<f64> {
        let plan: Vec<Dispatch> = (0..32).map(|_| dispatch.clone()).collect();
        runner.submit(&plan)?;
        let mut best = Duration::MAX;
        for _ in 0..3 {
            best = best.min(runner.submit(&plan)?);
        }
        Ok(best.as_secs_f64() / 32.0)
    };
    for (width, gated) in [(5_120usize, false), (6_144, true), (3_072, true)] {
        let rows = fill(runner, tokens * width * 4)?;
        let gate = fill(runner, tokens * width * 4)?;
        let weight = fill(runner, width * 4)?;
        let narrow = runner.allocate_device((tokens * width) as u64)?;
        let scales = runner.allocate_device((tokens * 4) as u64)?;
        let inverse = if gated {
            1.0f32 / 128.0
        } else {
            1.0 / width as f32
        };
        let mut arguments = vec![
            (0, rows.va()),
            (8, weight.va()),
            (16, narrow.va()),
            (24, scales.va()),
            (32, width as u64 | u64::from(1e-6f32.to_bits()) << 32),
            (40, u64::from(inverse.to_bits())),
            (48, 0),
            (56, 0),
            (64, 0),
            (72, 0),
            (80, 0),
        ];
        if gated {
            arguments.push((0x70, gate.va()));
        }
        let dispatch = Dispatch {
            program: Program::RmsFp8,
            barrier: true,
            workgroups: tokens as u32,
            arguments,
        };
        let time = price(runner, &dispatch)?;
        let bytes = tokens * width * (4 + if gated { 4 } else { 0 } + 1);
        // the same dispatch with its rows cold: four copies of the rows in turn, more than the
        // card's last-level cache holds
        let copies: Vec<_> = (0..4)
            .map(|_| fill(runner, tokens * width * 4))
            .collect::<io::Result<_>>()?;
        let plan: Vec<Dispatch> = (0..32)
            .map(|index| {
                let mut cold = dispatch.clone();
                cold.arguments[0].1 = copies[index % 4].va();
                cold
            })
            .collect();
        runner.submit(&plan)?;
        let mut best = Duration::MAX;
        for _ in 0..3 {
            best = best.min(runner.submit(&plan)?);
        }
        let cold = best.as_secs_f64() / 32.0;
        println!(
            "mxfp4-ops producer-rate rms_fp8 gated={gated} tokens={tokens} width={width} us={:.1} gb_s={:.0} cold_us={:.1}",
            time * 1e6,
            bytes as f64 / time / 1e9,
            cold * 1e6
        );
    }
    let features = 17_408usize;
    let wide = fill(runner, tokens * features * 2)?;
    let maxima = fill(runner, tokens * 4)?;
    let narrow = runner.allocate_device((tokens * features) as u64)?;
    let scales = runner.allocate_device((tokens * 4) as u64)?;
    let dispatch = Dispatch {
        program: Program::HalfFp8,
        barrier: true,
        workgroups: (tokens * features / 2048) as u32,
        arguments: vec![
            (0, wide.va()),
            (8, maxima.va()),
            (16, narrow.va()),
            (24, scales.va()),
            (32, features as u64),
        ],
    };
    let time = price(runner, &dispatch)?;
    println!(
        "mxfp4-ops producer-rate half_fp8 tokens={tokens} features={features} us={:.1} gb_s={:.0}",
        time * 1e6,
        (tokens * features * 3) as f64 / time / 1e9
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let model = ReferenceGguf::open(model_file()).map_err(io::Error::other)?;
    let mut runner = DispatchRunner::open()?;
    if std::env::args().any(|argument| argument == "--streamed") {
        let loaded = synthetic(&runner, 2_048, 5_120, 0x5717)?;
        let passed = check_streamed(&mut runner, &loaded, "random")?;
        println!("mxfp4-ops streamed verdict={passed}");
        return Ok(());
    }
    if std::env::args().any(|argument| argument == "--producers") {
        return price_producers(&mut runner);
    }
    if std::env::args().any(|argument| argument == "--silu-flat") {
        let passed = check_silu_flat_mx(&mut runner)?;
        println!("mxfp4-ops silu_flat_mx verdict={passed}");
        return if passed {
            Ok(())
        } else {
            Err(io::Error::other(
                "the folded single-token activation differs",
            ))
        };
    }
    if std::env::args().any(|argument| argument == "--exchange") {
        if !check_exchange(&mut runner, &model)? {
            return Err(io::Error::other(
                "the compressed exchange left its contract",
            ));
        }
        return Ok(());
    }
    if std::env::args().any(|argument| argument == "--depth-price") {
        // the canonical depth's price alone (ADR-0049 S24-3): depths zero, one and three on the
        // same binary, every row of the planes a card cuts
        for name in [
            "blk.3.ffn_down.weight",
            "blk.0.ssm_out.weight",
            "blk.3.attn_output.weight",
            "blk.0.ffn_gate.weight",
        ] {
            price_depths(&mut runner, &model, name)?;
        }
        return Ok(());
    }
    if std::env::args().any(|argument| argument == "--rerank") {
        if !check_rerank(&mut runner, &model)? {
            return Err(io::Error::other("the rerank left its contract"));
        }
        return Ok(());
    }
    if std::env::args().any(|argument| argument == "--flat-rows") {
        // the single-token form over 1, 2, 4 and 8 flat rows against the sixteen-token tile, on
        // every MXFP4 plane a pair's card holds of the 27B at its share
        let only_head = std::env::args().any(|argument| argument == "head");
        let mut passed = true;
        for (name, rows, halve) in [
            ("blk.0.ffn_gate.weight", 8_704, false),
            ("blk.0.ffn_down.weight", 5_120, true),
            ("blk.0.attn_qkv.weight", 5_120, false),
            ("blk.0.attn_gate.weight", 3_072, false),
            ("blk.0.ssm_out.weight", 5_120, true),
            ("blk.3.attn_q.weight", 6_144, false),
            ("blk.3.attn_k.weight", 512, false),
            ("blk.3.attn_output.weight", 5_120, false),
            // a pair card's half of the BF16 vocabulary head
            ("output.weight", 124_160, false),
        ] {
            if only_head && name != "output.weight" {
                continue;
            }
            for count in [1, 2, 4, 8] {
                passed &= flat_rows(&mut runner, &model, name, rows, halve, count)?;
            }
        }
        println!("mxfp4-ops flat-rows verdict={passed}");
        return Ok(());
    }
    if std::env::args().any(|argument| argument == "--shards") {
        // the shard prices alone: no contract checks
        // a pair's card: ffn_down, ssm_out and attn_output contraction halves, the gate and up
        // row halves, the recurrence's query-and-key rows and its value and gate halves
        // `--pair` (TF-P02-131): every MXFP4 plane a pair's card holds of the 27B, at its share
        let pair = std::env::args().any(|argument| argument == "--pair");
        let planes: &[(&str, usize, bool)] = if pair {
            &[
                ("blk.0.ffn_gate.weight", 8_704, false),
                ("blk.0.ffn_down.weight", 5_120, true),
                ("blk.0.attn_qkv.weight", 5_120, false),
                ("blk.0.attn_gate.weight", 3_072, false),
                ("blk.0.ssm_out.weight", 5_120, true),
                ("blk.3.attn_q.weight", 6_144, false),
                ("blk.3.attn_k.weight", 512, false),
                ("blk.3.attn_output.weight", 5_120, false),
            ]
        } else {
            &[
                ("blk.0.ffn_down.weight", 5_120, true),
                ("blk.0.ssm_out.weight", 5_120, true),
                ("blk.0.ffn_gate.weight", 8_704, false),
                ("blk.0.attn_qkv.weight", 4_096, false),
                ("blk.0.attn_qkv.weight", 3_072, false),
                ("blk.0.ffn_down.weight", 5_120, false),
                ("blk.0.attn_qkv.weight", 128, false),
                ("blk.0.attn_qkv.weight", 512, false),
                ("blk.0.attn_qkv.weight", 1_024, false),
            ]
        };
        // `TF_SHARD_PLANES=name:rows:halve,..` (TF-P02-131): any other planes
        let named: Vec<(String, usize, bool)> = std::env::var("TF_SHARD_PLANES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|item| {
                let mut parts = item.split(':');
                Some((
                    parts.next()?.to_owned(),
                    parts.next()?.parse().ok()?,
                    parts.next()? == "1",
                ))
            })
            .collect();
        let planes: Vec<(&str, usize, bool)> = if named.is_empty() {
            planes.to_vec()
        } else {
            named
                .iter()
                .map(|(name, rows, halve)| (name.as_str(), *rows, *halve))
                .collect()
        };
        for &(name, rows, halve) in &planes {
            // `TF_SHARD_TOKENS=16,32,48,64` (TF-P02-101): the widths priced, sixteen by default
            let widths: Vec<usize> = std::env::var("TF_SHARD_TOKENS")
                .unwrap_or_else(|_| "16".to_owned())
                .split(',')
                .filter_map(|word| word.trim().parse().ok())
                .collect();
            for tokens in widths {
                bandwidth_shard(&mut runner, &model, name, rows, halve, tokens)?;
            }
        }
        return Ok(());
    }
    if std::env::args().any(|argument| argument == "--w4a8-rate") {
        // the W4A8 product alone (TF-P02-095 S22): its contract on four planes at 256 tokens, the
        // gated product's, and the price of each at a 2,048-token pass
        let mut passed = check_glu_w4a8(&mut runner, &model)?;
        for name in [
            "blk.0.attn_qkv.weight",
            "blk.0.ffn_gate.weight",
            "blk.3.ffn_down.weight",
            "blk.0.ssm_out.weight",
        ] {
            passed &= w4a8(&mut runner, &model, name, 256, true)?;
        }
        for name in [
            "blk.0.attn_qkv.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ssm_out.weight",
        ] {
            w4a8(&mut runner, &model, name, 2048, false)?;
        }
        if !passed {
            return Err(io::Error::other("the W4A8 product left its contract"));
        }
        println!("mxfp4-ops verdict=PASS");
        return Ok(());
    }
    let mut passed = check_quantize(&mut runner)?;
    passed &= check_prefill_half_mx(&mut runner)?;
    passed &= check_silu_flat_mx(&mut runner)?;
    for name in [
        "blk.0.attn_qkv.weight",
        "blk.0.ssm_alpha.weight",
        "blk.3.ffn_down.weight",
        "blk.3.attn_output.weight",
        "output.weight",
    ] {
        passed &= check_products(&mut runner, &model, name)?;
    }
    for name in [
        "blk.3.ffn_down.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_gate.weight",
    ] {
        passed &= check_split(&mut runner, &model, name)?;
    }
    passed &= check_split_steps(&mut runner, &model, "blk.3.ffn_down.weight", 8)?;
    // the streamed products of 32 and 64 tokens (TF-P02-131): real planes and random ones, the
    // cut planes' shares too
    for name in [
        "blk.0.attn_qkv.weight",
        "blk.0.ffn_gate.weight",
        "blk.3.ffn_down.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_output.weight",
    ] {
        let loaded = load(&runner, &model, name, STREAMED_ROWS, true)?;
        passed &= check_streamed(&mut runner, &loaded, name)?;
    }
    for (rows, columns, seed) in [(2_048usize, 5_120usize, 0x5717u64), (4_096, 8_704, 0x2a2a)] {
        let loaded = synthetic(&runner, rows, columns, seed)?;
        let name = format!("random{rows}x{columns}");
        passed &= check_streamed(&mut runner, &loaded, &name)?;
        passed &= check_split_of(&mut runner, &loaded, &name)?;
    }
    for name in [
        "blk.3.ffn_down.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_output.weight",
    ] {
        let loaded = load(&runner, &model, name, STREAMED_ROWS, true)?;
        passed &= check_split_of(&mut runner, &loaded, &format!("{name}[{STREAMED_ROWS}]"))?;
    }
    for name in [
        "blk.0.attn_qkv.weight",
        "blk.0.ffn_gate.weight",
        "blk.3.ffn_down.weight",
        "blk.0.ssm_out.weight",
    ] {
        passed &= check_t48(&mut runner, &model, name)?;
    }
    passed &= check_gather(&mut runner, &model)?;
    passed &= check_glu(&mut runner, &model, 0)?;
    if std::env::args().any(|argument| argument == "--bandwidth") {
        for (name, tokens) in [
            ("blk.0.attn_qkv.weight", 1),
            ("blk.0.ffn_gate.weight", 1),
            ("blk.0.ffn_down.weight", 1),
            ("blk.0.ssm_out.weight", 1),
            ("blk.3.attn_q.weight", 1),
            ("output.weight", 1),
            ("blk.0.attn_qkv.weight", 16),
            ("blk.0.ffn_gate.weight", 16),
            ("blk.0.ffn_down.weight", 16),
            ("blk.0.ssm_out.weight", 16),
            ("blk.3.attn_q.weight", 16),
            ("blk.3.attn_output.weight", 16),
            ("output.weight", 16),
            ("blk.0.ffn_gate.weight", 32),
            ("blk.0.ffn_down.weight", 32),
            ("blk.0.ffn_gate.weight", 64),
            ("blk.0.ffn_down.weight", 64),
        ] {
            bandwidth(&mut runner, &model, name, tokens)?;
        }
    }
    if std::env::args().any(|argument| argument == "--w4a8") {
        passed &= check_rms_fp8(&mut runner)?;
        passed &= check_glu_w4a8(&mut runner, &model)?;
        for name in [
            "blk.0.attn_qkv.weight",
            "blk.0.ffn_gate.weight",
            "blk.3.ffn_down.weight",
            "blk.0.ssm_out.weight",
        ] {
            passed &= w4a8(&mut runner, &model, name, 256, true)?;
        }
        for tokens in [256, 512, 1024, 2048] {
            for name in [
                "blk.0.attn_qkv.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_down.weight",
                "blk.0.ssm_out.weight",
            ] {
                w4a8(&mut runner, &model, name, tokens, false)?;
            }
        }
    }
    if std::env::args().any(|argument| argument == "--prefill") {
        for tokens in [128, 256, 512, 1024, 2048] {
            for name in [
                "blk.0.attn_qkv.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_down.weight",
                "blk.0.ssm_out.weight",
            ] {
                bandwidth(&mut runner, &model, name, tokens)?;
                bandwidth_of(
                    &mut runner,
                    &model,
                    name,
                    tokens,
                    Some(Program::Mxfp4Fp8CostProbe),
                )?;
            }
        }
    }
    if !passed {
        return Err(io::Error::other("an MXFP4 operation left its contract"));
    }
    println!("mxfp4-ops verdict=PASS");
    Ok(())
}
