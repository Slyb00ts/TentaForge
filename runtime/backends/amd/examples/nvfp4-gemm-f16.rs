// =============================================================================
// File: nvfp4-gemm-f16.rs
// Description: Checks the five gfx1201 NVFP4 matrix products (the 256-token prompt product also bit for bit against the wide one) and the Q8_0 embedding gather on real tensors of the frozen qwen36-27b-NVFP4 file, through the production dispatch path, against a CPU product that performs the kernels' own arithmetic and against the exact values.
// Example: cargo run --release -p tenta-backend-amd --features amd --example nvfp4-gemm-f16
// =============================================================================

//! **A differential, and it says so: nothing it prints is a gate number.**
//!
//! Each product is dispatched through `kernels::product::matrix_product` — the function every plan
//! builder dispatches through — over a plane re-laid by `tenta_execution_artifact`'s transcoder,
//! exactly as a load writes it. The CPU side is the numerical contract of the design
//! (`evidence/TF-P02-068/nvfp4-design-2026-09-26.md` §2.3):
//!
//! ```text
//! G = f16(f32(E4M3(d)) * f32(scale2 * 2^14))       the group scale
//! w = f16(f16bits(code) * G)                       the weight the matrix instruction sees
//! out = sum over k of w * x, x the f16 activation  accumulated in f64 here, in f32 on the card
//! ```
//!
//! so the only difference the card may show is the order of its single-precision accumulation.
//! The exact column is `sum E2M1 * E4M3 * scale2 * x` in f64, for scale.
//!
//! Two tensors: `blk.0.attn_qkv.weight`, which the file stores unscaled and whose block scales are
//! dense in E4M3 subnormals, and `blk.3.ffn_down.weight`, scaled and 17 408 columns wide. Then the
//! `Q8_0` gather over the first three interleave groups of `token_embd.weight`, which must be bit
//! for bit.

use std::io;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value, reference_half_activation_tile};
use tenta_backend_amd::kernels::product::{NVFP4_CODE_SHIFT, Product, matrix_product};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{DispatchRunner, embed_arguments};
use tenta_backend_amd::kernels::resident::{Kind, Plane};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, TensorPayload,
};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen36-27b-NVFP4.gguf")
}
/// Rows of each tensor the products answer: eight 128-row workgroups of the tiled forms.
const ROWS: usize = 1_024;

fn read_bounded(payload: &TensorPayload<'_>, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut done = 0usize;
    while done < length {
        let chunk = (length - done).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(offset + done as u64, &mut bytes[done..done + chunk])
            .map_err(|error| io::Error::other(error.to_string()))?;
        done += chunk;
    }
    Ok(bytes)
}

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

/// An unsigned E4M3 byte's value, exact.
fn e4m3(byte: u8) -> f64 {
    let exponent = i32::from((byte >> 3) & 0x0f);
    let mantissa = f64::from(byte & 0x07);
    if exponent == 0 {
        mantissa * 2f64.powi(-9)
    } else {
        (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
    }
}

/// An E2M1 code's value, exact.
fn e2m1(code: u8) -> f64 {
    const MAGNITUDE: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let value = MAGNITUDE[usize::from(code & 7)];
    if code & 8 != 0 { -value } else { value }
}

/// The half-precision product of two halves, rounded once — `v_pk_mul_f16`.
fn half_product(left: f32, right: f32) -> f32 {
    half_value(half_bits(left * right))
}

/// Element `(row, column)` of an NVFP4 source row: its code and its block's scale byte.
fn source_element(row: &[u8], column: usize) -> (u8, u8) {
    let block = &row[column / 64 * 36..column / 64 * 36 + 36];
    let sub = column % 64 / 16;
    let j = column % 16;
    let code = if j < 8 {
        block[4 + 8 * sub + j] & 0x0f
    } else {
        block[4 + 8 * sub + j - 8] >> 4
    };
    (code, block[sub])
}

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::new("tentaforge-model-source", 1).expect("schema"),
        [value; 32],
    )
}

/// The record a load gives an interleaved plane of `rows` rows, for the transcoder.
fn record(
    encoding: u32,
    columns: usize,
    rows: usize,
    source_bytes: usize,
) -> ResidentMetadataSource {
    let block = if encoding == 5 { 144 } else { 272 };
    ResidentMetadataSource {
        name: "differential.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: source_bytes as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: if encoding == 5 { 5 } else { 9 },
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: (rows * columns / 256 * block) as u64,
        destination_rows: rows as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: encoding,
        destination_group_shift: 5,
        destination_row_padding: 0,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    }
}

/// The single-token activation the flat product reads: the tiled layout's first column alone,
/// thirty-two bytes a sixteen-element step.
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

struct Verdict {
    worst_contract: f64,
}

fn run_product(
    runner: &mut DispatchRunner,
    model: &FrozenGguf,
    name: &str,
) -> io::Result<Vec<(usize, Verdict)>> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let columns = usize::try_from(tensor.descriptor().dimensions[0]).expect("columns");
    let row_bytes = columns / 64 * 36;
    let source = read_bounded(&tensor, 0, ROWS * row_bytes)?;
    let scale_name = format!("{}.scale", name.trim_end_matches(".weight"));
    let scale2 = match model.tensor(&scale_name) {
        Ok(scale) => {
            let bytes = read_bounded(&scale, 0, 4)?;
            f32::from_le_bytes(bytes.try_into().expect("four bytes"))
        }
        Err(_) => 1.0,
    };
    let layout = record(5, columns, ROWS, source.len());
    let mut resident = vec![0u8; layout.destination_length as usize];
    write_resident_tensor(&layout, &source, &mut resident)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut weights = runner.allocate(resident.len() as u64)?;
    weights.write(0, &resident)?;
    let plane = Plane {
        offset: 0,
        scales: 0,
        rows: ROWS,
        groups: ROWS / 32,
        columns,
        kind: Kind::Nvfp4,
        bytes: resident.len(),
        block_bytes: tenta_backend_amd::kernels::resident::kernel_block_bytes(Kind::Nvfp4),
        group_shift: 5,
        tensor_scale: scale2,
    };
    // The kernel's own weights, once: f16(f16bits(code) * f16(f32(E4M3) * S)).
    let shift = scale2 * NVFP4_CODE_SHIFT;
    let mut contract = vec![0f32; ROWS * columns];
    let mut exact = vec![0f64; ROWS * columns];
    for row in 0..ROWS {
        let bytes = &source[row * row_bytes..(row + 1) * row_bytes];
        for column in 0..columns {
            let (code, scale) = source_element(bytes, column);
            let group = half_value(half_bits(e4m3(scale) as f32 * shift));
            let bits = (u16::from(code & 8) << 12) | (u16::from(code & 7) << 9);
            contract[row * columns + column] = half_product(half_value(bits), group);
            exact[row * columns + column] = e2m1(code) * e4m3(scale) * f64::from(scale2);
        }
    }
    let mut verdicts = Vec::new();
    for tokens in [1usize, 16, 32, 64, 128, 256, 512] {
        let raw: Vec<Vec<f32>> = (0..tokens)
            .map(|token| {
                (0..columns)
                    .map(|index| pseudo_random(0x5eed + token as u64, index))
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
        let encoded = if tokens == 1 {
            flat_activation(&raw[0])
        } else {
            reference_half_activation_tile(&raw, columns)?
        };
        let mut activation = runner.allocate(encoded.len() as u64)?;
        activation.write(0, &encoded)?;
        let output = runner.allocate((tokens.max(16) * ROWS * 4) as u64)?;
        let dispatch = matrix_product(Product {
            plane,
            weights: weights.va(),
            scales: 0,
            output: output.va(),
            activation: activation.va(),
            tokens,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })?;
        let program = dispatch.program;
        // **The prompt product with the shared unpack answers the wide product's bits**
        // (TF-P02-139): the same pass through the sixty-four-token tiles, compared value by value.
        let wide = (program == Program::Nvfp4GemmF16T256).then(|| {
            let tiles = tokens / 64;
            let mut wide = dispatch.clone();
            wide.program = Program::Nvfp4GemmF16;
            wide.workgroups = (ROWS / 128 * tiles) as u32;
            wide.arguments.retain(|(at, _)| *at != 32 && *at != 36);
            wide.arguments.push((32, u64::from(tiles.trailing_zeros())));
            wide.arguments.push((36, (tiles - 1) as u64));
            wide
        });
        runner.submit(&[dispatch])?;
        let answered = output.read_f32(0, tokens * ROWS)?;
        if let Some(wide) = wide {
            runner.submit(&[wide])?;
            let tiled = output.read_f32(0, tokens * ROWS)?;
            let differing = answered
                .iter()
                .zip(&tiled)
                .filter(|(left, right)| left.to_bits() != right.to_bits())
                .count();
            println!(
                "nvfp4 {name} program={program:?} tokens={tokens} against=Nvfp4GemmF16 differing_values={differing}/{}",
                tokens * ROWS
            );
            if differing != 0 {
                return Err(io::Error::other(format!(
                    "{name} {program:?} answered {differing} values other than the wide product's"
                )));
            }
        }
        let mut worst_contract = 0f64;
        let mut worst_exact = 0f64;
        // how large the answers are, so an all-zero plane cannot pass as an exact one
        let mut largest = 0f64;
        let mut nonzero = 0usize;
        for (token, values) in rounded.iter().enumerate() {
            for row in 0..ROWS {
                let weights_row = &contract[row * columns..(row + 1) * columns];
                let exact_row = &exact[row * columns..(row + 1) * columns];
                let (mut expected, mut ideal, mut norm) = (0f64, 0f64, 0f64);
                for column in 0..columns {
                    let x = f64::from(values[column]);
                    expected += f64::from(weights_row[column]) * x;
                    ideal += exact_row[column] * x;
                    norm += (f64::from(weights_row[column]) * x).abs();
                }
                let got = f64::from(answered[token * ROWS + row]);
                if !got.is_finite() {
                    return Err(io::Error::other(format!(
                        "{name} {program:?} token {token} row {row} answered {got}"
                    )));
                }
                largest = largest.max(got.abs());
                nonzero += usize::from(got != 0.0);
                let scale = norm.max(1e-30);
                worst_contract = worst_contract.max((got - expected).abs() / scale);
                worst_exact = worst_exact.max((got - ideal).abs() / scale);
            }
        }
        println!(
            "nvfp4 {name} scale2={scale2:e} program={program:?} tokens={tokens} rows={ROWS} columns={columns} worst_vs_contract={worst_contract:.3e} worst_vs_exact={worst_exact:.3e} largest={largest:.4e} nonzero={nonzero}/{}",
            tokens * ROWS
        );
        if nonzero * 2 < tokens * ROWS {
            return Err(io::Error::other(format!(
                "{name} {program:?} answered zero for most rows; nothing was compared"
            )));
        }
        verdicts.push((tokens, Verdict { worst_contract }));
    }
    Ok(verdicts)
}

fn run_gather(runner: &mut DispatchRunner, model: &FrozenGguf) -> io::Result<()> {
    let tensor = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let hidden = usize::try_from(tensor.descriptor().dimensions[0]).expect("hidden");
    let rows = 96usize;
    let row_bytes = hidden / 32 * 34;
    let source = read_bounded(&tensor, 0, rows * row_bytes)?;
    let layout = record(6, hidden, rows, source.len());
    let mut resident = vec![0u8; layout.destination_length as usize];
    write_resident_tensor(&layout, &source, &mut resident)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut table = runner.allocate(resident.len() as u64)?;
    table.write(0, &resident)?;
    let tokens: [u32; 6] = [0, 5, 31, 32, 63, 95];
    let mut ids = runner.allocate(4 * tokens.len() as u64)?;
    let id_bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
    ids.write(0, &id_bytes)?;
    let output = runner.allocate((tokens.len() * hidden * 4) as u64)?;
    runner.submit(&[Dispatch {
        program: Program::EmbedGatherQ8,
        barrier: true,
        workgroups: tokens.len() as u32,
        arguments: embed_arguments(
            output.va(),
            table.va(),
            ids.va(),
            hidden,
            hidden / 256 * 272,
        ),
    }])?;
    let answered = output.read_f32(0, tokens.len() * hidden)?;
    let mut mismatched = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        let row = &source[*token as usize * row_bytes..(*token as usize + 1) * row_bytes];
        for column in 0..hidden {
            let block = &row[column / 32 * 34..column / 32 * 34 + 34];
            let scale = half_value(u16::from_le_bytes([block[0], block[1]]));
            let value = scale * f32::from(block[2 + column % 32] as i8);
            if answered[index * hidden + column].to_bits() != value.to_bits() {
                mismatched += 1;
            }
        }
    }
    println!(
        "nvfp4 embed-gather-q8 tokens={tokens:?} hidden={hidden} mismatched_bits={mismatched}"
    );
    if mismatched != 0 {
        return Err(io::Error::other("the Q8_0 gather is not bit for bit"));
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::Qwen36Nvfp4,
            GgufLimits::default(),
        );
        FrozenGguf::open(&mut original, None).map_err(|_| {
            if let Some(cause) = original.refusal() {
                eprintln!("{cause}");
            }
            io::Error::other("GGUF read interrupted; original refusal reported")
        })?;
        match original.into_ready() {
            tenta_model_formats::FrozenOutcome::Ready(model) => model,
            tenta_model_formats::FrozenOutcome::Interrupted(original) => {
                if let Some(cause) = original.refusal() {
                    eprintln!("{cause}");
                }
                return Err(io::Error::other(
                    "GGUF read interrupted; original refusal reported",
                ));
            }
        }
    };
    let mut runner = DispatchRunner::open()?;
    let mut failed = false;
    for name in ["blk.0.attn_qkv.weight", "blk.3.ffn_down.weight"] {
        for (tokens, verdict) in run_product(&mut runner, &model, name)? {
            // The card sums in single precision in its own order; the contract sums in double.
            // Against the sum of absolute terms that is a few units of single precision. The
            // distance from the exact values is **reported and not gated**: it is the contract's own
            // two half-precision roundings, which the design states and the whole-model parity run
            // measures end to end; a bound on it written here after seeing it would be no bound.
            if verdict.worst_contract > 1e-5 {
                println!(
                    "nvfp4 FAIL {name} tokens={tokens} worst_vs_contract={:.3e}",
                    verdict.worst_contract
                );
                failed = true;
            }
        }
    }
    run_gather(&mut runner, &model)?;
    if failed {
        return Err(io::Error::other("an NVFP4 product left its contract"));
    }
    println!("nvfp4 verdict=PASS");
    Ok(())
}
