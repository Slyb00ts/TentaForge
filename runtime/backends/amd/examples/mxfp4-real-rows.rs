// =============================================================================
// File: mxfp4-real-rows.rs
// Description: Runs the gfx1201 MXFP4 matrix product on the exact bytes of the NVIDIA session's real-weight-row vectors (w_ggml.bin, x_ggml.bin) and writes its f32 output, then compares it with the exact f64 sums.
// Example: cargo run --release -p tenta-backend-amd --features amd --example mxfp4-real-rows -- <vector-dir>...
// =============================================================================

//! **A diagnostic, not a gate.** Each `<vector-dir>` holds what `mxfp4_real_rows` (the NVIDIA
//! backend's example) wrote: `w_ggml.bin` (rows x K/32 x 17 B, ggml MXFP4 blocks), `x_ggml.bin`
//! (M activation vectors already quantized to MXFP4 blocks), `expected_f64.bin` and
//! `expected_abs_f64.bin` (M x N, token-major), `meta.txt` (`K N M`).
//!
//! The weights are laid out resident by the production transcoder, exactly as a load writes them.
//! The activations are the MXFP4 blocks decoded to half precision (the product's operand type);
//! a value half precision cannot hold exactly is counted and reported, because then the card
//! multiplies a different number than the blocks name. The product is dispatched through
//! `matrix_product`, which takes whole 16-token tiles: the M vectors are zero-padded to the width.
//! Written beside the inputs, token-major with row stride N, f32:
//! `amd_f32_w16.bin` (the 16-token program), `amd_f32_w32.bin`, `amd_f32_w1.bin` (one product a
//! token).

use std::io;
use std::path::Path;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value, reference_half_activation_tile};
use tenta_backend_amd::kernels::product::{CutLevels, Product, cut, matrix_product};
use tenta_backend_amd::kernels::qwen::DispatchRunner;
use tenta_backend_amd::kernels::resident::{Kind, Plane, kernel_block_bytes};
use tenta_core_types::encoding_code::{MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};
use tenta_reference::mxfp4::decode_gguf_mxfp4_block;

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// The record a load gives an interleaved MXFP4 plane of `rows` real rows, padded to 128.
fn record(columns: usize, rows: usize) -> ResidentMetadataSource {
    let stored = rows.next_multiple_of(128);
    ResidentMetadataSource {
        name: "real-rows.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: (rows * (columns / 32 * 17)) as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: MXFP4_SOURCE,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: (stored * columns / 256 * 136) as u64,
        destination_rows: stored as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: MXFP4_RESIDENT,
        destination_group_shift: 5,
        destination_row_padding: (stored - rows) as u32,
        destination_block_bytes: 136,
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

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect()
}

fn write_f32(path: &Path, values: &[f32]) -> io::Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)
}

struct Stats {
    mismatches: usize,
    max_abs: f64,
    max_rel: f64,
    nonfinite: usize,
}

/// `got` (token-major, stride `rows`) against the exact sums rounded to `f32`.
fn compare(got: &[f32], expected: &[f64], magnitude: &[f64]) -> Stats {
    let mut stats = Stats {
        mismatches: 0,
        max_abs: 0.0,
        max_rel: 0.0,
        nonfinite: 0,
    };
    for ((g, e), m) in got.iter().zip(expected).zip(magnitude) {
        if !g.is_finite() {
            stats.nonfinite += 1;
            continue;
        }
        let rounded = *e as f32;
        stats.mismatches += usize::from(g.to_bits() != rounded.to_bits());
        let error = (f64::from(*g) - e).abs();
        stats.max_abs = stats.max_abs.max(error);
        stats.max_rel = stats.max_rel.max(error / m.max(1e-300));
    }
    stats
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    for dir in std::env::args().skip(1).filter(|a| !a.starts_with("--")) {
        let dir = Path::new(&dir);
        let meta = std::fs::read_to_string(dir.join("meta.txt"))?;
        let mut words = meta.split_whitespace().map(|w| w.parse::<usize>().unwrap());
        let (k, n, m) = (
            words.next().unwrap(),
            words.next().unwrap(),
            words.next().unwrap(),
        );
        let w_ggml = std::fs::read(dir.join("w_ggml.bin"))?;
        let x_ggml = std::fs::read(dir.join("x_ggml.bin"))?;
        let expected = f64s(&std::fs::read(dir.join("expected_f64.bin"))?);
        let magnitude = f64s(&std::fs::read(dir.join("expected_abs_f64.bin"))?);
        assert_eq!(w_ggml.len(), n * k / 32 * 17);
        assert_eq!(x_ggml.len(), m * k / 32 * 17);
        assert_eq!(expected.len(), m * n);

        // Activations: the blocks decoded, then half precision (the product's operand type).
        let mut inexact = 0usize;
        let mut tokens: Vec<Vec<f32>> = Vec::new();
        for token in x_ggml.chunks_exact(k / 32 * 17) {
            let mut values = Vec::with_capacity(k);
            for block in token.as_chunks::<17>().0 {
                for v in decode_gguf_mxfp4_block(block) {
                    let h = half_value(half_bits(v));
                    inexact += usize::from(h.to_bits() != v.to_bits() && !(h == 0.0 && v == 0.0));
                    values.push(h);
                }
            }
            tokens.push(values);
        }

        let layout = record(k, n);
        let mut resident = vec![0u8; layout.destination_length as usize];
        write_resident_tensor(&layout, &w_ggml, &mut resident).map_err(io::Error::other)?;
        let mut buffer = runner.allocate_device(resident.len() as u64)?;
        buffer.write(0, &resident)?;
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows: n.next_multiple_of(128),
            groups: n.div_ceil(32),
            columns: k,
            kind: Kind::Mxfp4,
            bytes: resident.len(),
            block_bytes: kernel_block_bytes(Kind::Mxfp4),
            group_shift: 5,
            tensor_scale: 1.0,
        };
        let stride = plane.rows;
        assert_eq!(stride, n);

        let run = |runner: &mut DispatchRunner, tiles: &[Vec<f32>]| -> io::Result<_> {
            let encoded = if tiles.len() == 1 {
                flat_activation(&tiles[0])
            } else {
                reference_half_activation_tile(tiles, k)?
            };
            let mut activation = runner.allocate(encoded.len() as u64)?;
            activation.write(0, &encoded)?;
            let output = runner.allocate((tiles.len().max(16) * stride * 4) as u64)?;
            let mut dispatch = matrix_product(Product {
                plane,
                weights: buffer.va(),
                scales: 0,
                output: output.va(),
                activation: activation.va(),
                tokens: tiles.len(),
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })?;
            cut(&mut dispatch, &plane, 0, CutLevels::default())?;
            let program = dispatch.program;
            runner.submit(&[dispatch])?;
            Ok((program, output.read_f32(0, tiles.len() * stride)?))
        };
        let padded = |width: usize| -> Vec<Vec<f32>> {
            let mut t = tokens.clone();
            t.resize(width, vec![0.0; k]);
            t
        };
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let (p16, w16) = run(&mut runner, &padded(16))?;
        let (p32, w32) = run(&mut runner, &padded(32))?;
        let mut w1 = Vec::with_capacity(m * stride);
        let mut p1 = None;
        for token in &tokens {
            let (program, one) = run(&mut runner, std::slice::from_ref(token))?;
            p1 = Some(program);
            w1.extend_from_slice(&one);
        }
        write_f32(&dir.join("amd_f32_w16.bin"), &w16[..m * stride])?;
        write_f32(&dir.join("amd_f32_w32.bin"), &w32[..m * stride])?;
        write_f32(&dir.join("amd_f32_w1.bin"), &w1)?;
        let same = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let pad_zero = w16[m * stride..].iter().all(|v| *v == 0.0);
        for (label, program, got) in [
            ("w1", p1.unwrap(), &w1[..]),
            ("w16", p16, &w16[..m * stride]),
            ("w32", p32, &w32[..m * stride]),
        ] {
            let s = compare(got, &expected, &magnitude);
            println!(
                "mxfp4-real-rows {name} {label} program={program:?} K={k} N={n} M={m} half_inexact_activation_values={inexact} bit_mismatches_vs_f32(exact)={}/{} max_abs={:.3e} max_rel_to_sum_abs={:.3e} (2^-24={:.3e}) nonfinite={}",
                s.mismatches,
                m * n,
                s.max_abs,
                s.max_rel,
                2f64.powi(-24),
                s.nonfinite
            );
        }
        println!(
            "mxfp4-real-rows {name} row_exactness: w1_vs_w16_diff={} w16_vs_w32_diff={} w1_vs_w32_diff={} padded_tokens_zero={pad_zero}",
            same(&w1, &w16[..m * stride]),
            same(&w16[..m * stride], &w32[..m * stride]),
            same(&w1, &w32[..m * stride]),
        );
    }
    Ok(())
}
