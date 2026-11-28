// =============================================================================
// File: gemma-ops.rs
// Description: Checks Gemma local and two-wave full attention on the card against independent host arithmetic over the exact half-precision operands, including window boundaries and poisoned padding.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example gemma-ops
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::chunk::RowVa;
use tenta_backend_amd::kernels::gemm::reference_half_activation_tile;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, ElementwiseOp, attention_flash_wide_arguments, elementwise_flat,
    gelu_half_arguments, norm_arguments, rotary_arguments, sliced_workgroups,
};

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn write_floats(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer.write(0, &bytes)
}

fn write_halves(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| half_bits(*value).to_le_bytes())
        .collect();
    buffer.write(0, &bytes)
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half_value(half_bits(*value)))
        .collect()
}

fn read_floats(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    count: usize,
) -> io::Result<Vec<f32>> {
    let mut values = vec![0.0f32; count];
    for (index, slot) in values.iter_mut().enumerate() {
        *slot = f32::from_bits(buffer.read_u32_volatile(index * 4)?);
    }
    Ok(values)
}

fn compare(name: &str, native: &[f32], reference: &[f32], tolerance: f32) -> io::Result<()> {
    if native.len() != reference.len() || native.is_empty() {
        return Err(io::Error::other(format!(
            "{name} produced {} values against a reference of {}",
            native.len(),
            reference.len()
        )));
    }
    let mut worst = 0.0f32;
    let mut worst_index = 0;
    for (index, (got, want)) in native.iter().zip(reference).enumerate() {
        if !got.is_finite() || !want.is_finite() || !(got - want).is_finite() {
            return Err(io::Error::other(format!(
                "{name} compares nonfinite operands or difference: {got} versus {want}"
            )));
        }
        if (got - want).abs() > worst {
            worst = (got - want).abs();
            worst_index = index;
        }
    }
    println!(
        "gemma_ops {name} values={} max_error={worst:.9}",
        native.len()
    );
    if !worst.le(&tolerance) {
        return Err(io::Error::other(format!(
            "{name} departs from the reference by {worst}, past {tolerance}, index={worst_index} got={} expected={}",
            native[worst_index], reference[worst_index]
        )));
    }
    Ok(())
}

fn check_attention(
    runner: &mut DispatchRunner,
    full: bool,
    first: usize,
    chunk: usize,
) -> io::Result<()> {
    let width = if full { 512 } else { 256 };
    let kv_heads = if full { 1 } else { 2 };
    let heads = 4;
    let cache_row = 512;
    let depth = first + chunk;
    let padded = depth.div_ceil(16) * 16 + 16;
    let queries: Vec<f32> = (0..chunk * heads * width)
        .map(|i| pseudo_random(0xabc, i) * 0.4)
        .collect();
    let keys: Vec<f32> = (0..padded * cache_row)
        .map(|i| pseudo_random(0xdef, i) * 0.4)
        .collect();
    let values: Vec<f32> = (0..padded * cache_row)
        .map(|i| pseudo_random(0x123, i))
        .collect();
    let mut q_dev = runner.allocate((queries.len() * 4) as u64)?;
    let mut k_dev = runner.allocate((keys.len() * 2) as u64)?;
    let mut v_dev = runner.allocate((values.len() * 2) as u64)?;
    let output = runner.allocate((queries.len() * 4) as u64)?;
    write_floats(&mut q_dev, &queries)?;
    write_halves(&mut k_dev, &keys)?;
    write_halves(&mut v_dev, &values)?;
    let queries = through_half(&queries);
    let keys = through_half(&keys);
    let values = through_half(&values);
    let blocks = padded.div_ceil(16);
    let mut table = runner.allocate((blocks * 4) as u64)?;
    table.write(
        0,
        &(0..blocks as u32)
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    runner.submit(&[Dispatch {
        program: if full {
            Program::AttentionFlashGemmaFull
        } else {
            Program::AttentionFlashGemmaSliding
        },
        workgroups: (chunk.div_ceil(16) * heads) as u32,
        barrier: true,
        arguments: attention_flash_wide_arguments(
            output.va(),
            q_dev.va(),
            k_dev.va(),
            v_dev.va(),
            first,
            0,
            chunk,
            RowVa::flat(table.va()),
        ),
    }])?;
    let got = read_floats(&output, queries.len())?;
    let mut want = vec![0.0f32; queries.len()];
    for token in 0..chunk {
        let position = first + token;
        let low = if full {
            0
        } else {
            position.saturating_sub(512)
        };
        let high = if full {
            depth
        } else {
            depth.min(position + 513)
        };
        for head in 0..heads {
            let kv = head / (heads / kv_heads);
            let at = (token * heads + head) * width;
            let scores: Vec<f64> = (low..high)
                .map(|key| {
                    let base = key * cache_row + kv * width;
                    (0..width)
                        .map(|d| f64::from(queries[at + d]) * f64::from(keys[base + d]))
                        .sum()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
            let denominator: f64 = weights.iter().sum();
            for d in 0..width {
                want[at + d] = ((low..high)
                    .zip(&weights)
                    .map(|(key, weight)| {
                        weight * f64::from(values[key * cache_row + kv * width + d])
                    })
                    .sum::<f64>()
                    / denominator) as f32;
            }
        }
    }
    compare(
        &format!("attention_full{full}_first{first}_chunk{chunk}"),
        &got,
        &want,
        5.0e-3,
    )
}

fn read_halves(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    count: usize,
) -> io::Result<Vec<f32>> {
    let mut values = Vec::with_capacity(count);
    for index in 0..count.div_ceil(2) {
        let word = buffer.read_u32_volatile(index * 4)?;
        values.push(half_value(word as u16));
        if values.len() < count {
            values.push(half_value((word >> 16) as u16));
        }
    }
    Ok(values)
}

fn check_gelu(runner: &mut DispatchRunner, width: usize, flat: bool) -> io::Result<()> {
    let tokens = if flat { 1 } else { 32 };
    let gates: Vec<f32> = (0..tokens * width)
        .map(|i| pseudo_random(19, i) * 3.0)
        .collect();
    let ups: Vec<f32> = (0..tokens * width).map(|i| pseudo_random(23, i)).collect();
    let mut gate = runner.allocate((gates.len() * 4) as u64)?;
    let mut up = runner.allocate((ups.len() * 4) as u64)?;
    let output = runner.allocate((gates.len() * 2) as u64)?;
    write_floats(&mut gate, &gates)?;
    write_floats(&mut up, &ups)?;
    runner.submit(&[Dispatch {
        program: Program::GeluTanhHalf,
        barrier: true,
        workgroups: if flat {
            width.div_ceil(2048) as u32
        } else {
            sliced_workgroups(width, tokens)
        },
        arguments: gelu_half_arguments(output.va(), gate.va(), up.va(), width, flat),
    }])?;
    let projected: Vec<f32> = gates
        .iter()
        .zip(&ups)
        .map(|(gate, up)| {
            let x = f64::from(*gate);
            (0.5 * x
                * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
                * f64::from(*up)) as f32
        })
        .collect();
    let expected: Vec<f32> = if flat {
        projected
            .as_chunks::<8>()
            .0
            .iter()
            .flat_map(|row| [0, 2, 1, 3, 4, 6, 5, 7].map(|i| half_value(half_bits(row[i]))))
            .collect()
    } else {
        let rows: Vec<Vec<f32>> = projected
            .chunks_exact(width)
            .map(|row| row.to_vec())
            .collect();
        reference_half_activation_tile(&rows, width)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| half_value(u16::from_le_bytes([word[0], word[1]])))
            .collect()
    };
    compare(
        &format!("gelu_width{width}_flat{flat}"),
        &read_halves(&output, gates.len())?,
        &expected,
        2.0e-3,
    )
}

fn check_norm(runner: &mut DispatchRunner, width: usize, weighted: bool) -> io::Result<()> {
    let rows = 7;
    let source: Vec<f32> = (0..rows * width).map(|i| pseudo_random(29, i)).collect();
    let weights: Vec<f32> = (0..width)
        .map(|i| 1.0 + pseudo_random(31, i) * 0.25)
        .collect();
    let mut input = runner.allocate((source.len() * 4) as u64)?;
    let mut weight = runner.allocate((weights.len() * 4) as u64)?;
    let output = runner.allocate((source.len() * 4) as u64)?;
    write_floats(&mut input, &source)?;
    write_floats(&mut weight, &weights)?;
    runner.submit(&[Dispatch {
        program: if width > 4096 {
            Program::RmsRowWide
        } else {
            Program::RmsRow
        },
        barrier: true,
        workgroups: rows as u32,
        arguments: norm_arguments(
            output.va(),
            input.va(),
            if weighted { weight.va() } else { 0 },
            width,
            1e-6,
            1.0 / width as f32,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
    }])?;
    let expected: Vec<f32> = source
        .chunks_exact(width)
        .flat_map(|row| {
            let scale = (row
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                / width as f64
                + 1e-6)
                .sqrt()
                .recip();
            row.iter()
                .enumerate()
                .map(|(i, value)| {
                    (f64::from(*value) * scale * if weighted { f64::from(weights[i]) } else { 1.0 })
                        as f32
                })
                .collect::<Vec<_>>()
        })
        .collect();
    compare(
        &format!("norm_width{width}_weighted{weighted}"),
        &read_floats(&output, source.len())?,
        &expected,
        2e-5,
    )
}

fn check_rotary(
    runner: &mut DispatchRunner,
    width: usize,
    base: f64,
    first: usize,
) -> io::Result<()> {
    let heads = 4;
    let rows = 3;
    let source: Vec<f32> = (0..rows * heads * width)
        .map(|i| pseudo_random(37, i))
        .collect();
    let rates: Vec<f64> = (0..width / 2)
        .map(|i| base.powf(-2.0 * i as f64 / width as f64) / std::f64::consts::TAU)
        .collect();
    let table: Vec<f32> = rates
        .iter()
        .flat_map(|rate| {
            let high = *rate as f32;
            [high, (*rate - f64::from(high)) as f32]
        })
        .collect();
    let mut values = runner.allocate((source.len() * 4) as u64)?;
    let mut frequencies = runner.allocate((table.len() * 4) as u64)?;
    write_floats(&mut values, &source)?;
    write_floats(&mut frequencies, &table)?;
    let mut args = rotary_arguments(values.va(), width, width, heads, first, base as f32);
    args.push((40, frequencies.va()));
    runner.submit(&[Dispatch {
        program: Program::RotaryPartial,
        barrier: true,
        workgroups: (rows * heads) as u32,
        arguments: args,
    }])?;
    let mut expected = source.clone();
    for row in 0..rows {
        for head in 0..heads {
            for (pair, rate) in rates.iter().enumerate() {
                let angle = (first + row) as f64 * rate * std::f64::consts::TAU;
                let at = (row * heads + head) * width + pair;
                let a = f64::from(source[at]);
                let b = f64::from(source[at + width / 2]);
                expected[at] = (a * angle.cos() - b * angle.sin()) as f32;
                expected[at + width / 2] = (a * angle.sin() + b * angle.cos()) as f32;
            }
        }
    }
    compare(
        &format!("rotary_width{width}_first{first}"),
        &read_floats(&values, source.len())?,
        &expected,
        3e-5,
    )
}

fn check_scalars(runner: &mut DispatchRunner) -> io::Result<()> {
    let count = 537;
    let a: Vec<f32> = (0..count).map(|i| pseudo_random(43, i)).collect();
    let b: Vec<f32> = (0..count).map(|i| pseudo_random(47, i)).collect();
    let mut da = runner.allocate((count * 4) as u64)?;
    let mut db = runner.allocate((count * 4) as u64)?;
    let mut scalar = runner.allocate(4)?;
    let out = runner.allocate((count * 4) as u64)?;
    write_floats(&mut da, &a)?;
    write_floats(&mut db, &b)?;
    write_floats(&mut scalar, &[512.0f32.sqrt()])?;
    for op in [ElementwiseOp::Scale, ElementwiseOp::AddScale] {
        runner.submit(&[Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: count.div_ceil(256) as u32,
            arguments: elementwise_flat(out.va(), da.va(), db.va(), scalar.va(), count, op),
        }])?;
        let want: Vec<f32> = a
            .iter()
            .zip(&b)
            .map(|(a, b)| {
                (a + if op == ElementwiseOp::AddScale {
                    *b
                } else {
                    0.0
                }) * 512.0f32.sqrt()
            })
            .collect();
        compare(
            &format!("elementwise_{op:?}"),
            &read_floats(&out, count)?,
            &want,
            0.0,
        )?;
    }
    Ok(())
}

fn check_comparison_refusal() -> io::Result<()> {
    for (native, reference) in [
        (f32::NAN, 0.0),
        (0.0, f32::NAN),
        (f32::INFINITY, 0.0),
        (f32::MAX, -f32::MAX),
    ] {
        if compare("nonfinite_control", &[native], &[reference], 1.0).is_ok() {
            return Err(io::Error::other(
                "comparison accepted a nonfinite operand or difference",
            ));
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    check_comparison_refusal()?;
    let mut runner = DispatchRunner::open()?;
    for full in [false, true] {
        for (first, chunk) in [(0, 1), (0, 17), (0, 37), (0, 513), (0, 1025), (499, 37)] {
            check_attention(&mut runner, full, first, chunk)?;
        }
    }
    for width in [256, 512, 12288] {
        for weighted in [false, true] {
            check_norm(&mut runner, width, weighted)?;
        }
    }
    for width in [512, 2048] {
        for flat in [false, true] {
            check_gelu(&mut runner, width, flat)?;
        }
    }
    for (width, base) in [(256, 10000.0), (512, 1000000.0)] {
        for first in [0, 8191, 65535] {
            check_rotary(&mut runner, width, base, first)?;
        }
    }
    check_scalars(&mut runner)?;
    println!("gemma_ops verdict=pass");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_comparison_rejects_each_nonfinite_operand_and_difference() {
        super::check_comparison_refusal().expect("every hostile comparison is refused");
    }
}
