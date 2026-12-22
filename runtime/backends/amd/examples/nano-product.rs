// =============================================================================
// File: nano-product.rs
// Description: Compare Nano wave products to exact signed, scaled matrix rows.
// Example: cargo run -p tenta-backend-amd --example nano-product
// =============================================================================
use tenta_backend_amd::kernels::{
    program::{Dispatch, Program},
    qwen::DispatchRunner,
};

fn main() {
    let mut runner = DispatchRunner::open_unprobed().unwrap();
    for code in [0u64, 8, 30, 39] {
        let mut bytes = Vec::new();
        let mut rows = Vec::new();
        for r in 0..5 {
            let mut row = Vec::new();
            for block in 0..96 {
                let b = r + block;
                let scale = if b % 2 == 0 { 1.0_f32 } else { 0.25 };
                let value = |i: usize| ((i * 11 + b) % 256) as i32 - 128;
                match code {
                    0 | 30 => {
                        for i in 0..32 {
                            let f = value(i) as f32 * scale;
                            row.push(f);
                            bytes.extend_from_slice(
                                &f.to_le_bytes()[if code == 30 { 2 } else { 0 }..],
                            );
                        }
                    }
                    8 => {
                        bytes.extend_from_slice(
                            &(if b % 2 == 0 { 0x3c00_u16 } else { 0x3400 }).to_le_bytes(),
                        );
                        for i in 0..32 {
                            bytes.push(value(i) as i8 as u8);
                            row.push(value(i) as f32 * scale);
                        }
                    }
                    39 => {
                        bytes.push(if b % 2 == 0 { 127 } else { 125 });
                        let digit = |i: usize| (i * 3 + i / 16 + b) % 16;
                        for i in 0..16 {
                            bytes.push((digit(i) | (digit(i + 16) << 4)) as u8);
                        }
                        for i in 0..32 {
                            let n = digit(i);
                            let v = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][n % 8];
                            row.push(if n >= 8 { -v * scale } else { v * scale });
                        }
                    }
                    _ => unreachable!(),
                }
            }
            rows.push(row);
        }
        let upload = |data: &[u8]| {
            let mut b = runner.allocate_device(data.len() as u64).unwrap();
            b.write(0, data).unwrap();
            b
        };
        let w = upload(&bytes);
        let mut x = upload(&[0; 3072 * 4]);
        let y = upload(&[255; 20]);
        for i in (0..32).chain([3071, 3072]) {
            let input = (0..3072)
                .map(|j| {
                    if i == 3072 {
                        ((j % 5) as f32) - 2.
                    } else {
                        f32::from(j == i)
                    }
                })
                .collect::<Vec<_>>();
            x.write(
                0,
                &input
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut product = Dispatch {
                program: Program::NanoProduct,
                barrier: true,
                workgroups: 5,
                arguments: vec![
                    (0, w.va()),
                    (8, x.va()),
                    (16, y.va()),
                    (24, 96 | (code << 32)),
                    (32, 0),
                ],
            };
            runner.submit(std::slice::from_ref(&product)).unwrap();
            let got = y.read_f32(0, 5).unwrap();
            product.arguments[3].1 |= 1_u64 << 63;
            runner.submit(&[product]).unwrap();
            check_up(&got, &y.read_f32(0, 5).unwrap());
            for (r, row) in rows.iter().enumerate() {
                let expected = row.iter().zip(&input).map(|(a, b)| a * b).sum::<f32>();
                assert_eq!(got[r], expected, "code={code} row={r} input={i}");
            }
        }
        println!("code={code} rows=5 inputs=34 exact");
    }
    minimum_mxfp4_scale(&mut runner);
    indexed(&mut runner);
    every_length(&mut runner);
}

// E8M0 byte zero is 2^-127, a subnormal FP32 operand. Scale a magnitude
// of four back into the normal range before applying the activation.
fn minimum_mxfp4_scale(runner: &mut DispatchRunner) {
    let mut block = [0u8; 17];
    block[1] = 6;
    let mut input = [0u8; 128];
    input[..4].copy_from_slice(&2_f32.powi(125).to_le_bytes());
    let mut w = runner.allocate_device(17).unwrap();
    let mut x = runner.allocate_device(128).unwrap();
    let y = runner.allocate_device(4).unwrap();
    w.write(0, &block).unwrap();
    x.write(0, &input).unwrap();
    runner
        .submit(&[Dispatch {
            program: Program::NanoProduct,
            barrier: true,
            workgroups: 1,
            arguments: vec![
                (0, w.va()),
                (8, x.va()),
                (16, y.va()),
                (24, 1 | (39_u64 << 32)),
                (32, 0),
            ],
        }])
        .unwrap();
    assert_eq!(y.read_f32(0, 1).unwrap()[0], 1.0);
    println!("MXFP4 exponent zero exact");
}

fn indexed(runner: &mut DispatchRunner) {
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();

    let mut input = runner.allocate_device(512 * 4).unwrap();
    let output = runner.allocate_device(4 * 4).unwrap();
    let mut order_sensitive = false;
    for (code, stride) in [
        (12, 144),
        (13, 176),
        (14, 210),
        (16, 66),
        (17, 74),
        (18, 98),
        (19, 50),
        (21, 110),
        (22, 82),
        (23, 136),
    ] {
        let lookup = tenta_quant::packed_lanes::compile(&registry, code).unwrap();
        let mut map = runner.allocate_device(lookup.len() as u64).unwrap();
        map.write(0, &lookup).unwrap();
        let mut data = vec![0; stride * 8];
        let mut seed = code;
        for (i, block) in data.chunks_exact_mut(stride).enumerate() {
            for b in &mut *block {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
            let scale = if code == 14 { 208 } else { 0 };
            let d = [
                0x3000u16, 0xb400, 0x3800, 0xbc00, 0x3400, 0xb800, 0x3c00, 0xb000,
            ][i];
            block[scale..scale + 2].copy_from_slice(&d.to_le_bytes());
            if code == 12 || code == 13 {
                block[2..4].copy_from_slice(&(d ^ 0x8400).to_le_bytes());
            }
        }

        let mut matrix = runner.allocate_device(data.len() as u64).unwrap();
        matrix.write(0, &data).unwrap();
        let mut decoded = vec![0.; 512 * 4];
        tenta_reference::nemochonk::decode_weight_row(&registry, code, &data, &mut decoded)
            .unwrap();
        for col in 0..=513 {
            let x = (0..512)
                .map(|i| {
                    if col == 513 {
                        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                        sign * (((i * 13 + 19) % 97) as f32 / 37.0 + 1.0)
                    } else if col == 512 {
                        (i % 5) as f32 - 2.
                    } else {
                        f32::from(i == col)
                    }
                })
                .collect::<Vec<_>>();

            input
                .write(
                    0,
                    &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
                )
                .unwrap();
            let mut product = Dispatch {
                program: Program::NanoProduct,
                barrier: true,
                workgroups: 4,
                arguments: vec![
                    (0, matrix.va()),
                    (8, input.va()),
                    (16, output.va()),
                    (24, 2 | (u64::from(code) << 32)),
                    (32, map.va()),
                ],
            };
            runner.submit(std::slice::from_ref(&product)).unwrap();
            let got = output.read_f32(0, 4).unwrap();
            product.arguments[3].1 |= 1_u64 << 63;
            runner.submit(&[product]).unwrap();
            check_up(&got, &output.read_f32(0, 4).unwrap());
            for (row, values) in decoded.as_chunks::<512>().0.iter().enumerate() {
                let expected = wave_sum(values, &x);
                if col == 513 {
                    let sequential = values.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
                    order_sensitive |= sequential != expected;
                }
                assert_eq!(got[row], expected, "type={code} row={row} col={col}");
            }
        }
        eprintln!("code={code} rows=4 probes=514 exact");
    }
    assert!(
        order_sensitive,
        "fixture must distinguish the reduction order"
    );
}

// The wave's FMA chain in each lane, then the two halves at each XOR distance.
fn wave_sum(values: &[f32], input: &[f32]) -> f32 {
    let mut lanes = [0f32; 32];
    for (i, (&a, &b)) in values.iter().zip(input).enumerate() {
        lanes[i % 32] = a.mul_add(b, lanes[i % 32]);
    }
    for distance in [16, 8, 4, 2, 1] {
        for i in 0..distance {
            lanes[i] += lanes[i + distance];
        }
    }
    lanes[0]
}

// Rows of 1 to 25 blocks of 32 values and of 1 to 5 blocks of 256 values, so that
// every loop of the kernel ends at each of its places. The sums are inexact, so a
// changed order shows in the bits.
fn every_length(runner: &mut DispatchRunner) {
    const ROWS: usize = 3;
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    let mut seed = 142_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 16
    };
    for (code, stride, width, most) in [
        (0, 128, 32, 25),
        (8, 34, 32, 25),
        (30, 64, 32, 25),
        (39, 17, 32, 25),
        (12, 144, 256, 5),
        (13, 176, 256, 5),
        (14, 210, 256, 5),
    ] {
        let lookup = tenta_quant::packed_lanes::compile(&registry, code).unwrap_or(vec![0; 16]);
        let mut map = runner.allocate_device(lookup.len() as u64).unwrap();
        map.write(0, &lookup).unwrap();
        for blocks in 1..=most {
            let mut data = vec![0_u8; stride * blocks * ROWS];
            for block in data.chunks_exact_mut(stride) {
                match code {
                    0 | 30 => {
                        let bytes = stride / width;
                        for value in block.chunks_exact_mut(bytes) {
                            let f = (next() as f32 - 32767.5) / 50000.0;
                            value.copy_from_slice(&f.to_le_bytes()[4 - bytes..]);
                        }
                    }
                    _ => {
                        for b in &mut *block {
                            *b = next() as u8;
                        }
                        // FP16 scales from 0.25 to 0.5, E8M0 scales from 2^-7 to 1.
                        let half = (0x3400 | (next() & 0x3ff) as u16).to_le_bytes();
                        match code {
                            39 => block[0] = 120 + (next() & 7) as u8,
                            14 => block[208..].copy_from_slice(&half),
                            _ => block[..2].copy_from_slice(&half),
                        }
                        if code == 12 || code == 13 {
                            block[2..4].copy_from_slice(&half);
                        }
                    }
                }
            }
            let x = (0..blocks * width)
                .map(|_| (next() as f32 - 32767.5) / 9000.0)
                .collect::<Vec<_>>();
            let mut weights = runner.allocate_device(data.len() as u64).unwrap();
            let mut input = runner.allocate_device(4 * x.len() as u64).unwrap();
            let output = runner.allocate_device(4 * ROWS as u64).unwrap();
            weights.write(0, &data).unwrap();
            input
                .write(
                    0,
                    &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
                )
                .unwrap();
            runner
                .submit(&[Dispatch {
                    program: Program::NanoProduct,
                    barrier: true,
                    workgroups: ROWS as u32,
                    arguments: vec![
                        (0, weights.va()),
                        (8, input.va()),
                        (16, output.va()),
                        (24, blocks as u64 | (u64::from(code) << 32)),
                        (32, map.va()),
                    ],
                }])
                .unwrap();
            let got = output.read_f32(0, ROWS).unwrap();
            for (row, stored) in data.chunks_exact(stride * blocks).enumerate() {
                let mut values = vec![0.; x.len()];
                tenta_reference::nemochonk::decode_weight_row(&registry, code, stored, &mut values)
                    .unwrap();
                assert_eq!(
                    got[row].to_bits(),
                    wave_sum(&values, &x).to_bits(),
                    "type={code} blocks={blocks} row={row}"
                );
            }
        }
        println!("code={code} rows={ROWS} lengths=1..={most} exact");
    }
}

// Use the plain device result to isolate error in the up projection epilogue.
fn check_up(sums: &[f32], activated: &[f32]) {
    assert_eq!(sums.len(), activated.len());
    for (&sum, &actual) in sums.iter().zip(activated) {
        let expected = (16.0 * (f64::from(sum).max(0.0) / 16.0).tanh()).powi(2);
        let error = (f64::from(actual) - expected).abs();
        assert!(
            error <= 2e-6 * expected.max(1.0),
            "sum={sum} expected={expected} actual={actual}"
        );
    }
}
