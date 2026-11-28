// =============================================================================
// File: mxfp4_gemm_vectors.rs
// Description: Writes the PTX of `mxfp4_w4a4_gemm` and a deterministic test case for it: random MXFP4
//              weights in the resident layout, activations quantised by Quark's even rounding (the
//              reference crate), and the exact f64 product of the decoded values. The GPU harness
//              (`evidence/TF-P02-105/scripts/mma/run_mxfp4_gemm.c`) loads these files.
// Example: cargo run -p tenta-backend-nvidia --example mxfp4_gemm_vectors -- <out-dir> [k n m [wide]]
//          `wide` spreads the weight scales over 2^51 and scales every activation block by up to 2^8, so
//          most reference sums are not exactly representable in f32 (the narrow default makes them exact).
// =============================================================================

use std::{env, fs, path::PathBuf};

use tenta_backend_nvidia::{
    emitter::kernels::{mxfp4_gemm::mxfp4_w4a4_gemm, mxfp4_quantize::mxfp4_quantize_f32},
    kernel::Target,
};
use tenta_reference::mxfp4::{
    E2M1_MAGNITUDES, e2m1_value, e8m0_value, quark_e2m1_round, quark_even_scale, quark_mxfp4_qdq,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The E2M1 code of an exactly representable value (`+0` for zero).
fn code_of(value: f32) -> u8 {
    let magnitude = E2M1_MAGNITUDES
        .iter()
        .position(|&m| m == value.abs())
        .expect("a rounded E2M1 value");
    let sign = if value < 0.0 { 8 } else { 0 };
    u8::try_from(magnitude).unwrap() | sign
}

fn pack_block(codes: &[u8; 32]) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for (j, byte) in bytes.iter_mut().enumerate() {
        *byte = codes[j] | (codes[j + 16] << 4);
    }
    bytes
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out = PathBuf::from(&args[1]);
    let num = |i: usize, d: usize| args.get(i).map_or(d, |s| s.parse().unwrap());
    let (k, n, m) = (num(2, 512), num(3, 64), num(4, 11));
    let wide = args.get(5).is_some_and(|w| w == "wide");
    assert!(k.is_multiple_of(64) && n.is_multiple_of(16));
    fs::create_dir_all(&out).unwrap();
    let kernel = mxfp4_w4a4_gemm(Target::Sm121a).unwrap();
    fs::write(out.join("kernel.ptx"), kernel.image.text()).unwrap();
    fs::write(
        out.join("quantize.ptx"),
        mxfp4_quantize_f32(Target::Sm121a).unwrap().image.text(),
    )
    .unwrap();
    println!("fingerprint {}", kernel.descriptor.fingerprint_hex());

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let blocks = k / 32;
    // Weights: random codes and scales around 2^-4 (E8M0 120..=127).
    let (mut w_data, mut w_scale) = (Vec::new(), Vec::new());
    let mut w_vals = vec![0f64; n * k];
    for row in 0..n {
        for b in 0..blocks {
            let scale = if wide {
                100 + (rng.next() % 51) as u8
            } else {
                120 + (rng.next() % 8) as u8
            };
            let mut codes = [0u8; 32];
            for (e, c) in codes.iter_mut().enumerate() {
                *c = (rng.next() & 15) as u8;
                w_vals[row * k + b * 32 + e] =
                    f64::from(e2m1_value(*c)) * f64::from(e8m0_value(scale));
            }
            w_data.extend_from_slice(&pack_block(&codes));
            w_scale.push(scale);
        }
    }
    // Activations: roughly normal values with the odd outlier, quantised as Quark does.
    let (mut x_data, mut x_scale) = (Vec::new(), Vec::new());
    let mut x_f32: Vec<u8> = Vec::new();
    let mut x_vals = vec![0f64; m * k];
    for tok in 0..m {
        for b in 0..blocks {
            let mut block = [0f32; 32];
            let gain = if wide {
                (2.0f32).powi((rng.next() % 17) as i32 - 8)
            } else {
                1.0
            };
            for v in &mut block {
                let u = (rng.unit() + rng.unit() + rng.unit() - 1.5) * 2.0;
                *v = gain
                    * if rng.next().is_multiple_of(97) {
                        u * 20.0
                    } else {
                        u
                    };
            }
            x_f32.extend(block.iter().flat_map(|v| v.to_le_bytes()));
            let amax = block.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = quark_even_scale(amax);
            let mut qdq = block;
            quark_mxfp4_qdq(&mut qdq);
            let mut codes = [0u8; 32];
            for (e, c) in codes.iter_mut().enumerate() {
                let q = quark_e2m1_round(block[e] / scale);
                *c = code_of(if q == 0.0 { 0.0 } else { q });
                let dec = e2m1_value(*c) * scale;
                assert_eq!(
                    dec.to_bits(),
                    qdq[e].to_bits(),
                    "code extraction must equal Quark's qdq"
                );
                x_vals[tok * k + b * 32 + e] = f64::from(dec);
            }
            x_data.extend_from_slice(&pack_block(&codes));
            x_scale.push(u8::try_from(scale.to_bits() >> 23).unwrap());
        }
    }
    let mut expected = Vec::with_capacity(m * n * 8);
    let mut magnitude = Vec::with_capacity(m * n * 8);
    for tok in 0..m {
        for row in 0..n {
            let sum: f64 = (0..k)
                .map(|i| w_vals[row * k + i] * x_vals[tok * k + i])
                .sum();
            expected.extend_from_slice(&sum.to_le_bytes());
            let abs: f64 = (0..k)
                .map(|i| (w_vals[row * k + i] * x_vals[tok * k + i]).abs())
                .sum();
            magnitude.extend_from_slice(&abs.to_le_bytes());
        }
    }
    for (name, bytes) in [
        ("w_data.bin", &w_data),
        ("w_scale.bin", &w_scale),
        ("x_data.bin", &x_data),
        ("x_scale.bin", &x_scale),
        ("x_f32.bin", &x_f32),
        ("expected_f64.bin", &expected),
        ("expected_abs_f64.bin", &magnitude),
    ] {
        fs::write(out.join(name), bytes).unwrap();
    }
    fs::write(out.join("meta.txt"), format!("{k} {n} {m}\n")).unwrap();
    println!(
        "k={k} n={n} m={m}: {} + {} weight bytes, {} + {} activation bytes",
        w_data.len(),
        w_scale.len(),
        x_data.len(),
        x_scale.len()
    );
}
