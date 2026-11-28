// =============================================================================
// File: bf16_gemm_vectors.rs
// Description: Writes the PTX of `bf16_gemm`, BF16 weights `[N, K]`, `f32` activations `[M, K]` and the exact
//              f64 sums of the products (activations rounded to BF16 as the kernel does) with the sums of
//              their magnitudes. `narrow` data (multiples of 1/4, small) make every sum exact in f32; `wide`
//              data span many exponents. Device harness: `evidence/TF-P02-105/scripts/mma/run_bf16_gemm.c`.
// Example: cargo run -p tenta-backend-nvidia --example bf16_gemm_vectors -- <out-dir> [k n m [wide]]
// =============================================================================

use std::{env, fs, path::PathBuf};

use tenta_backend_nvidia::{
    emitter::kernels::bf16_gemm::{bf16_gemm, f32_to_bf16_bits},
    kernel::Target,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let out = PathBuf::from(&args[1]);
    let num = |i: usize, d: usize| args.get(i).map_or(d, |s| s.parse().unwrap());
    let (k, n, m) = (num(2, 5120), num(3, 2048), num(4, 64));
    let wide = args.get(5).is_some_and(|s| s == "wide");
    fs::create_dir_all(&out).unwrap();
    let kernel = bf16_gemm(Target::Sm121a).unwrap();
    fs::write(out.join("kernel.ptx"), kernel.image.text()).unwrap();
    println!("fingerprint {}", kernel.descriptor.fingerprint_hex());
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (k * n + m) as u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let value = |next: &mut dyn FnMut() -> u64| -> f32 {
        let r = next();
        if wide {
            let mantissa = (r >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            mantissa * 2f32.powi((r % 41) as i32 - 20)
        } else {
            ((r % 33) as f32 - 16.0) / 4.0
        }
    };
    let w: Vec<u16> = (0..n * k)
        .map(|_| f32_to_bf16_bits(value(&mut next)))
        .collect();
    let x: Vec<f32> = (0..m * k).map(|_| value(&mut next)).collect();
    let bf = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
    let (mut expected, mut magnitude) = (Vec::new(), Vec::new());
    for t in 0..m {
        let xr: Vec<f64> = x[t * k..(t + 1) * k]
            .iter()
            .map(|&v| bf(f32_to_bf16_bits(v)))
            .collect();
        for row in 0..n {
            let terms = (0..k).map(|i| bf(w[row * k + i]) * xr[i]);
            expected.extend_from_slice(&terms.clone().sum::<f64>().to_le_bytes());
            magnitude.extend_from_slice(&terms.map(f64::abs).sum::<f64>().to_le_bytes());
        }
    }
    fs::write(
        out.join("w.bin"),
        w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    fs::write(
        out.join("x.bin"),
        x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    fs::write(out.join("expected_f64.bin"), expected).unwrap();
    fs::write(out.join("expected_abs_f64.bin"), magnitude).unwrap();
    fs::write(out.join("meta.txt"), format!("{k} {n} {m}\n")).unwrap();
    println!("K={k} N={n} M={m} {}", if wide { "wide" } else { "narrow" });
}
