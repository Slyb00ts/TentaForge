// =============================================================================
// File: i8-gemm-ab.rs
// Description: Diagnostic: the W8A8 prefill product (activation quantisation, int8 matrix-unit product, scale pass) against the f32 product on random data: time of each stage in TFLOPS and the relative error.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example i8-gemm-ab -- 2048 17408 5120
// =============================================================================
//! **Diagnostic, not a gate result.**

use tenta_backend_apple_gpu::device::{MetalBinding, MetalDevice, MetalDispatch};
use tenta_backend_apple_gpu::kernels::{KERNEL_SOURCE, MPP_SOURCE};

fn main() -> Result<(), String> {
    let a: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let (m, n, k) = (
        *a.first().unwrap_or(&2048),
        *a.get(1).unwrap_or(&17408),
        *a.get(2).unwrap_or(&5120),
    );
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let library = device
        .compile(&format!("{KERNEL_SOURCE}\n{MPP_SOURCE}"))
        .map_err(|e| e.to_string())?;
    let pl = |name: &str| device.pipeline(&library, name).map_err(|e| e.to_string());
    let (quant, gemm, scale) = (
        pl("quantize_act_i8")?,
        pl(&std::env::var("GEMM").unwrap_or("gemm_i8".into()))?,
        pl("scale_i32")?,
    );
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let x: Vec<f32> = (0..mu * ku)
        .map(|i| (rnd() * if i % 97 == 0 { 8.0 } else { 1.0 }) as f32)
        .collect();
    let w: Vec<f32> = (0..nu * ku).map(|_| (rnd() * 0.05) as f32).collect();
    let mut xb = device.allocate(mu * ku * 4).map_err(|e| e.to_string())?;
    for (i, v) in x.iter().enumerate() {
        xb.as_bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    // Weights: per-row int8.
    let mut wi = device.allocate(nu * ku).map_err(|e| e.to_string())?;
    let mut ws = device.allocate(nu * 4).map_err(|e| e.to_string())?;
    for r in 0..nu {
        let row = &w[r * ku..(r + 1) * ku];
        let peak = row.iter().fold(0.0_f32, |p, v| p.max(v.abs()));
        let s = peak / 127.0;
        ws.as_bytes_mut()[r * 4..r * 4 + 4].copy_from_slice(&s.to_le_bytes());
        for (c, v) in row.iter().enumerate() {
            wi.as_bytes_mut()[r * ku + c] = ((v / s).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }
    let mut xi = device.allocate(mu * ku).map_err(|e| e.to_string())?;
    let mut xs = device.allocate(mu * 4).map_err(|e| e.to_string())?;
    let mut ci = device.allocate(mu * nu * 4).map_err(|e| e.to_string())?;
    let mut out = device.allocate(mu * nu * 4).map_err(|e| e.to_string())?;
    let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (tm, simd): (usize, usize) = if std::env::var("GEMM").is_ok_and(|g| g.ends_with("m64")) {
        (64, 2)
    } else {
        (128, 4)
    };
    let mut best = [f64::MAX; 3];
    for round in 0..8 {
        let mut times = [0.0; 3];
        // SAFETY: buffers are sized for (m, n, k); grids cover each output once.
        #[allow(unsafe_code)]
        unsafe {
            let d = MetalDispatch::unchecked(
                &quant,
                vec![
                    MetalBinding::Read(&xb),
                    MetalBinding::Write(&mut xi),
                    MetalBinding::Write(&mut xs),
                    MetalBinding::Inline(words(&[k])),
                ],
                [mu, 1, 1],
                [256, 1, 1],
            );
            times[0] = device.run(&[d]).map_err(|e| e.to_string())?.gpu_seconds;
        }
        #[allow(unsafe_code)]
        unsafe {
            let d = MetalDispatch::unchecked(
                &gemm,
                vec![
                    MetalBinding::Read(&xi),
                    MetalBinding::Read(&wi),
                    MetalBinding::Write(&mut ci),
                    MetalBinding::Inline(words(&[m, n, k])),
                ],
                [nu.div_ceil(64), mu.div_ceil(tm), 1],
                [simd * 32, 1, 1],
            );
            times[1] = device.run(&[d]).map_err(|e| e.to_string())?.gpu_seconds;
        }
        #[allow(unsafe_code)]
        unsafe {
            let d = MetalDispatch::unchecked(
                &scale,
                vec![
                    MetalBinding::Read(&ci),
                    MetalBinding::Read(&xs),
                    MetalBinding::Read(&ws),
                    MetalBinding::Write(&mut out),
                    MetalBinding::Inline(words(&[m, n, k])),
                ],
                [(mu * nu).div_ceil(256), 1, 1],
                [256, 1, 1],
            );
            times[2] = device.run(&[d]).map_err(|e| e.to_string())?.gpu_seconds;
        }
        if round >= 2 {
            for i in 0..3 {
                best[i] = best[i].min(times[i]);
            }
        }
    }
    let flops = 2.0 * mu as f64 * nu as f64 * ku as f64;
    println!(
        "quantize {:.3} ms | int8 product {:.3} ms = {:.1} TFLOPS | scale {:.3} ms | total {:.3} ms = {:.1} effective TFLOPS",
        best[0] * 1e3,
        best[1] * 1e3,
        flops / best[1] / 1e12,
        best[2] * 1e3,
        best.iter().sum::<f64>() * 1e3,
        flops / best.iter().sum::<f64>() / 1e12
    );
    // Error against an f64 reference on 64 sampled outputs.
    let mut worst = 0.0_f64;
    let mut scale_ref = 0.0_f64;
    for s in 0..64 {
        let (r, c) = ((s * 31) % mu, (s * 7919) % nu);
        let reference: f64 = (0..ku)
            .map(|j| f64::from(x[r * ku + j]) * f64::from(w[c * ku + j]))
            .sum();
        let got = f64::from(f32::from_le_bytes(
            out.as_bytes()[(r * nu + c) * 4..(r * nu + c) * 4 + 4]
                .try_into()
                .unwrap(),
        ));
        worst = worst.max((got - reference).abs());
        scale_ref = scale_ref.max(reference.abs());
    }
    println!(
        "largest error {worst:.3e} against a largest value of {scale_ref:.3e} ({:.2}%)",
        100.0 * worst / scale_ref
    );
    Ok(())
}
