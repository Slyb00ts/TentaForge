// =============================================================================
// File: f16_gemm_wide.rs
// Description: `f16_gemm_wide` (128 x 128 blocks, a four-stage ring, the next step's fragments read while the current
//              step multiplies) against `f16_gemm_tiled` on the same tile-major half-precision weights: every output
//              byte for every defined output stage (bias, GELU, accumulate, half, segments), shapes that are not a
//              whole number of either kernel's blocks, and row invariance (a token's output whatever the token count,
//              its position and its neighbours). Ignored by default (a GPU process on card 0); run by name with
//              `--ignored`. The wider sweep with hashes is `examples/f16_gemm_check.rs`.
// Example: cargo test -p tenta-backend-nvidia --test f16_gemm_wide -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, DeviceBuffer, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::f16_gemm::{
    F16_WIDE_TILING, FLAG_ACCUMULATE, FLAG_BIAS, FLAG_GELU, FLAG_HALF_OUT, f16_gemm_launch_config,
    f16_gemm_tiled, f16_gemm_wide, f16_gemm_wide_launch_config, f16_tile_major_repack,
};
use tenta_backend_nvidia::kernel::Target;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A finite half below `2^(top - 15)` in magnitude, random sign and mantissa (zeros and subnormals included).
    fn half(&mut self, top: u64) -> u16 {
        let r = self.next();
        (((r >> 40) & 1) as u16) << 15 | (((r >> 16) % top) as u16) << 10 | (r & 0x3ff) as u16
    }
    fn unit(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

#[test]
#[ignore = "opens card 0"]
#[allow(clippy::too_many_lines)]
fn the_wide_product_is_the_tiled_products_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let target = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let tiled = load(f16_gemm_tiled(target).unwrap());
    let wide = load(f16_gemm_wide(target, F16_WIDE_TILING).unwrap());
    let mut rng = Rng(0x9b05_688c_2b3e_6c1f);
    for (k, n, m) in [
        (1280usize, 1280usize, 1500usize),
        (1280, 3840, 1500),
        (5120, 1280, 1500),
        (288, 512, 3000),
        (96, 48, 33),
        (160, 130, 129),
        (512, 1104, 77),
        (1280, 2560, 256),
    ] {
        let rows: Vec<u8> = (0..n * k)
            .flat_map(|_| rng.half(16).to_le_bytes())
            .collect();
        let packed = f16_tile_major_repack(&rows, n, k);
        let w = card.alloc(packed.len()).unwrap();
        w.write(&packed).unwrap();
        let bias = card.alloc(n * 4).unwrap();
        bias.write(
            &(0..n)
                .flat_map(|_| rng.unit(1.0).to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let x: Vec<u8> = (0..m * k)
            .flat_map(|_| rng.half(17).to_le_bytes())
            .collect();
        let xd = card.alloc(x.len()).unwrap();
        xd.write(&x).unwrap();
        let start: Vec<u8> = (0..2 * m * n)
            .flat_map(|_| rng.unit(8.0).to_le_bytes())
            .collect();
        let (kk, nn, mm) = (k as u32, n as u32, m as u32);
        let tiled_config = f16_gemm_launch_config(kk, nn, mm).expect("shape");
        let wide_config = f16_gemm_wide_launch_config(&F16_WIDE_TILING, kk, nn, mm).expect("shape");
        let segment = (nn / 2).div_ceil(16) * 16;
        // every output stage the kernels define (accumulate with half output is not one)
        for flags in (0..16u32)
            .filter(|f| f & (FLAG_ACCUMULATE | FLAG_HALF_OUT) != FLAG_ACCUMULATE | FLAG_HALF_OUT)
        {
            for (seg_rows, seg_stride) in [(nn, 0), (segment, (m * n) as u32 + 64)] {
                if seg_rows != nn && flags & FLAG_ACCUMULATE != 0 {
                    continue;
                }
                let run =
                    |kernel: &tenta_backend_nvidia::driver::LoadedKernel,
                     config: &tenta_backend_nvidia::kernel::LaunchConfig| {
                        let out: DeviceBuffer = card.alloc(start.len()).unwrap();
                        out.write(&start).unwrap();
                        kernel
                            .launch(
                                config,
                                &[
                                    Arg::Ptr(&w),
                                    Arg::Ptr(&xd),
                                    Arg::Ptr(&bias),
                                    Arg::Ptr(&out),
                                    Arg::U32(kk),
                                    Arg::U32(nn),
                                    Arg::U32(mm),
                                    Arg::U32(flags),
                                    Arg::U32(seg_rows),
                                    Arg::U32(seg_stride),
                                ],
                                None,
                            )
                            .expect("launch");
                        card.synchronize().unwrap();
                        let mut bytes = vec![0u8; start.len()];
                        out.read(&mut bytes).unwrap();
                        bytes
                    };
                let (want, got) = (run(&tiled, &tiled_config), run(&wide, &wide_config));
                let differ = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differ, 0,
                    "k={k} n={n} m={m} flags={flags} segments {seg_rows}/{seg_stride}: bytes differ"
                );
            }
        }
        // row invariance: the first token in front of the last 61 % of the tokens, reversed
        let keep = (m * 61).div_ceil(100).max(1);
        let order: Vec<usize> = std::iter::once(0).chain((m - keep..m).rev()).collect();
        let shuffled: Vec<u8> = order
            .iter()
            .flat_map(|&token| x[token * k * 2..(token + 1) * k * 2].iter().copied())
            .collect();
        let xs = card.alloc(shuffled.len()).unwrap();
        xs.write(&shuffled).unwrap();
        let product = |input: &DeviceBuffer, tokens: usize| {
            let out = card.alloc(tokens * n * 4).unwrap();
            let config = f16_gemm_wide_launch_config(&F16_WIDE_TILING, kk, nn, tokens as u32)
                .expect("shape");
            wide.launch(
                &config,
                &[
                    Arg::Ptr(&w),
                    Arg::Ptr(input),
                    Arg::Ptr(&bias),
                    Arg::Ptr(&out),
                    Arg::U32(kk),
                    Arg::U32(nn),
                    Arg::U32(tokens as u32),
                    Arg::U32(FLAG_BIAS | FLAG_GELU),
                    Arg::U32(nn),
                    Arg::U32(0),
                ],
                None,
            )
            .expect("launch");
            card.synchronize().unwrap();
            let mut bytes = vec![0u8; tokens * n * 4];
            out.read(&mut bytes).unwrap();
            bytes
        };
        let (all, some) = (product(&xd, m), product(&xs, order.len()));
        for (i, &token) in order.iter().enumerate() {
            assert!(
                all[token * n * 4..(token + 1) * n * 4] == some[i * n * 4..(i + 1) * n * 4],
                "k={k} n={n} m={m}: token {token} differs at position {i} of {}",
                order.len()
            );
        }
        eprintln!("k={k} n={n} m={m}: wide = tiled bit for bit, rows invariant");
    }
}
