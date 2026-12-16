// =============================================================================
// File: bf16_split.rs
// Description: `bf16_gemm_split` and `bf16_sum_splits` (the BF16 matrix product of few rows, the contraction in eight
//              runs summed in order): the values against an `f64` reference over the BF16-rounded inputs within the
//              accumulation's rounding, and a token's row the same bits at every token count and position. Ignored by
//              default (a GPU process on card 0); run by name with `--ignored`.
// Example: cargo test -p tenta-backend-nvidia --test bf16_split -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::bf16_gemm::{
    SPLITS, bf16_gemm_split, bf16_sum_splits, bf16_tile_major_repack, f32_to_bf16_bits,
    launch_config_split, round_rows_bf16, round_rows_launch_config,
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
    fn unit(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn bf16_value(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

#[test]
#[ignore = "opens card 0"]
fn a_split_product_is_its_values_and_a_rows_bits_do_not_depend_on_the_batch() {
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
    let (split, sum, round) = (
        load(bf16_gemm_split(target).unwrap()),
        load(bf16_sum_splits(target).unwrap()),
        load(round_rows_bf16(target).unwrap()),
    );
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for (k, n) in [(512usize, 16usize), (5120, 48), (1024, 80), (5120, 96)] {
        let weights: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16_bits(rng.unit(0.2)))
            .collect();
        let w = card.alloc(n * k * 2).unwrap();
        w.write(&bf16_tile_major_repack(
            &weights
                .iter()
                .flat_map(|b| b.to_le_bytes())
                .collect::<Vec<u8>>(),
            n,
            k,
        ))
        .unwrap();
        let tokens = 70usize;
        let x: Vec<f32> = (0..tokens * k).map(|_| rng.unit(3.0)).collect();
        let rounded: Vec<u16> = x.iter().map(|v| f32_to_bf16_bits(*v)).collect();
        let run = |first: usize, m: usize| -> Vec<f32> {
            let xd = card.alloc(m * k * 4).unwrap();
            xd.write(
                &x[first * k..(first + m) * k]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
            let xh = card.alloc(m * k * 2).unwrap();
            let pairs = (m * k / 2) as u32;
            round
                .launch(
                    &round_rows_launch_config(pairs).unwrap(),
                    &[Arg::Ptr(&xd), Arg::Ptr(&xh), Arg::U32(pairs)],
                    None,
                )
                .unwrap();
            let parts = card.alloc(SPLITS as usize * m * n * 4).unwrap();
            let out = card.alloc(m * n * 4).unwrap();
            let (kk, nn, mm) = (k as u32, n as u32, m as u32);
            split
                .launch(
                    &launch_config_split(kk, nn, mm).expect("shape"),
                    &[
                        Arg::Ptr(&w),
                        Arg::Ptr(&xh),
                        Arg::Ptr(&parts),
                        Arg::U32(kk),
                        Arg::U32(nn),
                        Arg::U32(mm),
                    ],
                    None,
                )
                .unwrap();
            let count = mm * nn;
            sum.launch(
                &tenta_backend_nvidia::kernel::LaunchConfig {
                    grid: [count.div_ceil(256), 1, 1],
                    block: [256, 1, 1],
                    dynamic_shared_bytes: 0,
                },
                &[Arg::Ptr(&parts), Arg::Ptr(&out), Arg::U32(count)],
                None,
            )
            .unwrap();
            card.synchronize().unwrap();
            let mut bytes = vec![0u8; m * n * 4];
            out.read(&mut bytes).unwrap();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let whole = run(0, tokens);
        for t in 0..tokens {
            for r in 0..n {
                let (mut acc, mut mag) = (0.0f64, 0.0f64);
                for c in 0..k {
                    let term = bf16_value(rounded[t * k + c]) * bf16_value(weights[r * k + c]);
                    acc += term;
                    mag += term.abs();
                }
                let got = f64::from(whole[t * n + r]);
                assert!(
                    (got - acc).abs() <= 1e-5 * mag + 1e-30,
                    "k={k} n={n} token {t} row {r}: {got} vs {acc}"
                );
            }
        }
        for (first, m) in [(0usize, 1usize), (33, 1), (17, 8), (9, 33), (6, 64)] {
            let part = run(first, m);
            assert_eq!(
                part.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                whole[first * n..(first + m) * n]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "k={k} n={n} tokens {first}..{}",
                first + m
            );
        }
    }
}
