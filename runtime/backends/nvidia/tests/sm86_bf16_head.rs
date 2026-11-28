// =============================================================================
// File: sm86_bf16_head.rs
// Description: `bf16_gemm_g4` over activations rounded once by `round_rows_bf16` (the vocabulary head of many
//              rows) against `bf16_gemm` (the activations rounded in every warp): every output bit for bit, for
//              1 to 64 tokens, widths that are not a whole number of either kernel's row blocks, the hidden width
//              of the 27B, and activations holding zeros, huge values, subnormals, infinities and NaNs. Ignored by
//              default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID cargo test -p tenta-backend-nvidia --test sm86_bf16_head -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::bf16_gemm::{
    bf16_gemm, bf16_gemm_grouped, f32_to_bf16_bits, launch_config, launch_config_grouped,
    round_rows_bf16, round_rows_launch_config,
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

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
#[ignore = "opens card 0"]
fn the_grouped_head_is_the_head_products_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    assert_eq!(card.info().compute_capability, (8, 6));
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let (plain, grouped, round) = (
        load(bf16_gemm(Target::Sm86).unwrap()),
        load(bf16_gemm_grouped(Target::Sm86).unwrap()),
        load(round_rows_bf16(Target::Sm86).unwrap()),
    );
    let mut rng = Rng(0x6a09_e667_f3bc_c908);
    let specials = [
        0.0,
        -0.0,
        1e30,
        -3e38,
        1e-40,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x3f80_8000),
        f32::from_bits(0x3f81_8000),
    ];
    for (k, n) in [
        (64usize, 16usize),
        (512, 1104),
        (5120, 4160),
        (1024, 129 * 16),
    ] {
        let weights: Vec<u8> = (0..n * k)
            .flat_map(|_| f32_to_bf16_bits(rng.unit(0.2)).to_le_bytes())
            .collect();
        let w = card.alloc(weights.len()).unwrap();
        w.write(&weights).unwrap();
        for m in [1usize, 7, 8, 9, 16, 17, 24, 25, 31, 32, 33, 64] {
            let mut x: Vec<f32> = (0..m * k).map(|_| rng.unit(3.0)).collect();
            for (i, value) in x.iter_mut().enumerate() {
                if rng.next().is_multiple_of(97) {
                    *value = specials[i % specials.len()];
                }
            }
            let xd = card.alloc(m * k * 4).unwrap();
            xd.write(&bytes_of(&x)).unwrap();
            let xh = card.alloc(m * k * 2).unwrap();
            let (want, got) = (
                card.alloc(m * n * 4).unwrap(),
                card.alloc(m * n * 4).unwrap(),
            );
            want.fill(0xff).unwrap();
            got.fill(0x7f).unwrap();
            let (kk, nn, mm) = (k as u32, n as u32, m as u32);
            plain
                .launch(
                    &launch_config(kk, nn, mm).expect("shape"),
                    &[
                        Arg::Ptr(&w),
                        Arg::Ptr(&xd),
                        Arg::Ptr(&want),
                        Arg::U32(kk),
                        Arg::U32(nn),
                        Arg::U32(mm),
                    ],
                    None,
                )
                .expect("launch");
            let pairs = mm * kk / 2;
            round
                .launch(
                    &round_rows_launch_config(pairs).expect("shape"),
                    &[Arg::Ptr(&xd), Arg::Ptr(&xh), Arg::U32(pairs)],
                    None,
                )
                .expect("launch");
            grouped
                .launch(
                    &launch_config_grouped(kk, nn, mm).expect("shape"),
                    &[
                        Arg::Ptr(&w),
                        Arg::Ptr(&xh),
                        Arg::Ptr(&got),
                        Arg::U32(kk),
                        Arg::U32(nn),
                        Arg::U32(mm),
                    ],
                    None,
                )
                .expect("launch");
            card.synchronize().unwrap();
            let read = |buffer: &tenta_backend_nvidia::driver::DeviceBuffer| {
                let mut bytes = vec![0u8; m * n * 4];
                buffer.read(&mut bytes).unwrap();
                bytes
            };
            let (want, got) = (read(&want), read(&got));
            let differ = want
                .as_chunks::<4>()
                .0
                .iter()
                .zip(got.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differ, 0, "k={k} n={n} m={m}: outputs differ");
            let nan = want
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|c| f32::from_le_bytes(**c).is_nan())
                .count();
            eprintln!(
                "k={k} n={n} m={m}: {} outputs bit-identical ({nan} NaN)",
                m * n
            );
        }
    }
}
