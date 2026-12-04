// =============================================================================
// File: f16_matvec.rs
// Description: `f16_matvec_tiled` (one warp a 16-row tile, 1 to 32 tokens) against `f16_gemm_tiled` on the same tile-major
//              half-precision weights: every output bit for bit, with and without bias and GELU, for widths that are not a
//              whole number of either kernel's row blocks, and every token count from 1 to 32, on the card's own target
//              (sm_86 or the GB10's sm_121a: a Whisper step of 9 to 32 rows runs the two- and four-group kernels). Ignored by
//              default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID cargo test -p tenta-backend-nvidia --test f16_matvec -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::f16_gemm::{
    FLAG_ACCUMULATE, FLAG_BIAS, FLAG_GELU, FLAG_HALF_OUT, f16_gemm_launch_config,
    f16_gemm_stages_for, f16_gemm_tiled, f16_gemm_variant, f16_matvec_launch_config,
    f16_matvec_tiled, f16_tile_major_repack,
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

/// `value` rounded to the nearest `f16` (ties to even), as the bits.
fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    if abs > 0x7f80_0000 {
        return sign | 0x7e00;
    }
    if abs >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    let exponent = (abs >> 23) as i32 - 127;
    let (quotient, remainder, halfway) = if exponent < -14 {
        let mantissa = (abs & 0x7f_ffff) | 0x80_0000;
        let shift = (-exponent - 1) as u32;
        (
            mantissa >> shift,
            mantissa & ((1 << shift) - 1),
            1u32 << (shift - 1),
        )
    } else {
        (
            (((exponent + 15) as u32) << 10) | ((abs & 0x7f_ffff) >> 13),
            abs & 0x1fff,
            0x1000,
        )
    };
    let up = remainder > halfway || (remainder == halfway && quotient & 1 == 1);
    sign | (quotient + u32::from(up)) as u16
}

/// The target of the card the test runs on: the GB10 (compute capability 12.x) or sm_86.
fn target_of(card: &tenta_backend_nvidia::driver::Card) -> Target {
    if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    }
}

#[test]
#[ignore = "opens card 0"]
fn the_matvec_is_the_tiled_products_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let target = target_of(&card);
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let tiled = load(f16_gemm_tiled(target).unwrap());
    let matvec = [
        load(f16_matvec_tiled(target, 1).unwrap()),
        load(f16_matvec_tiled(target, 2).unwrap()),
        load(f16_matvec_tiled(target, 4).unwrap()),
    ];
    let mut rng = Rng(0x3c6e_f372_fe94_f82b);
    for (k, n) in [
        (32usize, 16usize),
        (64, 20),
        (160, 48),
        (288, 130),
        (512, 1104),
        (768, 300),
        (1280, 1280),
        (2560, 5120),
        (1280, 51866),
    ] {
        let rows: Vec<u8> = (0..n * k)
            .flat_map(|_| half_bits(rng.unit(0.2)).to_le_bytes())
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
        for m in 1usize..=32 {
            let x: Vec<u8> = (0..m * k)
                .flat_map(|_| half_bits(rng.unit(3.0)).to_le_bytes())
                .collect();
            let xd = card.alloc(x.len()).unwrap();
            xd.write(&x).unwrap();
            for flags in [0, FLAG_BIAS, FLAG_BIAS | FLAG_GELU, FLAG_GELU] {
                let (want, got) = (
                    card.alloc(m * n * 4).unwrap(),
                    card.alloc(m * n * 4).unwrap(),
                );
                want.fill(0xff).unwrap();
                got.fill(0x7f).unwrap();
                let (kk, nn, mm) = (k as u32, n as u32, m as u32);
                let args = |out| {
                    [
                        Arg::Ptr(&w),
                        Arg::Ptr(&xd),
                        Arg::Ptr(&bias),
                        Arg::Ptr(out),
                        Arg::U32(kk),
                        Arg::U32(nn),
                        Arg::U32(mm),
                        Arg::U32(flags),
                        Arg::U32(nn),
                        Arg::U32(0),
                    ]
                };
                let g = f16_gemm_launch_config(kk, nn, mm).expect("shape");
                tiled.launch(&g, &args(&want), None).expect("launch tiled");
                let (groups, g) = f16_matvec_launch_config(kk, nn, mm).expect("shape");
                matvec[groups.trailing_zeros() as usize]
                    .launch(&g, &args(&got), None)
                    .expect("launch matvec");
                card.synchronize().unwrap();
                let read = |buffer: &tenta_backend_nvidia::driver::DeviceBuffer| {
                    let mut bytes = vec![0u8; m * n * 4];
                    buffer.read(&mut bytes).unwrap();
                    bytes
                };
                let (want, got) = (read(&want), read(&got));
                let differ = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                assert_eq!(differ, 0, "k={k} n={n} m={m} flags={flags}: bytes differ");
            }
        }
        eprintln!("k={k} n={n}: bit-identical for 1 to 32 tokens");
    }
}

#[test]
#[ignore = "opens card 0"]
fn the_output_stage_accumulates_rounds_to_half_and_cuts_segments() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let target = target_of(&card);
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let tiled = load(f16_gemm_tiled(target).unwrap());
    let matvec = [
        load(f16_matvec_tiled(target, 1).unwrap()),
        load(f16_matvec_tiled(target, 2).unwrap()),
        load(f16_matvec_tiled(target, 4).unwrap()),
    ];
    let mut rng = Rng(0x510e_527f_ade6_82d1);
    let f32s = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    for (k, n) in [(1280usize, 1280usize), (512, 1104), (64, 48)] {
        let rows: Vec<u8> = (0..n * k)
            .flat_map(|_| half_bits(rng.unit(0.2)).to_le_bytes())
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
        for m in [1usize, 3, 8, 9, 17, 32, 40] {
            let x: Vec<u8> = (0..m * k)
                .flat_map(|_| half_bits(rng.unit(3.0)).to_le_bytes())
                .collect();
            let xd = card.alloc(x.len()).unwrap();
            xd.write(&x).unwrap();
            let (kk, nn, mm) = (k as u32, n as u32, m as u32);
            let launch =
                |function: &tenta_backend_nvidia::driver::LoadedKernel,
                 config: &tenta_backend_nvidia::kernel::LaunchConfig,
                 flags: u32,
                 segment_rows: u32,
                 segment_stride: u32,
                 out: &tenta_backend_nvidia::driver::DeviceBuffer| {
                    function
                        .launch(
                            config,
                            &[
                                Arg::Ptr(&w),
                                Arg::Ptr(&xd),
                                Arg::Ptr(&bias),
                                Arg::Ptr(out),
                                Arg::U32(kk),
                                Arg::U32(nn),
                                Arg::U32(mm),
                                Arg::U32(flags),
                                Arg::U32(segment_rows),
                                Arg::U32(segment_stride),
                            ],
                            None,
                        )
                        .expect("launch");
                };
            // both kernels where both take the token count
            let tiled_config = f16_gemm_launch_config(kk, nn, mm).expect("shape");
            let mut kernels = vec![(&tiled, tiled_config)];
            if let Some((groups, config)) = f16_matvec_launch_config(kk, nn, mm) {
                kernels.push((&matvec[groups.trailing_zeros() as usize], config));
            }
            for (function, config) in kernels {
                let plain = card.alloc(m * n * 4).unwrap();
                launch(function, &config, FLAG_BIAS | FLAG_GELU, nn, 0, &plain);
                card.synchronize().unwrap();
                let mut bytes = vec![0u8; m * n * 4];
                plain.read(&mut bytes).unwrap();
                let plain = f32s(&bytes);
                // accumulate into a stream that already holds values
                let before: Vec<f32> = (0..m * n).map(|_| rng.unit(5.0)).collect();
                let stream = card.alloc(m * n * 4).unwrap();
                stream
                    .write(
                        &before
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    )
                    .unwrap();
                launch(
                    function,
                    &config,
                    FLAG_BIAS | FLAG_GELU | FLAG_ACCUMULATE,
                    nn,
                    0,
                    &stream,
                );
                // half output
                let halves = card.alloc(m * n * 2).unwrap();
                halves.fill(0xff).unwrap();
                launch(
                    function,
                    &config,
                    FLAG_BIAS | FLAG_GELU | FLAG_HALF_OUT,
                    nn,
                    0,
                    &halves,
                );
                // two segments of n / 2 rows, 64 values apart past the matrix
                let (segment_rows, segment_stride) = (nn / 2, mm * (nn / 2) + 64);
                let segments = card.alloc(2 * segment_stride as usize * 4).unwrap();
                segments.fill(0xff).unwrap();
                launch(
                    function,
                    &config,
                    FLAG_BIAS | FLAG_GELU,
                    segment_rows,
                    segment_stride,
                    &segments,
                );
                card.synchronize().unwrap();
                let mut bytes = vec![0u8; m * n * 4];
                stream.read(&mut bytes).unwrap();
                for (i, got) in f32s(&bytes).iter().enumerate() {
                    let want = before[i] + plain[i];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "k={k} n={n} m={m} accumulate {i}"
                    );
                }
                let mut bytes = vec![0u8; m * n * 2];
                halves.read(&mut bytes).unwrap();
                for (i, c) in bytes.as_chunks::<2>().0.iter().enumerate() {
                    assert_eq!(
                        u16::from_le_bytes(*c),
                        half_bits(plain[i]),
                        "k={k} n={n} m={m} half {i}"
                    );
                }
                let mut bytes = vec![0u8; 2 * segment_stride as usize * 4];
                segments.read(&mut bytes).unwrap();
                let out = f32s(&bytes);
                let (sr, ss) = (segment_rows as usize, segment_stride as usize);
                for segment in 0..2 {
                    for t in 0..m {
                        for c in 0..sr {
                            assert_eq!(
                                out[segment * ss + t * sr + c].to_bits(),
                                plain[t * n + segment * sr + c].to_bits(),
                                "k={k} n={n} m={m} segment {segment} token {t} column {c}"
                            );
                        }
                    }
                }
            }
        }
        eprintln!("k={k} n={n}: accumulate, half output and segments as documented");
    }
}

#[test]
#[ignore = "opens card 0"]
fn the_two_stage_product_is_the_three_stage_products_bits_with_every_output_stage() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let target = target_of(&card);
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let three = load(f16_gemm_tiled(target).unwrap());
    let (stages, blocks) = f16_gemm_stages_for((8, 6));
    let two = load(f16_gemm_variant(target, stages, blocks).unwrap());
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for (k, n, m) in [
        (1280usize, 1280usize, 1500usize),
        (512, 1104, 77),
        (96, 48, 1),
        (2560, 5120, 130),
    ] {
        let rows: Vec<u8> = (0..n * k)
            .flat_map(|_| half_bits(rng.unit(0.2)).to_le_bytes())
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
            .flat_map(|_| half_bits(rng.unit(3.0)).to_le_bytes())
            .collect();
        let xd = card.alloc(x.len()).unwrap();
        xd.write(&x).unwrap();
        let start: Vec<u8> = (0..m * n)
            .flat_map(|_| rng.unit(5.0).to_le_bytes())
            .collect();
        let (kk, nn, mm) = (k as u32, n as u32, m as u32);
        let g = f16_gemm_launch_config(kk, nn, mm).expect("shape");
        // a plain product, a segmented one (rows split in two planes) and an accumulating one over live values
        for (flags, seg_rows, seg_stride) in [
            (FLAG_BIAS | FLAG_GELU | FLAG_HALF_OUT, nn, 0),
            (FLAG_BIAS, nn / 2 / 16 * 16, (m * n) as u32),
            (FLAG_ACCUMULATE | FLAG_BIAS, nn, 0),
        ] {
            let mut results = Vec::new();
            for kernel in [&three, &two] {
                let out = card.alloc(4 * m * n * 4).unwrap();
                out.write(&[start.clone(), start.clone(), start.clone(), start.clone()].concat())
                    .unwrap();
                kernel
                    .launch(
                        &g,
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
                let mut bytes = vec![0u8; 4 * m * n * 4];
                out.read(&mut bytes).unwrap();
                results.push(bytes);
            }
            assert!(
                results[0] == results[1],
                "k={k} n={n} m={m} flags={flags}: the two-stage product's bits differ"
            );
        }
        eprintln!("k={k} n={n} m={m}: two stages and three agree bit for bit");
    }
}
