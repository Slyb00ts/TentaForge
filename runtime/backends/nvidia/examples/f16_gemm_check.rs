// =============================================================================
// File: f16_gemm_check.rs
// Description: Byte-for-byte check of the half-precision products (`f16_gemm_tiled`, `f16_matvec_tiled`,
//              `f16_gemm_wide`) over awkward shapes and every output stage: prints one FNV-1a hash of the whole output
//              buffer a (kernel, shape, flags, segments) case, so a run of one build can be compared with a run of
//              another (`diff`), and checks that the wide kernel's bytes equal the tiled kernel's in the same run.
//              Also checks row invariance: a token's output is the same whatever the token count, its position in the
//              batch and its neighbours.
// Example: cargo run --release -p tenta-backend-nvidia --example f16_gemm_check > hashes.txt
//          --wide 128:128:2:4:4:32 (rows:tokens:warp rows:warp tokens:stages:columns[:min blocks], several by commas)
// =============================================================================

/// The value written after `name` on the command line (`--name value`), an `Err` where it is not written.
#[cfg(any(target_os = "linux", windows))]
fn arg(name: &str) -> Result<String, ()> {
    let args: Vec<String> = std::env::args().collect();
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .ok_or(())
}

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, DeviceBuffer, Driver, ModuleMap};
    use tenta_backend_nvidia::emitter::kernels::f16_gemm::{
        F16_WIDE_TILING, F16WideTiling, FLAG_ACCUMULATE, FLAG_BIAS, FLAG_GELU, FLAG_HALF_OUT,
        f16_gemm_launch_config, f16_gemm_tiled, f16_gemm_wide, f16_gemm_wide_launch_config,
        f16_matvec_launch_config, f16_matvec_tiled, f16_tile_major_repack,
    };
    use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A finite half of magnitude below `2^e` with random sign and mantissa (subnormals and zeros included).
        fn half(&mut self, top_exponent: u16) -> u16 {
            let r = self.next();
            let exponent = ((r >> 16) % u64::from(top_exponent)) as u16;
            (((r >> 40) & 1) as u16) << 15 | exponent << 10 | (r & 0x3ff) as u16
        }
    }
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
        })
    }

    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let target = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
    };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let tiled = load(f16_gemm_tiled(target).map_err(e)?)?;
    let matvec = [
        load(f16_matvec_tiled(target, 1).map_err(e)?)?,
        load(f16_matvec_tiled(target, 2).map_err(e)?)?,
        load(f16_matvec_tiled(target, 4).map_err(e)?)?,
    ];
    let mut tilings = vec![F16_WIDE_TILING];
    for v in arg("--wide").unwrap_or_default().split(',') {
        if v.is_empty() {
            continue;
        }
        let p: Vec<u32> = v.split(':').map(str::parse).collect::<Result<_, _>>()?;
        tilings.push(F16WideTiling {
            rows: p[0],
            tokens: p[1],
            warp_rows: p[2],
            warp_tokens: p[3],
            stages: p[4],
            columns: p[5],
            blocks: p.get(6).copied().unwrap_or(0),
        });
    }
    let wide: Vec<_> = tilings
        .iter()
        .map(|t| Ok((*t, load(f16_gemm_wide(target, *t).map_err(e)?)?)))
        .collect::<Result<_, Box<dyn std::error::Error>>>()?;

    let mut rng = Rng(0x6a09_e667_f3bc_c908);
    let mut cases = 0usize;
    let mut failures = 0usize;
    // (k, n, m): the encoder's shapes, ragged rows (not a multiple of 16 or of a block), ragged tokens, k that is
    // not a multiple of 64 (the 80-bin convolution's 288), a single token, and the matrix-vector range
    for (k, n, m) in [
        (1280usize, 1280usize, 1500usize),
        (1280, 3840, 1500),
        (5120, 1280, 1500),
        (1280, 5120, 1500),
        (1280, 2560, 1500),
        (384, 1280, 3000),
        (288, 512, 3000),
        (3840, 1280, 1500),
        (512, 1536, 1500),
        (2048, 512, 1500),
        (64, 20, 1),
        (96, 48, 33),
        (160, 130, 129),
        (288, 300, 200),
        (512, 1104, 77),
        (1280, 51866, 40),
        (32, 16, 1),
        (64, 100, 7),
        (768, 300, 32),
        (1280, 1280, 17),
    ] {
        let rows: Vec<u8> = (0..n * k)
            .flat_map(|_| rng.half(16).to_le_bytes())
            .collect();
        let packed = f16_tile_major_repack(&rows, n, k);
        let w = card.alloc(packed.len())?;
        w.write(&packed)?;
        let bias = card.alloc(n * 4)?;
        bias.write(
            &(0..n)
                .flat_map(|_| ((rng.next() >> 40) as f32 / 16_777_216.0 - 0.5).to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let x: Vec<u8> = (0..m * k)
            .flat_map(|_| rng.half(17).to_le_bytes())
            .collect();
        let xd = card.alloc(x.len())?;
        xd.write(&x)?;
        // the output buffer: four planes of m x n f32, live values (an accumulating stream)
        let start: Vec<u8> = (0..4 * m * n)
            .flat_map(|_| ((rng.next() >> 40) as f32 / 1_048_576.0 - 8.0).to_le_bytes())
            .collect();
        let (kk, nn, mm) = (k as u32, n as u32, m as u32);
        let mut kernels: Vec<(
            String,
            &tenta_backend_nvidia::driver::LoadedKernel,
            LaunchConfig,
        )> = vec![(
            "tiled".into(),
            &tiled,
            f16_gemm_launch_config(kk, nn, mm).ok_or("shape")?,
        )];
        if let Some((groups, config)) = f16_matvec_launch_config(kk, nn, mm) {
            kernels.push((
                "matvec".into(),
                &matvec[groups.trailing_zeros() as usize],
                config,
            ));
        }
        for (tiling, kernel) in &wide {
            if let Some(config) = f16_gemm_wide_launch_config(tiling, kk, nn, mm) {
                kernels.push((
                    format!(
                        "wide{}x{}:{}:{}:{}:{}:{}",
                        tiling.rows,
                        tiling.tokens,
                        tiling.warp_rows,
                        tiling.warp_tokens,
                        tiling.stages,
                        tiling.columns,
                        tiling.blocks
                    ),
                    kernel,
                    config,
                ));
            }
        }
        let half_segment = (nn / 2).div_ceil(16) * 16;
        // every output stage but accumulate with half output, which the kernels do not define (the half stores
        // overwrite the f32 values other threads read)
        for flags in (0..16u32)
            .filter(|f| f & (FLAG_ACCUMULATE | FLAG_HALF_OUT) != FLAG_ACCUMULATE | FLAG_HALF_OUT)
        {
            for (seg_rows, seg_stride) in [(nn, 0), (half_segment, (m * n) as u32 + 64)] {
                if seg_rows == 0 || (seg_rows != nn && flags & FLAG_ACCUMULATE != 0) {
                    continue;
                }
                let mut first: Option<(String, Vec<u8>)> = None;
                for (name, kernel, config) in &kernels {
                    let out: DeviceBuffer = card.alloc(start.len())?;
                    out.write(&start)?;
                    kernel.launch(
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
                    )?;
                    card.synchronize()?;
                    let mut bytes = vec![0u8; start.len()];
                    out.read(&mut bytes)?;
                    let hash = fnv(&bytes);
                    println!(
                        "k={k} n={n} m={m} flags={flags:x} seg={seg_rows}/{seg_stride} {name} {hash:016x}"
                    );
                    cases += 1;
                    match &first {
                        None => first = Some((name.clone(), bytes)),
                        Some((reference, want)) => {
                            let differ = want.iter().zip(&bytes).filter(|(a, b)| a != b).count();
                            if differ != 0 {
                                failures += 1;
                                println!(
                                    "  MISMATCH {name} against {reference}: {differ} bytes differ"
                                );
                            }
                        }
                    }
                }
            }
        }
        // row invariance: tokens taken in another order, at other positions, among other neighbours and in a
        // smaller batch give each token's output bit for bit
        for (name, kernel, config) in &kernels {
            if name == "matvec" {
                continue;
            }
            let launch =
                |x: &DeviceBuffer, out: &DeviceBuffer, tokens: u32, config: &LaunchConfig| {
                    kernel.launch(
                        config,
                        &[
                            Arg::Ptr(&w),
                            Arg::Ptr(x),
                            Arg::Ptr(&bias),
                            Arg::Ptr(out),
                            Arg::U32(kk),
                            Arg::U32(nn),
                            Arg::U32(tokens),
                            Arg::U32(FLAG_BIAS | FLAG_GELU),
                            Arg::U32(nn),
                            Arg::U32(0),
                        ],
                        None,
                    )
                };
            let full = card.alloc(m * n * 4)?;
            launch(&xd, &full, mm, config)?;
            // reversed, the first token repeated in front, and only the last 61 % of the tokens
            let keep = (m * 61).div_ceil(100).max(1);
            let order: Vec<usize> = std::iter::once(0).chain((m - keep..m).rev()).collect();
            let mut shuffled = Vec::with_capacity(order.len() * k * 2);
            for &token in &order {
                shuffled.extend_from_slice(&x[token * k * 2..(token + 1) * k * 2]);
            }
            let xs = card.alloc(shuffled.len())?;
            xs.write(&shuffled)?;
            let os = card.alloc(order.len() * n * 4)?;
            let tokens = order.len() as u32;
            let config = if name == "tiled" {
                f16_gemm_launch_config(kk, nn, tokens).ok_or("shape")?
            } else {
                let tiling = wide
                    .iter()
                    .map(|(t, _)| t)
                    .find(|t| {
                        name.starts_with(&format!(
                            "wide{}x{}:{}:{}:{}:{}:{}",
                            t.rows,
                            t.tokens,
                            t.warp_rows,
                            t.warp_tokens,
                            t.stages,
                            t.columns,
                            t.blocks
                        ))
                    })
                    .ok_or("tiling")?;
                f16_gemm_wide_launch_config(tiling, kk, nn, tokens).ok_or("shape")?
            };
            launch(&xs, &os, tokens, &config)?;
            card.synchronize()?;
            let (mut a, mut b) = (vec![0u8; m * n * 4], vec![0u8; order.len() * n * 4]);
            full.read(&mut a)?;
            os.read(&mut b)?;
            let differ = order
                .iter()
                .enumerate()
                .filter(|(i, token)| {
                    a[**token * n * 4..(**token + 1) * n * 4] != b[i * n * 4..(i + 1) * n * 4]
                })
                .count();
            cases += 1;
            if differ != 0 {
                failures += 1;
                println!("  ROW-INVARIANCE {name} k={k} n={n} m={m}: {differ} tokens differ");
            }
        }
        eprintln!("k={k} n={n} m={m}: done");
    }
    println!("CASES {cases} FAILURES {failures}");
    if failures > 0 {
        return Err("bytes differ".into());
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
