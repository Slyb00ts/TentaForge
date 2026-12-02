// =============================================================================
// File: graph_conv_mma_check.rs
// Description: Runs the tensor-core Conv (`graph_conv_mma_f16x3`) on the card over the shapes of the served vision models and
//              holds it to its definition: every output within a few units of the exact `f32` kernel's own error against the
//              exact (binary64) sum of the original operands, each image of a batch bit-equal to the same image run alone,
//              and its time against the exact-f32 kernel of the same shape. Diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example graph_conv_mma_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer as Buffer, Driver, Function},
        emitter::kernels::graph_conv_mma as mma,
        emitter::kernels::graph_program as g,
        kernel::{LaunchConfig, Target},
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
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }
    let target = Target::Sm86;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let (_m0, conv) = load(g::conv_f32(target, None, &[]).map_err(e)?)?;
    let (_m1, conv_pw) =
        load(g::conv_pointwise_f32(target, g::PointwiseTile::Wide, None, &[]).map_err(e)?)?;
    let (_m2, conv_x3) = load(g::conv_direct3_f32(target, None, &[]).map_err(e)?)?;
    let (_m3, conv_dn) = load(g::conv_dense_f32(target, None, &[]).map_err(e)?)?;
    let (_m4, kernel) = load(
        mma::conv_mma(
            target,
            mma::ConvMmaOperands::HalfPair,
            mma::ConvMmaTile::Wide,
            None,
            &[],
        )
        .map_err(e)?,
    )?;
    let up = |bytes: &[u8]| -> Result<Buffer, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let bytes_of = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let down = |b: &Buffer, len: usize| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut out = vec![0u8; len * 4];
        b.read(&mut out)?;
        Ok(out
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    };
    let time =
        |f: &Function, cfg: &LaunchConfig, a: &[Arg]| -> Result<f64, Box<dyn std::error::Error>> {
            f.launch(cfg.grid, cfg.block, 0, a, None)?;
            card.synchronize()?;
            let t = Instant::now();
            for _ in 0..50 {
                f.launch(cfg.grid, cfg.block, 0, a, None)?;
            }
            card.synchronize()?;
            Ok(t.elapsed().as_secs_f64() / 50.0 * 1e6)
        };
    // name, n, c, h, w, m, kernel, pads (top, left, bottom, right), strides, dilations, bias
    #[allow(clippy::type_complexity)]
    let shapes: Vec<(
        &str,
        u64,
        u64,
        u64,
        u64,
        u64,
        [u64; 2],
        [u64; 4],
        [u64; 2],
        [u64; 2],
        bool,
    )> = vec![
        (
            "3x3 96->96 52x52",
            1,
            96,
            52,
            52,
            96,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 192->192 26x26",
            1,
            192,
            26,
            26,
            192,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 384->384 13x13",
            1,
            384,
            13,
            13,
            384,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 s2 96->192 52x52",
            1,
            96,
            52,
            52,
            192,
            [3, 3],
            [1; 4],
            [2, 2],
            [1, 1],
            true,
        ),
        (
            "3x3 48->96 s2 104x104",
            1,
            48,
            104,
            104,
            96,
            [3, 3],
            [1; 4],
            [2, 2],
            [1, 1],
            true,
        ),
        (
            "1x1 192->96 26x26",
            1,
            192,
            26,
            26,
            96,
            [1, 1],
            [0; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "1x1 96->96 52x52",
            1,
            96,
            52,
            52,
            96,
            [1, 1],
            [0; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "1x1 384->192 13x13 nobias",
            1,
            384,
            13,
            13,
            192,
            [1, 1],
            [0; 4],
            [1, 1],
            [1, 1],
            false,
        ),
        (
            "3x3 12->48 208x208 (stem)",
            1,
            12,
            208,
            208,
            48,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 3->16 s2 odd 97x61",
            1,
            3,
            97,
            61,
            16,
            [3, 3],
            [1; 4],
            [2, 2],
            [1, 1],
            true,
        ),
        (
            "3x3 24->40 dilated 2",
            1,
            24,
            33,
            35,
            40,
            [3, 3],
            [2; 4],
            [1, 1],
            [2, 2],
            true,
        ),
        (
            "5x5 17->33",
            1,
            17,
            20,
            23,
            33,
            [5, 5],
            [2; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 64->64 batch 4 80x80",
            4,
            64,
            80,
            80,
            64,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 32->32 8x8 (1 tile)",
            1,
            32,
            8,
            8,
            32,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 64->64 14x14 (4 tiles)",
            1,
            64,
            14,
            14,
            64,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 128->128 7x7 (2 tiles)",
            1,
            128,
            7,
            7,
            128,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 96->96 26x26 (22 tiles)",
            1,
            96,
            26,
            26,
            96,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "5x5 17->33 40x46 (29 tiles)",
            1,
            17,
            40,
            46,
            33,
            [5, 5],
            [2; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "3x3 16->16 40x40 (25 tiles)",
            1,
            16,
            40,
            40,
            16,
            [3, 3],
            [1; 4],
            [1, 1],
            [1, 1],
            true,
        ),
        (
            "5x5 17->33 20x23 (8 tiles)",
            1,
            17,
            20,
            23,
            33,
            [5, 5],
            [2; 4],
            [1, 1],
            [1, 1],
            true,
        ),
    ];
    let mut failures = 0usize;
    for (name, n, c, h, w, m, k, pads, strides, dil, bias) in &shapes {
        let ho = (h + pads[0] + pads[2] - dil[0] * (k[0] - 1) - 1) / strides[0] + 1;
        let wo = (w + pads[1] + pads[3] - dil[1] * (k[1] - 1) - 1) / strides[1] + 1;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + m));
        let x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
        let wt: Vec<f32> = (0..m * c * k[0] * k[1]).map(|_| rng.unit() * 0.2).collect();
        let b: Vec<f32> = (0..*m).map(|_| rng.unit()).collect();
        let words_for = |total: u64| {
            [
                *c,
                *h,
                *w,
                *m,
                *c,
                *m,
                k[0],
                k[1],
                ho,
                wo,
                pads[0],
                pads[1],
                strides[0],
                strides[1],
                u64::from(*bias),
                total,
                dil[0],
                dil[1],
            ]
        };
        let mma_cfg = |total: u64| LaunchConfig {
            grid: [
                (mma::conv_mma_threads(total, *m, mma::ConvMmaTile::Wide)
                    / u64::from(mma::CONV_MMA_BLOCK)) as u32,
                1,
                1,
            ],
            block: [mma::CONV_MMA_BLOCK, 1, 1],
            dynamic_shared_bytes: 0,
        };
        let run = |function: &Function,
                   cfg: &LaunchConfig,
                   n_run: u64,
                   x_run: &[f32]|
         -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let total = n_run * m * ho * wo;
            let (xb, wb, bb) = (
                up(&bytes_of(x_run))?,
                up(&bytes_of(&wt))?,
                up(&bytes_of(&b))?,
            );
            let out = card.alloc(total as usize * 4)?;
            let mut a = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
            a.extend(words_for(total).iter().map(|v| Arg::U32(*v as u32)));
            function.launch(cfg.grid, cfg.block, 0, &a, None)?;
            card.synchronize()?;
            down(&out, total as usize)
        };
        let total = n * m * ho * wo;
        let variant = g::conv_variant_dilated(1, *k, *pads, *strides, *dil, *c, *m);
        let f32_function = match variant {
            g::ConvVariant::General | g::ConvVariant::Depthwise => &conv,
            g::ConvVariant::Pointwise => &conv_pw,
            g::ConvVariant::Dense => &conv_dn,
            g::ConvVariant::Direct3 => &conv_x3,
        };
        let f32_cfg = g::launch_config(g::conv_threads(variant, total, *m))?;
        let got = run(&kernel, &mma_cfg(total), *n, &x)?;
        let exact_f32 = run(f32_function, &f32_cfg, *n, &x)?;
        // the exact (binary64) sum of the original operands
        let (cg, hh, ww) = (*c as usize, *h as usize, *w as usize);
        let (mut worst_mma, mut worst_f32, mut bad) = (0f64, 0f64, 0usize);
        let mut errors = Vec::new();
        for ni in 0..*n as usize {
            for mi in 0..*m as usize {
                for oy in 0..ho as usize {
                    for ox in 0..wo as usize {
                        let mut sum = if *bias { f64::from(b[mi]) } else { 0.0 };
                        for ci in 0..cg {
                            for i in 0..k[0] as usize {
                                for j in 0..k[1] as usize {
                                    let iy = (oy * strides[0] as usize + i * dil[0] as usize)
                                        as i64
                                        - pads[0] as i64;
                                    let ix = (ox * strides[1] as usize + j * dil[1] as usize)
                                        as i64
                                        - pads[1] as i64;
                                    if iy < 0 || ix < 0 || iy >= hh as i64 || ix >= ww as i64 {
                                        continue;
                                    }
                                    sum += f64::from(
                                        x[((ni * cg + ci) * hh + iy as usize) * ww + ix as usize],
                                    ) * f64::from(
                                        wt[((mi * cg + ci) * k[0] as usize + i) * k[1] as usize
                                            + j],
                                    );
                                }
                            }
                        }
                        let at = ((ni * *m as usize + mi) * ho as usize + oy) * wo as usize + ox;
                        let (e_mma, e_f32) = (
                            (f64::from(got[at]) - sum).abs(),
                            (f64::from(exact_f32[at]) - sum).abs(),
                        );
                        worst_mma = worst_mma.max(e_mma);
                        worst_f32 = worst_f32.max(e_f32);
                        errors.push((e_mma, e_f32, sum.abs()));
                    }
                }
            }
        }
        // the tensor unit adds with truncation inside a 16-step: within a small multiple of the exact kernel's worst error
        for (e_mma, _, magnitude) in &errors {
            if *e_mma > 16.0 * worst_f32 + f64::from(f32::EPSILON) * magnitude {
                bad += 1;
            }
        }
        // each image of a batch is bit-equal to the same image alone
        let mut solo_equal = true;
        if *n > 1 {
            let per = (*c * h * w) as usize;
            let image = (*m * ho * wo) as usize;
            for which in [0, *n as usize - 1] {
                let alone = run(
                    &kernel,
                    &mma_cfg(*m * ho * wo),
                    1,
                    &x[per * which..per * (which + 1)],
                )?;
                solo_equal &= alone
                    .iter()
                    .zip(&got[image * which..image * (which + 1)])
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            }
        }
        if bad > 0 || !solo_equal {
            failures += 1;
        }
        // time against the exact-f32 kernel of the same shape
        let (xb, wb, bb) = (up(&bytes_of(&x))?, up(&bytes_of(&wt))?, up(&bytes_of(&b))?);
        let out = card.alloc(total as usize * 4)?;
        let mut a = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
        a.extend(words_for(total).iter().map(|v| Arg::U32(*v as u32)));
        let us_mma = time(&kernel, &mma_cfg(total), &a)?;
        let us_f32 = time(f32_function, &f32_cfg, &a)?;
        let flops = 2.0 * total as f64 * (*c * k[0] * k[1]) as f64;
        println!(
            "{} {name}: worst_abs mma={worst_mma:.3e} f32_kernel={worst_f32:.3e} bad={bad} solo_equal={solo_equal} | mma {us_mma:.0} us ({:.0} GFLOP/s) f32 {variant:?} {us_f32:.0} us ({:.2}x)",
            if bad > 0 || !solo_equal {
                "FAIL"
            } else {
                "ok  "
            },
            flops / us_mma / 1e3,
            us_f32 / us_mma
        );
    }
    println!("failures: {failures}");
    if failures > 0 {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
