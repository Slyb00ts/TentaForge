// =============================================================================
// File: f16_gemm_bench.rs
// Description: Times `f16_gemm_tiled` and `f16_gemm_wide` on the Whisper encoder's product shapes (1,500 tokens against
//              1,280 / 2,560 / 3,840 / 5,120 wide weights) for the output stages the encoder uses, and prints a hash of
//              every output so two kernels (or two builds of one) can be compared bit for bit.
// Example: cargo run --release -p tenta-backend-nvidia --example f16_gemm_bench
//          --variants 3:0,2:3 (tiled stages:min blocks), --wide 128:128:2:4:4:32 (rows:tokens:warp rows:warp tokens:
//          stages:columns[:min blocks], several separated by commas; --dump <dir> writes their PTX), --shapes 1280x1280,5120x1280 (k x n), --ptx <file> (an f16_gemm_tiled of another build), --flags half,accumulate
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
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
    use tenta_backend_nvidia::emitter::kernels::f16_gemm::{
        F16WideTiling, FLAG_ACCUMULATE, FLAG_BIAS, FLAG_GELU, FLAG_HALF_OUT,
        f16_gemm_launch_config, f16_gemm_variant, f16_gemm_wide, f16_gemm_wide_launch_config,
        f16_tile_major_repack,
    };
    use tenta_backend_nvidia::kernel::Target;

    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let map = ModuleMap::new();
    let target = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let spec = arg("--variants").unwrap_or_else(|_| "3:0".into());
    enum Kernel {
        Loaded(std::sync::Arc<tenta_backend_nvidia::driver::LoadedKernel>),
        Raw(tenta_backend_nvidia::driver::Function),
    }
    impl Kernel {
        fn launch(
            &self,
            g: &tenta_backend_nvidia::kernel::LaunchConfig,
            args: &[Arg<'_>],
        ) -> Result<(), Box<dyn std::error::Error>> {
            match self {
                Self::Loaded(k) => k.launch(g, args, None)?,
                Self::Raw(f) => f.launch(g.grid, g.block, g.dynamic_shared_bytes, args, None)?,
            }
            Ok(())
        }
    }
    let mut variants = Vec::new();
    let mut modules = Vec::new();
    // an f16_gemm_tiled from another build: --ptx <file>, launched as the tiled kernel
    if let Ok(file) = arg("--ptx") {
        let module = card.load_ptx(&std::fs::read_to_string(&file)?)?;
        let function = module.function("f16_gemm_tiled")?;
        modules.push(module);
        variants.push(("ptx".to_string(), Kernel::Raw(function), None));
    }
    for v in spec.split(',') {
        let (a, b) = v.split_once(':').ok_or("variant stages:minctas")?;
        let kernel =
            f16_gemm_variant(target, a.parse()?, b.parse()?).map_err(|e| format!("{e:?}"))?;
        if let Ok(dir) = arg("--dump") {
            std::fs::write(
                format!("{dir}/f16_gemm_tiled_{}.ptx", v.replace(':', "_")),
                kernel.image.text(),
            )?;
        }
        variants.push((
            v.to_string(),
            Kernel::Loaded(map.load(&card, &kernel.descriptor, &kernel.image)?),
            None,
        ));
    }
    for v in arg("--wide").unwrap_or_default().split(',') {
        if v.is_empty() {
            continue;
        }
        let p: Vec<u32> = v.split(':').map(str::parse).collect::<Result<_, _>>()?;
        let (blocks, p) = if p.len() == 7 {
            (p[6], &p[..6])
        } else {
            (0, &p[..])
        };
        let [rows, tokens, warp_rows, warp_tokens, stages, columns] = p[..] else {
            return Err("--wide rows:tokens:warp rows:warp tokens:stages:columns[:blocks]".into());
        };
        let tiling = F16WideTiling {
            rows,
            tokens,
            warp_rows,
            warp_tokens,
            stages,
            columns,
            blocks,
        };
        let kernel = f16_gemm_wide(target, tiling).map_err(|e| format!("{e:?}"))?;
        if let Ok(dir) = arg("--dump") {
            std::fs::write(
                format!("{dir}/f16_gemm_wide_{}.ptx", v.replace(':', "_")),
                kernel.image.text(),
            )?;
        }
        variants.push((
            format!("w{v}"),
            Kernel::Loaded(map.load(&card, &kernel.descriptor, &kernel.image)?),
            Some(tiling),
        ));
    }
    let shapes: Vec<(usize, usize)> = arg("--shapes")
        .unwrap_or_else(|_| "1280x1280,5120x1280,1280x5120,1280x3840,1280x2560".into())
        .split(',')
        .map(|s| {
            let (k, n) = s.split_once('x').expect("k x n");
            (k.parse().expect("k"), n.parse().expect("n"))
        })
        .collect();
    let wanted_flags = arg("--flags").ok();
    let m: usize = arg("--m").map_or(1500, |v| v.parse().expect("m"));
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // a finite half of magnitude [0.5, 2): sign, exponent 0x0e..0x0f, random mantissa
    let half = move |next: &mut dyn FnMut() -> u64| -> u16 {
        let r = next();
        (((r >> 20) & 1) as u16) << 15 | (0x0e + ((r >> 8) & 1) as u16) << 10 | (r & 0x3ff) as u16
    };
    for (k, n) in shapes {
        let rows: Vec<u8> = (0..n * k)
            .flat_map(|_| half(&mut next).to_le_bytes())
            .collect();
        let packed = f16_tile_major_repack(&rows, n, k);
        let w = card.alloc(packed.len())?;
        w.write(&packed)?;
        let bias = card.alloc(n * 4)?;
        bias.write(&vec![0x3du8; n * 4])?;
        let x: Vec<u8> = (0..m * k)
            .flat_map(|_| half(&mut next).to_le_bytes())
            .collect();
        let xd = card.alloc(x.len())?;
        xd.write(&x)?;
        for (name, flags) in [
            ("half", FLAG_HALF_OUT),
            ("bias+half", FLAG_BIAS | FLAG_HALF_OUT),
            ("gelu+half", FLAG_GELU | FLAG_HALF_OUT),
            ("accumulate", FLAG_ACCUMULATE),
            ("f32", 0),
        ] {
            if wanted_flags
                .as_deref()
                .is_some_and(|w| !w.split(',').any(|f| f == name))
            {
                continue;
            }
            let out = card.alloc(m * n * 4)?;
            out.fill(0)?;
            let (kk, nn, mm) = (k as u32, n as u32, m as u32);
            let tiled_config = f16_gemm_launch_config(kk, nn, mm).expect("shape");
            let config = |tiling: &Option<F16WideTiling>| {
                tiling.as_ref().map_or(tiled_config, |t| {
                    f16_gemm_wide_launch_config(t, kk, nn, mm).expect("shape")
                })
            };
            let args = [
                Arg::Ptr(&w),
                Arg::Ptr(&xd),
                Arg::Ptr(&bias),
                Arg::Ptr(&out),
                Arg::U32(kk),
                Arg::U32(nn),
                Arg::U32(mm),
                Arg::U32(flags),
                Arg::U32(nn),
                Arg::U32(0),
            ];
            let mut best = vec![f64::MAX; variants.len()];
            let mut hashes = Vec::new();
            for (_, tiled, tiling) in &variants {
                out.fill(0)?;
                tiled.launch(&config(tiling), &args)?;
                card.synchronize()?;
                let mut bytes = vec![0u8; m * n * 4];
                out.read(&mut bytes)?;
                hashes.push(bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
                    (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
                }));
            }
            for _ in 0..20 {
                for (i, (_, tiled, tiling)) in variants.iter().enumerate() {
                    let g = config(tiling);
                    let t = Instant::now();
                    for _ in 0..40 {
                        tiled.launch(&g, &args)?;
                    }
                    card.synchronize()?;
                    best[i] = best[i].min(t.elapsed().as_secs_f64() / 40.0);
                }
            }
            let flop = 2.0 * m as f64 * n as f64 * k as f64;
            let mut line = format!("k={k:5} n={n:5} {name:10}");
            for (i, (v, _, _)) in variants.iter().enumerate() {
                line += &format!(
                    " | {v} {:6.1} us {:4.1} TF {:08x}",
                    best[i] * 1e6,
                    flop / best[i] / 1e12,
                    hashes[i] as u32
                );
            }
            println!("{line}");
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
