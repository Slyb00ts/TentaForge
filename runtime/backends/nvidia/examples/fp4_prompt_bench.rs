// =============================================================================
// File: fp4_prompt_bench.rs
// Description: Times the MXFP4 prompt products the engine picks (tiled, deep, wide, K = 256) against the
//              software-pipelined product in the configurations named on the command line, on random MXFP4 data;
//              every output byte of each is compared with the plain tiled kernel's (itself bit-equal to the
//              row-major reference, `gemm_wide_check`).
// Example: cargo run --release -p tenta-backend-nvidia --example fp4_prompt_bench -- 5120 17408 256 128:3:2:2 64:3:4:2
//          (a configuration is tokens:stages:ksteps:row_tiles)
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, sync::Arc, time::Instant};

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{EmitError, PtxKernel, kernels::mxfp4_gemm as g},
        kernel::{LaunchConfig, Target},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let num = |i: usize, d: u32| args.get(i).map_or(d, |s| s.parse().unwrap());
        let (k, n, m) = (num(1, 5120), num(2, 17408), num(3, 256));
        let iters: u32 = env::var("ITERS").map_or(100, |s| s.parse().unwrap());
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let mut state = 0x1357_9bdf_2468_ace0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (kk, nn, mm) = (k as usize, n as usize, m as usize);
        let w_bytes: Vec<u8> = (0..nn * kk / 2).map(|_| (next() >> 32) as u8).collect();
        let w_tm = card.alloc(w_bytes.len() + (64 << 20))?;
        w_tm.write(&g::tile_major_repack(&w_bytes, nn, kk))?;
        let w_scale = card.alloc(nn * kk / 32)?;
        w_scale.write(
            &(0..nn * kk / 32)
                .map(|_| 110 + (next() % 20) as u8)
                .collect::<Vec<_>>(),
        )?;
        let x_data = card.alloc(mm * kk / 2)?;
        x_data.write(
            &(0..mm * kk / 2)
                .map(|_| (next() >> 32) as u8)
                .collect::<Vec<_>>(),
        )?;
        let x_scale = card.alloc(mm * kk / 32)?;
        x_scale.write(
            &(0..mm * kk / 32)
                .map(|_| 110 + (next() % 20) as u8)
                .collect::<Vec<_>>(),
        )?;
        let out_bytes = mm * nn * 4;
        let flops = 2.0 * f64::from(k) * f64::from(n) * f64::from(m);
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let launch_of = |function: &Function, launch: &LaunchConfig, out: &DeviceBuffer| {
            function.launch(
                launch.grid,
                launch.block,
                launch.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&w_tm),
                    Arg::Ptr(&w_scale),
                    Arg::Ptr(&x_data),
                    Arg::Ptr(&x_scale),
                    Arg::Ptr(out),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m),
                ],
                None,
            )
        };
        let run = |function: &Function, launch: &LaunchConfig| -> R<Vec<u8>> {
            let out = card.alloc(out_bytes)?;
            out.fill(0xee)?;
            launch_of(function, launch, &out)?;
            card.synchronize()?;
            let mut host = vec![0u8; out_bytes];
            out.read(&mut host)?;
            Ok(host)
        };
        let time = |function: &Function, launch: &LaunchConfig| -> R<f64> {
            let out = card.alloc(out_bytes)?;
            for _ in 0..5 {
                launch_of(function, launch, &out)?;
            }
            card.synchronize()?;
            let started = Instant::now();
            for _ in 0..iters {
                launch_of(function, launch, &out)?;
            }
            card.synchronize()?;
            Ok(started.elapsed().as_secs_f64() * 1e6 / f64::from(iters))
        };
        let (_m0, tiled) = load(g::mxfp4_w4a4_gemm_tiled(Target::Sm121a))?;
        let tiled_launch = g::launch_config_tiled(k, n, m).map_err(|x| format!("{x:?}"))?;
        let reference = run(&tiled, &tiled_launch)?;
        let report = |name: &str, function: &Function, launch: &LaunchConfig| -> R<()> {
            let got = run(function, launch)?;
            let differing = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
            let us = time(function, launch)?;
            let attributes = function.attributes()?;
            println!(
                "{name:<28} {differing} differing bytes; {us:8.1} us {:7.1} TFLOP/s ({} registers, {} local)",
                flops / us / 1e6,
                attributes.registers,
                attributes.local_bytes
            );
            Ok(())
        };
        println!("K {k} N {n} M {m}");
        report("tiled", &tiled, &tiled_launch)?;
        if let Ok(launch) = g::launch_config_tiled_deep(k, n, m, false) {
            let (_m, f) = load(g::mxfp4_w4a4_gemm_tiled_deep(Target::Sm121a))?;
            report("deep", &f, &launch)?;
        }
        if let Ok(launch) = g::launch_config_tiled_wide(k, n, m, false) {
            let (_m, f) = load(g::mxfp4_w4a4_gemm_tiled_wide(Target::Sm121a))?;
            report("wide", &f, &launch)?;
        }
        if let Ok(launch) = g::launch_config_tiled_k256(k, n, m) {
            let (_m, f) = load(g::mxfp4_w4a4_gemm_tiled_k256(Target::Sm121a))?;
            report("k256", &f, &launch)?;
        }
        for spec in args.iter().skip(4) {
            let p: Vec<u32> = spec.split(':').map(|s| s.parse().unwrap()).collect();
            let (tokens, stages, ksteps, rows) = (p[0], p[1], p[2], p[3]);
            let Ok(launch) = g::launch_config_pipelined(k, n, m, tokens, stages, ksteps) else {
                println!("{spec}: shape refused");
                continue;
            };
            match load(g::mxfp4_w4a4_gemm_pipelined(
                Target::Sm121a,
                tokens,
                stages,
                ksteps,
                rows,
            )) {
                Ok((_m, f)) => report(&format!("pipelined {spec}"), &f, &launch)?,
                Err(e) => println!("{spec}: {e}"),
            }
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
