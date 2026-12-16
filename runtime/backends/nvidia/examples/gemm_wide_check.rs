// =============================================================================
// File: gemm_wide_check.rs
// Description: Device check of the MXFP4 products: random MXFP4 weights and activations (scales in the range the
//              resident layout admits); the row-major one-group kernel's output for every token is the reference, and
//              the tile-major decode, wide (2, 4, 8 token groups a warp), tiled and pipelined kernels, reading the weights in
//              tile-major order, must give every bit; each is timed.
// Example: cargo run --release -p tenta-backend-nvidia --example gemm_wide_check -- [k n m]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, sync::Arc, time::Instant};

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{
            EmitError, PtxKernel,
            kernels::mxfp4_gemm::{
                launch_config, launch_config_deep, launch_config_pipelined, launch_config_tiled,
                launch_config_tiled_k256, launch_config_tiled_variant, launch_config_wide,
                mxfp4_w4a4_gemm, mxfp4_w4a4_gemm_pipelined, mxfp4_w4a4_gemm_tile_major,
                mxfp4_w4a4_gemm_tiled, mxfp4_w4a4_gemm_tiled_k256, mxfp4_w4a4_gemm_tiled_variant,
                mxfp4_w4a4_gemm_wide, tile_major_repack,
            },
        },
        kernel::{LaunchConfig, Target},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let num = |i: usize, d: u32| args.get(i).map_or(d, |s| s.parse().unwrap());
        let (k, n, m) = (num(1, 5120), num(2, 2048), num(3, 200));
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
        let w_row = card.alloc(w_bytes.len())?;
        w_row.write(&w_bytes)?;
        let started = Instant::now();
        let w_tm = card.alloc(w_bytes.len())?;
        w_tm.write(&tile_major_repack(&w_bytes, nn, kk))?;
        println!(
            "repack and upload of {} MB: {:.0} ms",
            w_bytes.len() >> 20,
            started.elapsed().as_secs_f64() * 1e3
        );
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
        let weight_gb = f64::from(k) * f64::from(n) / 2.0 * 1.0625 / 1e9;

        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let launch_of = |function: &Function,
                         weights: &DeviceBuffer,
                         launch: &LaunchConfig,
                         out: &DeviceBuffer| {
            function.launch(
                launch.grid,
                launch.block,
                launch.dynamic_shared_bytes,
                &[
                    Arg::Ptr(weights),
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
        let run =
            |function: &Function, weights: &DeviceBuffer, launch: &LaunchConfig| -> R<Vec<u8>> {
                let out = card.alloc(out_bytes)?;
                out.fill(0xee)?;
                launch_of(function, weights, launch, &out)?;
                card.synchronize()?;
                let mut host = vec![0u8; out_bytes];
                out.read(&mut host)?;
                Ok(host)
            };
        let time = |function: &Function, weights: &DeviceBuffer, launch: &LaunchConfig| -> R<f64> {
            let out = card.alloc(out_bytes)?;
            let iters = 50;
            let started = Instant::now();
            for _ in 0..iters {
                launch_of(function, weights, launch, &out)?;
            }
            card.synchronize()?;
            Ok(started.elapsed().as_secs_f64() * 1e6 / f64::from(iters))
        };
        let failures = std::cell::Cell::new(0usize);
        let report = |name: &str, got: &[u8], reference: &[u8], us: f64| {
            let differing = got.iter().zip(reference).filter(|(a, b)| a != b).count();
            failures.set(failures.get() + differing);
            println!(
                "{name}: {differing} differing bytes; {us:.1} us, {:.2} TFLOP/s, {:.0} GB/s of weights",
                flops / us / 1e6,
                weight_gb / us * 1e6
            );
        };

        let (_m0, base) = load(mxfp4_w4a4_gemm(Target::Sm121a))?;
        let base_launch = launch_config(k, n, m).map_err(|x| format!("{x:?}"))?;
        let reference = run(&base, &w_row, &base_launch)?;
        println!(
            "row-major reference: {:.1} us",
            time(&base, &w_row, &base_launch)?
        );

        for unroll in [1u32, 2, 4, 8] {
            if launch_config_deep(k, n, m, unroll, false).is_err() {
                continue;
            }
            let launch = launch_config(k, n, m).map_err(|x| format!("{x:?}"))?;
            let (_module, kernel) = load(mxfp4_w4a4_gemm_tile_major(Target::Sm121a, unroll))?;
            let got = run(&kernel, &w_tm, &launch)?;
            report(
                &format!("tile-major decode x{unroll}"),
                &got,
                &reference,
                time(&kernel, &w_tm, &launch)?,
            );
        }
        for groups in [2u32, 4, 8] {
            let launch = launch_config_wide(k, n, m, groups).map_err(|x| format!("{x:?}"))?;
            let (_module, kernel) = load(mxfp4_w4a4_gemm_wide(Target::Sm121a, groups))?;
            let got = run(&kernel, &w_tm, &launch)?;
            report(
                &format!("wide g{groups}"),
                &got,
                &reference,
                time(&kernel, &w_tm, &launch)?,
            );
        }
        let launch = launch_config_tiled(k, n, m).map_err(|x| format!("{x:?}"))?;
        let (_module, kernel) = load(mxfp4_w4a4_gemm_tiled(Target::Sm121a))?;
        let got = run(&kernel, &w_tm, &launch)?;
        report("tiled", &got, &reference, time(&kernel, &w_tm, &launch)?);
        if let Ok(launch) = launch_config_tiled_k256(k, n, m) {
            let (_module, kernel) = load(mxfp4_w4a4_gemm_tiled_k256(Target::Sm121a))?;
            let attributes = kernel.attributes()?;
            let got = run(&kernel, &w_tm, &launch)?;
            report(
                &format!(
                    "tiled k256 ({} registers, {} local bytes)",
                    attributes.registers, attributes.local_bytes
                ),
                &got,
                &reference,
                time(&kernel, &w_tm, &launch)?,
            );
        }
        for (tokens, stages) in [(64u32, 3u32), (64, 4), (128, 4), (128, 3), (128, 5)] {
            let launch = launch_config_tiled_variant(k, n, m, tokens, stages, false)
                .map_err(|x| format!("{x:?}"))?;
            let (_module, kernel) = load(mxfp4_w4a4_gemm_tiled_variant(
                Target::Sm121a,
                tokens,
                stages,
            ))?;
            let got = run(&kernel, &w_tm, &launch)?;
            report(
                &format!("tiled {tokens} tokens {stages} stages"),
                &got,
                &reference,
                time(&kernel, &w_tm, &launch)?,
            );
        }
        for (tokens, stages, ksteps, rows) in
            [(128u32, 3u32, 2u32, 2u32), (128, 3, 2, 1), (64, 3, 4, 2)]
        {
            let Ok(launch) = launch_config_pipelined(k, n, m, tokens, stages, ksteps) else {
                continue;
            };
            let (_module, kernel) = load(mxfp4_w4a4_gemm_pipelined(
                Target::Sm121a,
                tokens,
                stages,
                ksteps,
                rows,
            ))?;
            let got = run(&kernel, &w_tm, &launch)?;
            report(
                &format!(
                    "pipelined {tokens} tokens {stages} stages {ksteps} steps {rows} row tiles"
                ),
                &got,
                &reference,
                time(&kernel, &w_tm, &launch)?,
            );
        }
        if failures.get() != 0 {
            return Err(format!(
                "{} bytes differ from the row-major reference",
                failures.get()
            )
            .into());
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
