// =============================================================================
// File: s8_gemm_bench.rs
// Description: Times the tiled W4A4 MXFP4 product for cards without a block-scaled FP4 `mma`
//              (`mxfp4_w4a4_gemm_s8_tiled`, the prompt pass's product) at the shapes of a model, in every tile
//              configuration the builder offers, on random data: microseconds, the integer-mma rate the shape
//              reaches, and whether every configuration answers the first one's bits. Diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example s8_gemm_bench -- [--m 256] [--target sm86] [5120x17408 17408x5120 ...]
//          (a shape is KxN)
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::mxfp4_gemm_s8 as g,
        kernel::Target,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let m: u32 = value("--m").map_or(256, |v| v.parse().unwrap());
    let t = match value("--target").as_deref() {
        Some("sm121a") => Target::Sm121a,
        _ => Target::Sm86,
    };
    let mut shapes: Vec<(u32, u32)> = args
        .iter()
        .filter_map(|a| {
            let (k, n) = a.split_once('x')?;
            Some((k.parse().ok()?, n.parse().ok()?))
        })
        .collect();
    if shapes.is_empty() {
        shapes = vec![
            (5120, 17408),
            (17408, 5120),
            (5120, 6144),
            (6144, 5120),
            (5120, 10240),
            (5120, 1024),
        ];
    }
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let (_d, decode) = load(g::mxfp4_decode_activations_paired(t).map_err(e)?)?;
    let up = |bytes: &[u8]| -> Result<_, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let configs: [(usize, u32); 4] = [(8, 32), (8, 64), (4, 32), (4, 64)];
    let mut kernels = Vec::new();
    for (rt, tokens) in configs {
        let k = g::mxfp4_w4a4_gemm_s8_tiled(t, rt, 8, tokens).map_err(e)?;
        let (module, function) = load(k)?;
        let a = function.attributes()?;
        println!(
            "r{rt}t{tokens}: {} registers, {} bytes local, {} bytes static shared",
            a.registers, a.local_bytes, a.static_shared_bytes
        );
        kernels.push((rt, tokens, module, function));
    }
    let part_configs: [(usize, usize); 4] = [(8, 2), (8, 4), (4, 2), (4, 4)];
    let mut part_kernels = Vec::new();
    for (rt, parts) in part_configs {
        let k = g::mxfp4_w4a4_gemm_s8_tiled_parts(t, rt, 8, parts).map_err(e)?;
        let (module, function) = load(k)?;
        let (tmodule, tree) = load(g::tree_parts_f32(t, parts).map_err(e)?)?;
        part_kernels.push((rt, parts, module, function, tmodule, tree));
    }
    for (k, n) in shapes {
        let data: Vec<u8> = (0..(n as usize * k as usize / 2))
            .map(|_| rng.next() as u8)
            .collect();
        let scales: Vec<u8> = (0..(n as usize * k as usize / 32))
            .map(|_| 122 + (rng.next() % 10) as u8)
            .collect();
        let (wdata, wscale) = g::repack_weights(&data, &scales, n as usize, k as usize);
        let (wd, ws) = (up(&wdata)?, up(&wscale)?);
        let xdata: Vec<u8> = (0..(m as usize * k as usize / 2))
            .map(|_| rng.next() as u8)
            .collect();
        let xscale: Vec<u8> = (0..(m as usize * k as usize / 32))
            .map(|_| 122 + (rng.next() % 10) as u8)
            .collect();
        let (xd, xs) = (up(&xdata)?, up(&xscale)?);
        let xb = card.alloc(m as usize * k as usize)?;
        let xsf = card.alloc(m as usize * k as usize / 32 * 4)?;
        let dc = g::decode_launch_config(k, m).map_err(|r| format!("{r:?}"))?;
        decode.launch(
            dc.grid,
            dc.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&xs),
                Arg::Ptr(&xb),
                Arg::Ptr(&xsf),
                Arg::U32(k),
                Arg::U32(m),
            ],
            None,
        )?;
        card.synchronize()?;
        let mut first: Option<Vec<u8>> = None;
        let mut line = format!("K={k} N={n} M={m}:");
        for (rt, tokens, _module, function) in &kernels {
            let out = card.alloc(m as usize * n as usize * 4)?;
            let lc = match g::tiled_launch_config(k, n, m, *rt as u32, 8, *tokens) {
                Ok(lc) => lc,
                Err(_) => continue,
            };
            let launch = || -> Result<(), Box<dyn std::error::Error>> {
                function.launch(
                    lc.grid,
                    lc.block,
                    lc.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&ws),
                        Arg::Ptr(&xb),
                        Arg::Ptr(&xsf),
                        Arg::Ptr(&out),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                    ],
                    None,
                )?;
                Ok(())
            };
            launch()?;
            card.synchronize()?;
            let started = Instant::now();
            for _ in 0..30 {
                launch()?;
            }
            card.synchronize()?;
            let each = started.elapsed().as_secs_f64() / 30.0;
            let mut bytes = vec![0u8; m as usize * n as usize * 4];
            out.read(&mut bytes)?;
            let same = match &first {
                None => {
                    first = Some(bytes);
                    true
                }
                Some(f) => *f == bytes,
            };
            let tops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k) / each / 1e12;
            line.push_str(&format!(
                " r{rt}t{tokens} {:.0} us ({tops:.0} TOPS, {} blocks){}",
                each * 1e6,
                lc.grid[0] * lc.grid[1],
                if same { "" } else { " DIFFERENT" }
            ));
        }
        for (rt, parts, _module, function, _tmodule, tree) in &part_kernels {
            let out = card.alloc(m as usize * n as usize * 4)?;
            let scratch = card.alloc(*parts * m as usize * n as usize * 4)?;
            let lc = match g::tiled_parts_launch_config(
                k,
                n,
                m,
                *rt as u32,
                8 / *parts as u32,
                *parts as u32,
            ) {
                Ok(lc) => lc,
                Err(_) => continue,
            };
            let tc = g::tree_parts_launch_config(m * n).ok_or("tree launch")?;
            let launch = || -> Result<(), Box<dyn std::error::Error>> {
                function.launch(
                    lc.grid,
                    lc.block,
                    lc.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&wd),
                        Arg::Ptr(&ws),
                        Arg::Ptr(&xb),
                        Arg::Ptr(&xsf),
                        Arg::Ptr(&scratch),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                    ],
                    None,
                )?;
                tree.launch(
                    tc.grid,
                    tc.block,
                    0,
                    &[Arg::Ptr(&scratch), Arg::Ptr(&out), Arg::U32(m * n)],
                    None,
                )?;
                Ok(())
            };
            launch()?;
            card.synchronize()?;
            let started = Instant::now();
            for _ in 0..30 {
                launch()?;
            }
            card.synchronize()?;
            let each = started.elapsed().as_secs_f64() / 30.0;
            let mut bytes = vec![0u8; m as usize * n as usize * 4];
            out.read(&mut bytes)?;
            let same = match &first {
                None => {
                    first = Some(bytes);
                    true
                }
                Some(f) => *f == bytes,
            };
            let tops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k) / each / 1e12;
            line.push_str(&format!(
                " | r{rt}k{parts} {:.0} us ({tops:.0} TOPS, {} blocks){}",
                each * 1e6,
                lc.grid[0] * lc.grid[1] * lc.grid[2],
                if same { "" } else { " DIFFERENT" }
            ));
        }
        println!("{line}");
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
