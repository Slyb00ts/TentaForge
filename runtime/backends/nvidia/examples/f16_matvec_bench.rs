// =============================================================================
// File: f16_matvec_bench.rs
// Description: Time, bandwidth and output digest of `f16_matvec_tiled` at the Whisper decoder's product shapes (one row, the 1280-wide large-v3 and the 512-wide
//              base layers), so a change of the kernel can be held to the same bits.
// Example: cargo run --release -p tenta-backend-nvidia --example f16_matvec_bench -- sm86
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::f16_gemm::{
            f16_matvec_launch_config, f16_matvec_tiled, f16_tile_major_repack,
        },
        kernel::Target,
    };
    let target = if std::env::args().any(|a| a == "sm86") {
        Target::Sm86
    } else {
        Target::Sm121a
    };
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // (name, k, n)
    let shapes = [
        ("large-v3 qkv", 1280usize, 3840usize),
        ("large-v3 out", 1280, 1280),
        ("large-v3 up", 1280, 5120),
        ("large-v3 down", 5120, 1280),
        ("large-v3 head", 1280, 51872),
        ("base qkv", 512, 1536),
        ("base out", 512, 512),
        ("base up", 512, 2048),
        ("base down", 2048, 512),
    ];
    for (name, k, n) in shapes {
        let weights: Vec<u8> = (0..n * k * 2)
            .map(|i| {
                if i % 2 == 1 {
                    ((next() >> 40) as u8) & 0x3b
                } else {
                    (next() >> 40) as u8
                }
            })
            .collect();
        let x: Vec<u8> = (0..k * 2)
            .map(|i| {
                if i % 2 == 1 {
                    ((next() >> 40) as u8) & 0x3b
                } else {
                    (next() >> 40) as u8
                }
            })
            .collect();
        let tiled = f16_tile_major_repack(&weights, n, k);
        let (groups, g) = f16_matvec_launch_config(k as u32, n as u32, 1).ok_or("launch")?;
        let kernel = f16_matvec_tiled(target, groups).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        let (wd, xd) = (card.alloc(tiled.len())?, card.alloc(x.len().max(16))?);
        wd.write(&tiled)?;
        xd.write(&x)?;
        let out = card.alloc(n * 4)?;
        let launch = || {
            function.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&wd),
                    Arg::Ptr(&xd),
                    Arg::Ptr(&xd),
                    Arg::Ptr(&out),
                    Arg::U32(k as u32),
                    Arg::U32(n as u32),
                    Arg::U32(1),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(0),
                ],
                None,
            )
        };
        for _ in 0..10 {
            launch()?;
        }
        card.synchronize()?;
        let rounds = 300;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            launch()?;
        }
        card.synchronize()?;
        let micros = started.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
        let mut bytes = vec![0u8; n * 4];
        out.read(&mut bytes)?;
        let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        });
        println!(
            "{name:<14} k {k:<5} n {n:<6} grid {:<5}: {micros:7.1} us {:6.1} GB/s bits {digest:016x}",
            g.grid[0],
            (n * k * 2) as f64 / micros / 1e3
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
