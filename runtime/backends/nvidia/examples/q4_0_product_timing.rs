// =============================================================================
// File: q4_0_product_timing.rs
// Description: Times the Q4_0 products on Gemma 4 E2B's weight shapes: the matrix-vector product at 1 to 8 tokens, as
//              the rate it reads the weights at, and the dense engine's tile product (`kquant_gemm::q40_gemm`) at
//              prompt passes in several tilings (the engine's choice, `dense::q40_tiling`, marked), as integer operations a second.
//              Diagnostic: one launch at a time, the weights rotated over copies past the card's L2; a kernel's time is
//              the median of five rounds of 20 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example q4_0_product_timing
// =============================================================================

/// `(name, n, k)`: E2B's products.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u32, u32); 6] = [
    ("query 1536 to 2048", 2048, 1536),
    ("output 2048 to 1536", 1536, 2048),
    ("gate 1536 to 6144", 6144, 1536),
    ("gate 1536 to 12288", 12288, 1536),
    ("down 6144 to 1536", 1536, 6144),
    ("down 12288 to 1536", 1536, 12288),
];

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{product_launch_config, q40_gemm};
    use tenta_backend_nvidia::emitter::kernels::q4_0_gemm::{
        GEMV_MOST_ROWS, gemv_launch_config, gemv_rows, gemv_width, q4_0_gemv,
    };
    use tenta_backend_nvidia::kernel::Target;

    let e = |error: tenta_backend_nvidia::emitter::EmitError| format!("{error:?}");
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability).ok_or("an unknown card")?;
    let mut built = std::collections::HashMap::new();
    let tilings = [
        (2_u32, 1_usize),
        (2, 4),
        (4, 2),
        (4, 4),
        (4, 8),
        (8, 4),
        (8, 8),
    ];
    let mut tiles = Vec::new();
    for &(row_tiles, groups) in &tilings {
        let ptx = q40_gemm(target, row_tiles, groups).map_err(e)?;
        let module = card.load_ptx(ptx.image.text())?;
        let function = module.function(&ptx.descriptor.name)?;
        tiles.push((module, function));
    }
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 13) as u8
    };
    println!("target {target:?}; median us of one launch");
    for (name, n, k) in SHAPES {
        let weight_bytes = (n as usize) * (k as usize) / 2 + (n as usize) * (k as usize) / 32 * 2;
        // copies of the weights past 64 MB, so a launch reads them from memory
        let copies = (64 << 20) / weight_bytes + 2;
        let mut planes = Vec::new();
        for _ in 0..copies {
            let nibbles: Vec<u8> = (0..n as usize * k as usize / 2).map(|_| byte()).collect();
            // scales: the half 2^-6
            let scales: Vec<u8> = (0..n as usize * k as usize / 32)
                .flat_map(|_| 0x2400_u16.to_le_bytes())
                .collect();
            let (nb, sb) = (card.alloc(nibbles.len())?, card.alloc(scales.len())?);
            nb.write(&nibbles)?;
            sb.write(&scales)?;
            planes.push((nb, sb));
        }
        let most = 2048_u32;
        let codes: Vec<u8> = (0..most as usize * k as usize).map(|_| byte()).collect();
        let records: Vec<u8> = (0..most as usize * k as usize / 32)
            .flat_map(|_| [0x00, 0x00, 0x80, 0x3c, 0x00, 0x00, 0x00, 0x00])
            .collect();
        let (xc, xr, out) = (
            card.alloc(codes.len())?,
            card.alloc(records.len())?,
            card.alloc(most as usize * n as usize * 4)?,
        );
        xc.write(&codes)?;
        xr.write(&records)?;
        let time = |function: &tenta_backend_nvidia::driver::Function,
                    config: tenta_backend_nvidia::kernel::LaunchConfig,
                    m: u32|
         -> Result<f64, Box<dyn std::error::Error>> {
            let mut samples = Vec::new();
            for _ in 0..5 {
                for round in 0..2 {
                    if round == 1 {
                        start.record(None)?;
                    }
                    for launch in 0..20 {
                        let (nb, sb) = &planes[launch % planes.len()];
                        function.launch(
                            config.grid,
                            config.block,
                            config.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(nb),
                                Arg::Ptr(sb),
                                Arg::Ptr(&xc),
                                Arg::Ptr(&xr),
                                Arg::Ptr(&out),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )?;
                    }
                }
                stop.record(None)?;
                stop.synchronize()?;
                samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 50.0);
            }
            samples.sort_by(f64::total_cmp);
            Ok(samples[2])
        };
        let mut line = format!("{name}:");
        let width = gemv_width(k);
        for tokens in [1_u32, 2, 4, 8] {
            // every row count a warp may answer; the rule's choice is marked
            let chosen = gemv_rows(k, tokens);
            line += &format!("\n  {tokens} tokens:");
            for rows in (32 / width..=GEMV_MOST_ROWS).step_by((32 / width) as usize) {
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    built.entry((tokens, width, rows))
                {
                    let ptx = q4_0_gemv(target, tokens, width, rows).map_err(e)?;
                    let module = card.load_ptx(ptx.image.text())?;
                    slot.insert((module, ptx.descriptor.name));
                }
                let (module, function) = &built[&(tokens, width, rows)];
                let function = module.function(function)?;
                let config =
                    gemv_launch_config(k, n, tokens, tokens, width, rows).ok_or("gemv launch")?;
                let us = time(&function, config, tokens)?;
                let mark = if rows == chosen { "*" } else { "" };
                line += &format!(
                    " r{rows}{mark} {us:.1} us {:.0} GB/s;",
                    weight_bytes as f64 / us / 1e3
                );
            }
        }
        line += "\n ";
        for m in [16_u32, 64, 512, 1024, 2048] {
            line += &format!("\n  m={m}:");
            let chosen = tenta_backend_nvidia::dense::q40_tiling(target, n, m);
            for (&(row_tiles, groups), (_, function)) in tilings.iter().zip(&tiles) {
                let config = product_launch_config(k, n, m, row_tiles, groups)
                    .map_err(|refusal| format!("{refusal:?}"))?;
                let us = time(function, config, m)?;
                let ops = 2.0 * f64::from(n) * f64::from(k) * f64::from(m);
                let mark = if (row_tiles, groups) == chosen {
                    "*"
                } else {
                    ""
                };
                line += &format!(
                    " r{row_tiles}_g{groups}{mark} {us:.1} us {:.1} TOPS;",
                    ops / us / 1e6
                );
            }
        }
        println!("{line}");
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
