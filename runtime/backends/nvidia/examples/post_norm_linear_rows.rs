// =============================================================================
// File: post_norm_linear_rows.rs
// Description: Times the post-norm encoder's three product tiles (`post_norm_linear_f32`, 16 r tokens by 128 outputs a
//              block, `post_norm_linear_narrow_f32`, 16 r by 64, and `post_norm_linear_deep_f32`, 16 r by 64 in stages of
//              32 columns) on the Polish reranker's four weight shapes, each at eight tokens a thread and at the pass's own
//              count (`linear_rows`, r), from passes of 200 rows to fifteen pairs, and holds their outputs to the same
//              bits. Diagnostic: one launch at a time; a kernel's time is the median of five alternated rounds of 20
//              launches, with its rate in TFLOP/s.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example post_norm_linear_rows [-- --ptx <dir>]
//          (`--ptx` also writes each kernel's PTX into the directory, for `ptxas -v`)
// =============================================================================

/// `(name, k, m, flags)`: the reranker's products, each at the window's widths.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u32, u32, u32); 4] = [
    ("query, key and value 1024 to 3072", 1024, 3072, 0),
    ("output 1024 to 1024, residual", 1024, 1024, 1),
    ("up 1024 to 4096, GELU", 1024, 4096, 2),
    ("down 4096 to 1024, residual", 4096, 1024, 1),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::post_norm_kernels::{
        LINEAR_FEWEST_ROWS, LINEAR_MOST_ROWS, linear_deep_launch_config, linear_launch_config,
        linear_narrow_launch_config, linear_rows, post_norm_linear_deep_f32, post_norm_linear_f32,
        post_norm_linear_narrow_f32,
    };
    use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

    type Launch = fn(u32, u32, u32) -> Option<LaunchConfig>;
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let e = |error| format!("{error:?}");
    let ptx_dir = {
        let mut args = std::env::args().skip(1);
        match (args.next(), args.next()) {
            (Some(flag), Some(dir)) if flag == "--ptx" => Some(dir),
            _ => None,
        }
    };
    // `(label, rows, launch, module, function name)` for every tile at every count of tokens a thread
    let mut built = Vec::new();
    for rows in LINEAR_FEWEST_ROWS..=LINEAR_MOST_ROWS {
        for (label, ptx, launch) in [
            (
                "wide",
                post_norm_linear_f32(target, rows).map_err(e)?,
                linear_launch_config as Launch,
            ),
            (
                "narrow",
                post_norm_linear_narrow_f32(target, rows).map_err(e)?,
                linear_narrow_launch_config as Launch,
            ),
            (
                "deep",
                post_norm_linear_deep_f32(target, rows).map_err(e)?,
                linear_deep_launch_config as Launch,
            ),
        ] {
            if let Some(dir) = &ptx_dir {
                std::fs::write(
                    std::path::Path::new(dir).join(format!("{}.ptx", ptx.descriptor.name)),
                    ptx.image.text(),
                )?;
            }
            let module = card.load_ptx(ptx.image.text())?;
            built.push((label, rows, launch, module, ptx.descriptor.name.clone()));
        }
    }
    let mut tiles = Vec::new();
    for (label, rows, launch, module, name) in &built {
        tiles.push((*label, *rows, *launch, module.function(name)?));
    }
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!(
        "target {target:?}; median us of one launch and TFLOP/s: each tile at 8 tokens a thread, then at the pass's own"
    );
    for n in [200_u32, 300, 400, 521, 650, 7981] {
        let own = linear_rows(n);
        for (name, kdim, m, flags) in SHAPES {
            let mut bytes = |count: u32| -> Vec<u8> {
                (0..count).flat_map(|_| value().to_le_bytes()).collect()
            };
            let (x, w, bias, res) = (bytes(n * kdim), bytes(m * kdim), bytes(m), bytes(n * m));
            let (xb, wb, bb, rb, out) = (
                card.alloc(x.len())?,
                card.alloc(w.len())?,
                card.alloc(bias.len())?,
                card.alloc(res.len())?,
                card.alloc(n as usize * m as usize * 4)?,
            );
            xb.write(&x)?;
            wb.write(&w)?;
            bb.write(&bias)?;
            rb.write(&res)?;
            let part = if m == 3072 { 1024 } else { m };
            let args = [
                Arg::Ptr(&xb),
                Arg::Ptr(&wb),
                Arg::Ptr(&bb),
                Arg::Ptr(&rb),
                Arg::Ptr(&out),
                Arg::U32(n),
                Arg::U32(kdim),
                Arg::U32(m),
                Arg::U32(part),
                Arg::U32(flags),
            ];
            let mut kernels = Vec::new();
            let counts = if own == LINEAR_MOST_ROWS {
                vec![own]
            } else {
                vec![LINEAR_MOST_ROWS, own]
            };
            for rows in counts {
                for (label, r, launch, function) in &tiles {
                    if *r == rows {
                        let config = launch(n, m, rows).ok_or("launch")?;
                        kernels.push((format!("{label}/{rows}"), function, config));
                    }
                }
            }
            let mut reference = Vec::new();
            for (label, function, config) in &kernels {
                out.write(&vec![0xff_u8; n as usize * m as usize * 4])?;
                function.launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &args,
                    None,
                )?;
                card.synchronize()?;
                let mut got = vec![0_u8; n as usize * m as usize * 4];
                out.read(&mut got)?;
                if reference.is_empty() {
                    reference = got;
                } else if got != reference {
                    return Err(format!("{name} at {n} rows: the {label} tile differs").into());
                }
            }
            let mut samples = vec![Vec::new(); kernels.len()];
            for _ in 0..5 {
                for (slot, (_, function, config)) in kernels.iter().enumerate() {
                    for _ in 0..3 {
                        function.launch(
                            config.grid,
                            config.block,
                            config.dynamic_shared_bytes,
                            &args,
                            None,
                        )?;
                    }
                    start.record(None)?;
                    for _ in 0..20 {
                        function.launch(
                            config.grid,
                            config.block,
                            config.dynamic_shared_bytes,
                            &args,
                            None,
                        )?;
                    }
                    stop.record(None)?;
                    stop.synchronize()?;
                    samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 50.0);
                }
            }
            let flop = 2.0 * f64::from(n) * f64::from(kdim) * f64::from(m);
            let mut line = format!("{n} rows ({own} a thread), {name}:");
            for (slot, (label, _, _)) in kernels.iter().enumerate() {
                samples[slot].sort_by(f64::total_cmp);
                let us = samples[slot][2];
                line += &format!(" {label} {us:.1} us {:.1} TFLOP/s", flop / us / 1e6);
            }
            println!("{line}  bits equal");
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
