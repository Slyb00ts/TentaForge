// =============================================================================
// File: post_norm_linear_rows.rs
// Description: Times the post-norm encoder's three products (`post_norm_linear_f32`, 128 tokens by 128 outputs a block,
//              `post_norm_linear_narrow_f32`, 128 by 64, and `post_norm_linear_deep_f32`, 128 by 64 in stages of 32
//              columns) on the Polish reranker's four weight shapes at a pass of one pair and of fifteen, and holds their
//              outputs to the same bits. Diagnostic: one launch at a time; a kernel's time is
//              the median of five alternated rounds of 20 launches, with its rate in TFLOP/s.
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
        linear_deep_launch_config, linear_launch_config, linear_narrow_launch_config,
        post_norm_linear_deep_f32, post_norm_linear_f32, post_norm_linear_narrow_f32,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let e = |error| format!("{error:?}");
    let (wide_ptx, narrow_ptx, deep_ptx) = (
        post_norm_linear_f32(target).map_err(e)?,
        post_norm_linear_narrow_f32(target).map_err(e)?,
        post_norm_linear_deep_f32(target).map_err(e)?,
    );
    let mut args = std::env::args().skip(1);
    if let (Some(flag), Some(dir)) = (args.next(), args.next())
        && flag == "--ptx"
    {
        for kernel in [&wide_ptx, &narrow_ptx, &deep_ptx] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{}.ptx", kernel.descriptor.name)),
                kernel.image.text(),
            )?;
        }
    }
    let (wide_module, narrow_module, deep_module) = (
        card.load_ptx(wide_ptx.image.text())?,
        card.load_ptx(narrow_ptx.image.text())?,
        card.load_ptx(deep_ptx.image.text())?,
    );
    let wide = wide_module.function(&wide_ptx.descriptor.name)?;
    let narrow = narrow_module.function(&narrow_ptx.descriptor.name)?;
    let deep = deep_module.function(&deep_ptx.descriptor.name)?;
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!(
        "target {target:?}; median us of one launch and TFLOP/s: the wide, the narrow and the deep tile"
    );
    for n in [521_u32, 7981] {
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
            let kernels = [
                (
                    "wide",
                    &wide,
                    linear_launch_config(n, m).ok_or("wide launch")?,
                ),
                (
                    "narrow",
                    &narrow,
                    linear_narrow_launch_config(n, m).ok_or("narrow launch")?,
                ),
                (
                    "deep",
                    &deep,
                    linear_deep_launch_config(n, m).ok_or("deep launch")?,
                ),
            ];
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
            let mut line = format!("{n} rows, {name}:");
            for (slot, (label, _, _)) in kernels.iter().enumerate() {
                samples[slot].sort_by(f64::total_cmp);
                let us = samples[slot][2];
                line += &format!(" {label} {us:8.1} us {:5.1} TFLOP/s", flop / us / 1e6);
            }
            println!("{line}  bits equal");
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
