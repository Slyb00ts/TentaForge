// =============================================================================
// File: q4_0_product_timing.rs
// Description: Times the Q4_0 products on Gemma 4 E2B's weight shapes (or the shapes the arguments name): the dense engine's
//              tile product (`kquant_gemm::q40_gemm`) at each tiling asked for (the engine's choice, `dense::q40_tiling` and
//              at eight tokens or fewer `dense::q40_decode_tiling`, marked), as integer operations a second and against the card's dense int8 peak, the matrix-vector product at
//              up to eight tokens (every width and row count, the engine's marked), and the activation quantiser (`q4_0_quantize_f32`) of each width.
//              The activations are random values the card's quantiser turns into codes and records, so every product reads
//              records the definition holds; each product's outputs get an FNV digest, so two builds are compared bit for
//              bit and every tiling of one shape must print the same digest. Diagnostic: one launch at a time, the weights
//              rotated over copies past the card's L2; a kernel's time is the median of `--rounds` rounds of `--launches`.
//              Arguments: `--shapes NxK,..` (E2B's prompt products by default), `--tokens M,..` (1024), `--tilings RxG,..`
//              or `all` (the seven of the tile family's useful ones by default), `--rounds` (5), `--launches` (20), `--dump <dir>` (each tile's PTX written there), `--ptx <file>` (the tile read from a PTX file of the same
//              name and parameters, a diagnostic variant; its digest says whether it kept the bits).
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example q4_0_product_timing -- \
//              --shapes 6144x1536,1536x6144 --tokens 1024,512 --tilings 4x8,8x8
// =============================================================================

/// `(name, n, k)`: E2B's products of a prompt pass (the full layers' query, key, value and output apart from the sliding
/// layers'; gate and up share a shape).
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u32, u32); 10] = [
    ("query", 2048, 1536),
    ("query (full)", 4096, 1536),
    ("key, value", 256, 1536),
    ("key, value (full)", 512, 1536),
    ("output", 1536, 2048),
    ("output (full)", 1536, 4096),
    ("gate, up", 6144, 1536),
    ("down", 1536, 6144),
    ("per-layer gate", 256, 1536),
    ("per-layer projection", 1536, 256),
];

/// The tilings timed by default.
#[cfg(any(target_os = "linux", windows))]
const TILINGS: [(u32, usize); 7] = [(2, 1), (2, 4), (4, 2), (4, 4), (4, 8), (8, 4), (8, 8)];

/// An RTX 3090's dense int8 tensor rate, operations a second (82 multiprocessors at the 1,695 MHz boost clock).
#[cfg(any(target_os = "linux", windows))]
const SM86_INT8_PEAK_TOPS: f64 = 284.0;

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver, Function};
    use tenta_backend_nvidia::emitter::kernels::kquant_gemm::{product_launch_config, q40_gemm};
    use tenta_backend_nvidia::emitter::kernels::q4_0_gemm::{
        GEMV_MOST_ROWS, GEMV_MOST_TOKENS, gemv_launch_config, gemv_shape, q4_0_gemv,
        q4_0_quantize_f32, quantize_launch_config,
    };
    use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

    // each `--name value` pair; an unknown name, a name without a value or a positional argument is refused
    let mut named: Vec<(String, String)> = Vec::new();
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        let name = word
            .strip_prefix("--")
            .ok_or(format!("{word}: every argument is a --name value pair"))?;
        let value = words.next().ok_or(format!("--{name} needs a value"))?;
        named.push((name.to_string(), value));
    }
    const NAMES: [&str; 7] = [
        "shapes", "tokens", "tilings", "rounds", "launches", "ptx", "dump",
    ];
    if let Some((name, _)) = named.iter().find(|(n, _)| !NAMES.contains(&n.as_str())) {
        return Err(format!("unknown argument --{name}").into());
    }
    let text = |name: &str| {
        named
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    let count = |name: &str, value: &str| -> Result<u32, Box<dyn std::error::Error>> {
        match value.parse::<u32>() {
            Ok(v) if v > 0 => Ok(v),
            _ => Err(format!("--{name} {value}: not a positive count").into()),
        }
    };
    let pairs = |name: &str, list: &str| -> Result<Vec<(u32, u32)>, Box<dyn std::error::Error>> {
        list.split(',')
            .map(|pair| {
                let (a, b) = pair
                    .split_once('x')
                    .ok_or(format!("--{name} {pair}: not AxB"))?;
                Ok((count(name, a)?, count(name, b)?))
            })
            .collect()
    };
    let shapes: Vec<(String, u32, u32)> = match text("shapes") {
        None => SHAPES
            .iter()
            .map(|&(name, n, k)| (name.to_string(), n, k))
            .collect(),
        Some(list) => pairs("shapes", list)?
            .into_iter()
            .map(|(n, k)| (format!("{n}x{k}"), n, k))
            .collect(),
    };
    for (name, n, k) in &shapes {
        if !n.is_multiple_of(16) || !k.is_multiple_of(256) || *k > 1 << 16 || *n > 1 << 16 {
            return Err(
                format!("{name}: N a multiple of 16 and K of 256, both at most 65,536").into(),
            );
        }
    }
    let tokens: Vec<u32> = match text("tokens") {
        None => vec![1024],
        Some(list) => list
            .split(',')
            .map(|v| count("tokens", v))
            .collect::<Result<_, _>>()?,
    };
    let most = *tokens.iter().max().ok_or("no token count")?;
    if most > 1 << 15 {
        return Err(format!("--tokens {most}: at most 32,768").into());
    }
    let tilings: Vec<(u32, usize)> = match text("tilings") {
        None => TILINGS.to_vec(),
        Some("all") => [1, 2, 4, 8]
            .into_iter()
            .flat_map(|r| [1, 2, 4, 8].map(|g| (r, g)))
            .collect(),
        Some(list) => pairs("tilings", list)?
            .into_iter()
            .map(|(r, g)| (r, g as usize))
            .collect(),
    };
    if let Some(bad) = tilings
        .iter()
        .find(|(r, g)| !matches!(r, 1 | 2 | 4 | 8) || !matches!(g, 1 | 2 | 4 | 8))
    {
        return Err(format!(
            "tiling {}x{}: row tiles and groups of 1, 2, 4 or 8",
            bad.0, bad.1
        )
        .into());
    }
    let rounds = text("rounds").map_or(Ok(5), |v| count("rounds", v))? as usize;
    let launches = text("launches").map_or(Ok(20), |v| count("launches", v))? as usize;

    let e = |error: tenta_backend_nvidia::emitter::EmitError| format!("{error:?}");
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability).ok_or("an unknown card")?;
    let load =
        |ptx: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(ptx.image.text())?;
            let function = module.function(&ptx.descriptor.name)?;
            Ok((module, function))
        };
    // each tile's dynamic shared bytes (a ring past 48 KiB), which its launch passes
    let mut dynamic = Vec::new();
    let tiles = tilings
        .iter()
        .map(|&(row_tiles, groups)| {
            let kernel = q40_gemm(target, row_tiles, groups).map_err(e)?;
            dynamic.push(kernel.descriptor.bounds.max_dynamic_shared_bytes);
            // the tile's PTX written where `--dump` names (a directory), the start of a diagnostic variant
            if let Some(dir) = text("dump") {
                std::fs::write(
                    std::path::Path::new(dir).join(format!("{}.ptx", kernel.descriptor.name)),
                    kernel.image.text(),
                )?;
            }
            // a diagnostic variant of the tile, of the same name and parameters, read from a PTX file
            match text("ptx") {
                Some(path) => {
                    let module = card.load_ptx(&std::fs::read_to_string(path)?)?;
                    let function = module.function(&kernel.descriptor.name)?;
                    Ok((module, function))
                }
                None => load(kernel),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let quantise = load(q4_0_quantize_f32(target).map_err(e)?)?;
    let mut gemv = std::collections::HashMap::new();
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    // the median microseconds of one launch of `run`
    let time = |run: &mut dyn FnMut(usize) -> Result<(), Box<dyn std::error::Error>>|
     -> Result<f64, Box<dyn std::error::Error>> {
        let mut samples = Vec::new();
        for _ in 0..rounds {
            for round in 0..2 {
                if round == 1 {
                    start.record(None)?;
                }
                for launch in 0..launches {
                    run(launch)?;
                }
            }
            stop.record(None)?;
            stop.synchronize()?;
            samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 1e3 / launches as f64);
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[samples.len() / 2])
    };
    let fnv = |bytes: &[u8]| {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    };
    println!(
        "target {target:?}; median us of one launch; TOPS = 2 n k m / time; peak {SM86_INT8_PEAK_TOPS} dense int8 TOPS (sm_86)"
    );
    let mut quantised_widths = std::collections::BTreeSet::new();
    let mut all = 0xcbf2_9ce4_8422_2325_u64;
    for (name, n, k) in &shapes {
        let (n, k) = (*n, *k);
        let weight_bytes = n as usize * k as usize / 2 + n as usize * k as usize / 32 * 2;
        // copies of the weights past 64 MB, so a launch reads them from memory
        let copies = (64 << 20) / weight_bytes + 2;
        let mut planes = Vec::new();
        for _ in 0..copies {
            let nibbles: Vec<u8> = (0..n as usize * k as usize / 2)
                .map(|_| (draw() >> 13) as u8)
                .collect();
            // a positive normal half of 2^-10 to 2^-2, its mantissa random
            let scales: Vec<u8> = (0..n as usize * k as usize / 32)
                .flat_map(|_| {
                    let bits = draw();
                    ((((5 + (bits >> 10) % 9) << 10) | (bits & 0x3ff)) as u16).to_le_bytes()
                })
                .collect();
            let (nb, sb) = (card.alloc(nibbles.len())?, card.alloc(scales.len())?);
            nb.write(&nibbles)?;
            sb.write(&scales)?;
            planes.push((nb, sb));
        }
        // activations of mixed sign and scale, quantised on the card
        let values: Vec<u8> = (0..most as usize * k as usize)
            .flat_map(|_| {
                let bits = draw();
                let unit = f64::from(bits >> 8) / f64::from(1_u32 << 24) - 0.5;
                ((unit * f64::from(1_u32 << (bits & 7)) / 32.0) as f32).to_le_bytes()
            })
            .collect();
        let (xf, xc, xr, out) = (
            card.alloc(values.len())?,
            card.alloc(most as usize * k as usize)?,
            card.alloc(most as usize * k as usize / 32 * 8)?,
            card.alloc(most as usize * n as usize * 4)?,
        );
        xf.write(&values)?;
        let quantise_config = |m: u32| quantize_launch_config(k, m).ok_or("the quantiser's launch");
        let quantise_args = |m: u32| {
            [
                Arg::Ptr(&xf),
                Arg::Ptr(&xc),
                Arg::Ptr(&xr),
                Arg::U32(k),
                Arg::U32(m),
            ]
        };
        {
            let config = quantise_config(most)?;
            quantise
                .1
                .launch(config.grid, config.block, 0, &quantise_args(most), None)?;
            card.synchronize()?;
        }
        println!("{name} ({n} x {k}):");
        for &m in &tokens {
            if quantised_widths.insert((k, m)) {
                let config = quantise_config(m)?;
                let us = time(&mut |_| {
                    quantise
                        .1
                        .launch(config.grid, config.block, 0, &quantise_args(m), None)?;
                    Ok(())
                })?;
                println!(
                    "  quantiser {k} x {m}: {us:.1} us, {:.0} GB/s read and written",
                    (f64::from(m) * f64::from(k) * (4.0 + 1.0 + 8.0 / 32.0)) / us / 1e3
                );
            }
            let ops = 2.0 * f64::from(n) * f64::from(k) * f64::from(m);
            let mut runs: Vec<(String, &Function, LaunchConfig)> = Vec::new();
            let chosen = if m <= GEMV_MOST_TOKENS {
                tenta_backend_nvidia::dense::q40_decode_tiling(target, k, n, m)
            } else {
                Some(tenta_backend_nvidia::dense::q40_tiling(target, 0, n, m))
            };
            if m <= GEMV_MOST_TOKENS {
                // every width and row count, the engine's choice marked
                let shapes: Vec<(u32, u32)> = [8, 16, 32]
                    .into_iter()
                    .flat_map(|width| {
                        (32 / width..=GEMV_MOST_ROWS)
                            .step_by((32 / width) as usize)
                            .map(move |rows| (width, rows))
                    })
                    .collect();
                for &(width, rows) in &shapes {
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        gemv.entry((m, width, rows))
                    {
                        slot.insert(load(q4_0_gemv(target, m, width, rows).map_err(e)?)?);
                    }
                }
                for (width, rows) in shapes {
                    // a width that does not divide the row's blocks, on a card that walks no ragged round
                    let Some(config) = gemv_launch_config(target, k, n, m, m, width, rows) else {
                        continue;
                    };
                    let engine = chosen.is_none() && (width, rows) == gemv_shape(target, k, m);
                    runs.push((
                        format!(
                            "gemv_t{m}_w{width}_r{rows}{}",
                            if engine { "*" } else { "" }
                        ),
                        &gemv[&(m, width, rows)].1,
                        config,
                    ));
                }
            }
            for ((&(row_tiles, groups), (_, function)), &bytes) in
                tilings.iter().zip(&tiles).zip(&dynamic)
            {
                let mut config = product_launch_config(k, n, m, row_tiles, groups)
                    .map_err(|refusal| format!("{refusal:?}"))?;
                config.dynamic_shared_bytes = bytes;
                let mark = if chosen == Some((row_tiles, groups)) {
                    "*"
                } else {
                    ""
                };
                runs.push((format!("r{row_tiles}_g{groups}{mark}"), function, config));
            }
            let mut line = format!("  m={m}:");
            let mut digests = std::collections::BTreeSet::new();
            for (label, function, config) in runs {
                let mut run = |launch: usize| -> Result<(), Box<dyn std::error::Error>> {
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
                    Ok(())
                };
                // the digest of the first plane's product
                run(0)?;
                card.synchronize()?;
                let mut got = vec![0_u8; m as usize * n as usize * 4];
                out.read(&mut got)?;
                let digest = fnv(&got);
                digests.insert(digest);
                all = (all ^ digest).wrapping_mul(0x0000_0100_0000_01b3);
                let us = time(&mut run)?;
                let tops = ops / us / 1e6;
                line += &format!(
                    "\n    {label:12} {us:9.1} us {tops:6.1} TOPS ({:4.1} % of peak) grid {}x{} block {} digest {digest:016x}",
                    100.0 * tops / SM86_INT8_PEAK_TOPS,
                    config.grid[0],
                    config.grid[1],
                    config.block[0]
                );
            }
            if digests.len() != 1 {
                line += "\n    THE PRODUCTS DIFFER";
            }
            println!("{line}");
        }
    }
    println!("digest of every product {all:016x}");
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
