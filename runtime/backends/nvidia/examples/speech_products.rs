// =============================================================================
// File: speech_products.rs
// Description: Times the products of one Supertonic-3 vector-estimator row (one call of batch 1, its two images) and one vocoder
//              call at one request's sizes (latent length 96, text length 90) on the f32 kernels and on the matrix unit's Conv
//              (`graph_conv_mma`) with f16, bf16 and f16-pair operands, and prints each shape's times, each kernel's sum a row and
//              a call, and each mode's error against the f32 kernel (the norm of the difference over the norm of the f32 answer).
//              Diagnostic: one launch at a time, no graph, no tail; a time is the median of five alternated rounds of 50 launches.
//              A MatMul `[.., m, k] x [k, n]` is timed as a 1x1 Conv of `k` channels, `m` filters and `n` pixels, its batch as
//              images (one weight for every image), and again as a MatMul (`MATMULS`: the plugin's f32 MatMul road against
//              `matmul_mma` in each mode); the f32 time of a 1x1 product is the plugin's pointwise rule, of a one-row
//              kernel the row Conv over its padded input (the plugin's `graph_conv_row_f32`, the Pad before it folded out). The grouped (depthwise) Convs are not products of the matrix unit and are not listed.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example speech_products
// =============================================================================

/// `(graph, launches a row or call, images, channels, filters, pixels, kernel width)`, from ONNX shape inference of the release's graphs
/// (the vocoder's by a run: its Reshape hides the sizes): the estimator's 86 Convs and 52 MatMuls less its 28 grouped Convs, the vocoder's 33
/// Convs less its 10 grouped ones.
#[cfg(any(target_os = "linux", windows))]
const PRODUCTS: [(&str, u32, u64, u64, u64, u64, u64); 18] = [
    ("estimator", 28, 2, 512, 2048, 96, 1),
    ("estimator", 28, 2, 2048, 512, 96, 1),
    ("estimator", 1, 2, 144, 512, 96, 1),
    ("estimator", 1, 2, 512, 144, 96, 1),
    ("estimator", 8, 1, 256, 50, 256, 1),
    ("estimator", 8, 1, 256, 90, 512, 1),
    ("estimator", 8, 2, 512, 96, 512, 1),
    ("estimator", 4, 2, 64, 1, 512, 1),
    ("estimator", 4, 16, 64, 96, 90, 1),
    ("estimator", 4, 16, 90, 96, 64, 1),
    ("estimator", 4, 2, 512, 96, 256, 1),
    ("estimator", 4, 4, 128, 96, 50, 1),
    ("estimator", 4, 4, 50, 96, 128, 1),
    ("estimator", 4, 2, 256, 96, 512, 1),
    ("vocoder", 1, 1, 24, 512, 576, 7),
    ("vocoder", 10, 1, 512, 2048, 576, 1),
    ("vocoder", 11, 1, 2048, 512, 576, 1),
    ("vocoder", 1, 1, 512, 2048, 576, 3),
];

/// The estimator's MatMuls as MatMuls, `(launches a row, batches, m, n, k)` (the same release's shape inference): timed on the plugin's
/// `f32` road (the tiled kernel from a sum of 32 and 2,000,000 multiply-adds, else the thread-an-output kernel) and on `matmul_mma`.
#[cfg(any(target_os = "linux", windows))]
const MATMULS: [(u32, u64, u64, u64, u64); 10] = [
    (8, 1, 50, 256, 256),
    (8, 1, 90, 512, 256),
    (8, 2, 96, 512, 512),
    (4, 2, 1, 512, 64),
    (4, 16, 96, 90, 64),
    (4, 16, 96, 64, 90),
    (4, 2, 96, 256, 512),
    (4, 4, 96, 50, 128),
    (4, 4, 96, 128, 50),
    (4, 2, 96, 512, 256),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::type_complexity
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
        CONV_MMA_BLOCK, ConvMmaOperands, ConvMmaTile, conv_mma, conv_mma_threads, matmul_mma,
        matmul_mma_blocks,
    };
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        GRAPH_KERNEL_BLOCK, conv_pointwise_f32, conv_row_f32, matmul_f32, matmul_tiled_block,
        matmul_tiled_blocks, matmul_tiled_f32, pointwise_small_shape, pointwise_threads,
        pointwise_tile, pointwise_tiles,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let sms = u64::from(card.info().multiprocessors.max(1));
    if !pointwise_small_shape(target).1 {
        return Err("the f32 rule here is the GB10's row (the small block but a long sum); run it on a GB10".into());
    }
    let mut keep = Vec::new();
    let mut load = |kernel: Result<tenta_backend_nvidia::emitter::PtxKernel, _>| -> Result<_, Box<dyn std::error::Error>> {
        let kernel = kernel.map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        keep.push(module);
        Ok(function)
    };
    let mut tiles = Vec::new();
    for &tile in pointwise_tiles(target) {
        tiles.push((tile, load(conv_pointwise_f32(target, tile, None, &[]))?));
    }
    let row = load(conv_row_f32(target, &[]))?;
    let modes = [
        (
            "f16",
            load(conv_mma(
                target,
                ConvMmaOperands::Half,
                ConvMmaTile::Wide,
                None,
                &[],
            ))?,
        ),
        (
            "bf16",
            load(conv_mma(
                target,
                ConvMmaOperands::Brain,
                ConvMmaTile::Wide,
                None,
                &[],
            ))?,
        ),
        (
            "f16x3",
            load(conv_mma(
                target,
                ConvMmaOperands::HalfPair,
                ConvMmaTile::Wide,
                None,
                &[],
            ))?,
        ),
    ];
    // operands of a fixed draw in [-1, 1): the time does not depend on the values, the error does
    let (xs, ws, outs) = (
        PRODUCTS
            .iter()
            .map(|p| p.2 * p.3 * (p.5 + p.6))
            .max()
            .unwrap_or(1) as usize,
        PRODUCTS.iter().map(|p| p.4 * p.3 * p.6).max().unwrap_or(1) as usize,
        PRODUCTS.iter().map(|p| p.2 * p.4 * p.5).max().unwrap_or(1) as usize,
    );
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = |count: usize| -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).to_le_bytes()
            })
            .collect()
    };
    let x = card.alloc(xs * 4)?;
    x.write(&draw(xs))?;
    let w = card.alloc(ws * 4)?;
    w.write(&draw(ws))?;
    let bias = card.alloc(outs.max(4096) * 4)?;
    bias.write(&vec![0_u8; outs.max(4096) * 4])?;
    let out = card.alloc(outs * 4)?;
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let read = |count: usize| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut bytes = vec![0_u8; count * 4];
        out.read(&mut bytes)?;
        Ok(bytes
            .chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let mut sums: std::collections::BTreeMap<(&str, &str), f64> = std::collections::BTreeMap::new();
    println!(
        "target {target:?}, {sms} multiprocessors; median us of one launch; error = |mode - f32| / |f32| over the outputs"
    );
    for (graph, count, images, c, m, plane, kernel) in PRODUCTS {
        let total = images * m * plane;
        // a one-row kernel reads an input already padded by its Pad: `plane + kernel - 1` columns, no padding of its own
        let width = plane + kernel - 1;
        let words: Vec<u32> = [
            c, 1, width, m, c, m, 1, kernel, 1, plane, 0, 0, 1, 1, 0, total, 1, 1,
        ]
        .iter()
        .map(|v| *v as u32)
        .collect();
        let mut args = vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&bias), Arg::Ptr(&out)];
        args.extend(words.iter().map(|v| Arg::U32(*v)));
        // the f32 kernel the plugin runs on the GB10: a 1x1 product on the small block but a long sum over two waves (the wide tile);
        // a one-row kernel on the row Conv
        let f32_launch = if kernel == 1 {
            let tile = pointwise_tile(target, c, m, total, sms);
            let function = &tiles
                .iter()
                .find(|(row, _)| *row == tile)
                .ok_or("a tile the rule names is built")?
                .1;
            let block = tile.block(target);
            (
                tile.label(),
                function,
                (
                    (tile.threads(target, total, m) / u64::from(block)) as u32,
                    block,
                ),
            )
        } else {
            (
                "row",
                &row,
                (
                    (pointwise_threads(total, m) / u64::from(GRAPH_KERNEL_BLOCK)) as u32,
                    GRAPH_KERNEL_BLOCK,
                ),
            )
        };
        let mma_launch = (
            (conv_mma_threads(total, m, ConvMmaTile::Wide) / u64::from(CONV_MMA_BLOCK)) as u32,
            CONV_MMA_BLOCK,
        );
        let mut runs: Vec<(&str, &tenta_backend_nvidia::driver::Function, (u32, u32))> =
            vec![(f32_launch.0, f32_launch.1, f32_launch.2)];
        runs.extend(
            modes
                .iter()
                .map(|(label, function)| (*label, function, mma_launch)),
        );
        // the answers: f32 first, then each mode's error against it
        let mut answers = Vec::new();
        for (_, function, (blocks, block)) in &runs {
            function.launch([*blocks, 1, 1], [*block, 1, 1], 0, &args, None)?;
            card.synchronize()?;
            answers.push(read(total as usize)?);
        }
        let norm = answers[0]
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        let mut samples = vec![Vec::new(); runs.len()];
        for _ in 0..5 {
            for (slot, (_, function, (blocks, block))) in runs.iter().enumerate() {
                for _ in 0..5 {
                    function.launch([*blocks, 1, 1], [*block, 1, 1], 0, &args, None)?;
                }
                start.record(None)?;
                for _ in 0..50 {
                    function.launch([*blocks, 1, 1], [*block, 1, 1], 0, &args, None)?;
                }
                stop.record(None)?;
                stop.synchronize()?;
                samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
            }
        }
        let mut line =
            format!("{graph:9} {count:2} x {images:2} x {c:4} -> {m:4} at {plane:3} k{kernel}:");
        for (slot, (label, _, _)) in runs.iter().enumerate() {
            samples[slot].sort_by(f64::total_cmp);
            let us = samples[slot][2];
            let error = if slot == 0 {
                String::new()
            } else {
                let diff = answers[slot]
                    .iter()
                    .zip(&answers[0])
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum::<f64>()
                    .sqrt();
                format!(" err {:.1e}", diff / norm.max(f64::MIN_POSITIVE))
            };
            line += &format!(" {label} {us:7.1}{error}");
            let key = if slot == 0 { "f32" } else { *label };
            *sums.entry((graph, key)).or_default() += us * f64::from(count);
        }
        println!("{line}");
    }
    // the MatMuls as MatMuls: one batch axis, operands contiguous a batch
    let plain = load(matmul_f32(target, None, &[]))?;
    let tiled = load(matmul_tiled_f32(target, None, &[]))?;
    let matmul_modes = [
        (
            "f16",
            load(matmul_mma(target, ConvMmaOperands::Half, None, &[]))?,
        ),
        (
            "bf16",
            load(matmul_mma(target, ConvMmaOperands::Brain, None, &[]))?,
        ),
        (
            "f16x3",
            load(matmul_mma(target, ConvMmaOperands::HalfPair, None, &[]))?,
        ),
    ];
    let mut matmul_sums: std::collections::BTreeMap<&str, f64> = std::collections::BTreeMap::new();
    for (count, batches, m, n, kk) in MATMULS {
        let total = batches * m * n;
        let words: Vec<u32> = [m, n, kk, batches, 0, m * kk, 0, kk * n, total]
            .iter()
            .map(|v| *v as u32)
            .collect();
        let mut left_first = vec![Arg::Ptr(&w), Arg::Ptr(&x), Arg::Ptr(&out)];
        left_first.extend(words.iter().map(|v| Arg::U32(*v)));
        let mut right_first = vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&out)];
        right_first.extend(words.iter().map(|v| Arg::U32(*v)));
        // the plain kernel takes the left operand first, the tiled ones the right first
        let is_tiled = kk >= 32 && total * kk >= 2_000_000;
        let mut runs: Vec<(
            &str,
            &tenta_backend_nvidia::driver::Function,
            (u32, u32),
            &Vec<Arg>,
        )> = vec![if is_tiled {
            (
                "tiled",
                &tiled,
                (
                    matmul_tiled_blocks(m, n, batches) as u32,
                    matmul_tiled_block(),
                ),
                &right_first,
            )
        } else {
            (
                "plain",
                &plain,
                (
                    total.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32,
                    GRAPH_KERNEL_BLOCK,
                ),
                &left_first,
            )
        }];
        let mma_launch = (matmul_mma_blocks(m, n, batches) as u32, CONV_MMA_BLOCK);
        runs.extend(
            matmul_modes
                .iter()
                .map(|(label, function)| (*label, function, mma_launch, &right_first)),
        );
        let mut answers = Vec::new();
        for (_, function, (blocks, block), args) in &runs {
            function.launch([*blocks, 1, 1], [*block, 1, 1], 0, args, None)?;
            card.synchronize()?;
            answers.push(read(total as usize)?);
        }
        let norm = answers[0]
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        let mut samples = vec![Vec::new(); runs.len()];
        for _ in 0..5 {
            for (slot, (_, function, (blocks, block), args)) in runs.iter().enumerate() {
                for _ in 0..5 {
                    function.launch([*blocks, 1, 1], [*block, 1, 1], 0, args, None)?;
                }
                start.record(None)?;
                for _ in 0..50 {
                    function.launch([*blocks, 1, 1], [*block, 1, 1], 0, args, None)?;
                }
                stop.record(None)?;
                stop.synchronize()?;
                samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
            }
        }
        let mut line =
            format!("matmul    {count:2} x {batches:2} x [{m:3} x {kk:4}] x [{kk:4} x {n:3}]:");
        for (slot, (label, _, _, _)) in runs.iter().enumerate() {
            samples[slot].sort_by(f64::total_cmp);
            let us = samples[slot][2];
            let error = if slot == 0 {
                String::new()
            } else {
                let diff = answers[slot]
                    .iter()
                    .zip(&answers[0])
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum::<f64>()
                    .sqrt();
                format!(" err {:.1e}", diff / norm.max(f64::MIN_POSITIVE))
            };
            line += &format!(" {label} {us:7.1}{error}");
            *matmul_sums
                .entry(if slot == 0 { "f32" } else { *label })
                .or_default() += us * f64::from(count);
        }
        println!("{line}");
    }
    let f32_sum = matmul_sums["f32"];
    println!(
        "estimator's MatMuls a row as MatMuls: {}",
        ["f32", "f16", "bf16", "f16x3"]
            .iter()
            .map(|k| format!(
                "{k} {:.0} us ({:.2}x)",
                matmul_sums[k],
                f32_sum / matmul_sums[k]
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for graph in ["estimator", "vocoder"] {
        let f32_sum = sums[&(graph, "f32")];
        let row: Vec<String> = ["f32", "f16", "bf16", "f16x3"]
            .iter()
            .map(|k| {
                let v = sums[&(graph, *k)];
                format!("{k} {v:.0} us ({:.2}x)", f32_sum / v)
            })
            .collect();
        println!(
            "{graph}'s products a {}: {}",
            if graph == "vocoder" { "call" } else { "row" },
            row.join(", ")
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
