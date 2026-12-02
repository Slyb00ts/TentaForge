// =============================================================================
// File: pointwise_rows.rs
// Description: Times the pointwise (1x1) Conv kernel at every tile (`conv_pointwise_f32`, `PointwiseTile::ALL`) on the shapes of one
//              Supertonic-3 request (the vector estimator's five steps at the 96 bucket, two images a step; the vocoder; the text encoder)
//              and of four vision graphs at one and four images, alone on the card, and prints each shape's times, the tile the plugin's rule
//              names (`pointwise_tile`), and each set's sum under the rule, under the fastest tile of every shape and under one tile for every
//              shape. With `split`, a shape of at least 256 channels also times the split sums: every tile at every count of parts, the split
//              launch and its combine together, and where the split table takes the shape (`pointwise_split`), every tile at the
//              table's own parts, the one choice that moves no bit. With `tiles`, every tile shape the builder takes (`conv_pointwise_tile_f32`: 4 or 8 filters by
//              1, 2 or 4 pixels a thread, blocks of 64 to 256 threads), its five fastest and every time. Diagnostic: one launch at a time, no
//              graph, no tail; a kernel's time is the median of five alternated rounds of 100 launches.
// Example: cargo run --release -p tenta-backend-nvidia --example pointwise_rows -- tiles
// =============================================================================

/// `(set, launches in one request, images, channels, filters, pixels of an image)`: one Supertonic-3 request at the 96 bucket, five flow steps
/// (the vector estimator's two images a step, the vocoder, the text encoder), and the pointwise Convs of four vision graphs at their served
/// sizes, one image and four images a launch (the four seats' call).
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u32, u64, u64, u64, u64); 193] = [
    ("pose-1", 1, 1, 16, 1, 33600),
    ("pose-1", 1, 1, 32, 32, 25600),
    ("pose-1", 1, 1, 48, 32, 25600),
    ("pose-1", 1, 1, 51, 51, 400),
    ("pose-1", 1, 1, 51, 51, 1600),
    ("pose-1", 1, 1, 51, 51, 6400),
    ("pose-1", 1, 1, 64, 1, 400),
    ("pose-1", 1, 1, 64, 1, 1600),
    ("pose-1", 1, 1, 64, 1, 6400),
    ("pose-1", 1, 1, 64, 64, 400),
    ("pose-1", 1, 1, 64, 64, 1600),
    ("pose-1", 2, 1, 64, 64, 6400),
    ("pose-1", 1, 1, 96, 64, 6400),
    ("pose-1", 1, 1, 128, 64, 6400),
    ("pose-1", 1, 1, 128, 128, 1600),
    ("pose-1", 1, 1, 192, 64, 6400),
    ("pose-1", 3, 1, 192, 128, 1600),
    ("pose-1", 1, 1, 256, 128, 400),
    ("pose-1", 1, 1, 256, 128, 1600),
    ("pose-1", 1, 1, 256, 256, 400),
    ("pose-1", 1, 1, 384, 128, 1600),
    ("pose-1", 3, 1, 384, 256, 400),
    ("pose-1", 1, 1, 512, 256, 400),
    ("pose-4", 1, 4, 16, 1, 33600),
    ("pose-4", 1, 4, 32, 32, 25600),
    ("pose-4", 1, 4, 48, 32, 25600),
    ("pose-4", 1, 4, 51, 51, 400),
    ("pose-4", 1, 4, 51, 51, 1600),
    ("pose-4", 1, 4, 51, 51, 6400),
    ("pose-4", 1, 4, 64, 1, 400),
    ("pose-4", 1, 4, 64, 1, 1600),
    ("pose-4", 1, 4, 64, 1, 6400),
    ("pose-4", 1, 4, 64, 64, 400),
    ("pose-4", 1, 4, 64, 64, 1600),
    ("pose-4", 2, 4, 64, 64, 6400),
    ("pose-4", 1, 4, 96, 64, 6400),
    ("pose-4", 1, 4, 128, 64, 6400),
    ("pose-4", 1, 4, 128, 128, 1600),
    ("pose-4", 1, 4, 192, 64, 6400),
    ("pose-4", 3, 4, 192, 128, 1600),
    ("pose-4", 1, 4, 256, 128, 400),
    ("pose-4", 1, 4, 256, 128, 1600),
    ("pose-4", 1, 4, 256, 256, 400),
    ("pose-4", 1, 4, 384, 128, 1600),
    ("pose-4", 3, 4, 384, 256, 400),
    ("pose-4", 1, 4, 512, 256, 400),
    ("yoloface-1", 1, 1, 16, 1, 33600),
    ("yoloface-1", 1, 1, 32, 32, 25600),
    ("yoloface-1", 1, 1, 48, 64, 25600),
    ("yoloface-1", 1, 1, 64, 1, 400),
    ("yoloface-1", 1, 1, 64, 1, 1600),
    ("yoloface-1", 1, 1, 64, 1, 6400),
    ("yoloface-1", 2, 1, 64, 32, 1600),
    ("yoloface-1", 2, 1, 64, 64, 400),
    ("yoloface-1", 3, 1, 64, 64, 1600),
    ("yoloface-1", 4, 1, 64, 64, 6400),
    ("yoloface-1", 1, 1, 96, 64, 6400),
    ("yoloface-1", 1, 1, 96, 128, 6400),
    ("yoloface-1", 4, 1, 128, 64, 400),
    ("yoloface-1", 1, 1, 128, 64, 1600),
    ("yoloface-1", 3, 1, 128, 128, 400),
    ("yoloface-1", 1, 1, 128, 128, 1600),
    ("yoloface-1", 2, 1, 128, 256, 400),
    ("yoloface-1", 4, 1, 192, 128, 1600),
    ("yoloface-1", 1, 1, 256, 64, 400),
    ("yoloface-1", 1, 1, 256, 64, 6400),
    ("yoloface-1", 2, 1, 256, 128, 400),
    ("yoloface-1", 3, 1, 256, 256, 400),
    ("yoloface-1", 1, 1, 384, 128, 1600),
    ("yoloface-1", 3, 1, 384, 256, 400),
    ("yoloface-1", 1, 1, 512, 256, 400),
    ("yoloface-4", 1, 4, 16, 1, 33600),
    ("yoloface-4", 1, 4, 32, 32, 25600),
    ("yoloface-4", 1, 4, 48, 64, 25600),
    ("yoloface-4", 1, 4, 64, 1, 400),
    ("yoloface-4", 1, 4, 64, 1, 1600),
    ("yoloface-4", 1, 4, 64, 1, 6400),
    ("yoloface-4", 2, 4, 64, 32, 1600),
    ("yoloface-4", 2, 4, 64, 64, 400),
    ("yoloface-4", 3, 4, 64, 64, 1600),
    ("yoloface-4", 4, 4, 64, 64, 6400),
    ("yoloface-4", 1, 4, 96, 64, 6400),
    ("yoloface-4", 1, 4, 96, 128, 6400),
    ("yoloface-4", 4, 4, 128, 64, 400),
    ("yoloface-4", 1, 4, 128, 64, 1600),
    ("yoloface-4", 3, 4, 128, 128, 400),
    ("yoloface-4", 1, 4, 128, 128, 1600),
    ("yoloface-4", 2, 4, 128, 256, 400),
    ("yoloface-4", 4, 4, 192, 128, 1600),
    ("yoloface-4", 1, 4, 256, 64, 400),
    ("yoloface-4", 1, 4, 256, 64, 6400),
    ("yoloface-4", 2, 4, 256, 128, 400),
    ("yoloface-4", 3, 4, 256, 256, 400),
    ("yoloface-4", 1, 4, 384, 128, 1600),
    ("yoloface-4", 3, 4, 384, 256, 400),
    ("yoloface-4", 1, 4, 512, 256, 400),
    ("yolox-1", 1, 1, 24, 24, 10816),
    ("yolox-1", 2, 1, 48, 24, 10816),
    ("yolox-1", 4, 1, 48, 48, 2704),
    ("yolox-1", 1, 1, 48, 48, 10816),
    ("yolox-1", 1, 1, 96, 1, 169),
    ("yolox-1", 1, 1, 96, 1, 676),
    ("yolox-1", 1, 1, 96, 1, 2704),
    ("yolox-1", 1, 1, 96, 4, 169),
    ("yolox-1", 1, 1, 96, 4, 676),
    ("yolox-1", 1, 1, 96, 4, 2704),
    ("yolox-1", 2, 1, 96, 48, 2704),
    ("yolox-1", 1, 1, 96, 80, 169),
    ("yolox-1", 1, 1, 96, 80, 676),
    ("yolox-1", 1, 1, 96, 80, 2704),
    ("yolox-1", 5, 1, 96, 96, 676),
    ("yolox-1", 3, 1, 96, 96, 2704),
    ("yolox-1", 2, 1, 192, 48, 2704),
    ("yolox-1", 6, 1, 192, 96, 676),
    ("yolox-1", 2, 1, 192, 192, 169),
    ("yolox-1", 3, 1, 192, 192, 676),
    ("yolox-1", 1, 1, 384, 96, 169),
    ("yolox-1", 2, 1, 384, 96, 676),
    ("yolox-1", 6, 1, 384, 192, 169),
    ("yolox-1", 2, 1, 384, 384, 169),
    ("yolox-1", 1, 1, 768, 384, 169),
    ("yolox-4", 1, 4, 24, 24, 10816),
    ("yolox-4", 2, 4, 48, 24, 10816),
    ("yolox-4", 4, 4, 48, 48, 2704),
    ("yolox-4", 1, 4, 48, 48, 10816),
    ("yolox-4", 1, 4, 96, 1, 169),
    ("yolox-4", 1, 4, 96, 1, 676),
    ("yolox-4", 1, 4, 96, 1, 2704),
    ("yolox-4", 1, 4, 96, 4, 169),
    ("yolox-4", 1, 4, 96, 4, 676),
    ("yolox-4", 1, 4, 96, 4, 2704),
    ("yolox-4", 2, 4, 96, 48, 2704),
    ("yolox-4", 1, 4, 96, 80, 169),
    ("yolox-4", 1, 4, 96, 80, 676),
    ("yolox-4", 1, 4, 96, 80, 2704),
    ("yolox-4", 5, 4, 96, 96, 676),
    ("yolox-4", 3, 4, 96, 96, 2704),
    ("yolox-4", 2, 4, 192, 48, 2704),
    ("yolox-4", 6, 4, 192, 96, 676),
    ("yolox-4", 2, 4, 192, 192, 169),
    ("yolox-4", 3, 4, 192, 192, 676),
    ("yolox-4", 1, 4, 384, 96, 169),
    ("yolox-4", 2, 4, 384, 96, 676),
    ("yolox-4", 6, 4, 384, 192, 169),
    ("yolox-4", 2, 4, 384, 384, 169),
    ("yolox-4", 1, 4, 768, 384, 169),
    ("ppocr-1", 1, 1, 12, 96, 25600),
    ("ppocr-1", 1, 1, 16, 32, 102400),
    ("ppocr-1", 1, 1, 18, 96, 6400),
    ("ppocr-1", 1, 1, 32, 48, 25600),
    ("ppocr-1", 1, 1, 42, 96, 1600),
    ("ppocr-1", 1, 1, 48, 12, 25600),
    ("ppocr-1", 1, 1, 48, 48, 25600),
    ("ppocr-1", 1, 1, 48, 96, 6400),
    ("ppocr-1", 1, 1, 96, 18, 6400),
    ("ppocr-1", 1, 1, 96, 96, 6400),
    ("ppocr-1", 1, 1, 96, 192, 1600),
    ("ppocr-1", 1, 1, 192, 42, 1600),
    ("ppocr-1", 4, 1, 192, 192, 1600),
    ("ppocr-1", 1, 1, 192, 384, 400),
    ("ppocr-1", 1, 1, 360, 96, 400),
    ("ppocr-1", 1, 1, 384, 360, 400),
    ("ppocr-1", 3, 1, 384, 384, 400),
    ("ppocr-4", 1, 4, 12, 96, 25600),
    ("ppocr-4", 1, 4, 16, 32, 102400),
    ("ppocr-4", 1, 4, 18, 96, 6400),
    ("ppocr-4", 1, 4, 32, 48, 25600),
    ("ppocr-4", 1, 4, 42, 96, 1600),
    ("ppocr-4", 1, 4, 48, 12, 25600),
    ("ppocr-4", 1, 4, 48, 48, 25600),
    ("ppocr-4", 1, 4, 48, 96, 6400),
    ("ppocr-4", 1, 4, 96, 18, 6400),
    ("ppocr-4", 1, 4, 96, 96, 6400),
    ("ppocr-4", 1, 4, 96, 192, 1600),
    ("ppocr-4", 1, 4, 192, 42, 1600),
    ("ppocr-4", 4, 4, 192, 192, 1600),
    ("ppocr-4", 1, 4, 192, 384, 400),
    ("ppocr-4", 1, 4, 360, 96, 400),
    ("ppocr-4", 1, 4, 384, 360, 400),
    ("ppocr-4", 3, 4, 384, 384, 400),
    ("supertonic-pair", 70, 4, 512, 2048, 96),
    ("supertonic-pair", 70, 4, 2048, 512, 96),
    ("supertonic-pair", 5, 4, 144, 512, 96),
    ("supertonic-pair", 5, 4, 512, 144, 96),
    ("supertonic", 140, 2, 512, 2048, 96),
    ("supertonic", 140, 2, 2048, 512, 96),
    ("supertonic", 5, 2, 144, 512, 96),
    ("supertonic", 5, 2, 512, 144, 96),
    ("supertonic", 10, 1, 512, 2048, 576),
    ("supertonic", 11, 1, 2048, 512, 576),
    ("supertonic", 12, 1, 256, 256, 90),
    ("supertonic", 10, 1, 256, 1024, 90),
    ("supertonic", 10, 1, 1024, 256, 90),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        GRAPH_KERNEL_BLOCK, PointwiseTile, conv_pointwise_f32, conv_pointwise_split_f32,
        conv_pointwise_tile_f32, conv_split_combine_f32, pointwise_split, pointwise_split_span,
        pointwise_tile, pointwise_tile_builds, pointwise_tile_threads,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let sms = u64::from(card.info().multiprocessors.max(1));
    let split = std::env::args().any(|arg| arg == "split");
    let tiles = std::env::args().any(|arg| arg == "tiles");
    let mut keep = Vec::new();
    // with `tiles`, every tile shape the builder takes: four or eight filters and one, two or four pixels a thread, blocks of 64 to 256 threads
    let mut shaped = Vec::new();
    if tiles {
        for per_thread in [(4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4)] {
            for groups in [4_u32, 8, 16, 32] {
                for pairs in [4_u32, 8, 16, 32] {
                    let shape = (groups, pairs);
                    if !pointwise_tile_builds(per_thread, shape)
                        || !(64..=256).contains(&(groups * pairs))
                    {
                        continue;
                    }
                    let kernel = conv_pointwise_tile_f32(target, per_thread, shape, &[])
                        .map_err(|e| format!("{e:?}"))?;
                    let module = card.load_ptx(kernel.image.text())?;
                    shaped.push((per_thread, shape, module.function(&kernel.descriptor.name)?));
                    keep.push(module);
                }
            }
        }
    }
    let mut tiles_rule_sum = 0.0_f64;
    const PARTS: [u64; 7] = [2, 3, 4, 6, 8, 12, 16];
    let mut functions = Vec::new();
    let mut splits = Vec::new();
    for tile in PointwiseTile::ALL {
        let kernel = conv_pointwise_split_f32(target, tile, &[]).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        splits.push((tile, module.function(&kernel.descriptor.name)?));
        keep.push(module);
    }
    let combine = {
        let kernel = conv_split_combine_f32(target, None, &[]).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        keep.push(module);
        function
    };
    for tile in PointwiseTile::ALL {
        let kernel = conv_pointwise_f32(target, tile, None, &[]).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        functions.push((tile, module.function(&kernel.descriptor.name)?));
        keep.push(module);
    }
    // operands of ones: the time of a launch does not depend on its values
    // the buffers hold the largest input, weights and output of any shape
    let xs = SHAPES.iter().map(|s| s.2 * s.3 * s.5).max().unwrap_or(1) as usize;
    let ws = SHAPES.iter().map(|s| s.3 * s.4).max().unwrap_or(1) as usize;
    let outs = SHAPES.iter().map(|s| s.2 * s.4 * s.5).max().unwrap_or(1) as usize;
    let x = card.alloc(xs * 4)?;
    x.write(&1.0_f32.to_le_bytes().repeat(xs))?;
    let w = card.alloc(ws * 4)?;
    w.write(&1.0_f32.to_le_bytes().repeat(ws))?;
    let out = card.alloc(outs * 4)?;
    let part = card.alloc(outs * 4 * 16)?;
    let (mut split_rule_sum, mut split_best_sum) = (0.0_f64, 0.0_f64);
    // the split table's rows: their tile and the fastest tile at their own parts, summed over the shapes the table takes
    let (mut table_tile_sum, mut table_best_sum) = (0.0_f64, 0.0_f64);
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let (mut rule_sum, mut best_sum) = (0.0_f64, 0.0_f64);
    let mut each = [0.0_f64; PointwiseTile::ALL.len()];
    println!("target {target:?}, {sms} multiprocessors; median us of one launch by kernel");
    for (set, count, images, c, m, plane) in SHAPES {
        let total = images * m * plane;
        // the plugin's rule (`kernels::pointwise_tile`)
        let rule_tile = pointwise_tile(target, c, m, total, sms);
        let rule = functions
            .iter()
            .position(|(tile, _)| *tile == rule_tile)
            .ok_or("every tile is built")?;
        let words: Vec<u32> = [
            c, 1, plane, m, c, m, 1, 1, 1, plane, 0, 0, 1, 1, 1, total, 1, 1,
        ]
        .iter()
        .map(|v| *v as u32)
        .collect();
        let mut args = vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&w), Arg::Ptr(&out)];
        args.extend(words.iter().map(|v| Arg::U32(*v)));
        let launch = |slot: usize| -> (u32, u32) {
            let tile = functions[slot].0;
            let block = tile.block(target);
            (
                (tile.threads(target, total, m) / u64::from(block)) as u32,
                block,
            )
        };
        let mut samples = vec![Vec::new(); functions.len()];
        for _ in 0..5 {
            for (slot, (_, function)) in functions.iter().enumerate() {
                let (blocks, block) = launch(slot);
                for _ in 0..10 {
                    function.launch([blocks, 1, 1], [block, 1, 1], 0, &args, None)?;
                }
                start.record(None)?;
                for _ in 0..100 {
                    function.launch([blocks, 1, 1], [block, 1, 1], 0, &args, None)?;
                }
                stop.record(None)?;
                stop.synchronize()?;
                samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 10.0);
            }
        }
        let mut line = format!("{set} {count:3} x {images} x {c:4} -> {m:4} at {plane:6}:");
        let mut best = f64::MAX;
        for (slot, (tile, _)) in functions.iter().enumerate() {
            samples[slot].sort_by(f64::total_cmp);
            let us = samples[slot][2];
            line += &format!(" {} {us:7.1} ({} blocks)", tile.label(), launch(slot).0);
            best = best.min(us);
            each[slot] += us * f64::from(count);
            if slot == rule {
                rule_sum += us * f64::from(count);
            }
        }
        best_sum += best * f64::from(count);
        println!("{line}  rule {}", rule_tile.label());
        if tiles {
            // every tile shape, the median of five rounds of 100 launches each
            // (median us, (filters, pixels) a thread, (groups, pixel groups), blocks)
            type Timed = (f64, (u32, u32), (u32, u32), u64);
            let mut timed: Vec<Timed> = Vec::new();
            for (per_thread, shape, function) in &shaped {
                let threads = u64::from(shape.0 * shape.1);
                let blocks =
                    (pointwise_tile_threads(total, m, *per_thread, *shape) / threads) as u32;
                let mut runs = Vec::new();
                for _ in 0..5 {
                    for _ in 0..10 {
                        function.launch([blocks, 1, 1], [threads as u32, 1, 1], 0, &args, None)?;
                    }
                    start.record(None)?;
                    for _ in 0..100 {
                        function.launch([blocks, 1, 1], [threads as u32, 1, 1], 0, &args, None)?;
                    }
                    stop.record(None)?;
                    stop.synchronize()?;
                    runs.push(f64::from(stop.elapsed_ms_since(&start)?) * 10.0);
                }
                runs.sort_by(f64::total_cmp);
                timed.push((runs[2], *per_thread, *shape, u64::from(blocks)));
            }
            timed.sort_by(|a, b| a.0.total_cmp(&b.0));
            let shown: Vec<String> = timed
                .iter()
                .take(5)
                .map(|(us, (f, p), (g, q), blocks)| format!("{f}x{p}/{g}x{q} {us:.1} ({blocks})"))
                .collect();
            let rule_us = samples[rule][2];
            tiles_rule_sum +=
                rule_us.min(timed.first().map_or(f64::MAX, |t| t.0)) * f64::from(count);
            println!("    tiles: {}", shown.join(", "));
            let all: Vec<String> = timed
                .iter()
                .map(|(us, (f, p), (g, q), _)| format!("{f}x{p}/{g}x{q}={us:.1}"))
                .collect();
            println!("    all: {}", all.join(" "));
        }
        if split && c >= 256 {
            // every tile at every count of parts: the split launch, then the combine, a pair a sample
            let mut timed = Vec::new();
            for &(tile, ref function) in &splits {
                for parts in PARTS {
                    let span = pointwise_split_span(c, parts);
                    if span * (parts - 1) >= c {
                        continue;
                    }
                    let mut part_args = vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&part)];
                    part_args.extend(words.iter().map(|v| Arg::U32(*v)));
                    part_args.push(Arg::U32(span as u32));
                    let mut combine_args = vec![Arg::Ptr(&part), Arg::Ptr(&w), Arg::Ptr(&out)];
                    combine_args.extend(words.iter().map(|v| Arg::U32(*v)));
                    combine_args.push(Arg::U32(parts as u32));
                    let (_, _, block) = tile.shape(target);
                    let blocks = (parts * tile.threads(target, total, m) / u64::from(block)) as u32;
                    let combine_blocks = total.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32;
                    let mut samples = Vec::new();
                    for round in 0..6 {
                        if round > 0 {
                            start.record(None)?;
                        }
                        for _ in 0..if round > 0 { 100 } else { 10 } {
                            function.launch([blocks, 1, 1], [block, 1, 1], 0, &part_args, None)?;
                            combine.launch(
                                [combine_blocks, 1, 1],
                                [GRAPH_KERNEL_BLOCK, 1, 1],
                                0,
                                &combine_args,
                                None,
                            )?;
                        }
                        if round > 0 {
                            stop.record(None)?;
                            stop.synchronize()?;
                            samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 10.0);
                        }
                    }
                    samples.sort_by(f64::total_cmp);
                    timed.push((samples[2], tile, parts));
                }
            }
            timed.sort_by(|a, b| a.0.total_cmp(&b.0));
            let shown: Vec<String> = timed
                .iter()
                .take(4)
                .map(|(us, tile, parts)| format!("{tile:?}/{parts} {us:.1}"))
                .collect();
            let unsplit = rule_tile.label();
            let rule_us = samples[rule][2];
            let best_split = timed.first().map_or(f64::MAX, |t| t.0);
            split_rule_sum += rule_us.min(best_split) * f64::from(count);
            split_best_sum += best.min(best_split) * f64::from(count);
            println!(
                "    split: {}  (rule {unsplit} {rule_us:.1})",
                shown.join(", ")
            );
            if let Some((table_tile, table_parts)) = pointwise_split(target, c, m, plane) {
                let at_parts: Vec<&(f64, PointwiseTile, u64)> =
                    timed.iter().filter(|t| t.2 == table_parts).collect();
                let table_us = at_parts
                    .iter()
                    .find(|t| t.1 == table_tile)
                    .map_or(f64::MAX, |t| t.0);
                let fastest = at_parts.first().map_or(f64::MAX, |t| t.0);
                table_tile_sum += table_us * f64::from(count);
                table_best_sum += fastest * f64::from(count);
                let each: Vec<String> = at_parts
                    .iter()
                    .map(|(us, tile, _)| format!("{} {us:.1}", tile.label()))
                    .collect();
                println!(
                    "    table: {} parts, {} {table_us:.1}; at these parts: {}",
                    table_parts,
                    table_tile.label(),
                    each.join(", ")
                );
            }
        } else {
            split_rule_sum += samples[rule][2] * f64::from(count);
            split_best_sum += best * f64::from(count);
        }
    }
    let each: Vec<String> = functions
        .iter()
        .zip(&each)
        .map(|((tile, _), sum)| format!("{} {sum:.0}", tile.label()))
        .collect();
    println!(
        "every set's launches together: the rule {rule_sum:.0} us, the fastest kernel of every shape {best_sum:.0} us; one kernel for every shape: {}",
        each.join(", ")
    );
    if tiles {
        println!("with the fastest tile shape where it is faster: the rule {tiles_rule_sum:.0} us");
    }
    if split {
        println!(
            "with the fastest split where it is faster: the rule {split_rule_sum:.0} us, the fastest of every shape {split_best_sum:.0} us"
        );
        println!(
            "the split table's shapes: its tiles {table_tile_sum:.0} us, the fastest tile at its parts {table_best_sum:.0} us"
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
