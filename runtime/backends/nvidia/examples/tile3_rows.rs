// =============================================================================
// File: tile3_rows.rs
// Description: Times every row of the tiled 3x3 Conv (`conv_tile3_f32`: both strides, one and two filters a thread, every patch) on the
//              shapes of YOLOv8n-pose's tiled launches, alone on the card, and prints each shape's times, the row the card's target's table
//              names, and the launches' sum under the table, under one filter count and patch kept for every shape and under the fastest row of every shape. Diagnostic: one
//              launch at a time, no graph, no tail; a row's time is the median of five alternated rounds of 100 launches. The one argument is the
//              images a launch carries (1 by default, at most 16).
// Example: cargo run --release -p tenta-backend-nvidia --example tile3_rows -- 8
// =============================================================================

/// `(launches in one request, stride, channels, height, width, filters)` of YOLOv8n-pose's tiled 3x3 Convs at 640 x 640, padding 1 on every
/// side.
#[cfg(any(target_os = "linux", windows))]
const POSE: [(u32, u64, u64, u64, u64, u64); 20] = [
    (1, 2, 16, 320, 320, 32),
    (2, 1, 16, 160, 160, 16),
    (1, 2, 32, 160, 160, 64),
    (6, 1, 32, 80, 80, 32),
    (1, 2, 64, 80, 80, 128),
    (1, 2, 64, 80, 80, 64),
    (1, 1, 64, 80, 80, 51),
    (1, 1, 51, 80, 80, 51),
    (4, 1, 64, 80, 80, 64),
    (10, 1, 64, 40, 40, 64),
    (1, 2, 128, 40, 40, 256),
    (1, 2, 128, 40, 40, 128),
    (1, 1, 128, 40, 40, 51),
    (1, 1, 51, 40, 40, 51),
    (2, 1, 128, 40, 40, 64),
    (4, 1, 128, 20, 20, 128),
    (1, 1, 256, 20, 20, 51),
    (1, 1, 51, 20, 20, 51),
    (2, 1, 256, 20, 20, 64),
    (2, 1, 64, 20, 20, 64),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        GRAPH_KERNEL_BLOCK, TILE3_PATCHES, Tile3, conv_tile3, conv_tile3_f32, conv_tile3_threads,
    };
    use tenta_backend_nvidia::kernel::Target;

    let images: u64 = std::env::args().nth(1).map_or(Ok(1), |a| a.parse())?;
    if !(1..=16).contains(&images) {
        return Err("the images a launch carries are 1 to 16".into());
    }
    let card = Driver::load()?.open(0)?;
    let target = if card.info().compute_capability.0 >= 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let rows: Vec<Tile3> = [1, 2]
        .into_iter()
        .flat_map(|stride| {
            [1, 2].into_iter().flat_map(move |filters| {
                TILE3_PATCHES.into_iter().map(move |patch| Tile3 {
                    stride,
                    filters,
                    patch,
                })
            })
        })
        .collect();
    let mut keep = Vec::new();
    let mut functions = HashMap::new();
    for tile in &rows {
        let kernel = conv_tile3_f32(target, *tile, None, &[]).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        functions.insert(*tile, module.function(&kernel.descriptor.name)?);
        keep.push(module);
    }
    // operands of ones: the time of a launch does not depend on its values
    let x = card.alloc(128 << 20)?;
    x.write(&1.0_f32.to_le_bytes().repeat(32 << 20))?;
    let w = card.alloc(4 << 20)?;
    w.write(&1.0_f32.to_le_bytes().repeat(1 << 20))?;
    let out = card.alloc(64 << 20)?;
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let label = |t: &Tile3| format!("f{}p{}{}", t.filters, t.patch[0], t.patch[1]);
    let (mut table_sum, mut best_sum) = (0.0_f64, 0.0_f64);
    // a row's filters and patch kept for every shape, at the shape's own stride
    let mut fixed: HashMap<(u32, [u32; 2]), f64> = HashMap::new();
    println!(
        "target {target:?}, {images} images a launch; median us of one launch by row (filters a thread, patch rows and columns)"
    );
    for (count, stride, c, h, wd, m) in POSE {
        let (ho, wo) = ((h + 2 - 3) / stride + 1, (wd + 2 - 3) / stride + 1);
        let named = conv_tile3(target, 1, [3, 3], [stride, stride], c, ho * wo, m, images)
            .ok_or("the table names no row")?;
        let words: Vec<u32> = [
            c,
            h,
            wd,
            m,
            c,
            m,
            3,
            3,
            ho,
            wo,
            1,
            1,
            stride,
            stride,
            1,
            images * m * ho * wo,
            1,
            1,
        ]
        .iter()
        .map(|v| *v as u32)
        .collect();
        let mut args = vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&w), Arg::Ptr(&out)];
        args.extend(words.iter().map(|v| Arg::U32(*v)));
        let mine: Vec<Tile3> = rows
            .iter()
            .copied()
            .filter(|t| u64::from(t.stride) == stride)
            .collect();
        let mut samples = vec![Vec::new(); mine.len()];
        for _ in 0..5 {
            for (slot, tile) in mine.iter().enumerate() {
                let blocks = (conv_tile3_threads(*tile, images, m, ho, wo)
                    / u64::from(GRAPH_KERNEL_BLOCK)) as u32;
                let function = &functions[tile];
                for _ in 0..10 {
                    function.launch([blocks, 1, 1], [GRAPH_KERNEL_BLOCK, 1, 1], 0, &args, None)?;
                }
                start.record(None)?;
                for _ in 0..100 {
                    function.launch([blocks, 1, 1], [GRAPH_KERNEL_BLOCK, 1, 1], 0, &args, None)?;
                }
                stop.record(None)?;
                stop.synchronize()?;
                samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 10.0);
            }
        }
        let mut line = format!("{count:2} x s{stride} {c:3} ch {h:3}x{wd:3} -> {m:3}:");
        let mut best = f64::MAX;
        for (slot, tile) in mine.iter().enumerate() {
            samples[slot].sort_by(f64::total_cmp);
            let us = samples[slot][2];
            line += &format!(" {} {us:6.1}", label(tile));
            best = best.min(us);
            *fixed.entry((tile.filters, tile.patch)).or_default() += us * f64::from(count);
            if *tile == named {
                table_sum += us * f64::from(count);
            }
        }
        best_sum += best * f64::from(count);
        println!("{line}  table {}", label(&named));
    }
    let mut each: Vec<String> = fixed
        .iter()
        .map(|((filters, patch), sum)| format!("f{filters}p{}{} {sum:.0}", patch[0], patch[1]))
        .collect();
    each.sort();
    println!(
        "one request's launches: the table {table_sum:.1} us, the fastest row of every shape {best_sum:.1} us; one filter count and patch for every shape: {}",
        each.join(", ")
    );
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
