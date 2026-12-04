// =============================================================================
// File: conv_mma_occupancy.rs
// Description: Times the matrix unit's whole Conv (`conv_mma`, the half pairs, the wide tile) on Supertonic-3's estimator's pointwise Convs
//              at one and two images a launch, as built and with `.minnctapersm` raised, and holds each variant to the built kernel's bits.
//              Diagnostic: one launch at a time, no graph, no tail; a kernel's time is the median of five alternated rounds of 50 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example conv_mma_occupancy
// =============================================================================

/// `(name, channels, filters, positions)` of a one-row Conv with a one-tap kernel.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u64, u64, u64); 4] = [
    ("512->2048 at 352", 512, 2048, 352),
    ("512->2048 at 384", 512, 2048, 384),
    ("2048->512 at 352", 2048, 512, 352),
    ("2048->512 at 384", 2048, 512, 384),
];

/// The images a launch timed.
#[cfg(any(target_os = "linux", windows))]
const IMAGES: [u64; 3] = [1, 2, 4];

/// The `.minnctapersm` values timed (0: as built).
#[cfg(any(target_os = "linux", windows))]
const MIN_BLOCKS: [u32; 3] = [0, 4, 5];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
        CONV_MMA_BLOCK, ConvMmaOperands, ConvMmaTile, conv_mma, conv_mma_threads,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let kernel = conv_mma(
        target,
        ConvMmaOperands::HalfPair,
        ConvMmaTile::Wide,
        None,
        &[],
    )
    .map_err(|e| format!("{e:?}"))?;
    let mut keep = Vec::new();
    let mut functions = Vec::new();
    for blocks in MIN_BLOCKS {
        let text = kernel.image.text();
        let text = if blocks == 0 {
            text.to_owned()
        } else {
            text.replacen(".maxntid", &format!(".minnctapersm {blocks}\n.maxntid"), 1)
        };
        let module = card.load_ptx(&text)?;
        let function = module.function(&kernel.descriptor.name)?;
        println!(
            "min blocks {blocks}: {} registers",
            function.attributes()?.registers
        );
        functions.push((blocks, function));
        keep.push(module);
    }
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!("target {target:?}; median us of one launch by .minnctapersm");
    for (name, c, m, p) in SHAPES {
        for images in IMAGES {
            let (nx, nw, no) = (images * c * p, m * c, images * m * p);
            let x: Vec<u8> = (0..nx).flat_map(|_| value().to_le_bytes()).collect();
            let w: Vec<u8> = (0..nw).flat_map(|_| value().to_le_bytes()).collect();
            let bias: Vec<u8> = (0..m).flat_map(|_| value().to_le_bytes()).collect();
            let (xb, wb, bb, out) = (
                card.alloc(x.len())?,
                card.alloc(w.len())?,
                card.alloc(bias.len())?,
                card.alloc(no as usize * 4)?,
            );
            xb.write(&x)?;
            wb.write(&w)?;
            bb.write(&bias)?;
            let words: Vec<u32> = [c, 1, p, m, c, m, 1, 1, 1, p, 0, 0, 1, 1, 1, no, 1, 1]
                .iter()
                .map(|v| *v as u32)
                .collect();
            let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
            args.extend(words.iter().map(|v| Arg::U32(*v)));
            let grid =
                (conv_mma_threads(no, m, ConvMmaTile::Wide) / u64::from(CONV_MMA_BLOCK)) as u32;
            let mut reference = Vec::new();
            for (blocks, function) in &functions {
                out.write(&vec![0xff_u8; no as usize * 4])?;
                function.launch([grid, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &args, None)?;
                card.synchronize()?;
                let mut got = vec![0_u8; no as usize * 4];
                out.read(&mut got)?;
                if reference.is_empty() {
                    reference = got;
                } else if got != reference {
                    return Err(format!("{name} x {images}: min blocks {blocks} differs").into());
                }
            }
            let mut samples = vec![Vec::new(); functions.len()];
            for _ in 0..5 {
                for (slot, (_, function)) in functions.iter().enumerate() {
                    for _ in 0..5 {
                        function.launch([grid, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &args, None)?;
                    }
                    start.record(None)?;
                    for _ in 0..50 {
                        function.launch([grid, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &args, None)?;
                    }
                    stop.record(None)?;
                    stop.synchronize()?;
                    samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
                }
            }
            let mut line = format!("{name} x {images} ({grid} blocks):");
            for (slot, (blocks, _)) in functions.iter().enumerate() {
                samples[slot].sort_by(f64::total_cmp);
                line += &format!(" [{blocks}] {:7.1}", samples[slot][2]);
            }
            println!("{line}  bits equal");
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
