// =============================================================================
// File: conv_mma_tile_rows.rs
// Description: Times the matrix unit's Conv (`conv_mma`, the half pairs) on every tile of a block on the Convs of PP-OCR v5's detection
//              of 48 filters or fewer at its served 960 x 960 input and on Convs of 16 and 32 filters of the shapes a YOLO family serves at
//              640 a side, one and four images a launch, and holds every tile's outputs to the
//              wide tile's bits. Prints each tile's median time and the rule's choice. Diagnostic: one launch at a time, no graph, no
//              tail; a kernel's time is the median of five alternated rounds of 50 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example conv_mma_tile_rows
// =============================================================================

/// `(name, channels, filters, kernel side, stride, input side)`, padded to keep the side (halved at stride 2).
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u64, u64, u64, u64, u64); 15] = [
    ("stem 3->16 3x3 s2 to 480", 3, 16, 3, 2, 960),
    ("16->32 1x1 at 480", 16, 32, 1, 1, 480),
    ("48->12 1x1 at 240", 48, 12, 1, 1, 240),
    ("96->18 1x1 at 120", 96, 18, 1, 1, 120),
    ("96->24 3x3 at 240", 96, 24, 3, 1, 240),
    ("96->24 3x3 at 120", 96, 24, 3, 1, 120),
    ("96->24 3x3 at 60", 96, 24, 3, 1, 60),
    ("96->24 3x3 at 30", 96, 24, 3, 1, 30),
    ("32->48 1x1 at 240", 32, 48, 1, 1, 240),
    ("16->32 3x3 s2 to 160", 16, 32, 3, 2, 320),
    ("16->16 3x3 at 160", 16, 16, 3, 1, 160),
    ("96->32 3x3 at 120", 96, 32, 3, 1, 120),
    ("96->32 3x3 at 60", 96, 32, 3, 1, 60),
    ("128->32 3x3 at 30", 128, 32, 3, 1, 30),
    ("48->16 3x3 at 30", 48, 16, 3, 1, 30),
];

/// The images a launch timed.
#[cfg(any(target_os = "linux", windows))]
const IMAGES: [u64; 2] = [1, 4];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
        CONV_MMA_BLOCK, CONV_MMA_TILES, ConvMmaOperands, conv_mma, conv_mma_threads, conv_mma_tile,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let mut keep = Vec::new();
    let mut functions = Vec::new();
    for tile in CONV_MMA_TILES {
        let kernel = conv_mma(target, ConvMmaOperands::HalfPair, tile, None, &[])
            .map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        functions.push((tile, module.function(&kernel.descriptor.name)?));
        keep.push(module);
    }
    let registers: Vec<String> = functions
        .iter()
        .map(|(tile, function)| {
            function
                .attributes()
                .map(|a| format!("{tile:?}: {} registers", a.registers))
        })
        .collect::<Result<_, _>>()?;
    println!("{}", registers.join(", "));
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!("target {target:?}; median us of one launch by tile (the rule's tile marked *)");
    for (name, c, m, side_k, stride, side) in SHAPES {
        let pad = side_k / 2;
        let out_side = (side + 2 * pad - side_k) / stride + 1;
        for images in IMAGES {
            let (nx, nw, no) = (
                images * c * side * side,
                m * c * side_k * side_k,
                images * m * out_side * out_side,
            );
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
            let words: Vec<u32> = [
                c, side, side, m, c, m, side_k, side_k, out_side, out_side, pad, pad, stride,
                stride, 1, no, 1, 1,
            ]
            .iter()
            .map(|v| *v as u32)
            .collect();
            let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
            args.extend(words.iter().map(|v| Arg::U32(*v)));
            let mut reference = Vec::new();
            for (tile, function) in &functions {
                let blocks = (conv_mma_threads(no, m, *tile) / u64::from(CONV_MMA_BLOCK)) as u32;
                out.write(&vec![0xff_u8; no as usize * 4])?;
                function.launch([blocks, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &args, None)?;
                card.synchronize()?;
                let mut got = vec![0_u8; no as usize * 4];
                out.read(&mut got)?;
                if reference.is_empty() {
                    reference = got;
                } else if got != reference {
                    return Err(
                        format!("{name} x {images}: {tile:?} differs from the wide tile").into(),
                    );
                }
            }
            let mut samples = vec![Vec::new(); functions.len()];
            for _ in 0..5 {
                for (slot, (tile, function)) in functions.iter().enumerate() {
                    let blocks =
                        (conv_mma_threads(no, m, *tile) / u64::from(CONV_MMA_BLOCK)) as u32;
                    for _ in 0..5 {
                        function.launch([blocks, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &args, None)?;
                    }
                    start.record(None)?;
                    for _ in 0..50 {
                        function.launch([blocks, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &args, None)?;
                    }
                    stop.record(None)?;
                    stop.synchronize()?;
                    samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
                }
            }
            let chosen = conv_mma_tile(target, m, out_side * out_side);
            let mut line = format!("{name} x {images}:");
            for (slot, (tile, _)) in functions.iter().enumerate() {
                samples[slot].sort_by(f64::total_cmp);
                let mark = if *tile == chosen { "*" } else { " " };
                line += &format!(" {tile:?}{mark} {:7.1}", samples[slot][2]);
            }
            println!("{line}  bits equal");
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
