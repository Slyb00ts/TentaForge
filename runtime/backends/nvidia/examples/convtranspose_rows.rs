// =============================================================================
// File: convtranspose_rows.rs
// Description: Times the ConvTranspose kernel (`convtranspose_f32`) at every count of filters a thread on the two ConvTransposes of PP-OCR v5's
//              detection head at its served 960 x 960 input (24 to 24 filters, 240 to 480 a side; 24 to 1, 480 to 960 a side), one, two and four
//              images a launch, and holds every count's outputs to the bits of one filter a thread. Prints each kernel's median time and the
//              rate of the bytes it must move (the input, the weights and the output once each). Diagnostic: one launch at a time, no graph, no
//              tail; a kernel's time is the median of five alternated rounds of 100 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example convtranspose_rows
// =============================================================================

/// `(name, images, channels, filters, input side)`: a 2 x 2 window of stride 2, the output twice the input's side.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u64, u64, u64, u64); 6] = [
    ("24->24 to 480", 1, 24, 24, 240),
    ("24->24 to 480", 2, 24, 24, 240),
    ("24->24 to 480", 4, 24, 24, 240),
    ("24->1 to 960", 1, 24, 1, 480),
    ("24->1 to 960", 2, 24, 1, 480),
    ("24->1 to 960", 4, 24, 1, 480),
];

/// The counts of filters a thread timed.
#[cfg(any(target_os = "linux", windows))]
const PER_THREAD: [u32; 6] = [1, 2, 3, 4, 6, 8];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        GRAPH_KERNEL_BLOCK, convtranspose_f32, convtranspose_threads,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let mut keep = Vec::new();
    let mut functions = Vec::new();
    for per_thread in PER_THREAD {
        let kernel =
            convtranspose_f32(target, per_thread, None, &[]).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        functions.push((per_thread, module.function(&kernel.descriptor.name)?));
        keep.push(module);
    }
    let registers: Vec<String> = functions
        .iter()
        .map(|(per_thread, function)| {
            function
                .attributes()
                .map(|a| format!("{per_thread}: {} registers", a.registers))
        })
        .collect::<Result<_, _>>()?;
    println!("{}", registers.join(", "));
    let (start, stop) = (card.create_event()?, card.create_event()?);
    // a value of every bit pattern's neighbourhood: an LCG over small signed numbers
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!(
        "target {target:?}; median us of one launch by filters a thread (GB/s of the bytes the kernel must move)"
    );
    for (name, images, c, m, side) in SHAPES {
        let (nx, nw, no) = (
            images * c * side * side,
            c * m * 4,
            images * m * side * side * 4,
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
        let words: Vec<u32> = [c, side, side, m, 2, 2, side * 2, side * 2, 1, no]
            .iter()
            .map(|v| *v as u32)
            .collect();
        let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
        args.extend(words.iter().map(|v| Arg::U32(*v)));
        let launch = |per_thread: u32| -> [u32; 2] {
            let threads = convtranspose_threads(no, m, 4, per_thread);
            [
                threads.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32,
                GRAPH_KERNEL_BLOCK,
            ]
        };
        // every count's outputs against one filter a thread's
        let mut reference = Vec::new();
        for (per_thread, function) in &functions {
            let [blocks, block] = launch(*per_thread);
            out.write(&vec![0xff_u8; no as usize * 4])?;
            function.launch([blocks, 1, 1], [block, 1, 1], 0, &args, None)?;
            card.synchronize()?;
            let mut got = vec![0_u8; no as usize * 4];
            out.read(&mut got)?;
            if reference.is_empty() {
                reference = got;
            } else if got != reference {
                return Err(
                    format!("{name} x {images}: {per_thread} filters a thread differ").into(),
                );
            }
        }
        let mut samples = vec![Vec::new(); functions.len()];
        for _ in 0..5 {
            for (slot, (per_thread, function)) in functions.iter().enumerate() {
                let [blocks, block] = launch(*per_thread);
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
        let bytes = ((nx + nw + m + no) * 4) as f64;
        let mut line = format!("{name} x {images}:");
        for (slot, (per_thread, _)) in functions.iter().enumerate() {
            samples[slot].sort_by(f64::total_cmp);
            let us = samples[slot][2];
            line += &format!(" {per_thread}: {us:7.1} ({:4.0})", bytes / us / 1e3);
        }
        println!("{line}  bits equal");
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
