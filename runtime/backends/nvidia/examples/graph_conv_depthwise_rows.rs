// =============================================================================
// File: graph_conv_depthwise_rows.rs
// Description: Times the depthwise Conv (`conv_depthwise_f32`) against the general kernel (`conv_f32`) on the depthwise Convs
//              PP-OCR v5's detection serves at 960 x 960 (3x3 and 5x5, strides 1 and 2) and on the Supertonic-3 voice's one-row Convs (1x5 and
//              1x7, dilations 1 to 8, the widths its buckets serve), and holds the depthwise kernel's outputs to the general kernel's bits. Prints
//              each kernel's median time and marks the one `depthwise_runs` chooses. Diagnostic: one launch at a time, no graph, no tail; a kernel's time is the median of
//              five alternated rounds of 100 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example graph_conv_depthwise_rows
// =============================================================================

/// `(name, images, channels, height, width, kernel, stride, dilation, pad)`: the same stride, dilation and pad on both axes of a plane, along
/// the row alone for a one-row Conv.
#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::type_complexity)]
const SHAPES: [(&str, u64, u64, u64, u64, [u64; 2], u64, u64, u64); 16] = [
    ("ppocr 32 3x3 s2 480", 1, 32, 480, 480, [3, 3], 2, 1, 1),
    ("ppocr 48 3x3 240", 1, 48, 240, 240, [3, 3], 1, 1, 1),
    ("ppocr 48 3x3 s2 240", 1, 48, 240, 240, [3, 3], 2, 1, 1),
    ("ppocr 96 3x3 120", 1, 96, 120, 120, [3, 3], 1, 1, 1),
    ("ppocr 96 3x3 s2 120", 1, 96, 120, 120, [3, 3], 2, 1, 1),
    ("ppocr 192 5x5 60", 1, 192, 60, 60, [5, 5], 1, 1, 2),
    ("ppocr 192 5x5 s2 60", 1, 192, 60, 60, [5, 5], 2, 1, 2),
    ("ppocr 384 5x5 30", 1, 384, 30, 30, [5, 5], 1, 1, 2),
    ("voice 512 1x5 to 96", 1, 512, 1, 100, [1, 5], 1, 1, 0),
    ("voice 512 1x5 d8 to 96", 1, 512, 1, 128, [1, 5], 1, 8, 0),
    (
        "voice 512 1x5 to 96, 2 rows",
        2,
        512,
        1,
        100,
        [1, 5],
        1,
        1,
        0,
    ),
    ("voice 256 1x5 to 128", 1, 256, 1, 132, [1, 5], 1, 1, 0),
    ("voice 256 1x5 d4 to 128", 1, 256, 1, 144, [1, 5], 1, 4, 0),
    ("voice 64 1x5 to 129", 1, 64, 1, 133, [1, 5], 1, 1, 0),
    ("voice 512 1x7 to 576", 1, 512, 1, 582, [1, 7], 1, 1, 0),
    ("voice 512 1x7 d4 to 576", 1, 512, 1, 600, [1, 7], 1, 4, 0),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        GRAPH_KERNEL_BLOCK, conv_depthwise_f32, conv_depthwise_threads, conv_f32, depthwise_runs,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let e = |error| format!("{error:?}");
    let mut keep = Vec::new();
    let general = {
        let kernel = conv_f32(target, None, &[]).map_err(e)?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        keep.push(module);
        function
    };
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!(
        "target {target:?}; median us of one launch: the general kernel, then the depthwise kernel (the rule's choice marked *)"
    );
    for (name, images, c, h, w, kernel, stride, dilation, pad) in SHAPES {
        let row = h == 1;
        let (pad_h, stride_h, dilation_h) = if row {
            (0, 1, 1)
        } else {
            (pad, stride, dilation)
        };
        let ho = (h + 2 * pad_h - (kernel[0] - 1) * dilation_h - 1) / stride_h + 1;
        let wo = (w + 2 * pad - (kernel[1] - 1) * dilation - 1) / stride + 1;
        let total = images * c * ho * wo;
        let x: Vec<u8> = (0..images * c * h * w)
            .flat_map(|_| value().to_le_bytes())
            .collect();
        let wt: Vec<u8> = (0..c * kernel[0] * kernel[1])
            .flat_map(|_| value().to_le_bytes())
            .collect();
        let bias: Vec<u8> = (0..c).flat_map(|_| value().to_le_bytes()).collect();
        let (xb, wb, bb, out) = (
            card.alloc(x.len())?,
            card.alloc(wt.len())?,
            card.alloc(bias.len())?,
            card.alloc(total as usize * 4)?,
        );
        xb.write(&x)?;
        wb.write(&wt)?;
        bb.write(&bias)?;
        let words: Vec<u32> = [
            c, h, w, c, 1, 1, kernel[0], kernel[1], ho, wo, pad_h, pad, stride_h, stride, 1, total,
            dilation_h, dilation,
        ]
        .iter()
        .map(|v| *v as u32)
        .collect();
        let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
        args.extend(words.iter().map(|v| Arg::U32(*v)));
        let ptx = conv_depthwise_f32(target, [kernel[0] as u32, kernel[1] as u32], None, &[])
            .map_err(e)?;
        let module = card.load_ptx(ptx.image.text())?;
        let depthwise = module.function(&ptx.descriptor.name)?;
        keep.push(module);
        let (general_mark, depthwise_mark) = if depthwise_runs(ho) {
            ("", "*")
        } else {
            ("*", "")
        };
        let kernels = [
            (format!("general{general_mark}"), &general, total),
            (
                format!("depthwise{depthwise_mark}"),
                &depthwise,
                conv_depthwise_threads(images * c, ho, wo),
            ),
        ];
        let blocks = |threads: u64| threads.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32;
        let mut reference = Vec::new();
        for (label, function, threads) in &kernels {
            out.write(&vec![0xff_u8; total as usize * 4])?;
            function.launch(
                [blocks(*threads), 1, 1],
                [GRAPH_KERNEL_BLOCK, 1, 1],
                0,
                &args,
                None,
            )?;
            card.synchronize()?;
            let mut got = vec![0_u8; total as usize * 4];
            out.read(&mut got)?;
            if reference.is_empty() {
                reference = got;
            } else if got != reference {
                return Err(format!("{name}: {label} differs from the general kernel").into());
            }
        }
        let mut samples = vec![Vec::new(); kernels.len()];
        for _ in 0..5 {
            for (slot, (_, function, threads)) in kernels.iter().enumerate() {
                for _ in 0..10 {
                    function.launch(
                        [blocks(*threads), 1, 1],
                        [GRAPH_KERNEL_BLOCK, 1, 1],
                        0,
                        &args,
                        None,
                    )?;
                }
                start.record(None)?;
                for _ in 0..100 {
                    function.launch(
                        [blocks(*threads), 1, 1],
                        [GRAPH_KERNEL_BLOCK, 1, 1],
                        0,
                        &args,
                        None,
                    )?;
                }
                stop.record(None)?;
                stop.synchronize()?;
                samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 10.0);
            }
        }
        let mut line = format!("{name} ({ho}x{wo}):");
        for (slot, (label, _, _)) in kernels.iter().enumerate() {
            samples[slot].sort_by(f64::total_cmp);
            line += &format!(" {label} {:7.1}", samples[slot][2]);
        }
        println!("{line}  bits equal");
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
