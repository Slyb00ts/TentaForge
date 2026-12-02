// =============================================================================
// File: graph_conv_mma_split_check.rs
// Description: Checks and times the matrix unit's Conv cut along its sum (`graph_conv_mma_split_*`, `conv_mma_split`) on the card, in
//              each operand mode. Checks: one split and the bias answer `conv_mma`'s bits; S splits combined on the host (the slices
//              added in order from slice 0, then the bias the split must not read) are within the mode's bound of the f32 Conv (pairs 1e-5, f16 1e-3, bf16 1e-2); the first
//              image's slices are the same bits computed alone and inside the batch of every image. Times, diagnostic (the median of
//              five alternated rounds of 50 launches; the combine is not timed): the Supertonic-3 pointwise shapes at S = 1, 2, 4, 8.
//              Prints one line a shape and `failures: N`.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example graph_conv_mma_split_check
// =============================================================================

/// `(images, channels, filters, pixels, timed)`: 1x1 Convs of one-row images.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(u64, u64, u64, u64, bool); 7] = [
    (1, 40, 24, 37, false),
    (3, 100, 70, 65, false),
    (2, 2048, 512, 96, true),
    (2, 512, 2048, 96, true),
    (1, 2048, 512, 576, true),
    (1, 512, 2048, 576, true),
    (2, 512, 144, 96, true),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, Driver};
    use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
        CONV_MMA_BLOCK, ConvMmaOperands, ConvMmaTile, conv_mma, conv_mma_split,
        conv_mma_split_blocks, conv_mma_split_k, conv_mma_threads,
    };
    use tenta_backend_nvidia::emitter::kernels::graph_program::{GRAPH_KERNEL_BLOCK, conv_f32};
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let mut keep = Vec::new();
    let mut load = |kernel: Result<tenta_backend_nvidia::emitter::PtxKernel, _>| -> Result<_, Box<dyn std::error::Error>> {
        let kernel = kernel.map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        keep.push(module);
        Ok(function)
    };
    let exact = load(conv_f32(target, None, &[]))?;
    let mut modes = Vec::new();
    for (operands, bound) in [
        (ConvMmaOperands::HalfPair, 1e-5),
        (ConvMmaOperands::Half, 1e-3),
        (ConvMmaOperands::Brain, 1e-2),
    ] {
        modes.push((
            operands,
            bound,
            load(conv_mma(target, operands, ConvMmaTile::Wide, None, &[]))?,
            load(conv_mma_split(target, operands, &[]))?,
        ));
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = |count: u64| -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).to_le_bytes()
            })
            .collect()
    };
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut failures = 0;
    println!(
        "target {target:?}; error = |combined - f32| / |f32|; us = one split launch, the combine not counted"
    );
    for (images, c, m, plane, timed) in SHAPES {
        let total = images * m * plane;
        let x = card.alloc((images * c * plane * 4) as usize)?;
        let x_bytes = draw(images * c * plane);
        x.write(&x_bytes)?;
        let w = card.alloc((m * c * 4) as usize)?;
        w.write(&draw(m * c))?;
        // a bias the split must not read: the combine adds it once, after the slices
        let bias = card.alloc((m * 4) as usize)?;
        let bias_bytes = draw(m);
        bias.write(&bias_bytes)?;
        let bias_values = floats(&bias_bytes);
        let out = card.alloc((8 * total * 4) as usize)?;
        let words = |images: u64, total: u64, split_k: Option<u64>| -> Vec<u32> {
            let _ = images;
            let mut v: Vec<u32> = [
                c, 1, plane, m, c, m, 1, 1, 1, plane, 0, 0, 1, 1, 1, total, 1, 1,
            ]
            .iter()
            .map(|v| *v as u32)
            .collect();
            v.extend(split_k.map(|s| s as u32));
            v
        };
        let read = |count: u64| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let mut bytes = vec![0_u8; (count * 4) as usize];
            out.read(&mut bytes)?;
            Ok(floats(&bytes))
        };
        let whole = words(images, total, None);
        let mut args = vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&bias), Arg::Ptr(&out)];
        args.extend(whole.iter().map(|v| Arg::U32(*v)));
        exact.launch(
            [total.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32, 1, 1],
            [GRAPH_KERNEL_BLOCK, 1, 1],
            0,
            &args,
            None,
        )?;
        card.synchronize()?;
        let reference = read(total)?;
        let norm = reference
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        for (operands, bound, whole_kernel, split_kernel) in &modes {
            whole_kernel.launch(
                [
                    (conv_mma_threads(total, m, ConvMmaTile::Wide) / u64::from(CONV_MMA_BLOCK))
                        as u32,
                    1,
                    1,
                ],
                [CONV_MMA_BLOCK, 1, 1],
                0,
                &args,
                None,
            )?;
            card.synchronize()?;
            let unsplit = read(total)?;
            let mut line = format!(
                "{images} x {c:4} -> {m:4} at {plane:3} {:>26}:",
                operands.split_kernel_name()
            );
            for splits in [1_u64, 2, 4, 8] {
                // a split's share: the sum cut into `splits` shares of whole stages
                let (split_k, used) = conv_mma_split_k(c, splits);
                let split_words = words(images, total, Some(split_k));
                let mut split_args =
                    vec![Arg::Ptr(&x), Arg::Ptr(&w), Arg::Ptr(&bias), Arg::Ptr(&out)];
                split_args.extend(split_words.iter().map(|v| Arg::U32(*v)));
                let blocks = conv_mma_split_blocks(total, m, used) as u32;
                out.write(&vec![0xff_u8; (used * total * 4) as usize])?;
                split_kernel.launch(
                    [blocks, 1, 1],
                    [CONV_MMA_BLOCK, 1, 1],
                    0,
                    &split_args,
                    None,
                )?;
                card.synchronize()?;
                let slices = read(used * total)?;
                let combined: Vec<f32> = (0..total as usize)
                    .map(|i| {
                        let mut sum = slices[i];
                        for s in 1..used as usize {
                            sum += slices[s * total as usize + i];
                        }
                        sum + bias_values[(i / plane as usize) % m as usize]
                    })
                    .collect();
                let error = combined
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / norm.max(f64::MIN_POSITIVE);
                let finite = combined.iter().all(|v| v.is_finite());
                let one_is_whole = used > 1
                    || combined
                        .iter()
                        .zip(&unsplit)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                // the first image alone: its own inputs, its own slices, the same bits as inside the batch
                let one_total = m * plane;
                let x_one = card.alloc((c * plane * 4) as usize)?;
                x_one.write(&x_bytes[..(c * plane * 4) as usize])?;
                let alone_out = card.alloc((used * one_total * 4) as usize)?;
                let alone_words = words(1, one_total, Some(split_k));
                let mut alone_args = vec![
                    Arg::Ptr(&x_one),
                    Arg::Ptr(&w),
                    Arg::Ptr(&bias),
                    Arg::Ptr(&alone_out),
                ];
                alone_args.extend(alone_words.iter().map(|v| Arg::U32(*v)));
                split_kernel.launch(
                    [conv_mma_split_blocks(one_total, m, used) as u32, 1, 1],
                    [CONV_MMA_BLOCK, 1, 1],
                    0,
                    &alone_args,
                    None,
                )?;
                card.synchronize()?;
                let mut bytes = vec![0_u8; (used * one_total * 4) as usize];
                alone_out.read(&mut bytes)?;
                let alone = floats(&bytes);
                let same = (0..used as usize).all(|s| {
                    (0..one_total as usize).all(|i| {
                        alone[s * one_total as usize + i].to_bits()
                            == slices[s * total as usize + i].to_bits()
                    })
                });
                let ok = finite && error <= *bound && one_is_whole && same;
                if !ok {
                    failures += 1;
                }
                let us = if timed {
                    let mut samples = Vec::new();
                    for _ in 0..5 {
                        for _ in 0..5 {
                            split_kernel.launch(
                                [blocks, 1, 1],
                                [CONV_MMA_BLOCK, 1, 1],
                                0,
                                &split_args,
                                None,
                            )?;
                        }
                        start.record(None)?;
                        for _ in 0..50 {
                            split_kernel.launch(
                                [blocks, 1, 1],
                                [CONV_MMA_BLOCK, 1, 1],
                                0,
                                &split_args,
                                None,
                            )?;
                        }
                        stop.record(None)?;
                        stop.synchronize()?;
                        samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
                    }
                    samples.sort_by(f64::total_cmp);
                    format!(" {:6.1} us", samples[2])
                } else {
                    String::new()
                };
                line += &format!(
                    " | S {used} ({blocks} blocks){us} err {error:.1e}{}",
                    if ok { "" } else { " FAIL" }
                );
            }
            println!("{line}");
        }
    }
    println!("failures: {failures}");
    if failures > 0 {
        return Err(format!("{failures} failures").into());
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
