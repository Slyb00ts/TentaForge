// =============================================================================
// File: graph_conv_mma_split_rows.rs
// Description: Times, diagnostic, the matrix unit's Conv under the pairs (`graph_conv_mma_f16x3`) whole against the same Conv cut
//              along its sum (`conv_mma_split`) and its combine (`conv_split_combine_f32`: the slices in order, then the bias), both
//              launches counted, on the matrix-unit Convs one request of YOLOv8n-pose, YOLOv11n-face and the Supertonic-3 voice
//              reaches with fewer than about two waves of tiles: the rows of the split's per-target rule are read from it. Checks
//              each split: the combined answer within the pairs' bound (1e-5 relative) of the whole Conv, and the first image's
//              combined bits the same computed alone and inside a launch of at least two images. The median of five rounds of
//              500 launches. An
//              argument N runs the vision shapes N images a launch (a call of N requests; the voice's shapes keep their rows).
//              Prints one line a shape and `failures: N`.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example graph_conv_mma_split_rows -- [images]
// =============================================================================

/// `(images, channels, height, width, filters, kernel_h, kernel_w, stride, pad)`: a Conv as one request runs it.
#[cfg(any(target_os = "linux", windows))]
type Shape = (u64, u64, u64, u64, u64, u64, u64, u64, u64);

/// The Convs as one request runs them.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [Shape; 18] = [
    // YOLOv8n-pose and YOLOv11n-face at 640 x 640, one image
    (1, 128, 20, 20, 128, 3, 3, 1, 1),
    (1, 128, 40, 40, 128, 3, 3, 2, 1),
    (1, 64, 40, 40, 64, 3, 3, 1, 1),
    (1, 128, 40, 40, 64, 3, 3, 1, 1),
    (1, 32, 40, 40, 32, 3, 3, 1, 1),
    (1, 128, 40, 40, 256, 3, 3, 2, 1),
    (1, 128, 40, 40, 51, 3, 3, 1, 1),
    (1, 128, 80, 80, 128, 3, 3, 2, 1),
    (1, 256, 20, 20, 256, 1, 1, 1, 0),
    (1, 512, 20, 20, 256, 1, 1, 1, 0),
    (1, 64, 80, 80, 128, 3, 3, 2, 1),
    (1, 384, 40, 40, 128, 1, 1, 1, 0),
    (1, 64, 80, 80, 64, 3, 3, 1, 1),
    // the Supertonic-3 estimator (two rows) and vocoder (one) at the 96- and 576-position buckets
    (2, 2048, 1, 96, 512, 1, 1, 1, 0),
    (2, 512, 1, 96, 2048, 1, 1, 1, 0),
    (2, 2048, 1, 160, 512, 1, 1, 1, 0),
    (2, 2048, 1, 256, 512, 1, 1, 1, 0),
    (1, 2048, 1, 576, 512, 1, 1, 1, 0),
];

#[cfg(any(target_os = "linux", windows))]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::driver::{Arg, DeviceBuffer, Driver, Function};
    use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
        CONV_MMA_BLOCK, ConvMmaOperands, ConvMmaTile, conv_mma, conv_mma_split,
        conv_mma_split_blocks, conv_mma_split_k, conv_mma_threads,
    };
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        conv_split_combine_f32, launch_config,
    };
    use tenta_backend_nvidia::kernel::Target;

    let vision_images: u64 = std::env::args()
        .nth(1)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(1);
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let mut keep = Vec::new();
    let mut load = |kernel: Result<tenta_backend_nvidia::emitter::PtxKernel, String>| -> Result<Function, Box<dyn std::error::Error>> {
        let kernel = kernel?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        keep.push(module);
        Ok(function)
    };
    let operands = ConvMmaOperands::HalfPair;
    let whole = load(
        conv_mma(target, operands, ConvMmaTile::Wide, None, &[]).map_err(|e| format!("{e:?}")),
    )?;
    let split = load(conv_mma_split(target, operands, &[]).map_err(|e| format!("{e:?}")))?;
    let combine = load(conv_split_combine_f32(target, None, &[]).map_err(|e| format!("{e:?}")))?;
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
    let read =
        |buffer: &DeviceBuffer, count: u64| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let mut bytes = vec![0_u8; (count * 4) as usize];
            buffer.read(&mut bytes)?;
            Ok(floats(&bytes))
        };
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let time = |run: &dyn Fn() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
        let mut samples = Vec::new();
        for _ in 0..5 {
            for _ in 0..5 {
                run()?;
            }
            start.record(None)?;
            for _ in 0..500 {
                run()?;
            }
            stop.record(None)?;
            stop.synchronize()?;
            samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 2.0);
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[2])
    };
    let mut failures = 0;
    println!(
        "target {target:?}; pairs; us = one Conv: whole = conv_mma, S n = the split and its combine; tiles = one image's 64 x 64 tiles; k = channels * kernel"
    );
    for (images, c, h, w, m, kh, kw, stride, pad) in SHAPES {
        // the vision shapes (one image as one request runs them) take the argument's images
        let images = if h > 1 { vision_images } else { images };
        let (ho, wo) = (
            (h + 2 * pad - kh) / stride + 1,
            (w + 2 * pad - kw) / stride + 1,
        );
        let k = c * kh * kw;
        let tiles = (ho * wo).div_ceil(64) * m.div_ceil(64);
        // the inputs of a launch of `images`, of a checked launch of at least two (its first images the timed launch's), and of
        // one image (the first)
        let checked = images.max(2);
        let x_bytes = draw(checked * c * h * w);
        let one_len = (c * h * w * 4) as usize;
        let x = card.alloc(one_len * images as usize)?;
        x.write(&x_bytes[..one_len * images as usize])?;
        let x_checked = card.alloc(x_bytes.len())?;
        x_checked.write(&x_bytes)?;
        let x_one = card.alloc(one_len)?;
        x_one.write(&x_bytes[..one_len])?;
        let weights = card.alloc((m * k * 4) as usize)?;
        weights.write(&draw(m * k))?;
        let bias = card.alloc((m * 4) as usize)?;
        bias.write(&draw(m))?;
        let words = |total: u64| -> Vec<u32> {
            [
                c, h, w, m, c, m, kh, kw, ho, wo, pad, pad, stride, stride, 1, total, 1, 1,
            ]
            .iter()
            .map(|v| *v as u32)
            .collect()
        };
        let total = images * m * ho * wo;
        let one_total = m * ho * wo;
        let checked_total = checked * one_total;
        let out = card.alloc((total * 4) as usize)?;
        let out_one = card.alloc((one_total * 4) as usize)?;
        let out_checked = card.alloc((checked_total * 4) as usize)?;
        let parts = card.alloc((8 * checked_total * 4) as usize)?;
        let whole_words = words(total);
        let whole_run = || -> Result<(), Box<dyn std::error::Error>> {
            let mut args = vec![
                Arg::Ptr(&x),
                Arg::Ptr(&weights),
                Arg::Ptr(&bias),
                Arg::Ptr(&out),
            ];
            args.extend(whole_words.iter().map(|v| Arg::U32(*v)));
            whole.launch(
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
            Ok(())
        };
        whole_run()?;
        card.synchronize()?;
        let reference = read(&out, total)?;
        let norm = reference
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        let whole_us = time(&whole_run)?;
        let mut line = format!(
            "{images} x {c:4} -> {m:4} {kh}x{kw} s{stride} {h:3}x{w:3} (tiles {tiles:3}, k {k:5}): whole {whole_us:6.1} us"
        );
        let mut best = (whole_us, 1_u64);
        for wanted in [2_u64, 3, 4, 6, 8] {
            let (split_k, used) = conv_mma_split_k(k, wanted);
            if used < 2 || used < wanted {
                continue;
            }
            // one launch pair over `count` images into `into`, then its combine into `result`
            let pair = |input: &DeviceBuffer,
                        into: &DeviceBuffer,
                        result: &DeviceBuffer,
                        count_total: u64|
             -> Result<(), Box<dyn std::error::Error>> {
                let mut split_words = words(count_total);
                split_words.push(split_k as u32);
                let mut args = vec![
                    Arg::Ptr(input),
                    Arg::Ptr(&weights),
                    Arg::Ptr(&bias),
                    Arg::Ptr(into),
                ];
                args.extend(split_words.iter().map(|v| Arg::U32(*v)));
                split.launch(
                    [conv_mma_split_blocks(count_total, m, used) as u32, 1, 1],
                    [CONV_MMA_BLOCK, 1, 1],
                    0,
                    &args,
                    None,
                )?;
                let mut combine_words = words(count_total);
                combine_words.push(used as u32);
                let mut args = vec![Arg::Ptr(into), Arg::Ptr(&bias), Arg::Ptr(result)];
                args.extend(combine_words.iter().map(|v| Arg::U32(*v)));
                let config = launch_config(count_total).map_err(|e| format!("{e:?}"))?;
                combine.launch(config.grid, config.block, 0, &args, None)?;
                Ok(())
            };
            pair(&x, &parts, &out, total)?;
            card.synchronize()?;
            let combined = read(&out, total)?;
            pair(&x_one, &parts, &out_one, one_total)?;
            card.synchronize()?;
            let alone = read(&out_one, one_total)?;
            pair(&x_checked, &parts, &out_checked, checked_total)?;
            card.synchronize()?;
            let inside = read(&out_checked, one_total)?;
            let error = combined
                .iter()
                .zip(&reference)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum::<f64>()
                .sqrt()
                / norm.max(f64::MIN_POSITIVE);
            let same = alone
                .iter()
                .zip(&inside)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let ok = error <= 1e-5 && same && combined.iter().all(|v| v.is_finite());
            if !ok {
                failures += 1;
            }
            let us = time(&|| pair(&x, &parts, &out, total))?;
            if us < best.0 {
                best = (us, used);
            }
            line += &format!(" | S {used} {us:6.1}{}", if ok { "" } else { " FAIL" });
        }
        line += &format!(" | best S {} ({:.2}x)", best.1, whole_us / best.0);
        println!("{line}");
    }
    println!("failures: {failures}");
    if failures > 0 {
        return Err(format!("{failures} failures").into());
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
