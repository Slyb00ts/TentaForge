// =============================================================================
// File: graph_conv_mma_gelu.rs
// Description: Times, diagnostic, the matrix unit's Conv with the erf GELU in its epilogue (`conv_mma` with a tail of the chain
//              x * (erf(x / s) + 1) * h, as the shared planner groups Supertonic-3's pointwise Convs and their GELU) against the same
//              Conv with no tail followed by the chain kernel (`chain_f32`) that the tail replaces, in each operand mode, on the
//              Supertonic-3 estimator's pointwise shapes. The fused result is checked bit for bit against the two kernels. With a
//              directory argument each kernel's PTX is written there (for `ptxas -v` to report registers and spills).
//              The median of five alternated rounds of 50 launches. Prints one line a shape and mode and `failures: N`.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example graph_conv_mma_gelu -- [ptx dir]
// =============================================================================

/// `(images, channels, filters, pixels)`: 1x1 Convs of one-row images.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(u64, u64, u64, u64); 4] = [
    (2, 512, 2048, 96),
    (1, 512, 2048, 576),
    (2, 2048, 512, 96),
    (1, 2048, 512, 576),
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
        CONV_MMA_BLOCK, ConvMmaOperands, ConvMmaTile, ConvTail, TailInput, conv_mma,
        conv_mma_threads,
    };
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        ChainOp, ChainSrc, ChainStep, chain_f32, launch_config,
    };
    use tenta_backend_nvidia::kernel::Target;

    let ptx_dir = std::env::args().nth(1).map(std::path::PathBuf::from);
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let step = |op, lhs, rhs| ChainStep { op, lhs, rhs };
    // the GELU as the planner groups it: (x / s), erf, + 1, x * that, * h
    let steps = vec![
        step(ChainOp::Div, ChainSrc::In(0), ChainSrc::In(1)),
        step(ChainOp::Erf, ChainSrc::Acc, ChainSrc::Acc),
        step(ChainOp::Add, ChainSrc::Acc, ChainSrc::In(2)),
        step(ChainOp::Mul, ChainSrc::In(0), ChainSrc::Acc),
        step(ChainOp::Mul, ChainSrc::Acc, ChainSrc::In(3)),
    ];
    let classes = vec![
        TailInput::Conv,
        TailInput::Scalar,
        TailInput::Scalar,
        TailInput::Scalar,
    ];
    let mut keep = Vec::new();
    let mut load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
        if let Some(dir) = &ptx_dir {
            std::fs::write(
                dir.join(format!("{}.ptx", kernel.descriptor.name)),
                kernel.image.text(),
            )?;
        }
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        keep.push(module);
        Ok(function)
    };
    let chain = load(
        chain_f32(target, "graph_chain_gelu", classes.len(), &[], &steps, &[])
            .map_err(|e| format!("{e:?}"))?,
    )?;
    let mut modes = Vec::new();
    for operands in [ConvMmaOperands::HalfPair, ConvMmaOperands::Half] {
        let tail = ConvTail {
            name: format!("{}_gelu", operands.kernel_name()),
            inputs: classes.clone(),
            steps: steps.clone(),
        };
        modes.push((
            operands,
            load(
                conv_mma(target, operands, ConvMmaTile::Wide, None, &[])
                    .map_err(|e| format!("{e:?}"))?,
            )?,
            load(
                conv_mma(target, operands, ConvMmaTile::Wide, Some(&tail), &[])
                    .map_err(|e| format!("{e:?}"))?,
            )?,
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
    let scalar = |value: f32| -> Result<_, Box<dyn std::error::Error>> {
        let buffer = card.alloc(4)?;
        buffer.write(&value.to_le_bytes())?;
        Ok(buffer)
    };
    // the GELU's constants: sqrt(2), 1 and 1/2
    let (s, one, h) = (
        scalar(std::f32::consts::SQRT_2)?,
        scalar(1.0)?,
        scalar(0.5)?,
    );
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut failures = 0;
    println!(
        "target {target:?}; us = one launch; apart = the Conv alone then the chain kernel; fused = the Conv with the GELU in its epilogue"
    );
    for (images, c, m, plane) in SHAPES {
        let total = images * m * plane;
        let x = card.alloc((images * c * plane * 4) as usize)?;
        x.write(&draw(images * c * plane))?;
        let w = card.alloc((m * c * 4) as usize)?;
        w.write(&draw(m * c))?;
        let bias = card.alloc((m * 4) as usize)?;
        bias.write(&draw(m))?;
        let (conv_out, chain_out, fused_out) = (
            card.alloc((total * 4) as usize)?,
            card.alloc((total * 4) as usize)?,
            card.alloc((total * 4) as usize)?,
        );
        let words: Vec<u32> = [
            c, 1, plane, m, c, m, 1, 1, 1, plane, 0, 0, 1, 1, 1, total, 1, 1,
        ]
        .iter()
        .map(|v| *v as u32)
        .collect();
        let blocks =
            (conv_mma_threads(total, m, ConvMmaTile::Wide) / u64::from(CONV_MMA_BLOCK)) as u32;
        let chain_cfg = launch_config(total).map_err(|e| format!("{e:?}"))?;
        for (operands, plain, fused) in &modes {
            let mut conv_args = vec![
                Arg::Ptr(&x),
                Arg::Ptr(&w),
                Arg::Ptr(&bias),
                Arg::Ptr(&conv_out),
            ];
            conv_args.extend(words.iter().map(|v| Arg::U32(*v)));
            let mut chain_args = vec![
                Arg::Ptr(&conv_out),
                Arg::Ptr(&s),
                Arg::Ptr(&one),
                Arg::Ptr(&h),
                Arg::Ptr(&chain_out),
            ];
            chain_args.extend(
                [
                    [1, total as u32, u32::MAX],
                    [1, 1, u32::MAX],
                    [1, 1, u32::MAX],
                    [1, 1, u32::MAX],
                ]
                .iter()
                .flatten()
                .map(|v| Arg::U32(*v)),
            );
            chain_args.push(Arg::U32(total as u32));
            let mut fused_args = vec![
                Arg::Ptr(&x),
                Arg::Ptr(&w),
                Arg::Ptr(&bias),
                Arg::Ptr(&fused_out),
                Arg::Ptr(&s),
                Arg::Ptr(&one),
                Arg::Ptr(&h),
            ];
            fused_args.extend(words.iter().map(|v| Arg::U32(*v)));
            let apart = || -> Result<(), Box<dyn std::error::Error>> {
                plain.launch([blocks, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &conv_args, None)?;
                chain.launch(chain_cfg.grid, chain_cfg.block, 0, &chain_args, None)?;
                Ok(())
            };
            let together = || -> Result<(), Box<dyn std::error::Error>> {
                fused.launch([blocks, 1, 1], [CONV_MMA_BLOCK, 1, 1], 0, &fused_args, None)?;
                Ok(())
            };
            apart()?;
            together()?;
            card.synchronize()?;
            let (mut a, mut b) = (
                vec![0_u8; (total * 4) as usize],
                vec![0_u8; (total * 4) as usize],
            );
            chain_out.read(&mut a)?;
            fused_out.read(&mut b)?;
            let same = a == b;
            if !same {
                failures += 1;
            }
            let time = |run: &dyn Fn() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
                let mut samples = Vec::new();
                for _ in 0..5 {
                    for _ in 0..5 {
                        run()?;
                    }
                    start.record(None)?;
                    for _ in 0..50 {
                        run()?;
                    }
                    stop.record(None)?;
                    stop.synchronize()?;
                    samples.push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
                }
                samples.sort_by(f64::total_cmp);
                Ok(samples[2])
            };
            let (apart_us, fused_us) = (time(&apart)?, time(&together)?);
            println!(
                "{images} x {c:4} -> {m:4} at {plane:3} {:>24}: apart {apart_us:7.1} us, fused {fused_us:7.1} us ({:.2}x), same bits {same}{}",
                operands.kernel_name(),
                apart_us / fused_us,
                if same { "" } else { "  FAIL" }
            );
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
