// =============================================================================
// File: graph_matmul_mma_check.rs
// Description: Checks the matrix unit's MatMul (`graph_matmul_mma_*`, `matmul_mma`) against `graph_matmul_f32` on the card: shapes
//              of every edge (sizes off the 64 x 64 tile and the 16-step, a sum of one, broadcast batch axes, two batch axes) and the
//              Supertonic-3 estimator's MatMuls, in each operand mode. The pairs mode must answer within 1e-5 of the f32 kernel's norm,
//              the f16 mode within 1e-3 and the bf16 mode within 1e-2 (the norm of the difference over the f32 answer's), every output
//              finite; and one batch computed alone must answer the bits it answers inside its batch (a block computes one batch).
//              Prints one line a shape and mode and `failures: N`.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example graph_matmul_mma_check
// =============================================================================

/// `(bd1, bd0, m, n, k, a broadcast over bd0, b broadcast over bd1)`: the output `[bd1][bd0][m][n]`.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(u64, u64, u64, u64, u64, bool, bool); 12] = [
    (1, 1, 1, 1, 1, false, false),
    (1, 1, 64, 64, 32, false, false),
    (1, 1, 65, 63, 33, false, false),
    (1, 1, 50, 33, 17, false, false),
    (1, 3, 96, 90, 64, false, false),
    (2, 3, 7, 130, 100, true, false),
    (3, 2, 129, 5, 48, false, true),
    (1, 1, 512, 96, 2048, false, false),
    // the Supertonic-3 estimator's: 16 heads' scores and their weighted sums, a row's two images
    (2, 4, 96, 90, 64, false, false),
    (2, 4, 96, 64, 90, false, false),
    (2, 2, 96, 50, 128, false, false),
    (2, 2, 96, 128, 50, false, false),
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
        CONV_MMA_BLOCK, ConvMmaOperands, matmul_mma, matmul_mma_blocks,
    };
    use tenta_backend_nvidia::emitter::kernels::graph_program::{GRAPH_KERNEL_BLOCK, matmul_f32};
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
    let exact = load(matmul_f32(target, None, &[]))?;
    let modes = [
        (
            ConvMmaOperands::HalfPair,
            1e-5,
            load(matmul_mma(target, ConvMmaOperands::HalfPair, None, &[]))?,
        ),
        (
            ConvMmaOperands::Half,
            1e-3,
            load(matmul_mma(target, ConvMmaOperands::Half, None, &[]))?,
        ),
        (
            ConvMmaOperands::Brain,
            1e-2,
            load(matmul_mma(target, ConvMmaOperands::Brain, None, &[]))?,
        ),
    ];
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
    let mut failures = 0;
    println!("target {target:?}; error = |mode - f32| / |f32| over the outputs");
    for (bd1, bd0, m, n, kk, a_broadcast, b_broadcast) in SHAPES {
        // operands with the broadcast axis absent (stride zero); every batch's matrices whole and contiguous
        let a_batches = bd1 * if a_broadcast { 1 } else { bd0 };
        let b_batches = if b_broadcast { 1 } else { bd1 } * bd0;
        let (a1, a0) = if a_broadcast {
            (m * kk, 0)
        } else {
            (bd0 * m * kk, m * kk)
        };
        let (b1, b0) = if b_broadcast {
            (0, kk * n)
        } else {
            (bd0 * kk * n, kk * n)
        };
        let batches = bd1 * bd0;
        let total = batches * m * n;
        let a = card.alloc((a_batches * m * kk * 4) as usize)?;
        a.write(&draw(a_batches * m * kk))?;
        let b = card.alloc((b_batches * kk * n * 4) as usize)?;
        b.write(&draw(b_batches * kk * n))?;
        let out = card.alloc((total * 4) as usize)?;
        let words = |batch0: u64, a1: u64, a0: u64, b1: u64, b0: u64, total: u64| -> Vec<u32> {
            [m, n, kk, batch0, a1, a0, b1, b0, total]
                .iter()
                .map(|v| *v as u32)
                .collect()
        };
        let read = |count: u64| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let mut bytes = vec![0_u8; (count * 4) as usize];
            out.read(&mut bytes)?;
            Ok(floats(&bytes))
        };
        let all = words(bd0, a1, a0, b1, b0, total);
        let mut args = vec![Arg::Ptr(&a), Arg::Ptr(&b), Arg::Ptr(&out)];
        args.extend(all.iter().map(|v| Arg::U32(*v)));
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
        for (operands, bound, function) in &modes {
            // the tiled order: the right operand first, then the left
            let mut args = vec![Arg::Ptr(&b), Arg::Ptr(&a), Arg::Ptr(&out)];
            args.extend(all.iter().map(|v| Arg::U32(*v)));
            out.write(&vec![0xff_u8; (total * 4) as usize])?;
            function.launch(
                [matmul_mma_blocks(m, n, batches) as u32, 1, 1],
                [CONV_MMA_BLOCK, 1, 1],
                0,
                &args,
                None,
            )?;
            card.synchronize()?;
            let answer = read(total)?;
            let finite = answer.iter().all(|v| v.is_finite());
            let error = answer
                .iter()
                .zip(&reference)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                .sum::<f64>()
                .sqrt()
                / norm.max(f64::MIN_POSITIVE);
            // the last batch alone, its operands addressed by its own base: the same bits
            let last = batches - 1;
            let (l1, l0) = (last / bd0, last % bd0);
            let a_last = l1 * a1 + l0 * a0;
            let b_last = l1 * b1 + l0 * b0;
            let a_view = card.alloc((m * kk * 4) as usize)?;
            let mut a_bytes = vec![0_u8; (a_batches * m * kk * 4) as usize];
            a.read(&mut a_bytes)?;
            a_view.write(&a_bytes[(a_last * 4) as usize..((a_last + m * kk) * 4) as usize])?;
            let b_view = card.alloc((kk * n * 4) as usize)?;
            let mut b_bytes = vec![0_u8; (b_batches * kk * n * 4) as usize];
            b.read(&mut b_bytes)?;
            b_view.write(&b_bytes[(b_last * 4) as usize..((b_last + kk * n) * 4) as usize])?;
            let one = words(1, 0, 0, 0, 0, m * n);
            let mut alone = vec![Arg::Ptr(&b_view), Arg::Ptr(&a_view), Arg::Ptr(&out)];
            alone.extend(one.iter().map(|v| Arg::U32(*v)));
            function.launch(
                [matmul_mma_blocks(m, n, 1) as u32, 1, 1],
                [CONV_MMA_BLOCK, 1, 1],
                0,
                &alone,
                None,
            )?;
            card.synchronize()?;
            let alone_answer = read(m * n)?;
            let inside = &answer[(last * m * n) as usize..];
            let same = alone_answer
                .iter()
                .zip(inside)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            let ok = finite && error <= *bound && same;
            if !ok {
                failures += 1;
            }
            println!(
                "{bd1} x {bd0} x [{m} x {kk}] x [{kk} x {n}] (a broadcast {a_broadcast}, b broadcast {b_broadcast}) {:>24}: err {error:.1e} (bound {bound:.0e}), finite {finite}, batch alone same bits {same}{}",
                operands.matmul_kernel_name(),
                if ok { "" } else { "  FAIL" }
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
