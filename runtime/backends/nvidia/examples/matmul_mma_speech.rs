// =============================================================================
// File: matmul_mma_speech.rs
// Description: Times the graph's exact tiled MatMul (`graph_matmul_tiled_f32`) against the matrix unit's MatMul (`matmul_mma`, the half
//              pairs and one half term) on Supertonic-3's estimator's MatMul shapes at one and two rows a call. Prints each kernel's median
//              time and the largest difference from the exact kernel relative to the output's largest magnitude. Diagnostic: one launch at a
//              time, no graph; a kernel's time is the median of five alternated rounds of 50 launches.
// Example: cargo run --release -p tenta-backend-nvidia --features nvidia --example matmul_mma_speech
// =============================================================================

/// `(name, batches, m, k, n, the right operand shared by the batches)`: the left operand `[m][k]` a batch, the right `[k][n]`.
#[cfg(any(target_os = "linux", windows))]
const SHAPES: [(&str, u64, u64, u64, u64, bool); 9] = [
    ("frames 352 x 512 -> 512", 1, 352, 512, 512, true),
    ("frames 352 x 512 -> 256", 1, 352, 512, 256, true),
    ("frames 352 x 256 -> 512", 1, 352, 256, 512, true),
    ("text 256 x 256 -> 512", 1, 256, 256, 512, true),
    ("style 50 x 256 -> 256", 1, 50, 256, 256, true),
    ("scores 8 heads 352 x 64 -> 256", 8, 352, 64, 256, false),
    ("values 8 heads 352 x 256 -> 64", 8, 352, 256, 64, false),
    ("scores 2 heads 352 x 128 -> 50", 2, 352, 128, 50, false),
    ("values 2 heads 352 x 50 -> 128", 2, 352, 50, 128, false),
];

/// The rows a call timed (a request's row multiplies the batches).
#[cfg(any(target_os = "linux", windows))]
const ROWS: [u64; 2] = [1, 2];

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
    use tenta_backend_nvidia::emitter::kernels::graph_program::{
        matmul_tiled_block, matmul_tiled_blocks, matmul_tiled_f32,
    };
    use tenta_backend_nvidia::kernel::Target;

    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .ok_or("a card of a profile the backend has no kernels for")?;
    let kernels = [
        (
            "tiled f32",
            matmul_tiled_f32(target, None, &[]).map_err(|e| format!("{e:?}"))?,
        ),
        (
            "mma pairs",
            matmul_mma(target, ConvMmaOperands::HalfPair, None, &[])
                .map_err(|e| format!("{e:?}"))?,
        ),
        (
            "mma half",
            matmul_mma(target, ConvMmaOperands::Half, None, &[]).map_err(|e| format!("{e:?}"))?,
        ),
    ];
    let mut keep = Vec::new();
    let mut functions = Vec::new();
    for (label, kernel) in &kernels {
        let module = card.load_ptx(kernel.image.text())?;
        functions.push((*label, module.function(&kernel.descriptor.name)?));
        keep.push(module);
    }
    let (start, stop) = (card.create_event()?, card.create_event()?);
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32
    };
    println!(
        "target {target:?}; median us of one launch, and the largest difference from the exact kernel over the largest magnitude"
    );
    let mut sums = vec![[0.0_f64; 3]; ROWS.len()];
    for (name, heads, m, k, n, shared) in SHAPES {
        for (row_slot, rows) in ROWS.iter().enumerate() {
            let batches = heads * rows;
            let (na, nb, no) = (
                batches * m * k,
                if shared { k * n } else { batches * k * n },
                batches * m * n,
            );
            let a: Vec<u8> = (0..na).flat_map(|_| value().to_le_bytes()).collect();
            let b: Vec<u8> = (0..nb).flat_map(|_| value().to_le_bytes()).collect();
            let (ab, bb, out) = (
                card.alloc(a.len())?,
                card.alloc(b.len())?,
                card.alloc(no as usize * 4)?,
            );
            ab.write(&a)?;
            bb.write(&b)?;
            // one batch axis: `batch0` the batches, the left operand's stride a matrix, the right's zero where it is shared
            let words: Vec<u32> = [
                m,
                n,
                k,
                batches,
                0,
                m * k,
                0,
                if shared { 0 } else { k * n },
                no,
            ]
            .iter()
            .map(|v| *v as u32)
            .collect();
            let mut args = vec![Arg::Ptr(&bb), Arg::Ptr(&ab), Arg::Ptr(&out)];
            args.extend(words.iter().map(|v| Arg::U32(*v)));
            let launch = |slot: usize| -> ([u32; 3], [u32; 3]) {
                if slot == 0 {
                    let block = matmul_tiled_block();
                    (
                        [matmul_tiled_blocks(m, n, batches) as u32, 1, 1],
                        [block, 1, 1],
                    )
                } else {
                    (
                        [matmul_mma_blocks(m, n, batches) as u32, 1, 1],
                        [CONV_MMA_BLOCK, 1, 1],
                    )
                }
            };
            let mut results: Vec<Vec<f32>> = Vec::new();
            for (slot, (_, function)) in functions.iter().enumerate() {
                out.write(&vec![0xff_u8; no as usize * 4])?;
                let (grid, block) = launch(slot);
                function.launch(grid, block, 0, &args, None)?;
                card.synchronize()?;
                let mut got = vec![0_u8; no as usize * 4];
                out.read(&mut got)?;
                results.push(
                    got.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                );
            }
            let scale = results[0].iter().fold(0.0_f32, |s, v| s.max(v.abs()));
            let mut samples = vec![Vec::new(); functions.len()];
            for _ in 0..5 {
                for (slot, (_, function)) in functions.iter().enumerate() {
                    let (grid, block) = launch(slot);
                    for _ in 0..5 {
                        function.launch(grid, block, 0, &args, None)?;
                    }
                    start.record(None)?;
                    for _ in 0..50 {
                        function.launch(grid, block, 0, &args, None)?;
                    }
                    stop.record(None)?;
                    stop.synchronize()?;
                    samples[slot].push(f64::from(stop.elapsed_ms_since(&start)?) * 20.0);
                }
            }
            let mut line = format!("{name} x {rows}:");
            for (slot, (label, _)) in functions.iter().enumerate() {
                samples[slot].sort_by(f64::total_cmp);
                sums[row_slot][slot] += samples[slot][2];
                let worst = results[slot]
                    .iter()
                    .zip(&results[0])
                    .fold(0.0_f32, |s, (v, r)| s.max((v - r).abs()));
                line += &format!(" {label} {:6.1} ({:.1e})", samples[slot][2], worst / scale);
            }
            println!("{line}");
        }
    }
    for (row_slot, rows) in ROWS.iter().enumerate() {
        println!(
            "sum at {rows} rows: tiled f32 {:.1}, mma pairs {:.1}, mma half {:.1}",
            sums[row_slot][0], sums[row_slot][1], sums[row_slot][2]
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
