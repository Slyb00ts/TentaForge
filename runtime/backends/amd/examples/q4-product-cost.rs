// =============================================================================
// File: q4-product-cost.rs
// Description: Prices a K-quant or Q8_0 matrix product over the shapes a tensor-parallel Qwen runs, at each token tile, as the weight rate the card reaches, and checks the bits it answers, so a kernel's distance from the board's ceiling is a number.
// Example: TF_KIND=q4 cargo run --release -p tenta-backend-amd --features amd --example q4-product-cost
// =============================================================================

//! A development example; no production path reaches it. `TF_KIND` is `q4` (default), `q6` or `q8`;
//! `TF_CHECK=1` prints, instead of times, a hash of the bits each shape answers over random data, which
//! is how a candidate program is held to the shipped one (every program of this file's history has
//! answered the same hash). Every cell chains `REPS` products over
//! different copies of the plane in one submission, so the plane is read from memory and not from the
//! cache, and divides the submission's time by `REPS`. The weights are zeros (the rate of a streaming
//! product does not depend on them), the activation is whatever the buffer holds.

use std::io;
use tenta_backend_amd::kernels::product::{Product, matrix_product_admitted};
use tenta_backend_amd::kernels::program::Dispatch;
use tenta_backend_amd::kernels::qwen::DispatchRunner;
use tenta_backend_amd::kernels::resident::{Kind, Plane};
use tenta_backend_amd::submit::NativeContext;

/// Which encoding is priced: `TF_KIND` is `q4` (default), `q6` or `q8`.
fn kind() -> (Kind, usize) {
    match std::env::var("TF_KIND").as_deref() {
        Ok("q6") => (Kind::Q6, 210),
        Ok("q8") => (Kind::Q8, 272),
        _ => (Kind::Q4, 144),
    }
}
/// Chained products a cell runs; with the plane copies below they cover far more than the board's
/// last-level cache.
const REPS: usize = 24;
const TRIALS: usize = 7;

fn plane(rows: usize, columns: usize) -> Plane {
    let (kind, block) = kind();
    Plane {
        offset: 0,
        scales: 0,
        rows,
        groups: rows / 32,
        columns,
        kind,
        bytes: rows * columns / 256 * block,
        block_bytes: block,
        group_shift: 5,
        tensor_scale: 1.0,
    }
}

/// Deterministic bytes from a seed.
fn random_bytes(seed: u64, count: usize, mask: Option<(u16, u16)>) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.truncate(count);
    if let Some((keep, set)) = mask {
        for pair in out.as_chunks_mut::<2>().0 {
            let word = (u16::from_le_bytes(*pair) & keep) | set;
            *pair = word.to_le_bytes();
        }
    }
    out
}

/// One product over random weights and activations into a host-visible buffer, hashed: the bits a
/// candidate program answers, to be compared with the shipped program's.
fn answer(
    runner: &mut DispatchRunner,
    plane: Plane,
    tokens: usize,
    weights: &mut tenta_backend_amd::memory::MemoryBuffer,
    activation: &mut tenta_backend_amd::memory::MemoryBuffer,
) -> io::Result<(u64, usize, usize)> {
    let output_bytes = tokens.max(16) * plane.rows * 4;
    let output = runner.allocate(output_bytes as u64)?;
    let dispatch = matrix_product_admitted(Product {
        plane,
        weights: weights.va(),
        scales: 0,
        output: output.va(),
        activation: activation.va(),
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    });
    runner.submit(&[dispatch])?;
    let values = output.read_f32(0, tokens.max(1) * plane.rows)?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut finite = 0;
    for value in &values {
        hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
        finite += usize::from(value.is_finite());
    }
    Ok((hash, finite, values.len()))
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    let mut runner = DispatchRunner::open_on(context)?;
    if std::env::var_os("TF_PREFILL").is_some() {
        // the small passes of a 256-token prompt chunk, each priced chained behind a barrier
        use tenta_backend_amd::kernels::program::Program;
        use tenta_backend_amd::kernels::qwen::{
            ElementwiseOp, elementwise_flat, half_arguments, norm_arguments, sliced_workgroups,
        };
        let big = runner.allocate_device(64 << 20)?;
        let weights = runner.allocate_device(1 << 20)?;
        let tokens = 256usize;
        let cases: Vec<(&str, Dispatch)> = vec![
            (
                "prefill_half 256x5120",
                Dispatch {
                    program: Program::PrefillHalf,
                    workgroups: sliced_workgroups(5120, tokens),
                    barrier: true,
                    arguments: half_arguments(big.va() + (32 << 20), big.va(), 5120),
                },
            ),
            (
                "prefill_half 256x6144",
                Dispatch {
                    program: Program::PrefillHalf,
                    workgroups: sliced_workgroups(6144, tokens),
                    barrier: true,
                    arguments: half_arguments(big.va() + (32 << 20), big.va(), 6144),
                },
            ),
            (
                "rms_row hidden 256 rows",
                Dispatch {
                    program: Program::RmsRow,
                    workgroups: tokens as u32,
                    barrier: true,
                    arguments: norm_arguments(
                        big.va() + (32 << 20),
                        big.va(),
                        weights.va(),
                        5120,
                        1e-6,
                        1.0 / 5120.0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ),
                },
            ),
            (
                "rms_row heads 256x24 rows of 128",
                Dispatch {
                    program: Program::RmsRow,
                    workgroups: (tokens * 24) as u32,
                    barrier: true,
                    arguments: norm_arguments(
                        big.va() + (32 << 20),
                        big.va(),
                        weights.va(),
                        128,
                        1e-6,
                        1.0 / 128.0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ),
                },
            ),
            (
                "elementwise add 256x5120",
                Dispatch {
                    program: Program::Elementwise,
                    workgroups: (tokens * 5120).div_ceil(256) as u32,
                    barrier: true,
                    arguments: elementwise_flat(
                        big.va() + (32 << 20),
                        big.va(),
                        big.va() + (16 << 20),
                        0,
                        tokens * 5120,
                        ElementwiseOp::Add,
                    ),
                },
            ),
        ];
        for (label, dispatch) in cases {
            let chain: Vec<Dispatch> = (0..50).map(|_| dispatch.clone()).collect();
            let mut best = f64::MAX;
            for _ in 0..6 {
                best = best.min(runner.submit(&chain)?.as_secs_f64() / 50.0);
            }
            println!("prefill-pass {label} us={:.1}", best * 1e6);
        }
        return Ok(());
    }
    if std::env::var_os("TF_EMPTY").is_some() {
        // what a dispatch costs when it does next to nothing: a chain of one-workgroup adds
        use tenta_backend_amd::kernels::program::Program;
        use tenta_backend_amd::kernels::qwen::{ElementwiseOp, elementwise_flat};
        let buffer = runner.allocate_device(1 << 20)?;
        for barrier in [true, false] {
            for count in [64usize, 20_480, 163_840] {
                let chain: Vec<Dispatch> = (0..200)
                    .map(|_| Dispatch {
                        program: Program::Elementwise,
                        workgroups: count.div_ceil(256) as u32,
                        barrier,
                        arguments: elementwise_flat(
                            buffer.va(),
                            buffer.va(),
                            buffer.va() + 4096,
                            0,
                            count,
                            ElementwiseOp::Add,
                        ),
                    })
                    .collect();
                let mut best = f64::MAX;
                for _ in 0..8 {
                    best = best.min(runner.submit(&chain)?.as_secs_f64() / 200.0);
                }
                println!(
                    "empty barrier={barrier} elements={count} per_dispatch_us={:.2}",
                    best * 1e6
                );
            }
        }
        return Ok(());
    }
    if std::env::var_os("TF_CHECK").is_some() {
        // the bits each shape and token count answers, over random data
        for (label, rows, columns) in [("a", 8_704, 5_120), ("b", 5_120, 8_704)] {
            let plane = plane(rows, columns);
            let (_, block_bytes) = kind();
            let mut weights = runner.allocate_device(plane.bytes as u64)?;
            // random nibbles and six-bit scales; every block's two half-precision scales set to
            // small finite values, so the products stay finite
            let mut bytes = random_bytes(11, plane.bytes, None);
            for block in bytes.chunks_exact_mut(block_bytes) {
                match kind().0 {
                    // two half-precision scales at the front
                    Kind::Q4 => block[..4].copy_from_slice(&[0x00, 0x2c, 0x00, 0x28]),
                    // eight half-precision scales at the front of a step
                    Kind::Q8 => block[..16].copy_from_slice(&[0x00, 0x2c].repeat(8)),
                    // the half-precision scale closes the block
                    _ => block[block_bytes - 2..].copy_from_slice(&[0x00, 0x2c]),
                }
            }
            weights.write(0, &bytes)?;
            let mut activation = runner.allocate_device((256 * columns * 2) as u64)?;
            // small half-precision values, so the products stay finite
            activation.write(
                0,
                &random_bytes(5, 256 * columns * 2, Some((0x83ff, 0x3000))),
            )?;
            for tokens in [1usize, 16, 32, 64, 256] {
                let (hash, finite, count) =
                    answer(&mut runner, plane, tokens, &mut weights, &mut activation)?;
                println!(
                    "check shape={label} tokens={tokens} hash={hash:016x} finite={finite}/{count}"
                );
            }
        }
        return Ok(());
    }
    // (label, rows, columns): the halves a two-card Qwen 3.8 27B feed-forward runs
    let shapes: Vec<(&str, usize, usize)> = match kind().0 {
        Kind::Q8 => vec![
            ("qk_whole", 4_096, 5_120),
            ("value_half", 3_072, 5_120),
            ("out_half", 5_120, 3_072),
            ("attn_q_whole", 12_288, 5_120),
        ],
        Kind::Q6 => vec![("down_half", 5_120, 8_704), ("head_part", 62_080, 5_120)],
        _ => vec![
            ("gate_half", 8_704, 5_120),
            ("down_half", 5_120, 8_704),
            ("gate_whole", 17_408, 5_120),
        ],
    };
    let widest = 256usize;
    let activation = runner.allocate_device((widest * 17_408 * 2) as u64)?;
    let output = runner.allocate_device((widest * 17_408 * 4) as u64)?;
    for (label, rows, columns) in shapes {
        let plane = plane(rows, columns);
        let weights = runner.allocate_device((plane.bytes * REPS) as u64)?;
        for tokens in [1usize, 16, 32, 64, 128, 256] {
            let mut times = Vec::new();
            for trial in 0..TRIALS + 2 {
                let chain: Vec<Dispatch> = (0..REPS)
                    .map(|rep| {
                        let mut dispatch = matrix_product_admitted(Product {
                            plane,
                            weights: weights.va() + (rep * plane.bytes) as u64,
                            scales: 0,
                            output: output.va(),
                            activation: activation.va(),
                            tokens,
                            residual: 0,
                            accumulate: false,
                            narrow_long: false,
                        });
                        dispatch.barrier = true;
                        dispatch
                    })
                    .collect();
                let took = runner.submit(&chain)?;
                if trial >= 2 {
                    times.push(took.as_secs_f64() / REPS as f64);
                }
            }
            times.sort_by(f64::total_cmp);
            let best = times[0];
            let median = times[times.len() / 2];
            println!(
                "q4 shape={label} rows={rows} columns={columns} tokens={tokens} program={:?} \
                 best_us={:.1} median_us={:.1} weight_gb_s={:.0}",
                matrix_product_admitted(Product {
                    plane,
                    weights: 0,
                    scales: 0,
                    output: 0,
                    activation: 0,
                    tokens,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
                .program,
                best * 1e6,
                median * 1e6,
                plane.bytes as f64 / best / 1e9,
            );
        }
    }
    Ok(())
}
