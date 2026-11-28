// =============================================================================
// File: product-tile-crossover.rs
// Description: Times one tiled matrix product at every tile program that can answer `t` live tokens (the 16-token, the 32-token and the wide tile, each over the power of two of tiles that covers them), per plane shape, on the card,
//              and asserts every program answers the same bits for the live rows. Prints the table the tile choice for an encode pass of 33 to 127 live tokens is built from.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example product-tile-crossover
//          ... --example product-tile-crossover -- dspine-head   (the DSpine coarse head's share: every MXFP4 program at 16 to 256 rows)
//          ... --example product-tile-crossover -- target-planes (a card's share of every Qwen 3.8 27B MXFP4 plane of the pair: today's
//              product against every W4A8 product at 1 to 128 rows, the W4A8 products' bits held equal)
// =============================================================================

use std::io;
use std::time::Instant;
use tenta_backend_amd::kernels::gemm::reference_half_activation_tile;
use tenta_backend_amd::kernels::product::{matrix_program, mirrored_program};
use tenta_backend_amd::kernels::program::Dispatch;
use tenta_backend_amd::kernels::program::Program;
use tenta_backend_amd::kernels::qwen::{DispatchRunner, gemm_arguments};
use tenta_backend_amd::kernels::resident::{Kind, Plane, row_major};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

const ROUNDS: usize = 9;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A half whose exponent keeps scales small and normal: near `2^-8`.
fn small_half(random: &mut Random) -> [u8; 2] {
    (0x1c00u16 + (random.next() % 256) as u16).to_le_bytes()
}

/// Valid blocks of `kind` for `rows x columns`: small normal scales, random codes.
fn weights(kind: Kind, rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let mut random = Random(seed);
    let steps = rows * columns / 256;
    let mut bytes = Vec::new();
    for _ in 0..steps {
        match kind {
            Kind::Q4 | Kind::Q5 => {
                let length = if kind == Kind::Q4 { 144 } else { 176 };
                let mut block = vec![0u8; length];
                block[0..2].copy_from_slice(&small_half(&mut random));
                block[2..4].copy_from_slice(&small_half(&mut random));
                for byte in &mut block[4..] {
                    *byte = random.next() as u8;
                }
                bytes.extend_from_slice(&block);
            }
            Kind::Q6 => {
                let mut block = vec![0u8; 210];
                for byte in &mut block[..208] {
                    *byte = random.next() as u8;
                }
                block[208..210].copy_from_slice(&small_half(&mut random));
                bytes.extend_from_slice(&block);
            }
            Kind::Q8 => {
                for _ in 0..8 {
                    let mut block = vec![0u8; 34];
                    block[0..2].copy_from_slice(&small_half(&mut random));
                    for byte in &mut block[2..] {
                        *byte = random.next() as u8;
                    }
                    bytes.extend_from_slice(&block);
                }
            }
            // Eight E8M0 scales (2^-7 .. 2^-1) then 128 bytes of E2M1 codes.
            Kind::Mxfp4 => {
                let mut block = vec![0u8; 136];
                for byte in &mut block[..8] {
                    *byte = 120 + (random.next() % 7) as u8;
                }
                for byte in &mut block[8..] {
                    *byte = random.next() as u8;
                }
                bytes.extend_from_slice(&block);
            }
            // Sixteen positive normal E4M3 scales then 128 bytes of E2M1 codes.
            Kind::Nvfp4 => {
                let mut block = vec![0u8; 144];
                for byte in &mut block[..16] {
                    *byte = 0x30 + (random.next() % 8) as u8;
                }
                for byte in &mut block[16..] {
                    *byte = random.next() as u8;
                }
                bytes.extend_from_slice(&block);
            }
            // 256 BF16 values of small magnitude: sign, exponent 0x76..0x7d, any mantissa.
            Kind::Bf16 => {
                for _ in 0..256 {
                    let high = ((random.next() & 1) as u16) << 15
                        | (0x76 + (random.next() % 8) as u16) << 7
                        | (random.next() % 128) as u16;
                    bytes.extend_from_slice(&high.to_le_bytes());
                }
            }
            _ => unreachable!("this example holds the K-quant, Q8_0, FP4 and BF16 planes"),
        }
    }
    bytes
}

fn plane(kind: Kind, rows: usize, columns: usize, interleaved: bool) -> Plane {
    let mut plane = row_major(0, rows, columns, kind);
    if interleaved {
        plane.group_shift = 5;
        plane.groups = rows / 32;
    }
    plane
}

fn main() -> io::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("dspine-head") {
        return dspine_head();
    }
    if std::env::args().nth(1).as_deref() == Some("target-planes") {
        return target_planes();
    }
    // (label, kind, rows, columns): the dense encoders' interleaved planes
    let shapes = [
        ("nemotron q/o", Kind::Q8, 2048, 2048),
        ("nemotron k/v", Kind::Q8, 512, 2048),
        ("nemotron gate/up", Kind::Q8, 8192, 2048),
        ("nemotron down", Kind::Q8, 2048, 8192),
        ("jina q", Kind::Q5, 2048, 1024),
        ("jina k/v", Kind::Q5, 1024, 1024),
        ("jina gate/up", Kind::Q5, 3072, 1024),
        ("jina down", Kind::Q5, 1024, 3072),
    ];
    let live_tokens = [32usize, 64, 100, 128, 129, 192, 256, 257, 384, 512];
    let context = NativeContext::open_primary()?;
    let mut violations = Vec::new();
    println!("product-tile-crossover shape live_tokens us_t16 us_t32 us_wide best");
    for (label, kind, rows, columns) in shapes {
        let plane = plane(kind, rows, columns, true);
        let bytes = weights(kind, rows, columns, 0x5eed ^ rows as u64);
        // **Cold weights**: the card's infinity cache holds 64 MiB, and a pass reads each plane once, so the product is
        // timed over enough copies of the plane (at least 256 MiB) that none is resident when it is read again.
        let copies = (256usize << 20).div_ceil(bytes.len()).max(2);
        let mut weight_buffers = Vec::new();
        for _ in 0..copies {
            let mut buffer =
                MemoryBuffer::allocate(&context, bytes.len() as u64, MemoryKind::DeviceData)?;
            buffer.write(0, &bytes)?;
            weight_buffers.push(buffer);
        }
        let weight_buffer = &weight_buffers[0];
        let mut activation = MemoryBuffer::allocate(
            &context,
            (columns * 2 * 1024) as u64,
            MemoryKind::DeviceData,
        )?;
        let mut output =
            MemoryBuffer::allocate(&context, (rows * 4 * 1024) as u64, MemoryKind::DeviceData)?;
        let mut runner = DispatchRunner::open()?;
        let mut random = Random(0x1234_5678_9abc_def1 ^ columns as u64);
        let vectors: Vec<Vec<f32>> = (0..128)
            .map(|_| (0..columns).map(|_| (random.unit() - 0.5) * 4.0).collect())
            .collect();
        let tile = reference_half_activation_tile(&vectors, columns)?;
        activation.write(0, &tile)?;
        let wide_tokens = matrix_program(plane, 256, false).1;
        for live in live_tokens {
            let mut times = Vec::new();
            let mut reference: Option<Vec<f32>> = None;
            for (name, pass_tokens) in [("t16", 16usize), ("t32", 32), ("wide", wide_tokens)] {
                // the 16-token tile is measured where it can win (a pass of 128 or fewer tokens)
                if pass_tokens == 16 && live > 128 {
                    times.push((name, f64::INFINITY));
                    continue;
                }
                let (program, tokens_per_tile, one_tile) =
                    matrix_program(plane, pass_tokens, false);
                let tiles = live.div_ceil(tokens_per_tile).next_power_of_two();
                let dispatch = Dispatch {
                    program,
                    barrier: true,
                    workgroups: (one_tile as usize * tiles) as u32,
                    arguments: gemm_arguments(
                        output.va(),
                        weight_buffer.va(),
                        activation.va(),
                        rows,
                        columns,
                        tiles,
                        0,
                        false,
                        5,
                    ),
                };
                output.write(0, &vec![0xffu8; rows * 4 * 1024])?;
                runner.submit(std::slice::from_ref(&dispatch))?;
                let answer = output.read_f32(0, live * rows)?;
                match &reference {
                    None => reference = Some(answer),
                    Some(first) => {
                        if first
                            .iter()
                            .zip(&answer)
                            .any(|(a, b)| a.to_bits() != b.to_bits())
                        {
                            violations
                                .push(format!("{label} live {live}: {name} differs from t16"));
                        }
                    }
                }
                // one dispatch per copy of the plane, round after round: the median round's time per dispatch
                let plan: Vec<Dispatch> = weight_buffers
                    .iter()
                    .map(|buffer| {
                        let mut each = dispatch.clone();
                        for (at, value) in &mut each.arguments {
                            if *at == 8 {
                                *value = buffer.va();
                            }
                        }
                        each
                    })
                    .collect();
                runner.submit(&plan)?;
                let mut rounds: Vec<f64> = (0..ROUNDS)
                    .map(|_| -> io::Result<f64> {
                        let started = Instant::now();
                        runner.submit(&plan)?;
                        Ok(started.elapsed().as_secs_f64() * 1e6 / plan.len() as f64)
                    })
                    .collect::<io::Result<_>>()?;
                rounds.sort_by(f64::total_cmp);
                times.push((name, rounds[ROUNDS / 2]));
            }
            let best = times
                .iter()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or("-", |entry| entry.0);
            println!(
                "product-tile-crossover {label} {live} {:.1} {:.1} {:.1} {best}",
                times[0].1, times[1].1, times[2].1
            );
        }
    }
    if violations.is_empty() {
        println!("product-tile-crossover: every program answers the same bits for the live rows");
        Ok(())
    } else {
        for violation in &violations {
            eprintln!("product-tile-crossover VIOLATION {violation}");
        }
        Err(io::Error::other(format!(
            "{} tile choices differ in bits",
            violations.len()
        )))
    }
}

/// **The DSpine coarse head's MXFP4 product on the pair, every program at every width** (TF-P02-104 S4): a card's
/// share of the Qwen 3.8 vocabulary head (124,160 rows of 5,120), interleaved in groups of 32 as the engine's copy,
/// over 16, 32, 64, 128 and 256 live rows, at each MXFP4 program `matrix_program` answers a pass of 16, 32, 64, 128
/// and 256 tokens (each over the power of two of tiles that covers the live rows). Asserts every program answers the
/// same bits for the live rows, and prints each one's time: the table the eight-seat draft's tile is chosen from.
fn dspine_head() -> io::Result<()> {
    let (rows, columns) = (124_160_usize, 5_120_usize);
    let kind = Kind::Mxfp4;
    let plane = plane(kind, rows, columns, true);
    let bytes = weights(kind, rows, columns, 0x5eed);
    let context = NativeContext::open_primary()?;
    // cold weights: at least 256 MiB of copies, so none is resident in the card's cache when it is read again
    let copies = (256usize << 20).div_ceil(bytes.len()).max(2);
    let mut weight_buffers = Vec::new();
    for _ in 0..copies {
        let mut buffer =
            MemoryBuffer::allocate(&context, bytes.len() as u64, MemoryKind::DeviceData)?;
        buffer.write(0, &bytes)?;
        weight_buffers.push(buffer);
    }
    let widest = 256;
    let mut activation = MemoryBuffer::allocate(
        &context,
        (columns * 2 * widest) as u64,
        MemoryKind::DeviceData,
    )?;
    let output_bytes = rows * 4 * widest;
    let mut output = MemoryBuffer::allocate(&context, output_bytes as u64, MemoryKind::DeviceData)?;
    let mut runner = DispatchRunner::open()?;
    let mut random = Random(0x1234_5678_9abc_def1);
    let vectors: Vec<Vec<f32>> = (0..widest)
        .map(|_| (0..columns).map(|_| (random.unit() - 0.5) * 4.0).collect())
        .collect();
    activation.write(0, &reference_half_activation_tile(&vectors, columns)?)?;
    let mut violations = Vec::new();
    println!("dspine-head-product live pass program tiles us");
    for live in [16_usize, 32, 64, 128, 256] {
        let mut reference: Option<Vec<f32>> = None;
        for pass in [16_usize, 32, 64, 128, 256] {
            // the program a pass of `pass` tokens takes, over at least that pass's own tiles and as many
            // more (a power of two) as the live rows need; its workgroups a tile are the pass's over its tiles
            let (program, tokens_per_tile, pass_workgroups) = matrix_program(plane, pass, false);
            let pass_tiles = (pass / tokens_per_tile).max(1);
            let tiles = live
                .div_ceil(tokens_per_tile)
                .next_power_of_two()
                .max(pass_tiles);
            if tiles * tokens_per_tile > widest {
                continue;
            }
            let per_tile = pass_workgroups as usize / pass_tiles;
            let dispatch = Dispatch {
                program,
                barrier: true,
                workgroups: (per_tile * tiles) as u32,
                arguments: gemm_arguments(
                    output.va(),
                    weight_buffers[0].va(),
                    activation.va(),
                    rows,
                    columns,
                    tiles,
                    0,
                    false,
                    5,
                ),
            };
            output.write(0, &vec![0xffu8; output_bytes])?;
            runner.submit(std::slice::from_ref(&dispatch))?;
            let answer = output.read_f32(0, live * rows)?;
            match &reference {
                None => reference = Some(answer),
                Some(first) => {
                    if first
                        .iter()
                        .zip(&answer)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        violations.push(format!("live {live}: {program:?} differs"));
                    }
                }
            }
            let plan: Vec<Dispatch> = weight_buffers
                .iter()
                .map(|buffer| {
                    let mut each = dispatch.clone();
                    for (at, value) in &mut each.arguments {
                        if *at == 8 {
                            *value = buffer.va();
                        }
                    }
                    each
                })
                .collect();
            runner.submit(&plan)?;
            let mut rounds: Vec<f64> = (0..ROUNDS)
                .map(|_| -> io::Result<f64> {
                    let started = Instant::now();
                    runner.submit(&plan)?;
                    Ok(started.elapsed().as_secs_f64() * 1e6 / plan.len() as f64)
                })
                .collect::<io::Result<_>>()?;
            rounds.sort_by(f64::total_cmp);
            println!(
                "dspine-head-product {live} {pass} {program:?} {tiles} {:.1}",
                rounds[ROUNDS / 2]
            );
        }
    }
    // **The W4A8 product** (TF-P02-095 S14, the FP8 prompt mode's `Mxfp4W4a8T256`): MXFP4 weights by E4M3
    // activations under a token's scale on the eight-bit matrix instruction, one tile of 256 rows, which every
    // width up to 256 pads to; its rows' reference exponents written once beforehand (mode 1). Its values are
    // another arithmetic's, so only its time is read; the activation quantization before it is not timed.
    {
        let (program, _, workgroups) = matrix_program(plane, 256, false);
        let half = Dispatch {
            program,
            barrier: true,
            workgroups,
            arguments: gemm_arguments(
                output.va(),
                weight_buffers[0].va(),
                activation.va(),
                rows,
                columns,
                1,
                0,
                false,
                5,
            ),
        };
        let mut narrow =
            MemoryBuffer::allocate(&context, (columns * widest) as u64, MemoryKind::DeviceData)?;
        // finite E4M3 codes of either sign, exponent below the largest
        let codes: Vec<u8> = (0..columns * widest)
            .map(|_| (random.next() as u8) & 0xf7)
            .collect();
        narrow.write(0, &codes)?;
        let mut scales =
            MemoryBuffer::allocate(&context, (widest * 4) as u64, MemoryKind::DeviceData)?;
        let ones: Vec<u8> = (0..widest).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        scales.write(0, &ones)?;
        let references = MemoryBuffer::allocate(&context, rows as u64, MemoryKind::DeviceData)?;
        let plan: Vec<Dispatch> = weight_buffers
            .iter()
            .map(|buffer| {
                let mut each = half.clone();
                for (at, value) in &mut each.arguments {
                    if *at == 8 {
                        *value = buffer.va();
                    }
                }
                each
            })
            .collect();
        let write = tenta_backend_amd::kernels::product::w4a8_references(&plan[0], references.va())
            .ok_or_else(|| io::Error::other("the head's share takes no W4A8 product"))?;
        runner.submit(std::slice::from_ref(&write))?;
        let eight: Vec<Dispatch> = plan
            .iter()
            .map(|each| {
                tenta_backend_amd::kernels::product::w4a8_product(
                    each,
                    narrow.va(),
                    scales.va(),
                    references.va(),
                )
                .ok_or_else(|| io::Error::other("no W4A8 product"))
            })
            .collect::<io::Result<_>>()?;
        runner.submit(&eight)?;
        let mut rounds: Vec<f64> = (0..ROUNDS)
            .map(|_| -> io::Result<f64> {
                let started = Instant::now();
                runner.submit(&eight)?;
                Ok(started.elapsed().as_secs_f64() * 1e6 / eight.len() as f64)
            })
            .collect::<io::Result<_>>()?;
        rounds.sort_by(f64::total_cmp);
        println!(
            "dspine-head-product 1..256 256 {:?} 1 {:.1}",
            eight[0].program,
            rounds[ROUNDS / 2]
        );
    }
    if violations.is_empty() {
        println!("dspine-head-product: every program answers the same bits for the live rows");
        Ok(())
    } else {
        for violation in &violations {
            eprintln!("dspine-head-product VIOLATION {violation}");
        }
        Err(io::Error::other(format!(
            "{} programs differ in bits",
            violations.len()
        )))
    }
}

/// The W4A8 programs a pass of `live` tokens can take, with the rows and tokens one workgroup of
/// each answers: the three narrow shapes and the prompt product.
const W4A8_PROGRAMS: [(Program, usize, usize); 4] = [
    (Program::Mxfp4W4a8R32T16, 32, 16),
    (Program::Mxfp4W4a8R64T16, 64, 16),
    (Program::Mxfp4W4a8R64T64, 64, 64),
    (Program::Mxfp4W4a8T256, 128, 256),
];

/// The median time a dispatch of `dispatch` over every copy of its plane takes, in microseconds:
/// one dispatch a copy, round after round, so no copy is in the card's cache when it is read.
fn cold_time(
    runner: &mut DispatchRunner,
    dispatch: &Dispatch,
    copies: &[MemoryBuffer],
) -> io::Result<f64> {
    let plan: Vec<Dispatch> = copies
        .iter()
        .map(|buffer| {
            let mut each = dispatch.clone();
            for (at, value) in &mut each.arguments {
                if *at == 8 {
                    *value = buffer.va();
                }
            }
            each
        })
        .collect();
    runner.submit(&plan)?;
    let mut rounds: Vec<f64> = (0..ROUNDS)
        .map(|_| -> io::Result<f64> {
            let started = Instant::now();
            runner.submit(&plan)?;
            Ok(started.elapsed().as_secs_f64() * 1e6 / plan.len() as f64)
        })
        .collect::<io::Result<_>>()?;
    rounds.sort_by(f64::total_cmp);
    Ok(rounds[ROUNDS / 2])
}

/// **A card's share of every MXFP4 plane of Qwen 3.8 27B on the pair, today's product against the
/// W4A8 products** (TF-P02-104 S2-3): for 1, 16, 32, 64 and 128 live rows, the program the engine
/// takes today (`matrix_program`, or `mirrored_program` for a row-parallel plane whose partial
/// crosses to the other card) and every W4A8 program over the token tiles that cover the rows, each
/// timed over cold copies of the plane. The W4A8 programs' rows are held equal bit for bit (they
/// are one arithmetic at four shapes), and the narrow shape's reference write to the prompt
/// product's. The activation quantization and the gated fold are not timed; the gate and up planes
/// are timed as two plain products. Prints one line a plane, rows and program, then the pass's
/// totals weighted by the planes' layer counts.
#[allow(clippy::too_many_lines)]
fn target_planes() -> io::Result<()> {
    // (label, rows, columns, row-parallel, layers): a TP2 card's share
    let planes = [
        ("linear-qkv", 5_120_usize, 5_120_usize, false, 48_usize),
        ("linear-z", 3_072, 5_120, false, 48),
        ("linear-out", 5_120, 3_072, true, 48),
        ("ffn-gate", 8_704, 5_120, false, 64),
        ("ffn-up", 8_704, 5_120, false, 64),
        ("ffn-down", 5_120, 8_704, true, 64),
        ("full-q", 6_144, 5_120, false, 16),
        ("full-k", 512, 5_120, false, 16),
        ("full-v", 512, 5_120, false, 16),
        ("full-o", 5_120, 3_072, true, 16),
    ];
    let lives = [1_usize, 16, 32, 64, 128];
    let widest = 256;
    let context = NativeContext::open_primary()?;
    let mut runner = DispatchRunner::open()?;
    let mut random = Random(0x0bad_cafe_1234_5678);
    let mut violations = Vec::new();
    // per live rows: (today, best W4A8) microseconds of a pass, weighted by layers
    let mut totals = vec![(0.0_f64, 0.0_f64); lives.len()];
    println!("target-plane plane live program tiles us");
    for (label, rows, columns, row_parallel, layers) in planes {
        let plane = plane(Kind::Mxfp4, rows, columns, true);
        let bytes = weights(Kind::Mxfp4, rows, columns, 0x5eed ^ (rows * columns) as u64);
        let copies_needed = (256usize << 20).div_ceil(bytes.len()).max(2);
        let mut copies = Vec::new();
        for _ in 0..copies_needed {
            let mut buffer =
                MemoryBuffer::allocate(&context, bytes.len() as u64, MemoryKind::DeviceData)?;
            buffer.write(0, &bytes)?;
            copies.push(buffer);
        }
        let mut half = MemoryBuffer::allocate(
            &context,
            (columns * 2 * widest) as u64,
            MemoryKind::DeviceData,
        )?;
        let vectors: Vec<Vec<f32>> = (0..widest)
            .map(|_| (0..columns).map(|_| (random.unit() - 0.5) * 4.0).collect())
            .collect();
        half.write(0, &reference_half_activation_tile(&vectors, columns)?)?;
        // the single step's flat activation: one token's halves in order
        let mut flat =
            MemoryBuffer::allocate(&context, (columns * 2) as u64, MemoryKind::DeviceData)?;
        let flat_bytes: Vec<u8> = (0..columns).flat_map(|_| small_half(&mut random)).collect();
        flat.write(0, &flat_bytes)?;
        let mut narrow =
            MemoryBuffer::allocate(&context, (columns * widest) as u64, MemoryKind::DeviceData)?;
        let codes: Vec<u8> = (0..columns * widest)
            .map(|_| (random.next() as u8) & 0xf7)
            .collect();
        narrow.write(0, &codes)?;
        let mut scales =
            MemoryBuffer::allocate(&context, (widest * 4) as u64, MemoryKind::DeviceData)?;
        let token_scales: Vec<u8> = (0..widest)
            .flat_map(|_| (0.25 + random.unit()).to_le_bytes())
            .collect();
        scales.write(0, &token_scales)?;
        let output_bytes = rows * 4 * widest;
        let mut output =
            MemoryBuffer::allocate(&context, output_bytes as u64, MemoryKind::DeviceData)?;
        // **The rows' reference exponents**, written by the narrow product's mode 1 and, where the
        // plane is a multiple of its 128 rows, by the prompt product's: the two must agree.
        let mut references = MemoryBuffer::allocate(&context, rows as u64, MemoryKind::DeviceData)?;
        let (weights_va, references_va) = (copies[0].va(), references.va());
        let reference_write = |program: Program, group_rows: usize| Dispatch {
            program,
            barrier: true,
            workgroups: (rows / group_rows) as u32,
            arguments: vec![
                (8, weights_va),
                (24, (columns / 256) as u64 | ((rows as u64) << 32)),
                (32, 0),
                (0x40, references_va),
                (0x48, 1),
                (120, 5),
            ],
        };
        references.write(0, &vec![0u8; rows])?;
        runner.submit(std::slice::from_ref(&reference_write(
            Program::Mxfp4W4a8R32T16,
            32,
        )))?;
        let mut narrow_references = vec![0u8; rows];
        references.read(0, &mut narrow_references)?;
        if rows.is_multiple_of(128) {
            references.write(0, &vec![0u8; rows])?;
            runner.submit(std::slice::from_ref(&reference_write(
                Program::Mxfp4W4a8T256,
                128,
            )))?;
            let mut prompt_references = vec![0u8; rows];
            references.read(0, &mut prompt_references)?;
            if prompt_references != narrow_references || narrow_references.contains(&0) {
                violations.push(format!("{label}: the narrow reference write differs"));
            }
        }
        for (at, live) in lives.iter().copied().enumerate() {
            // **Today's product** for this many rows
            let (program, tokens_per_tile, workgroups) = if row_parallel {
                mirrored_program(plane, live)
            } else {
                matrix_program(plane, live, false)
            };
            let pass_tiles = (live / tokens_per_tile).max(1);
            let tiles = live
                .div_ceil(tokens_per_tile)
                .next_power_of_two()
                .max(pass_tiles);
            let per_tile = workgroups as usize / pass_tiles;
            let today = Dispatch {
                program,
                barrier: true,
                workgroups: (per_tile * tiles) as u32,
                arguments: gemm_arguments(
                    output.va(),
                    copies[0].va(),
                    if live == 1 { flat.va() } else { half.va() },
                    rows,
                    columns,
                    tiles,
                    0,
                    false,
                    5,
                ),
            };
            let today_us = cold_time(&mut runner, &today, &copies)?;
            println!("target-plane {label} {live} {program:?} {tiles} {today_us:.1}");
            // **The W4A8 products**, their live rows held to the first one's bits
            let mut first: Option<Vec<f32>> = None;
            let mut best = f64::INFINITY;
            for (w4a8, group_rows, group_tokens) in W4A8_PROGRAMS {
                if !rows.is_multiple_of(group_rows) || group_tokens > widest {
                    continue;
                }
                let tiles = live.div_ceil(group_tokens).next_power_of_two();
                if tiles * group_tokens > widest {
                    continue;
                }
                let mut arguments = gemm_arguments(
                    output.va(),
                    copies[0].va(),
                    narrow.va(),
                    rows,
                    columns,
                    tiles,
                    0,
                    false,
                    5,
                );
                arguments.extend([(0x38, scales.va()), (0x40, references.va()), (0x48, 0)]);
                let dispatch = Dispatch {
                    program: w4a8,
                    barrier: true,
                    workgroups: (rows / group_rows * tiles) as u32,
                    arguments,
                };
                output.write(0, &vec![0xffu8; output_bytes])?;
                runner.submit(std::slice::from_ref(&dispatch))?;
                let answer = output.read_f32(0, live * rows)?;
                if answer.iter().any(|value| !value.is_finite()) {
                    violations.push(format!(
                        "{label} live {live}: {w4a8:?} wrote a non-finite row"
                    ));
                }
                match &first {
                    None => first = Some(answer),
                    Some(held) => {
                        if held
                            .iter()
                            .zip(&answer)
                            .any(|(a, b)| a.to_bits() != b.to_bits())
                        {
                            violations.push(format!("{label} live {live}: {w4a8:?} differs"));
                        }
                    }
                }
                let us = cold_time(&mut runner, &dispatch, &copies)?;
                best = best.min(us);
                println!("target-plane {label} {live} {w4a8:?} {tiles} {us:.1}");
            }
            totals[at].0 += today_us * layers as f64;
            totals[at].1 += best * layers as f64;
        }
    }
    println!("target-pass live today_ms w4a8_best_ms ratio");
    for (live, (today, best)) in lives.iter().zip(&totals) {
        println!(
            "target-pass {live} {:.2} {:.2} {:.3}",
            today / 1e3,
            best / 1e3,
            best / today
        );
    }
    if violations.is_empty() {
        println!("target-planes: every W4A8 program answers the same bits for the live rows");
        Ok(())
    } else {
        for violation in &violations {
            eprintln!("target-planes VIOLATION {violation}");
        }
        Err(io::Error::other(format!(
            "{} W4A8 checks failed",
            violations.len()
        )))
    }
}
