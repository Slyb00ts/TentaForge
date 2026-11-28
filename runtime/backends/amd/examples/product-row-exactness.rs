// =============================================================================
// File: product-row-exactness.rs
// Description: Holds every matrix product program that `kernels::product` selects by token count
//              or plane layout to one rule: a row's output bits do not depend on the pass width, the
//              tile program or the row's place in the pass. The row alone (the single-token form)
//              against the same row inside passes of 16, 32, 64, 128 and 256 tokens, first and last
//              place, on the card. Returns Err on any difference.
// Example: cargo run --release -p tenta-backend-amd \
//              --features amd,conformance --example product-row-exactness
// =============================================================================

//! **Row exactness of the matrix products** (TF-P02-104, the path-fork audit, item 2).
//!
//! A product of the interleaved resident layout is a WMMA tile: column `j` of the result depends on
//! column `j` of the operand only, so the bits of one token's row must not depend on how many
//! tokens ride beside it, on which tile program the pass width selects, or on the token's place in
//! the pass. This example proves that on the card for the encodings and shapes below, and fails
//! naming the product, the plane and the width where it does not hold.
//!
//! The row-major scalar matrix-vector products (`Q4GemvWave32`, `Q6Gemv`) are a different
//! arithmetic by construction — they read the activation quantized to `Q8_0` — and are reported
//! beside the tile as a diagnostic, never as a requirement: whether the engine can still reach
//! them is answered in the evidence note.

use std::io;
use tenta_backend_amd::kernels::gemm::{
    HALF_LANE_ORDER, half_bits, reference_half_activation_tile,
};
use tenta_backend_amd::kernels::product::{Product, matrix_product};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{DispatchRunner, gemm_arguments};
use tenta_backend_amd::kernels::resident::{Kind, Plane, row_major};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

const WIDTHS: [usize; 6] = [1, 16, 32, 64, 128, 256];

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

struct Card {
    runner: DispatchRunner,
    activation: MemoryBuffer,
    quantized: MemoryBuffer,
    output: MemoryBuffer,
    rows: usize,
}

impl Card {
    /// Runs one dispatch and returns the `count` floats starting at `token`'s row.
    fn run(&mut self, dispatch: Dispatch, token: usize, rows: usize) -> io::Result<Vec<f32>> {
        let _ = self.rows;
        self.output.write(0, &vec![0xffu8; self.output_bytes()])?;
        self.runner.submit(&[dispatch])?;
        self.output.read_f32(token * rows * 4, rows)
    }

    fn output_bytes(&self) -> usize {
        self.rows * 4 * 256
    }
}

fn differing(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut count = 0;
    let mut worst = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            count += 1;
            let gap = (x - y).abs();
            if gap.is_nan() || gap > worst {
                worst = gap;
            }
        }
    }
    (count, worst)
}

struct Case {
    label: &'static str,
    kind: Kind,
    interleaved: bool,
    rows: usize,
    columns: usize,
    narrow_long: bool,
}

fn main() -> io::Result<()> {
    let cases = [
        // The small Qwen3.5 / jina shapes: every interleaved encoding, a wide and a narrow plane.
        Case {
            label: "q4-interleaved",
            kind: Kind::Q4,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "q4-interleaved",
            kind: Kind::Q4,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        Case {
            label: "q5-interleaved",
            kind: Kind::Q5,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "q5-interleaved",
            kind: Kind::Q5,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        Case {
            label: "q6-interleaved",
            kind: Kind::Q6,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "q6-interleaved",
            kind: Kind::Q6,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        Case {
            label: "q8-interleaved",
            kind: Kind::Q8,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "q8-interleaved-narrow-long",
            kind: Kind::Q8,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: true,
        },
        Case {
            label: "q8-interleaved",
            kind: Kind::Q8,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        Case {
            label: "mxfp4-interleaved",
            kind: Kind::Mxfp4,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "mxfp4-interleaved",
            kind: Kind::Mxfp4,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        Case {
            label: "nvfp4-interleaved",
            kind: Kind::Nvfp4,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "nvfp4-interleaved",
            kind: Kind::Nvfp4,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        Case {
            label: "bf16-interleaved",
            kind: Kind::Bf16,
            interleaved: true,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "bf16-interleaved",
            kind: Kind::Bf16,
            interleaved: true,
            rows: 256,
            columns: 512,
            narrow_long: false,
        },
        // The dense engine's row-major planes (Bielik).
        Case {
            label: "q4-row-major",
            kind: Kind::Q4,
            interleaved: false,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
        Case {
            label: "q6-row-major",
            kind: Kind::Q6,
            interleaved: false,
            rows: 2048,
            columns: 2048,
            narrow_long: false,
        },
    ];
    let context = NativeContext::open_primary()?;
    let mut violations = Vec::new();
    println!(
        "product-row-exactness program plane rows columns width place differing_of_rows max_abs"
    );
    for case in &cases {
        let plane = plane(case.kind, case.rows, case.columns, case.interleaved);
        let bytes = weights(
            case.kind,
            case.rows,
            case.columns,
            0x5eed ^ case.rows as u64,
        );
        let mut weight_buffer =
            MemoryBuffer::allocate(&context, bytes.len() as u64, MemoryKind::DeviceData)?;
        weight_buffer.write(0, &bytes)?;
        let activation = MemoryBuffer::allocate(
            &context,
            (case.columns * 2 * 256) as u64,
            MemoryKind::DeviceData,
        )?;
        let quantized = MemoryBuffer::allocate(
            &context,
            (case.columns / 32 * 36) as u64,
            MemoryKind::DeviceData,
        )?;
        let output = MemoryBuffer::allocate(
            &context,
            (case.rows * 4 * 256) as u64,
            MemoryKind::DeviceData,
        )?;
        let mut card = Card {
            runner: DispatchRunner::open()?,
            activation,
            quantized,
            output,
            rows: case.rows,
        };
        let mut random = Random(0x1234_5678_9abc_def1 ^ case.columns as u64);
        let row: Vec<f32> = (0..case.columns)
            .map(|_| (random.unit() - 0.5) * 4.0)
            .collect();
        let tile_of = |width: usize, place: usize, random: &mut Random| -> io::Result<Vec<u8>> {
            let tokens = width.max(16);
            let vectors: Vec<Vec<f32>> = (0..tokens)
                .map(|token| {
                    if token == place {
                        row.clone()
                    } else {
                        (0..case.columns)
                            .map(|_| (random.unit() - 0.5) * 4.0)
                            .collect()
                    }
                })
                .collect();
            reference_half_activation_tile(&vectors, case.columns)
        };
        let product = |width: usize, card: &Card| Product {
            plane,
            weights: weight_buffer.va(),
            scales: 0,
            output: card.output.va(),
            activation: card.activation.va(),
            tokens: width,
            residual: 0,
            accumulate: false,
            narrow_long: case.narrow_long,
        };
        // The single-token form first: the row alone. On a row-major plane that is the scalar
        // matrix-vector product over a quantized token, reported below; the reference is then the
        // single-token matrix-instruction form (`T1c`), which the engine's `row_stage` uses.
        // The interleaved single-token form (`Program::*GemmF16T1`) reads a flat token, eight
        // values a sixteen-byte run; the row-major `T1c` form reads token zero of the tile.
        let single_tile = if case.interleaved {
            let mut flat = vec![0u8; case.columns * 2];
            for (column, value) in row.iter().enumerate() {
                let at = (column / 8) * 16 + HALF_LANE_ORDER[column % 8] * 2;
                flat[at..at + 2].copy_from_slice(&half_bits(*value).to_le_bytes());
            }
            flat
        } else {
            tile_of(1, 0, &mut random)?
        };
        card.activation.write(0, &single_tile)?;
        let reference = if case.interleaved {
            let dispatch = matrix_product(product(1, &card))?;
            let name = format!("{:?}", dispatch.program);
            println!(
                "# {} {}x{} single-token program {name}",
                case.label, case.rows, case.columns
            );
            card.run(dispatch, 0, case.rows)?
        } else {
            let (single, group) = match case.kind {
                Kind::Q6 => (Program::Q6GemmF16T1c, 32),
                _ => (Program::Q4GemmF16T1c, 32),
            };
            let dispatch = Dispatch {
                program: single,
                barrier: true,
                workgroups: (case.rows / group) as u32,
                arguments: gemm_arguments(
                    card.output.va(),
                    weight_buffer.va(),
                    card.activation.va(),
                    case.rows,
                    case.columns,
                    1,
                    0,
                    false,
                    0,
                ),
            };
            println!(
                "# {} {}x{} single-token program {single:?}",
                case.label, case.rows, case.columns
            );
            card.run(dispatch, 0, case.rows)?
        };
        for &width in &WIDTHS {
            if width == 1 && !case.interleaved {
                continue;
            }
            let places: Vec<usize> = if width == 1 {
                vec![0]
            } else {
                vec![0, width - 1]
            };
            for place in places {
                let tile = if width == 1 {
                    single_tile.clone()
                } else {
                    tile_of(width, place, &mut random)?
                };
                card.activation.write(0, &tile)?;
                let dispatch = matrix_product(product(width, &card))?;
                let name = format!("{:?}", dispatch.program);
                let answer = card.run(dispatch, place, case.rows)?;
                let (count, worst) = differing(&reference, &answer);
                println!(
                    "product-row-exactness {name} {} {}x{} width={width} place={place} \
                     differing={count}/{} max_abs={worst:e}",
                    case.label, case.rows, case.columns, case.rows
                );
                if count != 0 {
                    violations.push(format!(
                        "{name} {} {}x{} width {width} place {place}: {count} of {} values differ",
                        case.label, case.rows, case.columns, case.rows
                    ));
                }
            }
        }
        // The row-major scalar product, as a diagnostic beside the tile.
        if !case.interleaved {
            let mut quantized = vec![0u8; case.columns / 32 * 36];
            for (group, chunk) in quantized.as_chunks_mut::<36>().0.iter_mut().enumerate() {
                let values = &row[group * 32..group * 32 + 32];
                let peak = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = if peak == 0.0 { 1.0 } else { peak / 127.0 };
                chunk[0..4].copy_from_slice(&scale.to_le_bytes());
                for (at, value) in values.iter().enumerate() {
                    chunk[4 + at] = ((value / scale).round() as i8) as u8;
                }
            }
            card.quantized.write(0, &quantized)?;
            let mut dispatch = matrix_product(product(1, &card))?;
            // The scalar product reads the quantized token where the tiled ones read the half tile.
            for argument in &mut dispatch.arguments {
                if argument.0 == 16 {
                    argument.1 = card.quantized.va();
                }
            }
            let name = format!("{:?}", dispatch.program);
            let answer = card.run(dispatch, 0, case.rows)?;
            let (count, worst) = differing(&reference, &answer);
            println!(
                "product-row-exactness DIAGNOSTIC {name} {} {}x{} width=1 (quantized token) \
                 differing={count}/{} max_abs={worst:e}",
                case.label, case.rows, case.columns, case.rows
            );
        }
    }
    if violations.is_empty() {
        println!("product-row-exactness: every row is bit-identical across widths and places");
        Ok(())
    } else {
        for violation in &violations {
            eprintln!("product-row-exactness VIOLATION {violation}");
        }
        Err(io::Error::other(format!(
            "{} product row(s) depend on the pass width",
            violations.len()
        )))
    }
}
